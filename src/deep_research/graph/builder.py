"""The LangGraph StateGraph: 18 nodes, conditional edges, loops, pause gate, SQLite checkpointer.

Every node is wrapped so that it (1) honours pause/cancel requests at a safe point, (2) emits
structured start/end/error events, (3) updates the heartbeat and visible cursors and (4) lets
the RAM monitor shrink batches or pause the run.
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any, Callable, Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from deep_research.graph import nodes_research as nr
from deep_research.graph import nodes_writing as nw
from deep_research.graph.context import DEFERRED, RunContext
from deep_research.graph.state import FINAL_NODE, NODE_ORDER, PAUSE_NODE, ResearchState
from deep_research.llm.router import RunAborted
from deep_research.observability import metrics
from deep_research.utils.text import redact, utcnow
from deep_research.writing import compile as comp

NodeFn = Callable[[RunContext, ResearchState], dict[str, Any]]
#: Nodes that process one bounded batch per invocation and loop while ``more[node]`` is set.
BATCH_NODES = {"search_provider_batches", "normalize_deduplicate_results", "extract_source_batches",
               "evaluate_source_quality", "build_evidence_and_claim_ledger", "write_chapter_batches",
               "verify_chapters_and_citations", "resolve_revisions"}


# =========================================================================== final node
def decide_status(ctx: RunContext, state: ResearchState) -> tuple[str, str]:
    """Never report 'completed' while required content is missing."""
    db, rid = ctx.db, ctx.run_id
    blocked = state.get("blocked") or ""
    if blocked:
        have = db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=?", (rid,), 0)
        return ("partial" if have else "failed"), blocked
    if not ctx.paths.book.exists():
        return "failed", "The manuscript was not produced."
    missing = int(db.scalar("SELECT COUNT(*) FROM sections WHERE run_id=? AND status NOT IN ('written','revised')", (rid,), 0))
    if missing:
        return "partial", (f"{missing} section(s) could not be generated because every configured key/model was "
                           "unavailable. The rest of the book is complete; use 'Retry failed units'.")
    counts = ctx.items.counts()
    unfinished = counts.get(DEFERRED, 0) + counts.get("failed", 0)
    warnings = int(db.scalar("SELECT COUNT(*) FROM run_issues WHERE run_id=? AND severity IN ('warning','error')", (rid,), 0))
    if unfinished or warnings:
        bits = []
        if unfinished:
            bits.append(f"{unfinished} non-essential work unit(s) were deferred or failed")
        if warnings:
            bits.append(f"{warnings} warning(s) were recorded")
        return "completed_with_warnings", "; ".join(bits) + ". See run_summary.md."
    return "completed", ""


def write_run_summary(ctx: RunContext, status: str, reason: str) -> None:
    db, rid, cfg = ctx.db, ctx.run_id, ctx.cfg
    run = db.one("SELECT * FROM runs WHERE id=?", (rid,))
    m = metrics.collect(db, rid)
    t = m["llm"]["totals"]
    lines = ([comp.MOCK_BANNER, ""] if ctx.is_mock else []) + [
        "# Run summary", "", f"- **Run:** `{rid}`", f"- **Topic:** {cfg.topic}",
        f"- **Mode:** {cfg.mode}{' (mock LLM + mock search; synthetic content)' if ctx.is_mock else ''}",
        f"- **Status:** `{status}`" + (f" - {reason}" if reason else ""),
        f"- **Started:** {run['started_at'] or 'n/a'}  **Summary written:** {utcnow()}",
        f"- **Active run time:** {m['elapsed_s'] + (time.time() - ctx.session_started):.0f} s over {run['attempt']} session(s)",
        "", "## What was produced", ""]
    for label, path in (("Book (canonical Markdown)", ctx.paths.book), ("Book (PDF export)", ctx.paths.book_pdf),
                        ("Source register", ctx.paths.sources_md), ("Methodology", ctx.paths.methodology),
                        ("Research metrics", ctx.paths.research_metrics), ("Final audit", ctx.paths.final_audit),
                        ("Research plan", ctx.paths.research_plan), ("Outline", ctx.paths.outline),
                        ("Queries", ctx.paths.queries), ("Sources (machine readable)", ctx.paths.sources_jsonl),
                        ("Claim ledger", ctx.paths.claims_jsonl), ("Run configuration", ctx.paths.run_config),
                        ("Event log", ctx.paths.events_jsonl), ("Text log", ctx.paths.run_log)):
        exists = path.exists() or path == ctx.paths.research_metrics
        size = f"{path.stat().st_size / 1024:.0f} KB" if path.exists() else ("written with this summary" if exists else "not produced")
        lines.append(f"- {label}: `{ctx.paths.rel(path)}` ({size})")
    s = m["sources"]
    lines += ["", "## Numbers", "",
              f"- Book: {m['book_words']:,} words, about {m['pages_estimate']} pages (target {cfg.target_pages}); "
              f"{m['chapters']} chapters; sections: {', '.join(f'{k} {v}' for k, v in m['sections'].items()) or 'none'}."
              + (f" PDF: {m['pdf_pages']} pages." if m["pdf_pages"] else ""),
              f"- Research: {sum(m['queries'].values())} queries; {s.get('found', 0)} distinct sources found, "
              f"{s.get('extracted', 0)} read in full, {s.get('usable', 0)} usable, {s.get('cited', 0)} cited; "
              f"{sum(m['claims'].values())} claims ({m['claims'].get('corroborated', 0)} corroborated, "
              f"{m['claims'].get('contested', 0)} contested).",
              f"- Search phase stopped because: {m['search_stop_reason'] or 'n/a'}.",
              f"- LLM: {t.get('attempts', 0)} requests ({t.get('failed', 0)} failed, {t.get('retries', 0)} retries); "
              f"{int(t.get('total_tokens') or 0):,} tokens in total. Details: `research_metrics.md`.",
              f"- Retrieval: {ctx.retriever.mode}. Semantic retrieval: {ctx.semantic_status.get('detail', 'disabled')}.",
              "", "## Models and keys used", ""]
    for g in m["llm"]["by_model"]:
        lines.append(f"- {g['name']}: {g['attempts']} requests, {g['success']} ok")
    lines.append("- Key aliases (masked; secrets are never written to disk in clear text or logged): "
                 + (", ".join(g["name"] for g in m["llm"]["by_key"]) or "none"))
    unfinished = ctx.items.unfinished()
    lines += ["", "## Deferred or failed work units", ""]
    if unfinished:
        for u in unfinished[:60]:
            tried = json.loads(u["tried_json"] or "[]")
            chain = " -> ".join(f"{x.get('key')}/{x.get('model')}" + (f" [{x.get('error') or x.get('skipped')}]" if x.get("error") or x.get("skipped") else "")
                                for x in tried[:8])
            lines.append(f"- `{u['node']}` / `{u['item_id']}`: **{u['status']}** - {redact(u['error'] or '')[:160]}"
                         + (f" (tried: {chain})" if chain else ""))
        lines += ["", "Nothing was invented for these units. Open the Run monitor and press **Retry failed units** "
                      "once quota or keys are available again; completed work is not repeated."]
    else:
        lines.append("None.")
    lines += ["", "## Warnings and limitations", ""] + comp.limitations_lines(ctx, max_per_kind=25)
    lines += ["## How to continue", "",
              "- *Resume* continues a paused, interrupted or failed run from its last checkpoint.",
              "- *Retry failed units* re-runs only deferred/failed units and then recompiles the book.",
              "- All artifacts live in this run folder; copy the folder to back the run up.", ""]
    ctx.paths.run_summary.write_text("\n".join(lines), encoding="utf-8")


def write_final_reports(ctx: RunContext, status: str, reason: str) -> None:
    """Metrics + summary from the ledgers. Called by the final node and again by the runner
    once the final status and timings are known."""
    ctx.progress(peak_rss_mb=round(max(ctx.memory.peak_mb, ctx.memory.rss_fn())), memory_reductions=ctx.memory.reductions,
                 retrieval_mode=ctx.retriever.mode)
    write_run_summary(ctx, status, reason)
    m = metrics.collect(ctx.db, ctx.run_id)
    m["status"], m["status_reason"] = status, reason
    m["elapsed_s"] = round(m["elapsed_s"] + (time.time() - ctx.session_started), 1)
    ctx.paths.metrics.mkdir(parents=True, exist_ok=True)
    metrics.write_reports(ctx.db, ctx.run_id, ctx.paths)  # raw exports
    (ctx.paths.metrics / "metrics.json").write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")
    ctx.paths.research_metrics.write_text(metrics.render_metrics_md(m), encoding="utf-8")


def generate_metrics_and_run_summary(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    if ctx.memory.reductions:
        ctx.issue("memory", "ram", f"Memory pressure reduced batch sizes {ctx.memory.reductions} time(s) during the "
                  "run. No sources were dropped.", "info")
    status, reason = decide_status(ctx, state)
    write_final_reports(ctx, status, reason)
    return {"final_status": status, "final_reason": reason,
            "artifacts": {"run_summary": ctx.paths.rel(ctx.paths.run_summary),
                          "research_metrics": ctx.paths.rel(ctx.paths.research_metrics)}}


NODES: dict[str, NodeFn] = {
    "intake_and_validate": nr.intake_and_validate, "scope_topic": nr.scope_topic,
    "build_research_plan": nr.build_research_plan, "generate_search_queries": nr.generate_search_queries,
    "search_provider_batches": nr.search_provider_batches,
    "normalize_deduplicate_results": nr.normalize_deduplicate_results,
    "extract_source_batches": nr.extract_source_batches, "evaluate_source_quality": nr.evaluate_source_quality,
    "build_evidence_and_claim_ledger": nr.build_evidence_and_claim_ledger, "research_gap_check": nr.research_gap_check,
    "create_book_outline": nw.create_book_outline, "allocate_chapter_budgets": nw.allocate_chapter_budgets,
    "write_chapter_batches": nw.write_chapter_batches, "verify_chapters_and_citations": nw.verify_chapters_and_citations,
    "resolve_revisions": nw.resolve_revisions, "compile_book_and_references": nw.compile_book_and_references,
    "final_quality_audit": nw.final_quality_audit, FINAL_NODE: generate_metrics_and_run_summary,
}
assert list(NODES) == NODE_ORDER


# =========================================================================== wrapper + routing
def _save_progress(ctx: RunContext, name: str, update: dict[str, Any]) -> None:
    row = ctx.db.one("SELECT progress_json FROM runs WHERE id=?", (ctx.run_id,))
    data = json.loads(row["progress_json"] or "{}") if row else {}
    for key in ("cursors", "counters", "artifacts"):
        if update.get(key):
            data.setdefault(key, {}).update(update[key])
    data["last_node"] = name
    data["rss_mb"] = round(ctx.memory.last_mb or ctx.memory.rss_fn())
    data["batch_limits"] = ctx.memory.limits
    if "iteration" in update:
        data["iteration"] = update["iteration"]
    done = data.setdefault("nodes_done", [])
    if not (update.get("more") or {}).get(name) and name not in done:
        done.append(name)
    ctx.db.execute("UPDATE runs SET progress_json=?, current_node=?, heartbeat_at=?, updated_at=? WHERE id=?",
                   (json.dumps(data, default=str), name, time.time(), utcnow(), ctx.run_id))


def make_node(ctx: RunContext, name: str, fn: NodeFn,
              on_node_end: Optional[Callable[[str, dict[str, Any]], None]] = None) -> Callable[[ResearchState], dict[str, Any]]:
    def run(state: ResearchState) -> dict[str, Any]:
        request = ctx.control()
        if request == "cancel":
            ctx.events.emit("run_cancel_observed", node=name, status="cancelled")
            return {"control": "cancel"}
        if request == "pause":  # safe point: the previous batch is persisted, this one has not started
            reason = ctx.db.scalar("SELECT status_reason FROM runs WHERE id=?", (ctx.run_id,), "") or "Paused by user."
            ctx.events.emit("run_pause_observed", node=name, status="paused", summary=reason)
            return {"control": "pause", "resume_to": name, "pause_reason": reason}
        batch_id = f"b{int((state.get('cursors') or {}).get(name, {}).get('batch', 0)) + 1}" if name in BATCH_NODES else ""
        ctx.db.execute("UPDATE runs SET current_node=?, heartbeat_at=?, updated_at=? WHERE id=?",
                       (name, time.time(), utcnow(), ctx.run_id))
        ctx.events.emit("node_start", node=name, batch_id=batch_id, status="started")
        t0 = time.perf_counter()
        try:
            update = fn(ctx, state) or {}
        except RunAborted:
            ctx.events.emit("node_end", node=name, batch_id=batch_id, status="cancelled",
                            duration_ms=int((time.perf_counter() - t0) * 1000), summary="cancelled during a provider wait")
            return {"control": "cancel"}
        except Exception as exc:
            ctx.events.error("node_error", node=name, batch_id=batch_id, status="error",
                             duration_ms=int((time.perf_counter() - t0) * 1000), error_class=type(exc).__name__,
                             error_message=str(exc))
            raise
        ms = int((time.perf_counter() - t0) * 1000)
        cursor = (update.get("cursors") or {}).get(name, {})
        status = "blocked" if update.get("blocked") else ("more" if (update.get("more") or {}).get(name) else "ok")
        summary = ", ".join(f"{k}={v}" for k, v in cursor.items() if k != "batch" and v not in ("", None))[:300]
        ctx.events.emit("node_end", node=name, batch_id=batch_id, item_count=cursor.get("items"), status=status,
                        duration_ms=ms, summary=update.get("blocked") or summary)
        update["last_node"] = name
        update.setdefault("control", "")
        _save_progress(ctx, name, update)
        if ctx.memory.check(name) == "over_budget":
            # Pause this checkpoint with the memory reason retained in the run row.
            ctx.request_pause(f"Paused automatically (memory): process memory stayed above the {ctx.settings.performance.ram_budget_mb} MB "
                              "budget. No data was dropped. Raise the budget or lower batch sizes in Performance, then resume.")
        # Honor a pause requested mid-node (UI Pause or memory pressure) for THIS node,
        # so the pause is never lost when this is the last node or the graph would route onward.
        if not update.get("control"):
            try:
                if ctx.control() == "pause":
                    update["control"] = "pause"
                    # Carry the persisted pause reason into the checkpoint so the interrupted final
                    # state retains it (otherwise runner falls back to a generic message).
                    try:
                        reason = ctx.db.scalar(
                            "SELECT status_reason FROM runs WHERE id=?", (ctx.run_id,), "")
                        if reason:
                            update["pause_reason"] = reason
                    except Exception:
                        pass
            except Exception:
                pass
        if on_node_end is not None:
            on_node_end(name, update)
        return update

    run.__name__ = name
    return run


def route_after(name: str) -> Callable[[ResearchState], str]:
    index = NODE_ORDER.index(name)

    def route(state: ResearchState) -> str:
        control = state.get("control") or ""
        if control == "cancel":
            return END
        if control == "pause":
            return PAUSE_NODE
        if name == FINAL_NODE:
            return END
        if state.get("blocked"):
            return FINAL_NODE  # skip ahead: report honestly instead of fabricating downstream content
        more = state.get("more") or {}
        if more.get(name):
            return name  # next batch of the same node
        if name == "research_gap_check":
            return "generate_search_queries" if state.get("gaps_remaining") else "create_book_outline"
        if name == "resolve_revisions" and more.get("retry_write"):
            return "write_chapter_batches"
        return NODE_ORDER[index + 1]

    return route


def pause_gate(state: ResearchState) -> dict[str, Any]:
    """Human-in-the-loop style interrupt: the checkpoint is saved and the worker exits."""
    interrupt({"reason": state.get("pause_reason") or "paused", "resume_to": state.get("resume_to")})
    return {"control": "", "pause_reason": ""}


def build_graph(ctx: RunContext, checkpointer: Any = None,
                on_node_end: Optional[Callable[[str, dict[str, Any]], None]] = None) -> Any:
    graph = StateGraph(ResearchState)
    targets = [*NODE_ORDER, PAUSE_NODE, END]
    for name, fn in NODES.items():
        graph.add_node(name, make_node(ctx, name, fn, on_node_end))
        graph.add_conditional_edges(name, route_after(name), targets)
    graph.add_node(PAUSE_NODE, pause_gate)
    graph.add_conditional_edges(PAUSE_NODE, lambda s: s.get("resume_to") or NODE_ORDER[0], NODE_ORDER)
    graph.add_edge(START, NODE_ORDER[0])
    return graph.compile(checkpointer=checkpointer)


def open_checkpointer(path: Any) -> tuple[SqliteSaver, sqlite3.Connection]:
    conn = sqlite3.connect(str(path), check_same_thread=False)
    return SqliteSaver(conn), conn


def graph_config(run_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": 1_000_000}
