"""Run metrics, cost estimate and the human-readable reports.

Every number here is aggregated from the durable ledgers (``llm_calls``, ``search_calls``,
``events``) - never from in-memory counters - so the report always reconciles with the ledger.
"""

from __future__ import annotations

import csv
import json
from typing import Any, Optional

from deep_research import __version__
from deep_research.storage.db import Database
from deep_research.storage.settings_store import load_pricing_snapshot
from deep_research.utils.paths import RunPaths
from deep_research.utils.text import utcnow

NO_PAID_RATE = "N/A - no published paid rate"
ACTIVE = ("queued", "running", "pausing")
TERMINAL = ("completed", "completed_with_warnings", "partial", "failed", "cancelled")


def llm_totals(db: Database, run_id: str) -> dict[str, Any]:
    row = db.one(
        "SELECT COUNT(*) AS attempts, COALESCE(SUM(status='success'),0) AS success, "
        "COALESCE(SUM(status<>'success'),0) AS failed, COALESCE(SUM(attempt>1),0) AS retries, "
        "COALESCE(SUM(prompt_tokens),0) AS prompt_tokens, COALESCE(SUM(output_tokens),0) AS output_tokens, "
        "COALESCE(SUM(thinking_tokens),0) AS thinking_tokens, COALESCE(SUM(total_tokens),0) AS total_tokens, "
        "COALESCE(SUM(token_source='estimated'),0) AS estimated_rows, COALESCE(SUM(backoff_s),0) AS backoff_s, "
        "COALESCE(SUM(duration_ms),0) AS duration_ms, COUNT(DISTINCT item_id || '|' || node) AS units "
        "FROM llm_calls WHERE run_id=?", (run_id,))
    return dict(row) if row else {}


def llm_group(db: Database, run_id: str, column: str) -> list[dict[str, Any]]:
    assert column in ("model", "node", "key_alias", "task_type", "route")
    return [dict(r) for r in db.query(
        f"SELECT {column} AS name, COUNT(*) AS attempts, SUM(status='success') AS success, SUM(status<>'success') AS failed, "
        "SUM(prompt_tokens) AS prompt_tokens, SUM(output_tokens) AS output_tokens, SUM(thinking_tokens) AS thinking_tokens, "
        "SUM(total_tokens) AS total_tokens, SUM(token_source='estimated') AS estimated_rows, "
        "ROUND(SUM(backoff_s),1) AS backoff_s, SUM(duration_ms) AS duration_ms "
        f"FROM llm_calls WHERE run_id=? GROUP BY {column} ORDER BY total_tokens DESC", (run_id,))]


def llm_errors(db: Database, run_id: str) -> list[dict[str, Any]]:
    return [dict(r) for r in db.query(
        "SELECT error_class, http_status, model, key_alias, COUNT(*) AS n FROM llm_calls WHERE run_id=? AND status<>'success' "
        "GROUP BY error_class, http_status, model, key_alias ORDER BY n DESC", (run_id,))]


def search_group(db: Database, run_id: str) -> list[dict[str, Any]]:
    return [dict(r) for r in db.query(
        "SELECT provider, kind, COUNT(*) AS calls, SUM(status='success') AS success, SUM(status<>'success') AS failed, "
        "COALESCE(SUM(result_count),0) AS results, SUM(credits) AS credits, SUM(duration_ms) AS duration_ms "
        "FROM search_calls WHERE run_id=? GROUP BY provider, kind ORDER BY provider, kind", (run_id,))]


def node_timings(db: Database, run_id: str) -> list[dict[str, Any]]:
    rows = db.query(
        "SELECT node, SUM(event='node_end') AS batches, COALESCE(SUM(CASE WHEN event='node_end' THEN duration_ms END),0) AS ms, "
        "COALESCE(SUM(CASE WHEN event='node_end' THEN item_count END),0) AS items, SUM(event='node_error') AS errors, "
        "MIN(id) AS first_id FROM events WHERE run_id=? AND event IN ('node_end','node_error') GROUP BY node ORDER BY first_id",
        (run_id,))
    return [{"node": r["node"], "batches": r["batches"], "items": r["items"], "seconds": round((r["ms"] or 0) / 1000, 2),
             "errors": r["errors"]} for r in rows]


def cost_estimate(db: Database, run_id: str, pricing: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Paid-tier-equivalent estimate from the versioned pricing snapshot. Free-tier runs cost nothing;
    models without a published paid rate are reported as such, never priced by guesswork."""
    pricing = pricing or load_pricing_snapshot()
    models = pricing.get("models", {})
    rows, total = [], 0.0
    scenario = pricing.get("comparison_scenario") or {}
    scenario_total = 0.0
    for g in llm_group(db, run_id, "model"):
        spec = models.get(g["name"], {})
        out_tokens = (g["output_tokens"] or 0) + (g["thinking_tokens"] or 0)
        item = {"model": g["name"], "prompt_tokens": g["prompt_tokens"] or 0, "output_tokens": g["output_tokens"] or 0,
                "thinking_tokens": g["thinking_tokens"] or 0}
        if spec.get("input") is None or spec.get("output") is None:
            item.update(usd=None, note=spec.get("note") or NO_PAID_RATE)
            if scenario.get("enabled") and g["name"] in scenario.get("applies_to", []):
                ref = models.get(scenario.get("using_rates_of", ""), {})
                if ref.get("input") is not None:
                    scenario_total += (item["prompt_tokens"] * ref["input"] + out_tokens * ref["output"]) / 1e6
        else:
            usd = (item["prompt_tokens"] * spec["input"] + out_tokens * spec["output"]) / 1e6
            item.update(usd=round(usd, 6), note=f"${spec['input']:.2f} in / ${spec['output']:.2f} out per 1M tokens")
            total += usd
        rows.append(item)
    is_mock = bool(db.scalar("SELECT COALESCE(MAX(is_mock),0) FROM llm_calls WHERE run_id=?", (run_id,), 0))
    return {"snapshot_date": pricing.get("snapshot_date"), "source": pricing.get("source"), "tier": pricing.get("tier"),
            "currency": pricing.get("currency", "USD"), "models": rows, "total_usd": round(total, 6),
            "scenario_label": scenario.get("label") if scenario.get("enabled") else None,
            "scenario_usd": round(scenario_total, 6) if scenario.get("enabled") else None, "is_mock": is_mock,
            "search_notes": {k: v.get("note", "") for k, v in (pricing.get("search") or {}).items()}}


def collect(db: Database, run_id: str) -> dict[str, Any]:
    run = db.one("SELECT * FROM runs WHERE id=?", (run_id,))
    if run is None:
        raise KeyError(run_id)
    cfg = json.loads(run["config_json"])
    words_per_page = cfg.get("words_per_page", 300)
    src = db.one(
        "SELECT COUNT(*) AS found, COALESCE(SUM(selected),0) AS selected, "
        "COALESCE(SUM(selected=1 AND extraction_status='extracted'),0) AS extracted, "
        "COALESCE(SUM(selected=1 AND extraction_status='duplicate'),0) AS duplicates, "
        "COALESCE(SUM(selected=1 AND extraction_status='snippet_only'),0) AS snippet_only, "
        "COALESCE(SUM(selected=1 AND extraction_status='pending'),0) AS pending, COUNT(DISTINCT domain) AS domains "
        "FROM sources WHERE run_id=?", (run_id,))
    min_q = cfg.get("settings", {}).get("research", {}).get("min_quality_score", 0.3)
    usable = db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND selected=1 AND extraction_status='extracted' AND "
                       "quality_score>=?", (run_id, min_q), 0)
    claims = {r["verification_status"]: r["n"] for r in db.query(
        "SELECT verification_status, COUNT(*) AS n FROM claims WHERE run_id=? AND merged_into IS NULL GROUP BY verification_status",
        (run_id,))}
    sections = {r["status"]: r["n"] for r in db.query("SELECT status, COUNT(*) AS n FROM sections WHERE run_id=? GROUP BY status", (run_id,))}
    progress = json.loads(run["progress_json"] or "{}")
    counters = progress.get("counters", {})
    book_words = int(counters.get("book_words") or 0)
    work = {r["status"]: r["n"] for r in db.query("SELECT status, COUNT(*) AS n FROM work_items WHERE run_id=? GROUP BY status", (run_id,))}
    issues = [dict(r) for r in db.query("SELECT kind, severity, COUNT(*) AS n FROM run_issues WHERE run_id=? GROUP BY kind, severity "
                                        "ORDER BY n DESC", (run_id,))]
    return {
        "generated_at": utcnow(), "app_version": __version__, "run_id": run_id, "topic": run["topic"], "mode": run["mode"],
        "status": run["status"], "status_reason": run["status_reason"], "attempt": run["attempt"],
        "created_at": run["created_at"], "started_at": run["started_at"], "finished_at": run["finished_at"],
        "elapsed_s": round(run["elapsed_s"] or 0, 1), "search_stop_reason": run["search_stop_reason"],
        "target_pages": cfg.get("target_pages"), "target_words": cfg.get("target_words") or cfg.get("target_pages", 0) * words_per_page,
        "book_words": book_words, "pages_estimate": round(book_words / max(1, words_per_page), 1) if book_words else 0,
        "pdf_pages": counters.get("pdf_pages"),
        "llm": {"totals": llm_totals(db, run_id), "by_model": llm_group(db, run_id, "model"),
                "by_node": llm_group(db, run_id, "node"), "by_key": llm_group(db, run_id, "key_alias"),
                "by_route": llm_group(db, run_id, "route"), "errors": llm_errors(db, run_id)},
        "search": search_group(db, run_id),
        "queries": {r["status"]: r["n"] for r in db.query("SELECT status, COUNT(*) AS n FROM queries WHERE run_id=? GROUP BY status", (run_id,))},
        "sources": {**(dict(src) if src else {}), "usable": usable,
                    "cited": counters.get("sources_cited", 0)},
        "claims": claims, "chapters": db.scalar("SELECT COUNT(*) FROM chapters WHERE run_id=?", (run_id,), 0),
        "sections": sections, "work_items": work, "issues": issues, "nodes": node_timings(db, run_id),
        "memory": {"peak_rss_mb": progress.get("peak_rss_mb"), "reductions": progress.get("memory_reductions", 0),
                   "budget_mb": cfg.get("settings", {}).get("performance", {}).get("ram_budget_mb")},
        "retrieval_mode": progress.get("retrieval_mode", ""), "cost": cost_estimate(db, run_id),
    }


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join("" if v is None else str(v) for v in row) + " |" for row in rows]
    return out + [""]


def _n(value: Any) -> str:
    return f"{int(value or 0):,}"


def render_metrics_md(m: dict[str, Any]) -> str:
    mock = m["mode"] == "mock"
    t = m["llm"]["totals"]
    lines: list[str] = []
    if mock:
        lines += ["> **MOCK RUN.** Token counts below come from the mock transport (no real model was called); "
                  "they demonstrate the accounting only.", ""]
    lines += ["# Research metrics", "", f"Run `{m['run_id']}` - generated {m['generated_at']}", "",
              "## Overview", ""]
    lines += _table(["Metric", "Value"], [
        ["Topic", m["topic"]], ["Mode", m["mode"]], ["Status", m["status"]], ["Active run time", f"{m['elapsed_s']:.1f} s"],
        ["Run sessions (starts + resumes)", m["attempt"]],
        ["Book length", f"{_n(m['book_words'])} words / ~{m['pages_estimate']} pages (target {m['target_pages']} pages)"],
        ["PDF pages", m["pdf_pages"] if m["pdf_pages"] is not None else "not exported"],
        ["Search phase stopped because", m["search_stop_reason"] or "n/a"],
        ["Retrieval mode", m["retrieval_mode"] or "n/a"],
        ["Peak process memory", f"{m['memory']['peak_rss_mb']} MB of {m['memory']['budget_mb']} MB budget "
                                f"({m['memory']['reductions']} batch-size reductions)"]])
    lines += ["## Time per node", ""]
    lines += _table(["Node", "Batches", "Items", "Seconds", "Errors"],
                    [[n["node"], n["batches"], n["items"], n["seconds"], n["errors"]] for n in m["nodes"]])
    lines += ["## LLM usage", "",
              f"{_n(t.get('attempts'))} dispatched requests for {_n(t.get('units'))} work units: {_n(t.get('success'))} "
              f"succeeded, {_n(t.get('failed'))} failed, {_n(t.get('retries'))} were retries. Total backoff wait: "
              f"{float(t.get('backoff_s') or 0):.1f} s{' (recorded, not slept, in mock mode)' if mock else ''}.", "",
              f"Tokens: **{_n(t.get('prompt_tokens'))}** input, **{_n(t.get('output_tokens'))}** output, "
              f"**{_n(t.get('thinking_tokens'))}** thinking, **{_n(t.get('total_tokens'))}** total. "
              f"{_n(t.get('estimated_rows'))} ledger row(s) use *estimated* counts because the provider returned no "
              "usage metadata (always the case for failed requests).", ""]
    for title, key in (("By model", "by_model"), ("By node", "by_node"), ("By API key (masked alias)", "by_key"),
                       ("By route", "by_route")):
        lines += [f"### {title}", ""]
        lines += _table(["Name", "Requests", "OK", "Failed", "Input", "Output", "Thinking", "Total", "Estimated rows", "Backoff s"],
                        [[g["name"], g["attempts"], g["success"], g["failed"], _n(g["prompt_tokens"]), _n(g["output_tokens"]),
                          _n(g["thinking_tokens"]), _n(g["total_tokens"]), g["estimated_rows"], g["backoff_s"]]
                         for g in m["llm"][key]])
    if m["llm"]["errors"]:
        lines += ["### Failed requests", ""]
        lines += _table(["Error", "HTTP", "Model", "Key", "Count"],
                        [[e["error_class"], e["http_status"], e["model"], e["key_alias"], e["n"]] for e in m["llm"]["errors"]])
    lines += ["## Search usage", ""]
    lines += _table(["Provider", "Kind", "Calls", "OK", "Failed", "Results", "Credits"],
                    [[s["provider"], s["kind"], s["calls"], s["success"], s["failed"], s["results"],
                      "n/a" if s["credits"] is None else s["credits"]] for s in m["search"]])
    s = m["sources"]
    lines += ["## Evidence funnel", ""]
    lines += _table(["Stage", "Count"], [
        ["Queries (by status)", ", ".join(f"{k}: {v}" for k, v in m["queries"].items()) or "0"],
        ["Distinct sources found", s.get("found", 0)], ["Distinct domains", s.get("domains", 0)],
        ["Selected for reading", s.get("selected", 0)], ["Read in full", s.get("extracted", 0)],
        ["Duplicate / syndicated copies", s.get("duplicates", 0)], ["Not retrievable (snippet only)", s.get("snippet_only", 0)],
        ["Usable as evidence (quality threshold)", s.get("usable", 0)], ["Cited in the book", s.get("cited", 0)],
        ["Claims - corroborated", m["claims"].get("corroborated", 0)], ["Claims - single source", m["claims"].get("single_source", 0)],
        ["Claims - contested", m["claims"].get("contested", 0)], ["Chapters", m["chapters"]],
        ["Sections (by status)", ", ".join(f"{k}: {v}" for k, v in m["sections"].items()) or "0"],
        ["Work units (by status)", ", ".join(f"{k}: {v}" for k, v in m["work_items"].items()) or "0"]])
    c = m["cost"]
    lines += ["## Cost estimate", "",
              f"Pricing snapshot dated **{c['snapshot_date']}** ({c['tier']}; {c['source']}). This is a *paid-tier "
              "equivalent* estimate for comparison: free-tier usage is not billed, and actual invoices depend on your "
              "account." + (" **Mock run: no real tokens were used, the real cost is $0.**" if mock else ""), ""]
    lines += _table(["Model", "Input tokens", "Output tokens", "Thinking tokens", f"Estimate ({c['currency']})", "Basis"],
                    [[r["model"], _n(r["prompt_tokens"]), _n(r["output_tokens"]), _n(r["thinking_tokens"]),
                      NO_PAID_RATE if r["usd"] is None else f"${r['usd']:.4f}", r["note"]] for r in c["models"]])
    lines += [f"**Total for models with a published paid rate: ${c['total_usd']:.4f}**", ""]
    if c.get("scenario_label"):
        lines += [f"*{c['scenario_label']}: ${c['scenario_usd']:.4f}. This is a what-if, not the price of Gemma.*", ""]
    for name, note in c["search_notes"].items():
        if note and any(x["provider"] == name for x in m["search"]):
            lines.append(f"- Search ({name}): {note}")
    lines += ["", "## Issues recorded", ""]
    lines += _table(["Kind", "Severity", "Count"], [[i["kind"], i["severity"], i["n"]] for i in m["issues"]]) \
        if m["issues"] else ["None.", ""]
    lines += ["Raw data: `metrics/metrics.json`, `metrics/llm_calls.csv`, `metrics/search_calls.csv`, "
              "`metrics/node_timings.csv`, `logs/events.jsonl`.", ""]
    return "\n".join(lines)


def _dump_csv(db: Database, sql: str, params: tuple, path: Any) -> int:
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = None
        for row in db.iterate(sql, params):
            if writer is None:
                writer = csv.writer(fh)
                writer.writerow(row.keys())
            writer.writerow(list(row))
            n += 1
    return n


def write_reports(db: Database, run_id: str, paths: RunPaths) -> dict[str, Any]:
    """Write research_metrics.md and the raw metric exports. Safe to call repeatedly."""
    m = collect(db, run_id)
    paths.metrics.mkdir(parents=True, exist_ok=True)
    (paths.metrics / "metrics.json").write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")
    paths.research_metrics.write_text(render_metrics_md(m), encoding="utf-8")
    _dump_csv(db, "SELECT * FROM llm_calls WHERE run_id=? ORDER BY started_at", (run_id,), paths.metrics / "llm_calls.csv")
    _dump_csv(db, "SELECT * FROM search_calls WHERE run_id=? ORDER BY id", (run_id,), paths.metrics / "search_calls.csv")
    with open(paths.metrics / "node_timings.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["node", "batches", "items", "seconds", "errors"])
        writer.writerows([[n["node"], n["batches"], n["items"], n["seconds"], n["errors"]] for n in m["nodes"]])
    return m
