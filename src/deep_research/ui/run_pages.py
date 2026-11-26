"""Run monitor, logs and metrics, library / outputs. All views read persisted state only."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from deep_research.graph import runner
from deep_research.graph.state import NODE_ORDER
from deep_research.observability import metrics
from deep_research.schemas.settings import PAGE_FORMATS
from deep_research.ui import common as ui
from deep_research.writing.compile import export_pdf, strip_anchors

NODE_LABELS = {
    "intake_and_validate": "Check the request", "scope_topic": "Define the scope", "build_research_plan": "Plan the research",
    "generate_search_queries": "Write search queries", "search_provider_batches": "Search the web",
    "normalize_deduplicate_results": "Clean up and de-duplicate results", "extract_source_batches": "Read the sources",
    "evaluate_source_quality": "Rate source quality", "build_evidence_and_claim_ledger": "Extract and cross-check claims",
    "research_gap_check": "Look for gaps", "create_book_outline": "Outline the book", "allocate_chapter_budgets": "Set chapter lengths",
    "write_chapter_batches": "Write the sections", "verify_chapters_and_citations": "Verify chapters and citations",
    "resolve_revisions": "Revise flagged sections", "compile_book_and_references": "Assemble book and references",
    "final_quality_audit": "Final audit", "generate_metrics_and_run_summary": "Metrics and summary",
}
SEVERITY_ICON = {"error": "❌", "warning": "⚠️", "info": "ℹ️"}


def _df(rows: list[Any]) -> pd.DataFrame:
    return pd.DataFrame([dict(r) for r in rows])


def _read(path: Path, limit: int = 2_000_000) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(limit)
    except OSError:
        return ""


# =========================================================================== monitor
def _monitor_body(run_id: str) -> None:
    db = ui.get_db()
    runner.reconcile(db)
    row = ui.run_row(run_id)
    if row is None:
        st.info("This run no longer exists.")
        return
    progress, status = ui.progress_of(row), row["status"]
    counters, cursors = progress.get("counters", {}), progress.get("cursors", {})
    done = [n for n in NODE_ORDER if n in progress.get("nodes_done", [])]
    current = row["current_node"] or ""

    head = st.columns([3, 1])
    head[0].markdown(f"### {row['topic']}")
    head[0].markdown(f"{ui.status_badge(status)} &nbsp; {ui.status_help(status)}" + ("  \n🧪 **Mock run - synthetic content, not research.**"
                                                                                    if row["mode"] == "mock" else ""))
    if row["status_reason"]:
        (st.error if status in ("failed", "partial") else st.info)(row["status_reason"])
    ui.run_actions(row, f"mon-{run_id}")

    active = status in ("running", "pausing")
    elapsed = row["elapsed_s"] or 0
    if active and row["updated_at"]:
        session_start = db.scalar("SELECT ts FROM events WHERE run_id=? AND event='run_session_start' ORDER BY id DESC LIMIT 1", (run_id,))
        if session_start:
            elapsed += max(0.0, (pd.Timestamp.now(tz="UTC") - pd.Timestamp(session_start)).total_seconds())
    finished = status in ui.TERMINAL and status not in ("failed", "cancelled")
    fraction = 1.0 if finished else min(0.99, len(done) / len(NODE_ORDER))
    step = NODE_LABELS.get(current, current or "waiting")
    cursor = cursors.get(current, {})
    batch_text = ""
    if cursor.get("total"):
        batch_text = f" - batch {cursor.get('batch', 0)}, {cursor.get('done', 0)} of {cursor['total']} items"
    elif cursor.get("batch"):
        batch_text = f" - batch {cursor['batch']}"
    st.progress(fraction, text=f"Step {min(len(done) + (0 if finished else 1), len(NODE_ORDER))} of {len(NODE_ORDER)}: "
                               f"**{step}** (`{current or '-'}`){batch_text}")

    llm = metrics.llm_totals(db, run_id)
    last_call = db.one("SELECT model, key_alias, route, status FROM llm_calls WHERE run_id=? ORDER BY rowid DESC LIMIT 1", (run_id,))
    src = db.one("SELECT COUNT(*) AS found, COALESCE(SUM(selected),0) AS selected, "
                 "COALESCE(SUM(extraction_status='extracted'),0) AS read, COALESCE(SUM(extraction_status='duplicate'),0) AS dup, "
                 "COALESCE(SUM(extraction_status='snippet_only'),0) AS blocked FROM sources WHERE run_id=?", (run_id,))
    sections = {r["status"]: r["n"] for r in db.query("SELECT status, COUNT(*) AS n FROM sections WHERE run_id=? GROUP BY status", (run_id,))}
    chapters_total = db.scalar("SELECT COUNT(*) FROM chapters WHERE run_id=?", (run_id,), 0)
    chapters_done = db.scalar("SELECT COUNT(*) FROM chapters WHERE run_id=? AND status IN ('written','verified')", (run_id,), 0)
    searches = db.scalar("SELECT COUNT(*) FROM search_calls WHERE run_id=?", (run_id,), 0)
    written = sections.get("written", 0) + sections.get("revised", 0)

    m = st.columns(6)
    m[0].metric("Elapsed", ui.fmt_duration(elapsed), help=f"Active time over {row['attempt']} session(s)")
    m[1].metric("Sources read", f"{src['read']}", f"{src['found']} found", delta_color="off", delta_arrow="off",
                help=f"{src['selected']} selected for reading · {src['dup']} duplicates · {src['blocked']} not retrievable")
    m[2].metric("Chapters", f"{chapters_done} / {chapters_total or counters.get('chapters_planned', '-')}",
                f"{written} of {sum(sections.values())} sections", delta_color="off", delta_arrow="off")
    m[3].metric("Words", f"{int(counters.get('book_words') or counters.get('words_written') or 0):,}",
                f"target {int(counters.get('target_words') or 0):,}", delta_color="off", delta_arrow="off")
    m[4].metric("Model requests", f"{llm['attempts']}", f"{llm['retries']} retries · {llm['failed']} failed", delta_color="off", delta_arrow="off",
                help=f"{searches} search/extract API calls")
    m[5].metric("Tokens", f"{llm['total_tokens']:,}", f"{llm['prompt_tokens']:,} in · {llm['output_tokens']:,} out", delta_color="off", delta_arrow="off")
    info = []
    if last_call:
        info.append(f"Current model: `{last_call['model']}` via `{last_call['key_alias']}` ({last_call['route']}-context pool)")
    if progress.get("rss_mb"):
        budget = json.loads(row["config_json"]).get("settings", {}).get("performance", {}).get("ram_budget_mb", 0)
        info.append(f"Memory: {progress['rss_mb']} MB of {budget} MB")
    if counters.get("claims"):
        info.append(f"Claims: {counters['claims']} ({counters.get('corroborated', 0)} corroborated, {counters.get('contested', 0)} contested)")
    if info:
        st.caption(" · ".join(info))
    last = db.one("SELECT ts, node, event, status, summary FROM events WHERE run_id=? ORDER BY id DESC LIMIT 1", (run_id,))
    if last:
        st.caption(f"Last event {last['ts'][11:19]} UTC: `{last['event']}` in `{last['node'] or '-'}` "
                   f"{('- ' + last['summary']) if last['summary'] else ''}")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Pipeline**")
        timings = {t["node"]: t for t in metrics.node_timings(db, run_id)}
        table = []
        for i, node in enumerate(NODE_ORDER, 1):
            state = "✅ done" if node in done else ("▶️ running" if node == current and active else
                                                   ("⏸ here" if node == current and status in ("paused", "pausing", "failed") else "·"))
            c, t = cursors.get(node, {}), timings.get(node, {})
            items = (f"{c['done']} / {c['total']}" if c.get("done") is not None else f"{c['total']}") if c.get("total") else ""
            table.append({"#": i, "Step": NODE_LABELS[node], "State": state, "Batches": t.get("batches") or "",
                          "Items": items, "Seconds": t.get("seconds") if t else ""})
        st.dataframe(pd.DataFrame(table).astype(str), hide_index=True, width="stretch", height=38 * len(NODE_ORDER) // 2 + 60)
    with right:
        st.markdown("**Warnings and disclosures**")
        issues = db.query("SELECT kind, severity, COUNT(*) AS n, MIN(message) AS example FROM run_issues WHERE run_id=? "
                          "GROUP BY kind, severity ORDER BY CASE severity WHEN 'error' THEN 0 WHEN 'warning' THEN 1 ELSE 2 END, n DESC",
                          (run_id,))
        if not issues:
            st.caption("Nothing recorded so far.")
        for issue in issues:
            st.markdown(f"{SEVERITY_ICON.get(issue['severity'], '•')} **{issue['kind'].replace('_', ' ')}** × {issue['n']}")
            st.caption(issue["example"][:220])
        unfinished = db.query("SELECT node, item_id, status, error FROM work_items WHERE run_id=? AND status NOT IN ('done','pending','running') "
                              "LIMIT 20", (run_id,))
        if unfinished:
            st.markdown("**Deferred or failed work units**")
            st.dataframe(_df(unfinished), hide_index=True, width="stretch")
        st.markdown("**Recent events**")
        recent = db.query("SELECT ts, level, node, event, status, summary FROM events WHERE run_id=? AND event NOT IN ('llm_call') "
                          "ORDER BY id DESC LIMIT 12", (run_id,))
        if recent:
            frame = _df(recent)
            frame["ts"] = frame["ts"].str[11:19]
            st.dataframe(frame, hide_index=True, width="stretch", height=260)
    if status in ("completed", "completed_with_warnings", "partial"):
        st.info("This run has ended. Open **Library and outputs** to read the book, sources and summary.")


def run_monitor() -> None:
    st.title("Run monitor")
    row = ui.pick_run("monitor-run")
    if row is None:
        st.info("No runs yet. Start one under **New research**.")
        return
    # Keep polling while the run is active OR a worker was just launched for it (Resume / Retry).
    live = row["status"] in ui.ACTIVE or runner.worker_starting(row["id"]) or runner.worker_alive(row["worker_pid"], row["heartbeat_at"])
    auto = st.toggle("Refresh automatically", value=True, key="monitor-auto", help="Reads saved progress every 2 seconds. "
                                                                                 "The research itself runs in a separate process.")

    @st.fragment(run_every=2 if (auto and live) else None)
    def body() -> None:
        before = row["status"]
        _monitor_body(row["id"])
        now = ui.run_row(row["id"])
        if now and now["status"] != before:
            st.rerun()  # status changed: redraw the whole page (run selector, buttons, refresh timer)

    body()


# =========================================================================== logs + metrics
def logs_metrics() -> None:
    st.title("Logs and metrics")
    row = ui.pick_run("logs-run")
    if row is None:
        st.info("No runs yet.")
        return
    db, run_id, run_dir = ui.get_db(), row["id"], Path(row["run_dir"])
    tab_dash, tab_events, tab_llm, tab_search, tab_report = st.tabs(["Token and cost dashboard", "Events", "Model requests",
                                                                     "Search calls", "Report and exports"])
    with tab_dash:
        m = metrics.collect(db, run_id)
        totals = m["llm"]["totals"]
        if row["mode"] == "mock":
            st.warning("Mock run: token counts come from the fake model and only demonstrate the accounting.")
        c = st.columns(5)
        c[0].metric("Requests", totals["attempts"], f"{totals['failed']} failed", delta_color="off", delta_arrow="off")
        c[1].metric("Input tokens", f"{totals['prompt_tokens']:,}")
        c[2].metric("Output tokens", f"{totals['output_tokens']:,}")
        c[3].metric("Thinking tokens", f"{totals['thinking_tokens']:,}")
        c[4].metric("Backoff waited", ui.fmt_duration(totals["backoff_s"]), f"{totals['retries']} retries", delta_color="off", delta_arrow="off")
        by_node = pd.DataFrame(m["llm"]["by_node"])
        if not by_node.empty:
            st.markdown("**Tokens per stage**")
            order = [n for n in NODE_ORDER if n in set(by_node["name"])]
            chart = by_node.set_index("name").loc[order, ["prompt_tokens", "output_tokens", "thinking_tokens"]]
            chart.columns = ["input", "output", "thinking"]
            chart.index = [f"{NODE_ORDER.index(n) + 1:02d} {NODE_LABELS[n]}" for n in order]
            chart = chart.reset_index(names="stage")
            st.bar_chart(chart, x="stage", y=["input", "output", "thinking"], horizontal=True, height=380, sort=False,
                         x_label="", y_label="tokens")
            for title, key in (("Per stage", "by_node"), ("Per model", "by_model"), ("Per API key (masked alias)", "by_key"), ("Per route", "by_route")):
                st.markdown(f"**{title}**")
                st.dataframe(pd.DataFrame(m["llm"][key]), hide_index=True, width="stretch")
        st.markdown("**Time per stage**")
        st.dataframe(pd.DataFrame(m["nodes"]), hide_index=True, width="stretch")
        cost = m["cost"]
        st.markdown(f"**Cost estimate** - paid-tier equivalent from the pricing snapshot dated **{cost['snapshot_date']}** ([source]({cost['source']}))")
        st.caption("Free-tier usage is not billed. Models without a published paid rate are shown as N/A - they are never priced by guesswork.")
        frame = pd.DataFrame(cost["models"])
        if not frame.empty:
            frame["usd"] = frame["usd"].map(lambda v: metrics.NO_PAID_RATE if v is None or pd.isna(v) else f"${v:.4f}")
            st.dataframe(frame, hide_index=True, width="stretch")
            st.markdown(f"Total for models with a published paid rate: **${cost['total_usd']:.4f}**")
            if cost.get("scenario_label"):
                st.caption(f"{cost['scenario_label']}: ${cost['scenario_usd']:.4f}. This is a what-if, not the price of Gemma.")
    with tab_events:
        c = st.columns(4)
        nodes = ["(all)"] + [r["node"] for r in db.query("SELECT DISTINCT node FROM events WHERE run_id=? AND node<>'' ORDER BY node", (run_id,))]
        node = c[0].selectbox("Node", nodes, key="ev-node")
        level = c[1].selectbox("Level", ["(all)", "info", "warning", "error"], key="ev-level")
        statuses = ["(all)"] + [r["status"] for r in db.query("SELECT DISTINCT status FROM events WHERE run_id=? AND status<>'' ORDER BY status", (run_id,))]
        status = c[2].selectbox("Status", statuses, key="ev-status")
        text = c[3].text_input("Event name contains", key="ev-text")
        sql, params = "SELECT ts, level, node, event, batch_id, item_count, status, duration_ms, summary, error_class, error_message " \
                      "FROM events WHERE run_id=?", [run_id]
        for column, value in (("node", node), ("level", level), ("status", status)):
            if value != "(all)":
                sql += f" AND {column}=?"
                params.append(value)
        if text.strip():
            sql += " AND event LIKE ?"
            params.append(f"%{text.strip()}%")
        rows = db.query(sql + " ORDER BY id DESC LIMIT 500", params)
        st.caption(f"{len(rows)} most recent matching events (newest first). Logs hold summaries only - never prompts, page text or keys.")
        st.dataframe(_df(rows), hide_index=True, width="stretch", height=480)
    with tab_llm:
        c = st.columns(4)
        models = ["(all)"] + [r["model"] for r in db.query("SELECT DISTINCT model FROM llm_calls WHERE run_id=?", (run_id,))]
        model = c[0].selectbox("Model", models, key="llm-model")
        outcome = c[1].selectbox("Status", ["(all)", "success", "failed"], key="llm-status")
        lnodes = ["(all)"] + [r["node"] for r in db.query("SELECT DISTINCT node FROM llm_calls WHERE run_id=?", (run_id,))]
        lnode = c[2].selectbox("Node", lnodes, key="llm-node")
        keys = ["(all)"] + [r["key_alias"] for r in db.query("SELECT DISTINCT key_alias FROM llm_calls WHERE run_id=?", (run_id,))]
        key = c[3].selectbox("Key alias", keys, key="llm-key")
        sql, params = "SELECT started_at, node, task_type, item_id, batch_id, route, model, key_alias, attempt, status, error_class, " \
                      "http_status, backoff_s, duration_ms, estimated_input_tokens, prompt_tokens, output_tokens, thinking_tokens, " \
                      "total_tokens, token_source FROM llm_calls WHERE run_id=?", [run_id]
        for column, value in (("model", model), ("node", lnode), ("key_alias", key)):
            if value != "(all)":
                sql += f" AND {column}=?"
                params.append(value)
        if outcome != "(all)":
            sql += " AND status='success'" if outcome == "success" else " AND status<>'success'"
        rows = db.query(sql + " ORDER BY rowid DESC LIMIT 1000", params)
        st.caption(f"{len(rows)} ledger rows - one per dispatched request, including failed attempts and retries.")
        st.dataframe(_df(rows), hide_index=True, width="stretch", height=480)
    with tab_search:
        c = st.columns(2)
        providers = ["(all)"] + [r["provider"] for r in db.query("SELECT DISTINCT provider FROM search_calls WHERE run_id=?", (run_id,))]
        provider = c[0].selectbox("Provider", providers, key="sc-provider")
        sstatus = c[1].selectbox("Status", ["(all)", "success", "failed"], key="sc-status")
        sql, params = "SELECT ts, provider, kind, key_alias, query_id, max_results, result_count, credits, duration_ms, status, " \
                      "http_status, error FROM search_calls WHERE run_id=?", [run_id]
        if provider != "(all)":
            sql += " AND provider=?"
            params.append(provider)
        if sstatus != "(all)":
            sql += " AND status='success'" if sstatus == "success" else " AND status<>'success'"
        st.dataframe(_df(db.query(sql + " ORDER BY id DESC LIMIT 1000", params)), hide_index=True, width="stretch", height=420)
        st.markdown("**Queries**")
        st.dataframe(_df(db.query("SELECT query_id, subtopic_id, text AS query, purpose, status, provider, result_count, iteration FROM queries "
                                  "WHERE run_id=? ORDER BY query_id", (run_id,))), hide_index=True, width="stretch", height=300)
    with tab_report:
        if st.button("Rebuild the report from the ledgers", help="Regenerates research_metrics.md, metrics.json and the CSV exports."):
            from deep_research.utils.paths import RunPaths

            metrics.write_reports(db, run_id, RunPaths(run_dir))
            st.toast("Report rebuilt.")
        files = [("research_metrics.md", "text/markdown"), ("metrics/metrics.json", "application/json"),
                 ("metrics/llm_calls.csv", "text/csv"), ("metrics/search_calls.csv", "text/csv"),
                 ("metrics/node_timings.csv", "text/csv"), ("logs/events.jsonl", "application/json"), ("logs/run.log", "text/plain")]
        cols = st.columns(4)
        shown = 0
        for rel, mime in files:
            path = run_dir / rel
            if path.exists():
                cols[shown % 4].download_button(f"⬇ {Path(rel).name}", path.read_bytes(), file_name=f"{run_id}-{Path(rel).name}",
                                                mime=mime, key=f"dl-{rel}", width="stretch")
                shown += 1
        report = _read(run_dir / "research_metrics.md")
        st.markdown(report if report else "*The metrics report is written when the run ends. Use the button above to build it now.*")


# =========================================================================== library
def library() -> None:
    st.title("Library and outputs")
    db, base = ui.get_db(), ui.base_dir()
    runner.reconcile(db)
    runs = runner.list_runs(db)
    if not runs:
        st.info("No runs yet. Start one under **New research**.")
        return
    table = []
    for r in runs:
        counters = ui.progress_of(r).get("counters", {})
        table.append({"Status": f"{ui.STATUS_STYLE.get(r['status'], ('•',))[0]} {r['status']}", "Topic": r["topic"][:80],
                      "Mode": r["mode"], "Created (UTC)": (r["created_at"] or "")[:16].replace("T", " "),
                      "Active time": ui.fmt_duration(r["elapsed_s"]), "Words": int(counters.get("book_words") or 0),
                      "PDF pages": counters.get("pdf_pages") or "", "Sources cited": counters.get("sources_cited") or "", "Run ID": r["id"]})
    st.dataframe(pd.DataFrame(table).astype(str), hide_index=True, width="stretch", height=min(400, 60 + 36 * len(table)))

    row = ui.pick_run("library-run")
    if row is None:
        return
    run_id, run_dir, status = row["id"], Path(row["run_dir"]), row["status"]
    st.markdown(f"{ui.status_badge(status)} &nbsp; {ui.status_help(status)}")
    if row["status_reason"]:
        st.caption(row["status_reason"])
    if status == "partial":
        st.error("This book is **incomplete**: some sections could not be generated. They are marked in the text and listed in the summary.")
    if row["mode"] == "mock":
        st.warning("Mock run: all content, sources and URLs are synthetic placeholders.")
    ui.run_actions(row, f"lib-{run_id}")

    book, pdf = run_dir / "book.md", run_dir / "book.pdf"
    d = st.columns(4)
    if book.exists():
        d[0].download_button("⬇ Book (Markdown)", book.read_bytes(), file_name=f"{run_id}.md", mime="text/markdown", width="stretch", type="primary")
    if pdf.exists():
        d[1].download_button("⬇ Book (PDF)", pdf.read_bytes(), file_name=f"{run_id}.pdf", mime="application/pdf", width="stretch")
    if (run_dir / "sources.md").exists():
        d[2].download_button("⬇ Sources", (run_dir / "sources.md").read_bytes(), file_name=f"{run_id}-sources.md", mime="text/markdown", width="stretch")
    if d[3].button("📦 Zip all outputs", width="stretch", disabled=not book.exists(),
                   help="Book, sources, methodology, metrics, summary, chapters and logs (not the raw page store)."):
        with st.spinner("Building archive..."):
            st.session_state[f"zip-{run_id}"] = _zip_outputs(run_dir, run_id)
    archive = st.session_state.get(f"zip-{run_id}")
    if archive and Path(archive).exists():
        st.download_button("⬇ Download archive", Path(archive).read_bytes(), file_name=Path(archive).name, mime="application/zip")

    tabs = st.tabs(["Book", "Summary", "Sources", "Claims", "Methodology", "Audit", "Plan and outline", "Files", "Export PDF", "Delete"])
    with tabs[0]:
        if not book.exists():
            st.info("The book has not been assembled yet." if status in ui.ACTIVE + ("paused",) else "No book was produced for this run.")
        else:
            chapters = sorted((run_dir / "chapters").glob("chapter-*.md"))
            options = ["Whole book"] + [p.stem.replace("chapter-", "Chapter ") for p in chapters]
            choice = st.selectbox("Show", options, key="book-part")
            path = book if choice == "Whole book" else chapters[options.index(choice) - 1]
            st.caption("Rendered preview (in-page anchors removed). The downloaded Markdown and PDF contain working contents and citation links.")
            with st.container(border=True, height=700):
                st.markdown(strip_anchors(_read(path)))
    with tabs[1]:
        st.markdown(_read(run_dir / "run_summary.md") or "*Written when the run ends or pauses.*")
    with tabs[2]:
        rows = db.query("SELECT source_id, title, domain, published_at, extraction_status, ROUND(quality_score,2) AS quality, authority, "
                        "word_count, duplicate_of, extraction_error, original_url FROM sources WHERE run_id=? AND selected=1 ORDER BY seq", (run_id,))
        found = db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=?", (run_id,), 0)
        st.caption(f"{len(rows)} sources selected for reading out of {found} distinct results found. "
                   "Sources that could not be retrieved stay listed with the reason.")
        if rows:
            flt = st.multiselect("Show", ["extracted", "duplicate", "snippet_only", "pending"], default=[], placeholder="All states", key="src-filter")
            frame = _df(rows)
            if flt:
                frame = frame[frame["extraction_status"].isin(flt)]
            st.dataframe(frame, hide_index=True, width="stretch", height=420,
                         column_config={"original_url": st.column_config.LinkColumn("URL")})
        with st.expander("Source register (sources.md)"):
            st.markdown(strip_anchors(_read(run_dir / "sources.md", 400_000)) or "*Not written yet.*")
    with tabs[3]:
        rows = db.query("SELECT claim_id, subtopic_id, claim_type AS type, verification_status AS status, confidence, text, "
                        "supporting_json AS supporting_sources, contradicting_json AS contradicting_sources, notes FROM claims WHERE run_id=? AND merged_into IS NULL ORDER BY claim_id LIMIT 2000", (run_id,))
        st.caption("Claim ledger: every statement extracted from a source, with its supporting source IDs. "
                   "Contested and single-source claims are flagged, not hidden.")
        st.dataframe(_df(rows), hide_index=True, width="stretch", height=480)
    with tabs[4]:
        st.markdown(_read(run_dir / "methodology.md") or "*Not written yet.*")
    with tabs[5]:
        st.markdown(_read(run_dir / "final_audit.md") or "*Not written yet.*")
    with tabs[6]:
        st.markdown(_read(run_dir / "research_plan.md") or "*Not written yet.*")
        st.divider()
        st.markdown(_read(run_dir / "outline.md") or "")
    with tabs[7]:
        st.code(str(run_dir), language=None)
        listing = []
        for path in sorted(run_dir.rglob("*")):
            if path.is_file() and "sources/" not in str(path.relative_to(run_dir)).replace("\\", "/") + "/" and path.suffix not in (".sqlite-wal", ".sqlite-shm"):
                listing.append({"File": str(path.relative_to(run_dir)), "Size (KB)": round(path.stat().st_size / 1024, 1)})
        st.dataframe(pd.DataFrame(listing), hide_index=True, width="stretch", height=420)
        stored = sum(1 for _ in (run_dir / "sources").rglob("*") if _.is_file()) if (run_dir / "sources").exists() else 0
        st.caption(f"Plus {stored} stored source text files under `sources/` (one per page read).")
        with st.expander("Configuration snapshot (run_config.json)"):
            st.code(_read(run_dir / "run_config.json", 100_000), language="json")
    with tabs[8]:
        if not book.exists():
            st.info("There is no book to export yet.")
        else:
            st.caption("Markdown is the canonical output. PDF export uses the built-in renderer (no pandoc or LaTeX needed).")
            paper = st.selectbox("Paper size", list(PAGE_FORMATS), key="pdf-paper")
            if st.button("Export PDF", type="primary"):
                out = run_dir / "exports" / f"book-{paper}.pdf"
                out.parent.mkdir(exist_ok=True)
                try:
                    with st.spinner("Rendering PDF..."):
                        pages = export_pdf(book, out, paper, row["topic"])
                    st.session_state[f"pdf-{run_id}"] = (str(out), pages)
                except Exception as exc:
                    st.error(f"PDF export failed ({type(exc).__name__}). The Markdown book is unaffected.")
            exported = st.session_state.get(f"pdf-{run_id}")
            if exported and Path(exported[0]).exists():
                st.success(f"{Path(exported[0]).name}: {exported[1]} pages.")
                st.download_button("⬇ Download exported PDF", Path(exported[0]).read_bytes(), file_name=f"{run_id}-{Path(exported[0]).name}",
                                   mime="application/pdf")
    with tabs[9]:
        st.warning("Deleting a run removes its folder (book, sources, logs, checkpoints) and all of its database rows. This cannot be undone.")
        if status in ("running", "pausing"):
            st.info("Cancel or pause the run before deleting it.")
        else:
            confirm = st.text_input("Type DELETE to confirm", key=f"del-{run_id}")
            if st.button("Delete this run", disabled=confirm != "DELETE"):
                if runner.delete_run(db, base, run_id):
                    st.session_state.pop("run_id", None)
                    st.toast("Run deleted.")
                    st.rerun()
                else:
                    st.error("The run could not be deleted (is a worker still running?).")


def _zip_outputs(run_dir: Path, run_id: str) -> str:
    staging = run_dir / "exports" / "_bundle"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for pattern in ("*.md", "*.json", "*.jsonl", "*.pdf"):
        for path in run_dir.glob(pattern):
            shutil.copy2(path, staging / path.name)
    for folder in ("chapters", "metrics", "logs"):
        if (run_dir / folder).exists():
            shutil.copytree(run_dir / folder, staging / folder, ignore=shutil.ignore_patterns("_sections", "_reviews"))
    archive = shutil.make_archive(str(run_dir / "exports" / f"{run_id}-outputs"), "zip", staging)
    shutil.rmtree(staging, ignore_errors=True)
    return archive
