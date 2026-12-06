"""End-to-end graph tests with the mock providers: smoke run, batching, memory, failover,
provider exhaustion, pause/cancel, resume after termination, metrics-vs-ledger and exports."""

from __future__ import annotations

import csv
import json
import os
import re
import signal
import time
from pathlib import Path

import psutil
import pytest

from deep_research.evidence.citations import cited_ids
from deep_research.graph import runner
from deep_research.graph.builder import NODES, build_graph, graph_config, open_checkpointer
from deep_research.graph.context import DEFERRED, build_context
from deep_research.graph.preflight import FAIL, OK, check_models, passed, run_preflight
from deep_research.graph.state import MAX_STATE_BYTES, NODE_ORDER
from deep_research.llm.mock_transport import MockTransport
from deep_research.llm.transport import LLMError
from deep_research.observability import metrics
from deep_research.observability.memory import MemoryMonitor
from deep_research.schemas.research import SearchResponse
from deep_research.schemas.settings import PerformanceSettings, RunConfig
from deep_research.search.base import BaseProvider, SearchError
from deep_research.search.mock import MockSearchProvider
from deep_research.storage.settings_store import default_settings
from deep_research.utils.keypool import ApiKey, KeyPool
from deep_research.writing.compile import export_pdf, strip_anchors

REQUIRED_FILES = ["run_config.json", "research_plan.md", "queries.jsonl", "sources.jsonl", "claims.jsonl", "outline.md",
                  "book.md", "sources.md", "methodology.md", "research_metrics.md", "run_summary.md",
                  "logs/events.jsonl", "logs/run.log", "chapters/chapter-01.md"]


def small_cfg(**overrides) -> RunConfig:
    settings = default_settings()
    r = settings.research
    r.max_subtopics, r.queries_per_subtopic, r.min_sources, r.max_sources = 3, 2, 5, 24
    cfg = RunConfig(topic=overrides.pop("topic", "The economics of urban beekeeping"), mode="mock", target_words=3_000,
                    chapter_count=3, settings=settings, pdf_export=overrides.pop("pdf_export", False))
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def success_counts(db, run_id):
    return {(r["node"], r["item_id"]): r["n"] for r in db.query(
        "SELECT node, item_id, COUNT(*) AS n FROM llm_calls WHERE run_id=? AND status='success' GROUP BY node, item_id", (run_id,))}


@pytest.fixture
def base(tmp_path) -> Path:
    path = tmp_path / "data"
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """One complete mock run shared by the read-only assertions below."""
    base = tmp_path_factory.mktemp("shared") / "data"
    base.mkdir()
    old = {k: os.environ.get(k) for k in ("DRA_LOGS_DIR", "DRA_CONFIG_DIR", "DRA_DISABLE_KEYRING")}
    os.environ.update(DRA_LOGS_DIR=str(base.parent / "logs"), DRA_CONFIG_DIR=str(base.parent / "cfg"), DRA_DISABLE_KEYRING="1")
    run_id, status = runner.run_and_wait(base, small_cfg(pdf_export=True, mock_faults=True))
    db = runner.open_db(base)
    yield {"base": base, "run_id": run_id, "status": status, "db": db,
           "dir": Path(db.scalar("SELECT run_dir FROM runs WHERE id=?", (run_id,)))}
    for k, v in old.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


# =========================================================================== smoke / structure
def test_graph_has_all_required_nodes_in_order():
    assert NODE_ORDER == [
        "intake_and_validate", "scope_topic", "build_research_plan", "generate_search_queries",
        "search_provider_batches", "normalize_deduplicate_results", "extract_source_batches",
        "evaluate_source_quality", "build_evidence_and_claim_ledger", "research_gap_check", "create_book_outline",
        "allocate_chapter_budgets", "write_chapter_batches", "verify_chapters_and_citations", "resolve_revisions",
        "compile_book_and_references", "final_quality_audit", "generate_metrics_and_run_summary"]
    assert list(NODES) == NODE_ORDER


def test_end_to_end_mock_run_produces_all_artifacts(finished):
    assert finished["status"] in ("completed", "completed_with_warnings")
    for rel in REQUIRED_FILES + ["book.pdf", "final_audit.md", "metrics/metrics.json", "metrics/llm_calls.csv"]:
        path = finished["dir"] / rel
        assert path.exists() and path.stat().st_size > 0, rel
    book = (finished["dir"] / "book.md").read_text()
    for heading in ("# Contents", "# Executive summary", "# Chapter 1:", "# Chapter 3:", "# Glossary",
                    "# Appendix A: Research methodology", "# Limitations and disclosures", "# References"):
        assert heading in book, heading
    for name in ("book.md", "sources.md", "research_metrics.md", "run_summary.md", "methodology.md"):
        assert "MOCK" in (finished["dir"] / name).read_text()[:400], name  # mock output is never mistaken for real
    words = len(book.split())
    assert 2_500 <= words <= 3_600  # close to the 3,000-word target


def test_every_citation_resolves_to_the_source_register(finished):
    db, run_id = finished["db"], finished["run_id"]
    book = (finished["dir"] / "book.md").read_text()
    body, references = book.split("# References", 1)
    cited = set(cited_ids(body))
    listed = set(re.findall(r'id="ref-(S\d+)"', references))
    registered = {r["source_id"] for r in db.query("SELECT source_id FROM sources WHERE run_id=?", (run_id,))}
    assert cited and cited <= registered and cited == listed
    usable = {r["source_id"] for r in db.query("SELECT source_id FROM sources WHERE run_id=? AND extraction_status='extracted'", (run_id,))}
    assert cited <= usable  # nothing cites a duplicate, snippet-only or unread source
    # explainable retrieval: each written section has recorded evidence
    for s in db.query("SELECT chapter_no, section_no FROM sections WHERE run_id=?", (run_id,)):
        assert db.scalar("SELECT COUNT(*) FROM evidence_usage WHERE run_id=? AND chapter_no=? AND section_no=?",
                         (run_id, s["chapter_no"], s["section_no"]), 0) > 0
    register = (finished["dir"] / "sources.md").read_text()
    assert all(f"[{sid}]" in register for sid in cited)


def test_verification_catches_and_revises_unsupported_text(finished):
    db, run_id = finished["db"], finished["run_id"]
    sec = db.one("SELECT * FROM sections WHERE run_id=? AND chapter_no=1 AND section_no=1", (run_id,))
    assert sec["status"] == "revised" and sec["revision_round"] == 1 and sec["needs_revision"] == 0
    original = (finished["dir"] / "chapters/_sections/01-01.r0.md").read_text()
    final = (finished["dir"] / sec["path"]).read_text()
    assert "42 percent" in original and "42 percent" not in final
    review = json.loads((finished["dir"] / "chapters/_reviews/chapter-01.json").read_text())
    assert any(i["type"] == "unsupported_numeric_claim" for i in review["sections"]["1"])


def test_deduplication_by_url_title_and_content(finished):
    db, run_id = finished["db"], finished["run_id"]
    raw = db.scalar("SELECT COUNT(*) FROM search_results WHERE run_id=?", (run_id,))
    distinct = db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=?", (run_id,))
    assert distinct < raw  # tracking-parameter variants merged by canonical URL
    assert db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? GROUP BY canonical_url HAVING COUNT(*)>1", (run_id,), 0) == 0
    dups = db.query("SELECT source_id, duplicate_of, storage_path FROM sources WHERE run_id=? AND extraction_status='duplicate'", (run_id,))
    assert dups and all(d["duplicate_of"] and not d["storage_path"] for d in dups)  # syndicated copy: body stored once
    hashes = [r["content_hash"] for r in db.query("SELECT content_hash FROM sources WHERE run_id=? AND extraction_status='extracted'", (run_id,))]
    assert len(hashes) == len(set(hashes))
    assert db.scalar("SELECT COUNT(*) FROM source_observations WHERE run_id=?", (run_id,)) >= raw - 5  # observations kept


def test_state_holds_only_operational_data(finished):
    ctx = build_context(finished["db"], finished["run_id"], finished["base"])
    saver, conn = open_checkpointer(ctx.paths.checkpoints)
    try:
        values = build_graph(ctx, saver).get_state(graph_config(finished["run_id"])).values
    finally:
        conn.close()
        ctx.close()
    blob = json.dumps(values, default=str)
    assert len(blob) < MAX_STATE_BYTES

    def longest(obj) -> int:
        if isinstance(obj, dict):
            return max([longest(v) for v in obj.values()] or [0])
        if isinstance(obj, list):
            return max([longest(v) for v in obj] or [0])
        return len(obj) if isinstance(obj, str) else 0

    assert longest(values) < 600  # paths, IDs and short reasons only - no page text, no chapters
    assert values["final_status"] == finished["status"] and values["artifacts"]["book"] == "book.md"


# =========================================================================== logging
def test_per_node_logs_are_structured_and_secret_free(finished):
    lines = (finished["dir"] / "logs/events.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in lines]
    for node in NODE_ORDER:
        mine = [e for e in events if e.get("node") == node]
        assert any(e["event"] == "node_start" for e in mine), node
        ends = [e for e in mine if e["event"] == "node_end"]
        assert ends and all("duration_ms" in e and e.get("status") for e in ends), node
    assert all(e["run_id"] == finished["run_id"] and e["ts"] and e["level"] for e in events)
    batch = [e for e in events if e["event"] == "node_end" and e["node"] == "extract_source_batches"]
    assert all(e.get("batch_id", "").startswith("b") and "item_count" in e for e in batch)
    calls = [e for e in events if e["event"] == "llm_call"]
    assert calls and all(e["key"] == "nvidia_mock_01" for e in calls)  # masked alias only
    text = "\n".join(lines) + (finished["dir"] / "logs/run.log").read_text()
    assert "mock-secret" not in text
    assert max(len(line) for line in lines) < 4_000  # no prompts or page bodies in logs
    assert finished["db"].scalar("SELECT COUNT(*) FROM events WHERE run_id=?", (finished["run_id"],)) == len(lines)


# =========================================================================== metrics vs ledger
def test_metrics_reconcile_with_the_ledger(finished):
    db, run_id = finished["db"], finished["run_id"]
    m = json.loads((finished["dir"] / "metrics/metrics.json").read_text())
    row = db.one("SELECT COUNT(*) AS n, SUM(prompt_tokens) AS p, SUM(output_tokens) AS o, SUM(thinking_tokens) AS t, "
                 "SUM(total_tokens) AS tot, SUM(status<>'success') AS failed FROM llm_calls WHERE run_id=?", (run_id,))
    totals = m["llm"]["totals"]
    assert (totals["attempts"], totals["prompt_tokens"], totals["output_tokens"], totals["thinking_tokens"],
            totals["total_tokens"], totals["failed"]) == (row["n"], row["p"], row["o"], row["t"], row["tot"], row["failed"])
    assert sum(g["total_tokens"] for g in m["llm"]["by_model"]) == row["tot"]
    assert sum(g["total_tokens"] for g in m["llm"]["by_node"]) == row["tot"]
    with open(finished["dir"] / "metrics/llm_calls.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == row["n"] and sum(int(r["total_tokens"]) for r in rows) == row["tot"]
    # failed attempts are in the ledger too, with flagged estimated tokens and recorded backoff
    assert row["failed"] >= 3 and totals["retries"] >= 3 and totals["backoff_s"] > 0
    failed = db.query("SELECT * FROM llm_calls WHERE run_id=? AND status<>'success'", (run_id,))
    assert {f["error_class"] for f in failed} >= {"rate_limit", "server"}
    assert all(f["token_source"] == "estimated" for f in failed if f["error_class"] in ("rate_limit", "server"))
    assert db.scalar("SELECT COUNT(*) FROM llm_calls WHERE run_id=? AND thinking_tokens>0", (run_id,)) > 0
    search = db.one("SELECT COUNT(*) AS n, SUM(result_count) AS r FROM search_calls WHERE run_id=? AND kind='search'", (run_id,))
    mine = [s for s in m["search"] if s["kind"] == "search"]
    assert sum(s["calls"] for s in mine) == search["n"] and sum(s["results"] for s in mine) == search["r"]
    node_names = [n["node"] for n in m["nodes"]]
    assert node_names == [n for n in NODE_ORDER if n in node_names] and len(node_names) == len(NODE_ORDER)


def test_cost_report_uses_snapshot_and_never_prices_gemma(finished):
    db, run_id = finished["db"], finished["run_id"]
    cost = metrics.cost_estimate(db, run_id)
    assert cost["snapshot_date"] == "2026-11-15"
    by_model = {r["model"]: r for r in cost["models"]}
    for model, row in by_model.items():
        if model.startswith("gemma"):
            assert row["usd"] is None and row["note"] == metrics.NO_PAID_RATE
    flash = by_model.get("gemini-3.5-flash-lite")
    if flash:
        expected = (flash["prompt_tokens"] * 0.30 + (flash["output_tokens"] + flash["thinking_tokens"]) * 2.50) / 1e6
        assert flash["usd"] == pytest.approx(expected, abs=1e-6)
    report = (finished["dir"] / "research_metrics.md").read_text()
    assert metrics.NO_PAID_RATE in report and "Comparison scenario only" in report and "2026-11-15" in report


def test_long_requests_route_to_flash_lite_and_small_to_gemma(finished):
    rows = finished["db"].query("SELECT route, model, estimated_input_tokens FROM llm_calls WHERE run_id=?", (finished["run_id"],))
    assert rows
    for r in rows:
        if r["estimated_input_tokens"] > 10_000:
            assert r["route"] == "long" and r["model"].startswith("nvidia/")
        else:
            assert r["route"] == "small" and r["model"].startswith("nvidia/")


# =========================================================================== batching + memory
def test_heavy_stages_run_in_bounded_batches_with_visible_cursors(base):
    cfg = small_cfg()
    perf = cfg.settings.performance
    perf.search_batch_size, perf.extraction_batch_size, perf.claims_batch_size, perf.quality_batch_size = 2, 3, 2, 4
    run_id, status = runner.run_and_wait(base, cfg)
    assert status in ("completed", "completed_with_warnings")
    db = runner.open_db(base)
    limits = {"search_provider_batches": 2, "extract_source_batches": 3, "evaluate_source_quality": 4, "write_chapter_batches": 1}
    for node, limit in limits.items():
        ends = db.query("SELECT item_count, batch_id FROM events WHERE run_id=? AND node=? AND event='node_end'", (run_id, node))
        assert len(ends) > 1, node  # more than one batch
        assert all((e["item_count"] or 0) <= limit for e in ends), node
        assert [e["batch_id"] for e in ends] == [f"b{i + 1}" for i in range(len(ends))]  # cursor advances one batch at a time
    # one claim-extraction request per source per batch, never more than the batch size in one node call
    per_batch = db.query("SELECT batch_id, COUNT(*) AS n FROM llm_calls WHERE run_id=? AND task_type='claims' GROUP BY batch_id", (run_id,))
    assert per_batch and max(r["n"] for r in per_batch) <= 2
    progress = json.loads(db.scalar("SELECT progress_json FROM runs WHERE id=?", (run_id,)))
    cursor = progress["cursors"]["extract_source_batches"]
    assert cursor["done"] == cursor["total"] > 0 and cursor["max_queue"] <= perf.extraction_concurrency
    assert set(progress["nodes_done"]) == set(NODE_ORDER)


def test_memory_monitor_reduces_then_restores_batches():
    perf = PerformanceSettings(ram_budget_mb=1000, extraction_batch_size=4, search_batch_size=6)
    rss = {"value": 100.0}
    monitor = MemoryMonitor(perf, rss_fn=lambda: rss["value"], sleep=lambda s: rss.__setitem__("value", 700.0), hold_seconds=2)
    assert monitor.check() == "ok" and monitor.limit("extract") == 4
    rss["value"] = 900.0  # above 85% of the budget
    assert monitor.check() == "reduced"  # concurrency halves, ingestion is held, memory drains
    assert monitor.limit("extract") == 2 and monitor.limit("search") == 3 and monitor.reductions == 1
    rss["value"] = 300.0
    monitor.check()
    assert monitor.limit("extract") == 4  # restored once pressure is gone
    stuck = MemoryMonitor(perf, rss_fn=lambda: 1500.0, sleep=lambda s: None, hold_seconds=2)
    assert stuck.check() == "over_budget" and stuck.limit("write") == 1


def test_ram_budget_pauses_the_run_without_dropping_sources(base):
    db = runner.open_db(base)
    run_id = runner.create_run(db, base, small_cfg())
    status = runner.execute_run(base, run_id, db=db, rss_fn=lambda: 10_000.0, sleep=lambda s: None)
    row = db.one("SELECT status, status_reason FROM runs WHERE id=?", (run_id,))
    assert status == "paused" and "memory" in row["status_reason"].lower()
    assert db.scalar("SELECT COUNT(*) FROM events WHERE run_id=? AND event='memory_budget_exceeded'", (run_id,)) >= 1
    status = runner.execute_run(base, run_id, db=db)  # normal memory again: resume and finish
    assert status in ("completed", "completed_with_warnings")
    pending = db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND selected=1 AND extraction_status='pending'", (run_id,))
    assert pending == 0 and db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND extraction_status='extracted'", (run_id,)) > 5
    assert max(success_counts(db, run_id).values()) == 1


# =========================================================================== failover + exhaustion
def two_key_pools() -> dict[str, KeyPool]:
    return {"google": KeyPool("google", [ApiKey("google_key_01", "google", "secret-a", "project-a"),
                                         ApiKey("google_key_02", "google", "secret-b", "project-b")])}


def test_run_fails_over_to_second_key_when_first_project_is_out_of_quota(base):
    def hook(req, api_key, n):
        if api_key == "secret-a":
            raise LLMError("rate_limit", "quota exceeded for project", 429)

    cfg = small_cfg()
    cfg.settings.llm.retries = 1
    run_id, status = runner.run_and_wait(base, cfg, transport=MockTransport(fault_hook=hook),
                                         pools={"nvidia": KeyPool("nvidia", [ApiKey("nvidia_key_01", "nvidia", "secret-a", "project-a"),
                                                                              ApiKey("nvidia_key_02", "nvidia", "secret-b", "project-b")])},
                                         providers=[MockSearchProvider()], sleep=lambda s: None)
    db = runner.open_db(base)
    assert status in ("completed", "completed_with_warnings")
    by_key = {r["key_alias"]: (r["ok"], r["bad"]) for r in db.query(
        "SELECT key_alias, SUM(status='success') AS ok, SUM(status<>'success') AS bad FROM llm_calls WHERE run_id=? GROUP BY key_alias", (run_id,))}
    assert by_key["nvidia_key_01"][0] == 0 and by_key["nvidia_key_01"][1] >= 2  # key A: model 1, then model 2
    assert by_key["nvidia_key_02"][0] > 20 and by_key["nvidia_key_02"][1] == 0
    first = db.query("SELECT key_alias, model FROM llm_calls WHERE run_id=? ORDER BY started_at, rowid LIMIT 5", (run_id,))
    assert [(r["key_alias"], r["model"]) for r in first[:5]] == [
        ("nvidia_key_01", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        ("nvidia_key_01", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        ("nvidia_key_02", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        ("nvidia_key_02", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        ("nvidia_key_02", "nvidia/nemotron-3.5-lightning-30b-a3b")]
    summary = (Path(db.scalar("SELECT run_dir FROM runs WHERE id=?", (run_id,))) / "run_summary.md").read_text()
    assert "nvidia_key_02" in summary and "secret-a" not in summary and "secret-b" not in summary


def test_provider_exhaustion_defers_unit_and_run_is_partial_then_retry_completes(base):
    broken = {"on": True}

    def hook(req, api_key, n):
        if broken["on"] and req.task_type == "write_section" and req.hints.get("chapter_no") == 2 and req.hints.get("section_no") == 1:
            raise LLMError("server", "model overloaded", 503)

    cfg = small_cfg()
    cfg.settings.llm.retries = 1
    cfg.settings.research.max_retry_rounds = 1
    db = runner.open_db(base)
    run_id = runner.create_run(db, base, cfg)
    kwargs = dict(transport=MockTransport(fault_hook=hook),
                  pools={"nvidia": KeyPool("nvidia", [ApiKey("nvidia_key_01", "nvidia", "secret-a", "project-a"),
                                                       ApiKey("nvidia_key_02", "nvidia", "secret-b", "project-b")])},
                  providers=[MockSearchProvider()], sleep=lambda s: None)
    status = runner.execute_run(base, run_id, db=db, **kwargs)
    run_dir = Path(db.scalar("SELECT run_dir FROM runs WHERE id=?", (run_id,)))
    assert status == "partial"  # never 'completed' while required content is missing
    item = db.one("SELECT * FROM work_items WHERE run_id=? AND item_id='write:02-01'", (run_id,))
    assert item["status"] == DEFERRED
    tried = json.loads(item["tried_json"])
    assert [(t["key"], t["model"]) for t in tried] == [
        ("nvidia_key_01", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        ("nvidia_key_02", "nvidia/nemotron-3.5-lightning-30b-a3b")]
    assert db.scalar("SELECT COUNT(*) FROM sections WHERE run_id=? AND status IN ('written','revised')", (run_id,)) == 5  # independent work continued
    book = (run_dir / "book.md").read_text()
    assert "Section not generated" in book and "# Chapter 3:" in book and "# References" in book
    summary = (run_dir / "run_summary.md").read_text()
    assert "`partial`" in summary and "write:02-01" in summary and DEFERRED in summary
    assert db.scalar("SELECT COUNT(*) FROM events WHERE run_id=? AND event='retry_deferred_sections'", (run_id,)) == 1  # automatic retry round ran
    before = success_counts(db, run_id)

    broken["on"] = False
    assert runner.retry_failed(db, base, run_id) >= 1
    status = runner.execute_run(base, run_id, db=db, **kwargs)
    assert status in ("completed", "completed_with_warnings")
    assert "Section not generated" not in (run_dir / "book.md").read_text()
    after = success_counts(db, run_id)
    assert after[("write_chapter_batches", "write:02-01")] == 1
    repeated = {k: v for k, v in after.items() if before.get(k, 0) and v != before[k]}
    assert repeated == {}  # finished units were not executed again
    assert db.scalar("SELECT COUNT(*) FROM search_calls WHERE run_id=? AND kind='search'", (run_id,)) == \
        db.scalar("SELECT COUNT(*) FROM queries WHERE run_id=?", (run_id,))  # no repeated searches


class DeadProvider(BaseProvider):
    name, label, key_provider, requires_key = "dead", "Dead provider", "dead", False
    capabilities = frozenset({"search"})

    def search(self, query, *, api_key, max_results, depth, filters, query_id) -> SearchResponse:
        raise SearchError("quota", "monthly credits exhausted", 432)


def test_search_exhaustion_is_reported_honestly(base):
    cfg = small_cfg()
    run_id, status = runner.run_and_wait(base, cfg, providers=[DeadProvider()], sleep=lambda s: None)
    db = runner.open_db(base)
    row = db.one("SELECT status, status_reason, run_dir FROM runs WHERE id=?", (run_id,))
    assert status == "failed" and "No usable sources" in row["status_reason"]
    assert not (Path(row["run_dir"]) / "book.md").exists()  # nothing was fabricated
    assert (Path(row["run_dir"]) / "run_summary.md").exists()
    assert db.scalar("SELECT COUNT(*) FROM search_calls WHERE run_id=? AND status<>'success'", (run_id,)) >= 1
    assert db.scalar("SELECT COUNT(*) FROM llm_calls WHERE run_id=? AND task_type='write_section'", (run_id,)) == 0


# =========================================================================== lifecycle
def test_duplicate_launch_is_prevented(base):
    db = runner.open_db(base)
    cfg = small_cfg()
    run_id = runner.create_run(db, base, cfg)
    with pytest.raises(runner.DuplicateRunError):
        runner.create_run(db, base, small_cfg(topic="  the ECONOMICS of urban   beekeeping "))
    with pytest.raises(runner.DuplicateRunError):  # concurrency limit (1 by default)
        runner.create_run(db, base, small_cfg(topic="A different topic entirely"))
    db.execute("UPDATE runs SET status='running', worker_pid=? WHERE id=?", (os.getpid(), run_id))
    assert runner.execute_run(base, run_id, db=db) == "running"  # a second worker refuses to run the same graph
    assert db.scalar("SELECT COUNT(*) FROM llm_calls WHERE run_id=?", (run_id,)) == 0
    assert runner.start(db, base, run_id) is None


def test_pause_resume_and_cancel(base):
    db = runner.open_db(base)
    run_id = runner.create_run(db, base, small_cfg())
    seen = {"n": 0}

    def pause_during_extraction(node, update):
        if node == "extract_source_batches" and not seen["n"]:
            seen["n"] += 1
            assert runner.request_pause(db, run_id)
            assert db.scalar("SELECT status FROM runs WHERE id=?", (run_id,)) == "pausing"

    assert runner.execute_run(base, run_id, db=db, on_node_end=pause_during_extraction) == "paused"
    pending = db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND selected=1 AND extraction_status='pending'", (run_id,))
    assert pending > 0 and db.scalar("SELECT finished_at FROM runs WHERE id=?", (run_id,)) is None

    def cancel_during_writing(node, update):
        if node == "write_chapter_batches":
            runner.request_cancel(db, run_id)

    db.execute("UPDATE runs SET worker_pid=? WHERE id=?", (os.getpid(), run_id))  # so cancel is routed to the "worker"
    assert runner.execute_run(base, run_id, db=db, on_node_end=cancel_during_writing) == "cancelled"
    assert db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND selected=1 AND extraction_status='pending'", (run_id,)) == 0
    assert db.scalar("SELECT COUNT(*) FROM sections WHERE run_id=? AND status='written'", (run_id,)) == 1
    assert runner.execute_run(base, run_id, db=db) == "cancelled"  # cancelled runs do not restart
    assert max(success_counts(db, run_id).values()) == 1


def test_resume_after_crash_does_not_duplicate_work(base):
    reference_id, _ = runner.run_and_wait(base, small_cfg(topic="Reference run for crash test"))
    db = runner.open_db(base)
    run_id = runner.create_run(db, base, small_cfg(topic="Reference run for crash test"))
    calls = {"n": 0}

    def crash(node, update):
        calls["n"] += 1
        if calls["n"] in (9, 23, 41):
            raise RuntimeError("simulated process crash")

    statuses = [runner.execute_run(base, run_id, db=db, on_node_end=crash) for _ in range(4)]
    assert statuses[:3] == ["failed"] * 3 and statuses[3] in ("completed", "completed_with_warnings")
    assert "simulated process crash" in "".join(r["error_message"] or "" for r in db.query(
        "SELECT error_message FROM events WHERE run_id=? AND event='run_failed'", (run_id,)))
    assert db.scalar("SELECT attempt FROM runs WHERE id=?", (run_id,)) == 4
    assert max(success_counts(db, run_id).values()) == 1  # no LLM unit ran twice
    for table in ("queries", "sources", "claims", "sections", "search_results"):
        ours = db.scalar(f"SELECT COUNT(*) FROM {table} WHERE run_id=?", (run_id,))
        assert ours == db.scalar(f"SELECT COUNT(*) FROM {table} WHERE run_id=?", (reference_id,)), table
    assert db.scalar("SELECT COUNT(*) FROM search_calls WHERE run_id=? AND kind='search'", (run_id,)) == \
        db.scalar("SELECT COUNT(*) FROM search_calls WHERE run_id=? AND kind='search'", (reference_id,))
    ref_dir, run_dir = (Path(db.scalar("SELECT run_dir FROM runs WHERE id=?", (rid,))) for rid in (reference_id, run_id))
    strip = lambda text: re.sub(r"\d{4}-\d\d-\d\dT[\d:]+Z|\d{4}-\d\d-\d\d", "", text)  # noqa: E731
    assert strip((run_dir / "book.md").read_text()) == strip((ref_dir / "book.md").read_text())


def test_killed_worker_process_is_detected_and_resumed(base):
    """True termination: SIGKILL the background worker mid-run, then resume from the checkpoint."""
    if not hasattr(signal, "SIGKILL"):
        pytest.skip("SIGKILL is not available on this platform (Windows)")
    db = runner.open_db(base)
    run_id = runner.create_run(db, base, small_cfg(mock_delay_s=0.08))
    pid = runner.launch_worker(base, run_id)
    deadline = time.time() + 60
    while time.time() < deadline and db.scalar("SELECT COUNT(*) FROM llm_calls WHERE run_id=?", (run_id,), 0) < 8:
        time.sleep(0.1)
    assert db.scalar("SELECT status FROM runs WHERE id=?", (run_id,)) == "running"
    assert runner.worker_alive(pid)
    os.kill(pid, signal.SIGKILL)
    runner._children[run_id].wait(timeout=10)
    assert runner.reconcile(db) == [run_id]
    row = db.one("SELECT status, status_reason FROM runs WHERE id=?", (run_id,))
    assert row["status"] == "paused" and "Resume" in row["status_reason"]
    done_before = db.scalar("SELECT COUNT(*) FROM llm_calls WHERE run_id=? AND status='success'", (run_id,))
    db.execute("UPDATE runs SET config_json=replace(config_json, '\"mock_delay_s\":0.08', '\"mock_delay_s\":0.0') WHERE id=?", (run_id,))
    assert runner.start(db, base, run_id)  # a fresh worker process resumes from the checkpoint
    deadline = time.time() + 90
    while time.time() < deadline and db.scalar("SELECT status FROM runs WHERE id=?", (run_id,)) in ("paused", "running"):
        time.sleep(0.2)
    assert db.scalar("SELECT status FROM runs WHERE id=?", (run_id,)) in ("completed", "completed_with_warnings")
    assert done_before >= 8 and max(success_counts(db, run_id).values()) == 1
    events = [r["status"] for r in db.query("SELECT status FROM events WHERE run_id=? AND event='run_session_start'", (run_id,))]
    assert events == ["start", "resume_from_checkpoint"]
    assert (Path(db.scalar("SELECT run_dir FROM runs WHERE id=?", (run_id,))) / "book.md").exists()


def test_delete_run_removes_files_and_rows(base):
    run_id, _ = runner.run_and_wait(base, small_cfg())
    db = runner.open_db(base)
    run_dir = Path(db.scalar("SELECT run_dir FROM runs WHERE id=?", (run_id,)))
    assert run_dir.exists()
    assert runner.delete_run(db, base, run_id)
    assert not run_dir.exists()
    for table in ("runs",) + runner.RUN_TABLES:
        column = "id" if table == "runs" else "run_id"
        assert db.scalar(f"SELECT COUNT(*) FROM {table} WHERE {column}=?", (run_id,)) == 0, table


# =========================================================================== exports + preflight
def test_pdf_export_has_outline_links_and_requested_paper(finished, tmp_path):
    import pymupdf

    with pymupdf.open(str(finished["dir"] / "book.pdf")) as doc:
        assert len(doc) >= 8
        toc = [entry[1] for entry in doc.get_toc()]
        assert any(t.startswith("Chapter 1:") for t in toc) and "References" in toc
        assert abs(doc[0].rect.width - 420) < 2  # A5
        internal = [link for page in doc for link in page.get_links() if link["kind"] == pymupdf.LINK_GOTO]
        assert len(internal) > 10  # contents and citation links work inside the PDF
        text = "".join(page.get_text() for page in doc)
    assert "MOCK" in text and "References" in text
    out = tmp_path / "a4.pdf"
    pages = export_pdf(finished["dir"] / "book.md", out, "A4", "Test")
    with pymupdf.open(str(out)) as doc:
        assert len(doc) == pages and abs(doc[0].rect.width - 595) < 2
    assert "<a id=" not in strip_anchors((finished["dir"] / "book.md").read_text())


def test_markdown_is_canonical_when_pdf_is_disabled(base):
    run_id, status = runner.run_and_wait(base, small_cfg(pdf_export=False))
    run_dir = Path(runner.open_db(base).scalar("SELECT run_dir FROM runs WHERE id=?", (run_id,)))
    assert status in ("completed", "completed_with_warnings")
    assert (run_dir / "book.md").exists() and not (run_dir / "book.pdf").exists()


def test_preflight_validates_configuration_without_generation_calls(base):
    db = runner.open_db(base)
    assert passed(run_preflight(db, base, small_cfg()))  # mock mode needs no keys
    live = small_cfg()
    live.mode = "live"
    live.settings.llm.long_models = ["nvidia/nemotron-3.5-lightning-30b-a3b", "nvidia/missing-model"]
    live.settings.llm.small_models = ["nvidia/small-model"]
    checks = run_preflight(db, base, live)
    assert not passed(checks)
    failing = {c.name for c in checks if c.status == FAIL}
    assert "NVIDIA NIM API keys" in failing and any(n.startswith("Search") for n in failing)

    class Probe:
        name, is_mock = "probe", True
        generated = 0

        def generate(self, *a, **k):
            Probe.generated += 1
            raise AssertionError("preflight must not generate")

        def model_info(self, api_key, model):
            if model == "nvidia/missing-model":
                raise LLMError("not_found", "model not found", 404)
            return {"name": model, "input_token_limit": 123_456, "output_token_limit": 4_096, "supported_actions": ["generateContent"]}

    pool = KeyPool("nvidia", [ApiKey("nvidia_key_01", "nvidia", "secret-a", "project-a"),
                              ApiKey("nvidia_key_02", "nvidia", "secret-b", "project-b")])
    results = {c.name: c for c in check_models(db, live, pool, Probe())}
    assert results["Model nvidia/nemotron-3.5-lightning-30b-a3b"].status == OK and "123,456" in results["Model nvidia/nemotron-3.5-lightning-30b-a3b"].detail
    assert results["Model nvidia/missing-model"].status == FAIL
    assert results["Model nvidia/small-model"].status == OK and Probe.generated == 0
    assert "Long-context pool (> threshold)" not in results  # one working model keeps the pool usable


def test_reused_pid_is_not_mistaken_for_a_live_worker(base):
    """Container restarts and reboots reuse PIDs: a process born after the last heartbeat is not the worker."""
    db = runner.open_db(base)
    run_id = runner.create_run(db, base, small_cfg())
    me = os.getpid()
    # A genuine worker: it started before the heartbeat it wrote.
    assert runner.worker_alive(me, time.time())
    assert runner.worker_alive(me)                       # no heartbeat known -> plain existence check
    # The same PID number, but the recorded heartbeat predates this process -> an unrelated process.
    stale = psutil.Process(me).create_time() - 3600
    assert not runner.worker_alive(me, stale)
    db.execute("UPDATE runs SET status='running', worker_pid=?, heartbeat_at=? WHERE id=?", (me, stale, run_id))
    assert runner.reconcile(db) == [run_id]
    row = db.one("SELECT status, worker_pid, status_reason FROM runs WHERE id=?", (run_id,))
    assert row["status"] == "paused" and row["worker_pid"] is None and "Resume" in row["status_reason"]
    assert runner.start(db, base, run_id)                # ...and it can be resumed
    runner._children[run_id].wait(timeout=120)
    assert db.scalar("SELECT status FROM runs WHERE id=?", (run_id,)) in ("completed", "completed_with_warnings")
