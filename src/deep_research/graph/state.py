"""LangGraph state: operational data only.

IDs, cursors, counters, small flags and artifact paths. Never scraped text, vectors,
chapter text or the manuscript - those live in files and SQLite, referenced by ID.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict


def merge(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    return {**(left or {}), **(right or {})}


class ResearchState(TypedDict, total=False):
    run_id: str
    last_node: str
    control: str                              # "" | "pause" | "cancel"
    pause_reason: str
    resume_to: str                            # node to run after a pause
    blocked: str                              # why a required step could not complete (=> partial)
    iteration: int                            # research-loop iteration
    gaps_remaining: bool
    stop_reason: str                          # why the search phase stopped
    more: Annotated[dict[str, bool], merge]   # node -> more batches pending
    cursors: Annotated[dict[str, Any], merge]  # node -> {"batch", "done", "total", "failed"}
    counters: Annotated[dict[str, Any], merge]
    retry_rounds: Annotated[dict[str, int], merge]
    artifacts: Annotated[dict[str, str], merge]
    final_status: str
    final_reason: str


NODE_ORDER = [
    "intake_and_validate", "scope_topic", "build_research_plan", "generate_search_queries",
    "search_provider_batches", "normalize_deduplicate_results", "extract_source_batches",
    "evaluate_source_quality", "build_evidence_and_claim_ledger", "research_gap_check",
    "create_book_outline", "allocate_chapter_budgets", "write_chapter_batches",
    "verify_chapters_and_citations", "resolve_revisions", "compile_book_and_references",
    "final_quality_audit", "generate_metrics_and_run_summary",
]
FINAL_NODE = "generate_metrics_and_run_summary"
PAUSE_NODE = "pause_gate"
MAX_STATE_BYTES = 64_000  # tests assert the checkpointed state stays far below this
