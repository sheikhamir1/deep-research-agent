"""Durable token / call ledger. One row per dispatched request - including failed attempts."""

from __future__ import annotations

from typing import Any, Optional

from deep_research.storage.db import Database

COLUMNS = (
    "call_id", "run_id", "node", "task_type", "batch_id", "item_id", "route", "model", "key_alias",
    "project_group", "attempt", "started_at", "ended_at", "duration_ms", "status", "error_class",
    "http_status", "retryable", "backoff_s", "estimated_input_tokens", "prompt_tokens", "output_tokens",
    "thinking_tokens", "total_tokens", "token_source", "is_mock",
)


class Ledger:
    def __init__(self, db: Optional[Database], run_id: str = "", is_mock: bool = False) -> None:
        self.db = db
        self.run_id = run_id
        self.is_mock = is_mock
        self.rows: list[dict[str, Any]] = []  # only used when no database is attached (unit tests)

    def record(self, **row: Any) -> None:
        row.setdefault("run_id", self.run_id)
        row.setdefault("is_mock", int(self.is_mock))
        row.setdefault("backoff_s", 0.0)
        row["retryable"] = int(bool(row.get("retryable")))
        if self.db is None:
            self.rows.append(row)
            return
        self.db.execute(
            f"INSERT INTO llm_calls({', '.join(COLUMNS)}) VALUES({', '.join('?' * len(COLUMNS))})",
            [row.get(c) for c in COLUMNS])

    def set_backoff(self, call_id: str, seconds: float) -> None:
        if self.db is None:
            for r in self.rows:
                if r["call_id"] == call_id:
                    r["backoff_s"] = seconds
            return
        self.db.execute("UPDATE llm_calls SET backoff_s=? WHERE call_id=?", (seconds, call_id))
