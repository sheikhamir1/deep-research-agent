"""Structured per-run event logging.

Each event goes to three places: ``logs/events.jsonl`` (machine-filterable), ``logs/run.log``
(human-readable) and the ``events`` table (what Streamlit polls). Credentials, full prompts,
scraped pages and manuscript text are never logged - only short summaries.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Optional

import structlog

from deep_research.storage.db import Database
from deep_research.utils.text import redact, truncate, utcnow

MAX_FIELD_CHARS = 600


class EventLogger:
    def __init__(self, run_id: str, logs_dir: Optional[Path] = None, db: Optional[Database] = None,
                 known_secrets: tuple[str, ...] = ()) -> None:
        self.run_id = run_id
        self.db = db
        self.known_secrets = tuple(s for s in known_secrets if s)
        self._lock = threading.Lock()
        self._jsonl = self._text = None
        if logs_dir is not None:
            logs_dir.mkdir(parents=True, exist_ok=True)
            self._jsonl = open(logs_dir / "events.jsonl", "a", encoding="utf-8", buffering=1)
            self._text = open(logs_dir / "run.log", "a", encoding="utf-8", buffering=1)
        # structlog renders the JSON line; the processor chain guarantees redaction happens first.
        self._render = structlog.wrap_logger(
            _Collector(), processors=[self._scrub, structlog.processors.JSONRenderer(sort_keys=False)]
        )

    def _clean(self, value: Any) -> Any:
        if isinstance(value, str):
            return truncate(redact(value, self.known_secrets), MAX_FIELD_CHARS)
        if isinstance(value, dict):
            return {k: self._clean(v) for k, v in list(value.items())[:40]}
        if isinstance(value, (list, tuple)):
            return [self._clean(v) for v in list(value)[:40]]
        return value

    def _scrub(self, _logger: Any, _name: str, event_dict: dict[str, Any]) -> dict[str, Any]:
        return {k: self._clean(v) for k, v in event_dict.items() if v not in (None, "")}

    def emit(self, event: str, *, level: str = "info", node: str = "", batch_id: str = "",
             item_count: Optional[int] = None, status: str = "", duration_ms: Optional[int] = None,
             summary: str = "", error_class: str = "", error_message: str = "", **data: Any) -> None:
        ts = utcnow()
        summary = truncate(redact(summary, self.known_secrets), MAX_FIELD_CHARS)
        error_message = truncate(redact(error_message, self.known_secrets), MAX_FIELD_CHARS)
        data = self._clean(data)
        line = self._render.msg(
            event, ts=ts, run_id=self.run_id, level=level, node=node, batch_id=batch_id,
            item_count=item_count, status=status, duration_ms=duration_ms, summary=summary,
            error_class=error_class, error_message=error_message, **data,
        )
        human = f"{level.upper():7s} [{node or '-'}] {event}"
        for label, val in (("batch", batch_id), ("items", item_count), ("status", status), ("ms", duration_ms)):
            if val not in (None, ""):
                human += f" {label}={val}"
        # surface model + token usage for LLM calls (from **data)
        model = data.get("model")
        if model:
            human += f" model={model}"
        key_alias = data.get("key")
        if key_alias:
            human += f" key={key_alias}"
        in_t = data.get("prompt_tokens")
        out_t = data.get("output_tokens")
        think_t = data.get("thinking_tokens")
        if in_t is not None or out_t is not None:
            human += f" in_tokens={in_t if in_t is not None else 0} out_tokens={out_t if out_t is not None else 0}"
            if think_t:
                human += f" think_tokens={think_t}"
        if summary:
            human += f" | {summary}"
        if error_class or error_message:
            human += f" | ERROR {error_class}: {error_message}"
        with self._lock:
            if self._jsonl:
                self._jsonl.write(line + "\n")
            if self._text:
                self._text.write(human + "\n")
            if self.db is not None:
                self.db.execute(
                    "INSERT INTO events(run_id, ts, level, node, event, batch_id, item_count, status, "
                    "duration_ms, summary, error_class, error_message, data_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (self.run_id, ts, level, node, event, batch_id, item_count, status, duration_ms,
                     summary, error_class, error_message, json.dumps(data, default=str) if data else None),
                )

    def warning(self, event: str, **kw: Any) -> None:
        self.emit(event, level="warning", **kw)

    def error(self, event: str, **kw: Any) -> None:
        self.emit(event, level="error", **kw)

    def close(self) -> None:
        with self._lock:
            for fh in (self._jsonl, self._text):
                if fh:
                    fh.flush()
                    fh.close()
            self._jsonl = self._text = None


class _Collector:
    """Minimal structlog sink: returns the rendered line to the caller."""

    def msg(self, line: str) -> str:
        return line

    info = warning = error = debug = msg
