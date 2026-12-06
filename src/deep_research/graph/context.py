"""RunContext: the dependencies a node needs (DB, routers, index, logger), built once per worker.

Also owns the *work item* bookkeeping that makes every node idempotent: an LLM result is
persisted before the node advances, and a finished item is never dispatched again.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Optional, Union

from pydantic import BaseModel

from deep_research.llm.ledger import Ledger
from deep_research.llm.mock_transport import MockTransport
from deep_research.llm.registry import ModelRegistry
from deep_research.llm.router import (ContextOverflow, LLMBackend, LLMPermanentError, LLMRouter, LLMTask, ProviderExhausted)
from deep_research.llm.transport import GoogleGenAITransport, LLMTransport, NvidiaTransport
from deep_research.observability.logging import EventLogger
from deep_research.observability.memory import MemoryMonitor
from deep_research.prompts import SYSTEM_RULES
from deep_research.retrieval.lexical import ChunkIndex
from deep_research.retrieval.retriever import EvidenceRetriever
from deep_research.schemas.settings import RunConfig
from deep_research.search.base import SearchProvider
from deep_research.search.router import SearchRouter, build_providers
from deep_research.storage.db import Database
from deep_research.storage.secrets import SecretStore
from deep_research.storage.settings_store import get_kv
from deep_research.utils.keypool import ApiKey, KeyPool, load_pool
from deep_research.utils.paths import RunPaths
from deep_research.utils.text import utcnow

DEFERRED = "deferred_provider_exhausted"
PromptSource = Union[str, Callable[[float], str]]


class WorkItems:
    """Tracked units of work: (run_id, node, item_id) with status, result and attempts."""

    def __init__(self, db: Database, run_id: str) -> None:
        self.db, self.run_id = db, run_id

    def ensure(self, node: str, item_ids: list[str], batch_id: str = "") -> None:
        self.db.executemany(
            "INSERT OR IGNORE INTO work_items(run_id, node, item_id, batch_id, status, updated_at) VALUES(?,?,?,?,'pending',?)",
            [(self.run_id, node, i, batch_id, utcnow()) for i in item_ids])

    def get(self, node: str, item_id: str) -> Any:
        return self.db.one("SELECT * FROM work_items WHERE run_id=? AND node=? AND item_id=?",
                           (self.run_id, node, item_id))

    def pending(self, node: str, limit: int, prefix: str = "") -> list[str]:
        rows = self.db.query(
            "SELECT item_id FROM work_items WHERE run_id=? AND node=? AND status='pending' AND item_id LIKE ? "
            "ORDER BY rowid LIMIT ?", (self.run_id, node, prefix + "%", limit))
        return [r["item_id"] for r in rows]

    def start(self, node: str, item_id: str, batch_id: str = "") -> None:
        self.db.execute("UPDATE work_items SET attempts=attempts+1, batch_id=?, updated_at=? "
                        "WHERE run_id=? AND node=? AND item_id=?", (batch_id, utcnow(), self.run_id, node, item_id))

    def done(self, node: str, item_id: str, result: Any = None, result_path: Optional[str] = None) -> None:
        self.db.execute(
            "UPDATE work_items SET status='done', result_json=?, result_path=?, error='', updated_at=? "
            "WHERE run_id=? AND node=? AND item_id=?",
            (json.dumps(result) if result is not None else None, result_path, utcnow(), self.run_id, node, item_id))

    def fail(self, node: str, item_id: str, status: str, error: str, tried: Optional[list[dict[str, Any]]] = None) -> None:
        self.db.execute(
            "UPDATE work_items SET status=?, error=?, tried_json=?, updated_at=? WHERE run_id=? AND node=? AND item_id=?",
            (status, error[:400], json.dumps(tried or []), utcnow(), self.run_id, node, item_id))

    def counts(self, node: Optional[str] = None) -> dict[str, int]:
        sql = "SELECT status, COUNT(*) AS n FROM work_items WHERE run_id=?" + (" AND node=?" if node else "") + " GROUP BY status"
        rows = self.db.query(sql, (self.run_id, node) if node else (self.run_id,))
        out = {"pending": 0, "done": 0, "failed": 0, DEFERRED: 0}
        out.update({r["status"]: r["n"] for r in rows})
        return out

    def unfinished(self, node: Optional[str] = None) -> list[Any]:
        sql = "SELECT node, item_id, status, error, tried_json FROM work_items WHERE run_id=? AND status NOT IN ('done','pending')"
        params: tuple = (self.run_id,)
        if node:
            sql += " AND node=?"
            params += (node,)
        return self.db.query(sql + " ORDER BY rowid", params)

    def reset_unfinished(self, node: Optional[str] = None, prefix: str = "") -> int:
        sql = ("UPDATE work_items SET status='pending', error='' WHERE run_id=? AND status NOT IN ('done','pending') "
               "AND item_id LIKE ?")
        params: tuple = (self.run_id, prefix + "%")
        if node:
            sql += " AND node=?"
            params += (node,)
        return self.db.execute(sql, params).rowcount


class RunContext:
    def __init__(self, db: Database, run_id: str, cfg: RunConfig, paths: RunPaths, events: EventLogger,
                 llm: LLMRouter, search: SearchRouter, index: ChunkIndex, retriever: EvidenceRetriever,
                 memory: MemoryMonitor, semantic: Any = None, semantic_status: Optional[dict[str, Any]] = None) -> None:
        self.db, self.run_id, self.cfg, self.paths, self.events = db, run_id, cfg, paths, events
        self.llm, self.search, self.index, self.retriever, self.memory = llm, search, index, retriever, memory
        self.semantic = semantic
        self.semantic_status = semantic_status or {"enabled": False, "available": False, "detail": "disabled"}
        self.items = WorkItems(db, run_id)
        self.settings = cfg.settings
        self.is_mock = cfg.mode == "mock"
        self.session_started = time.time()
        self._sources_text_cache: dict[str, str] = {}

    # ------------------------------------------------------------------ run-level helpers
    def control(self) -> str:
        return str(self.db.scalar("SELECT control_request FROM runs WHERE id=?", (self.run_id,), "") or "")

    def request_pause(self, reason: str) -> None:
        self.db.execute("UPDATE runs SET control_request='pause', status_reason=? WHERE id=? AND control_request=''",
                        (reason, self.run_id))

    def progress(self, **values: Any) -> None:
        row = self.db.one("SELECT progress_json FROM runs WHERE id=?", (self.run_id,))
        data = json.loads(row["progress_json"] or "{}") if row else {}
        data.update(values)
        self.db.execute("UPDATE runs SET progress_json=?, updated_at=? WHERE id=?",
                        (json.dumps(data, default=str), utcnow(), self.run_id))

    def issue(self, kind: str, ref: str, message: str, severity: str = "warning") -> None:
        """Record a disclosed limitation (deduplicated). Shown in the UI, the book and the summary."""
        self.db.execute("INSERT OR IGNORE INTO run_issues(run_id, kind, severity, ref, message, ts) VALUES(?,?,?,?,?,?)",
                        (self.run_id, kind, severity, ref, message[:500], utcnow()))

    def clear_issue(self, kind: str, ref: str) -> None:
        self.db.execute("DELETE FROM run_issues WHERE run_id=? AND kind=? AND ref=?", (self.run_id, kind, ref))

    def source_text(self, source_id: str, max_chars: int = 400_000) -> str:
        """Read one stored source snapshot from disk (bounded; tiny LRU of the last few)."""
        if source_id in self._sources_text_cache:
            return self._sources_text_cache[source_id]
        row = self.db.one("SELECT storage_path FROM sources WHERE run_id=? AND source_id=?", (self.run_id, source_id))
        text = ""
        if row and row["storage_path"]:
            path = self.paths.root / row["storage_path"]
            if path.exists():
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read(max_chars)
        if len(self._sources_text_cache) >= 4:
            self._sources_text_cache.pop(next(iter(self._sources_text_cache)))
        self._sources_text_cache[source_id] = text
        return text

    # ------------------------------------------------------------------ idempotent LLM helpers
    def _call(self, node: str, item_id: str, task_type: str, prompt: PromptSource, schema: Optional[type[BaseModel]],
              batch_id: str, hints: Optional[dict[str, Any]], quality: str, route: str,
              max_output_tokens: Optional[int]) -> Any:
        self.items.ensure(node, [item_id], batch_id)
        self.items.start(node, item_id, batch_id)
        scales = (1.0, 0.5, 0.25) if callable(prompt) else (1.0,)
        for i, scale in enumerate(scales):
            text = prompt(scale) if callable(prompt) else prompt
            task = LLMTask(task_type=task_type, prompt=text, system=SYSTEM_RULES, node=node, schema=schema,
                           max_output_tokens=max_output_tokens, route_hint=route, quality=quality,
                           run_id=self.run_id, batch_id=batch_id, item_id=item_id, hints=hints or {})
            try:
                return self.llm.run(task)
            except ContextOverflow as exc:
                # Never resend the same oversized payload: rebuild it with less evidence, re-count, resubmit.
                self.events.warning("context_overflow", node=node, batch_id=batch_id, summary=str(exc)[:200],
                                    item_id=item_id, next_scale=scales[i + 1] if i + 1 < len(scales) else None)
                if i + 1 == len(scales):
                    self.items.fail(node, item_id, "failed", f"context overflow: {exc}")
                    self.issue("failed_unit", f"{node}:{item_id}", "Request exceeded the model context even after "
                               "reducing evidence; unit skipped.", "error")
                    return None
            except ProviderExhausted as exc:
                self.items.fail(node, item_id, DEFERRED, exc.last_error, exc.tried)
                self.issue("deferred_unit", f"{node}:{item_id}",
                           "All configured key/model pairs failed for this unit; it was deferred, not invented. "
                           "Use 'Retry failed units' to run it again.", "error")
                self.events.error("unit_deferred", node=node, batch_id=batch_id, status=DEFERRED,
                                  error_class="ProviderExhausted", error_message=exc.last_error, item_id=item_id,
                                  tried=[{k: v for k, v in t.items()} for t in exc.tried][:12])
                return None
            except LLMPermanentError as exc:
                self.items.fail(node, item_id, "failed", str(exc))
                self.issue("failed_unit", f"{node}:{item_id}", f"Permanent provider error: {str(exc)[:200]}", "error")
                self.events.error("unit_failed", node=node, batch_id=batch_id, status="failed",
                                  error_class="LLMPermanentError", error_message=str(exc), item_id=item_id)
                return None
        return None

    def llm_json(self, node: str, item_id: str, task_type: str, schema: type[BaseModel], prompt: PromptSource, *,
                 batch_id: str = "", hints: Optional[dict[str, Any]] = None, quality: str = "standard",
                 route: str = "auto", max_output_tokens: Optional[int] = None) -> Optional[BaseModel]:
        """Structured call. Returns the cached result if this item already completed; None if deferred/failed."""
        row = self.items.get(node, item_id)
        if row is not None:
            if row["status"] == "done" and row["result_json"]:
                return schema.model_validate_json(row["result_json"])
            if row["status"] not in ("pending", "done"):
                return None  # deferred/failed earlier: only an explicit retry resets it
        result = self._call(node, item_id, task_type, prompt, schema, batch_id, hints, quality, route, max_output_tokens)
        if result is None:
            return None
        self.items.done(node, item_id, result=result.parsed.model_dump())  # persist before advancing
        self.clear_issue("deferred_unit", f"{node}:{item_id}")
        return result.parsed

    def llm_text(self, node: str, item_id: str, task_type: str, prompt: PromptSource, out_path: Path, *,
                 batch_id: str = "", hints: Optional[dict[str, Any]] = None, quality: str = "standard",
                 route: str = "auto", max_output_tokens: Optional[int] = None) -> Optional[str]:
        """Free-text call whose raw output is stored as a file (never in the DB or graph state)."""
        row = self.items.get(node, item_id)
        if row is not None:
            if row["status"] == "done" and row["result_path"] and (self.paths.root / row["result_path"]).exists():
                return (self.paths.root / row["result_path"]).read_text(encoding="utf-8")
            if row["status"] not in ("pending", "done"):
                return None
        result = self._call(node, item_id, task_type, prompt, None, batch_id, hints, quality, route, max_output_tokens)
        if result is None:
            return None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result.text, encoding="utf-8")
        self.items.done(node, item_id, result_path=self.paths.rel(out_path))
        self.clear_issue("deferred_unit", f"{node}:{item_id}")
        return result.text

    def close(self) -> None:
        for closer in (self.llm.close, self.index.close, self.events.close, self.db.close):
            try:
                if closer:
                    closer()
            except Exception:
                pass


def build_context(db: Database, run_id: str, base_dir: Path, *, transport: Optional[LLMTransport] = None,
                  providers: Optional[list[SearchProvider]] = None, pools: Optional[dict[str, KeyPool]] = None,
                  sleep: Optional[Callable[[float], None]] = None, embeddings: Any = None,
                  rss_fn: Optional[Callable[[], float]] = None) -> RunContext:
    """Wire up everything for one run. Tests inject fake transports/providers/pools here."""
    row = db.one("SELECT * FROM runs WHERE id=?", (run_id,))
    if row is None:
        raise KeyError(f"unknown run {run_id}")
    cfg = RunConfig.model_validate_json(row["config_json"])
    paths = RunPaths(Path(row["run_dir"])).ensure()
    is_mock = cfg.mode == "mock"
    secrets = SecretStore(base_dir)

    if pools is None:
        if is_mock:
            pools = {"nvidia": KeyPool("nvidia", [ApiKey("nvidia_mock_01", "nvidia", "mock-secret", "mock-project")]),
                     "tavily": KeyPool("tavily", []), "google_cse": KeyPool("google_cse", [])}
        else:
            pools = {name: load_pool(db, secrets, name) for name in ("tavily", "google_cse", "nvidia")}
    known_secrets = tuple(k.secret for pool in pools.values() for k in pool.keys if k.secret and not is_mock)
    events = EventLogger(run_id, paths.logs, db, known_secrets)

    def abort_check() -> bool:
        return db.scalar("SELECT control_request FROM runs WHERE id=?", (run_id,), "") == "cancel"

    if transport is None:
        if is_mock:
            transports = {"nvidia": MockTransport(delay_s=cfg.mock_delay_s, faults=cfg.mock_faults)}
        else:
            transports = {"nvidia": NvidiaTransport()}
    else:
        transports = {"nvidia": transport}
    no_wait = is_mock or all(getattr(t, "is_mock", False) for t in transports.values())
    real_sleep = sleep or ((lambda s: None) if no_wait else time.sleep)
    registry = ModelRegistry()
    if not no_wait:
        for model, lim in (get_kv(db, "model_limits", {}) or {}).items():
            registry.update(model, input_token_limit=lim.get("input_token_limit"),
                            output_token_limit=lim.get("output_token_limit"))
    # Build LLM backends: NVIDIA ONLY. Google is never used (fallback disabled by design).
    backends = []
    llm_cfg = cfg.settings.llm
    nvidia_pool = pools.get("nvidia")
    if nvidia_pool is not None and (is_mock or nvidia_pool.usable()):
        backends.append(LLMBackend(provider="nvidia", pool=nvidia_pool,
                                   transport=transports.get("nvidia", transport or NvidiaTransport()),
                                   long_model_ids=list(llm_cfg.long_models),
                                   small_model_ids=list(llm_cfg.small_models),
                                   high_quality_model=llm_cfg.high_quality_small_model))
    if not backends:
        # last resort: use the nvidia pool even if empty (will fail cleanly, never silently use Google)
        np = pools.get("nvidia") or KeyPool("nvidia", [])
        backends.append(LLMBackend(provider="nvidia", pool=np,
                                   transport=transports.get("nvidia", transport or NvidiaTransport()),
                                   long_model_ids=list(llm_cfg.long_models),
                                   small_model_ids=list(llm_cfg.small_models),
                                   high_quality_model=llm_cfg.high_quality_small_model))
    transport0 = backends[0].transport if backends else (transport or NvidiaTransport())
    llm = LLMRouter(cfg.settings.llm, pool=None, transport=transport0, registry=registry,
                    ledger=Ledger(db, run_id, is_mock=no_wait), events=events, sleep=real_sleep,
                    abort_check=abort_check, pace=not no_wait, backends=backends)
    if providers is None:
        providers = build_providers(cfg.settings.search, cfg.mode)
    search = SearchRouter(cfg.settings.search, providers, pools, db=db, run_id=run_id, events=events,
                          sleep=real_sleep, is_mock=is_mock)
    index = ChunkIndex(paths.chunk_index)

    semantic = None
    status: dict[str, Any] = {"enabled": cfg.settings.retrieval.semantic_enabled, "available": False,
                              "model": cfg.settings.retrieval.embedding_model, "detail": "disabled by user"}
    if cfg.settings.retrieval.semantic_enabled:
        from deep_research.retrieval import semantic as sem

        ok, detail = (True, "injected embeddings") if embeddings is not None else sem.check_ollama(cfg.settings.retrieval)
        status["detail"] = detail
        if ok:
            try:
                semantic = sem.SemanticIndex(cfg.settings.retrieval, base_dir / "vector_store", run_id, embeddings)
                status["available"] = True
            except Exception as exc:  # missing optional packages etc. -> lexical fallback, clearly reported
                status["detail"] = f"semantic retrieval unavailable ({type(exc).__name__}: {exc}); using lexical retrieval"
        if not status["available"]:
            events.warning("semantic_retrieval_unavailable", node="setup", summary=status["detail"])
    memory = MemoryMonitor(cfg.settings.performance, events, sleep=real_sleep, **({"rss_fn": rss_fn} if rss_fn else {}))
    return RunContext(db, run_id, cfg, paths, events, llm, search, index, EvidenceRetriever(index, semantic),
                      memory, semantic, status)
