"""SQLite persistence with a versioned schema (``PRAGMA user_version``).

The database holds metadata, queue state, ledgers and paths/hashes only.
Extracted page text and generated Markdown are files under the run directory.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

MIGRATIONS: dict[int, str] = {
    1: """
    CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_at TEXT);

    -- API key METADATA only. The secret lives in the OS keyring / encrypted file.
    CREATE TABLE api_keys (
        alias TEXT PRIMARY KEY, provider TEXT NOT NULL, label TEXT DEFAULT '', masked TEXT DEFAULT '',
        project_group TEXT DEFAULT '', enabled INTEGER DEFAULT 1, source TEXT DEFAULT 'ui',
        status TEXT DEFAULT 'untested', cooldown_until REAL DEFAULT 0, request_count INTEGER DEFAULT 0,
        error_count INTEGER DEFAULT 0, last_error TEXT DEFAULT '', last_used_at TEXT, created_at TEXT);

    CREATE TABLE runs (
        id TEXT PRIMARY KEY, topic TEXT NOT NULL, mode TEXT NOT NULL, status TEXT NOT NULL,
        status_reason TEXT DEFAULT '', config_json TEXT NOT NULL, run_dir TEXT NOT NULL,
        attempt INTEGER DEFAULT 1, current_node TEXT DEFAULT '', control_request TEXT DEFAULT '',
        worker_pid INTEGER, heartbeat_at REAL DEFAULT 0, progress_json TEXT DEFAULT '{}',
        search_stop_reason TEXT DEFAULT '', created_at TEXT, started_at TEXT, finished_at TEXT,
        updated_at TEXT, elapsed_s REAL DEFAULT 0);

    CREATE TABLE events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, ts TEXT NOT NULL, level TEXT,
        node TEXT, event TEXT, batch_id TEXT, item_count INTEGER, status TEXT, duration_ms INTEGER,
        summary TEXT, error_class TEXT, error_message TEXT, data_json TEXT);
    CREATE INDEX idx_events_run ON events(run_id, id);

    -- Every unit of LLM work is a tracked item, so a resumed graph never repeats finished work.
    CREATE TABLE work_items (
        run_id TEXT NOT NULL, node TEXT NOT NULL, item_id TEXT NOT NULL, batch_id TEXT DEFAULT '',
        status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER DEFAULT 0, result_json TEXT,
        result_path TEXT, error TEXT DEFAULT '', tried_json TEXT DEFAULT '[]', updated_at TEXT,
        PRIMARY KEY (run_id, node, item_id));

    -- Token / call ledger: one row per dispatched request, including failed attempts.
    CREATE TABLE llm_calls (
        call_id TEXT PRIMARY KEY, run_id TEXT, node TEXT, task_type TEXT, batch_id TEXT, item_id TEXT,
        route TEXT, model TEXT, key_alias TEXT, project_group TEXT, attempt INTEGER,
        started_at TEXT, ended_at TEXT, duration_ms INTEGER, status TEXT, error_class TEXT,
        http_status INTEGER, retryable INTEGER, backoff_s REAL DEFAULT 0, estimated_input_tokens INTEGER,
        prompt_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0, thinking_tokens INTEGER DEFAULT 0,
        total_tokens INTEGER DEFAULT 0, token_source TEXT DEFAULT 'estimated', is_mock INTEGER DEFAULT 0);
    CREATE INDEX idx_llm_run ON llm_calls(run_id, node);

    CREATE TABLE search_calls (
        id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, node TEXT, provider TEXT, key_alias TEXT,
        query_id TEXT, max_results INTEGER, result_count INTEGER, duration_ms INTEGER, status TEXT,
        http_status INTEGER, error TEXT, credits REAL, kind TEXT DEFAULT 'search', ts TEXT,
        is_mock INTEGER DEFAULT 0);
    CREATE INDEX idx_search_run ON search_calls(run_id);

    CREATE TABLE subtopics (
        run_id TEXT, subtopic_id TEXT, title TEXT, description TEXT, facet TEXT, questions_json TEXT,
        PRIMARY KEY (run_id, subtopic_id));

    CREATE TABLE queries (
        run_id TEXT, query_id TEXT, subtopic_id TEXT, text TEXT, norm TEXT, purpose TEXT,
        iteration INTEGER DEFAULT 0, status TEXT DEFAULT 'pending', provider TEXT DEFAULT '',
        result_count INTEGER DEFAULT 0, error TEXT DEFAULT '', created_at TEXT,
        PRIMARY KEY (run_id, query_id), UNIQUE (run_id, norm));

    CREATE TABLE search_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, provider TEXT, query_id TEXT, url TEXT,
        canonical_url TEXT, title TEXT, snippet TEXT, published_at TEXT, retrieved_at TEXT, rank INTEGER, score REAL,
        raw_content_ref TEXT, metadata_json TEXT, processed INTEGER DEFAULT 0);
    CREATE INDEX idx_results_run ON search_results(run_id, processed);
    CREATE INDEX idx_results_canon ON search_results(run_id, canonical_url);

    CREATE TABLE sources (
        run_id TEXT, source_id TEXT, seq INTEGER, canonical_url TEXT, original_url TEXT, domain TEXT,
        title TEXT, norm_title TEXT, author TEXT DEFAULT '', publisher TEXT DEFAULT '',
        published_at TEXT, accessed_at TEXT, provider TEXT, subtopic_ids_json TEXT DEFAULT '[]',
        snippet TEXT DEFAULT '', raw_content_ref TEXT, rank_score REAL DEFAULT 0,
        selected INTEGER DEFAULT 0, extraction_status TEXT DEFAULT 'pending',
        extraction_method TEXT DEFAULT '', extraction_error TEXT DEFAULT '', content_hash TEXT,
        fingerprint TEXT, duplicate_of TEXT, language TEXT DEFAULT '', storage_path TEXT,
        word_count INTEGER DEFAULT 0, chunk_count INTEGER DEFAULT 0, quality_json TEXT,
        quality_score REAL, authority TEXT, claims_done INTEGER DEFAULT 0, iteration INTEGER DEFAULT 0,
        PRIMARY KEY (run_id, source_id), UNIQUE (run_id, canonical_url));

    -- Every provider observation of a source is kept, without storing the page body again.
    CREATE TABLE source_observations (
        run_id TEXT, source_id TEXT, provider TEXT, query_id TEXT, rank INTEGER, score REAL,
        retrieved_at TEXT);
    CREATE INDEX idx_obs ON source_observations(run_id, source_id);

    CREATE TABLE claims (
        run_id TEXT, claim_id TEXT, seq INTEGER, text TEXT, subtopic_id TEXT, claim_type TEXT,
        supporting_json TEXT DEFAULT '[]', contradicting_json TEXT DEFAULT '[]', confidence TEXT,
        verification_status TEXT DEFAULT 'single_source', notes TEXT DEFAULT '', quote TEXT DEFAULT '',
        merged_into TEXT, PRIMARY KEY (run_id, claim_id));
    CREATE INDEX idx_claims_sub ON claims(run_id, subtopic_id);

    CREATE TABLE chapters (
        run_id TEXT, number INTEGER, title TEXT, purpose TEXT, subtopic_ids_json TEXT,
        budget_words INTEGER DEFAULT 0, status TEXT DEFAULT 'planned', path TEXT, word_count INTEGER DEFAULT 0,
        summary TEXT DEFAULT '', review_json TEXT, PRIMARY KEY (run_id, number));

    CREATE TABLE sections (
        run_id TEXT, chapter_no INTEGER, section_no INTEGER, title TEXT, key_points_json TEXT,
        budget_words INTEGER DEFAULT 0, status TEXT DEFAULT 'pending', path TEXT, word_count INTEGER DEFAULT 0,
        summary TEXT DEFAULT '', sources_json TEXT DEFAULT '[]', revision_round INTEGER DEFAULT 0,
        issues_json TEXT DEFAULT '[]', needs_revision INTEGER DEFAULT 0, error TEXT DEFAULT '',
        PRIMARY KEY (run_id, chapter_no, section_no));

    -- Explainable retrieval: why a passage was selected and which section used it.
    CREATE TABLE evidence_usage (
        run_id TEXT, chapter_no INTEGER, section_no INTEGER, source_id TEXT, chunk_id TEXT,
        claim_id TEXT, method TEXT, retrieval_query TEXT);
    CREATE INDEX idx_usage ON evidence_usage(run_id, chapter_no, section_no);

    -- Disclosed limitations: failed sources, skipped batches, unverified statements, ...
    CREATE TABLE run_issues (
        id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, kind TEXT, severity TEXT, ref TEXT,
        message TEXT, ts TEXT, UNIQUE (run_id, kind, ref, message));
    """,
}

SCHEMA_VERSION = max(MIGRATIONS)


class Database:
    """Thin thread-safe wrapper: one connection per thread, WAL mode, explicit transactions."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._all: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self.migrate()

    @property
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=60, isolation_level=None, check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA busy_timeout=60000")
            self._local.conn = c
            with self._lock:
                self._all.append(c)
        return c

    def migrate(self) -> None:
        current = self.conn.execute("PRAGMA user_version").fetchone()[0]
        for version in sorted(MIGRATIONS):
            if version > current:
                self.conn.executescript("BEGIN;" + MIGRATIONS[version] + f"PRAGMA user_version={version};COMMIT;")

    @property
    def schema_version(self) -> int:
        return int(self.conn.execute("PRAGMA user_version").fetchone()[0])

    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, tuple(params))

    def executemany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        self.conn.executemany(sql, rows)

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, tuple(params)).fetchall()

    def iterate(self, sql: str, params: Iterable[Any] = (), page: int = 200) -> Iterator[sqlite3.Row]:
        """Stream rows in bounded pages instead of materialising a whole table."""
        cur = self.conn.execute(sql, tuple(params))
        while True:
            rows = cur.fetchmany(page)
            if not rows:
                return
            yield from rows

    def one(self, sql: str, params: Iterable[Any] = ()) -> Optional[sqlite3.Row]:
        return self.conn.execute(sql, tuple(params)).fetchone()

    def scalar(self, sql: str, params: Iterable[Any] = (), default: Any = None) -> Any:
        row = self.conn.execute(sql, tuple(params)).fetchone()
        return default if row is None or row[0] is None else row[0]

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        c = self.conn
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
        except BaseException:
            c.execute("ROLLBACK")
            raise
        else:
            c.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            for c in self._all:
                try:
                    c.close()
                except sqlite3.Error:
                    pass
            self._all.clear()
        self._local = threading.local()
