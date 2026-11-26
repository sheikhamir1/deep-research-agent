"""Per-run lexical index on SQLite FTS5 (BM25). This is the default, always-available retriever.

The index is a separate SQLite file under the run directory so the main application database
only holds metadata. Chunk text is stored exactly once (inside the FTS table).
"""

from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from deep_research.ingest.chunking import Chunk

_STOP = set("the a an and or of to in on for with by from at as is are was were be been being this that these those "
            "it its into about over under between than then also such not no but if how what why when where which who "
            "can could should would may might will has have had do does did their there they them we our you your".split())


@dataclass
class Passage:
    chunk_id: str
    source_id: str
    text: str
    score: float = 0.0
    method: str = "lexical"
    retrieval_query: str = ""
    start_char: int = 0
    end_char: int = 0


def fts_query(text: str, max_terms: int = 24) -> str:
    """Build a safe FTS5 OR-query from free text (every term quoted, so no syntax injection)."""
    terms: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]{2,}", text.lower()):
        tok = tok.strip("'-")
        if tok and tok not in _STOP and tok not in terms:
            terms.append(tok)
        if len(terms) >= max_terms:
            break
    return " OR ".join('"' + t.replace('"', "") + '"' for t in terms)


class ChunkIndex:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._local = threading.local()
        c = self.conn
        c.executescript("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY, source_id TEXT, idx INTEGER, start_char INTEGER, end_char INTEGER,
                token_count INTEGER, content_hash TEXT, embedded INTEGER DEFAULT 0);
            CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id, idx);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, chunk_id UNINDEXED, source_id UNINDEXED,
                tokenize='porter unicode61');
            CREATE VIRTUAL TABLE IF NOT EXISTS claims_fts USING fts5(text, claim_id UNINDEXED, subtopic_id UNINDEXED,
                tokenize='porter unicode61');
        """)

    @property
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(str(self.path), timeout=60, isolation_level=None, check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            self._local.conn = c
        return c

    # ------------------------------------------------------------------ chunks
    def has_source(self, source_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM chunks WHERE source_id=? LIMIT 1", (source_id,)).fetchone() is not None

    def add_chunks(self, source_id: str, chunks: list[Chunk], content_hash: str = "") -> int:
        """Idempotent: re-adding a source replaces its chunks (safe after an interrupted batch)."""
        c = self.conn
        c.execute("BEGIN IMMEDIATE")
        try:
            c.execute("DELETE FROM chunks_fts WHERE source_id=?", (source_id,))
            c.execute("DELETE FROM chunks WHERE source_id=?", (source_id,))
            for ch in chunks:
                cid = f"{source_id}-c{ch.index:03d}"
                c.execute("INSERT INTO chunks(chunk_id, source_id, idx, start_char, end_char, token_count, content_hash) "
                          "VALUES(?,?,?,?,?,?,?)", (cid, source_id, ch.index, ch.start_char, ch.end_char,
                                                    ch.token_count, content_hash))
                c.execute("INSERT INTO chunks_fts(text, chunk_id, source_id) VALUES(?,?,?)", (ch.text, cid, source_id))
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise
        return len(chunks)

    def source_chunks(self, source_id: str, limit: int = 3) -> list[Passage]:
        rows = self.conn.execute(
            "SELECT f.text, c.chunk_id, c.source_id, c.start_char, c.end_char FROM chunks c "
            "JOIN chunks_fts f ON f.chunk_id = c.chunk_id WHERE c.source_id=? ORDER BY c.idx LIMIT ?",
            (source_id, limit)).fetchall()
        return [Passage(r["chunk_id"], r["source_id"], r["text"], 0.0, "leading", "", r["start_char"], r["end_char"])
                for r in rows]

    def search(self, query: str, k: int = 8, source_ids: Optional[Iterable[str]] = None) -> list[Passage]:
        match = fts_query(query)
        if not match:
            return []
        sql = ("SELECT f.text, f.chunk_id, f.source_id, bm25(chunks_fts) AS rank, c.start_char, c.end_char "
               "FROM chunks_fts f JOIN chunks c ON c.chunk_id = f.chunk_id WHERE chunks_fts MATCH ?")
        params: list = [match]
        ids = list(source_ids) if source_ids is not None else None
        if ids is not None:
            if not ids:
                return []
            sql += f" AND f.source_id IN ({','.join('?' * len(ids))})"
            params += ids
        sql += " ORDER BY rank LIMIT ?"
        params.append(k)
        rows = self.conn.execute(sql, params).fetchall()
        return [Passage(r["chunk_id"], r["source_id"], r["text"], -float(r["rank"]), "lexical", query,
                        r["start_char"], r["end_char"]) for r in rows]

    def get(self, chunk_ids: list[str]) -> dict[str, Passage]:
        if not chunk_ids:
            return {}
        rows = self.conn.execute(
            f"SELECT f.text, c.chunk_id, c.source_id, c.start_char, c.end_char FROM chunks c JOIN chunks_fts f "
            f"ON f.chunk_id = c.chunk_id WHERE c.chunk_id IN ({','.join('?' * len(chunk_ids))})", chunk_ids).fetchall()
        return {r["chunk_id"]: Passage(r["chunk_id"], r["source_id"], r["text"], 0.0, "vector", "",
                                       r["start_char"], r["end_char"]) for r in rows}

    # ------------------------------------------------------------------ embedding bookkeeping
    def pending_embedding(self, limit: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT c.chunk_id, c.source_id, c.start_char, c.end_char, c.content_hash, f.text FROM chunks c "
            "JOIN chunks_fts f ON f.chunk_id = c.chunk_id WHERE c.embedded=0 ORDER BY c.chunk_id LIMIT ?",
            (limit,)).fetchall()

    def mark_embedded(self, chunk_ids: list[str]) -> None:
        self.conn.executemany("UPDATE chunks SET embedded=1 WHERE chunk_id=?", [(c,) for c in chunk_ids])

    def counts(self) -> dict[str, int]:
        row = self.conn.execute("SELECT COUNT(*) AS n, COALESCE(SUM(embedded),0) AS e FROM chunks").fetchone()
        return {"chunks": int(row["n"]), "embedded": int(row["e"])}

    # ------------------------------------------------------------------ claims
    def index_claim(self, claim_id: str, subtopic_id: str, text: str) -> None:
        self.conn.execute("DELETE FROM claims_fts WHERE claim_id=?", (claim_id,))
        self.conn.execute("INSERT INTO claims_fts(text, claim_id, subtopic_id) VALUES(?,?,?)", (text, claim_id, subtopic_id))

    def remove_claim(self, claim_id: str) -> None:
        self.conn.execute("DELETE FROM claims_fts WHERE claim_id=?", (claim_id,))

    def search_claims(self, query: str, k: int = 20, subtopic_ids: Optional[list[str]] = None) -> list[str]:
        match = fts_query(query)
        if not match:
            return []
        sql = "SELECT claim_id FROM claims_fts WHERE claims_fts MATCH ?"
        params: list = [match]
        if subtopic_ids:
            sql += f" AND subtopic_id IN ({','.join('?' * len(subtopic_ids))})"
            params += subtopic_ids
        sql += " ORDER BY bm25(claims_fts) LIMIT ?"
        params.append(k)
        return [r["claim_id"] for r in self.conn.execute(sql, params).fetchall()]

    def close(self) -> None:
        c = getattr(self._local, "conn", None)
        if c is not None:
            c.close()
            self._local.conn = None
