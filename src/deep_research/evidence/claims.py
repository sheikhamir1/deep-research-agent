"""The claim ledger: every claim maps to supporting / contradicting source IDs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from deep_research.retrieval.lexical import ChunkIndex
from deep_research.schemas.research import ClaimOut, ConsolidateOut
from deep_research.storage.db import Database
from deep_research.utils.text import truncate


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _loads(value: Optional[str]) -> list[str]:
    return json.loads(value) if value else []


def add_claims(db: Database, index: ChunkIndex, run_id: str, source_id: str, claims: list[ClaimOut],
               valid_subtopics: set[str], default_subtopic: str, limit: int = 20) -> int:
    """Store claims extracted from one source. An identical claim just gains another supporter."""
    added = 0
    for claim in claims[:limit]:
        text = " ".join(claim.text.split())
        if len(text) < 15:
            continue
        subtopic = claim.subtopic_id if claim.subtopic_id in valid_subtopics else default_subtopic
        norm = _norm(text)
        existing = None
        for row in db.query("SELECT claim_id, text, supporting_json FROM claims WHERE run_id=? AND subtopic_id=? "
                            "AND merged_into IS NULL", (run_id, subtopic)):
            if _norm(row["text"]) == norm:
                existing = row
                break
        if existing is not None:
            supporters = _loads(existing["supporting_json"])
            if source_id not in supporters:
                supporters.append(source_id)
                db.execute("UPDATE claims SET supporting_json=? WHERE run_id=? AND claim_id=?",
                           (json.dumps(supporters), run_id, existing["claim_id"]))
            continue
        seq = int(db.scalar("SELECT COALESCE(MAX(seq), 0) FROM claims WHERE run_id=?", (run_id,), 0)) + 1
        claim_id = f"C{seq:04d}"
        db.execute(
            "INSERT INTO claims(run_id, claim_id, seq, text, subtopic_id, claim_type, supporting_json, confidence, quote) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (run_id, claim_id, seq, truncate(text, 500), subtopic, claim.claim_type, json.dumps([source_id]),
             claim.confidence, truncate(" ".join(claim.quote.split()), 300)))
        index.index_claim(claim_id, subtopic, text)
        added += 1
    return added


def apply_consolidation(db: Database, index: ChunkIndex, run_id: str, result: ConsolidateOut) -> tuple[int, int]:
    """Merge duplicate claims (union of supporters) and record contradictions - both sides are kept."""
    rows = {r["claim_id"]: r for r in db.query(
        "SELECT * FROM claims WHERE run_id=? AND merged_into IS NULL", (run_id,))}
    merged = conflicts = 0
    for group in result.merges:
        if group.keep not in rows:
            continue
        supporters = _loads(rows[group.keep]["supporting_json"])
        for dup in group.duplicates:
            if dup == group.keep or dup not in rows:
                continue
            for sid in _loads(rows[dup]["supporting_json"]):
                if sid not in supporters:
                    supporters.append(sid)
            db.execute("UPDATE claims SET merged_into=? WHERE run_id=? AND claim_id=?", (group.keep, run_id, dup))
            index.remove_claim(dup)
            rows.pop(dup)
            merged += 1
        db.execute("UPDATE claims SET supporting_json=? WHERE run_id=? AND claim_id=?",
                   (json.dumps(supporters), run_id, group.keep))
    rows = {r["claim_id"]: r for r in db.query(
        "SELECT * FROM claims WHERE run_id=? AND merged_into IS NULL", (run_id,))}
    for c in result.conflicts:
        if c.claim_a not in rows or c.claim_b not in rows or c.claim_a == c.claim_b:
            continue
        a, b = rows[c.claim_a], rows[c.claim_b]
        for mine, other in ((a, b), (b, a)):
            contra = _loads(mine["contradicting_json"])
            for sid in _loads(other["supporting_json"]):
                if sid not in contra and sid not in _loads(mine["supporting_json"]):
                    contra.append(sid)
            note = f"Conflicts with {other['claim_id']}: {truncate(c.explanation, 220)}".strip()
            notes = mine["notes"] if note in (mine["notes"] or "") else (mine["notes"] + " | " if mine["notes"] else "") + note
            db.execute("UPDATE claims SET contradicting_json=?, notes=? WHERE run_id=? AND claim_id=?",
                       (json.dumps(contra), truncate(notes, 600), run_id, mine["claim_id"]))
        conflicts += 1
    return merged, conflicts


def refresh_status(db: Database, run_id: str) -> dict[str, int]:
    """Derive verification status from independent supporters (syndicated copies do not count twice)."""
    dup_of = {r["source_id"]: r["duplicate_of"] for r in db.query(
        "SELECT source_id, duplicate_of FROM sources WHERE run_id=? AND duplicate_of IS NOT NULL", (run_id,))}
    quality = {r["source_id"]: (r["quality_score"] or 0.0) for r in db.query(
        "SELECT source_id, quality_score FROM sources WHERE run_id=?", (run_id,))}
    counts = {"corroborated": 0, "single_source": 0, "contested": 0}
    for row in db.query("SELECT claim_id, supporting_json, contradicting_json, confidence, notes FROM claims "
                        "WHERE run_id=? AND merged_into IS NULL", (run_id,)):
        independent = {dup_of.get(s, s) for s in _loads(row["supporting_json"])}
        contra = _loads(row["contradicting_json"])
        if contra or "Conflicts with" in (row["notes"] or ""):  # a recorded conflict keeps both sides visible
            status, confidence = "contested", "low" if row["confidence"] == "low" else "medium"
        elif len(independent) >= 2:
            status, confidence = "corroborated", "high" if row["confidence"] != "low" else "medium"
        else:
            best = max((quality.get(s, 0.0) for s in independent), default=0.0)
            status = "single_source"
            confidence = row["confidence"] if best >= 0.6 else ("medium" if row["confidence"] == "high" else row["confidence"])
        counts[status] += 1
        db.execute("UPDATE claims SET verification_status=?, confidence=? WHERE run_id=? AND claim_id=?",
                   (status, confidence, run_id, row["claim_id"]))
    return counts


def claim_dict(row: Any) -> dict[str, Any]:
    return {"claim_id": row["claim_id"], "text": row["text"], "subtopic": row["subtopic_id"],
            "claim_type": row["claim_type"], "supporting_source_ids": _loads(row["supporting_json"]),
            "contradicting_source_ids": _loads(row["contradicting_json"]), "confidence": row["confidence"],
            "verification_status": row["verification_status"], "notes": row["notes"], "quote": row["quote"]}


def export_claims_jsonl(db: Database, run_id: str, path: Path) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in db.iterate("SELECT * FROM claims WHERE run_id=? AND merged_into IS NULL ORDER BY seq", (run_id,)):
            fh.write(json.dumps(claim_dict(row), ensure_ascii=False) + "\n")
            n += 1
    return n
