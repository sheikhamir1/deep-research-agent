"""Section-level writing helpers: evidence selection, prompt assembly and output clean-up.

A section prompt contains only (a) the compact book bible, (b) short summaries for continuity
and (c) a bounded set of claims and passages retrieved for THIS section - never the corpus.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from deep_research.evidence.citations import normalize_citations
from deep_research.ingest.normalize import wrap_untrusted
from deep_research.llm.tokens import truncate_to_tokens
from deep_research.retrieval.lexical import Passage
from deep_research.utils.text import truncate

SUMMARY_MARK = "---SUMMARY---"
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+.*$")
_FENCE = re.compile(r"^\s*```(?:markdown|md)?\s*$", re.I)
STATUS_ORDER = {"corroborated": 0, "contested": 1, "single_source": 2}


@dataclass
class Evidence:
    claims: list[Any] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)
    allowed: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    titles: dict[str, str] = field(default_factory=dict)


def load_bible(ctx: Any) -> dict[str, Any]:
    return json.loads(ctx.paths.book_bible.read_text(encoding="utf-8")) if ctx.paths.book_bible.exists() else {}


def terminology_line(bible: dict[str, Any], limit: int = 12) -> str:
    terms = [t.get("term", "") for t in bible.get("terminology", [])][:limit]
    return "; ".join(t for t in terms if t) or "(none fixed)"


def usable_source_ids(ctx: Any) -> list[str]:
    rows = ctx.db.query(
        "SELECT source_id FROM sources WHERE run_id=? AND selected=1 AND extraction_status='extracted' AND "
        "quality_score>=? ORDER BY seq", (ctx.run_id, ctx.settings.research.min_quality_score))
    return [r["source_id"] for r in rows]


def gather_evidence(ctx: Any, chapter: Any, section: Any, max_claims: int = 14) -> Evidence:
    """Pick the claims and passages for one section and record why each was selected."""
    key_points = json.loads(section["key_points_json"] or "[]")
    queries = [f"{section['title']} {' '.join(key_points)}", f"{chapter['title']} {section['title']}"] + key_points[:3]
    queries = [q for q in dict.fromkeys(" ".join(q.split()) for q in queries) if q]
    subs = json.loads(chapter["subtopic_ids_json"] or "[]")
    usable = usable_source_ids(ctx)
    usable_set = set(usable)

    claim_ids: list[str] = []
    for q in queries:
        claim_ids += ctx.index.search_claims(q, k=10, subtopic_ids=subs or None)
    if len(set(claim_ids)) < 6:
        for q in queries[:2]:
            claim_ids += ctx.index.search_claims(q, k=10)
    claim_ids = list(dict.fromkeys(claim_ids))
    if len(claim_ids) < 4 and subs:  # nothing matched lexically: fall back to the chapter's own subtopics
        marks = ",".join("?" * len(subs))
        claim_ids += [r["claim_id"] for r in ctx.db.query(
            f"SELECT claim_id FROM claims WHERE run_id=? AND merged_into IS NULL AND subtopic_id IN ({marks}) "
            f"ORDER BY seq LIMIT ?", (ctx.run_id, *subs, max_claims))]
        claim_ids = list(dict.fromkeys(claim_ids))
    claims: list[Any] = []
    if claim_ids:
        marks = ",".join("?" * len(claim_ids))
        rows = ctx.db.query(f"SELECT * FROM claims WHERE run_id=? AND merged_into IS NULL AND claim_id IN ({marks})",
                            (ctx.run_id, *claim_ids))
        order = {cid: i for i, cid in enumerate(claim_ids)}
        rows.sort(key=lambda r: (STATUS_ORDER.get(r["verification_status"], 3), order.get(r["claim_id"], 999)))
        claims = rows[:max_claims]

    r = ctx.settings.retrieval
    passages = ctx.retriever.retrieve(queries, k=r.top_k, source_ids=usable, token_budget=r.evidence_token_budget) \
        if usable else []
    allowed: list[str] = []
    for p in passages:
        allowed.append(p.source_id)
    for c in claims:
        allowed += [s for s in json.loads(c["supporting_json"] or "[]") + json.loads(c["contradicting_json"] or "[]")
                    if s in usable_set]
    allowed = sorted(set(allowed))
    titles = {}
    if allowed:
        marks = ",".join("?" * len(allowed))
        titles = {row["source_id"]: row["title"] for row in ctx.db.query(
            f"SELECT source_id, title FROM sources WHERE run_id=? AND source_id IN ({marks})", (ctx.run_id, *allowed))}
    return Evidence(claims, passages, allowed, queries, titles)


def record_usage(ctx: Any, chapter_no: int, section_no: int, ev: Evidence) -> None:
    """Explainable retrieval: which chunk/claim fed which section, by which method and query."""
    with ctx.db.tx():
        ctx.db.execute("DELETE FROM evidence_usage WHERE run_id=? AND chapter_no=? AND section_no=?",
                       (ctx.run_id, chapter_no, section_no))
        for p in ev.passages:
            ctx.db.execute("INSERT INTO evidence_usage VALUES(?,?,?,?,?,?,?,?)",
                           (ctx.run_id, chapter_no, section_no, p.source_id, p.chunk_id, None, p.method,
                            truncate(p.retrieval_query, 200)))
        for c in ev.claims:
            for sid in json.loads(c["supporting_json"] or "[]"):
                if sid in ev.allowed:
                    ctx.db.execute("INSERT INTO evidence_usage VALUES(?,?,?,?,?,?,?,?)",
                                   (ctx.run_id, chapter_no, section_no, sid, None, c["claim_id"], "claim_ledger", ""))


def section_allowed_ids(ctx: Any, chapter_no: int, section_no: int) -> list[str]:
    rows = ctx.db.query("SELECT DISTINCT source_id FROM evidence_usage WHERE run_id=? AND chapter_no=? AND section_no=? "
                        "ORDER BY source_id", (ctx.run_id, chapter_no, section_no))
    return [r["source_id"] for r in rows]


def format_claims(ev: Evidence, scale: float = 1.0) -> str:
    keep = ev.claims[: max(3, int(len(ev.claims) * scale))]
    lines = []
    for c in keep:
        supp = [s for s in json.loads(c["supporting_json"] or "[]") if s in ev.allowed]
        contra = [s for s in json.loads(c["contradicting_json"] or "[]") if s in ev.allowed]
        line = (f"- {c['claim_id']} [{c['verification_status']}; confidence {c['confidence']}; "
                f"sources: {' '.join(f'[{s}]' for s in supp) or 'n/a'}] {c['text']}")
        if contra or c["verification_status"] == "contested":
            line += f" (DISPUTED{' by ' + ' '.join(f'[{s}]' for s in contra) if contra else ''}: {truncate(c['notes'], 200)})"
        if c["quote"]:
            line += f' Exact quote available: "{c["quote"]}"'
        lines.append(line)
    return "\n".join(lines) or "(no ledger claims matched this section)"


def format_passages(ev: Evidence, scale: float = 1.0, tokens_each: int = 1_100) -> str:
    keep = ev.passages[: max(1, int(round(len(ev.passages) * scale)))] if ev.passages else []
    blocks = [wrap_untrusted(p.source_id, truncate_to_tokens(p.text, int(tokens_each * max(scale, 0.4))),
                             ev.titles.get(p.source_id, "")) for p in keep]
    return "\n\n".join(blocks) or "(no source passages were retrieved for this section)"


def clean_section_output(raw: str) -> tuple[str, str]:
    """Split the model output into (section body, continuity summary) and remove stray scaffolding."""
    text = raw.replace("\r\n", "\n").strip()
    summary = ""
    if SUMMARY_MARK in text:
        text, summary = text.split(SUMMARY_MARK, 1)
    else:
        m = re.search(r"\n-{3,}\s*summary\s*-{0,3}\s*\n", text, re.I)
        if m:
            text, summary = text[: m.start()], text[m.end():]
    lines = [ln for ln in text.strip().split("\n") if not _FENCE.match(ln)]
    while lines and (not lines[0].strip() or _HEADING.match(lines[0])):  # the compiler adds headings itself
        lines.pop(0)
    body = "\n".join(_HEADING.sub(lambda m: "**" + m.group(0).lstrip("# ").strip() + "**", ln) for ln in lines)
    body = normalize_citations(re.sub(r"\n{3,}", "\n\n", body)).strip()
    summary = " ".join(summary.strip().strip("-").split())
    if not summary:
        first = re.split(r"(?<=[.!?])\s+", " ".join(body.split()))
        summary = " ".join(first[:2])
    return body, truncate(summary, 500)
