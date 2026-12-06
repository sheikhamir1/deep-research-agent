"""Book-phase LangGraph nodes: outline -> budgets -> write -> verify -> revise -> compile -> audit.

Chapters are produced by section-level calls; continuity comes from the compact book bible
and stored summaries. The manuscript itself is never placed in a prompt or in graph state.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from deep_research import prompts as P
from deep_research.evidence.citations import check_section, cited_ids, needs_revision, strip_unknown
from deep_research.graph.context import RunContext
from deep_research.graph.nodes_research import _join, _usable_source_where, coverage_table, load_scope, subtopics
from deep_research.graph.state import ResearchState
from deep_research.schemas.research import EditorOut, OutlineOut, ReviewOut
from deep_research.utils.text import truncate, word_count
from deep_research.writing import compile as comp
from deep_research.writing.sections import (clean_section_output, format_claims, format_passages, gather_evidence,
                                            load_bible, record_usage, section_allowed_ids, terminology_line)

MIN_SECTION_WORDS, MAX_SECTION_WORDS = 300, 1_500


def _cursor(state: ResearchState, node: str) -> int:
    return int((state.get("cursors") or {}).get(node, {}).get("batch", 0))


def sections_per_chapter(ctx: RunContext) -> int:
    cfg = ctx.cfg
    per_chapter = cfg.total_words * 0.85 / max(1, cfg.chapters)
    return max(2, min(5, round(per_chapter / max(300, cfg.section_words))))


# =========================================================================== outline + book bible
def create_book_outline(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "create_book_outline"
    cfg = ctx.cfg
    scope = load_scope(ctx)
    subs = subtopics(ctx)
    lines = []
    for st in subs:
        claims = ctx.db.query(
            "SELECT text, verification_status FROM claims WHERE run_id=? AND subtopic_id=? AND merged_into IS NULL "
            "ORDER BY CASE verification_status WHEN 'corroborated' THEN 0 WHEN 'contested' THEN 1 ELSE 2 END, seq LIMIT 6",
            (ctx.run_id, st["subtopic_id"]))
        total = ctx.db.scalar("SELECT COUNT(*) FROM claims WHERE run_id=? AND subtopic_id=? AND merged_into IS NULL",
                              (ctx.run_id, st["subtopic_id"]), 0)
        lines.append(f"{st['subtopic_id']} - {st['title']} ({total} claims)")
        lines += [f"  * [{c['verification_status']}] {truncate(c['text'], 220)}" for c in claims]
    n_sections = sections_per_chapter(ctx)

    def prompt(scale: float) -> str:
        keep = lines if scale >= 1.0 else [ln for ln in lines if not ln.startswith("  *")] + lines[: int(len(lines) * scale)]
        return P.OUTLINE.format(
            topic=cfg.topic, research_question=scope.get("research_question", cfg.topic),
            audience=scope.get("audience") or cfg.audience, language=cfg.language, orientation=cfg.orientation,
            point_of_view=cfg.point_of_view, exclusions=cfg.exclusions or "(none)", evidence_map="\n".join(keep),
            chapters=cfg.chapters, sections_per_chapter=n_sections)

    out = ctx.llm_json(node, "outline", "outline", OutlineOut, prompt, quality="high", hints={
        "topic": cfg.topic, "audience": cfg.audience, "chapters": cfg.chapters, "sections_per_chapter": n_sections,
        "subtopics": [{"id": s["subtopic_id"], "title": s["title"]} for s in subs]})
    if out is None:
        return {"blocked": "The book outline could not be created because every configured LLM key/model failed."}
    assert isinstance(out, OutlineOut)
    chapters = out.chapters[: max(cfg.chapters, 3)]
    if len(chapters) != cfg.chapters:
        ctx.issue("audit", "outline", f"The outline has {len(chapters)} chapters; {cfg.chapters} were planned.", "info")
    bible = out.model_dump(exclude={"chapters"})
    bible["research_question"] = scope.get("research_question", cfg.topic)
    bible["language"] = cfg.language
    ctx.paths.book_bible.write_text(json.dumps(bible, indent=2, ensure_ascii=False), encoding="utf-8")
    valid = {s["subtopic_id"] for s in subs}
    md = [f"# Outline: {out.title}", "", f"*{out.subtitle}*" if out.subtitle else "", "", f"**Thesis:** {out.thesis}", "",
          f"**Audience:** {out.audience}  ", f"**Tone:** {out.tone}", ""]
    with ctx.db.tx():
        for n, ch in enumerate(chapters, start=1):
            own = [s for s in ch.subtopic_ids if s in valid]
            ctx.db.execute("INSERT OR IGNORE INTO chapters(run_id, number, title, purpose, subtopic_ids_json) VALUES(?,?,?,?,?)",
                           (ctx.run_id, n, truncate(ch.title, 200), truncate(ch.purpose, 400), json.dumps(own)))
            md += [f"## Chapter {n}: {ch.title}", "", ch.purpose, "", f"*Subtopics:* {', '.join(own) or 'general'}", ""]
            for m, sec in enumerate(ch.sections[:6], start=1):
                ctx.db.execute("INSERT OR IGNORE INTO sections(run_id, chapter_no, section_no, title, key_points_json) "
                               "VALUES(?,?,?,?,?)", (ctx.run_id, n, m, truncate(sec.title, 200), json.dumps(sec.key_points[:5])))
                md += [f"- **{n}.{m} {sec.title}** - {_join(sec.key_points[:5], 'n/a')}"]
            md.append("")
    ctx.paths.outline.write_text("\n".join(md), encoding="utf-8")
    return {"counters": {"chapters": len(chapters),
                         "sections": int(ctx.db.scalar("SELECT COUNT(*) FROM sections WHERE run_id=?", (ctx.run_id,), 0))},
            "artifacts": {"outline": ctx.paths.rel(ctx.paths.outline), "book_bible": ctx.paths.rel(ctx.paths.book_bible)}}


# =========================================================================== budgets
def opening_words(total: int) -> int:
    return int(max(350, min(1_200, total * 0.05)))


def allocate_chapter_budgets(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    cfg = ctx.cfg
    chapters = ctx.db.query("SELECT * FROM chapters WHERE run_id=? ORDER BY number", (ctx.run_id,))
    if chapters and all(c["budget_words"] > 0 for c in chapters):
        return {"counters": {"body_words_budget": sum(c["budget_words"] for c in chapters)}}  # already allocated
    total = cfg.total_words
    usable = int(ctx.db.scalar(f"SELECT COUNT(*) FROM sources WHERE {_usable_source_where()}",
                               (ctx.run_id, ctx.settings.research.min_quality_score), 0))
    terms = len(load_bible(ctx).get("terminology", []))
    n_sections = int(ctx.db.scalar("SELECT COUNT(*) FROM sections WHERE run_id=?", (ctx.run_id,), 0))
    # Everything that ends up in book.md counts toward the page target, not only chapter prose.
    back_matter = 420 + terms * 18 + min(usable, n_sections * 4) * 26 + len(chapters) * 14
    body = max(int(total * 0.6), total - opening_words(total) - back_matter)
    claims_by_sub = {r["subtopic_id"]: r["n"] for r in ctx.db.query(
        "SELECT subtopic_id, COUNT(*) AS n FROM claims WHERE run_id=? AND merged_into IS NULL GROUP BY subtopic_id", (ctx.run_id,))}
    avg = (sum(claims_by_sub.values()) / len(claims_by_sub)) if claims_by_sub else 0.0
    weights = []
    for ch in chapters:
        own = json.loads(ch["subtopic_ids_json"] or "[]")
        evidence = (sum(claims_by_sub.get(s, 0) for s in own) / len(own)) if own else avg
        ratio = (evidence / avg) if avg else 1.0
        weights.append(max(0.75, min(1.35, 0.6 + 0.4 * ratio)))  # more room where there is more evidence
    scale = body / (sum(weights) or 1.0)
    allocated = 0
    with ctx.db.tx():
        for ch, weight in zip(chapters, weights):
            secs = ctx.db.query("SELECT section_no FROM sections WHERE run_id=? AND chapter_no=? ORDER BY section_no",
                                (ctx.run_id, ch["number"]))
            per = int(max(MIN_SECTION_WORDS, min(MAX_SECTION_WORDS, weight * scale / max(1, len(secs)))))
            ctx.db.execute("UPDATE chapters SET budget_words=? WHERE run_id=? AND number=?", (per * len(secs), ctx.run_id, ch["number"]))
            ctx.db.execute("UPDATE sections SET budget_words=? WHERE run_id=? AND chapter_no=?", (per, ctx.run_id, ch["number"]))
            allocated += per * len(secs)
    if allocated < body * 0.9:
        ctx.issue("length", "budget", f"Section budgets are capped at {MAX_SECTION_WORDS} words; the outline allows "
                  f"{allocated:,} words of chapter text against a body target of {body:,}.", "info")
    return {"counters": {"body_words_budget": allocated, "back_matter_words_estimate": back_matter}}


# =========================================================================== writing
def _section_context(ctx: RunContext, ch: Any, sec: Any) -> dict[str, Any]:
    bible = load_bible(ctx)
    siblings = ctx.db.query("SELECT section_no, title, summary FROM sections WHERE run_id=? AND chapter_no=? ORDER BY section_no",
                            (ctx.run_id, ch["number"]))
    earlier = ctx.db.query("SELECT number, title, summary FROM chapters WHERE run_id=? AND number<? ORDER BY number",
                           (ctx.run_id, ch["number"]))
    per = max(120, 2_400 // max(1, len(earlier)))
    previous_chapters = " | ".join(f"Ch{c['number']} {c['title']}: {truncate(c['summary'] or 'not yet written', per)}"
                                   for c in earlier) or "(this is the first chapter)"
    prev = [s for s in siblings if s["section_no"] == sec["section_no"] - 1]
    nxt = ctx.db.one("SELECT title FROM chapters WHERE run_id=? AND number=?", (ctx.run_id, ch["number"] + 1))
    last_no = siblings[-1]["section_no"] if siblings else sec["section_no"]
    if sec["section_no"] == 1:
        position = "first section of the chapter - open the chapter by framing its purpose in one or two sentences"
    elif sec["section_no"] == last_no:
        position = "last section of the chapter - close with a brief transition" + (
            f" toward the next chapter, \"{nxt['title']}\"" if nxt else "; this is the final chapter, so draw the threads together")
    else:
        position = "middle section - continue directly from the previous section"
    return {"title": bible.get("title", ctx.cfg.topic), "thesis": bible.get("thesis", ""),
            "audience": bible.get("audience") or ctx.cfg.audience, "tone": bible.get("tone") or "clear and precise",
            "terminology": terminology_line(bible), "language": ctx.cfg.language, "chapter_no": ch["number"],
            "chapter_title": ch["title"], "chapter_purpose": ch["purpose"],
            "chapter_sections": "; ".join(f"{s['section_no']}. {s['title']}" for s in siblings),
            "previous_chapters": previous_chapters,
            "previous_section": truncate(prev[0]["summary"], 400) if prev and prev[0]["summary"] else "(none)",
            "section_no": sec["section_no"], "section_title": sec["title"],
            "key_points": _join(json.loads(sec["key_points_json"] or "[]"), "(use the evidence)"), "position": position,
            "budget_words": sec["budget_words"] or ctx.cfg.section_words}


def _store_section(ctx: RunContext, sec: Any, raw: str, allowed: list[str], status: str, round_no: int) -> list[dict[str, Any]]:
    """Clean the model output, drop unresolved citations, run the deterministic checks and persist the file."""
    c, s = sec["chapter_no"], sec["section_no"]
    body, summary = clean_section_output(raw)
    body, removed = strip_unknown(body, allowed)
    if removed:
        ctx.issue("citation_removed", f"{c}.{s}", f"Section {c}.{s}: removed citation(s) that did not resolve to a "
                  f"provided source: {', '.join(sorted(set(removed)))}.", "info")
    path = ctx.paths.section_file(c, s)
    if path.exists() and round_no > 0:
        path.with_suffix(f".r{round_no - 1}.md").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    path.write_text(body + "\n", encoding="utf-8")
    issues = check_section(body, allowed, sec["budget_words"], ctx.source_text, ctx.settings.research.max_quote_words,
                           evidence_available=bool(allowed))
    ctx.db.execute(
        "UPDATE sections SET status=?, path=?, word_count=?, summary=?, sources_json=?, revision_round=?, issues_json=?, "
        "error='' WHERE run_id=? AND chapter_no=? AND section_no=?",
        (status, ctx.paths.rel(path), word_count(body), summary, json.dumps(cited_ids(body)), round_no,
         json.dumps(issues), ctx.run_id, c, s))
    return issues


def write_chapter_batches(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "write_chapter_batches"
    batch_no = _cursor(state, node) + 1
    rows = ctx.db.query("SELECT * FROM sections WHERE run_id=? AND status='pending' ORDER BY chapter_no, section_no LIMIT ?",
                        (ctx.run_id, ctx.memory.limit("write")))
    written = deferred = 0
    for sec in rows:
        c, s = sec["chapter_no"], sec["section_no"]
        ch = ctx.db.one("SELECT * FROM chapters WHERE run_id=? AND number=?", (ctx.run_id, c))
        ev = gather_evidence(ctx, ch, sec)
        record_usage(ctx, c, s, ev)
        fields = _section_context(ctx, ch, sec)

        def prompt(scale: float, ev: Any = ev, fields: dict[str, Any] = fields) -> str:
            return P.WRITE_SECTION.format(**fields, claims=format_claims(ev, scale), passages=format_passages(ev, scale),
                                          allowed_ids=" ".join(f"[{i}]" for i in ev.allowed) or "(none - write without citations and say evidence is lacking)")

        budget = int(fields["budget_words"])
        raw = ctx.llm_text(node, f"write:{c:02d}-{s:02d}", "write_section", prompt,
                           ctx.paths.sections / f"{c:02d}-{s:02d}.raw.md", batch_id=f"b{batch_no}", quality="high",
                           max_output_tokens=int(budget * 2.4) + 600,
                           hints={"chapter_no": c, "section_no": s, "section_title": sec["title"], "budget_words": budget,
                                  "allowed_ids": ev.allowed, "inject_issue": ctx.is_mock and c == 1 and s == 1})
        if raw is None:
            ctx.db.execute("UPDATE sections SET status='deferred', error='provider exhausted' WHERE run_id=? AND chapter_no=? "
                           "AND section_no=?", (ctx.run_id, c, s))
            deferred += 1
            continue
        _store_section(ctx, sec, raw, ev.allowed, "written", 0)
        written += 1
        pending_in_chapter = ctx.db.scalar("SELECT COUNT(*) FROM sections WHERE run_id=? AND chapter_no=? AND status IN ('pending','deferred')",
                                           (ctx.run_id, c), 0)
        if not pending_in_chapter:
            comp.assemble_chapter(ctx, c)  # incremental artifact: the chapter file exists as soon as it is complete
            ctx.db.execute("UPDATE chapters SET status='written' WHERE run_id=? AND number=?", (ctx.run_id, c))
    pending = int(ctx.db.scalar("SELECT COUNT(*) FROM sections WHERE run_id=? AND status='pending'", (ctx.run_id,), 0))
    total = int(ctx.db.scalar("SELECT COUNT(*) FROM sections WHERE run_id=?", (ctx.run_id,), 0))
    if pending == 0:  # chapters whose last section was deferred still need a file and a state
        for ch in ctx.db.query("SELECT number FROM chapters WHERE run_id=? AND status='planned'", (ctx.run_id,)):
            comp.assemble_chapter(ctx, ch["number"])
            ctx.db.execute("UPDATE chapters SET status='written' WHERE run_id=? AND number=?", (ctx.run_id, ch["number"]))
    words = int(ctx.db.scalar("SELECT COALESCE(SUM(word_count),0) FROM sections WHERE run_id=?", (ctx.run_id,), 0))
    return {"more": {node: pending > 0, "retry_write": False},
            "cursors": {node: {"batch": batch_no, "items": written, "done": total - pending, "total": total, "failed": deferred}},
            "counters": {"words_written": words}}


# =========================================================================== verification
def verify_chapters_and_citations(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "verify_chapters_and_citations"
    batch_no = _cursor(state, node) + 1
    max_rounds = ctx.settings.research.max_revision_rounds
    ch = ctx.db.one("SELECT * FROM chapters WHERE run_id=? AND status='written' ORDER BY number LIMIT 1", (ctx.run_id,))
    flagged_total = 0
    if ch is not None:
        number = ch["number"]
        sections = ctx.db.query("SELECT * FROM sections WHERE run_id=? AND chapter_no=? ORDER BY section_no", (ctx.run_id, number))
        per_section: dict[int, list[dict[str, Any]]] = {}
        text_parts: list[str] = []
        claim_ids: set[str] = set()
        for s in sections:
            if s["status"] not in ("written", "revised"):
                ctx.issue("missing_section", f"{number}.{s['section_no']}", f"Section {number}.{s['section_no']} "
                          f"\"{s['title']}\" was not generated (model/key exhaustion).", "error")
                continue
            body = (ctx.paths.root / s["path"]).read_text(encoding="utf-8")
            allowed = section_allowed_ids(ctx, number, s["section_no"])
            per_section[s["section_no"]] = check_section(body, allowed, s["budget_words"], ctx.source_text,
                                                         ctx.settings.research.max_quote_words, bool(allowed))
            text_parts.append(f"[Section {s['section_no']}: {s['title']}]\n{body}")
            claim_ids.update(r["claim_id"] for r in ctx.db.query(
                "SELECT DISTINCT claim_id FROM evidence_usage WHERE run_id=? AND chapter_no=? AND section_no=? AND "
                "claim_id IS NOT NULL", (ctx.run_id, number, s["section_no"])))
        review_summary = ""
        if text_parts:
            claims = []
            if claim_ids:
                marks = ",".join("?" * len(claim_ids))
                claims = ctx.db.query(f"SELECT * FROM claims WHERE run_id=? AND claim_id IN ({marks}) ORDER BY seq LIMIT 40",
                                      (ctx.run_id, *sorted(claim_ids)))
            claim_lines = "\n".join(
                f"- {c['claim_id']} [{c['verification_status']}] sources {' '.join('[' + x + ']' for x in json.loads(c['supporting_json']))}: "
                f"{truncate(c['text'], 240)}" for c in claims) or "(none)"
            det_lines = "\n".join(f"- Section {no}: {i['type']} ({i['severity']}) - {truncate(i['description'], 200)}"
                                  for no, issues in per_section.items() for i in issues) or "(no automated findings)"
            rounds = max((s["revision_round"] for s in sections), default=0)
            actual = sum(s["word_count"] for s in sections)

            def prompt(scale: float) -> str:
                return P.REVIEW.format(title=load_bible(ctx).get("title", ctx.cfg.topic), audience=ctx.cfg.audience,
                                       chapter_no=number, chapter_title=ch["title"], budget_words=ch["budget_words"],
                                       actual_words=actual, claims=claim_lines if scale >= 1 else truncate(claim_lines, 3000),
                                       deterministic=det_lines, chapter_text="\n\n".join(text_parts))

            flagged_hint = [no for no, issues in per_section.items() if needs_revision(issues)]
            review = ctx.llm_json(node, f"review:{number:02d}:r{rounds}", "review", ReviewOut, prompt,
                                  batch_id=f"b{batch_no}", quality="high", hints={"flagged_sections": flagged_hint})
            if isinstance(review, ReviewOut):
                review_summary = review.summary
                valid = set(per_section)
                for issue in review.issues:
                    if issue.section_no in valid and issue.description.strip():
                        per_section[issue.section_no].append({"type": f"review_{issue.issue_type}", "severity": issue.severity,
                                                              "description": truncate(issue.description, 400)})
            else:
                ctx.issue("review_unavailable", f"chapter-{number}", f"Chapter {number} could not be reviewed by a model "
                          "(keys/models exhausted); only the automated citation checks were applied.")
        for s in sections:
            issues = per_section.get(s["section_no"])
            if issues is None:
                continue
            revise = needs_revision(issues) and s["revision_round"] < max_rounds
            if needs_revision(issues) and not revise:
                _disclose_unverified(ctx, number, s["section_no"], issues)
            flagged_total += int(revise)
            ctx.db.execute("UPDATE sections SET issues_json=?, needs_revision=? WHERE run_id=? AND chapter_no=? AND section_no=?",
                           (json.dumps(issues), int(revise), ctx.run_id, number, s["section_no"]))
        report = {"chapter": number, "title": ch["title"], "review_summary": review_summary,
                  "sections": {str(k): v for k, v in per_section.items()}}
        (ctx.paths.reviews / f"chapter-{number:02d}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        ctx.db.execute("UPDATE chapters SET status='verified', review_json=? WHERE run_id=? AND number=?",
                       (json.dumps({"summary": truncate(review_summary, 400), "issues": sum(len(v) for v in per_section.values()),
                                    "flagged_sections": flagged_total}), ctx.run_id, number))
    pending = int(ctx.db.scalar("SELECT COUNT(*) FROM chapters WHERE run_id=? AND status='written'", (ctx.run_id,), 0))
    total = int(ctx.db.scalar("SELECT COUNT(*) FROM chapters WHERE run_id=?", (ctx.run_id,), 0))
    return {"more": {node: pending > 0},
            "cursors": {node: {"batch": batch_no, "items": 1 if ch is not None else 0, "done": total - pending,
                               "total": total, "flagged": flagged_total}}}


def _disclose_unverified(ctx: RunContext, c: int, s: int, issues: list[dict[str, Any]]) -> None:
    for issue in issues:
        if issue.get("severity") in ("medium", "high"):
            ctx.issue("unverified_statement", f"{c}.{s}", f"Section {c}.{s}: {truncate(issue['description'], 260)}")


# =========================================================================== revisions
def resolve_revisions(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "resolve_revisions"
    batch_no = _cursor(state, node) + 1
    r = ctx.settings.research
    rows = ctx.db.query("SELECT * FROM sections WHERE run_id=? AND needs_revision=1 ORDER BY chapter_no, section_no LIMIT ?",
                        (ctx.run_id, ctx.memory.limit("write")))
    revised = kept = 0
    for sec in rows:
        c, s = sec["chapter_no"], sec["section_no"]
        ch = ctx.db.one("SELECT * FROM chapters WHERE run_id=? AND number=?", (ctx.run_id, c))
        issues = [i for i in json.loads(sec["issues_json"] or "[]") if i.get("severity") in ("medium", "high")]
        ev = gather_evidence(ctx, ch, sec)
        allowed = sorted(set(ev.allowed) | set(section_allowed_ids(ctx, c, s)))
        ev.allowed = allowed
        current = (ctx.paths.root / sec["path"]).read_text(encoding="utf-8")
        fields = _section_context(ctx, ch, sec)
        round_no = sec["revision_round"] + 1

        def prompt(scale: float, ev: Any = ev, fields: dict[str, Any] = fields, issues: list[dict[str, Any]] = issues,
                   current: str = current) -> str:
            return P.REVISE_SECTION.format(
                budget_words=fields["budget_words"], language=fields["language"], title=fields["title"],
                audience=fields["audience"], tone=fields["tone"], chapter_no=c, chapter_title=fields["chapter_title"],
                section_no=s, section_title=fields["section_title"],
                issues="\n".join(f"- [{i['type']}] {i['description']}" for i in issues),
                claims=format_claims(ev, scale), passages=format_passages(ev, scale * 0.6),
                allowed_ids=" ".join(f"[{i}]" for i in ev.allowed) or "(none)", current_text=current)

        raw = ctx.llm_text(node, f"revise:{c:02d}-{s:02d}:r{round_no}", "revise_section", prompt,
                           ctx.paths.sections / f"{c:02d}-{s:02d}.r{round_no}.raw.md", batch_id=f"b{batch_no}", quality="high",
                           max_output_tokens=int(int(fields["budget_words"]) * 2.4) + 600,
                           hints={"chapter_no": c, "section_no": s, "section_title": sec["title"],
                                  "budget_words": fields["budget_words"], "allowed_ids": ev.allowed})
        if raw is None:
            # Keep the original text, but disclose exactly what could not be fixed.
            ctx.issue("revision_deferred", f"{c}.{s}", f"Section {c}.{s} was flagged for revision but the revision call "
                      "could not be completed; the original text was kept.")
            _disclose_unverified(ctx, c, s, issues)
            ctx.db.execute("UPDATE sections SET needs_revision=0 WHERE run_id=? AND chapter_no=? AND section_no=?", (ctx.run_id, c, s))
            kept += 1
            continue
        record_usage(ctx, c, s, ev)
        remaining = _store_section(ctx, sec, raw, ev.allowed, "revised", round_no)
        again = needs_revision(remaining) and round_no < r.max_revision_rounds
        if needs_revision(remaining) and not again:
            _disclose_unverified(ctx, c, s, remaining)
        ctx.db.execute("UPDATE sections SET needs_revision=? WHERE run_id=? AND chapter_no=? AND section_no=?",
                       (int(again), ctx.run_id, c, s))
        comp.assemble_chapter(ctx, c)
        revised += 1
    pending = int(ctx.db.scalar("SELECT COUNT(*) FROM sections WHERE run_id=? AND needs_revision=1", (ctx.run_id,), 0))
    update: dict[str, Any] = {"more": {node: pending > 0},
                              "cursors": {node: {"batch": batch_no, "items": revised, "failed": kept, "remaining": pending}}}
    if pending == 0:
        # One automatic retry round for sections deferred by provider exhaustion (cooldowns may have expired).
        rounds = int((state.get("retry_rounds") or {}).get("write", 0))
        deferred = int(ctx.db.scalar("SELECT COUNT(*) FROM sections WHERE run_id=? AND status='deferred'", (ctx.run_id,), 0))
        if deferred and rounds < r.max_retry_rounds:
            reset_deferred_sections(ctx)
            update["more"]["retry_write"] = True
            update["retry_rounds"] = {"write": rounds + 1}
            ctx.events.emit("retry_deferred_sections", node=node, item_count=deferred, summary=f"retry round {rounds + 1}")
    return update


def reset_deferred_sections(ctx: RunContext) -> int:
    rows = ctx.db.query("SELECT chapter_no, section_no FROM sections WHERE run_id=? AND status IN ('deferred','failed')", (ctx.run_id,))
    for row in rows:
        c, s = row["chapter_no"], row["section_no"]
        ctx.db.execute("UPDATE work_items SET status='pending', error='' WHERE run_id=? AND node='write_chapter_batches' AND item_id=?",
                       (ctx.run_id, f"write:{c:02d}-{s:02d}"))
        ctx.db.execute("UPDATE sections SET status='pending', error='' WHERE run_id=? AND chapter_no=? AND section_no=?", (ctx.run_id, c, s))
        ctx.db.execute("UPDATE chapters SET status='planned' WHERE run_id=? AND number=?", (ctx.run_id, c))
        for kind, ref in (("missing_section", f"{c}.{s}"), ("deferred_unit", f"write_chapter_batches:write:{c:02d}-{s:02d}")):
            ctx.clear_issue(kind, ref)
    return len(rows)


# =========================================================================== compile
def compile_book_and_references(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "compile_book_and_references"
    cfg = ctx.cfg
    bible, scope = load_bible(ctx), load_scope(ctx)
    for row in ctx.db.query("SELECT chapter_no, section_no, title FROM sections WHERE run_id=? AND status NOT IN ('written','revised')",
                            (ctx.run_id,)):
        ctx.issue("missing_section", f"{row['chapter_no']}.{row['section_no']}", f"Section {row['chapter_no']}."
                  f"{row['section_no']} \"{row['title']}\" was not generated (model/key exhaustion).", "error")
    chapters = ctx.db.query("SELECT number, title, summary FROM chapters WHERE run_id=? ORDER BY number", (ctx.run_id,))
    for ch in chapters:
        comp.assemble_chapter(ctx, ch["number"])
    chapters = ctx.db.query("SELECT number, title, summary FROM chapters WHERE run_id=? ORDER BY number", (ctx.run_id,))
    opening_path = ctx.paths.chapters / "00-opening.md"
    per = max(200, 6_000 // max(1, len(chapters)))
    summaries = "\n".join(f"- Chapter {c['number']}: {c['title']} - {truncate(c['summary'] or '(not written)', per)}" for c in chapters)
    words = int(max(350, min(1_200, cfg.total_words * 0.05)))
    raw = ctx.llm_text(node, "opening", "opening",
                       P.OPENING.format(language=cfg.language, words=words, title=bible.get("title", cfg.topic),
                                        subtitle=bible.get("subtitle", ""), thesis=bible.get("thesis", ""),
                                        audience=bible.get("audience") or cfg.audience, tone=bible.get("tone", ""),
                                        research_questions=scope.get("research_question", cfg.topic),
                                        terminology=terminology_line(bible), chapter_summaries=summaries),
                       ctx.paths.chapters / "_sections" / "00-opening.raw.md", quality="high",
                       max_output_tokens=int(words * 2.4) + 600, hints={"topic": cfg.topic})
    registered = {r["source_id"] for r in ctx.db.query("SELECT source_id FROM sources WHERE run_id=?", (ctx.run_id,))}
    if raw is None:
        opening = comp.fallback_opening(ctx, bible, scope)
        ctx.issue("opening_fallback", "front-matter", "The executive summary could not be written by a model; a "
                  "structural summary built from the outline was used instead.")
    else:
        opening = re.sub(r"^```(?:markdown)?\s*$", "", raw.strip(), flags=re.M).strip()
        opening = re.sub(r"^# .*\n+", "", opening)  # the compiler owns the book title
        if "## " not in opening:
            opening = "## Executive summary\n\n" + opening
    opening, _ = strip_unknown(opening, registered)
    opening_path.write_text(opening.strip() + "\n", encoding="utf-8")
    stats = comp.render_book(ctx)
    n_sources = comp.render_sources_md(ctx)
    comp.render_methodology(ctx)
    return {"counters": {"book_words": stats["words"], "pages_estimate": stats["pages_estimate"], "sources_cited": stats["cited"],
                         "missing_sections": stats["missing_sections"], "sources_registered": n_sources},
            "artifacts": {"book": ctx.paths.rel(ctx.paths.book), "sources_md": ctx.paths.rel(ctx.paths.sources_md),
                          "methodology": ctx.paths.rel(ctx.paths.methodology)}}


# =========================================================================== final audit
def audit_manuscript(ctx: RunContext) -> dict[str, Any]:
    """Deterministic whole-book checks, streaming book.md line by line."""
    registered = {r["source_id"] for r in ctx.db.query("SELECT source_id FROM sources WHERE run_id=?", (ctx.run_id,))}
    cited: set[str] = set()
    references: set[str] = set()
    seen_paragraphs: dict[str, int] = {}
    duplicates = 0
    words = missing = 0
    in_refs = False
    chapter = 0
    with open(ctx.paths.book, "r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            words += len(text.split())
            if text.startswith("# "):
                in_refs = text == "# References"
                m = re.match(r"# Chapter (\d+):", text)
                chapter = int(m.group(1)) if m else 0
                continue
            if in_refs:
                references.update(re.findall(r'id="ref-(S\d{3,})"', text))
                continue
            cited.update(cited_ids(text))
            if text.startswith("> **Section not generated.**"):
                missing += 1
            elif chapter and len(text) > 200:
                digest = hashlib.sha1(" ".join(text.lower().split()).encode()).hexdigest()
                if seen_paragraphs.setdefault(digest, chapter) != chapter:
                    duplicates += 1
    cfg = ctx.cfg
    pages = round(words / max(1, cfg.words_per_page), 1)
    empty = [c["number"] for c in ctx.db.query("SELECT number, word_count FROM chapters WHERE run_id=?", (ctx.run_id,))
             if c["word_count"] < 50]
    uncited_sections = [f"{s['chapter_no']}.{s['section_no']}" for s in ctx.db.query(
        "SELECT chapter_no, section_no, sources_json FROM sections WHERE run_id=? AND status IN ('written','revised')",
        (ctx.run_id,)) if s["sources_json"] in ("[]", None)]
    return {"words": words, "pages_estimate": pages, "target_pages": cfg.target_pages, "target_words": cfg.total_words,
            "cited_sources": len(cited), "unresolved_citations": sorted(cited - registered),
            "cited_missing_from_references": sorted(cited - references), "references_not_cited": sorted(references - cited),
            "missing_sections": missing, "empty_chapters": empty, "duplicate_paragraphs_across_chapters": duplicates,
            "sections_without_citations": uncited_sections}


def final_quality_audit(ctx: RunContext, state: ResearchState) -> dict[str, Any]:
    node = "final_quality_audit"
    cfg = ctx.cfg
    audit = audit_manuscript(ctx)
    if audit["unresolved_citations"] or audit["cited_missing_from_references"]:
        ctx.issue("audit", "citations", "Some citations do not resolve to the source register: "
                  f"{', '.join(audit['unresolved_citations'] + audit['cited_missing_from_references'])}.", "error")
    if audit["empty_chapters"]:
        ctx.issue("audit", "chapters", f"Chapters without content: {audit['empty_chapters']}.", "error")
    if audit["duplicate_paragraphs_across_chapters"] and not ctx.is_mock:
        ctx.issue("audit", "duplication", f"{audit['duplicate_paragraphs_across_chapters']} paragraph(s) are repeated "
                  "in more than one chapter.")
    if audit["sections_without_citations"]:
        ctx.issue("audit", "uncited-sections", "Sections without any citation: "
                  f"{', '.join(audit['sections_without_citations'][:20])}.")
    if not (cfg.total_words * 0.85 <= audit["words"] <= cfg.total_words * 1.15):
        ctx.issue("length", "pages", f"The manuscript has {audit['words']:,} words (about {audit['pages_estimate']:.0f} "
                  f"pages at {cfg.words_per_page} words/page) against a target of {cfg.total_words:,} words "
                  f"({cfg.total_words / cfg.words_per_page:.0f} pages).")
    chapters = ctx.db.query("SELECT number, title, word_count, budget_words, summary FROM chapters WHERE run_id=? ORDER BY number",
                            (ctx.run_id,))
    bible = load_bible(ctx)
    per = max(160, 5_000 // max(1, len(chapters)))
    editor = ctx.llm_json(node, "editor", "editor", EditorOut, P.EDITOR.format(
        title=bible.get("title", cfg.topic), thesis=bible.get("thesis", ""), terminology=terminology_line(bible),
        chapters="\n".join(f"- Ch{c['number']} {c['title']} ({c['word_count']}/{c['budget_words']} words): "
                           f"{truncate(c['summary'] or '(not written)', per)}" for c in chapters),
        audit=json.dumps({k: v for k, v in audit.items() if k != "references_not_cited"})), quality="high")
    notes: list[str] = []
    if isinstance(editor, EditorOut):
        notes = [truncate(n, 300) for n in editor.notes[:8]] + [f"Gap: {truncate(g, 300)}" for g in editor.gaps[:8]]
        if not ctx.is_mock:
            for i, gap in enumerate(editor.gaps[:8]):
                ctx.issue("editor_note", f"gap-{i + 1}", truncate(gap, 400), "info")
    else:
        ctx.issue("review_unavailable", "final-editor", "The final editorial pass could not be run by a model; only "
                  "the automated audit was applied.")
    lines = ([comp.MOCK_BANNER, ""] if ctx.is_mock else []) + ["# Final quality audit", ""]
    lines += [f"- Words: {audit['words']:,} (target {audit['target_words']:,})",
              f"- Estimated pages: {audit['pages_estimate']} (target {audit['target_pages']}, {cfg.page_format})",
              f"- Sources cited: {audit['cited_sources']}",
              f"- Unresolved citations: {len(audit['unresolved_citations']) + len(audit['cited_missing_from_references'])}",
              f"- Missing sections: {audit['missing_sections']}",
              f"- Sections without citations: {len(audit['sections_without_citations'])}",
              f"- Paragraphs repeated across chapters: {audit['duplicate_paragraphs_across_chapters']}", "",
              "## Editor's notes", ""] + ([f"- {n}" for n in notes] or ["- (no model-written notes)"]) + [""]
    ctx.paths.final_audit.write_text("\n".join(lines), encoding="utf-8")
    # The limitations section must reflect the audit, so the book is re-rendered (cheap, deterministic).
    stats = comp.render_book(ctx)
    comp.render_methodology(ctx)
    counters: dict[str, Any] = {"book_words": stats["words"], "pages_estimate": stats["pages_estimate"],
                                "missing_sections": stats["missing_sections"]}
    artifacts = {"final_audit": ctx.paths.rel(ctx.paths.final_audit)}
    if cfg.pdf_export and cfg.settings.pdf_export:
        try:
            pages = comp.export_pdf(ctx.paths.book, ctx.paths.book_pdf, cfg.page_format, stats["title"])
            counters["pdf_pages"] = pages
            artifacts["book_pdf"] = ctx.paths.rel(ctx.paths.book_pdf)
            ctx.events.emit("pdf_exported", node=node, status="ok", item_count=pages, summary=f"{pages} pages ({cfg.page_format})")
        except Exception as exc:  # the Markdown book stays the canonical output
            ctx.issue("pdf_export", "book.pdf", f"PDF export failed ({type(exc).__name__}); book.md is unaffected.")
            ctx.events.warning("pdf_export_failed", node=node, error_class=type(exc).__name__, error_message=str(exc))
    return {"counters": counters, "artifacts": artifacts}
