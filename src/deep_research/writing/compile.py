"""Compile the manuscript and its companion documents from stored artifacts.

Everything is streamed chapter by chapter to disk; the whole book is never held in memory
and is never sent to a model. Markdown is the canonical output; PDF is an optional export.
"""

from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Any, Iterator, Optional, TextIO

from deep_research import PROMPT_VERSION, __version__
from deep_research.evidence.citations import CITE, cited_ids, linkify
from deep_research.evidence.quality import AUTHORITY_LABEL
from deep_research.utils.text import truncate, word_count
from deep_research.writing.sections import load_bible

MOCK_BANNER = ("> **MOCK / DEMO OUTPUT.** This document was generated with the built-in mock LLM and mock search "
               "provider. All text, sources, URLs and figures are synthetic placeholders - it is not real research.")
MISSING_NOTE = ("> **Section not generated.** Every configured model/key was unavailable for this section, so it was "
                "left out rather than invented. Use *Retry failed units* in the Run monitor to generate it.")
ISSUE_TITLES = {
    "search_gap": "Search coverage gaps", "small_evidence_base": "Evidence base", "coverage_gap": "Subtopics without evidence",
    "source_inaccessible": "Sources that could not be retrieved", "source_conflict": "Disagreements between sources",
    "unverified_statement": "Statements that could not be verified", "deferred_unit": "Deferred work units",
    "failed_unit": "Failed work units", "missing_section": "Missing sections", "review_unavailable": "Reviews not performed",
    "revision_deferred": "Revisions not applied", "quality_fallback": "Heuristic source assessments",
    "semantic_fallback": "Retrieval mode", "reduced_coverage": "Coverage profile", "high_stakes_topic": "High-stakes topic",
    "prompt_injection_suspected": "Suspected prompt injection in sources", "length": "Length versus target",
    "editor_note": "Editor's notes", "audit": "Final audit findings", "citation_removed": "Citations removed",
    "opening_fallback": "Front matter", "pdf_export": "PDF export", "memory": "Memory pressure",
}


def anchor(name: str) -> str:
    return f'<a id="{name}"></a>'


def chapter_path(ctx: Any, number: int) -> Path:
    return ctx.paths.chapters / f"chapter-{number:02d}.md"


def assemble_chapter(ctx: Any, number: int) -> int:
    """(Re)build chapters/chapter-NN.md from its section files. Returns the word count."""
    ch = ctx.db.one("SELECT * FROM chapters WHERE run_id=? AND number=?", (ctx.run_id, number))
    if ch is None:
        return 0
    parts = [f"# Chapter {number}: {ch['title']}", ""]
    words = 0
    summaries = []
    for s in ctx.db.query("SELECT * FROM sections WHERE run_id=? AND chapter_no=? ORDER BY section_no", (ctx.run_id, number)):
        parts += [f"## {number}.{s['section_no']} {s['title']}", ""]
        path = ctx.paths.root / s["path"] if s["path"] else None
        if s["status"] in ("written", "revised") and path is not None and path.exists():
            body = path.read_text(encoding="utf-8").strip()
            words += word_count(body)
            parts += [body, ""]
            if s["summary"]:
                summaries.append(s["summary"])
        else:
            parts += [MISSING_NOTE, ""]
    out = chapter_path(ctx, number)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n".join(parts).rstrip() + "\n", encoding="utf-8")
    os.replace(tmp, out)  # atomic: a crash never leaves a half-written chapter
    ctx.db.execute("UPDATE chapters SET path=?, word_count=?, summary=? WHERE run_id=? AND number=?",
                   (ctx.paths.rel(out), words, truncate(" ".join(summaries), 900), ctx.run_id, number))
    return words


# --------------------------------------------------------------------------- references
def reference_entry(row: Any, with_anchor: bool = True) -> str:
    bits = []
    if row["author"]:
        bits.append(f"{row['author']}.")
    bits.append(f"*{(row['title'] or row['canonical_url']).strip()}*.")
    pub = row["publisher"] or row["domain"]
    when = (row["published_at"] or "")[:10]
    bits.append(f"{pub}{', ' + when if when else ', n.d.'}.")
    bits.append(f"<{row['canonical_url']}>.")
    bits.append(f"Accessed {(row['accessed_at'] or '')[:10] or 'n/a'}.")
    label = AUTHORITY_LABEL.get(row["authority"] or "", "")
    if label:
        bits.append(f"({label}.)")
    head = f"{anchor('ref-' + row['source_id']) if with_anchor else ''}**[{row['source_id']}]**"
    return f"{head} {' '.join(bits)}"


def iter_cited(ctx: Any) -> list[str]:
    """Source IDs cited anywhere in the chapter/opening files, read one file at a time."""
    seen: set[str] = set()
    for path in sorted(ctx.paths.chapters.glob("*.md")):
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                seen.update(cited_ids(line))
    return sorted(seen)


def issues_by_kind(ctx: Any) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for r in ctx.db.query("SELECT kind, severity, ref, message FROM run_issues WHERE run_id=? ORDER BY id", (ctx.run_id,)):
        out.setdefault(r["kind"], []).append(r)
    return out


def limitations_lines(ctx: Any, max_per_kind: int = 8, in_book: bool = False) -> list[str]:
    lines: list[str] = []
    for kind, rows in issues_by_kind(ctx).items():
        lines += [f"**{ISSUE_TITLES.get(kind, kind.replace('_', ' ').capitalize())}** ({len(rows)})", ""]
        if kind == "source_conflict" and in_book:
            lines += [f"- {len(rows)} ledger claims are disputed between sources. They are listed in Appendix B and "
                      "are presented in the text with attribution rather than as settled facts.", ""]
            continue
        for r in rows[:max_per_kind]:
            ref = f"`{r['ref']}` - " if r["ref"] else ""
            lines.append(f"- {ref}{linkify(r['message'])}")
        if len(rows) > max_per_kind:
            lines.append(f"- ... and {len(rows) - max_per_kind} more (see `run_summary.md` and `sources.md`).")
        lines.append("")
    if not lines:
        lines = ["No pipeline-level limitations were recorded for this run.", ""]
    return lines


# --------------------------------------------------------------------------- book.md
def _promote(line: str) -> str:
    return line[1:] if line.startswith("## ") else line


def fallback_opening(ctx: Any, bible: dict[str, Any], scope: dict[str, Any]) -> str:
    """Deterministic front matter used only when the model-written opening is unavailable."""
    chapters = ctx.db.query("SELECT number, title, purpose FROM chapters WHERE run_id=? ORDER BY number", (ctx.run_id,))
    lines = ["## Executive summary", "", bible.get("thesis", ""), "",
             "This book is organised as follows:", ""]
    lines += [f"- **Chapter {c['number']}: {c['title']}** - {c['purpose']}" for c in chapters]
    lines += ["", "## Research questions", "", f"- {scope.get('research_question', ctx.cfg.topic)}", "",
              "## Key definitions", "", "See the Glossary at the end of the book.", "",
              "## How to read this book", "",
              "Citations such as [S001] point to the numbered entries in the References section. Statements marked as "
              "disputed or single-source should be read with that qualification in mind.", ""]
    return "\n".join(lines)


def render_book(ctx: Any) -> dict[str, Any]:
    """Write book.md by streaming stored parts. Returns compact stats (never the text)."""
    cfg = ctx.cfg
    bible = load_bible(ctx)
    scope = json.loads(ctx.paths.scope.read_text(encoding="utf-8")) if ctx.paths.scope.exists() else {}
    chapters = ctx.db.query("SELECT * FROM chapters WHERE run_id=? ORDER BY number", (ctx.run_id,))
    cited = iter_cited(ctx)
    registered = {r["source_id"] for r in ctx.db.query("SELECT source_id FROM sources WHERE run_id=?", (ctx.run_id,))}
    title = bible.get("title") or cfg.topic.title()
    opening = ctx.paths.chapters / "00-opening.md"
    opening_heads = []
    if opening.exists():
        with open(opening, "r", encoding="utf-8") as fh:
            opening_heads = [ln[3:].strip() for ln in fh if ln.startswith("## ")]
    stats = {"words": 0, "missing_sections": 0, "chapters": len(chapters)}
    tmp = ctx.paths.book.with_suffix(".tmp")

    def w(fh: TextIO, text: str = "") -> None:
        fh.write(text + "\n")
        stats["words"] += len(text.split())

    with open(tmp, "w", encoding="utf-8") as fh:
        if ctx.is_mock:
            w(fh, MOCK_BANNER)
            w(fh)
        w(fh, f"# {title}")
        w(fh)
        if bible.get("subtitle"):
            w(fh, f"*{bible['subtitle']}*")
            w(fh)
        w(fh, f"**Topic:** {cfg.topic}  ")
        w(fh, f"**Generated:** {date.today().isoformat()} by Deep Research Agent {__version__}"
              f"{' (MOCK MODE)' if ctx.is_mock else ''}  ")
        w(fh, f"**Audience:** {bible.get('audience') or cfg.audience}  ")
        w(fh, f"**Sources cited:** {len(cited)}")
        w(fh)
        w(fh, "*This book was researched and drafted by an automated pipeline from the web sources listed in the "
              "References. It is a research synthesis, not professional advice. See \"Limitations and disclosures\" "
              "for known gaps.*")
        w(fh)
        # ---- table of contents
        w(fh, anchor("contents"))
        w(fh)
        w(fh, "# Contents")
        w(fh)
        for i, head in enumerate(opening_heads):
            w(fh, f"- [{head}](#front-{i + 1})")
        for ch in chapters:
            w(fh, f"- [Chapter {ch['number']}: {ch['title']}](#chapter-{ch['number']})")
        for label, name in (("Glossary", "glossary"), ("Appendix A: Research methodology", "appendix-a"),
                            ("Appendix B: Evidence notes and source conflicts", "appendix-b"),
                            ("Limitations and disclosures", "limitations"), ("References", "references")):
            w(fh, f"- [{label}](#{name})")
        w(fh)
        # ---- front matter (executive summary, motivation, questions, definitions, reading guide)
        if opening.exists():
            n = 0
            with open(opening, "r", encoding="utf-8") as src:
                for line in src:
                    line = line.rstrip("\n")
                    if line.startswith("## "):
                        n += 1
                        w(fh, anchor(f"front-{n}"))
                        w(fh)
                    w(fh, linkify(_promote(line)))
            w(fh)
        # ---- chapters, one file at a time
        for ch in chapters:
            w(fh, anchor(f"chapter-{ch['number']}"))
            w(fh)
            path = chapter_path(ctx, ch["number"])
            if not path.exists():
                assemble_chapter(ctx, ch["number"])
            with open(path, "r", encoding="utf-8") as src:
                for line in src:
                    line = line.rstrip("\n")
                    if line.startswith("> **Section not generated.**"):
                        stats["missing_sections"] += 1
                    w(fh, linkify(line))
            w(fh)
        # ---- glossary
        w(fh, anchor("glossary"))
        w(fh)
        w(fh, "# Glossary")
        w(fh)
        terms = sorted(bible.get("terminology", []), key=lambda t: t.get("term", "").lower())
        for t in terms:
            if t.get("term"):
                w(fh, f"**{t['term']}** - {t.get('definition', '')}")
                w(fh)
        if not terms:
            w(fh, "No glossary terms were defined for this book.")
            w(fh)
        # ---- appendix A
        w(fh, anchor("appendix-a"))
        w(fh)
        w(fh, "# Appendix A: Research methodology")
        w(fh)
        for line in methodology_summary(ctx, scope):
            w(fh, line)
        w(fh)
        # ---- appendix B
        w(fh, anchor("appendix-b"))
        w(fh)
        w(fh, "# Appendix B: Evidence notes and source conflicts")
        w(fh)
        counts = {r["verification_status"]: r["n"] for r in ctx.db.query(
            "SELECT verification_status, COUNT(*) AS n FROM claims WHERE run_id=? AND merged_into IS NULL "
            "GROUP BY verification_status", (ctx.run_id,))}
        w(fh, f"The claim ledger holds {sum(counts.values())} claims: {counts.get('corroborated', 0)} corroborated by "
              f"two or more independent sources, {counts.get('single_source', 0)} resting on a single source and "
              f"{counts.get('contested', 0)} where sources disagree. The full ledger is in `claims.jsonl`.")
        w(fh)
        contested = ctx.db.query("SELECT * FROM claims WHERE run_id=? AND merged_into IS NULL AND "
                                 "verification_status='contested' ORDER BY seq LIMIT 40", (ctx.run_id,))
        if contested:
            w(fh, "Points on which the sources disagree:")
            w(fh)
            for c in contested:
                supp = " ".join(f"[{s}]" for s in json.loads(c["supporting_json"] or "[]") if s in cited)
                contra = " ".join(f"[{s}]" for s in json.loads(c["contradicting_json"] or "[]") if s in cited)
                w(fh, linkify(f"- {c['text']} {supp}".rstrip() + (f" - disputed by {contra}" if contra else "")
                              + (f". *{truncate(c['notes'], 220)}*" if c["notes"] else "")))
            w(fh)
        else:
            w(fh, "No direct contradictions between sources were recorded.")
            w(fh)
        # ---- limitations
        w(fh, anchor("limitations"))
        w(fh)
        w(fh, "# Limitations and disclosures")
        w(fh)
        w(fh, "This book was produced by an automated research pipeline. Search engines surface only part of what is "
              "published; pages behind paywalls or blocking automated access were not read; language models can "
              "misread sources despite the verification steps. Readers should consult the cited sources before "
              "relying on any specific statement.")
        w(fh)
        for line in limitations_lines(ctx, in_book=True):
            w(fh, line)
        # ---- references (only sources actually cited; the full register is sources.md)
        w(fh, anchor("references"))
        w(fh)
        w(fh, "# References")
        w(fh)
        unresolved = [sid for sid in cited if sid not in registered]
        for sid in cited:
            row = ctx.db.one("SELECT * FROM sources WHERE run_id=? AND source_id=?", (ctx.run_id, sid))
            if row is not None:
                w(fh, reference_entry(row))
                w(fh)
        if not cited:
            w(fh, "No sources are cited in this manuscript.")
            w(fh)
    os.replace(tmp, ctx.paths.book)
    stats.update(cited=len(cited), unresolved=unresolved, title=title,
                 pages_estimate=round(stats["words"] / max(1, cfg.words_per_page), 1))
    return stats


def methodology_summary(ctx: Any, scope: Optional[dict[str, Any]] = None) -> list[str]:
    db, rid, cfg = ctx.db, ctx.run_id, ctx.cfg
    q_total = db.scalar("SELECT COUNT(*) FROM queries WHERE run_id=?", (rid,), 0)
    q_done = db.scalar("SELECT COUNT(*) FROM queries WHERE run_id=? AND status='done'", (rid,), 0)
    found = db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=?", (rid,), 0)
    selected = db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND selected=1", (rid,), 0)
    by_status = {r["extraction_status"]: r["n"] for r in db.query(
        "SELECT extraction_status, COUNT(*) AS n FROM sources WHERE run_id=? AND selected=1 GROUP BY extraction_status", (rid,))}
    usable = db.scalar("SELECT COUNT(*) FROM sources WHERE run_id=? AND selected=1 AND extraction_status='extracted' "
                       "AND quality_score>=?", (rid, cfg.settings.research.min_quality_score), 0)
    providers = [r["provider"] for r in db.query("SELECT DISTINCT provider FROM search_calls WHERE run_id=?", (rid,))]
    models = [r["model"] for r in db.query("SELECT DISTINCT model FROM llm_calls WHERE run_id=? AND status='success'", (rid,))]
    stop = db.scalar("SELECT search_stop_reason FROM runs WHERE id=?", (rid,), "") or "n/a"
    return [
        f"- **Question.** {(scope or {}).get('research_question', cfg.topic)}",
        f"- **Search.** {q_done} of {q_total} planned queries were run through: {', '.join(providers) or 'n/a'}. "
        f"Searching stopped because: {stop}.",
        f"- **Sources.** {found} distinct sources were found after de-duplication by canonical URL and title; "
        f"{selected} were selected for reading (best ranked, at most {cfg.settings.research.max_sources_per_domain} per "
        f"domain); {by_status.get('extracted', 0)} were read in full, {by_status.get('duplicate', 0)} were duplicate "
        f"or syndicated copies and {by_status.get('snippet_only', 0)} could not be retrieved.",
        f"- **Quality.** Each source was assessed for authority, relevance and type of evidence; {usable} met the "
        f"quality threshold and were used as evidence.",
        "- **Claims.** Verifiable claims were extracted per source into a claim ledger, merged when equivalent, and "
        "marked corroborated, single-source or contested.",
        f"- **Writing.** Each section was drafted from a bounded set of ledger claims and retrieved passages "
        f"({ctx.retriever.mode}), then checked for unresolved or missing citations and reviewed per chapter.",
        f"- **Models.** {', '.join(models) or 'n/a'}{' (mock transport - no real model was called)' if ctx.is_mock else ''}.",
        "- Full detail: `methodology.md`, `sources.md`, `claims.jsonl` and `research_metrics.md` in the run folder.",
    ]


# --------------------------------------------------------------------------- companion documents
def render_sources_md(ctx: Any, cited: Optional[list[str]] = None) -> int:
    cited_set = set(cited if cited is not None else iter_cited(ctx))
    n = 0
    tmp = ctx.paths.sources_md.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        if ctx.is_mock:
            fh.write(MOCK_BANNER + "\n\n")
        fh.write("# Source register\n\nEvery source discovered during the run. *Cited* sources appear in the book's "
                 "References; the others were found but not used, were duplicates, or could not be retrieved.\n\n")
        for group, where in (("Cited in the book", None), ("Read but not cited", "extracted"),
                             ("Duplicate or syndicated copies", "duplicate"), ("Not retrieved (URL/snippet only)", "snippet_only"),
                             ("Discovered but not selected", "pending")):
            fh.write(f"## {group}\n\n")
            count = 0
            for row in ctx.db.iterate("SELECT * FROM sources WHERE run_id=? ORDER BY seq", (ctx.run_id,)):
                is_cited = row["source_id"] in cited_set
                if (where is None) != is_cited or (where is not None and row["extraction_status"] != where):
                    continue
                extra = []
                if row["quality_score"] is not None:
                    extra.append(f"quality {row['quality_score']:.2f}")
                if row["duplicate_of"]:
                    extra.append(f"duplicate of {row['duplicate_of']}")
                if row["extraction_error"]:
                    extra.append(f"not retrieved: {row['extraction_error']}")
                if row["extraction_method"]:
                    extra.append(f"via {row['extraction_method']}")
                extra.append(f"found by {row['provider']}")
                fh.write(f"- {reference_entry(row, with_anchor=False)} _{'; '.join(extra)}_\n")
                count += 1
                n += 1
            fh.write("\n" if count else "_None._\n\n")
    os.replace(tmp, ctx.paths.sources_md)
    return n


def render_methodology(ctx: Any) -> None:
    cfg = ctx.cfg
    scope = json.loads(ctx.paths.scope.read_text(encoding="utf-8")) if ctx.paths.scope.exists() else {}
    llm, s = cfg.settings.llm, cfg.settings.search
    lines = [MOCK_BANNER, ""] if ctx.is_mock else []
    lines += ["# Methodology", "", f"Run `{ctx.run_id}` - Deep Research Agent {__version__}, prompt templates "
              f"{PROMPT_VERSION}.", "", "## Scope", "",
              f"- Research question: {scope.get('research_question', cfg.topic)}",
              f"- In scope: {'; '.join(scope.get('scope_in', [])) or 'n/a'}",
              f"- Out of scope: {'; '.join(scope.get('scope_out', [])) or 'n/a'}",
              f"- Date assumptions: {scope.get('date_assumptions') or 'n/a'}",
              f"- Depth profile: {cfg.depth}; target {cfg.target_pages} pages ({cfg.total_words:,} words, {cfg.page_format}).",
              "", "## Pipeline", ""]
    lines += methodology_summary(ctx, scope)
    lines += ["", "## Search configuration", "",
              f"- Providers in priority order: {', '.join(p.name for p in ctx.search.providers) or 'none'}.",
              f"- Requested results per query: {s.max_results} (clamped to each provider's limit); depth: {s.depth}.",
              f"- Domain filters: include {s.include_domains or 'none'}; exclude {s.exclude_domains or 'none'}.",
              "- Keys rotate within a provider before falling back to the next provider.",
              "", "## Model routing", "",
              f"- Requests estimated above {llm.route_threshold_tokens:,} input tokens: {' -> '.join(llm.long_models)}.",
              f"- Requests at or below the threshold: {' -> '.join(llm.small_models)}.",
              f"- Per API key/project: first model, second model, then the next key. Up to {llm.retries} retries with "
              f"{llm.backoff_strategy} backoff (base {llm.backoff_base_s:g}s, cap {llm.backoff_cap_s:g}s, jitter).",
              "", "## Retrieval", "", f"- Mode used: {ctx.retriever.mode}.",
              f"- Local semantic retrieval: {'enabled' if ctx.semantic_status.get('available') else 'not used'} "
              f"({ctx.semantic_status.get('detail', '')}). No cloud embedding service is ever used.",
              f"- Chunking: about {cfg.settings.performance.chunk_tokens} tokens with "
              f"{cfg.settings.performance.chunk_overlap_tokens} tokens overlap.",
              "", "## Source quality criteria", "",
              "Authority (primary source, official documentation, peer-reviewed work, recognized institution, subject "
              "expert, reputable reporting, low confidence), relevance to the question, type of evidence, freshness "
              "where the topic is time-sensitive, independence (syndicated copies count once) and extraction status. "
              "Search-engine rank is never used as a truth signal.", "",
              "## Limitations", ""]
    lines += limitations_lines(ctx, max_per_kind=50)
    ctx.paths.methodology.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- PDF export
PDF_CSS = ("body { font-family: serif; font-size: 9.4pt; line-height: 1.35; } h1 { font-size: 17pt; margin-top: 0; } "
           "h2 { font-size: 12.5pt; } blockquote { color: #444; border-left: 2px solid #999; padding-left: 8px; } "
           "a { color: #1a4f8b; text-decoration: none; } p { text-align: justify; }")


#: Top-level headings that start a new PDF page (front-matter parts flow on together).
PDF_PAGE_BREAK_BEFORE = ("# Contents", "# Executive summary", "# Chapter ", "# Glossary", "# Appendix A", "# References")


def _pdf_sections(book: Path) -> Iterator[str]:
    """Yield the book one top-level part at a time (each starts on a new PDF page)."""
    buf: list[str] = []
    pending_anchor: list[str] = []
    with open(book, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("<a id=") and line.strip().endswith("</a>"):
                pending_anchor.append(line)
                continue
            if line.startswith("# ") and any(ln.strip() for ln in buf) and line.startswith(PDF_PAGE_BREAK_BEFORE):
                yield "".join(buf)
                buf = []
            buf += pending_anchor + [line]
            pending_anchor = []
    if buf or pending_anchor:
        yield "".join(buf + pending_anchor)


def export_pdf(book: Path, out: Path, paper: str = "A5", title: str = "") -> int:
    """Markdown -> PDF with a clickable outline. Returns the page count."""
    from markdown_pdf import MarkdownPdf, Section  # imported lazily: optional export

    pdf = MarkdownPdf(toc_level=2, optimize=True)
    for i, part in enumerate(_pdf_sections(book)):
        pdf.add_section(Section(part, toc=i > 0, paper_size=paper), user_css=PDF_CSS)
    pdf.meta["title"] = title or "Research book"
    pdf.meta["creator"] = f"Deep Research Agent {__version__}"
    tmp = out.with_suffix(".tmp.pdf")
    pdf.save(str(tmp))
    os.replace(tmp, out)
    import pymupdf

    with pymupdf.open(str(out)) as doc:
        return len(doc)


def strip_anchors(markdown: str) -> str:
    """For on-screen preview (Streamlit escapes raw HTML)."""
    return re.sub(r'^<a id="[^"]*"></a>\n?', "", markdown, flags=re.M)


__all__ = ["CITE", "assemble_chapter", "render_book", "render_sources_md", "render_methodology", "export_pdf",
           "strip_anchors", "iter_cited", "limitations_lines", "chapter_path", "fallback_opening", "MOCK_BANNER"]
