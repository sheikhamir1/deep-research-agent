"""Deterministic citation and evidence checks (no model involved).

These run on every section and again on the compiled manuscript, so citation integrity never
depends on a model "promising" it followed the rules.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Optional

from deep_research.utils.text import truncate, word_count

CITE = re.compile(r"\[S(\d{3,5})\]")
_CITE_GROUP = re.compile(r"\[(S\d{3,5}(?:\s*[,;]\s*S\d{3,5})+)\]")  # "[S001, S002]" -> "[S001][S002]"
_NUMERIC = re.compile(
    r"(\d[\d,.]*\s?(%|percent|per cent|million|billion|trillion|thousand)\b"
    r"|[$€£₹¥]\s?\d"
    r"|\b(1[5-9]|20)\d{2}\b"          # years
    r"|\b\d{1,3}(,\d{3})+\b"           # 1,200,000
    r"|\b\d+\.\d+\b)", re.I)
_QUOTE = re.compile(r"[\"“]([^\"“”]{20,600})[\"”]")
_SECTION_NUMBER = re.compile(r"^\s*\d+(\.\d+)*\s")


def normalize_citations(text: str) -> str:
    """Rewrite grouped citations into the canonical ``[S001][S002]`` form."""
    return _CITE_GROUP.sub(lambda m: "".join(f"[{p.strip()}]" for p in re.split(r"[,;]", m.group(1))), text)


def _norm_sid(digits: str) -> str:
    """Normalize a citation's numeric part to the canonical 3-digit form (S0012 -> S012)."""
    n = int(digits)
    return f"S{n:03d}" if n < 1000 else f"S{digits}"


def cited_ids(text: str) -> list[str]:
    seen: list[str] = []
    for m in CITE.finditer(text):
        sid = _norm_sid(m.group(1))
        if sid not in seen:
            seen.append(sid)
    return seen


def strip_unknown(text: str, allowed: Iterable[str]) -> tuple[str, list[str]]:
    """Remove citations that do not resolve to an allowed source. Returns (text, removed IDs)."""
    allowed_set = set(allowed)
    removed: list[str] = []

    def repl(m: re.Match[str]) -> str:
        sid = _norm_sid(m.group(1))
        if sid in allowed_set:
            return f"[{sid}]"
        removed.append(sid)
        return ""

    out = CITE.sub(repl, text)
    out = re.sub(r"[ \t]+([.,;:])", r"\1", out)
    return re.sub(r"[ \t]{2,}", " ", out), removed


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _is_prose(par: str) -> bool:
    return not par.startswith(("#", ">", "|", "```", "<a ", "---")) and word_count(par) >= 8


def unsupported_numeric_paragraphs(text: str) -> list[str]:
    """Paragraphs that state numbers, dates or amounts but carry no citation at all."""
    flagged = []
    for par in paragraphs(text):
        if not _is_prose(par) or CITE.search(par):
            continue
        body = _SECTION_NUMBER.sub("", par)
        if _NUMERIC.search(body):
            flagged.append(truncate(" ".join(par.split()), 160))
    return flagged


def uncited_ratio(text: str) -> float:
    prose = [p for p in paragraphs(text) if _is_prose(p)]
    if not prose:
        return 0.0
    return sum(1 for p in prose if not CITE.search(p)) / len(prose)


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def check_quotes(text: str, source_text: Optional[Callable[[str], str]] = None,
                 max_quote_words: int = 40) -> list[dict[str, Any]]:
    """Direct quotes must be short, attributed to a source, and actually present in that source."""
    issues: list[dict[str, Any]] = []
    for par in paragraphs(text):
        for m in _QUOTE.finditer(par):
            quote = m.group(1).strip()
            words = word_count(quote)
            if words < 6:
                continue
            excerpt = truncate(quote, 90)
            if words > max_quote_words:
                issues.append({"type": "quote_too_long", "severity": "medium",
                               "description": f"Quotation of {words} words exceeds the {max_quote_words}-word limit: \"{excerpt}\""})
            nearby = cited_ids(par[m.end(): m.end() + 80]) or cited_ids(par[max(0, m.start() - 20): m.end() + 200])
            if not nearby:
                issues.append({"type": "quote_unattributed", "severity": "high",
                               "description": f"Quotation has no citation: \"{excerpt}\""})
                continue
            if source_text is not None:
                needle = _squash(quote)
                found = False
                checked = False
                for sid in nearby:
                    body = source_text(sid)
                    if body:
                        checked = True
                        if needle and needle in _squash(body):
                            found = True
                            break
                if checked and not found:
                    issues.append({"type": "quote_not_found", "severity": "high",
                                   "description": f"Quotation was not found in cited source(s) {', '.join(nearby)}: \"{excerpt}\""})
    return issues


def check_section(text: str, allowed: Iterable[str], budget_words: int = 0,
                  source_text: Optional[Callable[[str], str]] = None, max_quote_words: int = 40,
                  evidence_available: bool = True) -> list[dict[str, Any]]:
    """All deterministic checks for one section. Severity 'medium'/'high' triggers a revision."""
    allowed_set = set(allowed)
    issues: list[dict[str, Any]] = []
    unknown = [sid for sid in cited_ids(text) if sid not in allowed_set]
    if unknown:
        issues.append({"type": "citation_unresolved", "severity": "high",
                       "description": f"Citations do not resolve to provided sources: {', '.join(unknown)}"})
    for excerpt in unsupported_numeric_paragraphs(text):
        issues.append({"type": "unsupported_numeric_claim", "severity": "medium",
                       "description": f"Numbers/dates without any citation: \"{excerpt}\""})
    issues += check_quotes(text, source_text, max_quote_words)
    if evidence_available and word_count(text) > 150 and not cited_ids(text):
        issues.append({"type": "no_citations", "severity": "medium",
                       "description": "Section makes no reference to any source although evidence was provided."})
    if budget_words:
        words = word_count(text)
        if words < budget_words * 0.6 or words > budget_words * 1.5:
            issues.append({"type": "budget", "severity": "low",
                           "description": f"Section has {words} words against a budget of {budget_words}."})
    return issues


def needs_revision(issues: Iterable[dict[str, Any]]) -> bool:
    return any(i.get("severity") in ("medium", "high") for i in issues)


def linkify(text: str) -> str:
    """Turn ``[S001]`` into a link to its entry in the References section of the compiled book."""
    return CITE.sub(lambda m: "[[" + _norm_sid(m.group(1)) + "]](#ref-" + _norm_sid(m.group(1)) + ")", text)
