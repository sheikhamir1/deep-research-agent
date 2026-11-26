"""Source quality scoring: deterministic signals combined with the model's assessment.

Search rank is never treated as proof of authority. A source that could not be inspected
(snippet-only) is always scored down, because it cannot substantiate an important claim.
"""

from __future__ import annotations

from typing import Any, Mapping

from deep_research.schemas.research import SourceAssessment

AUTHORITY_WEIGHT = {
    "primary_source": 1.0, "official_documentation": 0.95, "peer_reviewed": 0.95,
    "recognized_institution": 0.85, "subject_expert": 0.75, "reputable_reporting": 0.7, "low_confidence": 0.3,
}
EVIDENCE_WEIGHT = {"data": 1.0, "methodology": 0.95, "citations": 0.9, "first_hand": 0.85, "opinion": 0.55,
                   "unsupported": 0.35}
AUTHORITY_LABEL = {
    "primary_source": "Primary source", "official_documentation": "Official documentation",
    "peer_reviewed": "Peer-reviewed work", "recognized_institution": "Recognized institution",
    "subject_expert": "Subject expert", "reputable_reporting": "Reputable reporting",
    "low_confidence": "Low-confidence source",
}


def domain_class(domain: str) -> str:
    d = domain.lower()
    if d.endswith((".gov", ".mil", ".int")) or ".gov." in d or d.endswith(".europa.eu"):
        return "government"
    if d.endswith(".edu") or ".ac." in d or ".edu." in d:
        return "academic"
    if d.endswith(".org"):
        return "organisation"
    return "other"


def heuristic_signals(row: Mapping[str, Any], injection: bool = False) -> dict[str, Any]:
    return {
        "domain_class": domain_class(row["domain"] or ""),
        "has_author": bool(row["author"]),
        "has_publisher": bool(row["publisher"]),
        "has_published_date": bool(row["published_at"]),
        "word_count": int(row["word_count"] or 0),
        "extraction_status": row["extraction_status"],
        "injection_suspected": injection,
    }


def heuristic_assessment(row: Mapping[str, Any]) -> SourceAssessment:
    """Deterministic fallback used only when the model assessment is unavailable (flagged as such)."""
    cls = domain_class(row["domain"] or "")
    authority = {"government": "primary_source", "academic": "recognized_institution"}.get(cls, "low_confidence")
    evidence = "citations" if (row["word_count"] or 0) > 1500 else "unsupported"
    return SourceAssessment(source_id=row["source_id"], authority=authority, relevance=0.5, evidence_type=evidence,
                            substantive=(row["word_count"] or 0) > 300, notes="heuristic fallback (no model assessment)")


def quality_score(assessment: SourceAssessment, signals: Mapping[str, Any]) -> float:
    score = (0.5 * AUTHORITY_WEIGHT.get(assessment.authority, 0.3) + 0.3 * assessment.relevance
             + 0.2 * EVIDENCE_WEIGHT.get(assessment.evidence_type, 0.35))
    if signals.get("extraction_status") != "extracted":
        score *= 0.6   # snippet-only / inaccessible: a discovery clue, not inspectable evidence
    if not assessment.substantive:
        score *= 0.7   # passing mention only
    if signals.get("injection_suspected"):
        score *= 0.8
    if signals.get("word_count", 0) and signals["word_count"] < 150:
        score *= 0.85
    return round(max(0.0, min(1.0, score)), 3)
