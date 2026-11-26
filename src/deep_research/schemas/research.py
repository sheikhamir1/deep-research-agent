"""Domain records and the structured-output schemas every LLM response is validated against."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------- search / ingest
class SearchResult(BaseModel):
    """Provider-neutral search hit. Research nodes never see provider-specific shapes."""

    id: Optional[int] = None
    provider: str
    query_id: str
    url: str
    title: str = ""
    snippet: str = ""
    published_at: Optional[str] = None
    retrieved_at: str = ""
    rank: int = 0
    score: Optional[float] = None
    raw_content: Optional[str] = Field(default=None, exclude=True)  # persisted to a file, not the DB
    raw_content_ref: Optional[str] = None
    metadata: dict[str, Any] = {}


class SearchUsage(BaseModel):
    credits: Optional[float] = None
    requests: int = 1
    raw: dict[str, Any] = {}


class SearchResponse(BaseModel):
    results: list[SearchResult] = []
    usage: SearchUsage = SearchUsage()


class ExtractedDocument(BaseModel):
    url: str
    status: Literal["extracted", "snippet_only", "blocked", "failed"] = "extracted"
    text: str = ""
    title: str = ""
    author: str = ""
    publisher: str = ""
    published_at: Optional[str] = None
    language: str = ""
    method: str = ""
    error: str = ""


class ProviderTestResult(BaseModel):
    ok: bool
    provider: str
    detail: str = ""
    latency_ms: Optional[int] = None


# --------------------------------------------------------------------------- LLM outputs
def _choice(value: Any, allowed: tuple[str, ...], default: str) -> str:
    v = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    return v if v in allowed else default


HIGH_STAKES = ("none", "medical", "legal", "financial", "other")


class ScopeOut(BaseModel):
    research_question: str
    scope_in: list[str] = []
    scope_out: list[str] = []
    audience: str = ""
    date_assumptions: str = ""
    success_criteria: list[str] = []
    key_terms: list[str] = []
    time_sensitive: bool = False
    high_stakes_domain: str = "none"

    @field_validator("high_stakes_domain", mode="before")
    @classmethod
    def _hs(cls, v: Any) -> str:
        return _choice(v, HIGH_STAKES, "none")


class SubtopicOut(BaseModel):
    id: str = ""
    title: str
    description: str = ""
    facet: str = ""
    questions: list[str] = []


class PlanOut(BaseModel):
    subtopics: list[SubtopicOut] = Field(min_length=1)


class QueryOut(BaseModel):
    subtopic_id: str = ""
    query: str
    purpose: str = ""


class QueriesOut(BaseModel):
    queries: list[QueryOut] = []


AUTHORITY = (
    "primary_source", "official_documentation", "peer_reviewed", "recognized_institution",
    "subject_expert", "reputable_reporting", "low_confidence",
)
EVIDENCE_TYPE = ("data", "methodology", "citations", "first_hand", "opinion", "unsupported")


class SourceAssessment(BaseModel):
    source_id: str
    authority: str = "low_confidence"
    relevance: float = 0.5
    evidence_type: str = "unsupported"
    substantive: bool = True
    notes: str = ""

    @field_validator("authority", mode="before")
    @classmethod
    def _auth(cls, v: Any) -> str:
        return _choice(v, AUTHORITY, "low_confidence")

    @field_validator("evidence_type", mode="before")
    @classmethod
    def _ev(cls, v: Any) -> str:
        return _choice(v, EVIDENCE_TYPE, "unsupported")

    @field_validator("relevance", mode="before")
    @classmethod
    def _rel(cls, v: Any) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.5
        if f > 1.0:  # tolerate 0-5 or 0-10 scales
            f = f / 5.0 if f <= 5.0 else f / 10.0
        return max(0.0, min(1.0, f))


class QualityOut(BaseModel):
    assessments: list[SourceAssessment] = []


CLAIM_TYPES = ("fact", "statistic", "definition", "finding", "opinion")
CONFIDENCE = ("high", "medium", "low")


class ClaimOut(BaseModel):
    text: str
    subtopic_id: str = ""
    claim_type: str = "fact"
    confidence: str = "medium"
    quote: str = ""

    @field_validator("claim_type", mode="before")
    @classmethod
    def _ct(cls, v: Any) -> str:
        return _choice(v, CLAIM_TYPES, "fact")

    @field_validator("confidence", mode="before")
    @classmethod
    def _cf(cls, v: Any) -> str:
        return _choice(v, CONFIDENCE, "medium")


class ClaimsOut(BaseModel):
    claims: list[ClaimOut] = []


class MergeGroup(BaseModel):
    keep: str
    duplicates: list[str] = []


class Conflict(BaseModel):
    claim_a: str
    claim_b: str
    explanation: str = ""


class ConsolidateOut(BaseModel):
    merges: list[MergeGroup] = []
    conflicts: list[Conflict] = []


class GapItem(BaseModel):
    subtopic_id: str = ""
    description: str
    suggested_queries: list[str] = []


class GapOut(BaseModel):
    coverage_sufficient: bool
    rationale: str = ""
    gaps: list[GapItem] = []


class TermDef(BaseModel):
    term: str
    definition: str = ""


class SectionPlan(BaseModel):
    title: str
    key_points: list[str] = []


class ChapterPlan(BaseModel):
    title: str
    purpose: str = ""
    subtopic_ids: list[str] = []
    sections: list[SectionPlan] = Field(min_length=1)


class OutlineOut(BaseModel):
    """The 'book bible' plus the chapter outline."""

    title: str
    subtitle: str = ""
    thesis: str = ""
    audience: str = ""
    tone: str = ""
    terminology: list[TermDef] = []
    assumptions: list[str] = []
    reader_outcomes: list[str] = []
    exclusions: list[str] = []
    chapters: list[ChapterPlan] = Field(min_length=1)


ISSUE_TYPES = ("unsupported_claim", "citation", "coherence", "duplication", "balance", "clarity", "budget", "other")
SEVERITY = ("low", "medium", "high")


class ReviewIssue(BaseModel):
    section_no: int = 0
    issue_type: str = "other"
    severity: str = "medium"
    description: str = ""

    @field_validator("issue_type", mode="before")
    @classmethod
    def _it(cls, v: Any) -> str:
        return _choice(v, ISSUE_TYPES, "other")

    @field_validator("severity", mode="before")
    @classmethod
    def _sv(cls, v: Any) -> str:
        return _choice(v, SEVERITY, "medium")


class ReviewOut(BaseModel):
    verdict: str = "pass"
    issues: list[ReviewIssue] = []
    summary: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def _vd(cls, v: Any) -> str:
        return _choice(v, ("pass", "revise"), "pass")


class EditorOut(BaseModel):
    consistent: bool = True
    notes: list[str] = []
    gaps: list[str] = []
