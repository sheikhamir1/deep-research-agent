"""Mock LLM transport: deterministic, schema-valid responses with no network and no quota use.

Used for development, the automated tests, and the "Mock / demo" mode in Streamlit. All text
it produces is obvious placeholder prose. It reads ``LLMRequest.hints`` (small structured
facts supplied by the node) - real transports ignore hints entirely.
"""

from __future__ import annotations

import json
import random
import time
from typing import Any, Callable, Optional

from deep_research.llm.registry import ModelInfo
from deep_research.llm.tokens import estimate_tokens
from deep_research.llm.transport import LLMError, LLMRequest, LLMResponse, Usage

FACETS = ["terminology and definitions", "historical context", "how it works", "current developments",
          "competing views", "applications and case examples", "limitations and risks", "unresolved issues",
          "measurement and data", "policy and governance", "economics", "future directions"]
AUTHORITY_BY_DOMAIN = {
    "mock-university.example": "peer_reviewed", "mock-statistics.example": "primary_source",
    "mock-institute.example": "recognized_institution", "mock-journal.example": "peer_reviewed",
    "mock-news.example": "reputable_reporting", "mock-docs.example": "official_documentation",
    "mock-blog.example": "low_confidence", "mock-magazine.example": "reputable_reporting",
}
_BOOK_SENTENCES = [
    "This mock paragraph stands in for the analysis a writing model would produce about {title}.",
    "In a live run this passage would synthesise the retrieved evidence in original wording.",
    "The placeholder argument moves from context to mechanism before weighing competing views.",
    "Readers should treat every statement here as synthetic filler generated without any model call.",
    "A real section would compare sources, note disagreements and qualify uncertain findings.",
    "The structure, citations and word budget shown here are exercised exactly as in production.",
    "Where sources conflict, the production prompt asks the writer to present both positions.",
    "Transitions between ideas are kept so the compiled book reads as continuous prose.",
    "Any figure in a live run would appear with its unit, period and source context.",
    "Claims supported by a single source are attributed rather than presented as settled.",
]


def mock_section(hints: dict[str, Any], clean: bool = False) -> str:
    title = hints.get("section_title", "the section")
    budget = int(hints.get("budget_words", 600))
    sources = list(hints.get("allowed_ids") or [])
    rng = random.Random(f"{hints.get('chapter_no')}-{hints.get('section_no')}-{title}")
    paragraphs: list[str] = []
    words = 0
    i = 0
    while words < budget * 0.95:
        sentences = [rng.choice(_BOOK_SENTENCES).format(title=title) for _ in range(rng.randint(5, 6))]
        if sources:
            for pos in (1, len(sentences) - 1):
                sentences[pos] = sentences[pos].rstrip(".") + f" [{sources[i % len(sources)]}]."
                i += 1
        para = " ".join(sentences)
        paragraphs.append(para)
        words += len(para.split())
    if hints.get("inject_issue") and not clean:
        # Deliberate defect so the verify -> revise path is exercised in every mock run.
        paragraphs.insert(1, "A placeholder figure of 42 percent is asserted here for the year 2021 without any "
                             "supporting citation, which the verification node must catch and have rewritten.")
    summary = f"This mock section covered {title}. It cited {len(sources)} placeholder source(s)."
    return "\n\n".join(paragraphs) + f"\n\n---SUMMARY---\n{summary}"


def _scope(h: dict[str, Any]) -> dict[str, Any]:
    topic = h.get("topic", "the topic")
    return {"research_question": f"[MOCK] What does the available evidence say about {topic}?",
            "scope_in": [f"core concepts of {topic}", "history and current state", "applications and limitations"],
            "scope_out": ["personalised advice", "topics excluded by the user"],
            "audience": h.get("audience", "general reader"),
            "date_assumptions": "Mock assumption: foundational sources of any age are acceptable.",
            "success_criteria": ["every chapter cites stored sources", "contradictions are surfaced"],
            "key_terms": [f"{topic} (mock term {i})" for i in range(1, 5)],
            "time_sensitive": False, "high_stakes_domain": "none"}


def _plan(h: dict[str, Any]) -> dict[str, Any]:
    topic = h.get("topic", "the topic")
    n = int(h.get("max_subtopics", 8))
    return {"subtopics": [
        {"id": f"ST{i + 1:02d}", "title": f"{FACETS[i % len(FACETS)].capitalize()} of {topic}",
         "description": f"Mock subtopic covering {FACETS[i % len(FACETS)]}.", "facet": FACETS[i % len(FACETS)],
         "questions": [f"What is known about {FACETS[i % len(FACETS)]}?", "Which sources disagree, and why?"]}
        for i in range(min(n, len(FACETS)))]}


def _queries(h: dict[str, Any]) -> dict[str, Any]:
    angles = ["overview evidence", "data and statistics", "critique limitations", "case study", "recent review"]
    out = []
    for st in h.get("subtopics", []):
        for k in range(int(h.get("per_subtopic", 2))):
            out.append({"subtopic_id": st["id"], "query": f"{angles[k % len(angles)]} {st['title']}",
                        "purpose": angles[k % len(angles)]})
    return {"queries": out}


def _quality(h: dict[str, Any]) -> dict[str, Any]:
    out = []
    for s in h.get("sources", []):
        domain = s.get("domain", "")
        authority = next((v for k, v in AUTHORITY_BY_DOMAIN.items() if domain == k or domain.endswith("." + k)), "low_confidence")
        out.append({"source_id": s["source_id"], "authority": authority,
                    "relevance": 0.35 if authority == "low_confidence" else 0.8,
                    "evidence_type": "data" if "statistics" in s.get("domain", "") else "citations",
                    "substantive": True, "notes": "Mock assessment."})
    return {"assessments": out}


def _claims(h: dict[str, Any]) -> dict[str, Any]:
    sid, sub = h.get("source_id", "S000"), h.get("subtopic_id", "")
    topic = h.get("topic", "the topic")
    n = min(int(h.get("max_claims", 3)), 3)
    kinds = ["finding", "definition", "fact"]
    claims = [{"text": f"Mock claim {k + 1} drawn from source {sid}: a placeholder statement about {topic}.",
               "subtopic_id": sub, "claim_type": kinds[k % 3], "confidence": "medium", "quote": ""} for k in range(n)]
    # A shared claim so several sources corroborate the same ledger entry.
    claims.append({"text": f"Mock shared finding for {sub or 'the subtopic'}: placeholder sources agree on this point.",
                   "subtopic_id": sub, "claim_type": "finding", "confidence": "high", "quote": ""})
    return {"claims": claims}


def _consolidate(h: dict[str, Any]) -> dict[str, Any]:
    ids = list(h.get("claim_ids", []))
    sources = h.get("claim_sources", {})
    out: dict[str, Any] = {"merges": [], "conflicts": []}
    # First pair of claims that rest on different sources -> a (synthetic) disagreement to surface.
    for i, a in enumerate(ids):
        b = next((x for x in ids[i + 1:] if not set(sources.get(a, [a])) & set(sources.get(x, [x]))), None)
        if b is not None and len(ids) >= 4:
            out["conflicts"].append({"claim_a": a, "claim_b": b,
                                     "explanation": "Mock conflict: the two placeholder sources use different definitions."})
            break
    if len(ids) >= 8:
        out["merges"].append({"keep": ids[-2], "duplicates": [ids[-1]]})
    return out


def _gap(h: dict[str, Any]) -> dict[str, Any]:
    subs = h.get("subtopics", [])
    if int(h.get("iteration", 0)) == 0 and subs:
        st = subs[-1]
        return {"coverage_sufficient": False, "rationale": "Mock: one subtopic has thin coverage.",
                "gaps": [{"subtopic_id": st["id"], "description": "Mock gap: few independent sources.",
                          "suggested_queries": [f"independent evaluation {st['title']}",
                                                f"primary data {st['title']}"]}]}
    return {"coverage_sufficient": True, "rationale": "Mock: coverage judged sufficient.", "gaps": []}


def _outline(h: dict[str, Any]) -> dict[str, Any]:
    topic = h.get("topic", "the topic")
    subs = h.get("subtopics", []) or [{"id": "ST01", "title": topic}]
    n, m = int(h.get("chapters", 4)), int(h.get("sections_per_chapter", 2))
    stages = ["Foundations", "Context and History", "Mechanisms", "The Evidence", "Competing Perspectives",
              "Applications", "Case Examples", "Limitations", "Risks and Open Problems", "Future Directions",
              "Policy and Practice", "Measurement", "Emerging Questions", "Synthesis"]
    chapters = []
    for c in range(n):
        own = [subs[(c + j) % len(subs)]["id"] for j in range(min(2, len(subs)))]
        stage = "Synthesis" if c == n - 1 and n > 2 else stages[c % (len(stages) - 1)]
        chapters.append({"title": f"{stage}: {topic}", "purpose": f"Mock purpose for the {stage.lower()} chapter.",
                         "subtopic_ids": own,
                         "sections": [{"title": f"{stage} - part {s + 1}",
                                       "key_points": ["mock key point A", "mock key point B"]} for s in range(m)]})
    return {"title": f"[MOCK] {topic.title()}", "subtitle": "A synthetic demonstration manuscript",
            "thesis": f"Mock thesis: {topic} can be understood through evidence gathered from many sources.",
            "audience": h.get("audience", "general reader"), "tone": "clear, neutral, explanatory",
            "terminology": [{"term": f"Mock term {i}", "definition": f"Placeholder definition {i} related to {topic}."}
                            for i in range(1, 9)],
            "assumptions": ["All content is synthetic."], "reader_outcomes": ["Understand how the pipeline works."],
            "exclusions": ["Real-world conclusions"], "chapters": chapters}


def _review(h: dict[str, Any]) -> dict[str, Any]:
    flagged = list(h.get("flagged_sections", []))
    if flagged:
        return {"verdict": "revise", "summary": "Mock review: automated checks found unsupported statements.",
                "issues": [{"section_no": s, "issue_type": "unsupported_claim", "severity": "medium",
                            "description": "Mock reviewer: remove or cite the uncited figure."} for s in flagged]}
    return {"verdict": "pass", "issues": [], "summary": "Mock review: no issues."}


def _opening(h: dict[str, Any]) -> str:
    topic = h.get("topic", "the topic")
    filler = ("This mock opening stands in for a model-written summary. It introduces no facts and exists to show "
              "where the executive summary, motivation, research questions, definitions and reading guide appear. ")
    return (f"## Executive summary\n\n{filler * 3}\n\n## Why this topic matters\n\n{filler * 2}\n\n"
            f"## Research questions\n\n- [MOCK] What does the available evidence say about {topic}?\n\n"
            f"## Key definitions\n\n{filler}\n\n## How to read this book\n\n{filler}")


_JSON_TASKS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "scope": _scope, "plan": _plan, "queries": _queries, "quality": _quality, "claims": _claims,
    "consolidate": _consolidate, "gap_check": _gap, "outline": _outline, "review": _review,
    "editor": lambda h: {"consistent": True, "notes": ["Mock editor: terminology is consistent."], "gaps": []},
}


class MockTransport:
    name = "mock"
    is_mock = True

    def __init__(self, delay_s: float = 0.0, faults: bool = False,
                 fault_hook: Optional[Callable[[LLMRequest, str, int], None]] = None) -> None:
        self.delay_s = delay_s
        self.faults = faults
        self.fault_hook = fault_hook
        self.calls = 0

    def generate(self, req: LLMRequest, api_key: str, info: ModelInfo) -> LLMResponse:
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fault_hook is not None:
            self.fault_hook(req, api_key, self.calls)
        if self.faults:  # a few deterministic transient failures to demonstrate retry/backoff accounting
            if self.calls in (4, 5):
                raise LLMError("rate_limit", "mock 429: simulated rate limit", 429)
            if self.calls == 12:
                raise LLMError("server", "mock 503: simulated overload", 503)
            if self.calls == 19 and req.want_json:
                text = "this is deliberately not JSON"
                return LLMResponse(text, Usage(estimate_tokens(req.prompt), estimate_tokens(text), 0,
                                               estimate_tokens(req.prompt) + estimate_tokens(text), "actual"))
        if req.task_type in _JSON_TASKS:
            text = json.dumps(_JSON_TASKS[req.task_type](req.hints))
        elif req.task_type == "write_section":
            text = mock_section(req.hints)
        elif req.task_type == "revise_section":
            text = mock_section(req.hints, clean=True)
        elif req.task_type == "opening":
            text = _opening(req.hints)
        else:
            text = "{}" if req.want_json else "[MOCK] placeholder response."
        prompt_tokens = estimate_tokens(req.system) + estimate_tokens(req.prompt)
        out_tokens = estimate_tokens(text)
        thinking = 12 if info.family in ("gemma", "nvidia") else 0  # simulated, so the thinking column is exercised
        return LLMResponse(text=text, usage=Usage(prompt_tokens, out_tokens, thinking,
                                                  prompt_tokens + out_tokens + thinking, "actual"),
                           finish_reason="STOP")

    def model_info(self, api_key: str, model: str) -> dict[str, Any]:
        return {"name": f"models/{model}", "display_name": f"{model} (mock)", "input_token_limit": None,
                "output_token_limit": None, "supported_actions": ["generateContent"]}
