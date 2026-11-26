"""Deterministic mock search provider for development, tests and demo runs.

It never touches the network. Everything it returns is synthetic and labelled as such, on
reserved ``.example`` domains, so mock output can never be mistaken for real research.
"""

from __future__ import annotations

import hashlib
import random

from deep_research.schemas.research import (ExtractedDocument, ProviderTestResult, SearchResponse, SearchResult,
                                            SearchUsage)
from deep_research.search.base import BaseProvider, SearchFilters
from deep_research.utils.text import slugify, utcnow

MOCK_DOMAINS = [
    ("mock-university.example", "Mock University Press", "peer_reviewed"),
    ("mock-statistics.example", "Mock National Statistics Office", "primary_source"),
    ("mock-institute.example", "Mock Policy Institute", "recognized_institution"),
    ("mock-journal.example", "Mock Journal of Studies", "peer_reviewed"),
    ("mock-news.example", "Mock Daily News", "reputable_reporting"),
    ("mock-docs.example", "Mock Official Documentation", "official_documentation"),
    ("mock-blog.example", "A Mock Personal Blog", "low_confidence"),
    ("mock-magazine.example", "Mock Magazine", "reputable_reporting"),
]
MOCK_SUBDOMAINS = ["", "press.", "data.", "research."]  # more hosts -> realistic per-domain diversity
_SENTENCES = [
    "This synthetic passage stands in for source material about {topic}.",
    "A placeholder finding states that {topic} developed in several distinct phases.",
    "The mock dataset reports a placeholder value of {n} percent for {topic} in {year}.",
    "Practitioners in this fictional account describe trade-offs when applying {topic}.",
    "A simulated critique argues that evidence on {topic} remains incomplete.",
    "Placeholder historical context links {topic} to earlier related work.",
    "The fictional authors define key terms used when discussing {topic}.",
    "A mock comparison contrasts two competing interpretations of {topic}.",
    "Limitations noted in this synthetic text include small samples and dated measurements.",
    "This sentence exists only so the pipeline has text to chunk, index and cite.",
]


def mock_text(seed: str, topic: str, words: int) -> str:
    rng = random.Random(seed)
    # A per-document vocabulary keeps synthetic pages distinct (only true copies look like duplicates).
    vocab = ["".join(rng.choice("bcdfghjklmnprstvz") + rng.choice("aeiou") for _ in range(rng.randint(2, 4))) for _ in range(40)]
    paragraphs, count = [], 0
    while count < words:
        sentences = []
        for _ in range(rng.randint(4, 6)):
            sentence = rng.choice(_SENTENCES).format(topic=topic, n=rng.randint(3, 97), year=rng.randint(1990, 2025))
            sentences.append(f"{sentence[:-1]} (placeholder note {rng.choice(vocab)} {rng.choice(vocab)} {rng.choice(vocab)}).")
        para = " ".join(sentences)
        paragraphs.append(para)
        count += len(para.split())
    return "MOCK SOURCE - synthetic placeholder content, not a real publication.\n\n" + "\n\n".join(paragraphs)


class MockSearchProvider(BaseProvider):
    name = "mock"
    label = "Mock search (no network)"
    capabilities = frozenset({"search", "extract", "raw_content"})
    max_results_limit = 20
    requires_key = False
    key_provider = "mock"
    notice = "Synthetic results for development and demos. No external API is called."

    def __init__(self, results_per_query: int = 6) -> None:
        self.results_per_query = results_per_query

    def search(self, query: str, *, api_key: str, max_results: int, depth: str, filters: SearchFilters,
               query_id: str) -> SearchResponse:
        seed = int(hashlib.sha256(query.encode()).hexdigest()[:8], 16)
        topic = " ".join(query.split()[:7])
        slug = slugify(" ".join(query.split()[:7]), 60)
        now = utcnow()
        n = min(max_results, self.results_per_query)
        results: list[SearchResult] = []
        for k in range(n):
            domain, publisher, _ = MOCK_DOMAINS[(seed + k) % len(MOCK_DOMAINS)]
            domain = MOCK_SUBDOMAINS[(seed // 7 + k) % len(MOCK_SUBDOMAINS)] + domain
            url = f"https://{domain}/articles/{slug}-{k}"
            words = 2600 if k == 0 else 700 + 150 * (k % 4)  # long pages exercise chunking and the long-context route
            content: str | None = mock_text(f"{slug}-{k}", topic, words)
            if k == n - 1 and n >= 4:
                content = None  # "blocked" page: stays a snippet-only source
            results.append(SearchResult(
                provider=self.name, query_id=query_id, url=url, title=f"[MOCK] {topic.title()} - {publisher} #{k}",
                snippet=f"Synthetic snippet about {topic} from {publisher}.", retrieved_at=now, rank=k + 1,
                published_at=f"{2015 + (seed + k) % 10}-0{1 + k % 9}-15", score=round(0.95 - 0.07 * k, 2),
                raw_content=content, metadata={"mock": True, "publisher": publisher}))
        if n >= 3:
            # Same page seen again with tracking parameters -> must merge by canonical URL.
            dup = results[0].model_copy(update={"url": results[0].url + "?utm_source=mock&utm_medium=test",
                                                "rank": n + 1, "raw_content": results[0].raw_content})
            # Syndicated copy on another domain -> same content fingerprint, different URL.
            other = MOCK_DOMAINS[(seed + 5) % len(MOCK_DOMAINS)][0]
            synd = results[1].model_copy(update={"url": f"https://{other}/syndicated/{slug}-1", "rank": n + 2,
                                                 "raw_content": results[1].raw_content,
                                                 "title": results[1].title + " (syndicated)"})
            results += [dup, synd]
        return SearchResponse(results=results, usage=SearchUsage(credits=0.0, raw={"mock": True}))

    def extract(self, urls: list[str], *, api_key: str) -> list[ExtractedDocument]:
        # Pages without provider-native content are "blocked" in the mock world.
        return [ExtractedDocument(url=u, status="blocked", error="mock: access restricted", method="mock_extract")
                for u in urls]

    def test_connection(self, api_key: str) -> ProviderTestResult:
        return ProviderTestResult(ok=True, provider=self.name, detail="mock provider - no network call", latency_ms=0)
