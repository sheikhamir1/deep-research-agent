"""Search failover: same-provider key rotation first, then provider fallback; provenance retained."""

from __future__ import annotations

import httpx
import pytest

from conftest import FakeClock, make_keys
from deep_research.schemas.research import ProviderTestResult, SearchResponse, SearchResult
from deep_research.schemas.settings import SearchSettings
from deep_research.search.base import BaseProvider, SearchError, SearchExhausted, SearchProvider
from deep_research.search.google import GeminiGroundingProvider, GoogleCSEProvider
from deep_research.search.mock import MockSearchProvider
from deep_research.search.router import SearchRouter, build_providers
from deep_research.search.tavily import TavilyProvider
from deep_research.utils.keypool import KeyPool


class FakeProvider(BaseProvider):
    capabilities = frozenset({"search"})
    requires_key = True

    def __init__(self, name: str, behaviour, limit: int = 20):
        self.name = self.key_provider = name
        self.label = name
        self.max_results_limit = limit
        self.behaviour = behaviour  # (api_key, call_no) -> None | raises SearchError
        self.seen: list[tuple[str, int]] = []

    def search(self, query, *, api_key, max_results, depth, filters, query_id):
        self.seen.append((api_key, max_results))
        self.behaviour(api_key, len(self.seen))
        return SearchResponse(results=[SearchResult(provider="WRONG", query_id=query_id,
                                                    url=f"https://example.org/{self.name}", title="t")])

    def test_connection(self, api_key):
        return ProviderTestResult(ok=True, provider=self.name)


def router_with(providers, pools, **settings):
    clock = FakeClock()
    for pool in pools.values():
        pool.clock = clock.time
    return SearchRouter(SearchSettings(**settings), providers, pools, sleep=clock.sleep), clock


def quota(status=429, retry_after=None):
    return SearchError("quota", "usage limit exceeded", status, retry_after)


def test_adapters_satisfy_protocol_and_documented_limits():
    for provider in (TavilyProvider(), GoogleCSEProvider(cx="x"), GeminiGroundingProvider(), MockSearchProvider()):
        assert isinstance(provider, SearchProvider)
    assert TavilyProvider.max_results_limit == 20 and SearchSettings().max_results == 20
    assert SearchSettings(max_results=99).max_results == 20  # clamped, not rejected
    assert GoogleCSEProvider.legacy and "closed to new customers" in GoogleCSEProvider.notice


def test_key_exhaustion_rotates_within_provider_before_fallback():
    def tavily_behaviour(key, n):
        if key == "TV-1":
            raise quota()

    tavily = FakeProvider("tavily", tavily_behaviour)
    google = FakeProvider("google_cse", lambda k, n: None, limit=10)
    pools = {"tavily": KeyPool("tavily", make_keys([("TV-1", ""), ("TV-2", "")], "tavily")),
             "google_cse": KeyPool("google_cse", make_keys([("CSE-1", "")], "google_cse"))}
    router, _ = router_with([tavily, google], pools)
    resp = router.search("Q001", "what is tea")
    assert [k for k, _ in tavily.seen] == ["TV-1", "TV-2"] and google.seen == []
    assert resp.results[0].provider == "tavily"  # provenance set by the router, not trusted from the adapter
    assert [(c["provider"], c["key_alias"], c["status"]) for c in router.calls] == [
        ("tavily", "tavily_key_01", "failed"), ("tavily", "tavily_key_02", "success")]
    # the exhausted key is cooling down and is skipped next time
    router.search("Q002", "more tea")
    assert [k for k, _ in tavily.seen] == ["TV-1", "TV-2", "TV-2"]


def test_all_keys_unavailable_falls_back_to_next_provider_with_clamped_results():
    tavily = FakeProvider("tavily", lambda k, n: (_ for _ in ()).throw(quota()))
    google = FakeProvider("google_cse", lambda k, n: None, limit=10)
    pools = {"tavily": KeyPool("tavily", make_keys([("TV-1", ""), ("TV-2", "")], "tavily")),
             "google_cse": KeyPool("google_cse", make_keys([("CSE-1", "")], "google_cse"))}
    router, _ = router_with([tavily, google], pools)
    resp = router.search("Q001", "what is tea")
    assert resp.results[0].provider == "google_cse" and resp.results[0].query_id == "Q001"
    assert [m for _, m in tavily.seen] == [20, 20] and google.seen == [("CSE-1", 10)]
    assert router.health() == {"tavily": "cooldown", "google_cse": "healthy"}
    assert all("TV-1" not in str(c) and "CSE-1" not in str(c) for c in router.calls)  # aliases only


def test_everything_down_raises_exhausted_and_keys_never_cross_providers():
    tavily = FakeProvider("tavily", lambda k, n: (_ for _ in ()).throw(SearchError("auth", "bad key", 401)))
    pools = {"tavily": KeyPool("tavily", make_keys([("TV-1", "")], "tavily")),
             "google_cse": KeyPool("google_cse", make_keys([("CSE-1", "")], "google_cse"))}
    router, _ = router_with([tavily], pools)
    with pytest.raises(SearchExhausted):
        router.search("Q001", "q")
    assert pools["tavily"].keys[0].status == "invalid"
    assert all(k == "TV-1" for k, _ in tavily.seen)
    with pytest.raises(ValueError):
        KeyPool("tavily", make_keys([("CSE-1", "")], "google_cse"))


def test_transient_error_retries_same_key_boundedly_and_respects_retry_after():
    state = {"n": 0}

    def flaky(key, n):
        state["n"] += 1
        if state["n"] <= 2:
            raise SearchError("transient", "503", 503)

    provider = FakeProvider("tavily", flaky)
    pool = KeyPool("tavily", make_keys([("TV-1", "")], "tavily"))
    router, clock = router_with([provider], {"tavily": pool}, transient_retries=2)
    router.search("Q1", "q")
    assert len(provider.seen) == 3 and clock.slept == [2.0, 4.0]

    limited = FakeProvider("tavily", lambda k, n: (_ for _ in ()).throw(SearchError("rate_limit", "slow", 429, 300)))
    pool2 = KeyPool("tavily", make_keys([("TV-1", "")], "tavily"))
    router2, clock2 = router_with([limited], {"tavily": pool2}, key_cooldown_s=60)
    with pytest.raises(SearchExhausted):
        router2.search("Q1", "q")
    assert pool2.cooling(pool2.keys[0]) == pytest.approx(300)  # Retry-After wins over the default cooldown


def test_build_providers_respects_enablement_priority_and_paid_grounding_guard():
    s = SearchSettings(enabled={"tavily": True, "google_cse": True, "gemini_grounding": True},
                       provider_priority=["google_cse", "tavily", "gemini_grounding"])
    assert [p.name for p in build_providers(s)] == ["google_cse", "tavily"]  # grounding needs explicit paid opt-in
    s.allow_paid_grounding = True
    assert [p.name for p in build_providers(s)] == ["google_cse", "tavily", "gemini_grounding"]
    assert [p.name for p in build_providers(SearchSettings())] == ["tavily"]  # CSE is off by default (legacy)
    assert [p.name for p in build_providers(s, mode="mock")] == ["mock"]


def test_google_cse_adapter_normalises_and_classifies_errors_without_leaking_key():
    def handler(request: httpx.Request) -> httpx.Response:
        if "quota" in request.url.params["q"]:
            return httpx.Response(403, json={"error": {"message": "Quota exceeded", "errors": [{"reason": "dailyLimitExceeded"}]}})
        if "closed" in request.url.params["q"]:
            return httpx.Response(403, json={"error": {"message": "API not enabled", "errors": [{"reason": "accessNotConfigured"}]}})
        assert request.url.params["num"] == "10" and request.url.params["cx"] == "cx123"
        return httpx.Response(200, json={"items": [{"link": "https://a.example/x", "title": "A", "snippet": "s",
                                                    "pagemap": {"metatags": [{"article:published_time": "2024-01-02"}]}}]})

    provider = GoogleCSEProvider(cx="cx123", client=httpx.Client(transport=httpx.MockTransport(handler)))
    from deep_research.search.base import SearchFilters
    resp = provider.search("tea", api_key="CSE-SECRET", max_results=50, depth="basic", filters=SearchFilters(), query_id="Q1")
    assert resp.results[0].model_dump(include={"provider", "url", "published_at", "rank"}) == {
        "provider": "google_cse", "url": "https://a.example/x", "published_at": "2024-01-02", "rank": 1}
    with pytest.raises(SearchError) as e1:
        provider.search("quota", api_key="CSE-SECRET", max_results=5, depth="basic", filters=SearchFilters(), query_id="Q")
    with pytest.raises(SearchError) as e2:
        provider.search("closed", api_key="CSE-SECRET", max_results=5, depth="basic", filters=SearchFilters(), query_id="Q")
    assert e1.value.kind == "quota" and e2.value.kind == "forbidden"
    assert "CSE-SECRET" not in str(e1.value) + str(e2.value)
    assert GoogleCSEProvider(cx="").test_connection("k").ok is False


def test_grounding_normalisation_and_mock_provider_is_deterministic_and_labelled():
    chunks = [{"web": {"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc", "title": "src"}}, {"web": {}}]
    out = GeminiGroundingProvider.normalize(chunks, "Q1", 5)
    assert len(out) == 1 and out[0].provider == "gemini_grounding" and out[0].metadata["grounding_redirect"]

    from deep_research.search.base import SearchFilters
    mock = MockSearchProvider()
    a = mock.search("history of tea", api_key="", max_results=20, depth="advanced", filters=SearchFilters(), query_id="Q1")
    b = mock.search("history of tea", api_key="", max_results=20, depth="advanced", filters=SearchFilters(), query_id="Q1")
    assert [r.url for r in a.results] == [r.url for r in b.results]
    assert all(".example/" in r.url and r.title.startswith("[MOCK]") for r in a.results)
    assert any(r.raw_content is None for r in a.results) and any("utm_source" in r.url for r in a.results)
