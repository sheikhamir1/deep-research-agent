"""Google adapters.

* ``GoogleCSEProvider`` - Custom Search JSON API. LEGACY: closed to new customers; existing
  customers must transition by 1 Jan 2027. Only usable with existing access + a configured
  Programmable Search Engine (cx).
* ``GeminiGroundingProvider`` - Gemini "Grounding with Google Search". A SEPARATE capability
  from CSE. Not available on the free API tier for Gemini 3+ models, so it is never used
  unless the user explicitly allows paid grounding.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from deep_research.schemas.research import ProviderTestResult, SearchResponse, SearchResult, SearchUsage
from deep_research.schemas.settings import GOOGLE_CSE_MAX_RESULTS
from deep_research.search.base import BaseProvider, SearchError, SearchFilters
from deep_research.utils.text import redact, utcnow

CSE_ENDPOINT = "https://www.googleapis.com/customsearch/v1"
CSE_NOTICE = ("LEGACY: Google's Custom Search JSON API is closed to new customers and existing customers must "
              "transition by 1 January 2027. Enable only if you already have access and a Programmable Search "
              "Engine ID (cx). 100 free queries/day, then paid, under Google's terms.")
GROUNDING_NOTICE = ("Gemini Search grounding is a separate, PAID-tier capability (not available on the free API tier "
                    "for Gemini 3+ models). It is never used in a free-only run and stays off unless you allow it.")
_DATE_RESTRICT = {"day": "d1", "week": "w1", "month": "m1", "year": "y1"}


class GoogleCSEProvider(BaseProvider):
    name = "google_cse"
    label = "Google Programmable Search (LEGACY)"
    capabilities = frozenset({"search"})
    max_results_limit = GOOGLE_CSE_MAX_RESULTS  # one request per query; each request is one billable query
    requires_key = True
    key_provider = "google_cse"
    legacy = True
    notice = CSE_NOTICE

    def __init__(self, cx: str = "", client: httpx.Client | None = None) -> None:
        self.cx = cx.strip()
        self._client = client or httpx.Client(timeout=30)

    @staticmethod
    def _error(resp: httpx.Response) -> SearchError:
        try:
            body = resp.json().get("error", {})
        except ValueError:
            body = {}
        message = redact(str(body.get("message") or resp.text[:200]))
        reasons = {str(e.get("reason", "")) for e in body.get("errors", []) or []}
        retry_after = resp.headers.get("Retry-After")
        ra = float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else None
        if resp.status_code == 429 or reasons & {"rateLimitExceeded", "userRateLimitExceeded"}:
            return SearchError("rate_limit", message, resp.status_code, ra)
        if reasons & {"dailyLimitExceeded", "quotaExceeded"}:
            return SearchError("quota", message, resp.status_code, ra)
        if resp.status_code == 400 and "api key not valid" in message.lower():
            return SearchError("auth", message, 400)
        if resp.status_code in (401,):
            return SearchError("auth", message, resp.status_code)
        if resp.status_code == 403:
            return SearchError("forbidden", message + " (Custom Search JSON API access is required; the API is "
                                                      "closed to new customers)", 403)
        if 400 <= resp.status_code < 500:
            return SearchError("bad_request", message, resp.status_code)
        return SearchError("transient", message, resp.status_code, ra)

    def search(self, query: str, *, api_key: str, max_results: int, depth: str, filters: SearchFilters,
               query_id: str) -> SearchResponse:
        if not self.cx:
            raise SearchError("bad_request", "no Programmable Search Engine ID (cx) configured")
        q = query
        if filters.include_domains:
            q += " (" + " OR ".join(f"site:{d}" for d in filters.include_domains[:8]) + ")"
        for d in filters.exclude_domains[:8]:
            q += f" -site:{d}"
        params: dict[str, Any] = {"key": api_key, "cx": self.cx, "q": q,
                                  "num": max(1, min(max_results, self.max_results_limit))}
        if filters.time_range in _DATE_RESTRICT:
            params["dateRestrict"] = _DATE_RESTRICT[filters.time_range]
        if filters.country:
            params["gl"] = filters.country[:2].lower()
        try:
            resp = self._client.get(CSE_ENDPOINT, params=params, timeout=filters.timeout_s)
        except httpx.HTTPError as exc:
            raise SearchError("transient", type(exc).__name__) from None  # never echo the URL (it holds the key)
        if resp.status_code != 200:
            raise self._error(resp)
        now = utcnow()
        results = []
        for rank, item in enumerate(resp.json().get("items") or [], start=1):
            meta = ((item.get("pagemap") or {}).get("metatags") or [{}])[0]
            results.append(SearchResult(
                provider=self.name, query_id=query_id, url=item.get("link", ""), title=item.get("title") or "",
                snippet=item.get("snippet") or "", retrieved_at=now, rank=rank,
                published_at=meta.get("article:published_time") or meta.get("og:updated_time"),
                metadata={"display_link": item.get("displayLink")}))
        return SearchResponse(results=[r for r in results if r.url], usage=SearchUsage(raw={"billable_queries": 1}))

    def test_connection(self, api_key: str) -> ProviderTestResult:
        """Eligibility test: one real (billable/quota-counted) query."""
        t0 = time.perf_counter()
        try:
            resp = self.search("connection test", api_key=api_key, max_results=1, depth="basic",
                               filters=SearchFilters(timeout_s=20), query_id="test")
        except SearchError as exc:
            return ProviderTestResult(ok=False, provider=self.name, detail=f"{exc.kind}: {exc.message}"[:240])
        return ProviderTestResult(ok=True, provider=self.name, latency_ms=int((time.perf_counter() - t0) * 1000),
                                  detail=f"eligible: {len(resp.results)} result(s). {CSE_NOTICE}")


class GeminiGroundingProvider(BaseProvider):
    name = "gemini_grounding"
    label = "Gemini Search grounding (paid tier)"
    capabilities = frozenset({"search"})
    max_results_limit = 20
    requires_key = True
    key_provider = "google"  # uses the Gemini API key pool - it is the same provider/credential
    notice = GROUNDING_NOTICE

    def __init__(self, model: str = "gemini-3.5-flash-lite") -> None:
        self.model = model
        self._clients: dict[str, Any] = {}

    @staticmethod
    def normalize(chunks: list[Any], query_id: str, limit: int) -> list[SearchResult]:
        """Grounding chunks -> SearchResult. URIs are Google redirect links that resolve to the source."""
        now = utcnow()
        out: list[SearchResult] = []
        for rank, chunk in enumerate(chunks, start=1):
            web = getattr(chunk, "web", None) or (chunk.get("web") if isinstance(chunk, dict) else None)
            uri = getattr(web, "uri", None) or (web.get("uri") if isinstance(web, dict) else None)
            title = getattr(web, "title", None) or (web.get("title") if isinstance(web, dict) else "") or ""
            if uri:
                out.append(SearchResult(provider="gemini_grounding", query_id=query_id, url=uri, title=title,
                                        retrieved_at=now, rank=rank, metadata={"grounding_redirect": True}))
        return out[:limit]

    def search(self, query: str, *, api_key: str, max_results: int, depth: str, filters: SearchFilters,
               query_id: str) -> SearchResponse:
        from google import genai
        from google.genai import errors, types

        if api_key not in self._clients:
            self._clients[api_key] = genai.Client(api_key=api_key)
        try:
            resp = self._clients[api_key].models.generate_content(
                model=self.model, contents=f"Find authoritative web sources about: {query}",
                config=types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())]))
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            kind = {429: "rate_limit", 401: "auth", 403: "forbidden", 400: "bad_request"}.get(code, "transient")
            raise SearchError(kind, redact(str(getattr(exc, "message", "") or exc)), code) from None
        except Exception as exc:
            raise SearchError("transient", type(exc).__name__) from None
        meta = resp.candidates[0].grounding_metadata if resp.candidates else None
        chunks = list(getattr(meta, "grounding_chunks", None) or [])
        return SearchResponse(results=self.normalize(chunks, query_id, max_results),
                              usage=SearchUsage(raw={"grounded_requests": 1}))

    def test_connection(self, api_key: str) -> ProviderTestResult:
        try:
            resp = self.search("connection test", api_key=api_key, max_results=1, depth="basic",
                               filters=SearchFilters(), query_id="test")
        except SearchError as exc:
            return ProviderTestResult(ok=False, provider=self.name, detail=f"{exc.kind}: {exc.message}"[:240])
        return ProviderTestResult(ok=True, provider=self.name, detail=f"{len(resp.results)} grounded source(s)")
