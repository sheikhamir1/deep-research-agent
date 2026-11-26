"""Tavily adapter (first-class provider) built on the official ``tavily-python`` SDK."""

from __future__ import annotations

import time
from typing import Any

from deep_research.schemas.research import (ExtractedDocument, ProviderTestResult, SearchResponse, SearchResult,
                                            SearchUsage)
from deep_research.schemas.settings import TAVILY_MAX_RESULTS
from deep_research.search.base import BaseProvider, SearchError, SearchFilters
from deep_research.utils.text import utcnow


def _wrap(exc: Exception) -> SearchError:
    """Map SDK / HTTP exceptions onto normalised kinds."""
    from tavily import errors as te

    name = type(exc).__name__
    msg = str(exc) or name
    if isinstance(exc, te.InvalidAPIKeyError) or isinstance(exc, te.MissingAPIKeyError):
        return SearchError("auth", msg, 401)
    if isinstance(exc, te.UsageLimitExceededError):
        # Tavily uses this for both rate limits (429) and exhausted plan credits (432/433).
        return SearchError("quota", msg, 429)
    if isinstance(exc, te.ForbiddenError):
        return SearchError("forbidden", msg, 403)
    if isinstance(exc, te.BadRequestError):
        return SearchError("bad_request", msg, 400)
    if isinstance(exc, te.TimeoutError) or "timeout" in name.lower():
        return SearchError("transient", msg, 408)
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 429:
        retry_after = getattr(exc, "response").headers.get("Retry-After")
        return SearchError("rate_limit", msg, 429, float(retry_after) if retry_after and retry_after.isdigit() else None)
    if status in (432, 433):
        return SearchError("quota", msg, status)
    if status == 401:
        return SearchError("auth", msg, 401)
    if status and 400 <= status < 500:
        return SearchError("bad_request", msg, status)
    return SearchError("transient", msg, status)


class TavilyProvider(BaseProvider):
    name = "tavily"
    label = "Tavily"
    capabilities = frozenset({"search", "extract", "raw_content"})
    max_results_limit = TAVILY_MAX_RESULTS  # documented endpoint maximum
    requires_key = True
    key_provider = "tavily"
    notice = "Search queries are sent to Tavily. Advanced depth costs more credits than basic."

    def __init__(self) -> None:
        self._clients: dict[str, Any] = {}

    def _client(self, api_key: str) -> Any:
        if api_key not in self._clients:
            from tavily import TavilyClient

            self._clients[api_key] = TavilyClient(api_key=api_key)
        return self._clients[api_key]

    def search(self, query: str, *, api_key: str, max_results: int, depth: str, filters: SearchFilters,
               query_id: str) -> SearchResponse:
        kwargs: dict[str, Any] = dict(
            query=query, max_results=max(1, min(max_results, self.max_results_limit)),
            search_depth="advanced" if depth == "advanced" else "basic", include_usage=True,
            timeout=filters.timeout_s,
        )
        if filters.include_raw_content:
            kwargs["include_raw_content"] = "markdown"  # provider-native content: no second fetch needed
        for key in ("time_range", "start_date", "end_date", "country"):
            if getattr(filters, key):
                kwargs[key] = getattr(filters, key)
        if filters.include_domains:
            kwargs["include_domains"] = filters.include_domains
        if filters.exclude_domains:
            kwargs["exclude_domains"] = filters.exclude_domains
        try:
            data = self._client(api_key).search(**kwargs)
        except Exception as exc:
            raise _wrap(exc) from None
        now = utcnow()
        results = [
            SearchResult(provider=self.name, query_id=query_id, url=item.get("url", ""), title=item.get("title") or "",
                         snippet=item.get("content") or "", published_at=item.get("published_date"),
                         retrieved_at=now, rank=rank, score=item.get("score"),
                         raw_content=item.get("raw_content") or None,
                         metadata={"request_id": data.get("request_id")})
            for rank, item in enumerate(data.get("results") or [], start=1) if item.get("url")
        ]
        usage = data.get("usage") or {}
        return SearchResponse(results=results, usage=SearchUsage(credits=usage.get("credits"), raw=usage))

    def extract(self, urls: list[str], *, api_key: str) -> list[ExtractedDocument]:
        try:
            data = self._client(api_key).extract(urls=urls, format="markdown", include_usage=True)
        except Exception as exc:
            raise _wrap(exc) from None
        docs = [ExtractedDocument(url=r.get("url", ""), status="extracted", text=r.get("raw_content") or "",
                                  method="tavily_extract") for r in data.get("results") or []]
        docs += [ExtractedDocument(url=f.get("url", ""), status="failed", error=str(f.get("error", ""))[:200],
                                   method="tavily_extract") for f in data.get("failed_results") or []]
        return docs

    def test_connection(self, api_key: str) -> ProviderTestResult:
        t0 = time.perf_counter()
        try:
            resp = self.search("connection test", api_key=api_key, max_results=1, depth="basic",
                               filters=SearchFilters(include_raw_content=False, timeout_s=20), query_id="test")
        except SearchError as exc:
            return ProviderTestResult(ok=False, provider=self.name, detail=f"{exc.kind}: {exc.message}"[:200])
        return ProviderTestResult(ok=True, provider=self.name, latency_ms=int((time.perf_counter() - t0) * 1000),
                                  detail=f"{len(resp.results)} result(s); credits used: {resp.usage.credits}")
