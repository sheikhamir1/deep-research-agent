"""Provider-neutral search interface.

Research nodes only ever see :class:`SearchResult` / :class:`ExtractedDocument`. Adding a
provider means writing one adapter class and registering it in ``search/router.py`` (``register_provider``) -
no LangGraph node changes.
"""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

from pydantic import BaseModel

from deep_research.schemas.research import ExtractedDocument, ProviderTestResult, SearchResponse


class SearchFilters(BaseModel):
    include_domains: list[str] = []
    exclude_domains: list[str] = []
    time_range: Optional[str] = None   # day | week | month | year (only applied when relevant)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    country: Optional[str] = None
    include_raw_content: bool = True
    timeout_s: float = 60.0


class SearchError(Exception):
    """Normalised search failure. kind: rate_limit | quota | auth | forbidden | bad_request | transient"""

    def __init__(self, kind: str, message: str = "", status: Optional[int] = None,
                 retry_after: Optional[float] = None) -> None:
        super().__init__(f"{kind}: {message}"[:400])
        self.kind = kind
        self.message = message
        self.status = status
        self.retry_after = retry_after


class SearchExhausted(Exception):
    """Every enabled provider (and every key of each) is unavailable for this query."""


@runtime_checkable
class SearchProvider(Protocol):
    name: str
    label: str
    capabilities: frozenset[str]       # subset of {"search", "extract", "raw_content"}
    max_results_limit: int
    requires_key: bool
    key_provider: str                  # which key pool this adapter draws from
    legacy: bool
    notice: str                        # caveat shown in the UI

    def search(self, query: str, *, api_key: str, max_results: int, depth: str, filters: SearchFilters,
               query_id: str) -> SearchResponse: ...

    def extract(self, urls: list[str], *, api_key: str) -> list[ExtractedDocument]: ...

    def test_connection(self, api_key: str) -> ProviderTestResult: ...


class BaseProvider:
    """Defaults shared by adapters."""

    name = "base"
    label = "Base"
    capabilities: frozenset[str] = frozenset({"search"})
    max_results_limit = 10
    requires_key = True
    key_provider = ""
    legacy = False
    notice = ""

    def extract(self, urls: list[str], *, api_key: str) -> list[ExtractedDocument]:
        raise NotImplementedError(f"{self.name} has no extract capability")
