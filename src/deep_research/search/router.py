"""Search routing with per-provider key pools and health-aware failover.

Order: for the highest-priority enabled provider, try each healthy key (rotating on quota /
transient failure). Only when every key of that provider is unavailable does the router fall
back to the next enabled provider. Provider provenance is kept on every result and call row.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

from deep_research.observability.logging import EventLogger
from deep_research.schemas.research import ExtractedDocument, SearchResponse
from deep_research.schemas.settings import SearchSettings
from deep_research.search.base import SearchError, SearchExhausted, SearchFilters, SearchProvider
from deep_research.search.google import GeminiGroundingProvider, GoogleCSEProvider
from deep_research.search.mock import MockSearchProvider
from deep_research.search.tavily import TavilyProvider
from deep_research.storage.db import Database
from deep_research.utils.keypool import ApiKey, KeyPool
from deep_research.utils.text import redact, utcnow

# name -> factory(settings). Register additional adapters here; graph nodes never change.
PROVIDER_FACTORIES: dict[str, Callable[[SearchSettings], SearchProvider]] = {
    "tavily": lambda s: TavilyProvider(),
    "google_cse": lambda s: GoogleCSEProvider(cx=s.google_cse_cx),
    "gemini_grounding": lambda s: GeminiGroundingProvider(model=s.grounding_model),
}


def register_provider(name: str, factory: Callable[[SearchSettings], SearchProvider]) -> None:
    PROVIDER_FACTORIES[name] = factory


def build_providers(settings: SearchSettings, mode: str = "live") -> list[SearchProvider]:
    """Enabled providers in priority order. Mock mode uses only the mock provider."""
    if mode == "mock":
        return [MockSearchProvider()]
    order = list(settings.provider_priority) + [n for n in PROVIDER_FACTORIES if n not in settings.provider_priority]
    providers = []
    for name in order:
        if name not in PROVIDER_FACTORIES or not settings.enabled.get(name, False):
            continue
        if name == "gemini_grounding" and not settings.allow_paid_grounding:
            continue  # never silently rely on a paid capability
        providers.append(PROVIDER_FACTORIES[name](settings))
    return providers


class SearchRouter:
    def __init__(self, settings: SearchSettings, providers: list[SearchProvider], pools: dict[str, KeyPool],
                 db: Optional[Database] = None, run_id: str = "", events: Optional[EventLogger] = None,
                 sleep: Callable[[float], None] = time.sleep, is_mock: bool = False) -> None:
        self.s = settings
        self.providers = providers
        self.pools = pools
        self.db = db
        self.run_id = run_id
        self.events = events
        self._sleep = sleep
        self.is_mock = is_mock
        self.calls: list[dict[str, Any]] = []  # in-memory call log when no DB is attached (tests)

    # ------------------------------------------------------------------ helpers
    def filters(self) -> SearchFilters:
        s = self.s
        return SearchFilters(include_domains=s.include_domains, exclude_domains=s.exclude_domains,
                             time_range=s.time_range, start_date=s.start_date, end_date=s.end_date,
                             country=s.country, include_raw_content=s.include_raw_content,
                             timeout_s=s.request_timeout_s)

    def _keys(self, provider: SearchProvider) -> list[Optional[ApiKey]]:
        if not provider.requires_key:
            return [None]
        pool = self.pools.get(provider.key_provider)
        if pool is None:
            return []
        return [k for k in pool.usable() if pool.cooling(k) == 0]

    def health(self) -> dict[str, str]:
        out = {}
        for p in self.providers:
            if not p.requires_key:
                out[p.name] = "healthy"
            else:
                pool = self.pools.get(p.key_provider)
                out[p.name] = pool.health_status() if pool else "unavailable"
        return out

    def _log(self, node: str, provider: str, alias: str, query_id: str, max_results: int, count: int,
             duration_ms: int, status: str, http_status: Optional[int], error: str, credits: Optional[float],
             kind: str = "search") -> None:
        row = dict(run_id=self.run_id, node=node, provider=provider, key_alias=alias, query_id=query_id,
                   max_results=max_results, result_count=count, duration_ms=duration_ms, status=status,
                   http_status=http_status, error=redact(error)[:300], credits=credits, kind=kind, ts=utcnow(),
                   is_mock=int(self.is_mock))
        if self.db is None:
            self.calls.append(row)
        else:
            cols = list(row)
            self.db.execute(f"INSERT INTO search_calls({', '.join(cols)}) VALUES({', '.join('?' * len(cols))})",
                            [row[c] for c in cols])
        if self.events:
            self.events.emit(f"{kind}_request", level="info" if status == "success" else "warning", node=node,
                             status=status, duration_ms=duration_ms, item_count=count, provider=provider,
                             key=alias, query_id=query_id, max_results=max_results, http_status=http_status,
                             credits=credits, error=error[:200])

    def _handle_error(self, exc: SearchError, pool: Optional[KeyPool], key: Optional[ApiKey]) -> str:
        """Update key health. Returns 'retry' (same key), 'next_key' or 'next_provider'."""
        if pool is None or key is None:
            return "retry" if exc.kind == "transient" else "next_provider"
        if exc.kind == "auth":
            pool.mark_invalid(key, "invalid or revoked API key")
            return "next_key"
        if exc.kind in ("rate_limit", "quota"):
            # Respect Retry-After; cooldown applies to the key's whole project group.
            pool.cooldown(key, max(exc.retry_after or 0.0, self.s.key_cooldown_s), f"{exc.kind} ({exc.status})")
            return "next_key"
        if exc.kind == "transient":
            return "retry"
        if exc.kind == "forbidden":
            return "next_key"
        return "next_provider"  # bad_request: another key will not help

    # ------------------------------------------------------------------ search
    def search(self, query_id: str, query: str, node: str = "search_provider_batches",
               max_results: Optional[int] = None) -> SearchResponse:
        wanted = max_results or self.s.max_results
        filters = self.filters()
        last = "no search provider enabled"
        for provider in self.providers:
            limit = max(1, min(wanted, provider.max_results_limit))  # clamp instead of sending an invalid value
            pool = self.pools.get(provider.key_provider)
            keys = self._keys(provider)
            if not keys:
                last = f"{provider.name}: no healthy key"
                if self.events:
                    self.events.warning("search_provider_unavailable", node=node, provider=provider.name, summary=last)
                continue
            for key in keys:
                alias = key.alias if key else "n/a"
                attempt = 0
                while True:
                    attempt += 1
                    t0 = time.perf_counter()
                    try:
                        resp = provider.search(query, api_key=key.secret if key else "", max_results=limit,
                                               depth=self.s.depth, filters=filters, query_id=query_id)
                    except SearchError as exc:
                        ms = int((time.perf_counter() - t0) * 1000)
                        self._log(node, provider.name, alias, query_id, limit, 0, ms, "failed", exc.status,
                                  f"{exc.kind}: {exc.message}", None)
                        if pool and key:
                            pool.record_error(key, f"{exc.kind} {exc.status or ''}".strip())
                        last = f"{provider.name}/{alias}: {exc.kind}"
                        action = self._handle_error(exc, pool, key)
                        if action == "retry" and attempt <= self.s.transient_retries:
                            self._sleep(min(2.0 * attempt, 10.0))
                            continue
                        break_to = "provider" if action == "next_provider" else "key"
                        break
                    else:
                        ms = int((time.perf_counter() - t0) * 1000)
                        if pool and key:
                            pool.record_success(key)
                        for r in resp.results:
                            r.provider = provider.name  # provenance is always the adapter that answered
                        self._log(node, provider.name, alias, query_id, limit, len(resp.results), ms, "success",
                                  200, "", resp.usage.credits)
                        return resp
                if break_to == "provider":
                    break
        raise SearchExhausted(last)

    # ------------------------------------------------------------------ extract (optional capability)
    def extract(self, urls: list[str], node: str = "extract_source_batches") -> Optional[list[ExtractedDocument]]:
        """Provider-native extraction, or None when no enabled provider can do it right now."""
        for provider in self.providers:
            if "extract" not in provider.capabilities:
                continue
            pool = self.pools.get(provider.key_provider)
            for key in self._keys(provider):
                alias = key.alias if key else "n/a"
                t0 = time.perf_counter()
                try:
                    docs = provider.extract(urls, api_key=key.secret if key else "")
                except SearchError as exc:
                    ms = int((time.perf_counter() - t0) * 1000)
                    self._log(node, provider.name, alias, "", len(urls), 0, ms, "failed", exc.status,
                              f"{exc.kind}: {exc.message}", None, kind="extract")
                    if pool and key:
                        pool.record_error(key, exc.kind)
                    self._handle_error(exc, pool, key)
                    continue
                ms = int((time.perf_counter() - t0) * 1000)
                if pool and key:
                    pool.record_success(key)
                ok = sum(1 for d in docs if d.status == "extracted")
                self._log(node, provider.name, alias, "", len(urls), ok, ms, "success", 200, "", None, kind="extract")
                return docs
        return None
