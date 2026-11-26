"""Page acquisition: robots-aware fetch, trafilatura extraction, fingerprints, bounded pipeline.

Access controls are respected: no logins, paywalls or CAPTCHAs are bypassed. A page that
cannot be read stays in the register as a URL/snippet-only source and is disclosed as such.
"""

from __future__ import annotations

import collections
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Iterable, Iterator, Optional
from urllib import robotparser
from urllib.parse import urlsplit

import httpx

from deep_research.ingest.normalize import is_public_http_url
from deep_research.schemas.research import ExtractedDocument

USER_AGENT = "DeepResearchAgent/1.0 (local research assistant; respects robots.txt)"
BLOCKED_STATUS = {401, 402, 403, 407, 429, 451}
NEAR_DUPLICATE_SIMILARITY = 0.92


class RobotsCache:
    """robots.txt per host, fetched once. Unknown/unreachable policies are treated conservatively."""

    def __init__(self, client: httpx.Client, timeout_s: float = 10.0) -> None:
        self._client = client
        self._timeout = timeout_s
        self._cache: dict[str, Optional[robotparser.RobotFileParser]] = {}

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._cache:
            self._cache[origin] = self._load(origin)
        parser = self._cache[origin]
        return parser.can_fetch(USER_AGENT, url) if parser is not None else False

    def _load(self, origin: str) -> Optional[robotparser.RobotFileParser]:
        parser = robotparser.RobotFileParser()
        try:
            resp = self._client.get(origin + "/robots.txt", timeout=self._timeout, follow_redirects=True)
        except httpx.HTTPError:
            return None  # unreachable: do not fetch
        if resp.status_code in (401, 403):
            return None  # site says no
        if resp.status_code >= 500:
            return None
        parser.parse(resp.text.splitlines() if resp.status_code == 200 else [])  # 404 => no restrictions
        return parser


def fetch_and_extract(url: str, client: httpx.Client, robots: RobotsCache, max_bytes: int = 3_000_000,
                      timeout_s: float = 25.0) -> ExtractedDocument:
    """Fetch one public page (streamed, size-capped) and extract main text with trafilatura."""
    if not is_public_http_url(url, resolve=True):
        return ExtractedDocument(url=url, status="blocked", error="not a public http(s) URL", method="direct")
    if not robots.allowed(url):
        return ExtractedDocument(url=url, status="blocked", error="disallowed by robots.txt", method="direct")
    try:
        with client.stream("GET", url, timeout=timeout_s, follow_redirects=True,
                           headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"}) as resp:
            if not is_public_http_url(str(resp.url)):
                return ExtractedDocument(url=url, status="blocked", error="redirected to a non-public address", method="direct")
            if resp.status_code in BLOCKED_STATUS:
                return ExtractedDocument(url=url, status="blocked", error=f"HTTP {resp.status_code} (access restricted)",
                                         method="direct")
            if resp.status_code >= 400:
                return ExtractedDocument(url=url, status="failed", error=f"HTTP {resp.status_code}", method="direct")
            ctype = resp.headers.get("content-type", "").lower()
            if ctype and not any(t in ctype for t in ("html", "xml", "text/plain")):
                return ExtractedDocument(url=url, status="failed", error=f"unsupported content type {ctype[:40]}",
                                         method="direct")
            body = bytearray()
            for chunk in resp.iter_bytes():  # stream, never buffer an unbounded response
                body.extend(chunk)
                if len(body) > max_bytes:
                    break
            encoding = resp.encoding or "utf-8"
    except httpx.HTTPError as exc:
        return ExtractedDocument(url=url, status="failed", error=type(exc).__name__, method="direct")

    import trafilatura

    html = bytes(body[:max_bytes]).decode(encoding, errors="replace")
    del body
    doc = trafilatura.bare_extraction(html, url=url, with_metadata=True, include_comments=False)
    text = (getattr(doc, "text", None) or "").strip() if doc is not None else ""
    if len(text) < 200:
        return ExtractedDocument(url=url, status="failed", error="no extractable main text", method="direct")
    return ExtractedDocument(
        url=url, status="extracted", text=text, title=getattr(doc, "title", "") or "",
        author=getattr(doc, "author", "") or "", publisher=getattr(doc, "sitename", "") or "",
        published_at=getattr(doc, "date", None), language=getattr(doc, "language", "") or "", method="direct")


def fingerprint(text: str) -> str:
    """Simhash of the content (trafilatura). Near-identical pages get near-identical hashes."""
    from trafilatura.deduplication import content_fingerprint

    return content_fingerprint(text)


def similarity(fp_a: str, fp_b: str) -> float:
    from trafilatura.deduplication import Simhash

    return Simhash(existing_hash=fp_a).similarity(Simhash(existing_hash=fp_b))


def text_overlap(a: str, b: str, n: int = 5, max_chars: int = 30_000) -> float:
    """Jaccard overlap of word n-grams (bounded prefix). Confirms a simhash near-duplicate candidate."""
    def shingles(text: str) -> set[int]:
        words = text[:max_chars].lower().split()
        return {hash(" ".join(words[i:i + n])) for i in range(max(1, len(words) - n + 1))}

    sa, sb = shingles(a), shingles(b)
    return len(sa & sb) / max(1, len(sa | sb))


class BoundedPipeline:
    """Producer/consumer with a bounded window: slow consumers block producers (backpressure).

    ``work(item)`` runs in a few threads; results are consumed on the caller's thread **in input order**,
    so decisions that depend on order (which of two duplicate pages is kept) are reproducible across runs
    and resumes. At most ``maxsize`` items are in flight or waiting at any time: a new item is only started
    when the consumer has taken the oldest result.
    """

    def __init__(self, maxsize: int = 4, workers: int = 2) -> None:
        self.maxsize = max(1, maxsize)
        self.workers = max(1, min(workers, self.maxsize))
        self.max_observed = 0  # most results that were ever finished and waiting for the consumer

    def run(self, items: Iterable[Any], work: Callable[[Any], Any]) -> Iterator[tuple[Any, Any]]:
        source = iter(items)
        window: "collections.deque[tuple[Any, Future[Any]]]" = collections.deque()
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="extract") as pool:
            def fill() -> None:
                while len(window) < self.maxsize:
                    try:
                        item = next(source)
                    except StopIteration:
                        return
                    window.append((item, pool.submit(work, item)))

            fill()
            while window:
                item, future = window.popleft()
                try:
                    result: Any = future.result()
                except Exception as exc:  # surfaced to the consumer, never swallowed
                    result = exc
                self.max_observed = max(self.max_observed, 1 + sum(1 for _, f in window if f.done()))
                yield item, result
                fill()
