"""URL canonicalisation, URL safety checks and prompt-injection screening."""

from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urlsplit, urlunsplit

from courlan import clean_url

_INJECTION = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+(instructions|prompts|rules)"
    r"|you are now\b|system prompt|reveal (your|the) (api key|secret|instructions)"
    r"|<\s*/?\s*(system|assistant)\s*>|BEGIN (SYSTEM|ADMIN) (PROMPT|MESSAGE)", re.I)


def canonical_url(url: str) -> str:
    """Stable dedup key: tracking params and fragment removed, host lowercased, no ``www.``."""
    cleaned = clean_url(url.strip()) or url.strip()  # courlan strips utm_*, fbclid, ...
    parts = urlsplit(cleaned)
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if parts.port and parts.port not in (80, 443):
        host = f"{host}:{parts.port}"
    path = re.sub(r"/+$", "", parts.path) or "/"
    return urlunsplit(("https", host, path, parts.query, ""))


def domain_of(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _is_private_host(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host in ("localhost",) or host.endswith((".local", ".internal", ".localhost"))
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast


def is_public_http_url(url: str, resolve: bool = False) -> bool:
    """Tool boundary: only public http(s) URLs may be fetched - no files, no local network."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    host = parts.hostname.lower()
    if _is_private_host(host):
        return False
    if resolve:
        try:
            infos = socket.getaddrinfo(host, parts.port or 443, proto=socket.IPPROTO_TCP)
        except OSError:
            return False
        if any(_is_private_host(info[4][0]) for info in infos):
            return False
    return True


def injection_suspected(text: str) -> bool:
    """Heuristic flag recorded as a quality signal. Sources are untrusted data either way."""
    return bool(_INJECTION.search(text[:20_000]))


def wrap_untrusted(source_id: str, text: str, title: str = "") -> str:
    """Delimit retrieved web text so the model can tell data from instructions."""
    safe = text.replace("</source>", "< /source>")
    title_attr = f' title="{title.replace(chr(34), chr(39))[:120]}"' if title else ""
    return f'<source id="{source_id}"{title_attr}>\n{safe}\n</source>'
