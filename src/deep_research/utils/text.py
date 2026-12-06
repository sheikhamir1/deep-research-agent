"""Small shared text helpers only."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import datetime, timezone

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),      # Google API keys
    re.compile(r"tvly-[0-9A-Za-z_\-]{8,}"),      # Tavily keys
    re.compile(r"nvapi-[0-9A-Za-z_\-]{10,}"),    # NVIDIA NIM keys
    re.compile(r"hf_[0-9A-Za-z]{20,}"),          # HuggingFace tokens
    re.compile(r"(?i)(key|token|secret)=([^&\s\"']{6,})"),
]


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def slugify(text: str, max_len: int = 60) -> str:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", norm).strip("-").lower()
    return (slug[:max_len].rstrip("-")) or "untitled"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'’-]+\b", text))


def truncate(text: str, max_chars: int) -> str:
    text = text or ""
    return text if len(text) <= max_chars else text[: max(0, max_chars - 1)].rstrip() + "…"


def mask_secret(secret: str) -> str:
    """Masked display form, e.g. ``tvly…9f2c``. Never reveals more than 8 characters."""
    s = (secret or "").strip()
    if len(s) <= 10:
        return "•" * len(s)
    return f"{s[:4]}…{s[-4:]}"


def redact(text: str, known_secrets: tuple[str, ...] = ()) -> str:
    """Remove anything that looks like a credential from text bound for logs or errors."""
    out = str(text)
    for s in known_secrets:
        if s and len(s) >= 6:
            out = out.replace(s, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 2:
            out = pat.sub(lambda m: f"{m.group(1)}=[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


def normalize_title(title: str) -> str:
    t = unicodedata.normalize("NFKC", title or "").lower()
    t = re.sub(r"\s*[\|\-–—:]\s*[^|\-–—:]{0,40}$", "", t) if len(t) > 50 else t  # drop "| Site name"
    return re.sub(r"[^a-z0-9]+", " ", t).strip()
