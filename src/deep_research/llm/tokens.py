"""Local token *estimates* used for routing and budgets before a request is dispatched.

Provider ``usage_metadata`` is always preferred for accounting. This estimate is only used
(a) to choose the route before the call and (b) for ledger rows where the provider returned
no usage (failed attempts) - those rows are flagged ``estimated``.

tiktoken's ``cl100k_base`` is used as a proxy tokenizer (Gemini/Gemma use a different
vocabulary, so this is approximate). If the encoding cannot be loaded offline we fall back
to a characters/4 heuristic.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

_ESTIMATOR = "uninitialised"


@lru_cache(maxsize=1)
def _encoding() -> Any:
    global _ESTIMATOR
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        _ESTIMATOR = "tiktoken:cl100k_base (proxy)"
        return enc
    except Exception:
        _ESTIMATOR = "heuristic:chars/4"
        return None


def estimator_name() -> str:
    _encoding()
    return _ESTIMATOR


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _encoding()
    if enc is None:
        return max(1, len(text) // 4)
    return len(enc.encode(text, disallowed_special=()))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Cut text to a token budget (used to bound evidence excerpts)."""
    if max_tokens <= 0 or not text:
        return ""
    enc = _encoding()
    if enc is None:
        return text[: max_tokens * 4]
    ids = enc.encode(text, disallowed_special=())
    return text if len(ids) <= max_tokens else enc.decode(ids[:max_tokens])
