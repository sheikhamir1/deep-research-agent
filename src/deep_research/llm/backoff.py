"""Backoff schedule. Default is the specified exponential policy: 5, 10, 20, 40, then 60s cap."""

from __future__ import annotations

import random
from typing import Optional

from deep_research.schemas.settings import LLMSettings


def base_delay(retry_index: int, settings: LLMSettings) -> float:
    """Delay before retry number ``retry_index`` (0-based), without jitter."""
    if settings.backoff_strategy == "linear":
        delay = settings.linear_step_s * (retry_index + 1)  # 5, 10, 15, 20, ...
    else:
        delay = settings.backoff_base_s * (2 ** retry_index)  # 5, 10, 20, 40, 80 -> capped
    return min(delay, settings.backoff_cap_s)


def schedule(settings: LLMSettings) -> list[float]:
    return [base_delay(i, settings) for i in range(settings.retries)]


def compute_backoff(retry_index: int, settings: LLMSettings, retry_after: Optional[float] = None,
                    rng: Optional[random.Random] = None) -> float:
    """Jittered delay that never exceeds the cap, but always honours provider ``Retry-After``."""
    delay = base_delay(retry_index, settings)
    if settings.jitter_ratio > 0 and delay > 0:
        r = rng or random
        delay = delay * (1.0 + r.uniform(-settings.jitter_ratio, settings.jitter_ratio))
        delay = min(delay, settings.backoff_cap_s)
    if retry_after is not None and retry_after > delay:
        delay = retry_after
    return max(0.0, delay)
