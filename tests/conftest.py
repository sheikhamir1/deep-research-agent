"""Shared fixtures. Every test runs against temp dirs and fake transports - no network, no quota."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deep_research.llm.ledger import Ledger  # noqa: E402
from deep_research.llm.registry import ModelInfo  # noqa: E402
from deep_research.llm.router import LLMRouter  # noqa: E402
from deep_research.llm.transport import LLMError, LLMRequest, LLMResponse, Usage  # noqa: E402
from deep_research.schemas.settings import LLMSettings  # noqa: E402
from deep_research.utils.keypool import ApiKey, KeyPool  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Point every path at a temp dir and remove real credentials from the environment."""
    monkeypatch.setenv("DRA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DRA_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("DRA_LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("DRA_DISABLE_KEYRING", "1")
    for var in ("GOOGLE_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEYS", "GOOGLE_CSE_API_KEYS",
                "GOOGLE_API_KEY_GROUPS", "DRA_MASTER_KEY", "TAVILY_API_KEY", "GOOGLE_CSE_CX", "OLLAMA_BASE_URL",
                "NVIDIA_API_KEYS", "NVIDIA_API_KEY", "NVIDIA"):
        monkeypatch.delenv(var, raising=False)
    yield


class ScriptedTransport:
    """Fake LLM transport. ``script(req, api_key, call_no)`` returns text or raises LLMError."""

    name = "scripted"
    is_mock = True

    def __init__(self, script: Callable[[LLMRequest, str, int], Any]) -> None:
        self.script = script
        self.calls: list[tuple[str, str]] = []  # (api_key, model) in dispatch order

    def generate(self, req: LLMRequest, api_key: str, info: ModelInfo) -> LLMResponse:
        self.calls.append((api_key, req.model))
        out = self.script(req, api_key, len(self.calls))
        if isinstance(out, LLMResponse):
            return out
        return LLMResponse(text=str(out), usage=Usage(11, 7, 2, 20, "actual"))

    def model_info(self, api_key: str, model: str) -> dict[str, Any]:
        return {"name": model}


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000_000.0
        self.slept: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def make_keys(spec: list[tuple[str, str]], provider: str = "nvidia") -> list[ApiKey]:
    """spec: [(secret, project_group)] -> keys with aliases nvidia_key_01, ... (NVIDIA is the only provider in this build)."""
    return [ApiKey(alias=f"{provider}_key_{i + 1:02d}", provider=provider, secret=secret, project_group=group)
            for i, (secret, group) in enumerate(spec)]


def make_router(script: Callable[..., Any], keys: Optional[list[tuple[str, str]]] = None, db=None,
                **overrides: Any) -> tuple[LLMRouter, ScriptedTransport, FakeClock]:
    settings = LLMSettings(**{"jitter_ratio": 0.0, "requests_per_minute_per_key": 0, **overrides})
    clock = FakeClock()
    pool = KeyPool("nvidia", make_keys(keys or [("KEY-A-secret", "proj-a")]), db=db, clock=clock.time)
    transport = ScriptedTransport(script)
    router = LLMRouter(settings, pool, transport, ledger=Ledger(db), sleep=clock.sleep, clock=clock.time,
                       rng=random.Random(7))
    return router, transport, clock


def err(kind: str, status: Optional[int] = None, retry_after: Optional[float] = None) -> LLMError:
    return LLMError(kind, f"simulated {kind}", status, retry_after)


@pytest.fixture
def data_dir(tmp_path) -> Path:
    path = tmp_path / "data"
    path.mkdir(parents=True, exist_ok=True)
    return path
