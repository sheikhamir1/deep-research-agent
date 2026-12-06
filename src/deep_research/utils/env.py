"""Bootstrap credentials from ``.env`` and Streamlit secrets into the process environment.

Values already present in the environment always win. Nothing here is logged or persisted:
environment keys are registered as metadata only (masked) and read from the environment at run time.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Optional

from deep_research.utils.paths import project_root

BOOTSTRAP_VARS = ("GOOGLE_API_KEYS", "GOOGLE_API_KEY_GROUPS", "GEMINI_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEYS",
                  "TAVILY_API_KEY", "GOOGLE_CSE_API_KEYS", "GOOGLE_CSE_CX", "NVIDIA_API_KEYS", "NVIDIA_API_KEY", "NVIDIA",
                  "DRA_DATA_DIR", "DRA_MASTER_KEY", "OLLAMA_BASE_URL")


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key and value:
            values[key] = value
    return values


def load_bootstrap_env(env_file: Optional[Path] = None, secrets: Optional[Mapping[str, Any]] = None) -> list[str]:
    """Load ``.env`` (project root) and optional Streamlit secrets. Returns the variable names that were set."""
    applied: list[str] = []
    sources: list[Mapping[str, Any]] = [parse_env_file(env_file or project_root() / ".env")]
    if secrets is not None:
        picked = {}
        for name in BOOTSTRAP_VARS:
            try:
                if name in secrets:
                    picked[name] = secrets[name]
            except Exception:  # no secrets.toml: Streamlit raises on access
                break
        sources.append(picked)
    for source in sources:
        for name, value in source.items():
            if name in BOOTSTRAP_VARS and not os.environ.get(name) and str(value).strip():
                os.environ[name] = ",".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value).strip()
                applied.append(name)
    return applied
