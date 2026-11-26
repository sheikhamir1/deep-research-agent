"""Load/save application settings, the model registry and the pricing snapshot."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

from deep_research.schemas.settings import AppSettings
from deep_research.storage.db import Database
from deep_research.utils.paths import config_dir
from deep_research.utils.text import utcnow


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def default_settings() -> AppSettings:
    """Code defaults overridden by ``config/default_settings.yaml``."""
    return AppSettings.model_validate(_read_yaml(config_dir() / "default_settings.yaml"))


def _apply_env(settings: AppSettings) -> AppSettings:
    """Bootstrap values from the environment fill in settings the user has not set in the UI."""
    if not settings.search.google_cse_cx and os.environ.get("GOOGLE_CSE_CX"):
        settings.search.google_cse_cx = os.environ["GOOGLE_CSE_CX"].strip()
    if os.environ.get("OLLAMA_BASE_URL") and settings.retrieval.ollama_base_url == "http://localhost:11434":
        settings.retrieval.ollama_base_url = os.environ["OLLAMA_BASE_URL"].strip()
    return settings


def load_settings(db: Database) -> AppSettings:
    row = db.one("SELECT value_json FROM settings WHERE key='app'")
    base = default_settings().model_dump()
    if row:
        try:
            return _apply_env(AppSettings.model_validate(_deep_merge(base, json.loads(row["value_json"]))))
        except Exception:
            # A corrupt/outdated saved blob must never brick the app: fall back to defaults.
            return _apply_env(AppSettings.model_validate(base))
    return _apply_env(AppSettings.model_validate(base))


def save_settings(db: Database, settings: AppSettings) -> None:
    db.execute(
        "INSERT INTO settings(key, value_json, updated_at) VALUES('app', ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at",
        (settings.model_dump_json(), utcnow()),
    )


def get_kv(db: Database, key: str, default: Any = None) -> Any:
    row = db.one("SELECT value_json FROM settings WHERE key=?", (key,))
    return json.loads(row["value_json"]) if row else default


def set_kv(db: Database, key: str, value: Any) -> None:
    db.execute(
        "INSERT INTO settings(key, value_json, updated_at) VALUES(?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at",
        (key, json.dumps(value), utcnow()),
    )


@lru_cache(maxsize=1)
def load_model_registry(path: Optional[str] = None) -> dict[str, Any]:
    return _read_yaml(Path(path) if path else config_dir() / "model_registry.yaml")


@lru_cache(maxsize=1)
def load_pricing_snapshot(path: Optional[str] = None) -> dict[str, Any]:
    return _read_yaml(Path(path) if path else config_dir() / "pricing_snapshot.yaml")
