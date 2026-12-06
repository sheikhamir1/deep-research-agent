"""Per-provider API key pools with health state, cooldowns and usage counters.

Key rotation exists for reliability across *independent* credentials. Keys that share a
project group share cooldowns, so rotating never side-steps a provider quota.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from deep_research.storage.db import Database
from deep_research.storage.secrets import SecretStore
from deep_research.utils.text import mask_secret, utcnow

# provider -> (env var with comma-separated keys, env var with matching project groups)
ENV_KEYS: dict[str, tuple[str, str]] = {
    "google": ("GOOGLE_API_KEYS", "GOOGLE_API_KEY_GROUPS"),
    "tavily": ("TAVILY_API_KEYS", ""),
    "google_cse": ("GOOGLE_CSE_API_KEYS", ""),
    "nvidia": ("NVIDIA_API_KEYS", ""),
}
PROVIDER_LABELS = {"google": "Google Gemini API", "tavily": "Tavily", "google_cse": "Google CSE (legacy)",
                   "nvidia": "NVIDIA NIM API"}


@dataclass
class ApiKey:
    alias: str
    provider: str
    secret: str = field(repr=False)  # never printed
    project_group: str = ""
    enabled: bool = True
    status: str = "untested"
    label: str = ""
    source: str = "ui"

    @property
    def group(self) -> str:
        """Unknown project => the key is its own group."""
        return self.project_group or self.alias


class KeyPool:
    def __init__(self, provider: str, keys: list[ApiKey], db: Optional[Database] = None,
                 clock: Callable[[], float] = time.time) -> None:
        for k in keys:
            if k.provider != provider:
                raise ValueError(f"key {k.alias} belongs to {k.provider}, not {provider}")  # never mix
        self.provider = provider
        self.keys = keys
        self.db = db
        self.clock = clock
        self._cooldowns: dict[tuple[str, str], float] = {}
        self._reasons: dict[tuple[str, str], str] = {}
        self._lock = threading.Lock()
        self.stats: dict[str, dict[str, Any]] = {k.alias: {"requests": 0, "errors": 0, "last_error": ""} for k in keys}

    def usable(self) -> list[ApiKey]:
        with self._lock:
            return [k for k in self.keys if k.enabled and k.status != "invalid" and k.secret]

    def cooling(self, key: ApiKey, scope: str = "") -> float:
        """Seconds left on a cooldown for this key's project group (scope = model id, or '' for all)."""
        now = self.clock()
        with self._lock:
            until = max(self._cooldowns.get((key.group, scope), 0.0), self._cooldowns.get((key.group, ""), 0.0))
        return max(0.0, until - now)

    def cooldown(self, key: ApiKey, seconds: float, reason: str, scope: str = "") -> None:
        """Project-wide cooldown: every key in the same project group is paused for ``scope``."""
        until = self.clock() + max(0.0, seconds)
        with self._lock:
            self._cooldowns[(key.group, scope)] = max(until, self._cooldowns.get((key.group, scope), 0.0))
            self._reasons[(key.group, scope)] = reason
        if self.db is not None:
            for k in self.keys:
                if k.group == key.group:
                    self.db.execute(
                        "UPDATE api_keys SET status='cooldown', cooldown_until=?, last_error=? WHERE alias=?",
                        (until, reason[:300], k.alias))

    def mark_invalid(self, key: ApiKey, reason: str) -> None:
        with self._lock:
            key.status = "invalid"
            st = self.stats.setdefault(key.alias, {"requests": 0, "errors": 0, "last_error": ""})
            st["last_error"] = reason[:300]
            db, alias = self.db, key.alias
        if db is not None:
            db.execute("UPDATE api_keys SET status='invalid', last_error=? WHERE alias=?", (reason[:300], alias))

    def record_success(self, key: ApiKey) -> None:
        with self._lock:
            key.status = "healthy"
            st = self.stats.setdefault(key.alias, {"requests": 0, "errors": 0, "last_error": ""})
            st["requests"] += 1
            db, alias = self.db, key.alias
        if db is not None:
            db.execute(
                "UPDATE api_keys SET request_count=request_count+1, last_used_at=?, "
                "status=CASE WHEN cooldown_until>? THEN status ELSE 'healthy' END WHERE alias=?",
                (utcnow(), self.clock(), alias))

    def record_error(self, key: ApiKey, message: str) -> None:
        with self._lock:
            st = self.stats.setdefault(key.alias, {"requests": 0, "errors": 0, "last_error": ""})
            st["requests"] += 1
            st["errors"] += 1
            st["last_error"] = message[:300]
            db, alias = self.db, key.alias
        if db is not None:
            db.execute(
                "UPDATE api_keys SET request_count=request_count+1, error_count=error_count+1, "
                "last_error=?, last_used_at=? WHERE alias=?", (message[:300], utcnow(), alias))

    def health_status(self) -> str:
        usable = self.usable()
        if not usable:
            return "unavailable"
        return "healthy" if any(self.cooling(k) == 0 for k in usable) else "cooldown"


# ----------------------------------------------------------------------------- key management
def _next_alias(db: Database, provider: str, kind: str = "key") -> str:
    rows = db.query("SELECT alias FROM api_keys WHERE provider=? AND alias LIKE ?", (provider, f"{provider}_{kind}_%"))
    used = {int(r["alias"].rsplit("_", 1)[1]) for r in rows if r["alias"].rsplit("_", 1)[1].isdigit()}
    n = 1
    while n in used:
        n += 1
    return f"{provider}_{kind}_{n:02d}"


def add_key(db: Database, secrets: SecretStore, provider: str, secret: str, label: str = "",
            project_group: str = "") -> str:
    secret = secret.strip()
    if len(secret) < 8:
        raise ValueError("API key looks too short")
    alias = _next_alias(db, provider)
    secrets.set(alias, secret)  # secret goes to keyring / encrypted file - NOT the database
    db.execute(
        "INSERT INTO api_keys(alias, provider, label, masked, project_group, enabled, source, status, created_at) "
        "VALUES(?,?,?,?,?,1,'ui','untested',?)",
        (alias, provider, label.strip(), mask_secret(secret), project_group.strip(), utcnow()))
    return alias


def remove_key(db: Database, secrets: SecretStore, alias: str) -> None:
    secrets.delete(alias)
    db.execute("DELETE FROM api_keys WHERE alias=?", (alias,))


def update_key(db: Database, alias: str, *, enabled: Optional[bool] = None, project_group: Optional[str] = None,
               label: Optional[str] = None, status: Optional[str] = None, last_error: Optional[str] = None) -> None:
    for column, value in (("enabled", None if enabled is None else int(enabled)), ("project_group", project_group),
                          ("label", label), ("status", status), ("last_error", last_error)):
        if value is not None:
            db.execute(f"UPDATE api_keys SET {column}=? WHERE alias=?", (value, alias))
    if status in ("healthy", "untested"):
        db.execute("UPDATE api_keys SET cooldown_until=0 WHERE alias=?", (alias,))


def sync_env_keys(db: Database) -> dict[str, str]:
    """Register bootstrap keys from the environment (metadata only). Returns alias -> secret."""
    found: dict[str, str] = {}
    for provider, (var, group_var) in ENV_KEYS.items():
        values = [v.strip() for v in os.environ.get(var, "").split(",") if v.strip()]
        if not values:  # single-key conveniences
            for single in {"google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "tavily": ("TAVILY_API_KEY",), "nvidia": ("NVIDIA_API_KEY", "NVIDIA")}.get(provider, ()):
                if os.environ.get(single, "").strip():
                    values = [os.environ[single].strip()]
                    break
        groups = [g.strip() for g in os.environ.get(group_var, "").split(",")] if group_var else []
        seen = set()
        for i, secret in enumerate(values):
            alias = f"{provider}_env_{i + 1:02d}"
            seen.add(alias)
            found[alias] = secret
            group = groups[i] if i < len(groups) else ""
            row = db.one("SELECT alias, masked FROM api_keys WHERE alias=?", (alias,))
            if row is None:
                db.execute(
                    "INSERT INTO api_keys(alias, provider, label, masked, project_group, enabled, source, status, created_at) "
                    "VALUES(?,?,?,?,?,1,'env','untested',?)",
                    (alias, provider, f"from ${var}", mask_secret(secret), group, utcnow()))
            elif row["masked"] != mask_secret(secret):
                db.execute("UPDATE api_keys SET masked=?, status='untested', last_error='' WHERE alias=?",
                           (mask_secret(secret), alias))
        for row in db.query("SELECT alias FROM api_keys WHERE provider=? AND source='env'", (provider,)):
            if row["alias"] not in seen:
                db.execute("DELETE FROM api_keys WHERE alias=?", (row["alias"],))
    return found


def list_keys(db: Database, provider: Optional[str] = None) -> list[dict[str, Any]]:
    sql = "SELECT * FROM api_keys" + (" WHERE provider=?" if provider else "") + " ORDER BY provider, alias"
    return [dict(r) for r in db.query(sql, (provider,) if provider else ())]


def load_pool(db: Database, secrets: SecretStore, provider: str, clock: Callable[[], float] = time.time) -> KeyPool:
    env = sync_env_keys(db)
    keys: list[ApiKey] = []
    now = clock()
    for row in list_keys(db, provider):
        secret = env.get(row["alias"]) if row["source"] == "env" else secrets.get(row["alias"])
        status = row["status"]
        if status == "cooldown" and row["cooldown_until"] <= now:
            status = "healthy"
        keys.append(ApiKey(alias=row["alias"], provider=provider, secret=secret or "",
                           project_group=row["project_group"] or "", enabled=bool(row["enabled"]),
                           status=status, label=row["label"] or "", source=row["source"]))
    pool = KeyPool(provider, keys, db=db, clock=clock)
    for row in list_keys(db, provider):  # carry over persisted whole-key cooldowns
        if row["cooldown_until"] and row["cooldown_until"] > now:
            key = next(k for k in keys if k.alias == row["alias"])
            pool._cooldowns[(key.group, "")] = row["cooldown_until"]
    return pool
