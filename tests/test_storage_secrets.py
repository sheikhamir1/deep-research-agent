"""Schema versioning, settings persistence, and proof that API keys never leak."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from deep_research.observability.logging import EventLogger
from deep_research.schemas.settings import EMBEDDING_MODEL_TAG, AppSettings, RetrievalSettings, RunConfig
from deep_research.storage.db import SCHEMA_VERSION, Database
from deep_research.storage.secrets import SecretStore
from deep_research.storage.settings_store import (default_settings, load_model_registry, load_pricing_snapshot,
                                                  load_settings, save_settings)
from deep_research.utils.keypool import add_key, list_keys, load_pool, remove_key, update_key
from deep_research.utils.paths import config_dir
from deep_research.utils.text import mask_secret, redact

SECRET = "tvly-SUPERSECRETVALUE1234567890"
GOOGLE_SECRET = "AIzaSyD-FAKEFAKEFAKEFAKEFAKEFAKEFAKE12345"


def test_schema_is_versioned_and_migration_is_idempotent(data_dir):
    db = Database(data_dir / "app.sqlite")
    assert db.schema_version == SCHEMA_VERSION
    tables = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"runs", "work_items", "llm_calls", "search_calls", "sources", "claims", "chapters", "sections",
            "events", "api_keys", "run_issues", "evidence_usage"} <= tables
    db.close()
    assert Database(data_dir / "app.sqlite").schema_version == SCHEMA_VERSION  # reopening does not re-run DDL


def test_settings_roundtrip_and_yaml_defaults_are_valid(data_dir):
    db = Database(data_dir / "app.sqlite")
    s = load_settings(db)
    assert s == default_settings()
    s.llm.retries, s.search.depth = 6, "basic"
    save_settings(db, s)
    again = load_settings(db)
    assert again.llm.retries == 6 and again.search.depth == "basic"
    raw = yaml.safe_load((config_dir() / "default_settings.yaml").read_text())
    assert AppSettings.model_validate(raw).llm.long_models == ["nvidia/nemotron-3.5-lightning-30b-a3b"]


def test_registry_and_pricing_snapshot_match_verified_baseline():
    reg = load_model_registry()["models"]
    assert set(reg) == {"gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemma-4-26b-a4b-it", "gemma-4-31b-it", "nvidia/nemotron-3.5-lightning-30b-a3b"}
    for mid in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
        assert (reg[mid]["input_token_limit"], reg[mid]["output_token_limit"]) == (1_048_576, 65_536)
    price = load_pricing_snapshot()
    assert price["snapshot_date"] and price["source"].startswith("https://ai.google.dev")
    assert price["models"]["gemma-4-26b-a4b-it"]["input"] is None  # no invented paid rate
    assert "no published paid rate" in price["models"]["gemma-4-31b-it"]["note"]


def test_only_permitted_embedding_model_unless_explicit_override():
    assert RetrievalSettings(embedding_model="nomic-embed-text").embedding_model == EMBEDDING_MODEL_TAG
    assert RetrievalSettings(embedding_model="other", allow_embedding_model_override=True).embedding_model == "other"


def test_run_config_page_range_and_word_budget():
    cfg = RunConfig(topic="  The   history of tea ")
    assert (cfg.topic, cfg.target_pages, cfg.total_words) == ("The history of tea", 60, 18_000)
    for bad in (49, 81):
        try:
            RunConfig(topic="tea history", target_pages=bad)
            raise AssertionError("page range not enforced")
        except ValueError:
            pass
    fast = RunConfig(topic="tea history", depth="fast")
    assert "REDUCED COVERAGE" in fast.apply_depth_profile()[0] and fast.settings.search.depth == "basic"


def test_keys_are_encrypted_at_rest_and_never_in_sqlite(data_dir):
    db = Database(data_dir / "app.sqlite")
    store = SecretStore(data_dir)
    assert store.backend_name == "encrypted-file"
    alias = add_key(db, store, "tavily", SECRET, label="main", project_group="")
    alias2 = add_key(db, store, "google", GOOGLE_SECRET, project_group="proj-a")
    assert (alias, alias2) == ("tavily_key_01", "google_key_01")
    assert store.get(alias) == SECRET
    db.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for path in Path(data_dir).rglob("*"):
        if path.is_file():
            blob = path.read_bytes()
            assert SECRET.encode() not in blob and GOOGLE_SECRET.encode() not in blob, f"plaintext key in {path}"
    row = list_keys(db, "tavily")[0]
    assert row["masked"] == mask_secret(SECRET) and SECRET not in json.dumps(row)
    assert len(row["masked"]) <= 9 and "…" in row["masked"]
    # the master key lives outside the data dir / database
    assert not list(Path(data_dir).rglob("master.key"))

    pool = load_pool(db, store, "tavily")
    assert pool.keys[0].secret == SECRET and SECRET not in repr(pool.keys[0])
    update_key(db, alias, enabled=False)
    assert load_pool(db, store, "tavily").usable() == []
    remove_key(db, store, alias)
    assert store.get(alias) is None and list_keys(db, "tavily") == []


def test_env_bootstrap_keys_and_project_groups(data_dir, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEYS", "ENVKEY-AAAAAAAAAAAA, ENVKEY-BBBBBBBBBBBB")
    monkeypatch.setenv("GOOGLE_API_KEY_GROUPS", "proj-1,proj-1")
    db = Database(data_dir / "app.sqlite")
    pool = load_pool(db, SecretStore(data_dir), "google")
    assert [k.alias for k in pool.keys] == ["google_env_01", "google_env_02"]
    assert {k.group for k in pool.keys} == {"proj-1"}
    assert "ENVKEY" not in json.dumps(list_keys(db))  # only masked metadata is stored


def test_logs_redact_credentials(tmp_path):
    log = EventLogger("run1", tmp_path / "logs", known_secrets=(SECRET,))
    log.emit("search_request", node="n", summary=f"calling with {SECRET}",
             error_message=f"https://x/?key={GOOGLE_SECRET}&q=1", detail={"nested": GOOGLE_SECRET})
    log.close()
    text = (tmp_path / "logs" / "events.jsonl").read_text() + (tmp_path / "logs" / "run.log").read_text()
    assert SECRET not in text and GOOGLE_SECRET not in text and "[REDACTED]" in text
    assert json.loads((tmp_path / "logs" / "events.jsonl").read_text().splitlines()[0])["event"] == "search_request"
    assert redact("token=abcdef123456") == "token=[REDACTED]"


def test_env_file_bootstrap_does_not_override_environment(tmp_path, monkeypatch):
    from deep_research.utils.env import load_bootstrap_env, parse_env_file

    env = tmp_path / ".env"
    env.write_text('# comment\nGOOGLE_API_KEYS="key-one-aaaaaaaa,key-two-bbbbbbbb"\nexport TAVILY_API_KEYS=tvly-from-file-123456 # note\n'
                   "GOOGLE_CSE_CX=\nUNRELATED=ignored\n", encoding="utf-8")
    assert parse_env_file(env)["TAVILY_API_KEYS"] == "tvly-from-file-123456"
    monkeypatch.setenv("TAVILY_API_KEYS", "tvly-from-environment-1")
    applied = load_bootstrap_env(env, secrets={"GOOGLE_CSE_CX": "cx-from-secrets", "GOOGLE_API_KEYS": "ignored-because-file-wins"})
    try:
        import os

        assert applied == ["GOOGLE_API_KEYS", "GOOGLE_CSE_CX"]
        assert os.environ["TAVILY_API_KEYS"] == "tvly-from-environment-1"  # the real environment wins
        assert os.environ["GOOGLE_API_KEYS"].startswith("key-one") and "UNRELATED" not in os.environ
    finally:
        for name in applied:
            os.environ.pop(name, None)
