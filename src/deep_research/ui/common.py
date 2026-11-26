"""Shared Streamlit helpers. The UI only reads persisted state and writes control requests;
the LangGraph run itself lives in a separate worker process (see ``graph/runner.py``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import streamlit as st
from pydantic import ValidationError

from deep_research.graph import runner
from deep_research.graph.preflight import FAIL, OK, WARN, Check, test_key
from deep_research.observability.metrics import ACTIVE, TERMINAL
from deep_research.schemas.settings import AppSettings
from deep_research.storage.db import Database
from deep_research.storage.secrets import SecretStore
from deep_research.storage.settings_store import load_settings, save_settings
from deep_research.utils import keypool
from deep_research.utils.paths import data_dir

PRIVACY_NOTICE = (
    "**Privacy.** This app runs locally, but it is not offline: your topic, prompts and selected source excerpts are "
    "sent to the API providers you configure (Google Gemini API, Tavily, Google Custom Search). Google's free-tier "
    "terms may allow submitted content to be used to improve its products. **Do not send confidential, personal, "
    "regulated or otherwise sensitive data through free-tier API keys.**"
)
ADVICE_NOTICE = ("This is a research assistant, not a substitute for professional legal, medical, financial or other "
                 "regulated advice. Always check the cited sources.")

STATUS_STYLE = {  # status -> (emoji, colour, plain-language meaning)
    "queued": ("🕓", "gray", "Waiting for a worker to start."),
    "running": ("▶️", "blue", "A background worker is executing the research graph."),
    "pausing": ("⏸️", "orange", "Pause requested - the current batch is finishing."),
    "paused": ("⏸️", "orange", "Stopped at a checkpoint. Resume continues without repeating finished work."),
    "cancelled": ("⏹️", "gray", "Cancelled by the user. Files produced so far are kept."),
    "completed": ("✅", "green", "All sections were written and verified."),
    "completed_with_warnings": ("⚠️", "orange", "The book is complete, but some issues were recorded - read the run summary."),
    "partial": ("🟠", "red", "Some required work could not be done. The output is INCOMPLETE."),
    "failed": ("❌", "red", "The run stopped on an error before a usable book existed."),
}


def base_dir() -> Path:
    return data_dir()


@st.cache_resource(show_spinner=False)
def _db_for(path: str) -> Database:
    return runner.open_db(Path(path))


def get_db() -> Database:
    return _db_for(str(base_dir()))


def secrets() -> SecretStore:
    return SecretStore(base_dir())


def settings() -> AppSettings:
    return load_settings(get_db())


def save(new_settings: AppSettings, message: str = "Settings saved.") -> None:
    save_settings(get_db(), new_settings)
    st.toast(message, icon="✅")


def validated(section: type, values: dict[str, Any]) -> Optional[Any]:
    """Build a settings sub-model; show field errors instead of raising."""
    try:
        return section(**values)
    except ValidationError as exc:
        for err in exc.errors():
            st.error(f"`{'.'.join(str(p) for p in err['loc'])}`: {err['msg']}")
        return None


def lines(text: str) -> list[str]:
    return [part.strip() for part in text.replace(",", "\n").splitlines() if part.strip()]


def status_badge(status: str) -> str:
    emoji, colour, _ = STATUS_STYLE.get(status, ("•", "gray", ""))
    return f"{emoji} :{colour}[**{status}**]"


def status_help(status: str) -> str:
    return STATUS_STYLE.get(status, ("", "", ""))[2]


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds or 0)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h {minutes:02d}m" if hours else (f"{minutes}m {secs:02d}s" if minutes else f"{secs}s")


def run_row(run_id: str) -> Optional[dict[str, Any]]:
    row = get_db().one("SELECT * FROM runs WHERE id=?", (run_id,))
    return dict(row) if row else None


def progress_of(row: dict[str, Any]) -> dict[str, Any]:
    try:
        return json.loads(row.get("progress_json") or "{}")
    except ValueError:
        return {}


def run_label(row: dict[str, Any]) -> str:
    emoji = STATUS_STYLE.get(row["status"], ("•",))[0]
    tag = " [MOCK]" if row["mode"] == "mock" else ""
    return f"{emoji} {row['topic'][:70]}{tag} - {row['status']} - {(row['created_at'] or '')[:16].replace('T', ' ')}"


def pick_run(key: str, only: Optional[tuple[str, ...]] = None) -> Optional[dict[str, Any]]:
    """Run selector that remembers the last run the user looked at across pages."""
    runs = runner.list_runs(get_db())
    if only:
        runs = [r for r in runs if r["status"] in only]
    if not runs:
        return None
    ids = [r["id"] for r in runs]
    current = st.session_state.get("run_id")
    index = ids.index(current) if current in ids else 0
    chosen = st.selectbox("Run", ids, index=index, key=key, format_func=lambda rid: run_label(runs[ids.index(rid)]))
    st.session_state["run_id"] = chosen
    return runs[ids.index(chosen)]


def show_checks(checks: list[Check]) -> None:
    icon = {OK: "✅", WARN: "⚠️", FAIL: "❌"}
    for check in checks:
        st.markdown(f"{icon.get(check.status, '•')} **{check.name}** - {check.detail}")


def run_actions(row: dict[str, Any], key: str) -> None:
    """Pause / resume / cancel / retry buttons appropriate to the run's state."""
    db, base, run_id, status = get_db(), base_dir(), row["id"], row["status"]
    cols = st.columns(4)
    if status == "running" and cols[0].button("⏸ Pause", key=f"{key}-pause", width="stretch",
                                              help="Stops at the next batch boundary; nothing is lost."):
        runner.request_pause(db, run_id)
        st.rerun()
    if status in ("paused", "queued", "failed") and runner.worker_starting(run_id):
        cols[0].caption("⏳ Worker is starting...")  # launched a moment ago; it has not claimed the run yet
    elif status in ("paused", "queued", "failed"):
        label = {"paused": "▶ Resume", "queued": "▶ Start", "failed": "↻ Resume from checkpoint"}[status]
        if cols[0].button(label, key=f"{key}-resume", type="primary", width="stretch",
                          help="Continues from the last checkpoint. Finished searches and model calls are not repeated."):
            if runner.start(db, base, run_id) is None:
                st.warning("A worker is already running for this run.")
            st.rerun()
    if status in ("partial", "completed_with_warnings", "failed"):
        if cols[1].button("↻ Retry failed units", key=f"{key}-retry", width="stretch",
                          help="Re-queues only deferred/failed work units, then finishes the book."):
            count = runner.retry_failed(db, base, run_id)
            if count:
                runner.start(db, base, run_id)
                st.toast(f"Retrying {count} unit(s).")
            else:
                st.info("There are no deferred or failed units to retry.")
            st.rerun()
    if status in ("queued", "running", "pausing", "paused", "failed"):
        if cols[2].button("⏹ Cancel", key=f"{key}-cancel", width="stretch", help="Stops the run. Files produced so far are kept."):
            runner.request_cancel(db, run_id)
            st.rerun()


# --------------------------------------------------------------------------- API key pool editor
def key_pool_editor(provider: str, title: str, help_text: str = "", with_groups: bool = False) -> None:
    db = get_db()
    keypool.sync_env_keys(db)
    st.subheader(title)
    if help_text:
        st.caption(help_text)
    keys = keypool.list_keys(db, provider)
    if not keys:
        st.info("No keys yet. Add one below, or set the environment variable shown in `.env.example`.")
    for key in keys:
        with st.container(border=True):
            top = st.columns([3, 2, 2, 1.2, 1.2, 1.2])
            icon = {"healthy": "🟢", "untested": "⚪", "cooldown": "🟡", "invalid": "🔴", "error": "🟠"}.get(key["status"], "⚪")
            top[0].markdown(f"**`{key['alias']}`** {key['label'] or ''}  \n`{key['masked']}` · source: {key['source']}")
            top[1].markdown(f"{icon} {key['status']}" + ("" if key["enabled"] else " · **disabled**"))
            top[2].caption(f"{key['request_count']} requests · {key['error_count']} errors")
            if top[3].button("Test", key=f"test-{key['alias']}", width="stretch"):
                with st.spinner("Testing key..."):
                    result = test_key(db, base_dir(), key["alias"], settings())
                st.session_state[f"test-result-{key['alias']}"] = result.as_dict()
                st.rerun()
            if top[4].button("Disable" if key["enabled"] else "Enable", key=f"toggle-{key['alias']}", width="stretch"):
                keypool.update_key(db, key["alias"], enabled=not key["enabled"])
                st.rerun()
            if key["source"] == "ui":
                if top[5].button("Remove", key=f"remove-{key['alias']}", width="stretch"):
                    st.session_state[f"confirm-remove-{key['alias']}"] = True
            else:
                top[5].caption("env key")
            if st.session_state.get(f"confirm-remove-{key['alias']}"):
                st.warning(f"Remove `{key['alias']}`? The secret is deleted from the secret store.")
                yes, no, _ = st.columns([1, 1, 4])
                if yes.button("Yes, remove", key=f"yes-{key['alias']}", type="primary"):
                    keypool.remove_key(db, secrets(), key["alias"])
                    st.session_state.pop(f"confirm-remove-{key['alias']}", None)
                    st.rerun()
                if no.button("Keep", key=f"no-{key['alias']}"):
                    st.session_state.pop(f"confirm-remove-{key['alias']}", None)
                    st.rerun()
            result = st.session_state.get(f"test-result-{key['alias']}")
            if result:
                show_checks([Check(result["name"], result["status"], result["detail"])])
            elif key["last_error"]:
                st.caption(f"Last error: {key['last_error']}")
            if with_groups:
                group = st.text_input("Project group", value=key["project_group"] or "", key=f"group-{key['alias']}",
                                      help="Keys from the same Google Cloud project share one quota. Give them the same "
                                           "group name so a 429 cools the whole group and the next project is tried.")
                if group != (key["project_group"] or ""):
                    keypool.update_key(db, key["alias"], project_group=group.strip())
                    st.rerun()
    with st.form(f"add-key-{provider}", clear_on_submit=True, border=True):
        st.markdown("**Add a key**")
        cols = st.columns([3, 2, 2] if with_groups else [3, 2])
        secret = cols[0].text_input("API key", type="password", help="Stored in the OS keyring or an encrypted file - "
                                                                    "never in SQLite, logs or exports.")
        label = cols[1].text_input("Label (optional)", placeholder="e.g. personal project")
        group = cols[2].text_input("Project group (optional)", placeholder="e.g. project-a") if with_groups else ""
        if st.form_submit_button("Save key", type="primary"):
            try:
                alias = keypool.add_key(db, secrets(), provider, secret, label, group)
                st.toast(f"Saved as {alias}. Only the masked value is shown from now on.", icon="🔐")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


def secret_backend_note() -> None:
    name = secrets().backend_name
    where = {"os-keyring": "your operating system's keyring"}.get(name, "an encrypted file in the data directory; its "
             "encryption key is stored outside the data directory (or supplied via `DRA_MASTER_KEY`)")
    st.caption(f"🔐 Secret storage: **{name}** - keys entered here are kept in {where}. Only masked values are ever shown.")


__all__ = ["ACTIVE", "TERMINAL", "PRIVACY_NOTICE", "ADVICE_NOTICE", "base_dir", "get_db", "settings", "save", "validated",
           "lines", "status_badge", "status_help", "fmt_duration", "run_row", "progress_of", "run_label", "pick_run",
           "show_checks", "run_actions", "key_pool_editor", "secret_backend_note", "secrets"]
