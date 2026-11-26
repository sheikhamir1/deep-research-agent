"""Deep Research Agent - Streamlit entry point.

Run with:  streamlit run app.py

Streamlit only renders pages, saves settings and writes control requests. Research runs execute in a
separate worker process (``python -m deep_research.graph.worker``) and keep going if this tab is closed.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:  # lets `streamlit run app.py` work without `pip install -e .`
    sys.path.insert(0, str(SRC))

import streamlit as st  # noqa: E402

from deep_research import __version__  # noqa: E402
from deep_research.graph import runner  # noqa: E402
from deep_research.ui import common as ui  # noqa: E402
from deep_research.ui import new_research, run_pages, settings_pages  # noqa: E402
from deep_research.utils.env import load_bootstrap_env  # noqa: E402

st.set_page_config(page_title="Deep Research Agent", page_icon="📚", layout="wide")

try:  # bootstrap credentials: environment > .env > .streamlit/secrets.toml (values are never logged)
    load_bootstrap_env(secrets=st.secrets)
except Exception:
    load_bootstrap_env()

pages = {
    "new": st.Page(new_research.render, title="New research", icon="🧭", url_path="new", default=True),
    "monitor": st.Page(run_pages.run_monitor, title="Run monitor", icon="📡", url_path="monitor"),
    "library": st.Page(run_pages.library, title="Library and outputs", icon="📚", url_path="library"),
    "logs": st.Page(run_pages.logs_metrics, title="Logs and metrics", icon="📊", url_path="logs"),
    "llm": st.Page(settings_pages.llm_settings, title="LLM settings", icon="🤖", url_path="llm"),
    "search": st.Page(settings_pages.search_settings, title="Search providers", icon="🔎", url_path="search"),
    "retrieval": st.Page(settings_pages.retrieval_settings, title="Embedding and retrieval", icon="🧩", url_path="retrieval"),
    "performance": st.Page(settings_pages.performance_settings, title="Performance and storage", icon="⚙️", url_path="performance"),
}
st.session_state["pages"] = pages
navigation = st.navigation({
    "Research": [pages["new"], pages["monitor"], pages["library"], pages["logs"]],
    "Settings": [pages["llm"], pages["search"], pages["retrieval"], pages["performance"]],
})

db = ui.get_db()
interrupted = runner.reconcile(db)  # runs whose worker died (crash, reboot) become resumable
with st.sidebar:
    st.caption(f"Deep Research Agent v{__version__} · local-first")
    unfinished = db.query("SELECT id, topic, status FROM runs WHERE status IN ('queued','running','pausing','paused') "
                          "ORDER BY created_at DESC LIMIT 5")
    if unfinished:
        st.markdown("**Unfinished runs**")
        for run in unfinished:
            st.markdown(f"{ui.status_badge(run['status'])}  \n{run['topic'][:60]}")
            left, right = st.columns(2)
            if run["status"] in ("paused", "queued") and left.button("Resume", key=f"side-resume-{run['id']}", width="stretch"):
                runner.start(db, ui.base_dir(), run["id"])
                st.session_state["run_id"] = run["id"]
                st.switch_page(pages["monitor"])
            if right.button("Inspect", key=f"side-inspect-{run['id']}", width="stretch"):
                st.session_state["run_id"] = run["id"]
                st.switch_page(pages["monitor"])
    st.divider()
    st.caption("🔒 Not offline: topics, prompts and source excerpts are sent to the API providers you configure. "
               "Don't use free-tier keys for confidential or sensitive material.")
    st.caption(ui.ADVICE_NOTICE)
    st.caption(f"Data: `{ui.base_dir()}`")

if interrupted:
    st.warning(f"{len(interrupted)} run(s) were interrupted (the worker stopped). Completed batches are checkpointed - "
               "use **Resume** in the sidebar to continue.")
navigation.run()
