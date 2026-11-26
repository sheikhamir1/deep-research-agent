"""Streamlit UI tests (headless, via streamlit.testing): pages render, settings persist, keys are masked,
and a mock run can be started from the form and is executed by the background worker."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from deep_research.graph import runner
from deep_research.storage.settings_store import load_settings
from deep_research.utils import keypool
from deep_research.utils.paths import data_dir

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def page_new():
    from deep_research.ui import new_research
    new_research.render()


def page_monitor():
    from deep_research.ui import run_pages
    run_pages.run_monitor()


def page_library():
    from deep_research.ui import run_pages
    run_pages.library()


def page_logs():
    from deep_research.ui import run_pages
    run_pages.logs_metrics()


def page_llm():
    from deep_research.ui import settings_pages
    settings_pages.llm_settings()


def page_search():
    from deep_research.ui import settings_pages
    settings_pages.search_settings()


def page_retrieval():
    from deep_research.ui import settings_pages
    settings_pages.retrieval_settings()


def page_performance():
    from deep_research.ui import settings_pages
    settings_pages.performance_settings()


ALL_PAGES = [page_new, page_monitor, page_library, page_logs, page_llm, page_search, page_retrieval, page_performance]


def run_page(fn) -> AppTest:
    at = AppTest.from_function(fn, default_timeout=90)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def button(at: AppTest, label: str):
    return next(b for b in at.button if label in b.label)


def test_app_entry_point_renders_with_navigation_and_privacy_notice():
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value == "New research"
    text = " ".join(c.value for c in at.sidebar.caption) + " ".join(i.value for i in at.info)
    assert "sent to the API providers" in text and "free-tier" in text.lower()


@pytest.mark.parametrize("fn", ALL_PAGES, ids=lambda f: f.__name__)
def test_every_page_renders_on_an_empty_database(fn):
    run_page(fn)


def test_new_research_form_blocks_live_run_without_keys():
    at = run_page(page_new)
    at.text_area(key="nr_topic").set_value("Coral reef restoration methods")
    button(at, "Start research").click()
    at.run()
    assert not at.exception
    assert any("Preflight failed" in e.value for e in at.error)
    assert runner.list_runs(runner.open_db(data_dir())) == []  # nothing was launched


def test_mock_run_started_from_the_ui_is_executed_by_the_worker_and_shown_everywhere():
    at = run_page(page_new)
    at.text_area(key="nr_topic").set_value("Coral reef restoration methods")
    at.radio(key="nr_mode").set_value("mock")
    at.run()
    at.toggle(key="nr_manual_words").set_value(True)
    at.run()
    at.number_input(key="nr_words").set_value(15_000)
    at.toggle(key="nr_faults").set_value(True)
    button(at, "Start research").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("started in a background worker" in s.value for s in at.success)
    db = runner.open_db(data_dir())
    runs = runner.list_runs(db)
    assert len(runs) == 1 and runs[0]["mode"] == "mock"
    run_id = runs[0]["id"]

    button(at, "Start research").click()  # pressing Start twice must not launch a duplicate
    at.run()
    assert any("Not started" in e.value for e in at.error) and len(runner.list_runs(db)) == 1

    monitor = run_page(page_monitor)  # renders while the worker is (probably still) running
    assert monitor.title[0].value == "Run monitor"
    deadline = time.time() + 120
    while time.time() < deadline and db.scalar("SELECT status FROM runs WHERE id=?", (run_id,)) in ("queued", "running"):
        time.sleep(0.3)
    status = db.scalar("SELECT status FROM runs WHERE id=?", (run_id,))
    assert status in ("completed", "completed_with_warnings")
    run_dir = Path(db.scalar("SELECT run_dir FROM runs WHERE id=?", (run_id,)))
    words = len((run_dir / "book.md").read_text().split())
    assert 13_000 <= words <= 17_500 and (run_dir / "book.pdf").exists()

    monitor = run_page(page_monitor)
    assert any(m.label == "Model requests" and int(m.value) > 50 for m in monitor.metric)
    library = run_page(page_library)
    assert any("Mock run" in w.value for w in library.warning)
    assert any("Executive summary" in m.value for m in library.markdown)
    logs = run_page(page_logs)
    assert any(m.label == "Requests" for m in logs.metric)
    assert any("Cost estimate" in m.value for m in logs.markdown)


def test_api_key_is_stored_masked_and_never_in_plaintext():
    secret = "AIzaSyTESTKEY-0123456789-abcdefghij"
    at = run_page(page_llm)
    at.text_input[0].set_value(secret)  # the password field of the "Add a key" form
    at.text_input[1].set_value("personal")
    at.text_input[2].set_value("project-a")
    next(b for b in at.button if b.label == "Save key").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    db = runner.open_db(data_dir())
    keys = keypool.list_keys(db, "google")
    assert len(keys) == 1 and keys[0]["alias"] == "google_key_01" and keys[0]["project_group"] == "project-a"
    assert keys[0]["masked"] == "AIza…ghij"
    rendered = " ".join(m.value for m in at.markdown)
    assert "AIza…ghij" in rendered and secret not in rendered
    for path in Path(data_dir()).rglob("*"):
        if path.is_file():
            assert secret.encode() not in path.read_bytes(), path  # not in SQLite, WAL, or the secrets file
    from deep_research.storage.secrets import SecretStore

    assert SecretStore(data_dir()).get("google_key_01") == secret

    button(at, "Disable").click()
    at.run()
    assert keypool.list_keys(db, "google")[0]["enabled"] == 0
    button(at, "Remove").click()
    at.run()
    button(at, "Yes, remove").click()
    at.run()
    assert keypool.list_keys(db, "google") == [] and SecretStore(data_dir()).get("google_key_01") is None


def test_settings_persist_and_are_validated():
    at = run_page(page_search)
    results = next(n for n in at.number_input if n.label == "Results per query")
    results.set_value(50)  # above every provider maximum
    next(t for t in at.text_input if "cx" in t.label).set_value("abc123")
    next(b for b in at.button if b.label == "Save search settings").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    saved = load_settings(runner.open_db(data_dir()))
    assert saved.search.max_results == 20 and saved.search.google_cse_cx == "abc123"
    assert any("clamped to 20" in i.value for i in at.info)

    at = run_page(page_llm)
    next(n for n in at.number_input if n.label.startswith("Retries after")).set_value(3)
    next(s for s in at.selectbox if s.label == "Backoff").set_value("linear")
    next(n for n in at.number_input if n.label.startswith("Route threshold")).set_value(12_000)
    next(b for b in at.button if b.label == "Save LLM settings").click()
    at.run()
    saved = load_settings(runner.open_db(data_dir())).llm
    assert (saved.retries, saved.backoff_strategy, saved.route_threshold_tokens) == (3, "linear", 12_000)

    at = run_page(page_performance)
    next(n for n in at.number_input if n.label.startswith("RAM budget")).set_value(1024)
    next(n for n in at.number_input if n.label == "Pages to read").set_value(2)
    next(b for b in at.button if b.label == "Save performance settings").click()
    at.run()
    saved = load_settings(runner.open_db(data_dir())).performance
    assert saved.ram_budget_mb == 1024 and saved.extraction_batch_size == 2

    at = run_page(page_retrieval)
    assert any("never contacted" in i.value for i in at.info)  # Ollama not required while the toggle is off
