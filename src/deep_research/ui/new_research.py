"""New research: describe the book, run preflight, start a background run."""

from __future__ import annotations

import streamlit as st
from pydantic import ValidationError

from deep_research.graph import runner
from deep_research.graph.preflight import passed, run_preflight
from deep_research.schemas.settings import PAGE_FORMATS, RunConfig
from deep_research.ui import common as ui


def _build_config(values: dict) -> RunConfig | None:
    try:
        return RunConfig(**values, settings=ui.settings())
    except ValidationError as exc:
        for err in exc.errors():
            st.error(f"`{'.'.join(str(p) for p in err['loc'])}`: {err['msg']}")
        return None


def render() -> None:
    st.title("New research")
    st.caption("Describe the book you want. The agent plans the research, searches, reads and checks sources, then writes "
               "a cited 50-80 page book. A full run makes well over a hundred model requests and can take hours on free-tier quotas.")
    st.info(ui.PRIVACY_NOTICE, icon="🔒")

    topic = st.text_area("Topic *", key="nr_topic", height=80, placeholder="e.g. The future of solid-state batteries for electric vehicles")
    left, right = st.columns(2)
    objective = left.text_area("Objective", key="nr_objective", height=80, placeholder="What should a reader be able to understand or decide?")
    scope_notes = right.text_area("Scope", key="nr_scope", height=80, placeholder="What to include; angle or questions to answer")
    c1, c2, c3 = st.columns(3)
    audience = c1.text_input("Audience", "Educated general reader", key="nr_audience")
    language = c2.text_input("Language", "English", key="nr_language")
    region = c3.text_input("Region focus", key="nr_region", placeholder="e.g. European Union (optional)")
    c1, c2, c3 = st.columns(3)
    date_range = c1.text_input("Time range", key="nr_dates", placeholder="e.g. 2015-2026 (optional)")
    exclusions = c2.text_input("Exclusions", key="nr_excl", placeholder="Topics or source types to leave out")
    point_of_view = c3.text_input("Point of view", "Neutral, balanced", key="nr_pov")

    st.subheader("Size and depth")
    c1, c2, c3 = st.columns(3)
    orientation = c1.selectbox("Orientation", ["balanced", "academic", "practical"], key="nr_orient")
    depth = c2.selectbox("Depth", ["deep", "fast"], key="nr_depth",
                         format_func=lambda d: {"deep": "Deep research (default)", "fast": "Fast - reduced coverage"}[d])
    page_format = c3.selectbox("Page format", list(PAGE_FORMATS), key="nr_format",
                               help="Sets words per page: " + ", ".join(f"{k} ≈ {v}" for k, v in PAGE_FORMATS.items())
                                    + " (measured on the built-in PDF export).")
    words_per_page = PAGE_FORMATS[page_format]
    if depth == "fast":
        st.warning("Fast profile: basic search depth, fewer queries and sources. Coverage is reduced and the book says so.")
    c1, c2, c3 = st.columns(3)
    target_pages = c1.slider("Target pages", 50, 80, 60, key="nr_pages")
    auto_words = target_pages * words_per_page
    manual_words = c2.toggle("Set the word budget myself", key="nr_manual_words")
    if manual_words:
        target_words = c2.number_input("Word budget", 50 * words_per_page, 80 * words_per_page, auto_words, step=500, key="nr_words",
                                       help="Kept within the 50-80 page range for this page format.")
        target_pages = max(50, min(80, round(target_words / words_per_page)))
    else:
        target_words = None
        c2.metric("Word budget", f"{auto_words:,}", help=f"{target_pages} pages × {words_per_page} words per {page_format} page")
    auto_chapters = c3.toggle("Choose chapter count automatically", True, key="nr_auto_ch")
    chapter_count = None if auto_chapters else c3.number_input("Chapters", 3, 24, 10, key="nr_chapters")
    total = target_words or auto_words
    st.caption(f"Plan: about **{total:,} words** ≈ **{total / words_per_page:.0f} {page_format} pages**. Page counts are "
               "approximate until the PDF is produced; the real count is reported after the run.")

    st.subheader("Run mode")
    c1, c2, c3 = st.columns(3)
    mode = c1.radio("Mode", ["live", "mock"], key="nr_mode", horizontal=True,
                    format_func=lambda m: {"live": "Live (real APIs)", "mock": "Mock demo (no APIs)"}[m])
    pdf_export = c2.toggle("Also export a PDF", ui.settings().pdf_export, key="nr_pdf", help="Markdown is always the canonical output.")
    mock_faults, mock_delay = False, 0.0
    if mode == "mock":
        mock_faults = c3.toggle("Simulate API failures", key="nr_faults", help="Injects a few 429/503/invalid-JSON responses "
                                                                             "to demonstrate retry, backoff and the ledger.")
        mock_delay = c3.slider("Simulated delay per model call (s)", 0.0, 2.0, 0.0, 0.05, key="nr_delay",
                               help="Slows the demo down so you can try Pause, Resume and Cancel.")
        st.warning("Mock mode uses a built-in fake model and fake search results. Every output is labelled as synthetic - "
                   "it is a demo of the pipeline, not research.")
    live_search_test = mode == "live" and st.checkbox(
        "During preflight, also send one real test query to each search provider (uses 1 credit / quota unit each)", key="nr_live_test")

    values = dict(topic=topic or "", objective=objective, audience=audience, language=language, scope_notes=scope_notes,
                  date_range=date_range, region=region, exclusions=exclusions, point_of_view=point_of_view,
                  orientation=orientation, depth=depth, target_pages=target_pages, page_format=page_format,
                  words_per_page=words_per_page, target_words=target_words, chapter_count=chapter_count, mode=mode,
                  mock_faults=mock_faults, mock_delay_s=mock_delay, pdf_export=pdf_export)

    st.divider()
    b1, b2, _ = st.columns([1, 1, 3])
    do_preflight = b1.button("Run preflight", width="stretch")
    do_start = b2.button("Start research", type="primary", width="stretch")
    if not (do_preflight or do_start):
        return
    if len((topic or "").strip()) < 3:
        st.error("Enter a topic first.")
        return
    cfg = _build_config(values)
    if cfg is None:
        return
    db, base = ui.get_db(), ui.base_dir()
    with st.spinner("Checking keys, models, providers, storage..."):
        checks = run_preflight(db, base, cfg, test_search_live=bool(live_search_test))
    with st.expander("Preflight results", expanded=True):
        ui.show_checks(checks)
    if not passed(checks):
        st.error("Preflight failed - fix the ❌ items above (see LLM settings / Search providers), then try again.")
        return
    if not do_start:
        st.success("Preflight passed. Items marked ⚠️ are optional features that will be unavailable or need attention.")
        return
    try:
        run_id = runner.create_run(db, base, cfg)
    except runner.DuplicateRunError as exc:
        st.error(f"Not started: {exc}")
        return
    runner.start(db, base, run_id)
    st.session_state["run_id"] = run_id
    st.success(f"Run `{run_id}` started in a background worker. You can close this tab; the run continues.")
    if st.session_state.get("pages"):
        st.switch_page(st.session_state["pages"]["monitor"])
