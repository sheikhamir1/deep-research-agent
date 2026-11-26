"""Settings pages: LLM, search providers, embedding / retrieval, performance. Everything persists locally."""

from __future__ import annotations

import os
from datetime import date

import pandas as pd
import streamlit as st

from deep_research.llm.registry import ModelRegistry
from deep_research.retrieval import semantic
from deep_research.schemas.settings import (EMBEDDING_MODEL_TAG, GOOGLE_CSE_MAX_RESULTS, TAVILY_MAX_RESULTS, LLMSettings,
                                            PerformanceSettings, ResearchSettings, RetrievalSettings, SearchSettings)
from deep_research.storage.settings_store import default_settings, get_kv, load_pricing_snapshot
from deep_research.ui import common as ui
from deep_research.utils.paths import set_data_dir_pointer, user_config_path

PROVIDER_INFO = {
    "tavily": ("Tavily", "Primary provider. Search + page extraction, up to 20 results per query."),
    "google_cse": ("Google Custom Search JSON API (legacy)", "Optional fallback. Up to 10 results per request."),
    "gemini_grounding": ("Gemini Search grounding (paid)", "Optional. Uses Google Search through a Gemini model."),
}


# =========================================================================== LLM
def llm_settings() -> None:
    st.title("LLM settings")
    st.warning("Free-tier Gemini API keys: Google may use submitted content to improve its products. "
               "Do not send confidential or sensitive material.", icon="🔒")
    ui.key_pool_editor("google", "Google Gemini API key pool",
                       "Keys are tried in order. On a 429 the same key tries the next model in the pool; when a key's "
                       "models are exhausted the next key (project group) is used.", with_groups=True)
    ui.secret_backend_note()

    s = ui.settings()
    llm = s.llm
    st.subheader("Models and routing")
    with st.form("llm-form"):
        c1, c2 = st.columns(2)
        long_models = c1.text_area("Long-context pool (requests above the threshold) - one model ID per line, in order",
                                   "\n".join(llm.long_models), height=100)
        small_models = c2.text_area("Small-context pool (requests at or below the threshold) - one per line, in order",
                                    "\n".join(llm.small_models), height=100)
        c1, c2, c3 = st.columns(3)
        threshold = c1.number_input("Route threshold (estimated input tokens)", 1_000, 200_000, llm.route_threshold_tokens, step=1_000,
                                    help="Requests estimated above this go to the long-context pool.")
        hq = c2.text_input("Preferred small model for writing/review", llm.high_quality_small_model)
        cross = c3.toggle("Allow fallback across pools", llm.allow_cross_pool_fallback,
                          help="Off by default: a small request never silently moves to a long-context model.")
        st.markdown("**Retries and backoff**")
        c1, c2, c3, c4 = st.columns(4)
        retries = c1.number_input("Retries after the first attempt", 0, 6, llm.retries, help="Default 5 → six attempts in total (max).")
        strategy = c2.selectbox("Backoff", ["exponential", "linear"], index=["exponential", "linear"].index(llm.backoff_strategy))
        base_s = c3.number_input("Exponential base (s)", 0.0, 120.0, llm.backoff_base_s, help="5 → 5, 10, 20, 40, 60 s")
        cap_s = c4.number_input("Backoff cap (s)", 0.0, 600.0, llm.backoff_cap_s)
        c1, c2, c3, c4 = st.columns(4)
        linear = c1.number_input("Linear step (s)", 0.0, 120.0, llm.linear_step_s, help="5 → 5, 10, 15, 20, 25 s")
        jitter = c2.number_input("Jitter ratio", 0.0, 0.5, llm.jitter_ratio, step=0.05)
        retry_after = c3.number_input("Max server Retry-After honoured (s)", 1.0, 3600.0, llm.max_retry_after_s)
        cooldown = c4.number_input("Quota cooldown per key (s)", 1.0, 86_400.0, llm.quota_cooldown_s)
        st.markdown("**Limits**")
        c1, c2, c3, c4 = st.columns(4)
        concurrency = c1.number_input("Concurrent requests per key", 1, 4, llm.per_key_concurrency)
        rpm = c2.number_input("Requests per minute per key (0 = off)", 0.0, 600.0, llm.requests_per_minute_per_key)
        timeout = c3.number_input("Request timeout (s)", 10.0, 900.0, llm.request_timeout_s)
        temperature = c4.number_input("Temperature", 0.0, 2.0, llm.temperature, step=0.1)
        c1, c2, c3, c4 = st.columns(4)
        small_out = c1.number_input("Max output tokens (small pool)", 256, 65_536, llm.small_max_output_tokens, step=256)
        long_out = c2.number_input("Max output tokens (long pool)", 256, 65_536, llm.long_max_output_tokens, step=256)
        margin = c3.number_input("Context safety margin", 0.1, 0.95, llm.context_safety_margin, step=0.05,
                                 help="A request is refused before dispatch if it would exceed this share of the model's input limit.")
        thinking = c4.selectbox("Gemma thinking level", ["default", "minimal", "high"],
                                index=["default", "minimal", "high"].index(llm.gemma_thinking_level))
        schema_retries = st.number_input("Repair attempts for invalid structured output", 0, 5, llm.schema_retries)
        if st.form_submit_button("Save LLM settings", type="primary"):
            new = ui.validated(LLMSettings, dict(
                long_models=ui.lines(long_models), small_models=ui.lines(small_models), high_quality_small_model=hq.strip(),
                route_threshold_tokens=threshold, retries=retries, backoff_strategy=strategy, backoff_base_s=base_s,
                backoff_cap_s=cap_s, linear_step_s=linear, jitter_ratio=jitter, max_retry_after_s=retry_after,
                quota_cooldown_s=cooldown, per_key_concurrency=concurrency, requests_per_minute_per_key=rpm,
                request_timeout_s=timeout, temperature=temperature, small_max_output_tokens=small_out,
                long_max_output_tokens=long_out, context_safety_margin=margin, gemma_thinking_level=thinking,
                allow_cross_pool_fallback=cross, schema_retries=schema_retries))
            if new is not None:
                s.llm = new
                ui.save(s)

    st.subheader("Model registry")
    registry, verified = ModelRegistry(), get_kv(ui.get_db(), "model_limits", {}) or {}
    pricing = (load_pricing_snapshot().get("models") or {})
    rows = []
    for model in llm.long_models + llm.small_models:
        info, live, price = registry.get(model), verified.get(model, {}), pricing.get(model) or {}
        rate = price.get("input")
        rows.append({"Model ID": model, "Pool": "long" if model in llm.long_models else "small",
                     "Input limit (registry)": info.input_token_limit,
                     "Input limit (verified by API)": live.get("input_token_limit") or "not checked yet",
                     "JSON output": info.json_mode,
                     "Paid rate, USD / 1M in·out": f"{rate:.2f} · {price.get('output'):.2f}" if rate is not None else "no published paid rate",
                     "Known in registry": "yes" if info.known else "no - conservative limits assumed"})
    st.dataframe(pd.DataFrame(rows).astype(str), hide_index=True, width="stretch")
    st.caption(f"Registry: `config/model_registry.yaml`. Pricing snapshot dated {load_pricing_snapshot().get('snapshot_date', '?')} "
               "(`config/pricing_snapshot.yaml`). Preflight asks the API for each model's real limits (no tokens spent).")


# =========================================================================== search
def search_settings() -> None:
    st.title("Search providers")
    s = ui.settings()
    search = s.search
    st.caption("Queries (derived from your topic) are sent to the enabled providers. A disabled provider is simply skipped; "
               "at least one provider with a working key is needed for a live run.")

    st.subheader("Providers and priority")
    known = list(PROVIDER_INFO)
    order = [p for p in search.provider_priority if p in known] + [p for p in known if p not in search.provider_priority]
    with st.form("providers-form"):
        enabled, ranks = {}, {}
        for name in order:
            label, blurb = PROVIDER_INFO[name]
            c1, c2, c3 = st.columns([1.2, 1, 5])
            enabled[name] = c1.toggle(label.split(" (")[0], search.enabled.get(name, False), key=f"en-{name}")
            ranks[name] = c2.number_input("Priority", 1, len(known), order.index(name) + 1, key=f"rank-{name}", label_visibility="collapsed")
            c3.caption(f"**{label}** - {blurb}")
        st.warning("**Google Custom Search JSON API is a legacy product**: it is closed to new customers and existing customers "
                   "must migrate by 1 January 2027. Use it only if your project already has access. It needs a Programmable "
                   "Search Engine ID (cx).", icon="⚠️")
        cx = st.text_input("Google Programmable Search Engine ID (cx)", search.google_cse_cx)
        st.warning("**Gemini Search grounding is a paid capability** for current Gemini models (billed per grounded request). "
                   "It is never used unless you enable it here *and* confirm below.", icon="💳")
        c1, c2 = st.columns(2)
        allow_paid = c1.checkbox("I accept paid Search-grounding charges on my Google account", search.allow_paid_grounding)
        grounding_model = c2.text_input("Grounding model ID", search.grounding_model)

        st.markdown("**Query settings**")
        c1, c2, c3 = st.columns(3)
        max_results = c1.number_input("Results per query", 1, 100, search.max_results,
                                      help=f"Clamped to each provider's limit: Tavily {TAVILY_MAX_RESULTS}, Google CSE {GOOGLE_CSE_MAX_RESULTS}.")
        depth = c2.selectbox("Search depth (Tavily)", ["advanced", "basic"], index=["advanced", "basic"].index(search.depth),
                             help="Advanced costs 2 Tavily credits per query; basic costs 1.")
        raw = c3.toggle("Ask the provider for page text", search.include_raw_content,
                        help="Saves a separate fetch for most pages. Text is written straight to disk.")
        c1, c2, c3, c4 = st.columns(4)
        ranges = [None, "day", "week", "month", "year"]
        time_range = c1.selectbox("Time range", ranges, index=ranges.index(search.time_range), format_func=lambda v: v or "any time")
        start = c2.text_input("Published after (YYYY-MM-DD)", search.start_date or "")
        end = c3.text_input("Published before (YYYY-MM-DD)", search.end_date or "")
        country = c4.text_input("Country (optional)", search.country or "", help="Tavily country name, e.g. 'india'.")
        c1, c2 = st.columns(2)
        include = c1.text_area("Only these domains (one per line)", "\n".join(search.include_domains), height=90)
        exclude = c2.text_area("Never these domains (one per line)", "\n".join(search.exclude_domains), height=90)
        c1, c2, c3 = st.columns(3)
        retries = c1.number_input("Retries on transient errors", 0, 5, search.transient_retries)
        cooldown = c2.number_input("Key cooldown after quota error (s)", 1.0, 86_400.0, search.key_cooldown_s)
        timeout = c3.number_input("Request timeout (s)", 5.0, 300.0, search.request_timeout_s)
        if st.form_submit_button("Save search settings", type="primary"):
            bad_dates = [d for d in (start, end) if d.strip() and not _is_date(d.strip())]
            if bad_dates:
                st.error(f"Dates must be YYYY-MM-DD: {', '.join(bad_dates)}")
            else:
                new = ui.validated(SearchSettings, dict(
                    provider_priority=sorted(known, key=lambda n: (ranks[n], order.index(n))), enabled=enabled,
                    max_results=max_results, depth=depth, time_range=time_range, start_date=start.strip() or None,
                    end_date=end.strip() or None, include_domains=ui.lines(include), exclude_domains=ui.lines(exclude),
                    country=country.strip() or None, include_raw_content=raw, google_cse_cx=cx.strip(),
                    transient_retries=retries, key_cooldown_s=cooldown, request_timeout_s=timeout,
                    allow_paid_grounding=allow_paid, grounding_model=grounding_model.strip()))
                if new is not None:
                    if new.max_results != max_results:
                        st.info(f"Results per query was clamped to {new.max_results} (provider maximum).")
                    s.search = new
                    ui.save(s)
    if not any(search.enabled.values()):
        st.error("No search provider is enabled - live runs cannot find sources. Mock runs still work.")

    ui.key_pool_editor("tavily", "Tavily keys", "Several keys are rotated automatically when one runs out of credits or is rate limited. "
                                                "'Test' sends one basic query (1 credit).")
    ui.key_pool_editor("google_cse", "Google Custom Search keys (legacy)", "'Test' sends one real query to check that your project is still eligible.")
    st.caption("Gemini Search grounding uses the Google Gemini API key pool from **LLM settings**.")
    ui.secret_backend_note()


def _is_date(text: str) -> bool:
    try:
        date.fromisoformat(text)
        return True
    except ValueError:
        return False


# =========================================================================== retrieval
def retrieval_settings() -> None:
    st.title("Embedding and retrieval")
    s = ui.settings()
    r = s.retrieval
    st.caption("Evidence for each section is retrieved from the chunks of the sources that were read. Lexical retrieval "
               "(SQLite FTS5 / BM25) always works. Local semantic retrieval is optional and runs entirely on your machine through Ollama.")
    enabled = st.toggle("Enable local semantic retrieval", r.semantic_enabled, key="sem-toggle")
    with st.form("retrieval-form"):
        c1, c2 = st.columns(2)
        url = c1.text_input("Ollama URL", r.ollama_base_url, disabled=not enabled)
        override = c2.checkbox("Allow a different embedding model", r.allow_embedding_model_override, disabled=not enabled,
                               help=f"The app is built for `{EMBEDDING_MODEL_TAG}`. Changing the model starts a separate vector collection.")
        model = c1.text_input("Embedding model tag", r.embedding_model, disabled=not (enabled and override))
        batch = c2.number_input("Embedding batch size", 1, 128, r.embed_batch_size, disabled=not enabled)
        c1, c2 = st.columns(2)
        top_k = c1.number_input("Chunks retrieved per section (top-k)", 1, 40, r.top_k)
        budget = c2.number_input("Evidence token budget per section", 500, 200_000, r.evidence_token_budget, step=500)
        if st.form_submit_button("Save retrieval settings", type="primary"):
            new = ui.validated(RetrievalSettings, dict(semantic_enabled=enabled, ollama_base_url=url.strip(), embedding_model=model.strip(),
                                                       allow_embedding_model_override=override, embed_batch_size=batch, top_k=top_k,
                                                       evidence_token_budget=budget))
            if new is not None:
                s.retrieval = new
                ui.save(s)
                st.rerun()
    st.subheader("Status")
    st.markdown(f"- Exact model tag: `{r.embedding_model}`\n- Pull command: `{semantic.pull_command(r.embedding_model)}`\n"
                f"- Vector store: `{ui.base_dir() / 'vector_store'}` (Chroma on disk, one collection per run and model)\n"
                f"- Lexical index: `<run folder>/chunks/index.sqlite` (always built)")
    if not enabled:
        st.info("Semantic retrieval is **off**. Ollama is not needed and is never contacted. Retrieval mode: lexical (FTS5/BM25).")
        return
    if enabled != r.semantic_enabled:
        st.warning("Press **Save retrieval settings** to apply the toggle.")
    if st.button("Check Ollama connection"):
        with st.spinner("Contacting Ollama..."):
            st.session_state["ollama-check"] = semantic.check_ollama(r)
    check = st.session_state.get("ollama-check")
    if check:
        ok, detail = check
        (st.success if ok else st.warning)(detail)
        if ok:
            try:
                import langchain_chroma  # noqa: F401
                import langchain_ollama  # noqa: F401
            except ImportError:
                st.warning('Optional packages missing. Install them with `pip install -e ".[semantic]"`. Until then: lexical fallback.')
    st.caption("If Ollama or the model is unavailable when a run starts, the run continues with lexical retrieval and says so in "
               "its summary. Embeddings are created in small batches; an interrupted run resumes without re-embedding stored chunks.")


# =========================================================================== performance
def performance_settings() -> None:
    st.title("Performance and storage")
    s = ui.settings()
    p, research = s.performance, s.research
    st.caption("Safe defaults target a laptop with 4 GB of free RAM. Sources, chunks and chapters are streamed to disk in "
               "small batches; only IDs and counters are held in memory.")
    with st.form("perf-form"):
        st.markdown("**Memory**")
        c1, c2 = st.columns(2)
        ram = c1.number_input("RAM budget for a run (MB)", 256, 262_144, p.ram_budget_mb, step=256)
        ratio = c2.slider("Reduce batch sizes above this share of the budget", 0.3, 1.0, p.ram_pause_ratio, 0.05,
                          help="Above it: batch sizes halve and new downloads wait. Above 100% of the budget the run pauses safely.")
        st.markdown("**Batch sizes** (items per node step; each batch is persisted before the next starts)")
        c1, c2, c3, c4, c5 = st.columns(5)
        search_b = c1.number_input("Search queries", 1, 10, p.search_batch_size)
        extract_b = c2.number_input("Pages to read", 1, 10, p.extraction_batch_size)
        quality_b = c3.number_input("Sources scored per request", 1, 10, p.quality_batch_size)
        claims_b = c4.number_input("Sources for claim extraction", 1, 10, p.claims_batch_size)
        write_b = c5.number_input("Sections written", 1, 4, p.write_batch_sections)
        st.markdown("**Concurrency and chunking**")
        c1, c2, c3, c4 = st.columns(4)
        workers = c1.number_input("Parallel page downloads", 1, 4, p.extraction_concurrency, help="Also the size of the bounded download queue.")
        chunk = c2.number_input("Chunk size (tokens)", 200, 4_000, p.chunk_tokens, step=100)
        overlap = c3.number_input("Chunk overlap (tokens)", 0, 500, p.chunk_overlap_tokens, step=10)
        runs = c4.number_input("Runs at the same time", 1, 4, p.max_concurrent_runs)
        c1, c2, c3 = st.columns(3)
        max_bytes = c1.number_input("Largest page download (MB)", 0.1, 50.0, p.fetch_max_bytes / 1e6, step=0.5)
        fetch_timeout = c2.number_input("Page download timeout (s)", 3.0, 120.0, p.fetch_timeout_s)
        disk = c3.number_input("Minimum free disk space to start (MB)", 50, 1_000_000, p.min_free_disk_mb, step=50)
        st.markdown("**Research limits**")
        c1, c2, c3, c4 = st.columns(4)
        subtopics = c1.number_input("Subtopics (max)", 3, 20, research.max_subtopics)
        qps = c2.number_input("Queries per subtopic", 1, 8, research.queries_per_subtopic)
        gaps = c3.number_input("Gap-filling rounds", 0, 5, research.max_gap_iterations)
        calls = c4.number_input("Search calls (max)", 1, 1_000, research.max_search_calls)
        c1, c2, c3, c4 = st.columns(4)
        min_sources = c1.number_input("Sources to read (min)", 3, 500, research.min_sources)
        max_sources = c2.number_input("Sources to read (max)", 5, 1_000, research.max_sources)
        per_domain = c3.number_input("Sources per domain (max)", 1, 100, research.max_sources_per_domain)
        quality = c4.number_input("Minimum source quality (0-1)", 0.0, 1.0, research.min_quality_score, step=0.05)
        c1, c2, c3, c4 = st.columns(4)
        claims = c1.number_input("Claims per source", 1, 20, research.claims_per_source)
        revisions = c2.number_input("Revision rounds", 0, 3, research.max_revision_rounds)
        retry_rounds = c3.number_input("Automatic retry rounds for deferred sections", 0, 3, research.max_retry_rounds)
        pdf = c4.toggle("Export PDF by default", s.pdf_export)
        save_clicked = st.form_submit_button("Save performance settings", type="primary")
    if save_clicked:
        if min_sources > max_sources:
            st.error("'Sources to read (min)' cannot exceed the maximum.")
        else:
            new_p = ui.validated(PerformanceSettings, dict(
                ram_budget_mb=ram, ram_pause_ratio=ratio, search_batch_size=search_b, extraction_batch_size=extract_b,
                extraction_concurrency=workers, quality_batch_size=quality_b, claims_batch_size=claims_b,
                write_batch_sections=write_b, chunk_tokens=chunk, chunk_overlap_tokens=min(overlap, chunk // 2),
                fetch_max_bytes=int(max_bytes * 1e6), fetch_timeout_s=fetch_timeout, max_concurrent_runs=runs, min_free_disk_mb=disk))
            new_r = ui.validated(ResearchSettings, {**research.model_dump(), **dict(
                max_subtopics=subtopics, queries_per_subtopic=qps, max_gap_iterations=gaps, max_search_calls=calls,
                min_sources=min_sources, max_sources=max_sources, max_sources_per_domain=per_domain, min_quality_score=quality,
                claims_per_source=claims, max_revision_rounds=revisions, max_retry_rounds=retry_rounds)})
            if new_p is not None and new_r is not None:
                s.performance, s.research, s.pdf_export = new_p, new_r, pdf
                ui.save(s)
    if st.button("Restore safe defaults", help="Resets performance and research limits. Keys, models and search settings are kept."):
        defaults = default_settings()
        s.performance, s.research = defaults.performance, defaults.research
        ui.save(s, "Safe defaults restored.")
        st.rerun()

    st.subheader("Data directory")
    st.markdown(f"Current: `{ui.base_dir()}`  \nHolds the database (`app.sqlite`), one folder per run under `runs/`, and - when the OS "
                f"keyring is unavailable - the encrypted secrets file. The encryption key lives separately in `{user_config_path()}`.")
    if os.environ.get("DRA_DATA_DIR"):
        # e.g. Docker: the location is fixed by the environment, so a value saved here would be ignored.
        st.info("The data directory is fixed by the `DRA_DATA_DIR` environment variable, so it cannot be changed here. "
                "In Docker it is the `/data` volume - change where it is stored in `docker-compose.yml`.")
    else:
        with st.form("datadir-form"):
            new_dir = st.text_input("Change data directory", str(ui.base_dir()), help="Existing runs are not moved. `DRA_DATA_DIR`, when set, wins over this.")
            if st.form_submit_button("Use this directory"):
                try:
                    from pathlib import Path

                    target = Path(new_dir).expanduser()
                    target.mkdir(parents=True, exist_ok=True)
                    probe = target / ".write_test"
                    probe.write_text("ok", encoding="utf-8")
                    probe.unlink()
                    set_data_dir_pointer(str(target))
                    st.cache_resource.clear()
                    st.success(f"Data directory set to `{target}`.")
                    st.rerun()
                except OSError as exc:
                    st.error(f"That folder cannot be used ({type(exc).__name__}).")
