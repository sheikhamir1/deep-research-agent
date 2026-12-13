# Deep Research Agent

- 🚀 **Live Demo:** https://sheikhamir77-deep-research-agent.hf.space
- 📦 **HuggingFace Code:** https://huggingface.co/spaces/sheikhamir77/deep-research-agent

## How to run locally (Quick Tip)

**How To Download HuggingFace Code:**

```
git clone https://huggingface.co/spaces/sheikhamir77/deep-research-agent
cd deep-research-agent
pip install -r requirements.lock && pip install -e . --no-deps
cp .env.example .env # add NVIDIA_API_KEYS, TAVILY_API_KEYS
streamlit run app.py
```

A local-first research system that turns a single topic into a fully sourced, 50-80 page book. It plans the research, searches the web, reads and rates sources, builds a claim ledger, writes the book section by section, verifies citations, and reports every token and model request it used.

The application is a Streamlit UI plus a separate LangGraph worker process. The UI only renders pages, saves settings, and writes control requests (pause / resume / cancel). The worker executes the 18-node graph in its own process and checkpoints after every batch, so closing the browser tab does not stop a run.

> **Not offline.** The app runs on your machine, but your topic, prompts, and selected source excerpts are sent to the API providers you configure. The provider's free-tier terms may allow submitted content to be used to improve its products. Do not send confidential, personal, or regulated data through free-tier keys.

---

## Table of contents

1. [Status of this build](#status-of-this-build)
2. [Architecture](#architecture)
3. [Technology stack](#technology-stack)
4. [Quick start](#quick-start)
5. [First steps](#first-steps)
6. [How it works](#how-it-works)
7. [Configuration](#configuration)
8. [Outputs](#outputs)
9. [Tests](#tests)
10. [Project layout](#project-layout)
11. [Known limitations](#known-limitations)

---

## Status of this build

| Area                                                                  | State                                                                                                                                                                                                                   |
| --------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Full pipeline in **mock mode** (fake model + fake search, no network) | Runs end to end. 87 automated tests pass. Driven through the real UI in a headless browser, including Pause and Resume.                                                                                                 |
| **Live mode** (real NVIDIA NIM / Tavily calls)                    | **Live mode was originally exercised with Gemini and Tavily on Windows 10; the shipped build (v1.1.0) is NVIDIA NIM + Tavily only.** Google Custom Search and Gemini Search grounding remain optional/untested paths. Adapters are also covered by tests with stubbed HTTP clients and scripted transports. |
| Local semantic retrieval (Ollama + Chroma)                            | **Not tested; reserved for future improvement.** Lexical retrieval (SQLite FTS5) is the tested path.                                                                                                                    |
| **Docker**                                                            | The image builds and the app was exercised inside a container on Windows 10 (tests, mock run, stop and resume). See [DOCKER.md](DOCKER.md).                                                                             |
| PDF export                                                            | Works through `markdown-pdf` (PyMuPDF). `pandoc` is not used.                                                                                                                                                           |
| OS keyring                                                            | Not available in the build environment, so only the encrypted-file fallback was exercised.                                                                                                                              |

The sample in `examples/sample_mock_run/` is **synthetic**: placeholder text, `.example` URLs, invented numbers. It demonstrates the pipeline, file layout, and accounting. It is not research.

Model IDs, limits, and prices in `config/` were copied from the official provider pages on 2026-11-15 (the Google entries are legacy snapshot data, unused by the NVIDIA-only build; the NVIDIA entry is the live one). They change. Preflight re-reads each model's real limits from the API before a live run.

---

## Architecture

### High-level design

- **UI process**: Streamlit (`app.py`) renders pages and writes control requests to SQLite.
- **Worker process**: `python -m deep_research.graph.worker <run_id>` executes the LangGraph graph.
- **State**: LangGraph state holds only IDs, counters, and cursors. Heavy data (page text, chunks, chapters, claims) lives on disk and in SQLite.
- **Checkpoints**: SQLite (`checkpoints.sqlite`) after every batch, so runs resume after pause, crash, reboot, or worker kill.
- **Idempotency**: every unit of work is tracked in `work_items`; completed units are never dispatched again.

### End-to-end pipeline (18 nodes)

```
intake -> scope -> research plan -> search queries -> search (batches) -> normalise + de-duplicate
       -> read sources (batches) -> rate quality -> claim ledger -> gap check --(gaps)--> search queries
       -> outline -> chapter budgets -> write sections (batches) -> verify chapters and citations
       -> revise -> assemble book + references -> final audit -> metrics and summary
```

Node list, in execution order:

1. `intake_and_validate` - validate keys/providers, write run config audit.
2. `scope_topic` - LLM scopes the topic into a research question, in/out scope, key terms.
3. `build_research_plan` - LLM creates subtopics with questions.
4. `generate_search_queries` - LLM generates queries per subtopic (first pass); gap-driven passes reuse suggested queries.
5. `search_provider_batches` - run search providers, persist results and raw content.
6. `normalize_deduplicate_results` - canonicalise URLs, deduplicate sources, select sources.
7. `extract_source_batches` - fetch/extract pages, chunk and index them.
8. `evaluate_source_quality` - LLM rates source authority/relevance/evidence type.
9. `build_evidence_and_claim_ledger` - LLM extracts claims per source; consolidates per subtopic.
10. `research_gap_check` - LLM evaluates coverage; may loop back to query generation.
11. `create_book_outline` - LLM creates title, thesis, terminology, chapters, sections.
12. `allocate_chapter_budgets` - deterministic word budget allocation.
13. `write_chapter_batches` - LLM writes each section; assembles chapters.
14. `verify_chapters_and_citations` - deterministic checks plus LLM review per chapter.
15. `resolve_revisions` - LLM revises flagged sections; may retry deferred writes.
16. `compile_book_and_references` - LLM writes opening; renders book, sources, methodology.
17. `final_quality_audit` - deterministic audit plus LLM editor pass; optional PDF.
18. `generate_metrics_and_run_summary` - decides final status; writes summary and metrics.

### Data flow and API consumption

- **Search API**: one call per query (up to `max_search_calls`, default 60), with provider/key rotation internally. Optional provider-native extraction per batch.
- **LLM API**: one call per logical unit, with internal retries/backoff and key/model rotation:
  - scope: 1
  - plan: 1
  - queries: 1 (first pass)
  - quality: 1 per batch (default 5 sources/batch)
  - claims: 1 per usable source
  - consolidation: 1 per subtopic with 2+ claims
  - gap check: 1 per iteration (up to `max_gap_iterations + 1`)
  - outline: 1
  - writes: 1 per section
  - reviews: 1 per chapter
  - revisions: 1 per revised section
  - opening: 1
  - editor: 1
- A typical 60-page deep run makes 150+ LLM calls. On free-tier quotas, expect hours.

### LLM routing and failover

- Routing threshold defaults to 10,000 estimated tokens: above it the request uses the long-context pool, at or below it the small-context pool. In this build both pools are served by the single NVIDIA model (`nvidia/nemotron-3.5-lightning-30b-a3b` in `long_models`, `small_models`, and `high_quality_small_model`).
- `allow_cross_pool_fallback` is off by default in this build, so a request never silently moves to the other pool's models.
- A request that would not fit any model's context is refused before dispatch (`ContextOverflow`).
- Failover order per unit: for each usable key in pool order, for each fitting model:
  - skip if model is globally unavailable or project group is in cooldown;
  - retry transient failures with backoff (default exponential 5, 10, 20, 40, 60 s; 5 retries; `Retry-After` honoured);
  - auth error marks the key invalid and moves to the next key;
  - 429/quota cools down the project group for that model and moves on;
  - 404 marks the model unavailable globally;
  - bad request / blocked / capability errors are permanent and stop rotation.
- If every key/model pair fails, the unit is **deferred** (`deferred_provider_exhausted`), independent work continues, and the run ends as `partial`, never `completed`.

### Key pools and project groups

- Multiple keys per provider are supported.
- NVIDIA keys are tried in order and rotate automatically: on a quota error that key cools down for the model and the next key is used. (The key-pool layer also supports **project groups** — keys sharing one upstream quota cool down together — but this build exposes no group setting for NVIDIA keys, so each NVIDIA key currently forms its own group.)
- Keys are stored in the OS keyring or an encrypted local file, never in SQLite, logs, or exports.

### Memory and batching

- Graph state holds only IDs, counters, and cursors.
- Page text, chunks, and chapters stream to disk in small batches.
- A RAM monitor halves batch sizes under pressure and pauses the run safely when the budget is exceeded.
- Defaults target a laptop with 4 GB free.

### Evidence and citations

- Every claim is tied to source IDs.
- Citations in the book (`[S012]`) are checked against the source register; unknown IDs are removed and unsupported statements are flagged and revised.
- Sources that could not be read stay listed as snippet-only and are never cited as evidence.
- Web pages are treated as untrusted data.

### Run states

`queued`, `running`, `pausing`, `paused`, `cancelled`, `completed`, `completed_with_warnings`, `partial`, `failed`. Each has a plain-language explanation and, where applicable, a Resume or Retry action. The graph runs in a separate worker process, so closing the browser tab does not stop a run. If the worker dies (crash, reboot, kill), the app marks the run resumable and continues from the last checkpoint without repeating finished searches or model calls.

---

## Technology stack

- **Language**: Python 3.13 (tested target).
- **Orchestration**: LangGraph with SQLite checkpoints.
- **UI**: Streamlit (`streamlit run app.py`).
- **LLM**: NVIDIA NIM API (OpenAI-compatible) - `nvidia/nemotron-3.5-lightning-30b-a3b` is the only model used for every task. The provider/URL/request shape are NVIDIA-specific; the exact model id is a single constant and can be changed without touching the architecture. Google/Gemini is **never** used.
  - **Future**: multi-provider support is planned. When it lands, the router/backend layer and the provider-agnostic tests (`tests/test_llm_router.py`, `tests/test_pipeline.py`) are updated to the multi-provider architecture; until then the tests reference the NVIDIA provider + a model constant, not a hard-coded model.
- **Search**: Tavily (primary), Google Custom Search JSON API (legacy, optional), Gemini Search grounding (paid, opt-in).
- **Storage**: SQLite (run state, claims, sources, metrics), Markdown/JSONL artifacts, local files for page text and chunks.
- **Retrieval**: lexical SQLite FTS5 by default; optional local semantic retrieval via Ollama + Chroma (`qwen3-embedding:0.6b`).
- **PDF**: `markdown-pdf` (PyMuPDF).
- **Secrets**: OS keyring with encrypted-file fallback (Fernet).
- **Container**: Docker / docker-compose (image builds; Windows Docker Desktop untested).
- **Testing**: pytest (87 tests, no network, no API quota).

---

## Quick start

There are two ways to run it. Both end at http://localhost:8501.

### Option 1: Docker (recommended)

```bash
cd deep-research-agent
docker compose up -d --build
```

Step-by-step instructions for Windows, data locations, backups, and troubleshooting are in [DOCKER.md](DOCKER.md).

### Option 2: your own Python

Use **Python 3.13**. `requirements.lock` was generated on Python 3.13 (Linux) and is only reliable there.

```bash
cd deep-research-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.lock && pip install -e . --no-deps
streamlit run app.py
```

If `pip install -r requirements.lock` fails, your Python version is the usual cause. On Python 3.14 the pinned `pandas==2.2.3` has no prebuilt package, so pip tries to compile it and stops with a `meson` / `vswhere.exe` error. Either create the virtual environment with Python 3.13 (on Windows: `py -3.13 -m venv .venv`), or install unpinned versions with `pip install -e ".[dev]"`. The unpinned route and Python 3.11, 3.12, and 3.14 are untested, and so is running without Docker on Windows.

### First steps

1. Try it without keys: **New research** -> enter a topic -> Mode **Mock demo** -> **Start research**. A 60-page synthetic book appears in about 10 seconds. Raise "Simulated delay per model call" to try Pause and Resume.
2. For real research: add an NVIDIA NIM API key under **LLM settings** and a Tavily key under **Search providers**, press **Test** on each, then start a **Live** run.

A live run makes well over a hundred model requests. On free-tier quotas, expect hours, not minutes.

### Keys

Add keys in the UI (stored in the OS keyring, or in an encrypted file when no keyring exists), or bootstrap them:

```bash
cp .env.example .env      # then fill in NVIDIA_API_KEYS, TAVILY_API_KEYS (comma-separated for several keys)
```

Order of precedence: real environment variables, then `.env`, then `.streamlit/secrets.toml`. Keys are never written to SQLite, logs, exports, or error messages. The UI shows masked values only.

Several keys per provider are supported (comma-separated, e.g. `NVIDIA_API_KEYS=key1,key2`). Keys are rotated automatically; on a quota error the key cools down and the next key is tried.

Run a worker by hand (for example from a terminal, without the UI):

```bash
python -m deep_research.graph.worker <run_id> [--data-dir DIR]
```

---

## How it works

Routing, failover, memory, and evidence behaviour are described in [Architecture](#architecture). In short:

- Each request's input is estimated before dispatch. Above the threshold (default 10,000 tokens) it goes to the long-context pool; otherwise to the small-context pool. A request that would not fit a model is refused before it is sent.
- On a 429 or quota error: same key, next model in the pool; then the next key (project group), first model again. Transient errors (500/503/timeouts) retry with backoff. A server `Retry-After` is honoured.
- When every key and model is exhausted, the unit is deferred, independent work continues, and the run ends as `partial`.
- The graph state holds only IDs, counters, and cursors. Page text, chunks, and chapters stream to disk in small batches.
- Every claim is tied to source IDs. Citations are checked against the source register; unknown IDs are removed and unsupported numbers are flagged and revised.

---

## Configuration

Everything is editable in Streamlit and saved locally. Defaults live in `config/default_settings.yaml`.

| Page                    | What you set                                                                                                                                |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| New research            | Topic, objective, audience, language, scope, time range, region, exclusions, depth, pages (50-80), chapters, word budget                    |
| LLM settings            | NVIDIA key pool (add / test / enable / disable / remove), model ID, route threshold, retries, backoff, per-key concurrency |
| Search providers        | Enable / disable and prioritise providers, keys per provider, results per query, depth, date and domain filters                             |
| Embedding and retrieval | Local semantic retrieval toggle, Ollama URL, model tag, pull command, vector-store path, batch size                                         |
| Performance and storage | RAM budget, batch sizes, concurrency, chunking, research limits, data directory                                                             |
| Run monitor             | Current node, batch progress, elapsed time, sources, chapters, model, requests, tokens, retries, warnings                                   |
| Logs and metrics        | Events filtered by node / level / status, per-request ledger, token and cost dashboard, exports                                             |
| Library and outputs     | Past runs; resume, retry, cancel, delete; read the book, sources, claims; download Markdown, PDF, zip                                       |

Local semantic retrieval is off by default. To use it: install [Ollama](https://ollama.com), run `ollama pull qwen3-embedding:0.6b`, install the extra with `pip install -e ".[semantic]"`, and switch on the toggle. If Ollama is unavailable when a run starts, the run falls back to lexical retrieval and says so.

Environment variables are listed in `.env.example`.

---

## Outputs

Each run gets a folder under `<data dir>/runs/<run id>/`:

| File                                    | Content                                                                                              |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `book.md`                               | The book - canonical output, with contents, chapters, glossary, methodology, limitations, references |
| `book.pdf`                              | Optional PDF (A5 by default; B5, A4, Letter available)                                               |
| `sources.md`, `sources.jsonl`           | Source register: URL, title, dates, quality, where each source is cited                              |
| `claims.jsonl`                          | Claim ledger: corroborated, single-source and contested claims                                       |
| `methodology.md`                        | What was searched, how sources were chosen, what was excluded                                        |
| `research_metrics.md`, `metrics/`       | Tokens per node / model / key / route, retries, timings, cost estimate, CSV exports                  |
| `run_summary.md`, `final_audit.md`      | Status, numbers, deferred units, disclosures                                                         |
| `logs/events.jsonl`, `logs/run.log`     | Structured per-node log (summaries only - no prompts, page text or keys)                             |
| `chapters/`, `sources/`, `chunks/`      | Chapter files, stored page text, retrieval index                                                     |
| `run_config.json`, `checkpoints.sqlite` | Configuration snapshot and LangGraph checkpoints                                                     |

**Cost estimate.** `research_metrics.md` prices tokens with the dated snapshot in `config/pricing_snapshot.yaml`. It is a paid-tier equivalent for comparison; free-tier use is not billed. The NVIDIA model used by this build has no published per-token paid rate in the snapshot and is reported as "N/A"; the snapshot's Google entries are legacy data from before the NVIDIA-only build.

**Page counts.** Page format sets words per page (A5 300, B5 430, A4 600, Letter 560 - measured on the built-in PDF export). The planned count is approximate; the real PDF page count is reported after the run.

---

## Tests

```bash
pytest                 # 87 tests, about 40 seconds, no network and no API quota
docker compose exec app pytest     # the same suite inside the container
```

| File                            | Covers                                                                                                                                                   |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tests/test_llm_router.py`      | Routing threshold, key and model failover order, backoff schedules, Retry-After, context guard, ledger rows                                              |
| `tests/test_search.py`          | Provider adapters (stubbed HTTP), result clamping, key rotation, exhaustion                                                                              |
| `tests/test_storage_secrets.py` | Encrypted secret store, masking, settings persistence, `.env` bootstrap                                                                                  |
| `tests/test_ingest_evidence.py` | URL normalisation, de-duplication, chunking, retrieval, claim ledger, citation checks                                                                    |
| `tests/test_pipeline.py`        | End-to-end mock run, batching, memory pressure, failover, deferral and retry, pause / cancel, crash and kill recovery, metrics vs ledger, PDF, preflight |
| `tests/test_ui.py`              | Every Streamlit page renders, settings persist, keys stay masked, a mock run started from the form                                                       |

There are no live-provider tests. A `live` pytest marker is registered for you to add them.

---

## Project layout

```
app.py                        Streamlit entry point
config/                       default_settings.yaml, model_registry.yaml, pricing_snapshot.yaml
src/deep_research/
  graph/                      state, nodes, builder, runner (lifecycle), worker (process), preflight
  llm/                        router, transport (NVIDIA NIM + dormant google-genai adapter), backoff, token estimate, ledger, mock transport
  search/                     provider interface, Tavily, Google CSE, Gemini grounding, mock, router
  ingest/                     URL normalisation, fetch + extraction, chunking
  retrieval/                  lexical (FTS5), semantic (Ollama + Chroma), retriever
  evidence/                   source quality, claim ledger, citation checks
  writing/                    section prompts, book assembly, PDF export
  observability/              structured logging, memory monitor, metrics and reports
  storage/                    SQLite schema, secret store, settings store
  schemas/                    Pydantic models for settings, run config and model outputs
  ui/                         Streamlit pages
  prompts.py, utils/
tests/                        pytest suite
Dockerfile, docker-compose.yml, .dockerignore, DOCKER.md     container setup and guide
examples/sample_mock_run/     outputs of one synthetic mock run
data/                         default data directory (git-ignored)
logs/                         app.log, worker.log (git-ignored)
```

---

## Known limitations

- **Live mode was originally exercised with Gemini and Tavily on Windows 10; the shipped build (v1.1.0) is NVIDIA NIM + Tavily only.** Google Custom Search and Gemini Search grounding remain optional/untested paths; further fixes may be needed as usage expands.
- **Semantic retrieval is not tested** and is reserved for future improvement. Its packages are not pinned in `requirements.lock`.
- **Docker on Windows 10 has been exercised** (image build, container run, tests, mock run, stop and resume); broader platform coverage may still be limited. See [DOCKER.md](DOCKER.md).
- After a worker is killed (crash, or the container is stopped mid-run) the run resumes correctly, but the time spent in the interrupted session is not added to the run's elapsed time.
- **Google Custom Search JSON API is a legacy product**: closed to new customers; existing customers must migrate by 1 January 2027. It is off by default.
- **Gemini Search grounding is a paid capability** and is never used unless you enable it and confirm the charge.
- Pages behind logins, paywalls, or CAPTCHAs are not read. `robots.txt` is respected. Such sources are disclosed.
- One run at a time by default. Raising the limit multiplies memory and quota use.
- The in-app book preview strips in-page anchors; contents and citation links work in the downloaded Markdown and PDF.
- Word counts land within roughly 15% of the target in mock mode; real models will vary more.
- This is a research assistant, not a substitute for professional legal, medical, or financial advice. Check the cited sources before relying on anything it writes.
