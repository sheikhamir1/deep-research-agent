"""Preflight validation, run when the user presses *Run preflight* or *Start* - never at import.

Model availability is checked with a metadata lookup (``models.get``), which consumes no tokens.
Search providers are only called when ``test_search_live=True`` (one real query per provider,
which spends a credit / counts against quota) - the UI makes that an explicit choice.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import psutil

from deep_research.llm.registry import ModelRegistry
from deep_research.llm.transport import GoogleGenAITransport, LLMError, LLMTransport
from deep_research.schemas.settings import EMBEDDING_MODEL_TAG, RunConfig
from deep_research.search.router import PROVIDER_FACTORIES, build_providers
from deep_research.storage.db import Database
from deep_research.storage.secrets import SecretStore
from deep_research.storage.settings_store import get_kv, set_kv
from deep_research.utils.keypool import load_pool, update_key
from deep_research.utils.text import redact, utcnow

OK, WARN, FAIL = "ok", "warn", "fail"


@dataclass
class Check:
    name: str
    status: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def passed(checks: list[Check]) -> bool:
    return not any(c.status == FAIL for c in checks)


def check_models(db: Database, cfg: RunConfig, pool: Any, transport: Optional[LLMTransport] = None) -> list[Check]:
    """Ask the API which configured models exist for the user's keys; store their real limits."""
    transport = transport or GoogleGenAITransport()
    registry = ModelRegistry()
    llm = cfg.settings.llm
    limits: dict[str, Any] = dict(get_kv(db, "model_limits", {}) or {})
    out: list[Check] = []
    for label, models in (("Long-context pool (> threshold)", llm.long_models), ("Small-context pool (<= threshold)", llm.small_models)):
        available = 0
        for model in models:
            verdict, detail = WARN, "could not be verified"
            for key in pool.usable():
                try:
                    info = transport.model_info(key.secret, model)
                except LLMError as exc:
                    if exc.kind == "auth":
                        pool.mark_invalid(key, "invalid or revoked API key")
                        detail = f"{key.alias}: key rejected"
                        continue
                    if exc.kind == "not_found":
                        verdict, detail = FAIL, f"not available to {key.alias} (404). Edit the model ID in LLM settings."
                        break
                    detail = f"{key.alias}: {exc.kind} {exc.status_code or ''}".strip()
                    continue
                except Exception as exc:  # network trouble must not crash the UI
                    detail = f"{type(exc).__name__}"
                    continue
                actions = info.get("supported_actions") or []
                if actions and "generateContent" not in actions:
                    verdict, detail = FAIL, "model does not support generateContent"
                    break
                limits[model] = {"input_token_limit": info.get("input_token_limit"),
                                 "output_token_limit": info.get("output_token_limit"), "checked_at": utcnow()}
                known = registry.get(model)
                verdict = OK
                detail = (f"available via {key.alias}; input limit {info.get('input_token_limit') or known.input_token_limit:,}"
                          f", output limit {info.get('output_token_limit') or 'not reported'}")
                available += 1
                break
            out.append(Check(f"Model {model}", verdict, redact(detail)))
        if available == 0:
            out.append(Check(label, FAIL, "No model in this pool could be verified. Check the model IDs and your keys."))
    set_kv(db, "model_limits", limits)
    return out


def test_key(db: Database, base_dir: Path, alias: str, cfg_settings: Any, *,
             transport: Optional[LLMTransport] = None, providers: Optional[dict[str, Any]] = None) -> Check:
    """Test one stored key and record the outcome on the key (``healthy`` / ``invalid`` / ``error``).

    Google keys: metadata lookup of the first configured model (no tokens). Search keys: one real
    1-result query through the provider adapter (spends one credit / one quota unit).
    """
    row = db.one("SELECT * FROM api_keys WHERE alias=?", (alias,))
    if row is None:
        return Check(alias, FAIL, "Unknown key alias.")
    provider = row["provider"]
    pool = load_pool(db, SecretStore(base_dir), provider)
    key = next((k for k in pool.keys if k.alias == alias), None)
    if key is None or not key.secret:
        update_key(db, alias, status="invalid", last_error="secret not found in the secret store")
        return Check(alias, FAIL, "The secret for this key is missing from the secret store. Remove the key and add it again.")
    if provider == "google":
        transport = transport or GoogleGenAITransport()
        model = (cfg_settings.llm.small_models + cfg_settings.llm.long_models)[0]
        try:
            info = transport.model_info(key.secret, model)
        except LLMError as exc:
            if exc.kind == "auth":
                update_key(db, alias, status="invalid", last_error="key rejected (401/403)")
                return Check(alias, FAIL, "Key rejected by the Gemini API (invalid, revoked or not permitted).")
            if exc.kind == "not_found":
                update_key(db, alias, status="healthy", last_error="")
                return Check(alias, WARN, f"Key accepted, but model `{model}` is not available to it (404).")
            update_key(db, alias, status="error", last_error=redact(f"{exc.kind} {exc.status_code or ''}", (key.secret,)))
            return Check(alias, WARN, f"Could not verify: {exc.kind} {exc.status_code or ''}. Try again later.")
        except Exception as exc:
            update_key(db, alias, status="error", last_error=type(exc).__name__)
            return Check(alias, WARN, f"Could not reach the Gemini API ({type(exc).__name__}).")
        update_key(db, alias, status="healthy", last_error="")
        return Check(alias, OK, f"Key works; `{model}` input limit {info.get('input_token_limit') or 'not reported'} tokens.")
    available = providers or {p.key_provider: p for p in (factory(cfg_settings.search) for factory in PROVIDER_FACTORIES.values())
                              if p.key_provider != "google"}
    adapter = available.get(provider)
    if adapter is None:
        return Check(alias, WARN, f"No adapter is registered for provider `{provider}`.")
    if provider == "google_cse" and not cfg_settings.search.google_cse_cx:
        return Check(alias, FAIL, "Set the Programmable Search Engine ID (cx) first.")
    try:
        result = adapter.test_connection(key.secret)
    except Exception as exc:  # an adapter bug must not take the UI down
        update_key(db, alias, status="error", last_error=type(exc).__name__)
        return Check(alias, WARN, f"Test failed ({type(exc).__name__}).")
    detail = redact(result.detail, (key.secret,))
    if result.ok:
        update_key(db, alias, status="healthy", last_error="")
        return Check(alias, OK, f"{adapter.label}: {detail}" + (f" ({result.latency_ms} ms)" if result.latency_ms else ""))
    bad_key = detail.startswith(("auth", "invalid"))
    update_key(db, alias, status="invalid" if bad_key else "error", last_error=detail[:200])
    return Check(alias, FAIL if bad_key else WARN, f"{adapter.label}: {detail}")


def run_preflight(db: Database, base_dir: Path, cfg: RunConfig, *, transport: Optional[LLMTransport] = None,
                  check_models_live: bool = True, test_search_live: bool = False) -> list[Check]:
    checks: list[Check] = []
    perf = cfg.settings.performance
    # ---- storage
    try:
        probe = Path(base_dir) / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        free_mb = shutil.disk_usage(base_dir).free / (1024 * 1024)
        status = OK if free_mb >= perf.min_free_disk_mb else FAIL
        checks.append(Check("Data directory", status, f"{base_dir} is writable; {free_mb:,.0f} MB free "
                                                      f"(minimum {perf.min_free_disk_mb} MB)."))
    except OSError as exc:
        checks.append(Check("Data directory", FAIL, f"{base_dir} is not writable ({type(exc).__name__})."))
    # ---- memory
    vm = psutil.virtual_memory()
    total_mb, avail_mb = vm.total / 1048576, vm.available / 1048576
    if perf.ram_budget_mb > total_mb:
        checks.append(Check("RAM budget", WARN, f"Budget {perf.ram_budget_mb} MB exceeds installed memory ({total_mb:,.0f} MB)."))
    elif perf.ram_budget_mb > avail_mb:
        checks.append(Check("RAM budget", WARN, f"Budget {perf.ram_budget_mb} MB exceeds currently available memory "
                                                f"({avail_mb:,.0f} MB). The run will pause rather than swap heavily."))
    else:
        checks.append(Check("RAM budget", OK, f"{perf.ram_budget_mb} MB budget; {avail_mb:,.0f} MB available."))
    secrets = SecretStore(base_dir)
    checks.append(Check("Secret storage", OK, f"API keys are stored in: {secrets.backend_name}. Never in plaintext SQLite or logs."))

    if cfg.mode == "mock":
        checks.append(Check("Mode", OK, "Mock mode: no LLM or search API is called and no quota is used. Output is synthetic."))
    else:
        # ---- LLM keys + models
        pool = load_pool(db, secrets, "google")
        usable = pool.usable()
        if not usable:
            checks.append(Check("Google Gemini API keys", FAIL, "No enabled key. Add one under LLM settings (or set GOOGLE_API_KEYS)."))
        else:
            groups = {k.group for k in usable}
            checks.append(Check("Google Gemini API keys", OK, f"{len(usable)} usable key(s) in {len(groups)} project group(s): "
                                                              f"{', '.join(k.alias for k in usable)}."))
            if len(usable) > len(groups):
                checks.append(Check("Key project groups", OK, "Keys sharing a project group share quota; on a 429 the whole "
                                                              "group cools down and the next group is used."))
            if check_models_live:
                checks += check_models(db, cfg, pool, transport)
        # ---- search providers
        s = cfg.settings.search
        providers = build_providers(s, "live")
        if not providers:
            checks.append(Check("Search providers", FAIL, "No search provider is enabled. Enable Tavily under Search providers."))
        working = 0
        for p in providers:
            keys = load_pool(db, secrets, p.key_provider).usable() if p.requires_key else []
            if p.requires_key and not keys:
                checks.append(Check(f"Search: {p.label}", WARN, "Enabled but no usable API key - it will be skipped."))
                continue
            working += 1
            note = f"{len(keys)} key(s); up to {min(s.max_results, p.max_results_limit)} results per query."
            status = OK
            if getattr(p, "legacy", False):
                status, note = WARN, note + " LEGACY provider: closed to new customers, existing customers must migrate by 2027-01-01."
            if p.name == "google_cse" and not s.google_cse_cx:
                status, note = WARN, "Search engine ID (cx) is missing - the provider will fail until it is set."
            if p.name == "gemini_grounding":
                status, note = WARN, note + " PAID capability (not on the free tier for Gemini 3+); billed per request."
            if test_search_live and status != FAIL and not (p.name == "google_cse" and not s.google_cse_cx):
                try:  # one real query with the first usable key (explicitly requested by the user)
                    result = p.test_connection(keys[0].secret if keys else "")
                    live = redact(result.detail, tuple(k.secret for k in keys))
                    if result.ok:
                        note += f" Live test OK: {live}"
                    else:
                        status, note = (WARN if len(keys) > 1 else FAIL), f"Live test failed with {keys[0].alias if keys else 'no key'}: {live}"
                        working -= 0 if len(keys) > 1 else 1
                except Exception as exc:
                    status, note = WARN, note + f" Live test could not run ({type(exc).__name__})."
            checks.append(Check(f"Search: {p.label}", status, note))
        if providers and working <= 0:
            checks.append(Check("Search providers", FAIL, "No enabled search provider has a usable key."))
        if s.enabled.get("gemini_grounding") and not s.allow_paid_grounding:
            checks.append(Check("Gemini Search grounding", WARN, "Enabled in the list but 'allow paid grounding' is off, so it "
                                                                 "will not be used. It is never relied on silently."))
    # ---- embeddings
    r = cfg.settings.retrieval
    if r.semantic_enabled:
        try:
            from deep_research.retrieval import semantic

            ok, detail = semantic.check_ollama(r)
            if ok:
                try:
                    import langchain_chroma  # noqa: F401
                    import langchain_ollama  # noqa: F401
                except ImportError:
                    ok, detail = False, ("Ollama is ready, but the optional packages are missing. Install them with "
                                         "`pip install -e \".[semantic]\"`. Falling back to lexical retrieval.")
            checks.append(Check(f"Local embeddings ({r.embedding_model})", OK if ok else WARN, detail))
            if r.embedding_model != EMBEDDING_MODEL_TAG:
                checks.append(Check("Embedding model override", WARN, f"Using `{r.embedding_model}` instead of the default "
                                                                      f"`{EMBEDDING_MODEL_TAG}` (explicitly enabled)."))
        except Exception as exc:
            checks.append(Check("Local embeddings", WARN, f"Check failed ({type(exc).__name__}); lexical retrieval will be used."))
    else:
        checks.append(Check("Retrieval", OK, "Lexical retrieval (SQLite FTS5). Local semantic retrieval is off."))
    # ---- export
    if cfg.pdf_export and cfg.settings.pdf_export:
        try:
            import markdown_pdf  # noqa: F401

            checks.append(Check("PDF export", OK, f"Enabled ({cfg.page_format}). Markdown remains the canonical output."))
        except ImportError:
            checks.append(Check("PDF export", WARN, "markdown-pdf is not installed; only Markdown will be produced."))
    # ---- plan size
    checks.append(Check("Plan", OK, f"{cfg.target_pages} pages = {cfg.total_words:,} words ({cfg.page_format}), "
                                    f"{cfg.chapters} chapters, profile '{cfg.depth}'."))
    if cfg.depth == "fast":
        checks.append(Check("Coverage profile", WARN, "Fast profile = reduced coverage (fewer queries and sources)."))
    return checks
