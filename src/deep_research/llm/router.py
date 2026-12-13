"""The single LLM entry point used by every LangGraph node.

``LLMRouter`` owns: route selection (long-context vs small-context pools; in this
build both pools are served by the single NVIDIA model),
per-key pacing, the retry budget and backoff, key -> model -> next-key failover, project-group
cooldowns, structured-output validation, and one ledger row per dispatched request.

Failover order (deterministic and logged), for each usable key in pool order:
    model 1 (retry budget) -> model 2 (retry budget) -> next independent key/project ...
Permanent client errors (400) are never retried across keys or models.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from pydantic import BaseModel, ValidationError
from tenacity import Retrying, retry_if_exception, stop_after_attempt

from deep_research.llm.backoff import compute_backoff
from deep_research.llm.ledger import Ledger
from deep_research.llm.registry import ModelInfo, ModelRegistry
from deep_research.llm.tokens import estimate_tokens
from deep_research.llm.transport import LLMError, LLMRequest, LLMResponse, LLMTransport, Usage
from deep_research.observability.logging import EventLogger
from deep_research.schemas.settings import LLMSettings
from deep_research.utils.keypool import ApiKey, KeyPool
from deep_research.utils.text import utcnow


class ContextOverflow(Exception):
    """The assembled request is too large. Callers must split/reduce - never resend as-is."""


class LLMPermanentError(Exception):
    """Malformed request or blocked prompt: no key or model will fix it."""


class RunAborted(Exception):
    """Cancellation was requested while waiting."""


class ProviderExhausted(Exception):
    """Every eligible key/model pair failed for this unit of work."""

    def __init__(self, tried: list[dict[str, Any]], last_error: str) -> None:
        super().__init__(f"all key/model pairs exhausted: {last_error}"[:400])
        self.tried = tried
        self.last_error = last_error


@dataclass
class LLMTask:
    task_type: str
    prompt: str
    system: str = ""
    node: str = ""
    schema: Optional[type[BaseModel]] = None
    max_output_tokens: Optional[int] = None
    route_hint: str = "auto"      # auto | long | small
    quality: str = "standard"     # standard | high  (high prefers high_quality_small_model first)
    temperature: Optional[float] = None
    run_id: str = ""
    batch_id: str = ""
    item_id: str = ""
    hints: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResult:
    text: str
    parsed: Optional[BaseModel]
    model: str
    key_alias: str
    route: str
    usage: Usage
    attempts: int
    estimated_input_tokens: int


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.I)


_ALIASES: dict[str, list[str]] = {
    "research_question": ["question", "researchQuestion", "research_question_text"],
    "scope_in": ["in_scope", "scopeIn", "inScope"],
    "scope_out": ["out_of_scope", "scopeOut", "outOfScope"],
    "date_assumptions": ["dateAssumptions"],
    "success_criteria": ["successCriteria"],
    "key_terms": ["keyTerms", "terms", "keywords"],
    "time_sensitive": ["timeSensitive"],
    "high_stakes_domain": ["highStakesDomain", "high_stakes"],
    "subtopics": ["research_plan", "topics", "sub_topics", "researchPlan"],
    "questions": ["research_questions", "researchQuestions", "research_questions_list"],
    "subtopic_id": ["subtopicId", "subtopic"],
    "source_id": ["sourceId"],
    "evidence_type": ["evidenceType"],
    "claim_type": ["claimType"],
    "subtopic_ids": ["subtopicIds", "subtopics"],
    "key_points": ["keyPoints"],
    "section_no": ["sectionNo", "section"],
    "issue_type": ["issueType"],
    "high_quality_small_model": ["highQualitySmallModel"],
}


def _normalize_for_schema(obj: Any, schema: type[BaseModel]) -> Any:
    """Best-effort alias/unwrap normalization for models that paraphrase field names."""
    if not isinstance(obj, dict):
        return obj
    fields = set(schema.model_fields.keys())
    # unwrap a single-key wrapper whose value is a dict
    if len(obj) == 1:
        k, v = next(iter(obj.items()))
        if k not in fields and isinstance(v, dict):
            obj = v
    # rename aliases
    renamed = dict(obj)
    for field in fields:
        if field in renamed:
            continue
        for alias in _ALIASES.get(field, []):
            if alias in obj:
                renamed[field] = obj[alias]
                break
    # type coercion
    for field, info in schema.model_fields.items():
        if field not in renamed:
            continue
        ann = info.annotation
        origin = getattr(ann, "__origin__", None)
        val = renamed[field]
        # list coercion: string -> [string]; number -> [number]
        if origin is list and isinstance(val, str):
            renamed[field] = [val] if val.strip() else []
        # bool coercion
        if ann is bool and isinstance(val, str):
            renamed[field] = val.strip().lower() in ("true", "1", "yes")
    # recursively normalize list items if schema field is a list of BaseModel
    for field, info in schema.model_fields.items():
        if field not in renamed:
            continue
        ann = info.annotation
        origin = getattr(ann, "__origin__", None)
        if origin is list:
            args = getattr(ann, "__args__", ())
            if args and isinstance(args[0], type) and issubclass(args[0], BaseModel):
                item_schema = args[0]
                if isinstance(renamed[field], list):
                    renamed[field] = [_normalize_for_schema(x, item_schema) if isinstance(x, dict) else x
                                      for x in renamed[field]]
    return renamed


def parse_json_output(text: str, schema: type[BaseModel]) -> BaseModel:
    """Validate a model response against its Pydantic schema, tolerating fences/prose/aliases around JSON."""
    cleaned = _FENCE.sub("", text.strip())
    # try direct
    try:
        return schema.model_validate_json(cleaned)
    except (ValidationError, ValueError):
        pass
    start, end = text.find("{"), text.rfind("}")
    candidate = text[start:end + 1] if 0 <= start < end else cleaned
    # try direct on extracted
    try:
        return schema.model_validate_json(candidate)
    except (ValidationError, ValueError):
        pass
    # try normalized
    try:
        obj = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        try:
            obj = json.loads(cleaned)
        except (json.JSONDecodeError, ValueError):
            raise
    try:
        norm = _normalize_for_schema(obj, schema)
        return schema.model_validate(norm)
    except (ValidationError, ValueError) as exc:
        raise exc


def json_instruction(schema: dict[str, Any]) -> str:
    return ("\n\nReturn ONLY one valid JSON object - no markdown fences, no commentary - "
            "that conforms to this JSON Schema:\n" + json.dumps(schema, separators=(",", ":")))


class _Pacer:
    """Minimum interval between requests per project group (requests-per-minute pacing)."""

    def __init__(self, rpm: float, sleep: Callable[[float], None], clock: Callable[[], float]) -> None:
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self._sleep, self._clock = sleep, clock
        self._next: dict[str, float] = {}
        self._lock = threading.Lock()

    def wait(self, group: str) -> None:
        if self.interval <= 0:
            return
        with self._lock:
            now = self._clock()
            ready = max(now, self._next.get(group, 0.0))
            self._next[group] = ready + self.interval
        if ready > now:
            self._sleep(ready - now)


@dataclass
class LLMBackend:
    """One LLM provider wired into the router: its own key pool, transport and model lists."""
    provider: str
    pool: KeyPool
    transport: LLMTransport
    long_model_ids: list[str]
    small_model_ids: list[str]
    high_quality_model: str = ""


class LLMRouter:
    def __init__(self, settings: LLMSettings, pool: KeyPool = None, transport: LLMTransport = None,
                 registry: Optional[ModelRegistry] = None, ledger: Optional[Ledger] = None,
                 events: Optional[EventLogger] = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[float], float] = time.time, abort_check: Optional[Callable[[], bool]] = None,
                 rng: Optional[random.Random] = None, pace: bool = True,
                 backends: Optional[list["LLMBackend"]] = None) -> None:
        if backends is None:
            if pool is not None and transport is not None:
                backends = [LLMBackend(provider=getattr(pool, "provider", "google"), pool=pool, transport=transport,
                                       long_model_ids=list(settings.long_models),
                                       small_model_ids=list(settings.small_models),
                                       high_quality_model=settings.high_quality_small_model)]
            else:
                backends = []
        self.s = settings
        self.backends = backends
        self.pool = backends[0].pool if backends else pool
        self.transport = backends[0].transport if backends else transport
        self.transports = [b.transport for b in backends]
        self.registry = registry or ModelRegistry()
        self.ledger = ledger or Ledger(None)
        self.events = events
        self._sleep = sleep
        self.abort_check = abort_check
        self.rng = rng or random.Random()
        self._pacer = _Pacer(settings.requests_per_minute_per_key if pace else 0.0, self._wait, clock)
        self._sems: dict[str, threading.BoundedSemaphore] = {}
        self._sem_lock = threading.Lock()
        self.unavailable_models: dict[str, str] = {}
        self.planned_waits: list[float] = []
        self.last_model = ""

    def backend_for(self, model: str) -> Optional["LLMBackend"]:
        for b in self.backends:
            if model in (b.long_model_ids + b.small_model_ids):
                return b
        return self.backends[0] if self.backends else None

    def close(self) -> None:
        for t in self.transports:
            try:
                closer = getattr(t, "close", None)
                if closer:
                    closer()
            except Exception:
                pass

    # ------------------------------------------------------------------ routing
    def models_for(self, route: str, quality: str = "standard") -> list[str]:
        out: list[str] = []
        for backend in self.backends:
            if route == "long":
                models = list(backend.long_model_ids)
                other = list(backend.small_model_ids)
            else:
                models = list(backend.small_model_ids)
                if quality == "high" and backend.high_quality_model and backend.high_quality_model in models:
                    models.remove(backend.high_quality_model)
                    models.insert(0, backend.high_quality_model)
                other = list(backend.long_model_ids)
            if self.s.allow_cross_pool_fallback:
                models = models + [m for m in other if m not in models]
            out.extend(models)
        return out

    def estimate(self, task: LLMTask) -> int:
        """Size of the actual serialized request (system + prompt + schema), not of the library."""
        schema = json.dumps(task.schema.model_json_schema()) if task.schema else ""
        return estimate_tokens(task.system) + estimate_tokens(task.prompt) + estimate_tokens(schema)

    def route_for(self, estimated_tokens: int, hint: str = "auto") -> str:
        if hint in ("long", "small") and not (hint == "small" and estimated_tokens > self.s.route_threshold_tokens):
            return hint
        return "long" if estimated_tokens > self.s.route_threshold_tokens else "small"

    # ------------------------------------------------------------------ waiting
    def _wait(self, seconds: float) -> None:
        """Sleep in short slices so a cancel request is noticed during long backoffs."""
        remaining = seconds
        while remaining > 0:
            if self.abort_check and self.abort_check():
                raise RunAborted("cancel requested during wait")
            step = min(1.0, remaining)
            self._sleep(step)
            remaining -= step

    def _sem(self, key: ApiKey) -> threading.BoundedSemaphore:
        sem = self._sems.get(key.alias)
        if sem is None:
            with self._sem_lock:
                sem = self._sems.get(key.alias)
                if sem is None:
                    sem = threading.BoundedSemaphore(self.s.per_key_concurrency)
                    self._sems[key.alias] = sem
        return sem

    # ------------------------------------------------------------------ main entry
    def run(self, task: LLMTask) -> LLMResult:
        est = self.estimate(task)
        route = self.route_for(est, task.route_hint)
        models = self.models_for(route, task.quality)
        # Context guard BEFORE any dispatch: an oversized payload is never sent (or retried).
        fitting: list[tuple["LLMBackend", str, int]] = []
        for model in models:
            backend = self.backend_for(model)
            if backend is None:
                continue
            info = self.registry.get(model)
            max_out = self._max_output(task, route, info)
            if est + max_out <= info.input_token_limit * self.s.context_safety_margin:
                fitting.append((backend, model, max_out))
        if not fitting:
            raise ContextOverflow(f"request of ~{est} tokens exceeds the safe context of every candidate model")

        tried: list[dict[str, Any]] = []
        last_error = "no usable API key configured"
        for backend in self.backends:
            backend_fitting = [(m, mo) for (b, m, mo) in fitting if b is backend]
            if not backend_fitting:
                continue
            if not backend.pool.usable():
                continue
            for key in backend.pool.usable():
                for model, max_out in backend_fitting:
                    if model in self.unavailable_models:
                        tried.append({"key": key.alias, "model": model, "skipped": self.unavailable_models[model]})
                        last_error = f"{model}: {self.unavailable_models[model]}"
                        continue
                    remaining = backend.pool.cooling(key, scope=model)
                    if remaining > 0:
                        tried.append({"key": key.alias, "model": model, "skipped": f"project cooldown {remaining:.0f}s"})
                        last_error = f"{model} cooling down for project group {key.group}"
                        continue
                    entry: dict[str, Any] = {"key": key.alias, "model": model, "attempts": 0, "error": ""}
                    tried.append(entry)
                    try:
                        return self._run_pair(task, key, model, est, route, max_out, entry, backend)
                    except LLMError as exc:
                        entry["error"] = f"{exc.kind}:{exc.status_code or ''}"
                        last_error = str(exc)
                        if exc.kind == "context_overflow":
                            raise ContextOverflow(str(exc)) from None
                        if exc.kind in ("bad_request", "blocked", "capability_json", "capability_system"):
                            raise LLMPermanentError(str(exc)) from None
                        if exc.kind == "auth":
                            backend.pool.mark_invalid(key, "invalid or revoked API key")
                            self._event("llm_key_invalid", "warning", task, key=key.alias)
                            break  # this credential is dead: go to the next key
                        if exc.kind == "not_found":
                            self.unavailable_models[model] = "model not found (404)"
                            self._event("llm_model_unavailable", "warning", task, model=model)
                        elif exc.kind == "rate_limit":
                            seconds = max(exc.retry_after or 0.0, self.s.quota_cooldown_s)
                            backend.pool.cooldown(key, seconds, f"429 quota/rate limit on {model}", scope=model)
                            self._event("llm_project_cooldown", "warning", task, key=key.alias, model=model,
                                        project_group=key.group, cooldown_s=round(seconds, 1))
                        # permission / server / timeout / network / invalid output: next model, then next key
        raise ProviderExhausted(tried, last_error)

    def _max_output(self, task: LLMTask, route: str, info: ModelInfo) -> int:
        cap = self.s.long_max_output_tokens if route == "long" else self.s.small_max_output_tokens
        value = min(task.max_output_tokens or cap, cap)
        return min(value, info.output_token_limit) if info.output_token_limit else value

    # ------------------------------------------------------------------ one key/model pair
    def _run_pair(self, task: LLMTask, key: ApiKey, model: str, est: int, route: str, max_out: int,
                  entry: dict[str, Any], backend: Optional["LLMBackend"] = None) -> LLMResult:
        transport = backend.transport if backend else (self.transport)
        state: dict[str, Any] = {"attempt": 0, "soft": 0, "call_id": "", "transport": transport}

        def should_retry(exc: BaseException) -> bool:
            if not isinstance(exc, LLMError) or not exc.retryable:
                return False
            if exc.kind in ("invalid_output", "empty_output"):
                state["soft"] += 1
                return state["soft"] <= self.s.schema_retries
            if exc.kind == "rate_limit" and (exc.retry_after or 0) > self.s.max_retry_after_s:
                return False  # waiting that long is a quota problem: cool the project down instead
            return True

        def wait(retry_state: Any) -> float:
            exc = retry_state.outcome.exception()
            if exc.kind in ("invalid_output", "empty_output"):
                return min(1.0, self.s.backoff_base_s)
            return compute_backoff(retry_state.attempt_number - 1, self.s, exc.retry_after, self.rng)

        def before_sleep(retry_state: Any) -> None:
            delay = float(retry_state.next_action.sleep)
            self.planned_waits.append(delay)
            self.ledger.set_backoff(state["call_id"], round(delay, 2))
            exc = retry_state.outcome.exception()
            self._event("llm_retry", "warning", task, model=model, key=key.alias,
                        attempt=retry_state.attempt_number, backoff_s=round(delay, 2), error=exc.kind,
                        http_status=exc.status_code)

        for _ in range(3):  # at most two capability downgrades, then the real attempt loop
            info = self.registry.get(model)
            retryer = Retrying(stop=stop_after_attempt(self.s.retries + 1), wait=wait,
                               retry=retry_if_exception(should_retry), sleep=self._wait,
                               before_sleep=before_sleep, reraise=True)
            try:
                return retryer(self._once, task, key, model, info, est, route, max_out, state, entry, transport)
            except LLMError as exc:
                if exc.kind == "capability_json" and info.json_mode == "native":
                    self.registry.update(model, json_mode="prompt")
                    continue
                if exc.kind == "capability_system" and info.system_instruction:
                    self.registry.update(model, system_instruction=False)
                    continue
                raise
        raise LLMError("bad_request", "capability negotiation failed")

    def _once(self, task: LLMTask, key: ApiKey, model: str, info: ModelInfo, est: int, route: str,
              max_out: int, state: dict[str, Any], entry: dict[str, Any], transport: LLMTransport = None) -> LLMResult:
        state["attempt"] += 1
        entry["attempts"] = state["attempt"]
        call_id = state["call_id"] = uuid.uuid4().hex
        schema = task.schema.model_json_schema() if task.schema else None
        prompt = task.prompt
        if schema and info.json_mode != "native":
            prompt += json_instruction(schema)
        if schema and state.get("soft", 0) > 0 and state.get("last_error"):
            prompt += ("\n\nYour previous response failed validation: " + state["last_error"][:300] +
                       "\nReturn ONLY the corrected JSON object that conforms to the schema above.")
        thinking = self.s.gemma_thinking_level if info.family == "gemma" and self.s.gemma_thinking_level != "default" else None
        req = LLMRequest(model=model, prompt=prompt, system=task.system, want_json=schema is not None,
                         json_schema=schema, max_output_tokens=max_out,
                         temperature=self.s.temperature if task.temperature is None else task.temperature,
                         thinking_level=thinking, timeout_s=self.s.request_timeout_s,
                         task_type=task.task_type, hints=task.hints)
        row: dict[str, Any] = dict(
            call_id=call_id, run_id=task.run_id or self.ledger.run_id, node=task.node, task_type=task.task_type,
            batch_id=task.batch_id, item_id=task.item_id, route=route, model=model, key_alias=key.alias,
            project_group=key.group, attempt=state["attempt"], estimated_input_tokens=est)
        self._pacer.wait(key.group)
        with self._sem(key):
            row["started_at"] = utcnow()
            t0 = time.perf_counter()
            error: Optional[LLMError] = None
            resp: Optional[LLMResponse] = None
            parsed: Optional[BaseModel] = None
            try:
                resp = (transport or self.transport).generate(req, key.secret, info)
                if task.schema is not None:
                    try:
                        parsed = parse_json_output(resp.text, task.schema)
                    except (ValidationError, ValueError) as exc:
                        state["last_error"] = str(exc)[:300]
                        error = LLMError("invalid_output", f"response failed {task.schema.__name__} validation: "
                                                           f"{str(exc)[:160]}")
            except LLMError as exc:
                error = exc
            except Exception as exc:  # anything unexpected from a transport is treated as transient
                error = LLMError("network", f"{type(exc).__name__}: {exc}")
            duration_ms = int((time.perf_counter() - t0) * 1000)

        usage = resp.usage if resp is not None else getattr(error, "usage", None) or Usage()
        if usage.source != "actual":  # provider returned no usage: fall back to a flagged estimate
            out_est = estimate_tokens(resp.text) if resp is not None else 0
            usage = Usage(est, out_est, 0, est + out_est, "estimated")
        row.update(ended_at=utcnow(), duration_ms=duration_ms, prompt_tokens=usage.prompt_tokens,
                   output_tokens=usage.output_tokens, thinking_tokens=usage.thinking_tokens,
                   total_tokens=usage.total_tokens, token_source=usage.source)
        if error is not None:
            row.update(status="invalid_output" if error.kind in ("invalid_output", "empty_output") else "failed",
                       error_class=error.kind, http_status=error.status_code, retryable=error.retryable)
            self.ledger.record(**row)
            _pool = (self.backend_for(model).pool if self.backend_for(model) else self.pool)
            _pool.record_error(key, f"{error.kind} {error.status_code or ''}".strip())
            self._event("llm_call", "warning", task, call_id=call_id, model=model, key=key.alias,
                        project_group=key.group, attempt=state["attempt"], status=row["status"],
                        error=error.kind, http_status=error.status_code, duration_ms=duration_ms, route=route)
            raise error
        row.update(status="success", error_class="", http_status=200, retryable=False)
        self.ledger.record(**row)
        _pool = (self.backend_for(model).pool if self.backend_for(model) else self.pool)
        _pool.record_success(key)
        self.last_model = model
        self._event("llm_call", "info", task, call_id=call_id, model=model, key=key.alias,
                    project_group=key.group, attempt=state["attempt"], status="success", duration_ms=duration_ms,
                    route=route, prompt_tokens=usage.prompt_tokens, output_tokens=usage.output_tokens,
                    thinking_tokens=usage.thinking_tokens, token_source=usage.source)
        assert resp is not None
        return LLMResult(text=resp.text, parsed=parsed, model=model, key_alias=key.alias, route=route,
                         usage=usage, attempts=state["attempt"], estimated_input_tokens=est)

    def _event(self, name: str, level: str, task: LLMTask, **data: Any) -> None:
        if self.events is None:
            return
        duration = data.pop("duration_ms", None)
        status = data.pop("status", "")
        self.events.emit(name, level=level, node=task.node, batch_id=task.batch_id, status=status,
                         duration_ms=duration, task_type=task.task_type, item_id=task.item_id, **data)
