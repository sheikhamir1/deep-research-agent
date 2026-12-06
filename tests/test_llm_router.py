"""Model routing, retry schedule, key/model failover, project cooldowns, token ledger."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from conftest import err, make_router
from deep_research.llm.backoff import compute_backoff, schedule
from deep_research.llm.router import (ContextOverflow, LLMPermanentError, LLMTask, ProviderExhausted, RunAborted)
from deep_research.llm.transport import LLMResponse, Usage, classify_api_error
from deep_research.schemas.settings import LLMSettings

G35, G31 = "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"
GEMMA26, GEMMA31 = "gemma-4-26b-a4b-it", "gemma-4-31b-it"
# The only LLM provider in this build is NVIDIA. Tests reference the provider + a model
# constant (change the model here if the provider's model id changes); the provider/URL/
# request shape stay the same. When multiple providers are added later, these tests are
# updated to the multi-provider architecture.
NVIDIA_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
NVIDIA_MODEL_ALT = "nvidia/nemotron-3-nano-12b-v2"  # distinct NVIDIA-provider id for failover-order tests
BIG = "research evidence passage " * 4000  # ~12k tokens -> long-context route


class Answer(BaseModel):
    value: int


# ------------------------------------------------------------------ routing
def test_model_ids_are_exact_defaults():
    s = LLMSettings()
    assert s.long_models == [NVIDIA_MODEL]
    assert s.small_models == [NVIDIA_MODEL]
    assert s.high_quality_small_model == NVIDIA_MODEL
    assert s.fallback_enabled is False  # NVIDIA-only build; Google is never called
    assert s.route_threshold_tokens == 10_000


def test_large_prompt_routes_to_gemini_small_to_gemma():
    router, transport, _ = make_router(lambda *a: "ok")
    big = router.run(LLMTask("synthesis", BIG))
    small = router.run(LLMTask("classification", "Classify this short text."))
    assert router.estimate(LLMTask("x", BIG)) > 10_000
    assert big.route == "long" and small.route == "small"
    assert big.model.startswith("nvidia/") and small.model.startswith("nvidia/")
    assert [m for _, m in transport.calls] == [big.model, small.model]


def test_routing_is_configurable_and_quality_prefers_31b():
    router, _, _ = make_router(lambda *a: "ok", route_threshold_tokens=1_000, small_models=["my-small"],
                               long_models=["my-long"])
    assert router.run(LLMTask("x", "word " * 1500)).model == "my-long"
    assert router.run(LLMTask("x", "tiny")).model == "my-small"
    router2, _, _ = make_router(lambda *a: "ok", small_models=[NVIDIA_MODEL, NVIDIA_MODEL_ALT],
                                high_quality_small_model=NVIDIA_MODEL_ALT)
    assert router2.run(LLMTask("x", "tiny", quality="high")).model == NVIDIA_MODEL_ALT
    # a task that genuinely needs broad context can force the long pool
    assert router2.run(LLMTask("x", "tiny", route_hint="long")).model == NVIDIA_MODEL


# ------------------------------------------------------------------ backoff
def test_default_backoff_schedule_is_exponential_5_10_20_40_60():
    assert schedule(LLMSettings()) == [5, 10, 20, 40, 60]
    assert schedule(LLMSettings(retries=6)) == [5, 10, 20, 40, 60, 60]
    assert schedule(LLMSettings(backoff_strategy="linear")) == [5, 10, 15, 20, 25]


def test_jitter_stays_under_cap_and_retry_after_is_respected():
    s = LLMSettings(jitter_ratio=0.5)
    assert all(compute_backoff(4, s) <= 60 for _ in range(200))
    assert compute_backoff(0, LLMSettings(jitter_ratio=0), retry_after=33.0) == 33.0


def test_transient_429_retries_follow_schedule_then_succeed():
    def script(req, key, n):
        if n <= 5:
            raise err("rate_limit", 429)
        return "done"

    router, transport, clock = make_router(script)
    result = router.run(LLMTask("check", "short"))
    assert result.text == "done" and result.attempts == 6
    assert router.planned_waits == [5, 10, 20, 40, 60]
    assert sum(clock.slept) == pytest.approx(135)
    rows = router.ledger.rows
    assert [r["status"] for r in rows] == ["failed"] * 5 + ["success"]  # retries are not successes
    assert [r["attempt"] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert [r["backoff_s"] for r in rows] == [5, 10, 20, 40, 60, 0.0]


def test_retry_after_header_overrides_shorter_backoff():
    def script(req, key, n):
        if n == 1:
            raise err("server", 503, retry_after=17)
        return "ok"

    router, _, _ = make_router(script)
    router.run(LLMTask("x", "short"))
    assert router.planned_waits == [17]


# ------------------------------------------------------------------ failover order
def test_long_context_failover_order_key_then_model_then_next_key():
    def script(req, key, n):
        raise err("server", 500)

    router, transport, _ = make_router(script, keys=[("KEY-A", "proj-a"), ("KEY-B", "proj-b")], retries=1,
                                       long_models=[NVIDIA_MODEL, NVIDIA_MODEL_ALT], long_max_output_tokens=8192)
    with pytest.raises(ProviderExhausted) as exc:
        router.run(LLMTask("synthesis", BIG))
    # key A: primary model (2 attempts) -> second model (2 attempts); only then key B
    assert transport.calls == ([("KEY-A", NVIDIA_MODEL)] * 2 + [("KEY-A", NVIDIA_MODEL_ALT)] * 2 +
                               [("KEY-B", NVIDIA_MODEL)] * 2 + [("KEY-B", NVIDIA_MODEL_ALT)] * 2)
    tried = exc.value.tried
    assert [(t["key"], t["model"], t["attempts"]) for t in tried] == [
        ("nvidia_key_01", NVIDIA_MODEL, 2), ("nvidia_key_01", NVIDIA_MODEL_ALT, 2),
        ("nvidia_key_02", NVIDIA_MODEL, 2), ("nvidia_key_02", NVIDIA_MODEL_ALT, 2)]


def test_default_budget_is_six_attempts_per_pair_no_retry_storm():
    router, transport, _ = make_router(lambda *a: (_ for _ in ()).throw(err("server", 502)),
                                       long_models=[NVIDIA_MODEL], small_models=[NVIDIA_MODEL])
    with pytest.raises(ProviderExhausted):
        router.run(LLMTask("x", "short"))
    assert len(transport.calls) == 6  # 1 NVIDIA model x (1 + 5 retries), one key
    assert len(router.ledger.rows) == 6


def test_shared_project_quota_cools_down_whole_group_not_evaded_by_second_key():
    def script(req, key, n):
        if req.model == NVIDIA_MODEL:
            raise err("rate_limit", 429)
        return "ok"

    # KEY-A and KEY-A2 share a project group; KEY-B is independent.
    router, transport, _ = make_router(script, keys=[("KEY-A", "proj-a"), ("KEY-A2", "proj-a"), ("KEY-B", "proj-b")],
                                       retries=1, small_models=[NVIDIA_MODEL, NVIDIA_MODEL_ALT])
    assert router.run(LLMTask("x", "short")).model == NVIDIA_MODEL_ALT
    transport.calls.clear()
    a, a2, b = router.pool.keys
    assert router.pool.cooling(a, NVIDIA_MODEL) > 0 and router.pool.cooling(a2, NVIDIA_MODEL) > 0
    assert router.pool.cooling(b, NVIDIA_MODEL) == 0
    # While the project cools down, neither key of that project touches the limited model.
    router.run(LLMTask("x", "short"))
    assert ("KEY-A", NVIDIA_MODEL) not in transport.calls and ("KEY-A2", NVIDIA_MODEL) not in transport.calls


def test_cooldown_expires(monkeypatch):
    def script(req, key, n):
        if n <= 2:
            raise err("rate_limit", 429)
        return "ok"

    router, transport, clock = make_router(script, retries=1, quota_cooldown_s=60,
                                           small_models=[NVIDIA_MODEL, NVIDIA_MODEL_ALT])
    router.run(LLMTask("x", "short"))
    key = router.pool.keys[0]
    assert router.pool.cooling(key, NVIDIA_MODEL) > 0
    clock.now += 61
    assert router.pool.cooling(key, NVIDIA_MODEL) == 0


def test_daily_quota_exhaustion_skips_retries():
    e = classify_api_error(429, "RESOURCE_EXHAUSTED", "quota", {"error": {"details": [
        {"@type": "QuotaFailure", "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}})
    assert e.quota_exhausted and not e.retryable

    def script(req, key, n):
        if req.model == NVIDIA_MODEL:
            raise e
        return "ok"

    router, transport, _ = make_router(script, small_models=[NVIDIA_MODEL, NVIDIA_MODEL_ALT],
                                       long_models=[NVIDIA_MODEL, NVIDIA_MODEL_ALT])
    assert router.run(LLMTask("x", "short")).model == NVIDIA_MODEL_ALT
    assert transport.calls == [("KEY-A-secret", NVIDIA_MODEL), ("KEY-A-secret", NVIDIA_MODEL_ALT)] and router.planned_waits == []


def test_invalid_key_401_is_not_retried_and_rotates_to_next_key():
    def script(req, key, n):
        if key == "KEY-A":
            raise err("auth", 401)
        return "ok"

    router, transport, _ = make_router(script, keys=[("KEY-A", "a"), ("KEY-B", "b")],
                                       small_models=[NVIDIA_MODEL, NVIDIA_MODEL_ALT])
    result = router.run(LLMTask("x", "short"))
    assert transport.calls == [("KEY-A", NVIDIA_MODEL), ("KEY-B", NVIDIA_MODEL)]  # one attempt, no second model on a dead key
    assert result.key_alias == "nvidia_key_02"
    assert router.pool.keys[0].status == "invalid" and router.planned_waits == []


def test_malformed_request_400_stops_immediately():
    router, transport, _ = make_router(lambda *a: (_ for _ in ()).throw(err("bad_request", 400)),
                                       keys=[("KEY-A", "a"), ("KEY-B", "b")])
    with pytest.raises(LLMPermanentError):
        router.run(LLMTask("x", "short"))
    assert len(transport.calls) == 1 and router.planned_waits == []


def test_unsupported_model_404_falls_through_to_next_model_once():
    def script(req, key, n):
        if req.model == NVIDIA_MODEL:
            raise err("not_found", 404)
        return "ok"

    router, transport, _ = make_router(script, small_models=[NVIDIA_MODEL, NVIDIA_MODEL_ALT],
                                       long_models=[NVIDIA_MODEL, NVIDIA_MODEL_ALT])
    assert router.run(LLMTask("x", "short")).model == NVIDIA_MODEL_ALT
    router.run(LLMTask("x", "short"))
    assert [m for _, m in transport.calls] == [NVIDIA_MODEL, NVIDIA_MODEL_ALT, NVIDIA_MODEL_ALT]  # 404 model is not asked again


def test_context_overflow_is_never_retried():
    router, transport, _ = make_router(lambda *a: (_ for _ in ()).throw(err("context_overflow", 400)))
    with pytest.raises(ContextOverflow):
        router.run(LLMTask("x", "short"))
    assert len(transport.calls) == 1
    # Pre-dispatch guard: a request larger than the safe window is rejected without any call.
    router2, transport2, _ = make_router(lambda *a: "ok", long_models=["tiny-model"], small_models=["tiny-model"])
    with pytest.raises(ContextOverflow):
        router2.run(LLMTask("x", "word " * 40_000))
    assert transport2.calls == []


def test_classify_google_errors():
    assert classify_api_error(400, "INVALID_ARGUMENT", "The input token count exceeds the maximum").kind == "context_overflow"
    assert classify_api_error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.").kind == "auth"
    assert classify_api_error(403, "PERMISSION_DENIED", "denied").kind == "permission"
    assert classify_api_error(503, "UNAVAILABLE", "overloaded").retryable
    e = classify_api_error(429, "RESOURCE_EXHAUSTED", "Please retry in 34.5s", {"error": {"details": [{"retryDelay": "34s"}]}})
    assert e.kind == "rate_limit" and e.retry_after == 34.0 and e.retryable
    assert not classify_api_error(400, "INVALID_ARGUMENT", "bad schema").retryable


# ------------------------------------------------------------------ structured output + ledger
def test_structured_output_validated_and_invalid_json_retried_boundedly():
    outputs = iter(["not json", '```json\n{"value": 42}\n```'])
    router, transport, _ = make_router(lambda *a: next(outputs))
    result = router.run(LLMTask("x", "short", schema=Answer))
    assert result.parsed == Answer(value=42)
    assert [r["status"] for r in router.ledger.rows] == ["invalid_output", "success"]

    router2, transport2, _ = make_router(lambda *a: "still not json", schema_retries=2,
                                         long_models=[NVIDIA_MODEL], small_models=[NVIDIA_MODEL])
    with pytest.raises(ProviderExhausted):
        router2.run(LLMTask("x", "short", schema=Answer))
    assert len(transport2.calls) == 3  # (1 + 2 schema retries) x 1 NVIDIA model - bounded


def test_ledger_flags_actual_vs_estimated_tokens_and_counts_thinking():
    def script(req, key, n):
        if n == 1:
            raise err("server", 500)                      # no usage returned -> estimated
        if n == 2:
            return LLMResponse("x", Usage(source="estimated"))  # provider gave no usage metadata
        return LLMResponse("y", Usage(100, 40, 15, 155, "actual"))

    router, _, _ = make_router(script)
    router.run(LLMTask("x", "short prompt"))
    router.run(LLMTask("x", "short prompt"))
    failed, estimated, actual = router.ledger.rows
    assert failed["status"] == "failed" and failed["token_source"] == "estimated" and failed["prompt_tokens"] > 0
    assert estimated["status"] == "success" and estimated["token_source"] == "estimated"
    assert (actual["prompt_tokens"], actual["output_tokens"], actual["thinking_tokens"], actual["total_tokens"],
            actual["token_source"]) == (100, 40, 15, 155, "actual")
    assert all(r["key_alias"] == "nvidia_key_01" and "KEY-A" not in str(r.values()) for r in router.ledger.rows)


def test_cancel_during_backoff_aborts():
    router, _, _ = make_router(lambda *a: (_ for _ in ()).throw(err("server", 500)))
    router.abort_check = lambda: True
    with pytest.raises(RunAborted):
        router.run(LLMTask("x", "short"))
