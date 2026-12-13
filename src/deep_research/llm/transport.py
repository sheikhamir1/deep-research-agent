"""LLM transport layer: a small protocol, normalised errors, and provider adapters.

This build constructs the NVIDIA NIM adapter (``NvidiaTransport``) at runtime; the
Google GenAI adapter (``GoogleGenAITransport``, over ``google-genai``) is dormant
legacy code for planned multi-provider support. Nothing in this module is
imported/called at app start - clients are created lazily, only when a run or an
explicit "Test" click needs them.
"""

from __future__ import annotations

import json
import re
import httpx
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from deep_research.llm.registry import ModelInfo

RETRYABLE_KINDS = {"rate_limit", "server", "timeout", "network", "invalid_output", "empty_output"}


class LLMError(Exception):
    """Normalised provider error. ``kind`` drives retry/failover decisions in the router."""

    def __init__(self, kind: str, message: str = "", status_code: Optional[int] = None,
                 retry_after: Optional[float] = None, quota_exhausted: bool = False) -> None:
        super().__init__(f"{kind}: {message}"[:500])
        self.kind = kind
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after
        self.quota_exhausted = quota_exhausted

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE_KINDS and not self.quota_exhausted


@dataclass
class LLMRequest:
    model: str
    prompt: str
    system: str = ""
    want_json: bool = False
    json_schema: Optional[dict[str, Any]] = None
    max_output_tokens: int = 2048
    temperature: float = 0.3
    thinking_level: Optional[str] = None
    timeout_s: float = 180.0
    task_type: str = ""
    hints: dict[str, Any] = field(default_factory=dict)  # used by the mock transport only


@dataclass
class Usage:
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0
    source: str = "estimated"  # "actual" (provider usage metadata) | "estimated"


@dataclass
class LLMResponse:
    text: str
    usage: Usage
    finish_reason: str = ""


class LLMTransport(Protocol):
    name: str
    is_mock: bool

    def generate(self, req: LLMRequest, api_key: str, info: ModelInfo) -> LLMResponse: ...
    def model_info(self, api_key: str, model: str) -> dict[str, Any]: ...


_OVERFLOW = re.compile(r"(exceed|too (long|large|many)|maximum).{0,60}(token|context|input)|input token count", re.I)
_RETRY_IN = re.compile(r"retry in ([0-9.]+)\s*s", re.I)
_DOWNGRADE_JSON = re.compile(r"json mode|response_?mime_?type|response[_ ]schema|response_json_schema", re.I)
_DOWNGRADE_SYS = re.compile(r"(system|developer) instruction", re.I)


def _retry_delay(details: Any, message: str) -> Optional[float]:
    """Google returns RetryInfo in error details ("retryDelay": "34s") and/or in the message."""
    try:
        for d in (details or {}).get("error", {}).get("details", []) or []:
            delay = d.get("retryDelay") if isinstance(d, dict) else None
            if delay:
                return float(str(delay).rstrip("s"))
    except (AttributeError, ValueError):
        pass
    m = _RETRY_IN.search(message or "")
    return float(m.group(1)) if m else None


def classify_api_error(code: Optional[int], status: str, message: str, details: Any = None) -> LLMError:
    """Map an HTTP status / Google error into a normalised :class:`LLMError`."""
    message = message or status or ""
    code = int(code) if code else None
    if code == 429 or status == "RESOURCE_EXHAUSTED":
        # A per-day quota will not recover within the retry budget: skip retries, cool the project down.
        daily = "perday" in json.dumps(details, default=str).lower().replace("_", "") if details else False
        return LLMError("rate_limit", message, code or 429, _retry_delay(details, message), quota_exhausted=daily)
    if code == 400:
        if _OVERFLOW.search(message):
            return LLMError("context_overflow", message, code)
        if "api key not valid" in message.lower() or "api_key_invalid" in json.dumps(details, default=str).lower():
            return LLMError("auth", message, code)
        return LLMError("bad_request", message, code)
    if code == 401:
        return LLMError("auth", message, code)
    if code == 403:
        return LLMError("permission", message, code)
    if code == 404:
        return LLMError("not_found", message, code)
    if code in (408, 504) or status == "DEADLINE_EXCEEDED":
        return LLMError("timeout", message, code)
    if code and 500 <= code <= 599:
        return LLMError("server", message, code, _retry_delay(details, message))
    if code and 400 <= code <= 499:
        return LLMError("bad_request", message, code)
    return LLMError("server", message, code)


class GoogleGenAITransport:
    """Thin adapter over ``google.genai.Client``. One cached client per API key."""

    name = "google-genai"
    is_mock = False

    def __init__(self) -> None:
        self._clients: dict[str, Any] = {}

    def _client(self, api_key: str, timeout_s: float) -> Any:
        if api_key not in self._clients:
            from google import genai
            from google.genai import types

            # The router owns retries; make sure the SDK does not retry on its own.
            opts = types.HttpOptions(timeout=int(timeout_s * 1000), retry_options=types.HttpRetryOptions(attempts=1))
            self._clients[api_key] = genai.Client(api_key=api_key, http_options=opts)
        return self._clients[api_key]

    def close(self) -> None:
        for client in self._clients.values():
            try:
                client.close()
            except Exception:
                pass
        self._clients.clear()

    @staticmethod
    def _wrap(exc: Exception) -> LLMError:
        import httpx
        from google.genai import errors

        if isinstance(exc, errors.APIError):
            return classify_api_error(getattr(exc, "code", None), str(getattr(exc, "status", "") or ""),
                                      str(getattr(exc, "message", "") or exc), getattr(exc, "details", None))
        if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            return LLMError("timeout", str(exc) or type(exc).__name__)
        if isinstance(exc, (httpx.TransportError, ConnectionError, OSError)):
            return LLMError("network", str(exc) or type(exc).__name__)
        return LLMError("network", f"{type(exc).__name__}: {exc}")

    def generate(self, req: LLMRequest, api_key: str, info: ModelInfo) -> LLMResponse:
        from google.genai import types

        client = self._client(api_key, req.timeout_s)
        prompt = req.prompt
        cfg: dict[str, Any] = {"temperature": req.temperature, "max_output_tokens": req.max_output_tokens}
        if req.system:
            if info.system_instruction:
                cfg["system_instruction"] = req.system
            else:  # model has no system role: fold the rules into the user turn
                prompt = f"{req.system}\n\n{prompt}"
        if req.want_json and info.json_mode == "native":
            cfg["response_mime_type"] = "application/json"
            if req.json_schema:
                cfg["response_json_schema"] = req.json_schema
        if req.thinking_level and info.thinking_level:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=req.thinking_level)
        try:
            resp = client.models.generate_content(model=req.model, contents=prompt,
                                                  config=types.GenerateContentConfig(**cfg))
        except Exception as exc:  # normalise everything the SDK can raise
            err = self._wrap(exc)
            if err.kind == "bad_request":  # capability the registry got wrong -> tell the router
                if _DOWNGRADE_JSON.search(err.message) and info.json_mode == "native":
                    raise LLMError("capability_json", err.message, err.status_code) from None
                if _DOWNGRADE_SYS.search(err.message) and info.system_instruction:
                    raise LLMError("capability_system", err.message, err.status_code) from None
            raise err from None

        text = ""
        try:
            text = resp.text or ""
        except Exception:
            text = ""
        finish = ""
        try:
            finish = str(resp.candidates[0].finish_reason.name) if resp.candidates else ""
        except Exception:
            finish = ""
        um = getattr(resp, "usage_metadata", None)
        if um is not None and (um.prompt_token_count or um.total_token_count):
            prompt_t = int(um.prompt_token_count or 0)
            out_t = int(um.candidates_token_count or 0)
            think_t = int(getattr(um, "thoughts_token_count", 0) or 0)
            usage = Usage(prompt_t, out_t, think_t, int(um.total_token_count or prompt_t + out_t + think_t), "actual")
        else:
            usage = Usage(source="estimated")
        if not text.strip():
            block = ""
            try:
                block = str(resp.prompt_feedback.block_reason.name) if resp.prompt_feedback and resp.prompt_feedback.block_reason else ""
            except Exception:
                block = ""
            if block:
                err = LLMError("blocked", f"prompt blocked: {block}")
            else:
                err = LLMError("empty_output", f"empty response (finish_reason={finish or 'unknown'})")
            err.usage = usage  # type: ignore[attr-defined]  # tokens were still consumed
            raise err
        return LLMResponse(text=text, usage=usage, finish_reason=finish)

    def model_info(self, api_key: str, model: str) -> dict[str, Any]:
        """Metadata lookup used by preflight (no generation, no tokens consumed)."""
        try:
            m = self._client(api_key, 30).models.get(model=model)
        except Exception as exc:
            raise self._wrap(exc) from None
        return {"name": m.name, "display_name": m.display_name, "input_token_limit": m.input_token_limit,
                "output_token_limit": m.output_token_limit, "supported_actions": list(m.supported_actions or [])}



class NvidiaTransport:
    """Thin adapter over the NVIDIA NIM OpenAI-compatible chat completions endpoint."""

    name = "nvidia-nim"
    is_mock = False

    def __init__(self, base_url: str = "https://integrate.api.nvidia.com/v1") -> None:
        self.base_url = base_url.rstrip("/")

    def close(self) -> None:
        pass

    @staticmethod
    def _map_error(code: int, message: str, retry_after) -> "LLMError":
        low = (message or "").lower()
        if code == 429:
            daily = "per day" in low or "daily" in low or "perday" in low.replace(" ", "").replace("_", "")
            return LLMError("rate_limit", message, code, retry_after, quota_exhausted=daily)
        if code == 400:
            if "context" in low or "too many tokens" in low or "maximum" in low or "exceed" in low:
                return LLMError("context_overflow", message, code)
            if "api key" in low or "unauthorized" in low or "invalid" in low or "authentication" in low:
                return LLMError("auth", message, code)
            if "response_format" in low or "json" in low:
                return LLMError("capability_json", message, code)
            return LLMError("bad_request", message, code)
        if code == 401:
            return LLMError("auth", message, code)
        if code == 403:
            return LLMError("permission", message, code)
        if code == 404:
            return LLMError("not_found", message, code)
        if code in (408, 504):
            return LLMError("timeout", message, code)
        if code and 500 <= code <= 599:
            return LLMError("server", message, code, retry_after)
        if code and 400 <= code <= 499:
            return LLMError("bad_request", message, code)
        return LLMError("server", message, code)

    def generate(self, req, api_key, info):
        url = f"{self.base_url}/chat/completions"
        prompt = req.prompt
        if req.system and not info.system_instruction:
            prompt = f"{req.system}\n\n{prompt}"
        messages = []
        if req.system and info.system_instruction:
            messages.append({"role": "system", "content": req.system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": req.model,
            "messages": messages,
            "temperature": req.temperature,
            "max_tokens": req.max_output_tokens,
            "chat_template_kwargs": {"thinking": False},
        }
        if req.want_json:
            if req.json_schema and info.json_mode == "native":
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "schema": req.json_schema, "strict": True},
                }
            else:
                payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        try:
            with httpx.Client(timeout=req.timeout_s) as client:
                r = client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise LLMError("timeout", str(exc) or type(exc).__name__) from None
        except (httpx.TransportError, ConnectionError, OSError) as exc:
            raise LLMError("network", str(exc) or type(exc).__name__) from None
        except Exception as exc:
            raise LLMError("network", f"{type(exc).__name__}: {exc}") from None

        retry_after = None
        ra = r.headers.get("retry-after")
        if ra:
            try:
                retry_after = float(ra)
            except ValueError:
                pass

        if r.status_code != 200:
            details = None
            try:
                details = r.json()
            except Exception:
                details = None
            msg = ""
            if isinstance(details, dict):
                err = details.get("error")
                if isinstance(err, dict):
                    msg = err.get("message") or str(err)
                elif err:
                    msg = str(err)
                else:
                    msg = details.get("message") or str(details)
            if not msg:
                msg = (r.text or "")[:300]
            err = self._map_error(r.status_code, msg, retry_after)
            if err.kind == "bad_request" and "json" in (msg or "").lower() and info.json_mode == "native":
                raise LLMError("capability_json", msg, err.status_code) from None
            if err.kind == "bad_request" and "system" in (msg or "").lower() and info.system_instruction:
                raise LLMError("capability_system", msg, err.status_code) from None
            raise err from None

        try:
            data = r.json()
        except Exception as exc:
            raise LLMError("network", f"invalid JSON response: {exc}") from None

        choices = data.get("choices") or []
        if not choices:
            raise LLMError("empty_output", "no choices returned")
        message_obj = choices[0].get("message") or {}
        text = message_obj.get("content")
        if not text:
            text = message_obj.get("reasoning_content") or ""
        finish = choices[0].get("finish_reason") or ""
        usage_raw = data.get("usage") or {}
        if usage_raw:
            prompt_t = int(usage_raw.get("prompt_tokens") or 0)
            out_t = int(usage_raw.get("completion_tokens") or 0)
            total_t = int(usage_raw.get("total_tokens") or (prompt_t + out_t))
            usage = Usage(prompt_t, out_t, 0, total_t, "actual")
        else:
            usage = Usage(source="estimated")
        if not text.strip():
            raise LLMError("empty_output", f"empty response (finish_reason={finish or 'unknown'})")
        return LLMResponse(text=text, usage=usage, finish_reason=finish)

    def model_info(self, api_key, model):
        url = f"{self.base_url}/models"
        try:
            with httpx.Client(timeout=30) as client:
                r = client.get(url, headers={"Authorization": f"Bearer {api_key}"})
        except Exception as exc:
            raise LLMError("network", str(exc) or type(exc).__name__) from None
        if r.status_code != 200:
            return {"name": model, "display_name": model, "input_token_limit": 131072,
                    "output_token_limit": 8192, "supported_actions": ["generateContent"]}
        try:
            data = r.json()
        except Exception:
            return {"name": model, "display_name": model, "input_token_limit": 131072,
                    "output_token_limit": 8192, "supported_actions": ["generateContent"]}
        models = data.get("data") or data.get("models") or []
        for m in models:
            mid = m.get("id") or m.get("name") or m.get("model")
            if mid == model:
                ctx = m.get("context_length") or m.get("max_context_length") or m.get("context_window") or 131072
                out = m.get("max_tokens") or m.get("max_output_tokens") or 8192
                return {"name": mid, "display_name": mid, "input_token_limit": int(ctx),
                        "output_token_limit": int(out), "supported_actions": ["generateContent"]}
        return {"name": model, "display_name": model, "input_token_limit": 131072,
                "output_token_limit": 8192, "supported_actions": ["generateContent"]}
