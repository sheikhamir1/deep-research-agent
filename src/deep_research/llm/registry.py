"""Model registry: exact API IDs, documented limits and capability flags."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional

from deep_research.storage.settings_store import load_model_registry


@dataclass(frozen=True)
class ModelInfo:
    id: str
    family: str = "unknown"
    pool: str = ""
    display_name: str = ""
    input_token_limit: int = 32_000
    output_token_limit: Optional[int] = None
    system_instruction: bool = True
    json_mode: str = "prompt"  # "native" | "prompt"
    thinking_level: bool = False
    known: bool = True


class ModelRegistry:
    def __init__(self, raw: Optional[dict[str, Any]] = None) -> None:
        raw = raw if raw is not None else load_model_registry()
        self._defaults = raw.get("unknown_model_defaults", {}) or {}
        self.verified_on = raw.get("verified_on", "")
        self._models: dict[str, ModelInfo] = {}
        for model_id, spec in (raw.get("models") or {}).items():
            self._models[model_id] = self._build(model_id, spec, known=True)

    @staticmethod
    def _build(model_id: str, spec: dict[str, Any], known: bool) -> ModelInfo:
        fields = {k: spec[k] for k in ("family", "pool", "display_name", "input_token_limit", "output_token_limit",
                                       "system_instruction", "json_mode", "thinking_level") if spec.get(k) is not None}
        return ModelInfo(id=model_id, known=known, **fields)

    def get(self, model_id: str) -> ModelInfo:
        if model_id not in self._models:
            self._models[model_id] = self._build(model_id, self._defaults, known=False)
        return self._models[model_id]

    def update(self, model_id: str, **changes: Any) -> ModelInfo:
        """Apply live values (e.g. limits returned by the API at preflight, capability downgrades)."""
        info = replace(self.get(model_id), **{k: v for k, v in changes.items() if v is not None})
        self._models[model_id] = info
        return info

    def all(self) -> list[ModelInfo]:
        return list(self._models.values())
