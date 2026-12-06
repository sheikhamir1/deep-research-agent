"""Application settings and per-run configuration (Pydantic v2).

Defaults here mirror ``config/default_settings.yaml``; the YAML file overrides them
and values saved from Streamlit override both. No secret ever lives in these models.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

EMBEDDING_MODEL_TAG = "qwen3-embedding:0.6b"  # the only permitted embedding model
TAVILY_MAX_RESULTS = 20  # documented endpoint maximum (0-20)
GOOGLE_CSE_MAX_RESULTS = 10  # Custom Search JSON API returns at most 10 per request

# Words per page for each page format, measured on the built-in PDF export (9.4pt serif, chapters
# starting on a new page). Planning uses the same numbers, so the page target matches the PDF.
PAGE_FORMATS: dict[str, int] = {"A5": 300, "B5": 430, "A4": 600, "Letter": 560}


class LLMSettings(BaseModel):
    long_models: list[str] = ["nvidia/nemotron-3.5-lightning-30b-a3b"]
    small_models: list[str] = ["nvidia/nemotron-3.5-lightning-30b-a3b"]
    high_quality_small_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    # Fallback pool. Google is never used in this build; kept for schema compatibility with
    # older saved settings. Multi-provider support is planned for a future version.
    fallback_long_models: list[str] = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    fallback_small_models: list[str] = ["gemma-4-26b-a4b-it", "gemma-4-31b-it"]
    fallback_enabled: bool = False
    route_threshold_tokens: int = Field(10_000, ge=1_000, le=200_000)
    retries: int = Field(5, ge=0, le=6, description="Retries after the initial request")
    backoff_strategy: Literal["exponential", "linear"] = "exponential"
    backoff_base_s: float = Field(5.0, ge=0.0, le=120.0)
    backoff_cap_s: float = Field(60.0, ge=0.0, le=600.0)
    linear_step_s: float = Field(5.0, ge=0.0, le=120.0)
    jitter_ratio: float = Field(0.1, ge=0.0, le=0.5)
    max_retry_after_s: float = Field(120.0, ge=1.0, le=3600.0)
    quota_cooldown_s: float = Field(60.0, ge=1.0, le=86_400.0)
    per_key_concurrency: int = Field(1, ge=1, le=4)
    requests_per_minute_per_key: float = Field(12.0, ge=0.0, le=600.0)
    request_timeout_s: float = Field(180.0, ge=10.0, le=900.0)
    temperature: float = Field(0.3, ge=0.0, le=2.0)
    small_max_output_tokens: int = Field(8_192, ge=256, le=65_536)
    long_max_output_tokens: int = Field(16_384, ge=256, le=65_536)
    context_safety_margin: float = Field(0.8, ge=0.1, le=0.95)
    gemma_thinking_level: Literal["default", "minimal", "high"] = "default"
    allow_cross_pool_fallback: bool = False
    schema_retries: int = Field(2, ge=0, le=5)

    @field_validator("long_models", "small_models")
    @classmethod
    def _non_empty(cls, v: list[str]) -> list[str]:
        v = [m.strip() for m in v if m and m.strip()]
        if not v:
            raise ValueError("at least one model ID is required")
        return v

    @field_validator("fallback_long_models", "fallback_small_models")
    @classmethod
    def _strip_fallback(cls, v: list[str]) -> list[str]:
        return [m.strip() for m in v if m and m.strip()]


class SearchSettings(BaseModel):
    provider_priority: list[str] = ["tavily", "google_cse", "gemini_grounding"]
    enabled: dict[str, bool] = {"tavily": True, "google_cse": False, "gemini_grounding": False}
    max_results: int = Field(20, ge=1, le=100)
    depth: Literal["advanced", "basic"] = "advanced"
    time_range: Optional[Literal["day", "week", "month", "year"]] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    include_domains: list[str] = []
    exclude_domains: list[str] = []
    country: Optional[str] = None
    include_raw_content: bool = True
    google_cse_cx: str = ""
    transient_retries: int = Field(2, ge=0, le=5)
    key_cooldown_s: float = Field(60.0, ge=1.0, le=86_400.0)
    request_timeout_s: float = Field(60.0, ge=5.0, le=300.0)
    # Gemini Search grounding is a paid-tier capability; it is never used unless this is set.
    allow_paid_grounding: bool = False
    grounding_model: str = "gemini-3.5-flash-lite"

    @field_validator("max_results")
    @classmethod
    def _clamp(cls, v: int) -> int:
        return max(1, min(int(v), TAVILY_MAX_RESULTS))


class RetrievalSettings(BaseModel):
    semantic_enabled: bool = False
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = EMBEDDING_MODEL_TAG
    # Must be switched on explicitly before a different embedding tag is accepted.
    allow_embedding_model_override: bool = False
    embed_batch_size: int = Field(16, ge=1, le=128)
    top_k: int = Field(10, ge=1, le=40)
    evidence_token_budget: int = Field(9_000, ge=500, le=200_000)

    @model_validator(mode="after")
    def _only_permitted_model(self) -> "RetrievalSettings":
        if not self.allow_embedding_model_override:
            self.embedding_model = EMBEDDING_MODEL_TAG
        return self


class PerformanceSettings(BaseModel):
    ram_budget_mb: int = Field(2_048, ge=256, le=262_144)
    ram_pause_ratio: float = Field(0.85, ge=0.3, le=1.0)
    search_batch_size: int = Field(5, ge=1, le=10)
    extraction_batch_size: int = Field(4, ge=1, le=10)
    extraction_concurrency: int = Field(2, ge=1, le=4)
    quality_batch_size: int = Field(5, ge=1, le=10)
    claims_batch_size: int = Field(3, ge=1, le=10)
    write_batch_sections: int = Field(1, ge=1, le=4)
    chunk_tokens: int = Field(1_000, ge=200, le=4_000)
    chunk_overlap_tokens: int = Field(100, ge=0, le=500)
    fetch_max_bytes: int = Field(3_000_000, ge=100_000, le=50_000_000)
    fetch_timeout_s: float = Field(25.0, ge=3.0, le=120.0)
    max_concurrent_runs: int = Field(1, ge=1, le=4)
    min_free_disk_mb: int = Field(500, ge=50, le=1_000_000)


class ResearchSettings(BaseModel):
    max_subtopics: int = Field(10, ge=3, le=20)
    queries_per_subtopic: int = Field(3, ge=1, le=8)
    max_gap_iterations: int = Field(2, ge=0, le=5)
    min_sources: int = Field(40, ge=3, le=500)
    max_sources: int = Field(80, ge=5, le=1_000)
    max_search_calls: int = Field(60, ge=1, le=1_000)
    max_sources_per_domain: int = Field(6, ge=1, le=100)
    min_quality_score: float = Field(0.3, ge=0.0, le=1.0)
    min_new_sources_per_iteration: int = Field(3, ge=0, le=100)
    claims_per_source: int = Field(6, ge=1, le=20)
    source_excerpt_tokens: int = Field(3_000, ge=300, le=100_000)
    max_revision_rounds: int = Field(1, ge=0, le=3)
    max_retry_rounds: int = Field(1, ge=0, le=3)
    max_quote_words: int = Field(40, ge=5, le=100)


class AppSettings(BaseModel):
    llm: LLMSettings = LLMSettings()
    search: SearchSettings = SearchSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    performance: PerformanceSettings = PerformanceSettings()
    research: ResearchSettings = ResearchSettings()
    pdf_export: bool = True


DepthProfile = Literal["deep", "fast"]


class RunConfig(BaseModel):
    """Everything one research run needs. Snapshotted to ``run_config.json``."""

    topic: str = Field(min_length=3, max_length=4_000)
    objective: str = ""
    audience: str = "Educated general reader"
    language: str = "English"
    scope_notes: str = ""
    date_range: str = ""
    region: str = ""
    exclusions: str = ""
    point_of_view: str = "Neutral, balanced"
    orientation: Literal["academic", "practical", "balanced"] = "balanced"
    depth: DepthProfile = "deep"
    target_pages: int = Field(60, ge=50, le=80)
    page_format: str = "A5"
    words_per_page: int = Field(300, ge=150, le=800)
    # Optional explicit word budget. When None it is target_pages * words_per_page.
    target_words: Optional[int] = Field(None, ge=1_000, le=80_000)
    chapter_count: Optional[int] = Field(None, ge=3, le=24)
    section_words: int = Field(1_100, ge=300, le=1_500)
    mode: Literal["live", "mock"] = "live"
    mock_delay_s: float = Field(0.0, ge=0.0, le=5.0)
    # Mock mode only: inject a few deterministic transient failures to demonstrate retry/backoff.
    mock_faults: bool = False
    pdf_export: bool = True
    settings: AppSettings = AppSettings()

    @field_validator("topic")
    @classmethod
    def _strip(cls, v: str) -> str:
        return " ".join(v.split())

    @field_validator("page_format")
    @classmethod
    def _fmt(cls, v: str) -> str:
        return v if v in PAGE_FORMATS else "A5"

    @property
    def total_words(self) -> int:
        return int(self.target_words or self.target_pages * self.words_per_page)

    @property
    def chapters(self) -> int:
        if self.chapter_count:
            return self.chapter_count
        # Roughly one chapter per ~1,800 words, within sensible bounds.
        return max(3, min(14, round(self.total_words / 1_800)))

    def apply_depth_profile(self) -> list[str]:
        """Apply the reduced-coverage 'fast' profile. Returns human-readable notes."""
        notes: list[str] = []
        if self.depth == "fast":
            s, r = self.settings.search, self.settings.research
            s.depth = "basic"
            r.queries_per_subtopic = min(r.queries_per_subtopic, 2)
            r.max_gap_iterations = min(r.max_gap_iterations, 1)
            r.max_sources = min(r.max_sources, 40)
            r.min_sources = min(r.min_sources, 20)
            notes.append(
                "Fast profile selected: basic search depth, fewer queries and sources. "
                "This is REDUCED COVERAGE compared with the deep-research profile."
            )
        return notes
