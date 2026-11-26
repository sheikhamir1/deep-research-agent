"""Platform-aware paths. Nothing here hardcodes a developer home directory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_config_dir

APP_NAME = "deep-research-agent"


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def config_dir() -> Path:
    """Shipped YAML configuration (model registry, pricing snapshot, defaults)."""
    return project_root() / "config"


def user_config_path() -> Path:
    """Per-user location for things that must live OUTSIDE the data dir (e.g. the master key)."""
    override = os.environ.get("DRA_CONFIG_DIR")
    path = Path(override) if override else Path(user_config_dir(APP_NAME, appauthor=False))
    path.mkdir(parents=True, exist_ok=True)
    return path


def data_dir() -> Path:
    """Resolution order: DRA_DATA_DIR env > pointer saved from Streamlit > <project>/data."""
    env = os.environ.get("DRA_DATA_DIR")
    if env:
        path = Path(env).expanduser()
    else:
        pointer = user_config_path() / "data_dir.txt"
        saved = pointer.read_text(encoding="utf-8").strip() if pointer.exists() else ""
        path = Path(saved).expanduser() if saved else project_root() / "data"
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_data_dir_pointer(path: str) -> None:
    (user_config_path() / "data_dir.txt").write_text(str(Path(path).expanduser()), encoding="utf-8")


def app_logs_dir() -> Path:
    path = Path(os.environ.get("DRA_LOGS_DIR") or project_root() / "logs")
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class RunPaths:
    """All artifact locations for one run. Large text lives here, never in graph state."""

    root: Path

    @classmethod
    def for_run(cls, base: Path, run_id: str) -> "RunPaths":
        return cls(Path(base) / "runs" / run_id)

    def ensure(self) -> "RunPaths":
        for p in (self.root, self.sources, self.raw, self.chunks, self.chapters, self.sections,
                  self.reviews, self.exports, self.metrics, self.logs):
            p.mkdir(parents=True, exist_ok=True)
        return self

    # directories
    @property
    def sources(self) -> Path: return self.root / "sources"
    @property
    def raw(self) -> Path: return self.root / "sources" / "raw"
    @property
    def chunks(self) -> Path: return self.root / "chunks"
    @property
    def chapters(self) -> Path: return self.root / "chapters"
    @property
    def sections(self) -> Path: return self.root / "chapters" / "_sections"
    @property
    def reviews(self) -> Path: return self.root / "chapters" / "_reviews"
    @property
    def exports(self) -> Path: return self.root / "exports"
    @property
    def metrics(self) -> Path: return self.root / "metrics"
    @property
    def logs(self) -> Path: return self.root / "logs"

    # files
    @property
    def run_config(self) -> Path: return self.root / "run_config.json"
    @property
    def scope(self) -> Path: return self.root / "scope.json"
    @property
    def research_plan(self) -> Path: return self.root / "research_plan.md"
    @property
    def queries(self) -> Path: return self.root / "queries.jsonl"
    @property
    def sources_jsonl(self) -> Path: return self.root / "sources.jsonl"
    @property
    def claims_jsonl(self) -> Path: return self.root / "claims.jsonl"
    @property
    def book_bible(self) -> Path: return self.root / "book_bible.json"
    @property
    def outline(self) -> Path: return self.root / "outline.md"
    @property
    def book(self) -> Path: return self.root / "book.md"
    @property
    def sources_md(self) -> Path: return self.root / "sources.md"
    @property
    def methodology(self) -> Path: return self.root / "methodology.md"
    @property
    def research_metrics(self) -> Path: return self.root / "research_metrics.md"
    @property
    def run_summary(self) -> Path: return self.root / "run_summary.md"
    @property
    def final_audit(self) -> Path: return self.root / "final_audit.md"
    @property
    def book_pdf(self) -> Path: return self.root / "book.pdf"
    @property
    def checkpoints(self) -> Path: return self.root / "checkpoints.sqlite"
    @property
    def chunk_index(self) -> Path: return self.root / "chunks" / "index.sqlite"
    @property
    def events_jsonl(self) -> Path: return self.root / "logs" / "events.jsonl"
    @property
    def run_log(self) -> Path: return self.root / "logs" / "run.log"

    def source_text(self, source_id: str) -> Path:
        return self.sources / f"{source_id}.txt"

    def section_file(self, chapter_no: int, section_no: int) -> Path:
        return self.sections / f"{chapter_no:02d}-{section_no:02d}.md"

    def rel(self, path: Path) -> str:
        """Path relative to the run dir, with forward slashes (portable across OSes)."""
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return path.as_posix()
