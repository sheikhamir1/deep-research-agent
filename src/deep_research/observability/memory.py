"""RAM budget enforcement.

Under memory pressure the monitor shrinks batch sizes, forces a GC and briefly holds ingestion.
If usage stays above the budget the run is PAUSED with a visible reason. It never responds by
dropping sources or citations.
"""

from __future__ import annotations

import gc
import os
import time
from typing import Callable, Optional

import psutil

from deep_research.observability.logging import EventLogger
from deep_research.schemas.settings import PerformanceSettings


def process_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


class MemoryMonitor:
    def __init__(self, perf: PerformanceSettings, events: Optional[EventLogger] = None,
                 rss_fn: Callable[[], float] = process_rss_mb, sleep: Callable[[float], None] = time.sleep,
                 hold_seconds: int = 5) -> None:
        self.perf = perf
        self.events = events
        self.rss_fn = rss_fn
        self._sleep = sleep
        self.hold_seconds = hold_seconds
        self.configured = {
            "search": perf.search_batch_size, "extract": perf.extraction_batch_size,
            "extract_workers": perf.extraction_concurrency, "quality": perf.quality_batch_size,
            "claims": perf.claims_batch_size, "write": perf.write_batch_sections,
        }
        self.limits = dict(self.configured)
        self.peak_mb = 0.0
        self.reductions = 0
        self.last_mb = 0.0

    def limit(self, name: str) -> int:
        return max(1, int(self.limits[name]))

    def check(self, node: str = "") -> str:
        """Returns 'ok', 'reduced' (batches shrunk) or 'over_budget' (caller must pause the run)."""
        rss = self.last_mb = self.rss_fn()
        self.peak_mb = max(self.peak_mb, rss)
        budget = float(self.perf.ram_budget_mb)
        threshold = budget * self.perf.ram_pause_ratio
        if rss < threshold:
            if self.limits != self.configured and rss < threshold * 0.7:
                # Pressure is gone: grow batches back gradually.
                self.limits = {k: min(self.configured[k], max(1, v * 2)) for k, v in self.limits.items()}
            return "ok"
        # Pressure: flush what we can, shrink concurrency and batch sizes, then re-measure.
        gc.collect()
        self.limits = {k: max(1, v // 2) for k, v in self.limits.items()}
        self.reductions += 1
        if self.events:
            self.events.warning("memory_pressure", node=node, status="reduced",
                                summary=f"RSS {rss:.0f} MB >= {threshold:.0f} MB threshold; batch sizes reduced",
                                rss_mb=round(rss), budget_mb=round(budget), limits=self.limits)
        for _ in range(self.hold_seconds):  # hold ingestion briefly while memory drains
            rss = self.last_mb = self.rss_fn()
            if rss < budget:
                return "reduced"
            self._sleep(1.0)
            gc.collect()
        if self.events:
            self.events.error("memory_budget_exceeded", node=node, status="over_budget",
                              summary=f"RSS {rss:.0f} MB stays above the {budget:.0f} MB budget; pausing the run",
                              rss_mb=round(rss), budget_mb=round(budget))
        return "over_budget"
