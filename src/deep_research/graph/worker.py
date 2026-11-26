"""Background worker entry point: ``python -m deep_research.graph.worker <run_id> [--data-dir DIR]``.

One worker process executes one run. It is started by the Streamlit app (or by hand) and
keeps running if the browser tab is closed or the app is restarted.
"""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

from deep_research.graph.runner import app_log, execute_run, open_db
from deep_research.utils.env import load_bootstrap_env
from deep_research.utils.paths import data_dir
from deep_research.utils.text import utcnow


def install_signal_handlers(base: Path, run_id: str) -> None:
    """Safe shutdown: the first SIGTERM/SIGINT asks the graph to pause at the next batch boundary
    (cursor + checkpoint persisted, logs flushed, clients closed). A second signal exits at once;
    the run is then recovered from its last checkpoint by ``runner.reconcile`` + Resume."""
    seen = {"n": 0}

    def handler(signum: int, frame: object) -> None:
        seen["n"] += 1
        if seen["n"] > 1:
            raise SystemExit(130)
        try:
            open_db(base).execute(
                "UPDATE runs SET control_request='pause', status='pausing', status_reason=?, updated_at=? "
                "WHERE id=? AND status IN ('running','pausing')",
                ("The worker was asked to shut down; paused at a safe point. Press Resume to continue.", utcnow(), run_id))
            app_log("worker_shutdown_requested", run_id=run_id, signal=signum)
        except Exception:
            raise SystemExit(130)

    for name in ("SIGTERM", "SIGINT"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), handler)
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or resume one deep-research run.")
    parser.add_argument("run_id")
    parser.add_argument("--data-dir", default=None, help="Data directory (defaults to DRA_DATA_DIR or ./data)")
    args = parser.parse_args(argv)
    load_bootstrap_env()
    base = Path(args.data_dir) if args.data_dir else data_dir()
    install_signal_handlers(base, args.run_id)
    status = execute_run(base, args.run_id)
    print(f"run {args.run_id}: {status}")
    return 0 if status in ("completed", "completed_with_warnings", "paused", "cancelled") else 1


if __name__ == "__main__":
    sys.exit(main())
