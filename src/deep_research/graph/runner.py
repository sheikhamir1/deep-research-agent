"""Run lifecycle: create, launch (background worker process), pause, resume, cancel, retry, delete.

The graph never runs inside a Streamlit rerun. Streamlit only writes control requests to SQLite
and reads status/progress back; a separate worker process executes the graph and checkpoints
after every batch, so a browser refresh, an app restart or a killed worker loses nothing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import psutil
from langgraph.types import Command

from deep_research.graph.builder import build_graph, graph_config, open_checkpointer, write_final_reports
from deep_research.graph.context import RunContext, build_context
from deep_research.graph.state import PAUSE_NODE
from deep_research.observability.metrics import ACTIVE, TERMINAL
from deep_research.schemas.settings import RunConfig
from deep_research.storage.db import Database
from deep_research.utils.paths import RunPaths, app_logs_dir
from deep_research.utils.text import normalize_title, redact, slugify, utcnow

STARTABLE = ("queued", "paused", "failed")
RUN_TABLES = ("events", "work_items", "llm_calls", "search_calls", "subtopics", "queries", "search_results", "sources",
              "source_observations", "claims", "chapters", "sections", "evidence_usage", "run_issues")
PID_REUSE_TOLERANCE_S = 30.0  # clock/GC slack when comparing a process start time with a heartbeat
_children: dict[str, subprocess.Popen] = {}  # worker handles started by this process (reaped in reconcile)


class DuplicateRunError(RuntimeError):
    pass


def db_path(base_dir: Path) -> Path:
    return Path(base_dir) / "app.sqlite"


def open_db(base_dir: Path) -> Database:
    return Database(db_path(base_dir))


def app_log(message: str, *, level: str = "info", **fields: Any) -> None:
    """Application-level log in the mandatory ``logs/`` directory (never contains secrets).

    Plain text, level first: ``INFO message key=value ...``.
    """
    try:
        parts = [f"{level.upper():7s} {message}"]
        for k, v in fields.items():
            if v not in (None, ""):
                parts.append(f"{k}={v}")
        line = redact(" ".join(parts))
        with open(app_logs_dir() / "app.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


# =========================================================================== create
def create_run(db: Database, base_dir: Path, cfg: RunConfig) -> str:
    """Register a queued run. Refuses duplicates and respects the concurrent-run limit."""
    norm = normalize_title(cfg.topic)
    with db.tx():
        active = db.query(f"SELECT id, topic, mode FROM runs WHERE status IN ({','.join('?' * len(ACTIVE))})", ACTIVE)
        for row in active:
            if normalize_title(row["topic"]) == norm and row["mode"] == cfg.mode:
                raise DuplicateRunError(f"A run for this topic is already in progress ({row['id']}). Open the Run "
                                        "monitor instead of starting it twice.")
        limit = cfg.settings.performance.max_concurrent_runs
        if len(active) >= limit:
            raise DuplicateRunError(f"{len(active)} run(s) are already active and the limit is {limit}. Wait for one to "
                                    "finish, or pause/cancel it (Performance > max concurrent runs).")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}-{slugify(cfg.topic, 32) or 'run'}-{uuid.uuid4().hex[:4]}"
        paths = RunPaths.for_run(Path(base_dir), run_id).ensure()
        db.execute("INSERT INTO runs(id, topic, mode, status, config_json, run_dir, attempt, created_at, updated_at) "
                   "VALUES(?,?,?,?,?,?,0,?,?)", (run_id, cfg.topic, cfg.mode, "queued", cfg.model_dump_json(),
                                                 str(paths.root), utcnow(), utcnow()))
    app_log("run_created", run_id=run_id, mode=cfg.mode)
    return run_id


# =========================================================================== execute (worker side)
def execute_run(base_dir: Path, run_id: str, *, db: Optional[Database] = None,
                on_node_end: Optional[Callable[[str, dict[str, Any]], None]] = None, **inject: Any) -> str:
    """Run or resume the graph for ``run_id`` until it finishes, pauses, is cancelled or fails.

    Returns the resulting run status. ``inject`` passes test doubles to ``build_context``.
    """
    base_dir = Path(base_dir)
    db = db or open_db(base_dir)
    claimed = db.execute(
        f"UPDATE runs SET status='running', status_reason='', control_request='', worker_pid=?, heartbeat_at=?, "
        f"attempt=attempt+1, started_at=COALESCE(started_at, ?), finished_at=NULL, updated_at=? "
        f"WHERE id=? AND status IN ({','.join('?' * len(STARTABLE))})",
        (os.getpid(), time.time(), utcnow(), utcnow(), run_id, *STARTABLE)).rowcount
    if not claimed:  # another worker owns it, or it is already finished: never run the same graph twice
        return str(db.scalar("SELECT status FROM runs WHERE id=?", (run_id,), "unknown"))
    t0 = time.time()
    ctx: Optional[RunContext] = None
    conn = None
    status, reason = "failed", ""
    try:
        ctx = build_context(db, run_id, base_dir, **inject)
        saver, conn = open_checkpointer(ctx.paths.checkpoints)
        graph = build_graph(ctx, saver, on_node_end)
        config = graph_config(run_id)
        snapshot = graph.get_state(config)
        if not snapshot.values and not snapshot.next:
            payload: Any = {"run_id": run_id, "iteration": 0, "control": ""}
            how = "start"
        elif any(task.interrupts for task in snapshot.tasks):
            payload, how = Command(resume=True), "resume_after_pause"
        else:
            payload, how = None, "resume_from_checkpoint"  # re-runs only the step that did not complete
        ctx.events.emit("run_session_start", node="runner", status=how, summary=f"session {how}", pid=os.getpid(),
                        mode=ctx.cfg.mode, next_nodes=list(snapshot.next))
        app_log("run_session_start", run_id=run_id, how=how, pid=os.getpid())
        for _ in graph.stream(payload, config, stream_mode="updates"):
            pass  # nodes persist their own progress; nothing is accumulated here
        final = graph.get_state(config)
        values = final.values or {}
        if any(task.interrupts for task in final.tasks) or final.next == (PAUSE_NODE,):
            status, reason = "paused", values.get("pause_reason") or "Paused by user."
        elif values.get("control") == "cancel":
            status, reason = "cancelled", "Cancelled by user."
        elif values.get("final_status"):
            status, reason = values["final_status"], values.get("final_reason", "")
        else:
            status, reason = "failed", "The graph stopped without reaching a final state."
    except Exception as exc:  # resumable: the checkpoint still points at the failed step
        status, reason = "failed", redact(f"{type(exc).__name__}: {exc}")[:400]
        if ctx is not None:
            ctx.events.error("run_failed", node="runner", status="failed", error_class=type(exc).__name__, error_message=str(exc))
    finally:
        elapsed = time.time() - t0
        finished = utcnow() if status in TERMINAL else None
        db.execute("UPDATE runs SET status=?, status_reason=?, control_request='', worker_pid=NULL, elapsed_s=elapsed_s+?, "
                   "finished_at=?, updated_at=? WHERE id=?", (status, reason, elapsed, finished, utcnow(), run_id))
        if ctx is not None:
            ctx.events.emit("run_session_end", node="runner", status=status, duration_ms=int(elapsed * 1000), summary=reason)
            if status in ("completed", "completed_with_warnings", "partial") or (status == "failed" and ctx.paths.run_summary.exists()):
                try:  # refresh the reports now that final status and timings are in the database
                    ctx.session_started = time.time()
                    write_final_reports(ctx, status, reason)
                except Exception as exc:
                    ctx.events.warning("final_report_refresh_failed", node="runner", error_class=type(exc).__name__,
                                       error_message=str(exc))
            ctx.close()
        if conn is not None:
            conn.close()
        app_log("run_session_end", run_id=run_id, status=status, seconds=round(elapsed, 1))
    return status


# =========================================================================== launch / control (UI side)
def launch_worker(base_dir: Path, run_id: str) -> int:
    """Start the detached worker process for a run. Returns its PID."""
    log = open(app_logs_dir() / "worker.log", "a", encoding="utf-8")
    kwargs: dict[str, Any] = {"stdout": log, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL,
                              "env": {**os.environ, "DRA_DATA_DIR": str(base_dir)}}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen([sys.executable, "-m", "deep_research.graph.worker", run_id, "--data-dir", str(base_dir)], **kwargs)
    log.close()
    _children[run_id] = proc
    app_log("worker_launched", run_id=run_id, pid=proc.pid)
    return proc.pid


def worker_alive(pid: Optional[int], last_heartbeat: Optional[float] = None) -> bool:
    """True when the process recorded as a run's worker still exists.

    A bare PID is not proof: after a reboot - and almost always after a container restart, where
    PIDs start again from 1 - the number may belong to an unrelated process or thread. The real
    worker always started *before* it wrote its last heartbeat, so a process created after
    ``last_heartbeat`` cannot be it. Without this check such a run would stay "running" forever.
    """
    if not pid:
        return False
    try:
        proc = psutil.Process(int(pid))
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return False
        if last_heartbeat and proc.create_time() > float(last_heartbeat) + PID_REUSE_TOLERANCE_S:
            return False
        return True
    except (psutil.Error, ValueError):
        return False


def worker_starting(run_id: str) -> bool:
    """True while a worker launched by this process is alive (e.g. still importing before it claims the run)."""
    child = _children.get(run_id)
    return child is not None and child.poll() is None


def reconcile(db: Database, grace_s: float = 20.0) -> list[str]:
    """Detect runs whose worker died (crash, reboot, kill) and mark them resumable. Returns their IDs."""
    for run_id, proc in list(_children.items()):
        if proc.poll() is not None:
            _children.pop(run_id, None)
    fixed = []
    now = time.time()
    for row in db.query("SELECT id, status, worker_pid, heartbeat_at, updated_at FROM runs WHERE status IN ('running','pausing')"):
        if worker_alive(row["worker_pid"], row["heartbeat_at"]):
            continue
        if not row["worker_pid"] and now - (row["heartbeat_at"] or 0) < grace_s:
            continue
        db.execute("UPDATE runs SET status='paused', worker_pid=NULL, control_request='', status_reason=?, updated_at=? "
                   "WHERE id=? AND status IN ('running','pausing')",
                   ("The worker stopped unexpectedly (crash, restart or kill). All completed batches are "
                    "checkpointed - press Resume to continue.", utcnow(), row["id"]))
        fixed.append(row["id"])
        app_log("run_interrupted_detected", run_id=row["id"])
    return fixed


def start(db: Database, base_dir: Path, run_id: str) -> Optional[int]:
    """Launch a worker for a queued/paused/failed run unless one is already alive."""
    row = db.one("SELECT status, worker_pid, heartbeat_at FROM runs WHERE id=?", (run_id,))
    if row is None or row["status"] not in STARTABLE or worker_alive(row["worker_pid"], row["heartbeat_at"]):
        return None
    child = _children.get(run_id)
    if child is not None and child.poll() is None:
        return None  # a worker we launched is still starting up
    return launch_worker(base_dir, run_id)


def request_pause(db: Database, run_id: str) -> bool:
    return bool(db.execute("UPDATE runs SET control_request='pause', status='pausing', status_reason='Paused by user.', "
                           "updated_at=? WHERE id=? AND status='running'", (utcnow(), run_id)).rowcount)


def request_cancel(db: Database, run_id: str) -> bool:
    row = db.one("SELECT status, worker_pid, heartbeat_at FROM runs WHERE id=?", (run_id,))
    if row is None or row["status"] in TERMINAL:
        return False
        return False
    if row["status"] in ("running", "pausing") and worker_alive(row["worker_pid"], row["heartbeat_at"]):
        db.execute("UPDATE runs SET control_request='cancel', updated_at=? WHERE id=?", (utcnow(), run_id))
    else:
        db.execute("UPDATE runs SET status='cancelled', status_reason='Cancelled by user.', control_request='', "
                   "worker_pid=NULL, finished_at=?, updated_at=? WHERE id=?", (utcnow(), utcnow(), run_id))
    return True


def retry_failed(db: Database, base_dir: Path, run_id: str) -> int:
    """Reset deferred/failed units and queue the run again. Returns how many units were reset.

    The graph is replayed from the start; because every node is idempotent, finished work is
    skipped (no repeated searches or LLM calls) and only the reset units are executed.
    """
    row = db.one("SELECT status, run_dir, worker_pid, heartbeat_at FROM runs WHERE id=?", (run_id,))
    if row is None or row["status"] not in ("partial", "completed_with_warnings", "failed", "paused") \
            or worker_alive(row["worker_pid"], row["heartbeat_at"]):
        return 0
    n = db.execute("UPDATE work_items SET status='pending', error='' WHERE run_id=? AND status NOT IN ('done','pending')",
                   (run_id,)).rowcount
    n += db.execute("UPDATE queries SET status='pending', error='' WHERE run_id=? AND status IN ('failed','skipped_exhausted')",
                    (run_id,)).rowcount
    db.execute("UPDATE sources SET claims_done=0 WHERE run_id=? AND claims_done=2", (run_id,))
    for sec in db.query("SELECT chapter_no, section_no FROM sections WHERE run_id=? AND status IN ('deferred','failed')", (run_id,)):
        db.execute("UPDATE sections SET status='pending', error='' WHERE run_id=? AND chapter_no=? AND section_no=?",
                   (run_id, sec["chapter_no"], sec["section_no"]))
        db.execute("UPDATE chapters SET status='planned' WHERE run_id=? AND number=?", (run_id, sec["chapter_no"]))
        n += 1
    # A chapter whose model review was unavailable is reviewed again.
    for item in db.query("SELECT item_id FROM work_items WHERE run_id=? AND node='verify_chapters_and_citations' AND status='pending'",
                         (run_id,)):
        try:
            number = int(item["item_id"].split(":")[1])
        except (IndexError, ValueError):
            continue
        db.execute("UPDATE chapters SET status='written' WHERE run_id=? AND number=? AND status='verified'", (run_id, number))
    if n == 0:
        return 0
    db.execute("DELETE FROM run_issues WHERE run_id=? AND kind IN ('deferred_unit','failed_unit','missing_section',"
               "'review_unavailable','opening_fallback','revision_deferred','search_gap','quality_fallback')", (run_id,))
    checkpoints = RunPaths(Path(row["run_dir"])).checkpoints
    # Checkpoint-crash recovery: remove the LangGraph checkpoint DB so the graph
    # restarts from its saved state without stale sidecar files. Do NOT unlink while
    # SQLite may still be holding them open; only remove the main file (SQLite/WAL
    # sidecars are recreated safely on next open).
    try:
        checkpoints.unlink(missing_ok=True)
    except OSError:
        pass
    db.execute("UPDATE runs SET status='queued', status_reason='Retrying deferred/failed units.', control_request='', "
               "finished_at=NULL, updated_at=? WHERE id=?", (utcnow(), run_id))
    app_log("retry_failed_units", run_id=run_id, units=n)
    return n


def delete_run(db: Database, base_dir: Path, run_id: str) -> bool:
    """Remove a run's rows, files, checkpoints and vectors. Refuses while a worker is alive."""
    row = db.one("SELECT status, run_dir, worker_pid, heartbeat_at FROM runs WHERE id=?", (run_id,))
    if row is None or worker_alive(row["worker_pid"], row["heartbeat_at"]):
        return False
    with db.tx():
        for table in RUN_TABLES:
            db.execute(f"DELETE FROM {table} WHERE run_id=?", (run_id,))
        db.execute("DELETE FROM runs WHERE id=?", (run_id,))
    run_dir = Path(row["run_dir"])
    runs_root = (Path(base_dir) / "runs").resolve()
    if run_dir.exists() and runs_root in run_dir.resolve().parents:  # only ever delete inside data/runs
        shutil.rmtree(run_dir, ignore_errors=True)
    try:  # drop the run's vector collection if local semantic retrieval was used
        vector_dir = Path(base_dir) / "vector_store"
        if vector_dir.exists() and any(vector_dir.iterdir()):
            import chromadb  # type: ignore[import-not-found]

            chromadb.PersistentClient(path=str(vector_dir)).delete_collection(f"run_{run_id}".replace("-", "_")[:60])
    except Exception:
        pass
    app_log("run_deleted", run_id=run_id)
    return True


def list_runs(db: Database, limit: int = 200) -> list[dict[str, Any]]:
    return [dict(r) for r in db.query("SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,))]


def run_and_wait(base_dir: Path, cfg: RunConfig, **inject: Any) -> tuple[str, str]:
    """Convenience for scripts/tests: create a run and execute it in this process."""
    db = open_db(Path(base_dir))
    run_id = create_run(db, Path(base_dir), cfg)
    return run_id, execute_run(Path(base_dir), run_id, db=db, **inject)
