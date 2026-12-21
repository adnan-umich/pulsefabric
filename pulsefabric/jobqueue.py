"""Persistent dashboard job queue and worker coordination."""

from __future__ import annotations

import fcntl
import math
import re
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


JOB_SCHEMA = """
CREATE TABLE IF NOT EXISTS job_queue (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'queued',
    partition   TEXT NOT NULL,
    repeats     INTEGER NOT NULL DEFAULT 5,
    link_gbps   REAL NOT NULL DEFAULT 100.0,
    max_parallel INTEGER NOT NULL DEFAULT 12,
    timeout     INTEGER NOT NULL DEFAULT 300,
    sample_pct  REAL NOT NULL DEFAULT 100.0,
    seed        INTEGER,
    engine      TEXT NOT NULL DEFAULT 'mpi_fabric_check',
    experiment_id INTEGER,
    message     TEXT,
    finished_at TEXT
);
"""


def _get_conn(db_path: str | Path | None = None) -> sqlite3.Connection:
    db_path = Path(db_path) if db_path else Path("data/pulsefabric.db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_job_queue(db_path: str | None = None) -> None:
    conn = _get_conn(db_path)
    conn.executescript(JOB_SCHEMA)
    conn.execute("BEGIN IMMEDIATE")
    cols = {row[1] for row in conn.execute("PRAGMA table_info(job_queue)")}
    additions = dict(engine="TEXT NOT NULL DEFAULT 'mpi_fabric_check'",
                     progress="INTEGER DEFAULT 0", total="INTEGER DEFAULT 0",
                     managed="INTEGER DEFAULT 0", stop_requested="INTEGER DEFAULT 0")
    for column, definition in additions.items():
        if column not in cols:
            conn.execute(f"ALTER TABLE job_queue ADD COLUMN {column} {definition}")
    conn.commit()
    conn.close()


def enqueue_job(
    partition: str,
    repeats: int = 5,
    link_gbps: float = 100.0,
    max_parallel: int = 12,
    timeout: int = 300,
    sample_pct: float = 100.0,
    seed: int | None = None,
    engine: str = "mpi_fabric_check",
    db_path: str | None = None,
    managed: bool = False,
) -> int:
    init_job_queue(db_path)
    conn = _get_conn(db_path)
    cur = conn.execute(
        "INSERT INTO job_queue "
        "(created_at, status, partition, repeats, link_gbps, max_parallel, timeout, sample_pct, seed, engine, managed) "
        "VALUES (?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            datetime.now(timezone.utc).isoformat(),
            partition, repeats, link_gbps, max_parallel, timeout, sample_pct, seed, engine, managed,
        ),
    )
    conn.commit()
    job_id = cur.lastrowid
    conn.close()
    return job_id


def update_job(
    job_id: int,
    status: str | None = None,
    experiment_id: int | None = None,
    message: str | None = None,
    db_path: str | None = None,
) -> None:
    conn = _get_conn(db_path)
    conn.executescript(JOB_SCHEMA)
    sets = []
    params = []
    if status is not None:
        sets.append("status = ?")
        params.append(status)
        if status in ("complete", "error", "stopped"):
            sets.append("finished_at = ?")
            params.append(datetime.now(timezone.utc).isoformat())
    if experiment_id is not None:
        sets.append("experiment_id = ?")
        params.append(experiment_id)
    if message is not None:
        sets.append("message = ?")
        params.append(message)

    if sets:
        params.append(job_id)
        conn.execute(f"UPDATE job_queue SET {', '.join(sets)} WHERE id = ?", params)
        conn.commit()
    conn.close()


def get_pending_jobs(db_path: str | None = None) -> list[dict]:
    conn = _get_conn(db_path)
    conn.executescript(JOB_SCHEMA)
    rows = conn.execute(
        "SELECT * FROM job_queue WHERE status = 'queued' ORDER BY created_at"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_job_history(db_path: str | None = None, limit: int = 50) -> list[dict]:
    conn = _get_conn(db_path)
    conn.executescript(JOB_SCHEMA)
    rows = conn.execute(
        "SELECT * FROM job_queue ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


ACTIVE = ("queued", "discovering", "running")


def _lock(path):
    handle = open(str(path) + ".worker.lock", "a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise
    return handle


def _recover(path):
    """Called only while holding the worker lock, so no live job can be marked lost."""
    from .db import compute_and_store_summary
    with closing(_get_conn(path)) as conn:
        for job in conn.execute(
            "SELECT * FROM job_queue WHERE managed=1 AND status IN ('queued','discovering','running')"
        ).fetchall():
            if job["experiment_id"]:
                compute_and_store_summary(conn, job["experiment_id"])
            update_job(job["id"], "error", message="Worker exited unexpectedly. Saved results retained.",
                       db_path=path)


def current_job(path):
    with closing(_get_conn(path)) as conn:
        sql = "SELECT * FROM job_queue WHERE managed=1 ORDER BY id DESC LIMIT 1"
        row = conn.execute(sql).fetchone()
        if row and row["status"] in ACTIVE:
            try:
                with _lock(path):
                    _recover(path)
            except BlockingIOError:
                pass
            row = conn.execute(sql).fetchone()
        return dict(row) if row else None


def request_stop(path, job_id):
    with closing(_get_conn(path)) as conn, conn:
        return conn.execute(
            "UPDATE job_queue SET stop_requested=1 WHERE id=? AND managed=1 "
            "AND status IN ('queued','discovering','running')", (job_id,)
        ).rowcount == 1


def submit_job(path, partition, repeats, link, parallel, timeout, sample, seed, engine):
    path = Path(path).resolve()
    partition = (partition or "").strip()
    if not re.fullmatch(r"[\w][\w.-]*", partition):
        raise ValueError("Enter a valid partition name.")
    if engine not in ("osu", "mpi_fabric_check"):
        raise ValueError("Choose a benchmark engine.")
    for name, value in (("Repeats", repeats), ("Parallelism", parallel), ("Timeout", timeout)):
        if not isinstance(value, (int, float)) or not 1 <= value < 2**63 or int(value) != value:
            raise ValueError(f"{name} must be a positive integer.")
    if not link or not math.isfinite(link) or link <= 0 or not sample or not 1 <= sample <= 100:
        raise ValueError("Provide a positive link rate and a sample between 1 and 100%.")
    if seed is not None and (not isinstance(seed, int) or not -(2**63) <= seed < 2**63):
        raise ValueError("Seed must be a signed 64-bit integer.")
    init_job_queue(path)
    try:
        handle = _lock(path)
    except BlockingIOError:
        raise ValueError("A job is already active. Its progress is shown below.") from None
    with handle:
        _recover(path)
        job_id = enqueue_job(partition, int(repeats), link, int(parallel), int(timeout),
                             sample, seed, engine, path, managed=True)
        try:
            # The worker inherits the open lock and owns it until process exit.
            with open(str(path) + ".worker.log", "ab") as log:
                child = subprocess.Popen(
                    [sys.executable, "-m", "pulsefabric.worker", str(path), str(job_id)],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(handle.fileno(),))
        except OSError as exc:
            update_job(job_id, "error", message=str(exc), db_path=path)
            raise
    # Only the process reaper belongs to Dash. Execution is independent.
    threading.Thread(target=child.wait, daemon=True).start()
    return job_id
