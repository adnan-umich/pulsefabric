"""Persistent job queue backed by SQLite.

Stores job submissions so they survive dashboard restarts. The in-memory
_job dict is the live status for the currently executing job; completed/
failed jobs are persisted here for history.
"""

from __future__ import annotations

import sqlite3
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
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_job_queue(db_path: str | None = None) -> None:
    conn = _get_conn(db_path)
    conn.executescript(JOB_SCHEMA)
    # Migrate: add engine column if missing (pre-existing databases)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(job_queue)").fetchall()}
    if "engine" not in cols:
        conn.execute("ALTER TABLE job_queue ADD COLUMN engine TEXT NOT NULL DEFAULT 'mpi_fabric_check'")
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
) -> int:
    conn = _get_conn(db_path)
    conn.executescript(JOB_SCHEMA)
    cur = conn.execute(
        "INSERT INTO job_queue "
        "(created_at, status, partition, repeats, link_gbps, max_parallel, timeout, sample_pct, seed, engine) "
        "VALUES (?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            datetime.now(timezone.utc).isoformat(),
            partition, repeats, link_gbps, max_parallel, timeout, sample_pct, seed, engine,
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
