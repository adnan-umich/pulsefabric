"""SQLite database layer for PulseFabric."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/pulsefabric.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    partition   TEXT    NOT NULL,
    link_gbps   REAL    NOT NULL,
    num_nodes   INTEGER NOT NULL,
    repeats     INTEGER NOT NULL,
    engine      TEXT    NOT NULL DEFAULT 'mpi_fabric_check'
);

CREATE TABLE IF NOT EXISTS pair_results (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    node_a        TEXT    NOT NULL,
    node_b        TEXT    NOT NULL,
    run_number    INTEGER NOT NULL,
    latency_us    REAL,
    uni_gbps      REAL,
    bidi_gbps     REAL,
    full_results  TEXT,
    UNIQUE(experiment_id, node_a, node_b, run_number)
);

CREATE TABLE IF NOT EXISTS pair_summary (
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    node_a        TEXT    NOT NULL,
    node_b        TEXT    NOT NULL,
    avg_latency   REAL,
    avg_uni       REAL,
    avg_bidi      REAL,
    std_latency   REAL,
    std_uni       REAL,
    std_bidi      REAL,
    PRIMARY KEY (experiment_id, node_a, node_b)
);
CREATE INDEX IF NOT EXISTS raw_history_idx ON pair_results(node_a, node_b, experiment_id);
CREATE INDEX IF NOT EXISTS pair_history_idx ON pair_summary(node_a, node_b, experiment_id);
"""


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    # Migrate: add engine column if missing (pre-existing databases)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(experiments)").fetchall()}
    if "engine" not in cols:
        conn.execute("ALTER TABLE experiments ADD COLUMN engine TEXT NOT NULL DEFAULT 'mpi_fabric_check'")
    conn.commit()


def create_experiment(
    conn: sqlite3.Connection,
    partition: str,
    link_gbps: float,
    num_nodes: int,
    repeats: int,
    engine: str = "mpi_fabric_check",
    job_id: int | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO experiments (timestamp, partition, link_gbps, num_nodes, repeats, engine) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (datetime.now(timezone.utc).isoformat(), partition, link_gbps, num_nodes, repeats, engine),
    )
    if job_id is not None:
        conn.execute("UPDATE job_queue SET experiment_id = ? WHERE id = ?", (cur.lastrowid, job_id))
    conn.commit()
    return cur.lastrowid


def insert_pair_result(
    conn: sqlite3.Connection,
    experiment_id: int,
    node_a: str,
    node_b: str,
    run_number: int,
    latency_us: float,
    uni_gbps: float,
    bidi_gbps: float,
    full_results: list[dict[str, Any]] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO pair_results "
        "(experiment_id, node_a, node_b, run_number, latency_us, uni_gbps, bidi_gbps, full_results) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            experiment_id,
            node_a,
            node_b,
            run_number,
            latency_us,
            uni_gbps,
            bidi_gbps,
            json.dumps(full_results) if full_results else None,
        ),
    )
    conn.commit()


def _summarize_runs(rows):
    """Stream sorted raw results one pair at a time, including interrupted runs."""
    from itertools import groupby
    from math import sqrt

    for key, group in groupby(rows, key=lambda r: (r["experiment_id"], r["node_a"], r["node_b"])):
        runs = list(group)
        result = dict(experiment_id=key[0], node_a=key[1], node_b=key[2])
        for name, field in (("latency", "latency_us"), ("uni", "uni_gbps"), ("bidi", "bidi_gbps")):
            values = [r[field] for r in runs if r[field] is not None]
            mean = sum(values) / len(values) if values else None
            variance = sum((x - mean)**2 for x in values) / len(values) if values else 0
            result["avg_" + name] = mean
            result["std_" + name] = sqrt(variance)
        yield result


def compute_and_store_summary(conn: sqlite3.Connection, experiment_id: int) -> None:
    rows = conn.execute(
        "SELECT experiment_id, node_a, node_b, latency_us, uni_gbps, bidi_gbps "
        "FROM pair_results WHERE experiment_id=? ORDER BY node_a, node_b, run_number",
        (experiment_id,))
    with conn:
        conn.execute("DELETE FROM pair_summary WHERE experiment_id=?", (experiment_id,))
        conn.executemany(
            "INSERT INTO pair_summary (experiment_id,node_a,node_b,avg_latency,avg_uni,avg_bidi,"
            "std_latency,std_uni,std_bidi) VALUES (:experiment_id,:node_a,:node_b,:avg_latency,"
            ":avg_uni,:avg_bidi,:std_latency,:std_uni,:std_bidi)", _summarize_runs(rows))


def _unsummarized(conn, condition, params):
    rows = conn.execute(f"""
        SELECT r.experiment_id, r.node_a, r.node_b, r.latency_us, r.uni_gbps, r.bidi_gbps
        FROM pair_results r WHERE ({condition}) AND NOT EXISTS (
            SELECT 1 FROM pair_summary s WHERE s.experiment_id=r.experiment_id
            AND s.node_a=r.node_a AND s.node_b=r.node_b
        ) ORDER BY r.experiment_id, r.node_a, r.node_b, r.run_number
    """, params)
    for summary in _summarize_runs(rows):
        yield dict(summary, provisional=True)


def get_experiment_by_id(conn: sqlite3.Connection, experiment_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
    return dict(row) if row else None


def get_experiments(conn: sqlite3.Connection, partition: str | None = None) -> list[dict]:
    if partition:
        rows = conn.execute(
            "SELECT * FROM experiments WHERE partition = ? ORDER BY timestamp DESC", (partition,)
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM experiments ORDER BY timestamp DESC").fetchall()
    return [dict(r) for r in rows]


def get_pair_summary(conn: sqlite3.Connection, experiment_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM pair_summary WHERE experiment_id = ? ORDER BY node_a, node_b",
        (experiment_id,),
    ).fetchall()
    summaries = [dict(r) for r in rows]
    summaries.extend(_unsummarized(conn, "r.experiment_id=?", (experiment_id,)))
    return sorted(summaries, key=lambda s: (s["node_a"], s["node_b"]))


def get_pair_runs(
    conn: sqlite3.Connection,
    experiment_id: int,
    node_a: str,
    node_b: str,
) -> list[dict]:
    a, b = sorted((node_a, node_b))
    for x, y in ((a, b), (b, a)):
        rows = conn.execute(
            "SELECT * FROM pair_results WHERE experiment_id=? AND node_a=? AND node_b=? "
            "ORDER BY run_number", (experiment_id, x, y)
        ).fetchall()
        if rows:
            return [dict(r) for r in rows]
    return []


def get_pair_history(
    conn: sqlite3.Connection,
    node_a: str,
    node_b: str,
    partition: str | None = None,
    *,
    engine: str | None = None,
) -> list[dict]:
    """Get chronological pair summaries, optionally restricted by partition and engine."""
    query = """
        SELECT ps.*, e.timestamp, e.partition
        FROM pair_summary ps
        JOIN experiments e ON e.id = ps.experiment_id
        WHERE ((ps.node_a = ? AND ps.node_b = ?) OR (ps.node_a = ? AND ps.node_b = ?))
    """
    params: list = [node_a, node_b, node_b, node_a]
    if partition:
        query += " AND e.partition = ?"
        params.append(partition)
    if engine is not None:
        query += " AND e.engine = ?"
        params.append(engine)
    query += " ORDER BY e.timestamp, e.id, ps.node_a"
    history = {}
    for row in conn.execute(query, params):
        history.setdefault(row["experiment_id"], dict(row))
    for row in _unsummarized(conn, "(r.node_a=? AND r.node_b=?) OR (r.node_a=? AND r.node_b=?)",
                             (node_a, node_b, node_b, node_a)):
        eid = row["experiment_id"]
        if eid in history:
            continue
        exp = get_experiment_by_id(conn, eid)
        if exp and (not partition or exp["partition"] == partition) and (engine is None or exp["engine"] == engine):
            history[eid] = dict(row, timestamp=exp["timestamp"], partition=exp["partition"])
    return sorted(history.values(), key=lambda h: (h["timestamp"], h["experiment_id"]))


def get_nodes_for_experiment(conn: sqlite3.Connection, experiment_id: int) -> list[str]:
    return sorted({s[k] for s in get_pair_summary(conn, experiment_id) for k in ("node_a", "node_b")})


def experiment_busy(conn, eid):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_queue'").fetchone():
        return False
    return bool(conn.execute(
        "SELECT 1 FROM job_queue WHERE experiment_id=? AND status IN ('queued','running','discovering')",
        (eid,)).fetchone())


def delete_experiment(conn: sqlite3.Connection, experiment_id: int) -> bool:
    """Delete an experiment and all its related data. Returns True if the experiment existed."""
    row = conn.execute("SELECT id FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
    if not row or experiment_busy(conn, experiment_id):
        return False
    conn.execute("DELETE FROM pair_summary WHERE experiment_id = ?", (experiment_id,))
    conn.execute("DELETE FROM pair_results WHERE experiment_id = ?", (experiment_id,))
    conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
    conn.commit()
    return True


def get_pair_full_results(
    conn: sqlite3.Connection,
    experiment_id: int,
    node_a: str,
    node_b: str,
) -> list[list[dict]]:
    """Return the parsed full_results JSON for each run of a pair."""
    results = []
    for r in get_pair_runs(conn, experiment_id, node_a, node_b):
        raw = r["full_results"]
        if raw:
            results.append(json.loads(raw))
    return results


def prune_experiments(
    conn: sqlite3.Connection,
    keep_days: int | None = None,
    keep_last: int | None = None,
) -> int:
    """Delete old experiments based on retention policy.

    Args:
        keep_days: Delete experiments older than this many days.
        keep_last: Always keep at least this many most-recent experiments.

    Returns:
        Number of experiments deleted.
    """
    all_exps = conn.execute("SELECT id, timestamp FROM experiments ORDER BY timestamp DESC").fetchall()
    if not all_exps:
        return 0

    to_delete = set()

    if keep_days is not None:
        from datetime import timedelta
        cutoff = datetime.now(timezone.utc) - timedelta(days=keep_days)
        cutoff_str = cutoff.isoformat()
        for e in all_exps:
            if e["timestamp"] < cutoff_str:
                to_delete.add(e["id"])

    if keep_last is not None and keep_last > 0:
        # protect the N most recent from deletion
        protected = {e["id"] for e in all_exps[:keep_last]}
        to_delete -= protected

    deleted = 0
    for eid in to_delete:
        if experiment_busy(conn, eid):
            continue
        conn.execute("DELETE FROM pair_summary WHERE experiment_id = ?", (eid,))
        conn.execute("DELETE FROM pair_results WHERE experiment_id = ?", (eid,))
        conn.execute("DELETE FROM experiments WHERE id = ?", (eid,))
        deleted += 1

    if deleted:
        conn.commit()
    return deleted
