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
"""


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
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
) -> int:
    cur = conn.execute(
        "INSERT INTO experiments (timestamp, partition, link_gbps, num_nodes, repeats, engine) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (datetime.now(timezone.utc).isoformat(), partition, link_gbps, num_nodes, repeats, engine),
    )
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


def compute_and_store_summary(
    conn: sqlite3.Connection, experiment_id: int
) -> None:
    """Compute avg/std for each pair from pair_results and insert into pair_summary."""
    import math

    conn.execute("DELETE FROM pair_summary WHERE experiment_id = ?", (experiment_id,))

    rows = conn.execute(
        "SELECT node_a, node_b, latency_us, uni_gbps, bidi_gbps "
        "FROM pair_results WHERE experiment_id = ? ORDER BY node_a, node_b",
        (experiment_id,),
    ).fetchall()

    # Group by pair
    pairs: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        key = (r["node_a"], r["node_b"])
        pairs.setdefault(key, []).append(dict(r))

    for (node_a, node_b), runs in pairs.items():
        n = len(runs)
        lats = [r["latency_us"] for r in runs if r["latency_us"] is not None]
        unis = [r["uni_gbps"] for r in runs if r["uni_gbps"] is not None]
        bidis = [r["bidi_gbps"] for r in runs if r["bidi_gbps"] is not None]

        def _avg(vals):
            return sum(vals) / len(vals) if vals else 0.0

        def _std(vals):
            if len(vals) < 2:
                return 0.0
            mu = sum(vals) / len(vals)
            var = sum((x - mu) ** 2 for x in vals) / len(vals)
            return math.sqrt(var)

        conn.execute(
            "INSERT INTO pair_summary "
            "(experiment_id, node_a, node_b, avg_latency, avg_uni, avg_bidi, "
            "std_latency, std_uni, std_bidi) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                experiment_id, node_a, node_b,
                _avg(lats), _avg(unis), _avg(bidis),
                _std(lats), _std(unis), _std(bidis),
            ),
        )

    conn.commit()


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
    return [dict(r) for r in rows]


def get_pair_runs(
    conn: sqlite3.Connection,
    experiment_id: int,
    node_a: str,
    node_b: str,
) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM pair_results "
        "WHERE experiment_id = ? AND node_a = ? AND node_b = ? "
        "ORDER BY run_number",
        (experiment_id, node_a, node_b),
    ).fetchall()
    return [dict(r) for r in rows]


def get_pair_history(
    conn: sqlite3.Connection,
    node_a: str,
    node_b: str,
    partition: str | None = None,
) -> list[dict]:
    """Get summary for a pair across all experiments (optionally filtered by partition)."""
    query = """
        SELECT ps.*, e.timestamp, e.partition
        FROM pair_summary ps
        JOIN experiments e ON e.id = ps.experiment_id
        WHERE ps.node_a = ? AND ps.node_b = ?
    """
    params: list = [node_a, node_b]
    if partition:
        query += " AND e.partition = ?"
        params.append(partition)
    query += " ORDER BY e.timestamp"
    rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_nodes_for_experiment(conn: sqlite3.Connection, experiment_id: int) -> list[str]:
    rows = conn.execute(
        "SELECT DISTINCT node FROM ("
        "  SELECT node_a AS node FROM pair_summary WHERE experiment_id = ? "
        "  UNION "
        "  SELECT node_b AS node FROM pair_summary WHERE experiment_id = ?"
        ") ORDER BY node",
        (experiment_id, experiment_id),
    ).fetchall()
    return [r["node"] for r in rows]


def delete_experiment(conn: sqlite3.Connection, experiment_id: int) -> bool:
    """Delete an experiment and all its related data. Returns True if the experiment existed."""
    row = conn.execute("SELECT id FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
    if not row:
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
    rows = conn.execute(
        "SELECT full_results FROM pair_results "
        "WHERE experiment_id = ? AND node_a = ? AND node_b = ? "
        "ORDER BY run_number",
        (experiment_id, node_a, node_b),
    ).fetchall()
    results = []
    for r in rows:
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
        conn.execute("DELETE FROM pair_summary WHERE experiment_id = ?", (eid,))
        conn.execute("DELETE FROM pair_results WHERE experiment_id = ?", (eid,))
        conn.execute("DELETE FROM experiments WHERE id = ?", (eid,))
        deleted += 1

    if deleted:
        conn.commit()
    return deleted
