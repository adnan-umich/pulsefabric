"""Export experiment data to CSV and JSON formats."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from .db import get_connection, get_experiment_by_id, get_pair_summary, init_db


def export_csv(experiment_id: int, db_path: str | None = None) -> str:
    """Export pair_summary for an experiment as CSV string."""
    conn = get_connection(db_path)
    init_db(conn)
    summaries = get_pair_summary(conn, experiment_id)
    exp = get_experiment_by_id(conn, experiment_id)
    conn.close()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "experiment_id", "timestamp", "partition",
        "node_a", "node_b",
        "avg_latency", "avg_uni", "avg_bidi",
        "std_latency", "std_uni", "std_bidi",
    ])
    ts = exp["timestamp"] if exp else ""
    part = exp["partition"] if exp else ""
    for s in summaries:
        writer.writerow([
            experiment_id, ts, part,
            s["node_a"], s["node_b"],
            s["avg_latency"], s["avg_uni"], s["avg_bidi"],
            s["std_latency"], s["std_uni"], s["std_bidi"],
        ])
    return buf.getvalue()


def export_json(experiment_id: int, db_path: str | None = None) -> str:
    """Export experiment metadata + pair_summary as JSON string."""
    conn = get_connection(db_path)
    init_db(conn)
    summaries = get_pair_summary(conn, experiment_id)
    exp = get_experiment_by_id(conn, experiment_id)
    conn.close()

    data: dict[str, Any] = {
        "experiment": dict(exp) if exp else {},
        "pairs": summaries,
    }
    return json.dumps(data, indent=2, default=str)
