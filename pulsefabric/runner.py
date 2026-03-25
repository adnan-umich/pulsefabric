"""Run mpi_fabric_check across node pairs and collect results."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import parser as pf_parser
from .db import (
    compute_and_store_summary,
    create_experiment,
    get_connection,
    init_db,
    insert_pair_result,
)
from .scheduler import schedule_rounds

# Locate the compiled binary relative to the package
_DEFAULT_BINARY = Path(__file__).resolve().parent.parent / "mpi_fabric_check"


def _run_single_pair(
    node_a: str,
    node_b: str,
    link_gbps: float,
    binary: str,
    timeout: int,
) -> dict:
    """Execute one mpi_fabric_check run between two nodes. Returns parsed result or error."""
    cmd = [
        "mpirun",
        "--oversubscribe",
        "-np", "2",
        "-H", f"{node_a},{node_b}",
        binary,
        str(link_gbps),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode != 0:
            return {
                "ok": False,
                "node_a": node_a,
                "node_b": node_b,
                "error": f"mpirun returned {result.returncode}: {result.stderr[:500]}",
            }
        parsed = pf_parser.parse_output(result.stdout)
        return {
            "ok": True,
            "node_a": node_a,
            "node_b": node_b,
            "parsed": parsed,
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "node_a": node_a,
            "node_b": node_b,
            "error": f"Timeout after {timeout}s",
        }
    except Exception as e:
        return {
            "ok": False,
            "node_a": node_a,
            "node_b": node_b,
            "error": str(e),
        }


class ExperimentCancelled(Exception):
    """Raised when an experiment is stopped by the user."""


def run_experiment(
    nodes: list[str],
    partition: str,
    repeats: int = 5,
    link_gbps: float = 100.0,
    max_parallel: int = 12,
    binary: str | None = None,
    db_path: str | None = None,
    timeout: int = 300,
    progress_callback=None,
    cancel_event: threading.Event | None = None,
) -> int:
    """Run a full experiment: all pairs × repeats, store results, return experiment_id.

    If *cancel_event* is set during execution the current round finishes and
    the experiment stops early.  Partial results already stored are kept and
    summarised.
    """
    binary = binary or str(_DEFAULT_BINARY)
    if not os.path.isfile(binary):
        raise FileNotFoundError(f"Benchmark binary not found: {binary}")

    conn = get_connection(db_path)
    init_db(conn)

    experiment_id = create_experiment(conn, partition, link_gbps, len(nodes), repeats)

    rounds = schedule_rounds(nodes)
    total_pairs = sum(len(r) for r in rounds)
    total_runs = total_pairs * repeats
    completed = 0
    failures = 0
    cancelled = False

    for round_idx, round_pairs in enumerate(rounds):
        for repeat in range(1, repeats + 1):
            if cancel_event and cancel_event.is_set():
                cancelled = True
                break

            # Run all pairs in this round in parallel (they are non-overlapping)
            with ProcessPoolExecutor(max_workers=min(max_parallel, len(round_pairs))) as executor:
                futures = {}
                for node_a, node_b in round_pairs:
                    fut = executor.submit(
                        _run_single_pair, node_a, node_b, link_gbps, binary, timeout
                    )
                    futures[fut] = (node_a, node_b)

                for fut in as_completed(futures):
                    node_a, node_b = futures[fut]
                    result = fut.result()
                    completed += 1

                    if result["ok"]:
                        mid = result["parsed"]["midpoint"]
                        insert_pair_result(
                            conn,
                            experiment_id,
                            node_a,
                            node_b,
                            repeat,
                            mid["latency_us"],
                            mid["uni_gbps"],
                            mid["bidi_gbps"],
                            result["parsed"]["all_sizes"],
                        )
                    else:
                        failures += 1
                        print(
                            f"  FAIL {node_a} ↔ {node_b} run {repeat}: {result['error']}",
                            file=sys.stderr,
                        )

                    if progress_callback:
                        progress_callback(completed, total_runs, node_a, node_b, repeat, result["ok"])

        if cancelled:
            break

    # Compute summaries for whatever results were collected
    compute_and_store_summary(conn, experiment_id)
    conn.close()

    if cancelled:
        raise ExperimentCancelled(experiment_id)

    return experiment_id
