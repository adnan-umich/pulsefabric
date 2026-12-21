"""Run fabric benchmarks across node pairs and collect results."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from contextlib import closing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import parser as pf_parser
from .console import run_command
from .db import (
    compute_and_store_summary,
    create_experiment,
    get_connection,
    init_db,
    insert_pair_result,
)
from .osu import DEFAULT_OSU_DIR, run_osu_pair
from .scheduler import schedule_rounds

logger = logging.getLogger("pulsefabric.runner")

# Locate the compiled binary relative to the package
_DEFAULT_BINARY = Path(__file__).resolve().parent.parent / "mpi_fabric_check"

# Supported engine names
ENGINES = ("mpi_fabric_check", "osu")


def _run_single_pair(
    node_a: str,
    node_b: str,
    link_gbps: float,
    binary: str,
    timeout: int,
    extra_args: list[str] | None = None,
    max_retries: int = 3,
    backoff_base: float = 2.0,
    engine: str = "mpi_fabric_check",
    console=None, repeat=1,
) -> dict:
    """Execute one benchmark run between two nodes with retry logic.

    On failure, retries up to *max_retries* times with exponential backoff.
    When *engine* is ``"osu"``, delegates to the OSU module instead.
    """
    if engine == "osu":
        return run_osu_pair(
            node_a, node_b, link_gbps, binary, timeout,
            max_retries=max_retries, backoff_base=backoff_base, console=console, repeat=repeat,
        )

    cmd = [
        "mpirun",
        "--oversubscribe",
        "-np", "2",
        "-H", f"{node_a},{node_b}",
        binary,
        str(link_gbps),
    ]
    if extra_args:
        cmd.extend(extra_args)

    last_error = ""
    for attempt in range(1, max_retries + 1):
        try:
            result = run_command(cmd, timeout, console,
                                 f"{node_a} ↔ {node_b} · run {repeat} · try {attempt}")
            if result.returncode != 0:
                last_error = f"mpirun returned {result.returncode}: {result.stderr[:500]}"
                if attempt < max_retries:
                    time.sleep(backoff_base ** (attempt - 1))
                    continue
                return {
                    "ok": False,
                    "node_a": node_a,
                    "node_b": node_b,
                    "error": last_error,
                    "attempts": attempt,
                }
            parsed = pf_parser.parse_output(result.stdout)
            return {
                "ok": True,
                "node_a": node_a,
                "node_b": node_b,
                "parsed": parsed,
                "attempts": attempt,
            }
        except subprocess.TimeoutExpired:
            last_error = f"Timeout after {timeout}s"
            if attempt < max_retries:
                time.sleep(backoff_base ** (attempt - 1))
                continue
        except Exception as e:
            last_error = str(e)
            if attempt < max_retries:
                time.sleep(backoff_base ** (attempt - 1))
                continue

    return {
        "ok": False,
        "node_a": node_a,
        "node_b": node_b,
        "error": last_error,
        "attempts": max_retries,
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
    msg_sizes: list[int] | None = None,
    engine: str = "mpi_fabric_check",
    job_id: int | None = None,
    console=None,
) -> int:
    """Run a full experiment: all pairs × repeats, store results, return experiment_id.

    If *cancel_event* is set during execution the current round finishes and
    the experiment stops early.  Partial results already stored are kept and
    summarised.

    *engine* selects the benchmark tool: ``"mpi_fabric_check"`` (default) or
    ``"osu"`` (OSU Micro-Benchmarks pt2pt suite).
    """
    if engine == "osu":
        binary = binary or str(DEFAULT_OSU_DIR)
        if not os.path.isdir(binary):
            raise FileNotFoundError(f"OSU pt2pt directory not found: {binary}")
    else:
        binary = binary or str(_DEFAULT_BINARY)
        if not os.path.isfile(binary):
            raise FileNotFoundError(f"Benchmark binary not found: {binary}")

    extra_args: list[str] = []
    if msg_sizes:
        extra_args += ["--sizes", ",".join(str(s) for s in msg_sizes)]

    if len(nodes) < 2 or repeats < 1 or max_parallel < 1:
        raise ValueError("Need two or more nodes, positive repeats and positive parallelism.")
    with closing(get_connection(db_path)) as conn:
        init_db(conn)

        experiment_id = create_experiment(conn, partition, link_gbps, len(nodes), repeats, engine=engine, job_id=job_id)

        rounds = schedule_rounds(nodes)
        total_pairs = sum(len(r) for r in rounds)
        total_runs = total_pairs * repeats
        completed = 0
        failures = 0
        cancelled = False

        with ProcessPoolExecutor(max_workers=min(max_parallel, len(nodes) // 2)) as executor:
            for round_pairs in rounds:
                for repeat in range(1, repeats + 1):
                    if cancel_event and cancel_event.is_set():
                        cancelled = True
                        break

                    futures = {}
                    for node_a, node_b in round_pairs:
                        fut = executor.submit(
                            _run_single_pair, node_a, node_b, link_gbps,
                            binary, timeout, extra_args, engine=engine,
                            console=console, repeat=repeat,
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
                            logger.warning(
                                "FAIL %s ↔ %s run %d: %s",
                                node_a, node_b, repeat, result["error"],
                            )

                        if progress_callback:
                            progress_callback(completed, total_runs, node_a, node_b, repeat, result["ok"])

                if cancelled:
                    break
        compute_and_store_summary(conn, experiment_id)

    if cancelled:
        raise ExperimentCancelled(experiment_id)

    return experiment_id


def adaptive_retest(
    experiment_id: int,
    worst_pct: float = 20.0,
    extra_repeats: int = 10,
    metric: str = "avg_latency",
    max_parallel: int = 12,
    binary: str | None = None,
    db_path: str | None = None,
    timeout: int = 300,
    link_gbps: float = 100.0,
    progress_callback=None,
    cancel_event: threading.Event | None = None,
    engine: str | None = None,
) -> int:
    """Re-test the worst-performing pairs from an existing experiment.

    Identifies the worst *worst_pct* % of pairs by *metric*, then runs
    *extra_repeats* additional tests on just those pairs. Results are
    appended to the same experiment.
    """
    from .db import experiment_busy, get_experiment_by_id, get_pair_summary

    conn = get_connection(db_path)
    init_db(conn)
    exp = get_experiment_by_id(conn, experiment_id)
    if not exp or experiment_busy(conn, experiment_id):
        conn.close()
        raise ValueError("Select an existing experiment that is no longer running.")
    if engine is not None and engine != exp["engine"]:
        conn.close()
        raise ValueError(f"Re-tests must use the original engine ({exp['engine']}).")
    engine = exp["engine"]

    if engine == "osu":
        binary = binary or str(DEFAULT_OSU_DIR)
    else:
        binary = binary or str(_DEFAULT_BINARY)

    summaries = [s for s in get_pair_summary(conn, experiment_id) if s.get(metric) is not None]

    if not summaries:
        conn.close()
        return experiment_id

    # Sort by metric: worst first
    reverse = "latency" in metric  # high latency = worst
    summaries.sort(key=lambda s: s.get(metric, 0) or 0, reverse=reverse)

    # Take worst N%
    import math
    n_worst = max(1, math.ceil(len(summaries) * worst_pct / 100))
    worst_pairs = [(s["node_a"], s["node_b"]) for s in summaries[:n_worst]]

    # Determine next run_number offset
    existing_max = conn.execute(
        "SELECT MAX(run_number) FROM pair_results WHERE experiment_id = ?",
        (experiment_id,),
    ).fetchone()[0] or 0

    total_runs = len(worst_pairs) * extra_repeats
    completed = 0

    for repeat_offset in range(1, extra_repeats + 1):
        if cancel_event and cancel_event.is_set():
            break

        run_num = existing_max + repeat_offset

        with ProcessPoolExecutor(max_workers=min(max_parallel, len(worst_pairs))) as executor:
            futures = {}
            for node_a, node_b in worst_pairs:
                fut = executor.submit(
                    _run_single_pair, node_a, node_b, link_gbps,
                    binary, timeout, engine=engine,
                )
                futures[fut] = (node_a, node_b)

            for fut in as_completed(futures):
                node_a, node_b = futures[fut]
                result = fut.result()
                completed += 1

                if result["ok"]:
                    mid = result["parsed"]["midpoint"]
                    insert_pair_result(
                        conn, experiment_id, node_a, node_b, run_num,
                        mid["latency_us"], mid["uni_gbps"], mid["bidi_gbps"],
                        result["parsed"]["all_sizes"],
                    )

                if progress_callback:
                    progress_callback(completed, total_runs, node_a, node_b, run_num, result.get("ok", False))

    compute_and_store_summary(conn, experiment_id)
    conn.close()
    return experiment_id
