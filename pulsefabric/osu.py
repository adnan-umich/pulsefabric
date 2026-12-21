"""OSU Micro-Benchmarks engine for PulseFabric.

Runs osu_latency, osu_bw, and osu_bibw between two MPI ranks and merges
the results into the same structure the rest of PulseFabric expects
(latency_us, uni_gbps, bidi_gbps per message size).
"""

from __future__ import annotations

import logging
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from .console import run_command

logger = logging.getLogger("pulsefabric.osu")

# Bundled OSU binaries ship inside the pulsefabric package itself.
_BUNDLED_OSU_DIR = Path(__file__).resolve().parent / "osu_benchmarks"

_EXTERNAL_OSU_DIR = Path(
    "/nfs/turbo/arcts-sw-ops/buildtest/benchmarks/osu"
    "/libexec/osu-micro-benchmarks/mpi/pt2pt"
)

DEFAULT_OSU_DIR = (
    _BUNDLED_OSU_DIR if _BUNDLED_OSU_DIR.is_dir() else _EXTERNAL_OSU_DIR
)

MIDPOINT_SIZE = 256  # bytes — representative metric stored in summary

# Matches data rows in OSU output:  "1024    12.34" (ignoring comment/header lines)
_DATA_RE = re.compile(r"^\s*(\d+)\s+([\d.]+)\s*$")


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _parse_osu_table(stdout: str) -> list[dict[str, float]]:
    """Parse the generic 2-column OSU output (size, value)."""
    rows: list[dict[str, float]] = []
    for line in stdout.splitlines():
        m = _DATA_RE.match(line)
        if m:
            rows.append({"size": int(m.group(1)), "value": float(m.group(2))})
    return rows


def _mbps_to_gbps(mbps: float) -> float:
    """Convert MB/s (as reported by OSU) to Gb/s."""
    return mbps * 8.0 / 1000.0


# ---------------------------------------------------------------------------
# Single-benchmark runner
# ---------------------------------------------------------------------------

def _run_osu_bench(
    benchmark: str,
    node_a: str,
    node_b: str,
    osu_dir: str,
    timeout: int,
    msg_range: str | None = None,
    max_retries: int = 3,
    backoff_base: float = 2.0,
    console=None, repeat=1,
) -> dict:
    """Run one OSU benchmark binary between two nodes.

    Returns {"ok": True, "rows": [...]} on success or {"ok": False, "error": ...}.
    """
    binary = str(Path(osu_dir) / benchmark)
    cmd = [
        "mpirun",
        "--oversubscribe",
        "-np", "2",
        "-H", f"{node_a},{node_b}",
        binary,
    ]
    if msg_range:
        cmd += ["-m", msg_range]

    last_error = ""
    for attempt in range(1, max_retries + 1):
        try:
            result = run_command(
                cmd, timeout, console,
                f"{node_a} ↔ {node_b} · run {repeat} · {benchmark} · try {attempt}",
            )
            if result.returncode != 0:
                last_error = (
                    f"{benchmark} returned {result.returncode}: "
                    f"{result.stderr[:500]}"
                )
                if attempt < max_retries:
                    time.sleep(backoff_base ** (attempt - 1))
                    continue
                return {"ok": False, "error": last_error, "attempts": attempt}

            rows = _parse_osu_table(result.stdout)
            if not rows:
                last_error = f"No data rows in {benchmark} output"
                if attempt < max_retries:
                    time.sleep(backoff_base ** (attempt - 1))
                    continue
                return {"ok": False, "error": last_error, "attempts": attempt}

            return {"ok": True, "rows": rows, "attempts": attempt}

        except subprocess.TimeoutExpired:
            last_error = f"{benchmark} timed out after {timeout}s"
            if attempt < max_retries:
                time.sleep(backoff_base ** (attempt - 1))
                continue
        except Exception as e:
            last_error = str(e)
            if attempt < max_retries:
                time.sleep(backoff_base ** (attempt - 1))
                continue

    return {"ok": False, "error": last_error, "attempts": max_retries}


# ---------------------------------------------------------------------------
# Combined pair runner  (drop-in replacement for _run_single_pair)
# ---------------------------------------------------------------------------

def run_osu_pair(
    node_a: str,
    node_b: str,
    link_gbps: float,
    osu_dir: str,
    timeout: int,
    max_retries: int = 3,
    backoff_base: float = 2.0,
    console=None, repeat=1,
) -> dict:
    """Run all three OSU pt2pt benchmarks and merge into unified result dict.

    The return format mirrors what ``runner._run_single_pair`` produces so
    that ``run_experiment`` can consume it identically:

        {
            "ok": True/False,
            "node_a": ..., "node_b": ...,
            "parsed": {
                "midpoint": {"size":256, "latency_us":…, "uni_gbps":…, "bidi_gbps":…},
                "all_sizes": [{"size":…, "latency_us":…, "uni_gbps":…, "bidi_gbps":…}, ...],
                "peak_uni_gbps": …,
                "peak_bidi_gbps": …,
                "min_latency_us": …,
            },
            "attempts": …,
        }
    """
    base = {"node_a": node_a, "node_b": node_b}

    # Run all three benchmarks sequentially (they must not collide on the same nodes)
    lat_result = _run_osu_bench(
        "osu_latency", node_a, node_b, osu_dir, timeout,
        max_retries=max_retries, backoff_base=backoff_base, console=console, repeat=repeat,
    )
    if not lat_result["ok"]:
        return {**base, "ok": False, "error": f"osu_latency: {lat_result['error']}",
                "attempts": lat_result["attempts"]}

    bw_result = _run_osu_bench(
        "osu_bw", node_a, node_b, osu_dir, timeout,
        max_retries=max_retries, backoff_base=backoff_base, console=console, repeat=repeat,
    )
    if not bw_result["ok"]:
        return {**base, "ok": False, "error": f"osu_bw: {bw_result['error']}",
                "attempts": bw_result["attempts"]}

    bibw_result = _run_osu_bench(
        "osu_bibw", node_a, node_b, osu_dir, timeout,
        max_retries=max_retries, backoff_base=backoff_base, console=console, repeat=repeat,
    )
    if not bibw_result["ok"]:
        return {**base, "ok": False, "error": f"osu_bibw: {bibw_result['error']}",
                "attempts": bibw_result["attempts"]}

    # Build lookup dicts keyed by message size
    lat_map = {int(r["size"]): r["value"] for r in lat_result["rows"]}
    bw_map = {int(r["size"]): r["value"] for r in bw_result["rows"]}
    bibw_map = {int(r["size"]): r["value"] for r in bibw_result["rows"]}

    # Merge on the intersection of sizes present in all three
    common_sizes = sorted(set(lat_map) & set(bw_map) & set(bibw_map))
    if not common_sizes:
        return {**base, "ok": False,
                "error": "No common message sizes across the three benchmarks",
                "attempts": max(lat_result["attempts"],
                                bw_result["attempts"],
                                bibw_result["attempts"])}

    all_sizes: list[dict[str, float]] = []
    midpoint: dict[str, float] | None = None

    for sz in common_sizes:
        row = {
            "size": sz,
            "latency_us": lat_map[sz],
            "uni_gbps": _mbps_to_gbps(bw_map[sz]),
            "bidi_gbps": _mbps_to_gbps(bibw_map[sz]),
        }
        all_sizes.append(row)
        if sz == MIDPOINT_SIZE:
            midpoint = row

    # If exact 256 B midpoint is missing, pick the nearest size
    if midpoint is None:
        nearest = min(all_sizes, key=lambda r: abs(r["size"] - MIDPOINT_SIZE))
        midpoint = nearest
        logger.info(
            "OSU midpoint %dB missing; using %dB instead", MIDPOINT_SIZE, nearest["size"]
        )

    total_attempts = (lat_result["attempts"]
                      + bw_result["attempts"]
                      + bibw_result["attempts"])

    return {
        **base,
        "ok": True,
        "parsed": {
            "midpoint": midpoint,
            "all_sizes": all_sizes,
            "peak_uni_gbps": max(r["uni_gbps"] for r in all_sizes),
            "peak_bidi_gbps": max(r["bidi_gbps"] for r in all_sizes),
            "min_latency_us": min(r["latency_us"] for r in all_sizes),
        },
        "attempts": total_attempts,
    }
