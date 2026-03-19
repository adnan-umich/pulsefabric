"""Parse mpi_fabric_check stdout into structured data."""

from __future__ import annotations

import re
from typing import Any

# Matches lines in the per-message-size table, e.g.:
#     256            1.702              6.361              2.431
_ROW_RE = re.compile(
    r"^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$"
)

MIDPOINT_SIZE = 256  # bytes — the size we record as the representative metric


def parse_output(stdout: str) -> dict[str, Any]:
    """Parse mpi_fabric_check output.

    Returns:
        {
            "midpoint": {"size": 256, "latency_us": ..., "uni_gbps": ..., "bidi_gbps": ...},
            "all_sizes": [ {"size": ..., "latency_us": ..., "uni_gbps": ..., "bidi_gbps": ...}, ... ],
            "peak_uni_gbps": ...,
            "peak_bidi_gbps": ...,
            "min_latency_us": ...,
        }
    """
    all_sizes: list[dict[str, float]] = []
    midpoint: dict[str, float] | None = None

    for line in stdout.splitlines():
        m = _ROW_RE.match(line)
        if not m:
            continue
        row = {
            "size": int(m.group(1)),
            "latency_us": float(m.group(2)),
            "uni_gbps": float(m.group(3)),
            "bidi_gbps": float(m.group(4)),
        }
        all_sizes.append(row)
        if row["size"] == MIDPOINT_SIZE:
            midpoint = row

    if not all_sizes:
        raise ValueError("No per-size results found in mpi_fabric_check output")

    if midpoint is None:
        raise ValueError(f"No row for {MIDPOINT_SIZE}B found in output")

    return {
        "midpoint": midpoint,
        "all_sizes": all_sizes,
        "peak_uni_gbps": max(r["uni_gbps"] for r in all_sizes),
        "peak_bidi_gbps": max(r["bidi_gbps"] for r in all_sizes),
        "min_latency_us": min(r["latency_us"] for r in all_sizes),
    }
