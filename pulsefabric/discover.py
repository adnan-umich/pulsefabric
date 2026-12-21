"""Discover nodes in a Slurm partition via sinfo."""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict

from .console import run_command


def expand_hostlist(hostlist: str) -> list[str]:
    """Expand Slurm bracket notation like gl[1700-1713,1715-1723] into individual hostnames."""
    m = re.match(r"^([a-zA-Z]+)\[(.+)\]$", hostlist)
    if not m:
        return [hostlist]

    prefix = m.group(1)
    ranges_str = m.group(2)
    nodes: list[str] = []
    for part in ranges_str.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            width = len(lo)  # preserve zero-padding
            for num in range(int(lo), int(hi) + 1):
                nodes.append(f"{prefix}{str(num).zfill(width)}")
        else:
            nodes.append(f"{prefix}{part}")
    return nodes


def discover_nodes(partition: str, console=None) -> list[str]:
    """Query sinfo and return sorted list of usable nodes in the partition.

    A node is usable if its state contains 'idle' or 'mix' (not down/drain/alloc).
    """
    result = run_command(
        ["sinfo", "-p", partition, "-h", "-N", "-o", "%N %t"],
        console=console, source="discovery",
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"sinfo failed: {result.stderr.strip()}")

    seen: set[str] = set()
    nodes: list[str] = []

    for line in result.stdout.strip().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        hostname, state = parts[0], parts[1]
        # Accept idle, mix, and their * variants (e.g. idle*, mix*)
        if not re.match(r"^(idle|mix)", state):
            continue
        # sinfo -N lists one node per line; no bracket expansion needed
        if hostname not in seen:
            seen.add(hostname)
            nodes.append(hostname)

    nodes.sort()
    return nodes


def sample_nodes(
    nodes: list[str],
    percent: float = 100.0,
    seed: int | None = None,
) -> list[str]:
    """Return a random subset of *nodes* based on *percent* coverage (1–100).

    Always returns at least 2 nodes (the minimum for a pair test).
    The list is sorted for deterministic pair ordering.
    """
    if percent >= 100.0:
        return sorted(nodes)
    if percent <= 0.0:
        raise ValueError("--sample must be between 1 and 100")

    k = max(2, math.ceil(len(nodes) * percent / 100.0))
    k = min(k, len(nodes))  # can't sample more than available

    rng = random.Random(seed)
    sampled = rng.sample(sorted(nodes), k)
    return sorted(sampled)


def stratified_sample(
    nodes: list[str],
    topo: dict[str, str],
    percent: float = 100.0,
    seed: int | None = None,
) -> list[str]:
    """Sample nodes proportionally across racks.

    Each rack contributes ceil(rack_size * percent / 100) nodes,
    guaranteeing both intra-rack and inter-rack coverage.
    Always returns at least 2 nodes.
    """
    if percent >= 100.0:
        return sorted(nodes)
    if percent <= 0.0:
        raise ValueError("--sample must be between 1 and 100")

    rng = random.Random(seed)

    # group nodes by rack
    racks: dict[str, list[str]] = defaultdict(list)
    for nd in sorted(nodes):
        rack = topo.get(nd, "unknown")
        racks[rack].append(nd)

    sampled: list[str] = []
    for rack_nodes in racks.values():
        k = max(1, math.ceil(len(rack_nodes) * percent / 100.0))
        k = min(k, len(rack_nodes))
        sampled.extend(rng.sample(rack_nodes, k))

    # ensure minimum 2 nodes
    if len(sampled) < 2 and len(nodes) >= 2:
        remaining = [n for n in nodes if n not in sampled]
        needed = 2 - len(sampled)
        sampled.extend(rng.sample(remaining, min(needed, len(remaining))))

    return sorted(set(sampled))


def expand_nodelist_string(nodelist_str: str) -> list[str]:
    """Expand a comma-separated sinfo NODELIST field which may contain bracket notation.

    Example: 'gl[1700-1713,1715-1723],gl1714' → list of all individual hostnames.
    """
    all_nodes: list[str] = []
    # Split carefully — commas inside brackets should not split
    tokens: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in nodelist_str:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        elif ch == "," and depth == 0:
            tokens.append("".join(current))
            current = []
            continue
        current.append(ch)
    if current:
        tokens.append("".join(current))

    for token in tokens:
        all_nodes.extend(expand_hostlist(token.strip()))

    return sorted(set(all_nodes))
