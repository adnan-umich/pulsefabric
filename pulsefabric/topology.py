"""Rack and switch topology discovery for Slurm clusters.

Provides functions to discover node-to-rack mappings via ``scontrol``,
load user-supplied topology files, and classify pairs as intra-rack
or inter-rack.

Discovery order:
  1. User-supplied JSON file (``--topo-file``)
  2. ``scontrol show topology`` (parses SwitchName → Nodes)
  3. ``scontrol show node`` (looks for rack= annotations in Comment/Extra)
  4. Empty dict — all nodes show as *unknown* (no guessing)
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from .discover import expand_hostlist


def discover_topology(partition: str | None = None) -> dict[str, str]:
    """Build hostname → rack mapping from Slurm.

    Tries ``scontrol show topology`` first (most reliable), then falls
    back to per-node annotation fields.  Never guesses from hostnames.
    """
    # --- Strategy 1: scontrol show topology ---
    mapping = _topology_from_switches()
    if mapping:
        return mapping

    # --- Strategy 2: per-node Comment/Extra annotation ---
    mapping = _topology_from_node_annotations()
    return mapping  # may be empty — that's fine


def _topology_from_switches() -> dict[str, str]:
    """Parse ``scontrol show topology`` output.

    Example output lines::

        SwitchName=leaf01 Level=0 Nodes=node[001-024]
        SwitchName=spine01 Level=1 Switches=leaf[01-04]

    We only care about Level=0 (leaf) switches that list Nodes.
    Each leaf switch name becomes the rack label.
    """
    cmd = ["scontrol", "show", "topology"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        return {}

    if result.returncode != 0:
        return {}

    mapping: dict[str, str] = {}
    for block in result.stdout.strip().split("\n\n"):
        attrs: dict[str, str] = {}
        for line in block.strip().splitlines():
            for token in line.split():
                if "=" in token:
                    k, _, v = token.partition("=")
                    attrs[k] = v

        switch_name = attrs.get("SwitchName", "")
        nodes_str = attrs.get("Nodes")
        if not switch_name or not nodes_str:
            continue

        # Expand hostname notation
        for node in expand_hostlist(nodes_str):
            mapping[node] = switch_name

    return mapping


def _topology_from_node_annotations() -> dict[str, str]:
    """Scan ``scontrol show node`` for explicit rack= annotations."""
    cmd = ["scontrol", "show", "node", "--oneliner"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        return {}

    if result.returncode != 0:
        return {}

    mapping: dict[str, str] = {}
    for line in result.stdout.strip().splitlines():
        attrs = _parse_scontrol_line(line)
        name = attrs.get("NodeName", "")
        if not name:
            continue

        for field in ("Comment", "Extra"):
            val = attrs.get(field, "")
            m = re.search(r"rack[=: ]*(\S+)", val, re.IGNORECASE)
            if m:
                mapping[name] = m.group(1)
                break

    return mapping


def load_topology_file(path: str | Path) -> dict[str, str]:
    """Load a user-provided JSON topology file.

    Expected format::

        {
            "gl1700": "rack-01",
            "gl1701": "rack-01",
            "gl1710": "rack-02",
            ...
        }
    """
    p = Path(path)
    if not p.exists():
        return {}
    with p.open() as f:
        data = json.load(f)
    return {str(k): str(v) for k, v in data.items()}


def get_topology(partition: str | None = None, topo_file: str | None = None) -> dict[str, str]:
    """Return hostname → rack mapping.  Prefers user file, falls back to scontrol."""
    if topo_file:
        topo = load_topology_file(topo_file)
        if topo:
            return topo
    return discover_topology(partition)


def classify_pairs(
    pairs: list[tuple[str, str]],
    topo: dict[str, str],
) -> dict[str, list[tuple[str, str]]]:
    """Split pairs into ``intra`` (same rack) and ``inter`` (different rack) groups."""
    result: dict[str, list[tuple[str, str]]] = {"intra": [], "inter": [], "unknown": []}
    for a, b in pairs:
        ra, rb = topo.get(a), topo.get(b)
        if ra is None or rb is None:
            result["unknown"].append((a, b))
        elif ra == rb:
            result["intra"].append((a, b))
        else:
            result["inter"].append((a, b))
    return result


def nodes_by_rack(topo: dict[str, str]) -> dict[str, list[str]]:
    """Invert topology: rack → sorted list of nodes."""
    racks: dict[str, list[str]] = defaultdict(list)
    for node, rack in topo.items():
        racks[rack].append(node)
    for v in racks.values():
        v.sort()
    return dict(sorted(racks.items()))


def rack_for_node(node: str, topo: dict[str, str]) -> str:
    """Return rack label for a node, or 'unknown'."""
    return topo.get(node, "unknown")


# ── internal helpers ──────────────────────────────────────────────────

def _parse_scontrol_line(line: str) -> dict[str, str]:
    """Parse a single scontrol --oneliner record into key=value pairs."""
    attrs: dict[str, str] = {}
    for token in line.split():
        if "=" in token:
            k, _, v = token.partition("=")
            attrs[k] = v
    return attrs


def _expand_topology_nodes(nodelist: str) -> list[str]:
    """Expand a Slurm-style nodelist from topology output.

    Falls back to expand_hostlist but handles comma-separated groups too.
    """
    # Handle comma-separated groups with bracket notation
    all_nodes: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in nodelist:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        elif ch == "," and depth == 0:
            all_nodes.extend(expand_hostlist("".join(current).strip()))
            current = []
            continue
        current.append(ch)
    if current:
        all_nodes.extend(expand_hostlist("".join(current).strip()))
    return sorted(set(all_nodes))
