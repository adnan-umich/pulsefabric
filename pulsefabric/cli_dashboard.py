"""Terminal-based dashboard for PulseFabric — no web server required.

Provides summary, heatmap, stats, and pair drill-down views rendered
entirely in the terminal using Unicode box-drawing and ANSI colours.
"""

from __future__ import annotations

import math
import sys
from typing import Sequence

import click
import numpy as np

from .db import (
    get_connection,
    get_experiment_by_id,
    get_experiments,
    get_nodes_for_experiment,
    get_pair_runs,
    get_pair_summary,
    init_db,
)
from .health import compute_health_score, format_health_badge

# ── ANSI helpers ──────────────────────────────────────────────────────

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"


def _fg(r: int, g: int, b: int) -> str:
    return f"\033[38;2;{r};{g};{b}m"


def _bg(r: int, g: int, b: int) -> str:
    return f"\033[48;2;{r};{g};{b}m"


_GRADE_COLOURS = {
    "A": _fg(39, 174, 96),
    "B": _fg(46, 204, 113),
    "C": _fg(243, 156, 18),
    "D": _fg(230, 126, 34),
    "F": _fg(231, 76, 60),
}


# ── Colour ramps ─────────────────────────────────────────────────────

def _lerp(a: tuple, b: tuple, t: float) -> tuple:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


# Green → Yellow → Red
_RAMP = [
    (0.0, (39, 174, 96)),
    (0.5, (241, 196, 15)),
    (1.0, (231, 76, 60)),
]


def _colour_for_fraction(frac: float) -> tuple[int, int, int]:
    """Return (r, g, b) for a value in [0, 1]."""
    frac = max(0.0, min(1.0, frac))
    for i in range(len(_RAMP) - 1):
        t0, c0 = _RAMP[i]
        t1, c1 = _RAMP[i + 1]
        if frac <= t1:
            local_t = (frac - t0) / (t1 - t0) if t1 != t0 else 0
            return _lerp(c0, c1, local_t)
    return _RAMP[-1][1]


# ── Metric helpers ───────────────────────────────────────────────────

_METRIC_LABELS = {
    "avg_latency": "Latency (µs)",
    "avg_uni": "Uni BW (Gb/s)",
    "avg_bidi": "Bidi BW (Gb/s)",
}


def _higher_is_worse(metric: str) -> bool:
    """Return True if larger values indicate worse performance."""
    return "latency" in metric


# ── list-experiments ─────────────────────────────────────────────────

def list_experiments_table(db_path: str, partition: str | None) -> None:
    conn = get_connection(db_path)
    init_db(conn)
    experiments = get_experiments(conn, partition)

    if not experiments:
        click.echo("No experiments found.")
        conn.close()
        return

    # Compute health for each experiment
    rows = []
    for exp in experiments:
        summaries = get_pair_summary(conn, exp["id"])
        hs = compute_health_score(summaries, exp["link_gbps"])
        rows.append((exp, hs))

    conn.close()

    hdr = f"{'ID':>4}  {'Timestamp':<20}  {'Partition':<12}  {'Nodes':>5}  {'Reps':>4}  {'Link':>6}  {'Engine':<18}  {'Health':>7}"
    click.echo(f"\n{_BOLD}{hdr}{_RESET}")
    click.echo("─" * len(hdr))
    for exp, hs in rows:
        eng = exp.get("engine", "mpi_fabric_check")
        gc = _GRADE_COLOURS.get(hs.grade, "")
        click.echo(
            f"{exp['id']:>4}  {exp['timestamp'][:19]:<20}  {exp['partition']:<12}  "
            f"{exp['num_nodes']:>5}  {exp['repeats']:>4}  {exp['link_gbps']:>5.0f}G  {eng:<18}  "
            f"{gc}{_BOLD}{hs.score:>3}/100 ({hs.grade}){_RESET}"
        )
    click.echo()


# ── summary ──────────────────────────────────────────────────────────

def show_summary(db_path: str, experiment_id: int, link_rate: float | None) -> None:
    conn = get_connection(db_path)
    init_db(conn)
    exp = get_experiment_by_id(conn, experiment_id)
    if not exp:
        click.echo(f"Experiment #{experiment_id} not found.", err=True)
        conn.close()
        sys.exit(1)

    summaries = get_pair_summary(conn, experiment_id)
    nodes = get_nodes_for_experiment(conn, experiment_id)
    conn.close()

    link_gbps = link_rate if link_rate is not None else exp["link_gbps"]
    hs = compute_health_score(summaries, link_gbps)
    badge = format_health_badge(hs)

    gc = _GRADE_COLOURS.get(hs.grade, "")
    click.echo(f"\n{_BOLD}Experiment #{experiment_id}{_RESET}")
    click.echo(f"  Partition : {exp['partition']}")
    click.echo(f"  Timestamp : {exp['timestamp']}")
    click.echo(f"  Engine    : {exp.get('engine', 'mpi_fabric_check')}")
    click.echo(f"  Nodes     : {exp['num_nodes']}   Repeats: {exp['repeats']}   Link: {link_gbps:.0f} Gb/s")
    click.echo(f"  Pairs     : {hs.pair_count}")
    click.echo(f"  Health    : {gc}{_BOLD}{hs.score}/100 ({hs.grade}){_RESET}")
    click.echo()

    # Breakdown
    d = hs.details
    click.echo(f"  {_DIM}Latency score   : {d['lat_score']:.1f}/100  (weight 30%){_RESET}")
    click.echo(f"  {_DIM}Uni BW effic.   : {d['uni_eff']:.1f}/100  (weight 25%){_RESET}")
    click.echo(f"  {_DIM}Bidi BW effic.  : {d['bidi_eff']:.1f}/100  (weight 20%){_RESET}")
    click.echo(f"  {_DIM}Consistency     : {d['consistency']:.1f}/100  (weight 15%){_RESET}")
    click.echo(f"  {_DIM}Outlier score   : {d['outlier_score']:.1f}/100  (weight 10%){_RESET}")
    click.echo()

    # Quick stats per metric
    for metric, label in _METRIC_LABELS.items():
        vals = [s[metric] for s in summaries if s.get(metric) is not None]
        if not vals:
            continue
        a = np.asarray(vals)
        click.echo(f"  {_BOLD}{label}{_RESET}")
        click.echo(
            f"    mean={a.mean():.2f}  std={a.std():.2f}  "
            f"min={a.min():.2f}  max={a.max():.2f}  "
            f"p5={np.percentile(a,5):.2f}  p95={np.percentile(a,95):.2f}"
        )
    click.echo()


# ── heatmap ──────────────────────────────────────────────────────────

def show_heatmap(
    db_path: str,
    experiment_id: int,
    metric: str,
    max_nodes: int,
) -> None:
    conn = get_connection(db_path)
    init_db(conn)
    exp = get_experiment_by_id(conn, experiment_id)
    if not exp:
        click.echo(f"Experiment #{experiment_id} not found.", err=True)
        conn.close()
        sys.exit(1)

    nodes = get_nodes_for_experiment(conn, experiment_id)
    summaries = get_pair_summary(conn, experiment_id)
    conn.close()

    if not summaries:
        click.echo("No pair data for this experiment.")
        return

    # Build lookup
    pair_val: dict[tuple[str, str], float] = {}
    for s in summaries:
        v = s.get(metric)
        if v is not None:
            pair_val[(s["node_a"], s["node_b"])] = v
            pair_val[(s["node_b"], s["node_a"])] = v

    # Truncate if too many nodes
    truncated = False
    if len(nodes) > max_nodes:
        nodes = nodes[:max_nodes]
        truncated = True

    n = len(nodes)
    vals = [v for v in pair_val.values()]
    if not vals:
        click.echo("No data for metric.")
        return

    vmin, vmax = min(vals), max(vals)
    vrange = vmax - vmin if vmax != vmin else 1.0

    label = _METRIC_LABELS.get(metric, metric)
    worse_high = _higher_is_worse(metric)

    click.echo(f"\n{_BOLD}Heatmap: {label}  (Experiment #{experiment_id}){_RESET}")
    if truncated:
        click.echo(f"  {_DIM}(showing first {max_nodes} of {exp['num_nodes']} nodes){_RESET}")

    # Shorten node names for compact display
    # Find common prefix to strip
    if n > 0:
        prefix_len = 0
        shortest = min(len(nd) for nd in nodes)
        for i in range(shortest):
            if all(nd[i] == nodes[0][i] for nd in nodes):
                prefix_len = i + 1
            else:
                break
        # Keep at least 3 chars after stripping
        if prefix_len > 0 and all(len(nd) - prefix_len >= 2 for nd in nodes):
            short = [nd[prefix_len:] for nd in nodes]
        else:
            short = list(nodes)
    else:
        short = []

    col_w = max(len(s) for s in short) + 1 if short else 4

    # Header row
    header = " " * (col_w + 1)
    for s in short:
        header += s.rjust(col_w)
    click.echo(header)

    # Unicode block chars for heat: ░ ▒ ▓ █
    _BLOCKS = " ░▒▓█"

    for i, row_node in enumerate(nodes):
        line = short[i].rjust(col_w) + " "
        for j, col_node in enumerate(nodes):
            if i == j:
                line += f"{_DIM}{'·'.center(col_w)}{_RESET}"
            else:
                v = pair_val.get((row_node, col_node))
                if v is None:
                    line += " " * col_w
                else:
                    frac = (v - vmin) / vrange
                    if not worse_high:
                        frac = 1.0 - frac  # invert so worse is red
                    r, g, b = _colour_for_fraction(frac)
                    block_idx = min(4, int(frac * 4.99))
                    ch = _BLOCKS[block_idx]
                    line += f"{_bg(r, g, b)} {ch} {_RESET}" + " " * max(0, col_w - 3)
        click.echo(line)

    # Legend
    click.echo()
    legend = "  "
    for i in range(11):
        frac = i / 10
        r, g, b = _colour_for_fraction(frac)
        legend += f"{_bg(r, g, b)}  {_RESET}"
    if worse_high:
        click.echo(f"  {_DIM}best{_RESET}{legend}{_DIM}worst{_RESET}  ({vmin:.2f} → {vmax:.2f})")
    else:
        click.echo(f"  {_DIM}worst{_RESET}{legend}{_DIM}best{_RESET}  ({vmin:.2f} → {vmax:.2f})")
    click.echo()


# ── worst/best pairs ────────────────────────────────────────────────

def show_pairs(
    db_path: str,
    experiment_id: int,
    metric: str,
    top_n: int,
    worst: bool,
) -> None:
    conn = get_connection(db_path)
    init_db(conn)
    exp = get_experiment_by_id(conn, experiment_id)
    if not exp:
        click.echo(f"Experiment #{experiment_id} not found.", err=True)
        conn.close()
        sys.exit(1)

    summaries = get_pair_summary(conn, experiment_id)
    conn.close()

    if not summaries:
        click.echo("No pair data.")
        return

    reverse = _higher_is_worse(metric) if worst else not _higher_is_worse(metric)
    ranked = sorted(
        [s for s in summaries if s.get(metric) is not None],
        key=lambda s: s[metric],
        reverse=reverse,
    )[:top_n]

    direction = "worst" if worst else "best"
    label = _METRIC_LABELS.get(metric, metric)
    click.echo(f"\n{_BOLD}Top {top_n} {direction} pairs by {label}  (Experiment #{experiment_id}){_RESET}\n")

    hdr = f"{'#':>3}  {'Node A':<20}  {'Node B':<20}  {'Avg Lat(µs)':>12}  {'Avg Uni(Gb/s)':>14}  {'Avg Bidi(Gb/s)':>15}  {'Std Lat':>8}"
    click.echo(hdr)
    click.echo("─" * len(hdr))

    for i, s in enumerate(ranked, 1):
        click.echo(
            f"{i:>3}  {s['node_a']:<20}  {s['node_b']:<20}  "
            f"{s.get('avg_latency', 0):>12.2f}  {s.get('avg_uni', 0):>14.2f}  "
            f"{s.get('avg_bidi', 0):>15.2f}  {s.get('std_latency', 0):>8.2f}"
        )
    click.echo()


# ── pair drill-down ──────────────────────────────────────────────────

def show_pair_detail(
    db_path: str,
    experiment_id: int,
    node_a: str,
    node_b: str,
) -> None:
    conn = get_connection(db_path)
    init_db(conn)
    exp = get_experiment_by_id(conn, experiment_id)
    if not exp:
        click.echo(f"Experiment #{experiment_id} not found.", err=True)
        conn.close()
        sys.exit(1)

    runs = get_pair_runs(conn, experiment_id, node_a, node_b)
    if not runs:
        # try reversed order
        runs = get_pair_runs(conn, experiment_id, node_b, node_a)
        if runs:
            node_a, node_b = node_b, node_a

    conn.close()

    if not runs:
        click.echo(f"No results for {node_a} ↔ {node_b} in experiment #{experiment_id}.", err=True)
        sys.exit(1)

    click.echo(f"\n{_BOLD}Pair detail: {node_a} ↔ {node_b}  (Experiment #{experiment_id}){_RESET}\n")

    hdr = f"{'Run':>4}  {'Latency(µs)':>12}  {'Uni(Gb/s)':>10}  {'Bidi(Gb/s)':>11}"
    click.echo(hdr)
    click.echo("─" * len(hdr))

    lats, unis, bidis = [], [], []
    for r in runs:
        lat = r.get("latency_us")
        uni = r.get("uni_gbps")
        bidi = r.get("bidi_gbps")
        if lat is not None:
            lats.append(lat)
        if uni is not None:
            unis.append(uni)
        if bidi is not None:
            bidis.append(bidi)
        lat_s = f"{lat:>12.2f}" if lat is not None else f"{'—':>12}"
        uni_s = f"{uni:>10.2f}" if uni is not None else f"{'—':>10}"
        bidi_s = f"{bidi:>11.2f}" if bidi is not None else f"{'—':>11}"
        click.echo(f"{r['run_number']:>4}  {lat_s}  {uni_s}  {bidi_s}")

    click.echo("─" * len(hdr))

    def _stat_line(name, vals):
        if not vals:
            return
        a = np.asarray(vals)
        click.echo(f"  {name}: mean={a.mean():.2f}  std={a.std():.2f}  min={a.min():.2f}  max={a.max():.2f}")

    _stat_line("Latency(µs)", lats)
    _stat_line("Uni(Gb/s)  ", unis)
    _stat_line("Bidi(Gb/s) ", bidis)
    click.echo()
