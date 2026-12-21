"""Pair-level comparisons. Each experiment contributes at most one value per link."""
from collections import defaultdict
from math import isfinite
from statistics import fmean

from .db import get_experiment_by_id, get_experiments, get_pair_summary

HISTORY = "history"


def compare(conn, a, b, metric):
    if metric not in ("avg_latency", "avg_uni", "avg_bidi"):
        raise ValueError("Choose a valid metric.")
    first = get_experiment_by_id(conn, a)
    other = first if b == HISTORY else get_experiment_by_id(conn, b)
    if not first or not other or a == b:
        raise ValueError("Choose two different experiments or a historical baseline.")
    if first["engine"] != other["engine"]:
        raise ValueError("Choose experiments with the same benchmark engine.")

    sides = [defaultdict(dict), defaultdict(dict)]
    experiments = get_experiments(conn) if b == HISTORY else [first, other]
    provisional = set()
    for exp in experiments:
        if exp["engine"] != first["engine"]:
            continue
        eid = exp["id"]
        for row in get_pair_summary(conn, eid):
            x, y, value = row["node_a"], row["node_b"], row[metric]
            if x == y:
                continue
            key = tuple(sorted((x, y)))
            values = sides[eid != a][key]
            if value is not None and isfinite(value):
                values.setdefault(eid, value)
                if row.get("provisional"):
                    provisional.add(key)

    left, right = sides
    rows = []
    for x, y in sorted(left.keys() & right.keys()):
        av, bv = left[x, y], right[x, y]
        if not av or not bv:
            continue
        va, vb = fmean(av.values()), fmean(bv.values())
        delta = vb - va
        change = -delta if metric == "avg_latency" else delta
        rows.append(dict(node_a=x, node_b=y, a=va, b=vb, samples_b=len(bv),
                         provisional=(x, y) in provisional, delta=delta, percent=100 * delta / abs(va) if va else None,
                         outcome="Improved" if change > 0 else "Degraded" if change < 0 else "Unchanged"))
    rows.sort(key=lambda r: r["delta"], reverse=metric == "avg_latency")
    nodes_a, nodes_b = ({node for pair in side for node in pair} for side in sides)
    return dict(engine=first["engine"], rows=rows, shared_nodes=len(nodes_a & nodes_b),
                only_a=len(left.keys() - right.keys()),
                only_b=len(right.keys() - left.keys()),
                missing=len(left.keys() & right.keys()) - len(rows))
