"""Predictive fabric failure analysis using linear regression.

Uses historical pair data to predict which pairs are trending towards
failure thresholds. No external ML dependencies — uses numpy for
simple linear regression forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .db import get_connection, get_pair_summary, get_experiments, get_pair_history, init_db


@dataclass
class PairPrediction:
    """Prediction for a single node pair."""
    node_a: str
    node_b: str
    metric: str
    current_value: float
    predicted_value: float
    experiments_ahead: int
    slope: float
    r_squared: float
    risk_level: str  # "low", "medium", "high", "critical"


def _linear_predict(values: list[float], steps_ahead: int = 3) -> tuple[float, float, float]:
    """Fit linear regression and predict future value.

    Returns (predicted_value, slope, r_squared).
    """
    if len(values) < 2:
        return values[-1] if values else 0.0, 0.0, 0.0

    x = np.arange(len(values), dtype=float)
    y = np.asarray(values, dtype=float)

    n = len(x)
    sx, sy = x.sum(), y.sum()
    sxx = (x * x).sum()
    sxy = (x * y).sum()
    denom = n * sxx - sx * sx
    if denom == 0:
        return float(y[-1]), 0.0, 0.0

    slope = float((n * sxy - sx * sy) / denom)
    intercept = float((sy - slope * sx) / n)

    # R-squared
    y_pred = slope * x + intercept
    ss_res = float(((y - y_pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r_sq = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    predicted = slope * (n - 1 + steps_ahead) + intercept
    return float(predicted), slope, max(0.0, r_sq)


def predict_failures(
    db_path: str | None = None,
    metric: str = "avg_latency",
    steps_ahead: int = 3,
    min_history: int = 3,
    latency_threshold: float = 75.0,
    bw_threshold_pct: float = 75.0,
    link_gbps: float = 100.0,
) -> list[PairPrediction]:
    """Analyze all pairs across all experiments and predict which are trending badly.

    Args:
        db_path: Database path.
        metric: Metric to analyze.
        steps_ahead: How many experiments ahead to predict.
        min_history: Minimum data points needed for prediction.
        latency_threshold: Latency (µs) above which a pair is "failing".
        bw_threshold_pct: BW percentage of link_gbps below which a pair is "failing".
        link_gbps: Reference link speed for BW threshold.

    Returns:
        List of PairPrediction objects, sorted by risk (highest first).
    """
    conn = get_connection(db_path)
    init_db(conn)
    experiments = get_experiments(conn)
    if len(experiments) < min_history:
        conn.close()
        return []

    # Collect all unique pairs from the most recent experiment
    latest_eid = experiments[0]["id"]
    summaries = get_pair_summary(conn, latest_eid)
    pairs = [(s["node_a"], s["node_b"]) for s in summaries]

    predictions: list[PairPrediction] = []

    for node_a, node_b in pairs:
        history = get_pair_history(conn, node_a, node_b, engine=experiments[0]["engine"])
        values = [h[metric] for h in history if h.get(metric) is not None]

        if len(values) < min_history:
            continue

        predicted, slope, r_sq = _linear_predict(values, steps_ahead)
        current = values[-1]

        # Determine risk level
        risk = _assess_risk(
            metric, current, predicted, slope, r_sq,
            latency_threshold, bw_threshold_pct, link_gbps,
        )

        predictions.append(PairPrediction(
            node_a=node_a, node_b=node_b,
            metric=metric,
            current_value=current,
            predicted_value=predicted,
            experiments_ahead=steps_ahead,
            slope=slope,
            r_squared=r_sq,
            risk_level=risk,
        ))

    conn.close()

    # Sort by risk (critical first)
    risk_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    predictions.sort(key=lambda p: (risk_order.get(p.risk_level, 4), -abs(p.slope)))
    return predictions


def _assess_risk(
    metric: str,
    current: float,
    predicted: float,
    slope: float,
    r_sq: float,
    latency_threshold: float,
    bw_threshold_pct: float,
    link_gbps: float,
) -> str:
    """Classify risk level based on predicted trajectory."""
    if r_sq < 0.3:
        return "low"  # not enough trend confidence

    if "latency" in metric:
        # Higher latency = worse
        if predicted > latency_threshold:
            return "critical" if current > latency_threshold * 0.8 else "high"
        if slope > 0 and current > latency_threshold * 0.5:
            return "medium"
        return "low"
    else:
        # Lower bandwidth = worse
        bw_floor = link_gbps * bw_threshold_pct / 100
        if predicted < bw_floor:
            return "critical" if current < bw_floor * 1.2 else "high"
        if slope < 0 and current < link_gbps * 0.7:
            return "medium"
        return "low"


def format_predictions_text(predictions: list[PairPrediction]) -> str:
    """Format predictions as human-readable text."""
    if not predictions:
        return "No predictions available (need more historical data)."

    lines = [f"Predictive Fabric Analysis — {len(predictions)} pairs analyzed\n"]
    risk_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for p in predictions:
        risk_counts[p.risk_level] = risk_counts.get(p.risk_level, 0) + 1

    lines.append(f"  Critical: {risk_counts['critical']}  High: {risk_counts['high']}  "
                 f"Medium: {risk_counts['medium']}  Low: {risk_counts['low']}\n")

    at_risk = [p for p in predictions if p.risk_level in ("critical", "high")]
    if at_risk:
        lines.append("At-risk pairs:")
        for p in at_risk[:20]:
            lines.append(
                f"  [{p.risk_level.upper():>8}] {p.node_a} <-> {p.node_b}: "
                f"current={p.current_value:.3f} predicted={p.predicted_value:.3f} "
                f"(slope={p.slope:+.4f}, R²={p.r_squared:.2f})"
            )
    return "\n".join(lines)
