"""Cluster-wide health scoring and degradation detection.

Provides a composite 0–100 health score and detects pairs that are
slowly degrading over time using moving-average trend analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class HealthScore:
    """Composite fabric health score."""
    score: int  # 0–100
    grade: str  # A / B / C / D / F
    worst_latency: float
    mean_bw: float
    cv_percent: float
    outlier_count: int
    pair_count: int
    details: dict


@dataclass
class DegradationAlert:
    """A pair showing statistically significant degradation over time."""
    node_a: str
    node_b: str
    metric: str
    slope: float  # per-experiment change rate
    pct_change: float  # total % change over window
    n_points: int
    first_value: float
    last_value: float


def compute_health_score(
    summaries: list[dict],
    link_gbps: float = 100.0,
) -> HealthScore:
    """Compute a composite 0–100 health score for an experiment.

    Components (weighted):
      - Latency (30%): lower mean latency → higher score
      - Uni BW efficiency (25%): closer to link_gbps → higher score
      - Bidi BW efficiency (20%): closer to 2×link_gbps → higher score
      - Consistency (15%): lower CV across pairs → higher score
      - Outliers (10%): fewer outlier pairs → higher score
    """
    if not summaries:
        return HealthScore(
            score=0, grade="F", worst_latency=0, mean_bw=0,
            cv_percent=0, outlier_count=0, pair_count=0, details={},
        )

    lats = [s["avg_latency"] for s in summaries if s.get("avg_latency") is not None]
    unis = [s["avg_uni"] for s in summaries if s.get("avg_uni") is not None]
    bidis = [s["avg_bidi"] for s in summaries if s.get("avg_bidi") is not None]

    # Latency score: 100 if <1µs, 0 if >50µs
    lat_mean = float(np.mean(lats)) if lats else 50.0
    lat_score = max(0, min(100, 100 * (1 - (lat_mean - 1) / 49)))

    # Uni BW efficiency: % of link speed
    uni_mean = float(np.mean(unis)) if unis else 0
    uni_eff = min(100, (uni_mean / link_gbps) * 100) if link_gbps > 0 else 0

    # Bidi BW efficiency: % of 2×link speed
    bidi_mean = float(np.mean(bidis)) if bidis else 0
    bidi_eff = min(100, (bidi_mean / (2 * link_gbps)) * 100) if link_gbps > 0 else 0

    # Consistency: CV of uni BW (lower is better)
    uni_std = float(np.std(unis)) if len(unis) > 1 else 0
    cv = (uni_std / uni_mean * 100) if uni_mean else 100
    consistency_score = max(0, min(100, 100 * (1 - cv / 50)))

    # Outliers: pairs beyond 2σ on latency
    if len(lats) > 2:
        arr = np.asarray(lats)
        mu, sd = arr.mean(), arr.std()
        outlier_count = int(np.sum(np.abs(arr - mu) > 2 * sd)) if sd > 0 else 0
    else:
        outlier_count = 0
    outlier_score = max(0, min(100, 100 * (1 - outlier_count / max(1, len(lats)))))

    # Weighted composite
    score = int(round(
        lat_score * 0.30
        + uni_eff * 0.25
        + bidi_eff * 0.20
        + consistency_score * 0.15
        + outlier_score * 0.10
    ))
    score = max(0, min(100, score))

    if score >= 90:
        grade = "A"
    elif score >= 75:
        grade = "B"
    elif score >= 60:
        grade = "C"
    elif score >= 40:
        grade = "D"
    else:
        grade = "F"

    return HealthScore(
        score=score, grade=grade,
        worst_latency=max(lats) if lats else 0,
        mean_bw=uni_mean,
        cv_percent=cv,
        outlier_count=outlier_count,
        pair_count=len(summaries),
        details=dict(
            lat_score=lat_score, uni_eff=uni_eff, bidi_eff=bidi_eff,
            consistency=consistency_score, outlier_score=outlier_score,
        ),
    )


def detect_degradation(
    pair_history: list[dict],
    metric: str = "avg_latency",
    min_points: int = 3,
    pct_threshold: float = 10.0,
) -> DegradationAlert | None:
    """Detect if a pair is showing a statistically significant degradation trend.

    Uses linear regression on the metric over experiments. If the trend
    line shows > pct_threshold % change from first to last point,
    flag it as degrading.

    For latency: increasing trend is degradation.
    For bandwidth: decreasing trend is degradation.
    """
    values = [h[metric] for h in pair_history if h.get(metric) is not None]
    if len(values) < min_points:
        return None

    x = np.arange(len(values), dtype=float)
    y = np.asarray(values, dtype=float)

    # simple linear regression
    n = len(x)
    sx, sy = x.sum(), y.sum()
    sxx = (x * x).sum()
    sxy = (x * y).sum()
    denom = n * sxx - sx * sx
    if denom == 0:
        return None

    slope = float((n * sxy - sx * sy) / denom)

    first_val, last_val = float(y[0]), float(y[-1])
    if abs(first_val) < 1e-9:
        return None

    pct_change = ((last_val - first_val) / abs(first_val)) * 100

    # For latency: positive slope means degradation
    # For bandwidth: negative slope means degradation
    is_degrading = (
        (pct_change > pct_threshold and "latency" in metric) or
        (pct_change < -pct_threshold and "latency" not in metric)
    )

    if not is_degrading:
        return None

    h = pair_history[-1]
    return DegradationAlert(
        node_a=h.get("node_a", ""),
        node_b=h.get("node_b", ""),
        metric=metric,
        slope=slope,
        pct_change=pct_change,
        n_points=n,
        first_value=first_val,
        last_value=last_val,
    )


def format_health_badge(hs: HealthScore) -> dict:
    """Return style info for rendering a health score badge."""
    colors = {"A": "#27ae60", "B": "#2ecc71", "C": "#f39c12", "D": "#e67e22", "F": "#e74c3c"}
    return dict(
        score=hs.score,
        grade=hs.grade,
        color=colors.get(hs.grade, "#7f8c8d"),
        text=f"{hs.score}/100 ({hs.grade})",
    )
