"""Anomaly detection and alerting for fabric metrics.

Provides z-score based anomaly detection, configurable thresholds,
and webhook/email notification support.
"""

from __future__ import annotations

import json
import logging
import smtplib
import urllib.request
from dataclasses import dataclass, field
from email.message import EmailMessage
from typing import Any

import numpy as np

logger = logging.getLogger("pulsefabric.alerting")


@dataclass
class AlertConfig:
    """Configuration for anomaly alerting."""
    z_threshold: float = 3.0
    webhook_url: str | None = None
    email_to: str | None = None
    email_from: str = "pulsefabric@localhost"
    smtp_host: str = "localhost"
    smtp_port: int = 25
    enabled: bool = True


@dataclass
class Anomaly:
    """Represents a detected anomaly for a node pair."""
    node_a: str
    node_b: str
    metric: str
    value: float
    mean: float
    std: float
    z_score: float
    experiment_id: int
    severity: str  # "warning" | "critical"


def detect_anomalies(
    summaries: list[dict],
    metric: str = "avg_latency",
    z_threshold: float = 3.0,
    experiment_id: int = 0,
) -> list[Anomaly]:
    """Detect pairs whose metric value deviates > z_threshold from the population mean.

    Args:
        summaries: List of pair_summary dicts for an experiment.
        metric: Which metric to check (avg_latency, avg_uni, avg_bidi).
        z_threshold: Number of standard deviations to flag.
        experiment_id: Current experiment ID for context.

    Returns:
        List of Anomaly objects, sorted by severity (worst first).
    """
    values = [s[metric] for s in summaries if s.get(metric) is not None]
    if len(values) < 3:
        return []

    arr = np.asarray(values, dtype=float)
    mu, sd = float(np.mean(arr)), float(np.std(arr))
    if sd == 0:
        return []

    anomalies: list[Anomaly] = []
    for s in summaries:
        v = s.get(metric)
        if v is None:
            continue
        z = (v - mu) / sd

        # For latency, positive z is bad. For bandwidth, negative z is bad.
        is_bad = z > z_threshold if "latency" in metric else z < -z_threshold
        if not is_bad:
            continue

        severity = "critical" if abs(z) > z_threshold * 1.5 else "warning"
        anomalies.append(Anomaly(
            node_a=s["node_a"], node_b=s["node_b"],
            metric=metric, value=v, mean=mu, std=sd,
            z_score=z, experiment_id=experiment_id,
            severity=severity,
        ))

    anomalies.sort(key=lambda a: abs(a.z_score), reverse=True)
    return anomalies


def detect_historical_anomalies(
    pair_history: list[dict],
    metric: str = "avg_latency",
    z_threshold: float = 3.0,
) -> Anomaly | None:
    """Check if the latest data point for a pair is anomalous vs its own history."""
    if len(pair_history) < 3:
        return None

    values = [h[metric] for h in pair_history if h.get(metric) is not None]
    if len(values) < 3:
        return None

    latest = values[-1]
    historical = np.asarray(values[:-1], dtype=float)
    mu, sd = float(np.mean(historical)), float(np.std(historical))
    if sd == 0:
        return None

    z = (latest - mu) / sd
    is_bad = z > z_threshold if "latency" in metric else z < -z_threshold
    if not is_bad:
        return None

    severity = "critical" if abs(z) > z_threshold * 1.5 else "warning"
    h = pair_history[-1]
    return Anomaly(
        node_a=h["node_a"], node_b=h["node_b"],
        metric=metric, value=latest, mean=mu, std=sd,
        z_score=z, experiment_id=h.get("experiment_id", 0),
        severity=severity,
    )


def send_alerts(anomalies: list[Anomaly], config: AlertConfig) -> None:
    """Dispatch alerts via configured channels."""
    if not config.enabled or not anomalies:
        return

    if config.webhook_url:
        _send_webhook(anomalies, config.webhook_url)
    if config.email_to:
        _send_email(anomalies, config)


def format_alert_text(anomalies: list[Anomaly]) -> str:
    """Format anomalies as human-readable text."""
    lines = [f"PulseFabric: {len(anomalies)} anomalies detected\n"]
    for a in anomalies:
        lines.append(
            f"  [{a.severity.upper()}] {a.node_a} <-> {a.node_b}: "
            f"{a.metric}={a.value:.3f} (mean={a.mean:.3f}, z={a.z_score:+.2f})"
        )
    return "\n".join(lines)


def _send_webhook(anomalies: list[Anomaly], url: str) -> None:
    """Send anomaly payload to a webhook URL (Slack/Teams/generic)."""
    payload = {
        "text": format_alert_text(anomalies),
        "anomalies": [
            {
                "node_a": a.node_a, "node_b": a.node_b,
                "metric": a.metric, "value": a.value,
                "z_score": a.z_score, "severity": a.severity,
            }
            for a in anomalies
        ],
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            logger.info("Webhook sent (%d): %s", resp.status, url)
    except Exception as exc:
        logger.error("Webhook failed: %s", exc)


def _send_email(anomalies: list[Anomaly], config: AlertConfig) -> None:
    """Send anomaly alert via SMTP."""
    msg = EmailMessage()
    msg["Subject"] = f"PulseFabric Alert: {len(anomalies)} anomalies detected"
    msg["From"] = config.email_from
    msg["To"] = config.email_to
    msg.set_content(format_alert_text(anomalies))

    try:
        with smtplib.SMTP(config.smtp_host, config.smtp_port, timeout=10) as smtp:
            smtp.send_message(msg)
        logger.info("Alert email sent to %s", config.email_to)
    except Exception as exc:
        logger.error("Email alert failed: %s", exc)
