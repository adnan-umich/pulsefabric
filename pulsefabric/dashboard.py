"""PulseFabric interactive dashboard — heatmap, drill-down, job submission, statistics."""

from contextlib import closing
import sqlite3
from pathlib import Path

from .comparison import compare, HISTORY
from .console import tail

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, callback_context, dcc, html, no_update

from .db import (
    delete_experiment,
    get_connection,
    get_experiment_by_id,
    get_experiments,
    get_pair_full_results,
    get_pair_history,
    get_pair_runs,
    get_pair_summary,
    init_db,
)
from .topology import get_topology, rack_for_node, nodes_by_rack
from .health import compute_health_score, format_health_badge
from .jobqueue import ACTIVE, current_job, init_job_queue, request_stop, submit_job, get_job_history


# ═══════════════════════════════════════════════════════════════════════
# Statistics helpers
# ═══════════════════════════════════════════════════════════════════════

_PRETTY = {
    "avg_latency": "Latency (\u00b5s)",
    "avg_uni": "Uni BW (Gb/s)",
    "avg_bidi": "Bidi BW (Gb/s)",
}
_RAW = {"avg_latency": "latency_us", "avg_uni": "uni_gbps", "avg_bidi": "bidi_gbps"}


def _stats(vals):
    """Descriptive statistics for a list of numeric values."""
    if not vals:
        return {}
    a = np.asarray(vals, dtype=float)
    mu, sd = float(np.mean(a)), float(np.std(a))
    return dict(
        n=len(a), mean=mu, std=sd,
        min=float(a.min()), max=float(a.max()), rng=float(np.ptp(a)),
        cv=(sd / abs(mu) * 100) if mu else 0.0,
        p5=float(np.percentile(a, 5)), p25=float(np.percentile(a, 25)),
        median=float(np.median(a)),
        p75=float(np.percentile(a, 75)), p95=float(np.percentile(a, 95)),
        iqr=float(np.percentile(a, 75) - np.percentile(a, 25)),
        outliers=int(np.sum(np.abs(a - mu) > 2 * sd)) if sd else 0,
    )


def _cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp) if sp else 0.0


def _eff(d):
    if d is None:
        return "N/A"
    a = abs(d)
    return "negligible" if a < 0.2 else "small" if a < 0.5 else "medium" if a < 0.8 else "large"


# ═══════════════════════════════════════════════════════════════════════
# Shared styles
# ═══════════════════════════════════════════════════════════════════════

_CARD = dict(
    background="#f8f9fa", borderRadius="8px", padding="10px 16px",
    textAlign="center", minWidth="90px", flex="1",
    boxShadow="0 1px 3px rgba(0,0,0,.08)",
)
_BTN = dict(
    border="none", padding="8px 18px", borderRadius="4px",
    cursor="pointer", fontWeight="600", fontSize="14px", color="#fff",
)


# ═══════════════════════════════════════════════════════════════════════
# App factory
# ═══════════════════════════════════════════════════════════════════════

def create_app(db_path: str) -> Dash:
    db_path = str(Path(db_path).resolve())
    with closing(get_connection(db_path)) as conn:
        init_db(conn)
    init_job_queue(db_path)
    app = Dash(__name__, title="PulseFabric", suppress_callback_exceptions=True)

    # ─────────────────── layout ───────────────────
    # decorative banner — heatmap-style grid with bell-curve intensity profiles
    _BCOLS, _BROWS = 60, 5
    _xs = np.linspace(0, 30, _BCOLS)
    _ys = np.linspace(0, 1, _BROWS)

    def _bell2d(mu, sigma, amp):
        return amp * np.exp(-0.5 * ((_xs - mu) / sigma) ** 2)

    _layers = [
        (3,  4.5, 0.9,  np.array([241, 196, 15])),   # gold
        (9,  3.0, 1.0,  np.array([230, 126, 34])),   # orange
        (14, 3.5, 1.0,  np.array([231, 76,  60])),   # red
        (15, 4.0, 0.8,  np.array([142, 68, 173])),   # purple
        (19, 4.5, 0.9,  np.array([44,  62,  80])),   # dark
        (20, 3.8, 0.7,  np.array([52, 152, 219])),   # blue
        (19, 3.0, 0.9,  np.array([192, 57,  43])),   # crimson
        (22, 4.5, 1.0,  np.array([39, 174,  96])),   # green
        (25, 5.0, 0.7,  np.array([127, 140, 141])),  # grey
    ]

    # composite: blend layers via additive alpha on white background
    _grid_rgb = np.ones((_BROWS, _BCOLS, 3))  # start white
    for mu, sigma, amp, rgb in _layers:
        profile = _bell2d(mu, sigma, amp)
        for ri in range(_BROWS):
            # vertical falloff: stronger in middle rows
            vy = 1.0 - 0.6 * abs(ri - (_BROWS - 1) / 2) / ((_BROWS - 1) / 2)
            alpha = np.clip(profile * vy, 0, 1)
            c = rgb / 255.0
            for ci in range(_BCOLS):
                a = alpha[ci]
                _grid_rgb[ri, ci] = _grid_rgb[ri, ci] * (1 - a) + c * a

    _grid_rgb = np.clip(_grid_rgb * 255, 0, 255).astype(np.uint8)
    _banner_cells = []
    for ri in range(_BROWS):
        for ci in range(_BCOLS):
            r, g, b = int(_grid_rgb[ri, ci, 0]), int(_grid_rgb[ri, ci, 1]), int(_grid_rgb[ri, ci, 2])
            _banner_cells.append(
                html.Div(style=dict(
                    backgroundColor=f"rgb({r},{g},{b})",
                    borderRadius="2px",
                ))
            )

    app.layout = html.Div(
        id="app-container",
        style=dict(fontFamily="Segoe UI, Roboto, sans-serif", margin="0 40px 20px", maxWidth="1400px"),
        children=[
            # decorative heatmap banner
            html.Div(
                style=dict(
                    display="grid",
                    gridTemplateColumns=f"repeat({_BCOLS}, 1fr)",
                    gridTemplateRows=f"repeat({_BROWS}, 14px)",
                    gap="2px", padding="20px 0 10px",
                ),
                children=_banner_cells,
            ),
            # header
            html.Div(style=dict(display="flex", justifyContent="space-between", alignItems="center"), children=[
                html.Div([
                    html.H1("PulseFabric \u2014 Fabric Health", style=dict(marginBottom="4px")),
                    html.P(
                        "Explore node-to-node fabric performance.  Click any heatmap cell for run-level details.",
                        style=dict(color="#666", marginTop=0),
                    ),
                ])
            ]),
            html.Hr(),

            # ── controls row ──
            html.Div(
                style=dict(display="flex", gap="14px", alignItems="flex-end", flexWrap="wrap"),
                children=[
                    html.Div([
                        html.Label("Experiment", style=dict(fontWeight="600")),
                        dcc.Dropdown(id="exp-dd", style=dict(width="380px")),
                    ]),
                    html.Div([
                        html.Label("Metric", style=dict(fontWeight="600")),
                        dcc.RadioItems(
                            id="metric-radio",
                            options=[{"label": v, "value": k} for k, v in _PRETTY.items()],
                            value="avg_latency", inline=True,
                        ),
                    ]),
                    html.Div([
                        html.Label("View", style=dict(fontWeight="600")),
                        dcc.RadioItems(
                            id="view-mode",
                            options=[
                                {"label": "Heatmap", "value": "heatmap"},
                                {"label": "Chord", "value": "chord"},
                            ],
                            value="heatmap", inline=True,
                        ),
                    ]),
                    html.Button(
                        "\u27f3 Refresh", id="refresh-btn", n_clicks=0,
                        style={**_BTN, "backgroundColor": "#3498db", "height": "36px"},
                    ),
                    html.Button(
                        "\uff0b New Experiment", id="new-job-btn", n_clicks=0,
                        style={**_BTN, "backgroundColor": "#2ecc71", "height": "36px"},
                    ),
                    html.Button(
                        "\u21bb Re-run", id="rerun-btn", n_clicks=0,
                        style={**_BTN, "backgroundColor": "#8e44ad", "height": "36px"},
                    ),
                    html.Button(
                        "\U0001f5d1 Delete", id="delete-btn", n_clicks=0,
                        style={**_BTN, "backgroundColor": "#e74c3c", "height": "36px"},
                    ),
                    html.Button(
                        "\u2b07 Export CSV", id="export-btn", n_clicks=0,
                        style={**_BTN, "backgroundColor": "#34495e", "height": "36px"},
                    ),
                ],
            ),
            dcc.Download(id="download-csv"),
            dcc.Store(id="delete-target"),
            dcc.ConfirmDialog(
                id="delete-confirm",
                message="Are you sure you want to delete this experiment? This cannot be undone.",
            ),
            html.Br(),

            # ── job submission panel (hidden) ──
            html.Div(
                id="job-panel",
                style=dict(
                    display="none", background="#eaf2f8", borderRadius="8px",
                    padding="20px", marginBottom="16px", border="1px solid #aed6f1",
                ),
                children=[
                    html.H4("Submit New Experiment", style=dict(marginTop="0")),
                    html.Div(
                        style=dict(
                            display="grid",
                            gridTemplateColumns="repeat(auto-fill, minmax(180px, 1fr))",
                            gap="12px", marginBottom="16px",
                        ),
                        children=[
                            html.Div([
                                html.Label("Partition *"),
                                dcc.Input(id="job-partition", type="text",
                                          placeholder="e.g. standard", style=dict(width="100%")),
                            ]),
                            html.Div([
                                html.Label("Repeats"),
                                dcc.Input(id="job-repeats", type="number", value=5,
                                          min=1, style=dict(width="100%")),
                            ]),
                            html.Div([
                                html.Label("Link Rate (Gb/s)"),
                                dcc.Input(id="job-link", type="number", value=100,
                                          min=1, style=dict(width="100%")),
                            ]),
                            html.Div([
                                html.Label("Max Parallel"),
                                dcc.Input(id="job-parallel", type="number", value=12,
                                          min=1, style=dict(width="100%")),
                            ]),
                            html.Div([
                                html.Label("Timeout (s)"),
                                dcc.Input(id="job-timeout", type="number", value=300,
                                          min=30, style=dict(width="100%")),
                            ]),
                            html.Div([
                                html.Label("Sample %"),
                                dcc.Input(id="job-sample", type="number", value=100,
                                          min=1, max=100, style=dict(width="100%")),
                            ]),
                            html.Div([
                                html.Label("Seed (optional)"),
                                dcc.Input(id="job-seed", type="number",
                                          placeholder="random", style=dict(width="100%")),
                            ]),
                            html.Div([
                                html.Label("Engine"),
                                dcc.Dropdown(
                                    id="job-engine",
                                    options=[
                                        {"label": "mpi_fabric_check", "value": "mpi_fabric_check"},
                                        {"label": "osu", "value": "osu"},
                                    ],
                                    value="mpi_fabric_check",
                                    clearable=False,
                                    style=dict(width="100%"),
                                ),
                            ]),
                        ],
                    ),
                    html.Div(
                        style=dict(display="flex", gap="10px"),
                        children=[
                            html.Button(
                                "\U0001f680 Submit", id="submit-btn", n_clicks=0,
                                style={**_BTN, "backgroundColor": "#27ae60"},
                            ),
                            html.Button(
                                "Cancel", id="cancel-btn", n_clicks=0,
                                style={**_BTN, "backgroundColor": "#95a5a6"},
                            ),
                        ],
                    ),
                ],
            ),

            html.Div(id="submission", role="status", style=dict(marginBottom="10px")),
            dcc.Interval(id="console-tick", interval=800, disabled=True),
            dcc.Store(id="console-state"),
            dcc.Store(id="console-scroll"),
            dcc.Store(id="console-cursor"),
            html.Details(id="run-console", style={"display": "none"}, children=[
                html.Summary(id="console-title", style=dict(
                    cursor="pointer", padding="9px 12px", fontSize="13px",
                    fontWeight=600, background="#192a40", color="#e6edf6")),
                html.Div("stdin · closed  /  read-only     •     UTC", style=dict(
                    padding="5px 12px", color="#a2b5cb", fontSize="11px")),
                html.Div(id="console-body", role="log", style=dict(
                    maxHeight="min(240px, 36vh)", overflowY="auto", padding="0 12px 8px",
                    fontFamily="ui-monospace, Menlo, Consolas, monospace", fontSize="11px",
                    lineHeight="1.5", whiteSpace="pre-wrap", overflowWrap="anywhere")),
            ]),
            html.Details([html.Summary("Recent jobs"), html.Div(id="job-history")],
                         style=dict(marginBottom="12px", overflowX="auto")),
            dcc.Store(id="active-job"),
            dcc.Store(id="stop-target"),
            dcc.ConfirmDialog(id="confirm-stop"),
            html.Div(
                id="job-progress",
                style=dict(display="none"),
                children=[
                    html.Div(
                        style=dict(display="flex", justifyContent="space-between", alignItems="center", marginBottom="8px"),
                        children=[
                            html.Strong(id="job-lbl", children="Initialising\u2026"),
                            html.Div(style=dict(display="flex", gap="10px", alignItems="center"), children=[
                                html.Span(id="job-pct", children="0 %"),
                                html.Button(
                                    "\u25a0 Stop", id="stop-btn", n_clicks=0,
                                    style={**_BTN, "backgroundColor": "#e74c3c", "height": "30px",
                                           "fontSize": "12px", "padding": "4px 14px"},
                                ),
                            ]),
                        ],
                    ),
                    html.Div(
                        style=dict(background="#ecf0f1", borderRadius="4px",
                                   height="22px", overflow="hidden"),
                        children=[
                            html.Div(id="job-bar", style=dict(
                                height="100%", width="0%", borderRadius="4px",
                                background="linear-gradient(90deg,#3498db,#2ecc71)",
                                transition="width .4s ease",
                            )),
                        ],
                    ),
                    html.P(id="job-msg", style=dict(margin="8px 0 0", fontSize="13px", color="#555")),
                ],
            ),
            html.Br(),

            # ── heatmap ──
            dcc.Loading(type="circle", children=dcc.Graph(id="heatmap", config=dict(displayModeBar=True))),

            # ── experiment summary cards ──
            dcc.Loading(type="dot", children=html.Div(id="exp-summary", style=dict(marginBottom="20px"))),

            # ── drill-down panel ──
            dcc.Loading(
                type="circle",
                children=html.Div(
                    id="drilldown", style=dict(display="none"),
                    children=[
                        html.H3(id="dd-title"),
                        # row 1: histogram + box plot
                        html.Div(
                            style=dict(display="flex", gap="24px", flexWrap="wrap"),
                            children=[
                                html.Div(dcc.Graph(id="dd-hist"),
                                         style=dict(flex="1", minWidth="380px")),
                                html.Div(dcc.Graph(id="dd-box"),
                                         style=dict(flex="1", minWidth="380px")),
                            ],
                        ),
                        # row 2: trend
                        dcc.Graph(id="dd-trend"),
                        # row 2b: full message-size curve
                        dcc.Graph(id="dd-curve"),
                        # row 3: stats + comparison
                        html.Div(
                            style=dict(display="flex", gap="24px", flexWrap="wrap", marginTop="12px"),
                            children=[
                                html.Div(id="dd-stats", style=dict(
                                    flex="1", minWidth="280px", background="#f4f4f4",
                                    borderRadius="8px", padding="16px",
                                )),
                                html.Div(id="dd-cmp", style=dict(
                                    flex="1", minWidth="320px", background="#f4f4f4",
                                    borderRadius="8px", padding="16px",
                                )),
                            ],
                        ),
                    ],
                ),
            ),

            # ── diff view ──
            html.Hr(),
            html.Details([
                html.Summary("Experiment Diff View", style=dict(fontWeight="700", cursor="pointer", fontSize="16px")),
                html.Div(style=dict(display="flex", gap="14px", alignItems="flex-end", marginTop="12px"), children=[
                    html.Div([
                        html.Label("Experiment A"),
                        dcc.Dropdown(id="diff-exp-a", style=dict(width="320px")),
                    ]),
                    html.Div([
                        html.Label("Experiment B or history"),
                        dcc.Dropdown(id="diff-exp-b", style=dict(width="320px")),
                    ]),
                    html.Div([
                        html.Label("Metric"),
                        dcc.RadioItems(
                            id="diff-metric",
                            options=[{"label": v, "value": k} for k, v in _PRETTY.items()],
                            value="avg_latency", inline=True,
                        ),
                    ]),
                ]),
                html.P("Only shared node pairs with the same engine are compared. Node counts can differ."),
                html.Button("Export matched pairs as CSV", id="diff-export", style=_BTN),
                dcc.Download(id="diff-download"),
                dcc.Loading(type="circle", children=dcc.Graph(id="diff-heatmap")),
                html.Div(id="diff-summary", style=dict(marginTop="8px")),
            ], open=False),

            # ── predictive analytics ──
            html.Hr(),
            html.Details([
                html.Summary("Predictive Analysis", style=dict(fontWeight="700", cursor="pointer", fontSize="16px")),
                html.Div(style=dict(display="flex", gap="14px", alignItems="flex-end", marginTop="12px"), children=[
                    html.Div([
                        html.Label("Metric"),
                        dcc.RadioItems(
                            id="predict-metric",
                            options=[{"label": v, "value": k} for k, v in _PRETTY.items()],
                            value="avg_latency", inline=True,
                        ),
                    ]),
                    html.Button(
                        "\U0001f52e Run Prediction", id="predict-btn", n_clicks=0,
                        style={**_BTN, "backgroundColor": "#8e44ad", "height": "36px"},
                    ),
                ]),
                dcc.Loading(type="dot", children=html.Div(id="predict-results", style=dict(marginTop="12px"))),
            ], open=False),

            # hidden stores + interval
            dcc.Store(id="db-path", data=db_path),
            dcc.Store(id="clicked-pair"),
            dcc.Store(id="job-done", data=0),
            dcc.Interval(id="job-tick", interval=2000),
            dcc.Interval(id="live-tick", interval=3000, disabled=True),
        ],
    )

    # ───────────────────── callbacks ─────────────────────

    # 1. Populate experiment dropdown
    @app.callback(
        Output("exp-dd", "options"),
        Output("exp-dd", "value"),
        Input("refresh-btn", "n_clicks"),
        Input("job-done", "data"),
        State("db-path", "data"),
    )
    def cb_refresh(_, __, dbp):
        conn = get_connection(dbp)
        init_db(conn)
        exps = get_experiments(conn)
        conn.close()
        opts = [
            dict(
                label=(
                    f"#{e['id']}  {e['partition']}  "
                    f"{e['timestamp'][:19]}  "
                    f"({e['num_nodes']}n \u00d7{e['repeats']}r, {e.get('engine', 'mpi_fabric_check')})"
                ),
                value=e["id"],
            )
            for e in exps
        ]
        val = opts[0]["value"] if opts else None
        return opts, val

    # 2. Heatmap/Chord + experiment-level summary
    @app.callback(
        Output("heatmap", "figure"),
        Output("exp-summary", "children"),
        Input("exp-dd", "value"),
        Input("metric-radio", "value"),
        Input("view-mode", "value"),
        Input("live-tick", "n_intervals"),
        State("db-path", "data"),
    )
    def cb_heatmap(eid, metric, view_mode, _live_n, dbp):
        empty = go.Figure().update_layout(
            title="No experiment selected",
            xaxis=dict(visible=False), yaxis=dict(visible=False),
        )
        if eid is None:
            return empty, ""

        conn = get_connection(dbp)
        summaries = get_pair_summary(conn, eid)
        nodes = sorted({s[k] for s in summaries for k in ("node_a", "node_b")})
        conn.close()

        if not nodes:
            return empty.update_layout(title="No successful pair measurements saved yet"), ""

        n = len(nodes)
        idx = {nd: i for i, nd in enumerate(nodes)}
        mat = np.full((n, n), np.nan)
        hov = [[""] * n for _ in range(n)]
        std_k = metric.replace("avg_", "std_")
        vals, worst, wval = [], None, None

        for s in summaries:
            i, j = idx.get(s["node_a"]), idx.get(s["node_b"])
            if i is None or j is None:
                continue
            v = s[metric]
            if v is None or not np.isfinite(v):
                continue
            sd = s.get(std_k, 0) or 0
            # lower triangle only: ensure row > col
            r, c = (i, j) if i > j else (j, i)
            mat[r][c] = v
            lbl = (
                f"{s['node_a']} \u2194 {s['node_b']}<br>"
                f"{_PRETTY[metric]}: {v:.3f} \u00b1 {sd:.3f}"
            )
            hov[r][c] = lbl
            vals.append(v)
            pair_lbl = f"{s['node_a']} \u2194 {s['node_b']}"
            if wval is None:
                wval, worst = v, pair_lbl
            elif ("latency" in metric and v > wval) or ("latency" not in metric and v < wval):
                wval, worst = v, pair_lbl

        fig = go.Figure()
        if view_mode == "chord":
            # ── chord diagram via Plotly Scatter ──
            import math as _math
            theta = [2 * _math.pi * k / n for k in range(n)]
            nx_ = [_math.cos(t) for t in theta]
            ny_ = [_math.sin(t) for t in theta]

            # colour-scale for links
            all_finite = [v for v in vals if v is not None]
            vmin = min(all_finite) if all_finite else 0
            vmax = max(all_finite) if all_finite else 1

            def _val_rgba(v):
                t = (v - vmin) / (vmax - vmin) if vmax != vmin else 0.5
                if "latency" in metric:
                    t = 1 - t  # green = low latency
                r = int(231 * (1 - t) + 46 * t)
                g = int(76 * (1 - t) + 204 * t)
                b = int(60 * (1 - t) + 113 * t)
                return f"rgba({r},{g},{b},0.35)"

            # draw arcs as bezier-approximated lines
            link_x, link_y = [], []
            for s in summaries:
                i2, j2 = idx.get(s["node_a"]), idx.get(s["node_b"])
                if i2 is None or j2 is None:
                    continue
                link_x += [nx_[i2], 0, nx_[j2], None]
                link_y += [ny_[i2], 0, ny_[j2], None]

            fig.add_trace(go.Scatter(
                x=link_x, y=link_y, mode="lines",
                line=dict(width=1, color="rgba(150,150,150,0.2)"),
                hoverinfo="skip",
            ))
            # node dots
            topo_c = get_topology()
            rack_colors_map = {}
            _palette = [
                "#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6",
                "#1abc9c", "#e67e22", "#34495e", "#d35400", "#7f8c8d",
            ]
            for ni, nd in enumerate(nodes):
                rk_label = rack_for_node(nd, topo_c)
                if rk_label not in rack_colors_map:
                    rack_colors_map[rk_label] = _palette[len(rack_colors_map) % len(_palette)]

            node_colors = [rack_colors_map[rack_for_node(nd, topo_c)] for nd in nodes]
            fig.add_trace(go.Scatter(
                x=nx_, y=ny_, mode="markers+text", text=nodes,
                textposition="top center", textfont=dict(size=9),
                marker=dict(size=12, color=node_colors, line=dict(width=1, color="#fff")),
                hovertext=[f"{nd} ({rack_for_node(nd, topo_c)})" for nd in nodes],
                hoverinfo="text",
            ))
            fig.update_layout(
                title=f"Chord — {_PRETTY.get(metric, metric)}",
                showlegend=False,
                xaxis=dict(visible=False, scaleanchor="y"),
                yaxis=dict(visible=False),
                height=max(500, 40 * n), width=max(600, 40 * n),
                clickmode="event",
            )
        else:
            # ── heatmap view ──
            if "latency" in metric:
                _zmin, _zmax = 0, 10
            else:
                _zmin, _zmax = 0, 20
            fig = go.Figure(data=go.Heatmap(
                z=mat, x=nodes, y=nodes, text=hov, hoverinfo="text",
                colorscale="RdYlGn", reversescale=("latency" in metric),
                colorbar=dict(title=_PRETTY.get(metric, metric)),
                zmin=_zmin,
                zmax=_zmax,
            ))
            # topology rack annotations
            topo = get_topology()
            rack_groups = nodes_by_rack({nd: rack_for_node(nd, topo) for nd in nodes})
            shapes = []
            annotations = []
            _pos = 0
            for rack_label, rack_nodes in rack_groups.items():
                idxs = sorted([idx[nd] for nd in rack_nodes if nd in idx])
                if not idxs:
                    continue
                lo, hi = min(idxs) - 0.5, max(idxs) + 0.5
                shapes.append(dict(
                    type="rect", xref="x", yref="y",
                    x0=lo, x1=hi, y0=lo, y1=hi,
                    line=dict(color="rgba(0,0,0,0.25)", width=2, dash="dot"),
                    fillcolor="rgba(0,0,0,0)",
                ))
                annotations.append(dict(
                    x=hi, y=lo, xref="x", yref="y",
                    text=rack_label, showarrow=False,
                    font=dict(size=9, color="rgba(0,0,0,0.5)"),
                    xanchor="right", yanchor="bottom",
                ))

            fig.update_layout(
                title=f"Node-to-Node {_PRETTY.get(metric, metric)}",
                xaxis=dict(title="Node", tickangle=45, dtick=1),
                yaxis=dict(title="Node", autorange="reversed", dtick=1),
                height=min(1200, max(500, 60 * n)), width=min(1600, max(600, 60 * n)),
                clickmode="event",
                shapes=shapes,
                annotations=annotations,
            )

        # summary cards
        summary = ""
        if vals:
            # compute health score
            conn2 = get_connection(dbp)
            exp_meta = get_experiment_by_id(conn2, eid)
            conn2.close()
            _link = exp_meta["link_gbps"] if exp_meta else 100.0
            hs = compute_health_score(summaries, link_gbps=_link)
            hb = format_health_badge(hs)

            st = _stats(vals)
            cards = [
                ("Health", hb["text"]),
                ("Pairs", f"{len(vals)}"),
                ("Mean", f"{st['mean']:.3f}"),
                ("Std", f"{st['std']:.3f}"),
                ("Min", f"{st['min']:.3f}"),
                ("Max", f"{st['max']:.3f}"),
                ("CV", f"{st['cv']:.1f}%"),
                ("Outlier Pairs", f"{st['outliers']}"),
            ]
            if any(s.get("provisional") for s in summaries):
                cards.append(("Provisional", "From saved runs"))
            if worst:
                cards.append(("Worst Pair", worst))

            card_children = []
            for i, (lbl, val) in enumerate(cards):
                style = dict(_CARD)
                if i == 0:
                    style["border"] = f"2px solid {hb['color']}"
                card_children.append(
                    html.Div(style=style, children=[
                        html.Div(lbl, style=dict(fontSize="11px", color="#888", textTransform="uppercase")),
                        html.Div(val, style=dict(
                            fontSize="18px", fontWeight="700",
                            color=hb["color"] if i == 0 else "inherit",
                        )),
                    ])
                )
            summary = html.Div(
                style=dict(display="flex", gap="12px", flexWrap="wrap", marginTop="8px"),
                children=card_children,
            )
        return fig, summary

    # 3. Heatmap cell click
    @app.callback(
        Output("clicked-pair", "data"),
        Input("heatmap", "clickData"),
        Input("exp-dd", "value"),
    )
    def cb_click(cd, eid):
        if callback_context.triggered_id == "exp-dd" or not cd or eid is None:
            return None
        pt = cd["points"][0]
        a, b = pt["y"], pt["x"]
        if a == b:
            return None
        p = sorted([a, b])
        return dict(node_a=p[0], node_b=p[1], experiment_id=eid)

    # 4. Drill-down: histogram, box plot, trend, curve, stats, comparison
    @app.callback(
        Output("drilldown", "style"),
        Output("dd-title", "children"),
        Output("dd-hist", "figure"),
        Output("dd-box", "figure"),
        Output("dd-trend", "figure"),
        Output("dd-curve", "figure"),
        Output("dd-stats", "children"),
        Output("dd-cmp", "children"),
        Input("clicked-pair", "data"),
        State("metric-radio", "value"),
        State("db-path", "data"),
    )
    def cb_drilldown(pair, metric, dbp):
        hide = dict(display="none")
        ef = go.Figure()
        if pair is None:
            return hide, "", ef, ef, ef, ef, "", ""

        na, nb, eid = pair["node_a"], pair["node_b"], pair["experiment_id"]
        rk = _RAW[metric]
        label = _PRETTY[metric]

        conn = get_connection(dbp)
        runs = get_pair_runs(conn, eid, na, nb)
        experiment = get_experiment_by_id(conn, eid)
        if not experiment:
            conn.close()
            return hide, "", ef, ef, ef, ef, "", ""
        engine = experiment["engine"]
        history = get_pair_history(conn, na, nb, engine=engine)
        full_runs = get_pair_full_results(conn, eid, na, nb)
        conn.close()

        runs = [r for r in runs if r[rk] is not None and np.isfinite(r[rk])]
        if not runs:
            return hide, "", ef, ef, ef, ef, "", ""

        values = [r[rk] for r in runs]
        rlabels = [f"Run {r['run_number']}" for r in runs]
        st = _stats(values)
        avg = st["mean"]

        # ── histogram ──
        colors = [
            "#2ecc71" if (v <= avg if "latency" in metric else v >= avg) else "#e74c3c"
            for v in values
        ]
        hfig = go.Figure(data=go.Bar(
            x=rlabels, y=values, marker_color=colors,
            text=[f"{v:.3f}" for v in values], textposition="auto",
        ))
        hfig.add_hline(y=avg, line_dash="dash", line_color="blue",
                       annotation_text=f"avg = {avg:.3f}")
        hfig.update_layout(title="Run-by-Run Results", yaxis_title=label,
                           height=320, margin=dict(t=40, b=40))

        # ── box plot ──
        bfig = go.Figure(data=go.Box(
            y=values, boxpoints="all", jitter=0.3, pointpos=-1.5,
            marker_color="#3498db", line_color="#2c3e50", name=label,
        ))
        bfig.update_layout(title="Distribution", yaxis_title=label,
                           height=320, margin=dict(t=40, b=40))

        # ── trend ──
        selected = next((i for i, h in enumerate(history) if h["experiment_id"] == eid), None)
        if history:
            ts = [h["timestamp"][:19] for h in history]
            avgs = [h[metric] for h in history]
            stds = [h.get(metric.replace("avg_", "std_"), 0) or 0 for h in history]
            tfig = go.Figure()
            tfig.add_trace(go.Scatter(
                x=ts, y=avgs, mode="lines+markers", name="Average",
                error_y=dict(type="data", array=stds, visible=True),
                marker=dict(size=7),
            ))
            if selected is not None:
                tfig.add_trace(go.Scatter(
                    x=[ts[selected]], y=[avgs[selected]], mode="markers",
                    marker=dict(size=14, color="red", symbol="star"), name="Current",
                ))
            tfig.update_layout(title="Historical Trend", yaxis_title=label,
                               height=320, margin=dict(t=40, b=40))
        else:
            tfig = go.Figure().update_layout(title="No historical data yet", height=320)

        # ── stats table ──
        rows = [
            ("Runs",            st["n"]),
            ("Mean",            f"{st['mean']:.4f}"),
            ("Std Dev",         f"{st['std']:.4f}"),
            ("CV",              f"{st['cv']:.1f} %"),
            ("Min",             f"{st['min']:.4f}"),
            ("Max",             f"{st['max']:.4f}"),
            ("Range",           f"{st['rng']:.4f}"),
            ("P5",              f"{st['p5']:.4f}"),
            ("P25 (Q1)",        f"{st['p25']:.4f}"),
            ("Median (P50)",    f"{st['median']:.4f}"),
            ("P75 (Q3)",        f"{st['p75']:.4f}"),
            ("P95",             f"{st['p95']:.4f}"),
            ("IQR",             f"{st['iqr']:.4f}"),
            ("Outliers (>2\u03c3)", st["outliers"]),
        ]
        tbl = html.Table(
            style=dict(width="100%", borderCollapse="collapse"),
            children=[
                html.Tr([
                    html.Td(name, style=dict(
                        padding="3px 8px", fontWeight="600",
                        borderBottom="1px solid #ddd",
                    )),
                    html.Td(str(val), style=dict(
                        padding="3px 8px", textAlign="right",
                        borderBottom="1px solid #ddd",
                    )),
                ]) for name, val in rows
            ],
        )
        stats_content = [html.H4("\U0001f4ca Statistics", style=dict(marginTop="0")), tbl]

        # ── comparison ──
        cmp = []

        if selected is not None:
            earlier = [h for h in history[:selected] if h[metric] is not None]
            if earlier:
                prev = earlier[-1]
                pv = prev[metric]
                if pv:
                    delta = (avg - pv) / abs(pv) * 100
                    direction = "higher" if delta > 0 else "lower"
                    if "latency" in metric:
                        quality = "worse" if delta > 0 else "better"
                    else:
                        quality = "better" if delta > 0 else "worse"
                    qcolor = "#e74c3c" if quality == "worse" else "#27ae60"

                    if delta == 0:
                        direction, quality, qcolor = "unchanged", "equal", "#666"

                    conn2 = get_connection(dbp)
                    prev_runs = get_pair_runs(conn2, prev["experiment_id"], na, nb)
                    conn2.close()
                    pvals = [r[rk] for r in prev_runs if r[rk] is not None]
                    d = _cohens_d(values, pvals) if pvals else None

                    cmp.append(html.Div(style=dict(marginBottom="14px"), children=[
                        html.Strong(f"Previous pair measurement · {prev['timestamp'][:19]}"),
                        html.P([
                            f"\u0394 {delta:+.1f} % ({direction})  ",
                            html.Span(
                                f" {quality.upper()} ",
                                style=dict(
                                    background=qcolor, color="#fff",
                                    padding="2px 8px", borderRadius="3px",
                                    fontSize="12px", fontWeight="700",
                                ),
                            ),
                        ], style=dict(margin="4px 0")),
                        html.P(
                            f"Cohen\u2019s d = {d:.2f}  ({_eff(d)} effect)"
                            if d is not None else "Cohen\u2019s d: insufficient data",
                            style=dict(margin="4px 0", fontSize="13px"),
                        ),
                    ]))

            all_avgs = [h[metric] for h in history
                        if h["experiment_id"] != eid and h[metric] is not None]
            if all_avgs:
                at_mu = float(np.mean(all_avgs))
                at_sd = float(np.std(all_avgs)) if len(all_avgs) > 1 else 0.0
                delta_at = f"{(avg - at_mu) / abs(at_mu) * 100:+.1f} %" if at_mu else "N/A"
                zscore = f"{(avg - at_mu) / at_sd:+.2f}" if at_sd else "N/A"

                if "latency" in metric:
                    better = sum(1 for x in all_avgs if x > avg) / len(all_avgs) * 100
                else:
                    better = sum(1 for x in all_avgs if x < avg) / len(all_avgs) * 100

                cmp.append(html.Div(style=dict(marginBottom="14px"), children=[
                    html.Strong("Other measurements of this pair"),
                    html.P(
                        f"Mean: {at_mu:.3f} \u00b1 {at_sd:.3f}  (n = {len(all_avgs)})",
                        style=dict(margin="4px 0"),
                    ),
                    html.P(f"\u0394 {delta_at}  |  z-score = {zscore}",
                           style=dict(margin="4px 0")),
                    html.P(f"Better than {better:.0f} % of other measurements",
                           style=dict(margin="4px 0")),
                ]))

        if not cmp:
            cmp = [html.P("No other measurement for this pair with the same engine.",
                          style=dict(color="#888"))]
        cmp_content = [html.H4("\U0001f4c8 Comparison", style=dict(marginTop="0"))] + cmp

        # ── message-size curve ──
        cfig = go.Figure()
        if full_runs:
            _curve_metric = "uni_gbps" if "uni" in rk else ("bidi_gbps" if "bidi" in rk else "latency_us")
            for ri, run_data in enumerate(full_runs):
                sizes = [d["size"] for d in run_data]
                mvals = [d[_curve_metric] for d in run_data]
                cfig.add_trace(go.Scatter(
                    x=sizes, y=mvals, mode="lines+markers",
                    name=f"Run {ri + 1}", marker=dict(size=5),
                    line=dict(width=1.5),
                ))
            cfig.update_layout(
                title="Bandwidth / Latency vs Message Size",
                xaxis=dict(title="Message Size (bytes)", type="log"),
                yaxis=dict(title=label),
                height=340, margin=dict(t=40, b=40),
            )
        else:
            cfig.update_layout(title="No per-size data available", height=200)

        title = f"{na} ↔ {nb} — {label} · {engine}"
        if any(h.get("provisional") for h in history):
            title += " · Includes provisional measurements"
        return dict(display="block"), title, hfig, bfig, tfig, cfig, stats_content, cmp_content

    # 5. Toggle job panel visibility
    @app.callback(
        Output("job-panel", "style"),
        Input("new-job-btn", "n_clicks"),
        Input("cancel-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def cb_toggle_panel(*_):
        trig = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else ""
        base = dict(
            background="#eaf2f8", borderRadius="8px", padding="20px",
            marginBottom="16px", border="1px solid #aed6f1",
        )
        if trig == "new-job-btn":
            return {**base, "display": "block"}
        return {**base, "display": "none"}

    # 6. Submit new job / re-run
    @app.callback(
        Output("submission", "children"),
        Input("submit-btn", "n_clicks"),
        Input("rerun-btn", "n_clicks"),
        State("job-partition", "value"),
        State("job-repeats", "value"),
        State("job-link", "value"),
        State("job-parallel", "value"),
        State("job-timeout", "value"),
        State("job-sample", "value"),
        State("job-seed", "value"),
        State("job-engine", "value"),
        State("exp-dd", "value"),
        prevent_initial_call=True,
    )
    def cb_submit(sub_n, rerun_n, partition, reps, link, par, tout, samp, seed, engine, eid):
        trig = (
            callback_context.triggered[0]["prop_id"].split(".")[0]
            if callback_context.triggered else ""
        )

        if trig == "rerun-btn":
            if eid is None:
                return "Select an existing experiment to re-run."
            conn = get_connection(db_path)
            exp = get_experiment_by_id(conn, eid)
            original = conn.execute(
                "SELECT max_parallel, timeout, sample_pct, seed FROM job_queue "
                "WHERE experiment_id=? ORDER BY id DESC LIMIT 1", (eid,)
            ).fetchone()
            conn.close()
            if not exp:
                return "Select an existing experiment to re-run."
            partition = exp["partition"]
            reps = exp["repeats"]
            link = exp["link_gbps"]
            engine = exp.get("engine", "mpi_fabric_check")
            par, tout, samp, seed = tuple(original) if original else (12, 300, 100.0, None)
        try:
            job_id = submit_job(db_path, partition, reps, link, par, tout, samp, seed, engine)
        except (ValueError, OSError, sqlite3.Error, OverflowError) as exc:
            return f"Submission failed — {exc}"
        return f"Submitted job #{job_id} on {partition} ({engine})."

    @app.callback(
        Output("job-lbl", "children"), Output("job-pct", "children"),
        Output("job-bar", "style"), Output("job-msg", "children"),
        Output("job-progress", "style"), Output("job-done", "data"),
        Output("active-job", "data"), Output("stop-btn", "disabled"),
        Output("submit-btn", "disabled"), Output("rerun-btn", "disabled"),
        Output("live-tick", "disabled"),
        Input("job-tick", "n_intervals"), Input("submission", "children"),
        State("job-done", "data"),
    )
    def cb_poll(_, notice, prev):
        job = current_job(db_path)
        if not job:
            return "", "", {}, "", dict(display="none"), no_update, None, True, False, False, True
        status = job["status"]
        active = status in ACTIVE
        stopping = active and bool(job["stop_requested"])
        pct = job["progress"] * 100 / job["total"] if job["total"] else 0
        color = {"complete": "#27ae60", "error": "#c0392b", "stopped": "#d68910"}.get(status, "#2980b9")
        bar = dict(height="100%", background=color, width=f"{pct:.1f}%")
        panel = dict(display="block", padding="16px", marginBottom="16px",
                     borderRadius="8px", border=f"1px solid {color}", background="#f8fafc")
        label = f"Job #{job['id']} · {job['partition']} · {job['engine']} · {status.title()}"
        msg = "Stop requested. Finishing current round…" if stopping else job["message"]
        done = job["id"] if not active and prev != job["id"] else no_update
        return (label, f"{pct:.0f} %", bar, msg or "Discovering nodes…", panel, done,
                job["id"] if active else None, not active or stopping, active, active, not active)

    @app.callback(Output("run-console", "style"), Output("run-console", "open"),
                  Output("console-title", "children"), Output("console-tick", "disabled"),
                  Output("console-state", "data"), Input("active-job", "data"),
                  Input("job-done", "data"), State("console-state", "data"))
    def console_state(active, done, previous):
        job_id = active or done
        if not job_id:
            return dict(display="none"), False, "", True, None
        state = dict(job=job_id, live=bool(active))
        if previous == state:
            return (no_update,) * 5
        style = dict(background="#0d1726", color="#e6edf6", borderRadius="10px",
                     overflow="hidden", border="1px solid #31455f", marginBottom="12px")
        if active:
            style.update(position="fixed", right="12px", top="12px", zIndex=1100,
                         width="min(390px, calc(100vw - 24px))", boxShadow="0 6px 24px #0004")
        label = "● Live console" if active else "Last console"
        return style, bool(active), f"{label}  ·  Job #{job_id}", not active, state

    @app.callback(Output("console-body", "children"), Output("console-cursor", "data"),
                  Input("console-tick", "n_intervals"), Input("console-state", "data"),
                  State("console-cursor", "data"))
    def console_lines(_, state, cursor):
        if not state:
            return [], None
        events = tail(db_path, state["job"])
        latest = [state["job"], events[-1][0] if events else 0, state["live"]]
        if latest == cursor:
            return no_update, no_update
        if not events:
            return ("Waiting for output…" if state["live"] else "No recorded output."), latest
        colors = dict(stdout="#b2f3ce", stderr="#ffada4", error="#ffada4",
                      cmd="#8bcaff", status="#f8d287")
        return [html.Div([
            html.Div(f"{stamp}  {source}", style=dict(color="#93a9c3", fontSize="10px")),
            html.Span(f"{stream}  ", style=dict(fontWeight=700)),
            body.rstrip("\n"),
        ], style=dict(color=colors.get(stream, "#e6edf6"), marginTop="7px"))
            for _, stamp, source, stream, body in events], latest

    app.clientside_callback(
        """function(children) {
            const panel = document.getElementById('console-body');
            if (!panel) return window.dash_clientside.no_update;
            if (!panel.dataset.follow) {
                panel.dataset.follow = 'yes';
                panel.addEventListener('scroll', () => {
                    const gap = panel.scrollHeight - panel.clientHeight - panel.scrollTop;
                    panel.dataset.follow = gap < 36 ? 'yes' : 'no';
                });
                panel.closest('details').addEventListener('toggle', () => {
                    if (panel.dataset.follow === 'yes') panel.scrollTop = panel.scrollHeight;
                });
            }
            if (panel.dataset.follow === 'yes') {
                requestAnimationFrame(() => { panel.scrollTop = panel.scrollHeight; });
            }
            return window.dash_clientside.no_update;
        }""",
        Output("console-scroll", "data"), Input("console-body", "children"))

    @app.callback(Output("confirm-stop", "displayed"), Output("confirm-stop", "message"),
                  Output("stop-target", "data"), Input("stop-btn", "n_clicks"),
                  State("active-job", "data"), prevent_initial_call=True)
    def ask_stop(_, job_id):
        return bool(job_id), f"Stop job #{job_id} after its current round and keep partial results?", job_id

    @app.callback(Output("submission", "children", allow_duplicate=True),
                  Input("confirm-stop", "submit_n_clicks"), State("stop-target", "data"),
                  prevent_initial_call=True)
    def cb_stop(_, job_id):
        if request_stop(db_path, job_id):
            return f"Stop requested for job #{job_id}."
        return "That job has already finished."

    @app.callback(Output("job-history", "children"), Input("job-done", "data"),
                  Input("active-job", "data"))
    def recent_jobs(_, active):
        jobs = get_job_history(db_path, limit=15)
        return html.Table([
            html.Thead(html.Tr([html.Th(t) for t in
                                ("Job", "Submitted (UTC)", "Partition", "Engine", "Status", "Experiment", "Details")])),
            html.Tbody([html.Tr([html.Td(v) for v in (
                j["id"], j["created_at"][:19], j["partition"], j["engine"], j["status"],
                j["experiment_id"] or "—", j["message"] or "—")]) for j in jobs])
        ], style=dict(width="100%", textAlign="left"))

    # 9. Delete experiment — trigger confirm dialog
    @app.callback(
        Output("delete-confirm", "displayed"),
        Output("delete-confirm", "message"),
        Output("delete-target", "data"),
        Input("delete-btn", "n_clicks"),
        State("exp-dd", "value"),
        prevent_initial_call=True,
    )
    def cb_delete_ask(_, eid):
        return eid is not None, f"Delete experiment #{eid} and all its results permanently?", eid

    # 10. Delete experiment — confirmed
    @app.callback(
        Output("exp-dd", "options", allow_duplicate=True),
        Output("exp-dd", "value", allow_duplicate=True),
        Input("delete-confirm", "submit_n_clicks"),
        State("delete-target", "data"),
        prevent_initial_call=True,
    )
    def cb_delete_confirmed(_, eid):
        if eid is None:
            return no_update, no_update
        conn = get_connection(db_path)
        if not delete_experiment(conn, eid):
            conn.close()
            return no_update, no_update
        exps = get_experiments(conn)
        conn.close()
        opts = [
            dict(
                label=(
                    f"#{e['id']}  {e['partition']}  "
                    f"{e['timestamp'][:19]}  "
                    f"({e['num_nodes']}n \u00d7{e['repeats']}r, {e.get('engine', 'mpi_fabric_check')})"
                ),
                value=e["id"],
            )
            for e in exps
        ]
        val = opts[0]["value"] if opts else None
        return opts, val

    # 11. Populate diff dropdowns from same experiment list
    @app.callback(
        Output("diff-exp-a", "options"),
        Output("diff-exp-b", "options"),
        Input("exp-dd", "options"),
        Input("diff-exp-a", "value"),
    )
    def cb_diff_opts(opts, a):
        with closing(get_connection(db_path)) as conn:
            engines = {e["id"]: e["engine"] for e in get_experiments(conn)}
        choices = [o for o in (opts or []) if o["value"] != a and
                   (a is None or engines.get(o["value"]) == engines.get(a))]
        return opts, [dict(label="All other same-engine experiments (pair mean)", value=HISTORY), *choices]

    # 11b. CSV export download
    @app.callback(
        Output("download-csv", "data"),
        Input("export-btn", "n_clicks"),
        State("exp-dd", "value"),
        State("db-path", "data"),
        prevent_initial_call=True,
    )
    def cb_export(_, eid, dbp):
        if eid is None:
            return no_update
        from .export import export_csv
        content = export_csv(eid, dbp)
        return dict(content=content, filename=f"pulsefabric_exp{eid}.csv")

    # 12. Diff heatmap
    @app.callback(
        Output("diff-heatmap", "figure"),
        Output("diff-summary", "children"),
        Input("diff-exp-a", "value"),
        Input("diff-exp-b", "value"),
        Input("diff-metric", "value"),
        State("db-path", "data"),
    )
    def cb_diff(eid_a, eid_b, metric, dbp):
        ef = go.Figure()
        if eid_a is None or eid_b is None or eid_a == eid_b:
            ef.update_layout(title="Select two different experiments", height=300,
                             xaxis=dict(visible=False), yaxis=dict(visible=False))
            return ef, ""

        try:
            with closing(get_connection(db_path)) as conn:
                conn.execute("BEGIN")
                result = compare(conn, eid_a, eid_b, metric)
        except ValueError as exc:
            return ef.update_layout(title=str(exc), height=280), ""
        rows = result["rows"]
        coverage = (f"{result['engine']} · Shared nodes {result['shared_nodes']} · {len(rows)} matched pairs · "
                    f"{result['only_a']} only in A · {result['only_b']} only in B · "
                    f"{result['missing']} missing metric")
        provisional = sum(r["provisional"] for r in rows)
        if provisional:
            coverage += f" · {provisional} provisional pairs computed from saved runs"
        if not rows:
            return ef.update_layout(title="No shared pairs with valid measurements", height=280), coverage

        nodes = sorted({r[k] for r in rows for k in ("node_a", "node_b")})
        n = len(nodes)
        # Avoid allocating a dense matrix for large or sparse clusters.
        if n <= 300:
            idx = {node: i for i, node in enumerate(nodes)}
            z = np.full((n, n), np.nan)
            hover = [[""] * n for _ in nodes]
            for r in rows:
                i, j = idx[r["node_a"]], idx[r["node_b"]]
                pct = f"{r['percent']:+.1f}%" if r["percent"] is not None else "N/A"
                z[j, i] = r["delta"]
                hover[j][i] = (f"{nodes[i]} ↔ {nodes[j]}<br>A {r['a']:.3f} · B {r['b']:.3f}"
                               f"<br>Δ {r['delta']:+.3f} ({pct}) · {r['outcome']}")
            limit = max(abs(r["delta"]) for r in rows) or 1
            fig = go.Figure(go.Heatmap(
                x=nodes, y=nodes, z=z, text=hover, hoverinfo="text", hoverongaps=False,
                colorscale="RdBu_r" if metric == "avg_latency" else "RdBu",
                zmin=-limit, zmax=limit, colorbar=dict(title="Δ")))
            fig.update_yaxes(autorange="reversed", type="category")
            fig.update_xaxes(tickangle=45, type="category")
        else:
            limit = max(abs(r["delta"]) for r in rows) or 1
            fig = go.Figure(go.Scattergl(
                x=[r["node_a"] for r in rows], y=[r["node_b"] for r in rows],
                mode="markers", marker=dict(
                    symbol="square", size=4, color=[r["delta"] for r in rows],
                    colorscale="RdBu_r" if metric == "avg_latency" else "RdBu",
                    cmin=-limit, cmax=limit, showscale=True, colorbar=dict(title="Δ")),
                hovertemplate="%{x} ↔ %{y}<br>Δ %{marker.color:+.3f}<extra></extra>"))
            fig.update_xaxes(type="category", categoryorder="array", categoryarray=nodes)
            fig.update_yaxes(type="category", categoryorder="array", categoryarray=nodes, autorange="reversed")
        target = "Other same-engine mean" if eid_b == HISTORY else f"#{eid_b}"
        fig.update_layout(title=f"{target} − #{eid_a} · {_PRETTY[metric]}",
                          height=min(900, max(440, 24 * n)))
        deltas = [r["delta"] for r in rows]
        stats = [(name, sum(r["outcome"] == name for r in rows))
                 for name in ("Improved", "Unchanged", "Degraded")]
        stats.extend([("Mean Δ", f"{np.mean(deltas):+.3f}"), ("Median Δ", f"{np.median(deltas):+.3f}")])
        return fig, html.Div([
            html.P(coverage),
            html.Div([html.Div([html.Small(k), html.H3(str(v))], style=_CARD) for k, v in stats],
                     style=dict(display="flex", gap="12px", flexWrap="wrap")),
            html.P("B − A, largest regressions first. B count is the number of contributing experiments. "
                   "Percent change is unavailable when A is zero."),
            html.Table([
                html.Thead(html.Tr([html.Th(t) for t in ("Pair", "A", "B", "B count", "Δ", "Δ %", "Result")])),
                html.Tbody([html.Tr([html.Td(v) for v in (
                    f"{r['node_a']} ↔ {r['node_b']}", f"{r['a']:.3f}", f"{r['b']:.3f}",
                    r["samples_b"], f"{r['delta']:+.3f}",
                    f"{r['percent']:+.1f}%" if r["percent"] is not None else "—", r["outcome"])])
                    for r in rows[:50]])
            ], style=dict(width="100%", textAlign="left")),
            html.Small(f"Showing {min(50, len(rows))} of {len(rows)} matched pairs. Export for all rows."),
        ])

    @app.callback(Output("diff-download", "data"), Input("diff-export", "n_clicks"),
                  State("diff-exp-a", "value"), State("diff-exp-b", "value"),
                  State("diff-metric", "value"), prevent_initial_call=True)
    def export_diff(_, a, b, metric):
        import csv
        import io
        try:
            with closing(get_connection(db_path)) as conn:
                conn.execute("BEGIN")
                rows = compare(conn, a, b, metric)["rows"]
        except ValueError:
            return no_update
        if not rows:
            return no_update
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return dict(content=stream.getvalue(), filename=f"diff_{a}_{b}_{metric}.csv")

    # 12b. Predictive analysis
    @app.callback(
        Output("predict-results", "children"),
        Input("predict-btn", "n_clicks"),
        State("predict-metric", "value"),
        State("db-path", "data"),
        prevent_initial_call=True,
    )
    def cb_predict(_, metric, dbp):
        from .predict import predict_failures

        predictions = predict_failures(db_path=dbp, metric=metric)
        if not predictions:
            return html.P("Not enough historical data for predictions (need ≥3 experiments).",
                          style=dict(color="#888"))

        risk_colors = {"critical": "#e74c3c", "high": "#e67e22", "medium": "#f39c12", "low": "#27ae60"}
        rows = []
        for p in predictions:
            if p.risk_level == "low":
                continue
            rows.append(html.Tr([
                html.Td(html.Span(
                    p.risk_level.upper(),
                    style=dict(
                        color="#fff", background=risk_colors.get(p.risk_level, "#888"),
                        padding="2px 8px", borderRadius="3px", fontSize="11px", fontWeight="700",
                    ),
                )),
                html.Td(f"{p.node_a} ↔ {p.node_b}"),
                html.Td(f"{p.current_value:.3f}"),
                html.Td(f"{p.predicted_value:.3f}"),
                html.Td(f"{p.slope:+.4f}"),
                html.Td(f"{p.r_squared:.2f}"),
            ]))

        if not rows:
            return html.P("All pairs look healthy — no at-risk pairs detected.",
                          style=dict(color="#27ae60", fontWeight="600"))

        header = html.Tr([
            html.Th("Risk"), html.Th("Pair"), html.Th("Current"),
            html.Th("Predicted"), html.Th("Slope"), html.Th("R²"),
        ])
        tbl = html.Table(
            style=dict(width="100%", borderCollapse="collapse"),
            children=[header] + rows,
        )

        # Risk summary counts
        risk_counts = {}
        for p in predictions:
            risk_counts[p.risk_level] = risk_counts.get(p.risk_level, 0) + 1

        summary_cards = []
        for level in ("critical", "high", "medium", "low"):
            count = risk_counts.get(level, 0)
            summary_cards.append(html.Div(style={**_CARD, "border": f"2px solid {risk_colors[level]}"}, children=[
                html.Div(level.upper(), style=dict(fontSize="11px", color="#888")),
                html.Div(str(count), style=dict(fontSize="18px", fontWeight="700", color=risk_colors[level])),
            ]))

        return html.Div([
            html.Div(style=dict(display="flex", gap="12px", marginBottom="12px"), children=summary_cards),
            tbl,
        ])

    # 13. Dark mode toggle
    _DARK_CSS = """
    #app-container { background: #1a1a2e !important; color: #e0e0e0 !important; }
    #app-container h1, #app-container h2, #app-container h3, #app-container h4,
    #app-container label, #app-container summary { color: #e0e0e0 !important; }
    #app-container p { color: #aaa !important; }
    #app-container hr { border-color: #444 !important; }
    .Select-control, .Select-menu-outer { background: #2a2a3e !important; color: #e0e0e0 !important; }
    .Select-value-label { color: #e0e0e0 !important; }
    #app-container input { background: #2a2a3e !important; color: #e0e0e0 !important;
                           border-color: #555 !important; }
    .js-plotly-plot .plotly .main-svg { background: #1a1a2e !important; }
    .js-plotly-plot .plotly .bg { fill: #1a1a2e !important; }
    """

    @app.callback(
        Output("dark-css", "children"),
        Output("dark-mode", "data"),
        Output("dark-toggle", "children"),
        Input("dark-toggle", "n_clicks"),
        State("dark-mode", "data"),
    )
    def cb_dark(n, is_dark):
        new_dark = not is_dark if n else False
        css = _DARK_CSS if new_dark else ""
        label = "\u2600 Light Mode" if new_dark else "\U0001f319 Dark Mode"
        return css, new_dark, label

    return app
