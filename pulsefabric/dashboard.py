"""PulseFabric interactive dashboard — heatmap, drill-down, job submission, statistics."""

import threading

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, callback_context, dcc, html, no_update

from .db import (
    delete_experiment,
    get_connection,
    get_experiment_by_id,
    get_experiments,
    get_nodes_for_experiment,
    get_pair_history,
    get_pair_runs,
    get_pair_summary,
    init_db,
)

# ═══════════════════════════════════════════════════════════════════════
# Background job state
# ═══════════════════════════════════════════════════════════════════════

_lock = threading.Lock()
_job = dict(status="idle", progress=0, total=0, msg="", exp_id=None, error=None)
_cancel_event = threading.Event()


def _reset():
    _cancel_event.clear()
    with _lock:
        _job.update(status="idle", progress=0, total=0, msg="", exp_id=None, error=None)


def _run_bg(partition, repeats, link_gbps, max_parallel, timeout, sample_pct, seed, db_path):
    from .discover import discover_nodes, sample_nodes
    from .runner import ExperimentCancelled, run_experiment

    try:
        with _lock:
            _job.update(status="discovering", msg=f"Discovering nodes in '{partition}'\u2026")

        nodes = discover_nodes(partition)
        if len(nodes) < 2:
            with _lock:
                _job.update(status="error", error=f"Need \u2265 2 nodes, found {len(nodes)}")
            return

        if sample_pct < 100.0:
            nodes = sample_nodes(nodes, percent=sample_pct, seed=seed)

        n = len(nodes)
        npairs = n * (n - 1) // 2
        total = npairs * repeats

        with _lock:
            _job.update(
                status="running", total=total, progress=0,
                msg=f"Running: {n} nodes, {npairs} pairs \u00d7 {repeats} repeats \u2026",
            )

        def _cb(done, tot, a, b, rep, ok):
            mark = "\u2713" if ok else "\u2717"
            with _lock:
                _job["progress"] = done
                _job["msg"] = f"[{done}/{tot}] {a} \u2194 {b}  rep {rep}  {mark}"

        eid = run_experiment(
            nodes=nodes, partition=partition, repeats=repeats, link_gbps=link_gbps,
            max_parallel=max_parallel, db_path=db_path, timeout=timeout,
            progress_callback=_cb, cancel_event=_cancel_event,
        )

        with _lock:
            _job.update(
                status="complete", exp_id=eid,
                msg=f"Experiment #{eid} complete  ({n} nodes, {npairs} pairs)",
            )
    except ExperimentCancelled as exc:
        eid = exc.args[0] if exc.args else None
        with _lock:
            _job.update(
                status="stopped", exp_id=eid,
                msg=f"Experiment #{eid} stopped by user (partial results saved)",
            )
    except Exception as exc:
        with _lock:
            _job.update(status="error", error=str(exc), msg=f"Error: {exc}")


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
            html.H1("PulseFabric \u2014 Fabric Health", style=dict(marginBottom="4px")),
            html.P(
                "Explore node-to-node fabric performance.  Click any heatmap cell for run-level details.",
                style=dict(color="#666", marginTop=0),
            ),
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
                ],
            ),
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

            # ── job progress panel (hidden) ──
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

            # hidden stores + interval
            dcc.Store(id="db-path", data=db_path),
            dcc.Store(id="clicked-pair"),
            dcc.Store(id="job-done", data=0),
            dcc.Interval(id="job-tick", interval=800, disabled=True),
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
                    f"({e['num_nodes']}n \u00d7{e['repeats']}r)"
                ),
                value=e["id"],
            )
            for e in exps
        ]
        with _lock:
            new_id = _job.get("exp_id")
        val = new_id if new_id else (opts[0]["value"] if opts else None)
        return opts, val

    # 2. Heatmap + experiment-level summary
    @app.callback(
        Output("heatmap", "figure"),
        Output("exp-summary", "children"),
        Input("exp-dd", "value"),
        Input("metric-radio", "value"),
        State("db-path", "data"),
    )
    def cb_heatmap(eid, metric, dbp):
        empty = go.Figure().update_layout(
            title="No experiment selected",
            xaxis=dict(visible=False), yaxis=dict(visible=False),
        )
        if eid is None:
            return empty, ""

        conn = get_connection(dbp)
        nodes = get_nodes_for_experiment(conn, eid)
        summaries = get_pair_summary(conn, eid)
        conn.close()

        if not nodes:
            return empty, ""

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

        fig = go.Figure(data=go.Heatmap(
            z=mat, x=nodes, y=nodes, text=hov, hoverinfo="text",
            colorscale="RdYlGn", reversescale=("latency" in metric),
            colorbar=dict(title=_PRETTY.get(metric, metric)),
            zmin=np.nanmin(mat) if not np.all(np.isnan(mat)) else 0,
            zmax=np.nanmax(mat) if not np.all(np.isnan(mat)) else 1,
        ))
        fig.update_layout(
            title=f"Node-to-Node {_PRETTY.get(metric, metric)}",
            xaxis=dict(title="Node", tickangle=45, dtick=1),
            yaxis=dict(title="Node", autorange="reversed", dtick=1),
            height=max(500, 60 * n), width=max(600, 60 * n),
            clickmode="event",
        )

        # summary cards
        summary = ""
        if vals:
            st = _stats(vals)
            cards = [
                ("Pairs", f"{len(vals)}"),
                ("Mean", f"{st['mean']:.3f}"),
                ("Std", f"{st['std']:.3f}"),
                ("Min", f"{st['min']:.3f}"),
                ("Max", f"{st['max']:.3f}"),
                ("CV", f"{st['cv']:.1f}%"),
                ("Outlier Pairs", f"{st['outliers']}"),
            ]
            if worst:
                cards.append(("Worst Pair", worst))
            summary = html.Div(
                style=dict(display="flex", gap="12px", flexWrap="wrap", marginTop="8px"),
                children=[
                    html.Div(style=_CARD, children=[
                        html.Div(lbl, style=dict(fontSize="11px", color="#888", textTransform="uppercase")),
                        html.Div(val, style=dict(fontSize="18px", fontWeight="700")),
                    ]) for lbl, val in cards
                ],
            )
        return fig, summary

    # 3. Heatmap cell click
    @app.callback(
        Output("clicked-pair", "data"),
        Input("heatmap", "clickData"),
        State("exp-dd", "value"),
    )
    def cb_click(cd, eid):
        if not cd or eid is None:
            return None
        pt = cd["points"][0]
        a, b = pt["y"], pt["x"]
        if a == b:
            return None
        p = sorted([a, b])
        return dict(node_a=p[0], node_b=p[1], experiment_id=eid)

    # 4. Drill-down: histogram, box plot, trend, stats, comparison
    @app.callback(
        Output("drilldown", "style"),
        Output("dd-title", "children"),
        Output("dd-hist", "figure"),
        Output("dd-box", "figure"),
        Output("dd-trend", "figure"),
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
            return hide, "", ef, ef, ef, "", ""

        na, nb, eid = pair["node_a"], pair["node_b"], pair["experiment_id"]
        rk = _RAW[metric]
        label = _PRETTY[metric]

        conn = get_connection(dbp)
        runs = get_pair_runs(conn, eid, na, nb)
        history = get_pair_history(conn, na, nb)
        conn.close()

        if not runs:
            return hide, "", ef, ef, ef, "", ""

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
            ci = next((i for i, h in enumerate(history) if h["experiment_id"] == eid), None)
            if ci is not None:
                tfig.add_trace(go.Scatter(
                    x=[ts[ci]], y=[avgs[ci]], mode="markers",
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

        if len(history) >= 2:
            cur_h = next((h for h in history if h["experiment_id"] == eid), None)
            prev_list = [h for h in history if h["experiment_id"] != eid]

            if cur_h and prev_list:
                prev = prev_list[-1]
                pv = prev[metric]
                if pv and pv != 0:
                    delta = (avg - pv) / abs(pv) * 100
                    direction = "higher" if delta > 0 else "lower"
                    if "latency" in metric:
                        quality = "worse" if delta > 0 else "better"
                    else:
                        quality = "better" if delta > 0 else "worse"
                    qcolor = "#e74c3c" if quality == "worse" else "#27ae60"

                    conn2 = get_connection(dbp)
                    prev_runs = get_pair_runs(conn2, prev["experiment_id"], na, nb)
                    conn2.close()
                    pvals = [r[rk] for r in prev_runs] if prev_runs else []
                    d = _cohens_d(values, pvals) if pvals else None

                    cmp.append(html.Div(style=dict(marginBottom="14px"), children=[
                        html.Strong("vs. Previous Experiment"),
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

            all_avgs = [h[metric] for h in history if h[metric] is not None]
            if all_avgs:
                at_mu = float(np.mean(all_avgs))
                at_sd = float(np.std(all_avgs)) if len(all_avgs) > 1 else 0.0
                delta_at = (avg - at_mu) / abs(at_mu) * 100 if at_mu else 0
                zscore = (avg - at_mu) / at_sd if at_sd else 0

                if "latency" in metric:
                    better = sum(1 for x in all_avgs if x > avg) / len(all_avgs) * 100
                else:
                    better = sum(1 for x in all_avgs if x < avg) / len(all_avgs) * 100

                cmp.append(html.Div(style=dict(marginBottom="14px"), children=[
                    html.Strong("vs. All-Time"),
                    html.P(
                        f"All-time mean: {at_mu:.3f} \u00b1 {at_sd:.3f}  ({len(all_avgs)} experiments)",
                        style=dict(margin="4px 0"),
                    ),
                    html.P(f"\u0394 {delta_at:+.1f} %  |  z-score = {zscore:+.2f}",
                           style=dict(margin="4px 0")),
                    html.P(f"Better than {better:.0f} % of experiments",
                           style=dict(margin="4px 0")),
                ]))

        if not cmp:
            cmp = [html.P("Run more experiments to unlock comparisons.",
                          style=dict(color="#888"))]
        cmp_content = [html.H4("\U0001f4c8 Comparison", style=dict(marginTop="0"))] + cmp

        title = f"{na} \u2194 {nb} \u2014 {label}"
        return dict(display="block"), title, hfig, bfig, tfig, stats_content, cmp_content

    # 5. Toggle job panel visibility
    @app.callback(
        Output("job-panel", "style"),
        Input("new-job-btn", "n_clicks"),
        Input("cancel-btn", "n_clicks"),
        Input("submit-btn", "n_clicks"),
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
        Output("job-progress", "style", allow_duplicate=True),
        Output("job-tick", "disabled", allow_duplicate=True),
        Input("submit-btn", "n_clicks"),
        Input("rerun-btn", "n_clicks"),
        State("job-partition", "value"),
        State("job-repeats", "value"),
        State("job-link", "value"),
        State("job-parallel", "value"),
        State("job-timeout", "value"),
        State("job-sample", "value"),
        State("job-seed", "value"),
        State("exp-dd", "value"),
        State("db-path", "data"),
        prevent_initial_call=True,
    )
    def cb_submit(sub_n, rerun_n, partition, reps, link, par, tout, samp, seed, eid, dbp):
        trig = (
            callback_context.triggered[0]["prop_id"].split(".")[0]
            if callback_context.triggered else ""
        )

        with _lock:
            if _job["status"] in ("discovering", "running"):
                return no_update, no_update

        prog = dict(
            display="block", background="#fef9e7", borderRadius="8px",
            padding="16px", marginBottom="16px", border="1px solid #f9e79f",
        )

        if trig == "rerun-btn":
            if eid is None:
                return no_update, no_update
            conn = get_connection(dbp)
            exp = get_experiment_by_id(conn, eid)
            conn.close()
            if not exp:
                return no_update, no_update
            partition = exp["partition"]
            reps = exp["repeats"]
            link = exp["link_gbps"]
            par, tout, samp, seed = 12, 300, 100.0, None
        else:
            if not partition:
                return no_update, no_update

        _reset()
        threading.Thread(
            target=_run_bg,
            args=(
                partition, int(reps or 5), float(link or 100),
                int(par or 12), int(tout or 300),
                float(samp or 100), int(seed) if seed else None,
                dbp,
            ),
            daemon=True,
        ).start()

        return prog, False  # show progress, enable polling

    # 7. Poll job progress
    @app.callback(
        Output("job-lbl", "children"),
        Output("job-pct", "children"),
        Output("job-bar", "style"),
        Output("job-msg", "children"),
        Output("job-tick", "disabled"),
        Output("job-progress", "style"),
        Output("job-done", "data"),
        Input("job-tick", "n_intervals"),
        State("job-done", "data"),
    )
    def cb_poll(_, prev):
        with _lock:
            s = dict(_job)

        pct = (s["progress"] / s["total"] * 100) if s["total"] else 0
        bar = dict(
            height="100%", borderRadius="4px",
            transition="width .4s ease", width=f"{pct:.0f}%",
        )
        base = dict(borderRadius="8px", padding="16px", marginBottom="16px")

        if s["status"] == "idle":
            return (
                no_update, no_update, no_update, no_update,
                True, {**base, "display": "none"}, no_update,
            )

        if s["status"] == "discovering":
            bar.update(background="linear-gradient(90deg,#f39c12,#f1c40f)", width="100%")
            return (
                "\U0001f50d Discovering nodes\u2026", "",
                bar, s["msg"], False,
                {**base, "display": "block", "background": "#fef9e7", "border": "1px solid #f9e79f"},
                no_update,
            )

        if s["status"] == "running":
            bar["background"] = "linear-gradient(90deg,#3498db,#2ecc71)"
            return (
                "\U0001f504 Running\u2026", f"{pct:.0f} %",
                bar, s["msg"], False,
                {**base, "display": "block", "background": "#fef9e7", "border": "1px solid #f9e79f"},
                no_update,
            )

        if s["status"] == "complete":
            bar.update(background="#2ecc71", width="100%")
            return (
                "\u2705 Complete!", "100 %",
                bar, s["msg"], True,
                {**base, "display": "block", "background": "#eafaf1", "border": "1px solid #82e0aa"},
                (prev or 0) + 1,
            )

        if s["status"] == "stopped":
            bar.update(background="#f39c12")
            return (
                "\u23f9 Stopped", f"{pct:.0f} %",
                bar, s["msg"], True,
                {**base, "display": "block", "background": "#fef5e7", "border": "1px solid #f9cf58"},
                (prev or 0) + 1,
            )

        # error
        bar.update(background="#e74c3c", width="100%")
        return (
            "\u274c Error", "",
            bar, s["error"] or s["msg"], True,
            {**base, "display": "block", "background": "#fdedec", "border": "1px solid #f5b7b1"},
            no_update,
        )

    # 8. Stop running job
    @app.callback(
        Output("job-lbl", "children", allow_duplicate=True),
        Input("stop-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def cb_stop(_):
        with _lock:
            if _job["status"] not in ("discovering", "running"):
                return no_update
        _cancel_event.set()
        with _lock:
            _job["msg"] = "Stopping after current round…"
        return "\u23f3 Stopping\u2026"

    # 9. Delete experiment — trigger confirm dialog
    @app.callback(
        Output("delete-confirm", "displayed"),
        Input("delete-btn", "n_clicks"),
        State("exp-dd", "value"),
        prevent_initial_call=True,
    )
    def cb_delete_ask(_, eid):
        if eid is None:
            return False
        return True

    # 10. Delete experiment — confirmed
    @app.callback(
        Output("exp-dd", "options", allow_duplicate=True),
        Output("exp-dd", "value", allow_duplicate=True),
        Input("delete-confirm", "submit_n_clicks"),
        State("exp-dd", "value"),
        State("db-path", "data"),
        prevent_initial_call=True,
    )
    def cb_delete_confirmed(_, eid, dbp):
        if eid is None:
            return no_update, no_update
        conn = get_connection(dbp)
        delete_experiment(conn, eid)
        exps = get_experiments(conn)
        conn.close()
        opts = [
            dict(
                label=(
                    f"#{e['id']}  {e['partition']}  "
                    f"{e['timestamp'][:19]}  "
                    f"({e['num_nodes']}n \u00d7{e['repeats']}r)"
                ),
                value=e["id"],
            )
            for e in exps
        ]
        val = opts[0]["value"] if opts else None
        return opts, val

    return app
