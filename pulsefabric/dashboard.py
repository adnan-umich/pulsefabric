"""PulseFabric interactive dashboard — heatmap + drill-down histograms."""

import json

import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, callback_context, dcc, html

from .db import (
    get_connection,
    get_experiments,
    get_nodes_for_experiment,
    get_pair_history,
    get_pair_runs,
    get_pair_summary,
    init_db,
)

# ──────────────────────────────── app factory ────────────────────────────────


def create_app(db_path: str) -> Dash:
    app = Dash(
        __name__,
        title="PulseFabric",
        suppress_callback_exceptions=True,
    )

    app.layout = html.Div(
        style={"fontFamily": "Segoe UI, Roboto, sans-serif", "margin": "20px 40px"},
        children=[
            html.H1("PulseFabric — Fabric Health Dashboard", style={"marginBottom": "5px"}),
            html.P("Click any heatmap cell to see run-level histograms and historical trends.",
                   style={"color": "#666", "marginTop": 0}),
            html.Hr(),
            # ── controls row ──
            html.Div(
                style={"display": "flex", "gap": "20px", "alignItems": "center", "flexWrap": "wrap"},
                children=[
                    html.Div([
                        html.Label("Experiment"),
                        dcc.Dropdown(id="experiment-dropdown", style={"width": "350px"}),
                    ]),
                    html.Div([
                        html.Label("Metric"),
                        dcc.RadioItems(
                            id="metric-radio",
                            options=[
                                {"label": "Latency (µs)", "value": "avg_latency"},
                                {"label": "Uni BW (Gb/s)", "value": "avg_uni"},
                                {"label": "Bidi BW (Gb/s)", "value": "avg_bidi"},
                            ],
                            value="avg_latency",
                            inline=True,
                        ),
                    ]),
                    html.Button("Refresh", id="refresh-btn", n_clicks=0,
                                style={"height": "36px", "marginTop": "20px"}),
                ],
            ),
            html.Br(),
            # ── heatmap ──
            dcc.Loading(dcc.Graph(id="heatmap", config={"displayModeBar": True})),
            html.Br(),
            # ── drill-down panel ──
            html.Div(id="drilldown-panel", style={"display": "none"}, children=[
                html.H3(id="drilldown-title"),
                html.Div(
                    style={"display": "flex", "gap": "30px", "flexWrap": "wrap"},
                    children=[
                        html.Div([
                            html.H4("Current Experiment — Run-by-Run"),
                            dcc.Graph(id="histogram-chart"),
                        ], style={"flex": "1", "minWidth": "400px"}),
                        html.Div([
                            html.H4("Historical Trend"),
                            dcc.Graph(id="trend-chart"),
                        ], style={"flex": "1", "minWidth": "400px"}),
                    ],
                ),
                html.Div(id="comparison-text",
                          style={"marginTop": "10px", "padding": "12px",
                                 "background": "#f4f4f4", "borderRadius": "8px"}),
            ]),
            # hidden stores
            dcc.Store(id="db-path", data=db_path),
            dcc.Store(id="clicked-pair", data=None),
        ],
    )

    # ────────────────────── callbacks ──────────────────────

    @app.callback(
        Output("experiment-dropdown", "options"),
        Output("experiment-dropdown", "value"),
        Input("refresh-btn", "n_clicks"),
        State("db-path", "data"),
    )
    def refresh_experiments(n_clicks, db_path):
        conn = get_connection(db_path)
        init_db(conn)
        exps = get_experiments(conn)
        conn.close()
        options = [
            {"label": f"#{e['id']}  {e['partition']}  {e['timestamp'][:19]}  ({e['num_nodes']} nodes, ×{e['repeats']})",
             "value": e["id"]}
            for e in exps
        ]
        value = options[0]["value"] if options else None
        return options, value

    @app.callback(
        Output("heatmap", "figure"),
        Input("experiment-dropdown", "value"),
        Input("metric-radio", "value"),
        State("db-path", "data"),
    )
    def update_heatmap(exp_id, metric, db_path):
        if exp_id is None:
            return go.Figure().update_layout(
                title="No experiment selected",
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
            )

        conn = get_connection(db_path)
        nodes = get_nodes_for_experiment(conn, exp_id)
        summaries = get_pair_summary(conn, exp_id)
        conn.close()

        n = len(nodes)
        idx = {name: i for i, name in enumerate(nodes)}

        # Build matrix (NaN on diagonal and missing pairs)
        matrix = np.full((n, n), np.nan)
        hover_text = [["" for _ in range(n)] for _ in range(n)]
        std_key = metric.replace("avg_", "std_")

        for s in summaries:
            i, j = idx.get(s["node_a"]), idx.get(s["node_b"])
            if i is None or j is None:
                continue
            val = s[metric]
            std = s.get(std_key, 0) or 0
            matrix[i][j] = val
            matrix[j][i] = val
            label = f"{s['node_a']} ↔ {s['node_b']}<br>{metric}: {val:.3f} ± {std:.3f}"
            hover_text[i][j] = label
            hover_text[j][i] = label

        # Color scale: for latency lower is better (reversed), for BW higher is better
        if "latency" in metric:
            colorscale = "RdYlGn"  # red=high(bad), green=low(good)
        else:
            colorscale = "RdYlGn"
            # For BW we want green=high, red=low — same scale is fine

        pretty = {"avg_latency": "Latency (µs)", "avg_uni": "Uni BW (Gb/s)", "avg_bidi": "Bidi BW (Gb/s)"}

        fig = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=nodes,
                y=nodes,
                text=hover_text,
                hoverinfo="text",
                colorscale=colorscale,
                reversescale=("latency" in metric),
                colorbar=dict(title=pretty.get(metric, metric)),
                zmin=np.nanmin(matrix) if not np.all(np.isnan(matrix)) else 0,
                zmax=np.nanmax(matrix) if not np.all(np.isnan(matrix)) else 1,
            )
        )
        fig.update_layout(
            title=f"Node-to-Node {pretty.get(metric, metric)}",
            xaxis=dict(title="Node", tickangle=45, dtick=1),
            yaxis=dict(title="Node", autorange="reversed", dtick=1),
            height=max(500, 60 * n),
            width=max(600, 60 * n),
            clickmode="event",
        )
        return fig

    @app.callback(
        Output("clicked-pair", "data"),
        Input("heatmap", "clickData"),
        State("experiment-dropdown", "value"),
        State("db-path", "data"),
    )
    def on_cell_click(click_data, exp_id, db_path):
        if not click_data or exp_id is None:
            return None
        point = click_data["points"][0]
        node_a = point["y"]
        node_b = point["x"]
        if node_a == node_b:
            return None
        # Ensure consistent ordering
        pair = sorted([node_a, node_b])
        return {"node_a": pair[0], "node_b": pair[1], "experiment_id": exp_id}

    @app.callback(
        Output("drilldown-panel", "style"),
        Output("drilldown-title", "children"),
        Output("histogram-chart", "figure"),
        Output("trend-chart", "figure"),
        Output("comparison-text", "children"),
        Input("clicked-pair", "data"),
        State("metric-radio", "value"),
        State("db-path", "data"),
    )
    def update_drilldown(pair_data, metric, db_path):
        hidden = {"display": "none"}
        empty_fig = go.Figure()

        if pair_data is None:
            return hidden, "", empty_fig, empty_fig, ""

        node_a = pair_data["node_a"]
        node_b = pair_data["node_b"]
        exp_id = pair_data["experiment_id"]
        run_metric = metric.replace("avg_", "").replace("std_", "")  # latency, uni, bidi
        raw_key = {"avg_latency": "latency_us", "avg_uni": "uni_gbps", "avg_bidi": "bidi_gbps"}[metric]
        pretty = {"avg_latency": "Latency (µs)", "avg_uni": "Uni BW (Gb/s)", "avg_bidi": "Bidi BW (Gb/s)"}

        conn = get_connection(db_path)
        runs = get_pair_runs(conn, exp_id, node_a, node_b)
        history = get_pair_history(conn, node_a, node_b)
        conn.close()

        if not runs:
            return hidden, "", empty_fig, empty_fig, ""

        # ── histogram of current runs ──
        values = [r[raw_key] for r in runs]
        run_labels = [f"Run {r['run_number']}" for r in runs]
        avg_val = np.mean(values)
        std_val = np.std(values)

        colors = []
        for v in values:
            if "latency" in metric:
                colors.append("#2ecc71" if v <= avg_val else "#e74c3c")
            else:
                colors.append("#2ecc71" if v >= avg_val else "#e74c3c")

        hist_fig = go.Figure(
            data=go.Bar(x=run_labels, y=values, marker_color=colors, text=[f"{v:.3f}" for v in values], textposition="auto")
        )
        hist_fig.add_hline(y=avg_val, line_dash="dash", line_color="blue",
                           annotation_text=f"avg={avg_val:.3f}")
        hist_fig.update_layout(
            yaxis_title=pretty[metric],
            height=350,
            margin=dict(t=30, b=40),
        )

        # ── historical trend ──
        if history:
            timestamps = [h["timestamp"][:19] for h in history]
            avgs = [h[metric] for h in history]
            stds = [h.get(metric.replace("avg_", "std_"), 0) or 0 for h in history]

            trend_fig = go.Figure()
            trend_fig.add_trace(go.Scatter(
                x=timestamps, y=avgs,
                mode="lines+markers",
                name="Average",
                error_y=dict(type="data", array=stds, visible=True),
                marker=dict(size=8),
            ))
            # Highlight the current experiment
            current_idx = None
            for i, h in enumerate(history):
                if h["experiment_id"] == exp_id:
                    current_idx = i
                    break
            if current_idx is not None:
                trend_fig.add_trace(go.Scatter(
                    x=[timestamps[current_idx]], y=[avgs[current_idx]],
                    mode="markers",
                    marker=dict(size=14, color="red", symbol="star"),
                    name="This experiment",
                ))
            trend_fig.update_layout(
                yaxis_title=pretty[metric],
                height=350,
                margin=dict(t=30, b=40),
            )
        else:
            trend_fig = go.Figure()
            trend_fig.update_layout(title="No historical data yet")

        # ── comparison text ──
        comparison_parts = [
            f"Current experiment: avg = {avg_val:.3f}, std = {std_val:.3f} ({len(values)} runs)"
        ]
        if len(history) >= 2:
            current_entry = next((h for h in history if h["experiment_id"] == exp_id), None)
            prev_entries = [h for h in history if h["experiment_id"] != exp_id]
            if current_entry and prev_entries:
                prev_latest = prev_entries[-1]
                prev_val = prev_latest[metric]
                if prev_val and prev_val != 0:
                    delta_pct = (avg_val - prev_val) / abs(prev_val) * 100
                    direction = "higher" if delta_pct > 0 else "lower"
                    if "latency" in metric:
                        quality = "worse" if delta_pct > 0 else "better"
                    else:
                        quality = "better" if delta_pct > 0 else "worse"
                    comparison_parts.append(
                        f"vs. Previous experiment: {delta_pct:+.1f}% ({direction}) → {quality}"
                    )

            all_avgs = [h[metric] for h in history if h[metric] is not None]
            if all_avgs:
                alltime_avg = np.mean(all_avgs)
                delta_alltime = (avg_val - alltime_avg) / abs(alltime_avg) * 100 if alltime_avg != 0 else 0
                comparison_parts.append(f"vs. All-time avg ({alltime_avg:.3f}): {delta_alltime:+.1f}%")

        comparison_html = [html.P(p) for p in comparison_parts]

        title = f"{node_a} ↔ {node_b} — {pretty[metric]}"
        return {"display": "block"}, title, hist_fig, trend_fig, comparison_html

    return app
