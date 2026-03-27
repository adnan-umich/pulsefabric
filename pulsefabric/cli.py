"""PulseFabric CLI — HPC fabric benchmarking and visualization."""

import sys
import time

import click

from .db import delete_experiment, get_connection, get_experiments, init_db, prune_experiments
from .discover import discover_nodes, sample_nodes
from .runner import run_experiment, adaptive_retest


def _progress(completed: int, total: int, node_a: str, node_b: str, repeat: int, ok: bool):
    status = "OK" if ok else "FAIL"
    pct = completed / total * 100
    print(f"\r  [{completed}/{total}] ({pct:5.1f}%) {node_a} ↔ {node_b} rep {repeat} {status}   ", end="", flush=True)


@click.group()
@click.version_option(package_name="pulsefabric")
@click.option("--log-level", default="INFO", show_default=True,
              type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
              help="Logging verbosity")
@click.option("--log-json", is_flag=True, default=False, help="Emit JSON-structured logs")
def cli(log_level, log_json):
    """PulseFabric — HPC fabric benchmarking and visualization."""
    from .logging_config import setup_logging
    setup_logging(level=log_level, json_format=log_json)


@cli.command()
@click.option("--partition", "-p", required=True, help="Slurm partition name(s), comma-separated for multi-partition")
@click.option("--repeats", "-r", default=5, show_default=True, help="Runs per node pair")
@click.option("--link-rate", "-l", default=100.0, show_default=True, help="Link speed in Gb/s")
@click.option("--parallel", default=12, show_default=True, help="Max simultaneous pair tests")
@click.option("--binary", default=None, help="Path to mpi_fabric_check binary")
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
@click.option("--timeout", default=300, show_default=True, help="Timeout per pair run (seconds)")
@click.option("--sample", default=100.0, show_default=True, help="Percentage of nodes to test (1-100)")
@click.option("--seed", default=None, type=int, help="Random seed for reproducible sampling")
@click.option("--dry-run", is_flag=True, default=False, help="Show plan without running benchmarks")
@click.option("--engine", default="mpi_fabric_check", show_default=True,
              type=click.Choice(["mpi_fabric_check", "osu"]),
              help="Benchmark engine (mpi_fabric_check or osu micro-benchmarks)")
def run(partition, repeats, link_rate, parallel, binary, db_path, timeout, sample, seed, dry_run, engine):
    """Run a full fabric benchmark experiment."""
    partitions = [p.strip() for p in partition.split(",") if p.strip()]

    for part in partitions:
        click.echo(f"\n{'=' * 60}")
        click.echo(f"Partition: {part}")
        click.echo(f"{'=' * 60}")
        click.echo(f"Discovering nodes in partition '{part}'...")
        try:
            nodes = discover_nodes(part)
        except Exception as e:
            click.echo(f"ERROR discovering nodes: {e}", err=True)
            if len(partitions) > 1:
                click.echo(f"Skipping partition '{part}'", err=True)
                continue
            sys.exit(1)

        if len(nodes) < 2:
            click.echo(f"Need at least 2 usable nodes, found {len(nodes)}: {nodes}", err=True)
            if len(partitions) > 1:
                continue
            sys.exit(1)

        total_discovered = len(nodes)
        if sample < 100.0:
            nodes = sample_nodes(nodes, percent=sample, seed=seed)
            click.echo(f"Sampled {len(nodes)}/{total_discovered} nodes ({sample:.0f}%, seed={seed})")

        n = len(nodes)
        n_pairs = n * (n - 1) // 2
        total_runs = n_pairs * repeats

        click.echo(f"Found {n} nodes: {nodes[0]} … {nodes[-1]}")
        click.echo(f"Pairs: {n_pairs} | Repeats: {repeats} | Total runs: {total_runs}")
        click.echo(f"Link rate: {link_rate} Gb/s | Max parallel: {parallel} | Engine: {engine}")

        if dry_run:
            click.echo()
            click.echo("Nodes:")
            for node in nodes:
                click.echo(f"  {node}")
            click.echo("\n[dry-run] No benchmarks executed.")
            continue

        click.echo()

        t0 = time.time()
        experiment_id = run_experiment(
            nodes=nodes,
            partition=part,
            repeats=repeats,
            link_gbps=link_rate,
            max_parallel=parallel,
            binary=binary,
            db_path=db_path,
            timeout=timeout,
            progress_callback=_progress,
            engine=engine,
        )
        elapsed = time.time() - t0

        click.echo(f"\n\nExperiment #{experiment_id} complete — {n_pairs} pairs, {total_runs} runs, {elapsed:.0f}s")
        click.echo(f"Results stored in {db_path}")

    click.echo(f"\nLaunch dashboard:  pulsefabric dashboard --db {db_path}")


@cli.command()
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
@click.option("--host", default="0.0.0.0", show_default=True, help="Dashboard bind address")
@click.option("--port", default=8050, show_default=True, help="Dashboard port")
@click.option("--debug/--no-debug", default=False, help="Enable Dash debug mode")
def dashboard(db_path, host, port, debug):
    """Launch the interactive PulseFabric dashboard."""
    from .dashboard import create_app
    from .auth import apply_auth

    app = create_app(db_path)
    apply_auth(app)
    click.echo(f"Starting PulseFabric dashboard at http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)


@cli.command()
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
@click.option("--partition", "-p", default=None, help="Filter by partition")
def history(db_path, partition):
    """List past experiments."""
    conn = get_connection(db_path)
    init_db(conn)
    experiments = get_experiments(conn, partition)
    conn.close()

    if not experiments:
        click.echo("No experiments found.")
        return

    click.echo(f"{'ID':>4}  {'Timestamp':<26}  {'Partition':<12}  {'Nodes':>5}  {'Repeats':>7}  {'Link(Gb/s)':>10}  {'Engine':<18}")
    click.echo("-" * 95)
    for exp in experiments:
        eng = exp.get('engine', 'mpi_fabric_check')
        click.echo(
            f"{exp['id']:>4}  {exp['timestamp']:<26}  {exp['partition']:<12}  "
            f"{exp['num_nodes']:>5}  {exp['repeats']:>7}  {exp['link_gbps']:>10.0f}  {eng:<18}"
        )


@cli.command()
@click.argument("experiment_id", type=int)
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
@click.confirmation_option(prompt="Delete this experiment and all its data?")
def delete(experiment_id, db_path):
    """Delete an experiment and all its results."""
    conn = get_connection(db_path)
    init_db(conn)
    if delete_experiment(conn, experiment_id):
        click.echo(f"Experiment #{experiment_id} deleted.")
    else:
        click.echo(f"Experiment #{experiment_id} not found.", err=True)
        sys.exit(1)
    conn.close()


@cli.command()
@click.argument("experiment_id", type=int)
@click.option("--worst-pct", default=20.0, show_default=True, help="Percentage of worst pairs to re-test")
@click.option("--extra-repeats", default=10, show_default=True, help="Extra repeats for worst pairs")
@click.option("--metric", default="avg_latency", show_default=True,
              type=click.Choice(["avg_latency", "avg_uni", "avg_bidi"]),
              help="Metric to rank worst pairs by")
@click.option("--parallel", default=12, show_default=True, help="Max simultaneous pair tests")
@click.option("--binary", default=None, help="Path to benchmark binary (or OSU pt2pt dir)")
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
@click.option("--timeout", default=300, show_default=True, help="Timeout per pair run (seconds)")
@click.option("--link-rate", "-l", default=100.0, show_default=True, help="Link speed in Gb/s")
@click.option("--engine", default="mpi_fabric_check", show_default=True,
              type=click.Choice(["mpi_fabric_check", "osu"]),
              help="Benchmark engine")
def retest(experiment_id, worst_pct, extra_repeats, metric, parallel, binary, db_path, timeout, link_rate, engine):
    """Re-test the worst-performing pairs from an experiment."""
    click.echo(f"Adaptive re-test for experiment #{experiment_id} (worst {worst_pct}%, {extra_repeats} extra repeats)")

    t0 = time.time()
    eid = adaptive_retest(
        experiment_id=experiment_id,
        worst_pct=worst_pct,
        extra_repeats=extra_repeats,
        metric=metric,
        max_parallel=parallel,
        binary=binary,
        db_path=db_path,
        timeout=timeout,
        link_gbps=link_rate,
        progress_callback=_progress,
        engine=engine,
    )
    elapsed = time.time() - t0
    click.echo(f"\n\nRe-test complete for experiment #{eid} in {elapsed:.0f}s")


@cli.command()
@click.argument("experiment_id", type=int)
@click.option("--format", "fmt", default="csv", type=click.Choice(["csv", "json"]), show_default=True,
              help="Export format")
@click.option("--output", "-o", "output_path", default=None, help="Output file path (default: stdout)")
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
def export(experiment_id, fmt, output_path, db_path):
    """Export experiment results to CSV or JSON."""
    from .export import export_csv, export_json

    if fmt == "csv":
        data = export_csv(experiment_id, db_path)
    else:
        data = export_json(experiment_id, db_path)

    if output_path:
        with open(output_path, "w") as f:
            f.write(data)
        click.echo(f"Exported experiment #{experiment_id} to {output_path}")
    else:
        click.echo(data)


@cli.command()
@click.option("--keep-days", default=None, type=int, help="Delete experiments older than N days")
@click.option("--keep-last", default=None, type=int, help="Always keep the N most recent experiments")
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
@click.confirmation_option(prompt="This will permanently delete old experiments. Continue?")
def prune(keep_days, keep_last, db_path):
    """Delete old experiments based on retention policy."""
    if keep_days is None and keep_last is None:
        click.echo("Specify at least one of --keep-days or --keep-last", err=True)
        sys.exit(1)

    conn = get_connection(db_path)
    init_db(conn)
    deleted = prune_experiments(conn, keep_days=keep_days, keep_last=keep_last)
    conn.close()
    click.echo(f"Pruned {deleted} experiment(s).")


@cli.command()
@click.option("--metric", default="avg_latency", show_default=True,
              type=click.Choice(["avg_latency", "avg_uni", "avg_bidi"]),
              help="Metric to analyze")
@click.option("--steps", default=3, show_default=True, help="Experiments ahead to predict")
@click.option("--link-rate", "-l", default=100.0, show_default=True, help="Link speed in Gb/s")
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
def predict(metric, steps, link_rate, db_path):
    """Predict which node pairs are trending towards failure."""
    from .predict import predict_failures, format_predictions_text

    predictions = predict_failures(
        db_path=db_path,
        metric=metric,
        steps_ahead=steps,
        link_gbps=link_rate,
    )
    click.echo(format_predictions_text(predictions))


# ═══════════════════════════════════════════════════════════════════════
# Terminal dashboard (no web server)
# ═══════════════════════════════════════════════════════════════════════

@cli.group()
def report():
    """Terminal-based dashboard — no web server required."""


@report.command("summary")
@click.argument("experiment_id", type=int)
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
@click.option("--link-rate", "-l", default=None, type=float, help="Override link speed (Gb/s)")
def report_summary(experiment_id, db_path, link_rate):
    """Show health score and statistics for an experiment."""
    from .cli_dashboard import show_summary
    show_summary(db_path, experiment_id, link_rate)


@report.command("heatmap")
@click.argument("experiment_id", type=int)
@click.option("--metric", default="avg_latency", show_default=True,
              type=click.Choice(["avg_latency", "avg_uni", "avg_bidi"]),
              help="Metric to display")
@click.option("--max-nodes", default=30, show_default=True, help="Max nodes to show (truncates)")
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
def report_heatmap(experiment_id, metric, max_nodes, db_path):
    """Render a colour-coded heatmap of pair metrics in the terminal."""
    from .cli_dashboard import show_heatmap
    show_heatmap(db_path, experiment_id, metric, max_nodes)


@report.command("worst")
@click.argument("experiment_id", type=int)
@click.option("--metric", default="avg_latency", show_default=True,
              type=click.Choice(["avg_latency", "avg_uni", "avg_bidi"]),
              help="Metric to rank by")
@click.option("-n", "--top", "top_n", default=20, show_default=True, help="Number of pairs")
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
def report_worst(experiment_id, metric, top_n, db_path):
    """Show the worst-performing node pairs."""
    from .cli_dashboard import show_pairs
    show_pairs(db_path, experiment_id, metric, top_n, worst=True)


@report.command("best")
@click.argument("experiment_id", type=int)
@click.option("--metric", default="avg_latency", show_default=True,
              type=click.Choice(["avg_latency", "avg_uni", "avg_bidi"]),
              help="Metric to rank by")
@click.option("-n", "--top", "top_n", default=20, show_default=True, help="Number of pairs")
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
def report_best(experiment_id, metric, top_n, db_path):
    """Show the best-performing node pairs."""
    from .cli_dashboard import show_pairs
    show_pairs(db_path, experiment_id, metric, top_n, worst=False)


@report.command("pair")
@click.argument("experiment_id", type=int)
@click.argument("node_a")
@click.argument("node_b")
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
def report_pair(experiment_id, node_a, node_b, db_path):
    """Drill down into run-level detail for a specific node pair."""
    from .cli_dashboard import show_pair_detail
    show_pair_detail(db_path, experiment_id, node_a, node_b)


@report.command("list")
@click.option("--partition", "-p", default=None, help="Filter by partition")
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
def report_list(partition, db_path):
    """List all experiments with health scores."""
    from .cli_dashboard import list_experiments_table
    list_experiments_table(db_path, partition)


def main():
    cli()


if __name__ == "__main__":
    main()
