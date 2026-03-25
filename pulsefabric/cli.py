"""PulseFabric CLI — HPC fabric benchmarking and visualization."""

import sys
import time

import click

from .db import delete_experiment, get_connection, get_experiments, init_db
from .discover import discover_nodes, sample_nodes
from .runner import run_experiment


def _progress(completed: int, total: int, node_a: str, node_b: str, repeat: int, ok: bool):
    status = "OK" if ok else "FAIL"
    pct = completed / total * 100
    print(f"\r  [{completed}/{total}] ({pct:5.1f}%) {node_a} ↔ {node_b} rep {repeat} {status}   ", end="", flush=True)


@click.group()
@click.version_option(package_name="pulsefabric")
def cli():
    """PulseFabric — HPC fabric benchmarking and visualization."""
    pass


@cli.command()
@click.option("--partition", "-p", required=True, help="Slurm partition name")
@click.option("--repeats", "-r", default=5, show_default=True, help="Runs per node pair")
@click.option("--link-rate", "-l", default=100.0, show_default=True, help="Link speed in Gb/s")
@click.option("--parallel", default=12, show_default=True, help="Max simultaneous pair tests")
@click.option("--binary", default=None, help="Path to mpi_fabric_check binary")
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
@click.option("--timeout", default=300, show_default=True, help="Timeout per pair run (seconds)")
@click.option("--sample", default=100.0, show_default=True, help="Percentage of nodes to test (1-100)")
@click.option("--seed", default=None, type=int, help="Random seed for reproducible sampling")
@click.option("--dry-run", is_flag=True, default=False, help="Show plan without running benchmarks")
def run(partition, repeats, link_rate, parallel, binary, db_path, timeout, sample, seed, dry_run):
    """Run a full fabric benchmark experiment."""
    click.echo(f"Discovering nodes in partition '{partition}'...")
    try:
        nodes = discover_nodes(partition)
    except Exception as e:
        click.echo(f"ERROR discovering nodes: {e}", err=True)
        sys.exit(1)

    if len(nodes) < 2:
        click.echo(f"Need at least 2 usable nodes, found {len(nodes)}: {nodes}", err=True)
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
    click.echo(f"Link rate: {link_rate} Gb/s | Max parallel: {parallel}")

    if dry_run:
        click.echo()
        click.echo("Nodes:")
        for node in nodes:
            click.echo(f"  {node}")
        click.echo("\n[dry-run] No benchmarks executed.")
        return

    click.echo()

    t0 = time.time()
    experiment_id = run_experiment(
        nodes=nodes,
        partition=partition,
        repeats=repeats,
        link_gbps=link_rate,
        max_parallel=parallel,
        binary=binary,
        db_path=db_path,
        timeout=timeout,
        progress_callback=_progress,
    )
    elapsed = time.time() - t0

    click.echo(f"\n\nExperiment #{experiment_id} complete — {n_pairs} pairs, {total_runs} runs, {elapsed:.0f}s")
    click.echo(f"Results stored in {db_path}")
    click.echo(f"Launch dashboard:  pulsefabric dashboard --db {db_path}")


@cli.command()
@click.option("--db", "db_path", default="data/pulsefabric.db", show_default=True, help="SQLite database path")
@click.option("--host", default="0.0.0.0", show_default=True, help="Dashboard bind address")
@click.option("--port", default=8050, show_default=True, help="Dashboard port")
@click.option("--debug/--no-debug", default=False, help="Enable Dash debug mode")
def dashboard(db_path, host, port, debug):
    """Launch the interactive PulseFabric dashboard."""
    from .dashboard import create_app

    app = create_app(db_path)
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

    click.echo(f"{'ID':>4}  {'Timestamp':<26}  {'Partition':<12}  {'Nodes':>5}  {'Repeats':>7}  {'Link(Gb/s)':>10}")
    click.echo("-" * 75)
    for exp in experiments:
        click.echo(
            f"{exp['id']:>4}  {exp['timestamp']:<26}  {exp['partition']:<12}  "
            f"{exp['num_nodes']:>5}  {exp['repeats']:>7}  {exp['link_gbps']:>10.0f}"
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


def main():
    cli()


if __name__ == "__main__":
    main()
