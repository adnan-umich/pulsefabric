"""Detached benchmark process. Progress and cancellation are scoped to a job ID."""
import sys
from contextlib import closing

from .console import emit, start_console
from .db import compute_and_store_summary, get_connection
from .discover import discover_nodes, sample_nodes
from .jobqueue import update_job
from .runner import ExperimentCancelled, run_experiment


def execute(path, job_id):
    with closing(get_connection(path)) as conn:
        with conn:
            if not conn.execute(
                "UPDATE job_queue SET status='discovering' WHERE id=? AND managed=1 AND status='queued'",
                (job_id,)
            ).rowcount:
                return
        job = conn.execute("SELECT * FROM job_queue WHERE id=?", (job_id,)).fetchone()

        class StopRequest:
            def is_set(self):
                return bool(conn.execute("SELECT stop_requested FROM job_queue WHERE id=?",
                                         (job_id,)).fetchone()[0])

        console = start_console(path, job_id)
        stop = StopRequest()
        failed = 0

        def progress(done, total, a, b, rep, ok):
            nonlocal failed
            failed += int(not ok)
            with conn:
                conn.execute("UPDATE job_queue SET progress=?, total=?, message=? WHERE id=?",
                             (done, total, f"{done}/{total} · {a} ↔ {b} · repeat {rep} · {failed} failed", job_id))

        try:
            if stop.is_set():
                raise ExperimentCancelled(None)
            nodes = discover_nodes(job["partition"], console=console)
            if len(nodes) < 2:
                raise ValueError(f"Need at least two usable nodes, found {len(nodes)}.")
            nodes = sample_nodes(nodes, job["sample_pct"], job["seed"])
            total = len(nodes) * (len(nodes) - 1) // 2 * job["repeats"]
            with conn:
                conn.execute("UPDATE job_queue SET status='running', total=?, message=? WHERE id=?",
                             (total, f"Benchmarking {len(nodes)} nodes", job_id))
            eid = run_experiment(
                nodes=nodes, partition=job["partition"], repeats=job["repeats"],
                link_gbps=job["link_gbps"], max_parallel=job["max_parallel"],
                timeout=job["timeout"], engine=job["engine"], db_path=path,
                progress_callback=progress, cancel_event=stop, job_id=job_id, console=console)
            status = "error" if failed == total else "complete"
            message = f"Experiment #{eid} · {total - failed}/{total} successful · {failed} failed"
        except ExperimentCancelled as exc:
            eid = exc.args[0]
            status, message = "stopped", "Stopped by user. Partial results retained."
        except Exception as exc:
            eid = conn.execute("SELECT experiment_id FROM job_queue WHERE id=?", (job_id,)).fetchone()[0]
            if eid:
                compute_and_store_summary(conn, eid)
            status, message = "error", str(exc)
        emit(console, "worker", "error" if status == "error" else "status", message)
        update_job(job_id, status, eid, message, path)


if __name__ == "__main__":
    execute(sys.argv[1], int(sys.argv[2]))
