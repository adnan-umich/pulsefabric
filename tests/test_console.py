import os
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from pulsefabric.console import emit, run_command, start_console, tail
from pulsefabric.dashboard import create_app
from pulsefabric.jobqueue import ACTIVE, current_job, submit_job


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = str(Path(tmp.name) / "test.db")

    def test_live_output_before_exit_and_timeout(self):
        console = start_console(self.db, 7)
        flag = Path(self.db + ".release")
        command = [sys.executable, "-u", "-c",
                   "import sys,time,os\nassert sys.stdin.read()==''\n"
                   "print('partial', end='')\nprint('warning',file=sys.stderr)\n"
                   "while not os.path.exists(sys.argv[1]): time.sleep(.02)\n"
                   "print(' done')", str(flag)]
        with ThreadPoolExecutor() as pool:
            task = pool.submit(run_command, command, 5, console, "A ↔ B")
            try:
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    streams = {row[-2]: row[-1] for row in tail(self.db, 7)}
                    if "stdout" in streams and "stderr" in streams:
                        break
                    time.sleep(.02)
                self.assertFalse(task.done())
                self.assertEqual(streams["stdout"], "partial")
                self.assertEqual(streams["stderr"], "warning\n")
            finally:
                flag.touch()
            self.assertEqual(task.result().stdout, "partial done\n")
        with self.assertRaises(subprocess.TimeoutExpired):
            run_command([sys.executable, "-c", "import time;time.sleep(2)"], .1, console)
        self.assertEqual(tail(self.db, 7)[-1][-2], "error")
        self.assertEqual(tail(self.db, 8), [])

    def test_dashboard_console(self):
        app = create_app(self.db)
        self.assertEqual(app.server.test_client().get("/_dash-layout").status_code, 200)
        def callback(name):
            return next(v["callback"].__wrapped__ for k, v in app.callback_map.items() if name in k)
        panel = callback("run-console.style")
        body = callback("console-body.children")
        style, opened, _, disabled, state = panel(3, 0, None)
        self.assertEqual(style["position"], "fixed")
        self.assertTrue(opened)
        self.assertFalse(disabled)
        emit(start_console(self.db, 3), "A ↔ B", "stderr", "test warning")
        self.assertIn("test warning", str(body(1, state, None)))
        style, opened, _, disabled, _ = panel(None, 3, state)
        self.assertNotIn("position", style)
        self.assertFalse(opened)
        self.assertTrue(disabled)

    def test_detached_worker_both_engines(self):
        folder = Path(self.db).parent
        for name, script in (
            ("sinfo", "echo 'A idle'; echo 'B idle'"),
            ("mpirun", "echo diagnostic >&2; case \"$*\" in *osu_*) echo '256 2.0';; "
                       "*) echo '256 1.5 20 40';; esac"),
        ):
            executable = folder / name
            executable.write_text("#!/bin/sh\n" + script + "\n")
            executable.chmod(0o700)
        with patch.dict(os.environ, PATH=str(folder) + os.pathsep + os.environ["PATH"]):
            for engine in ("mpi_fabric_check", "osu"):
                if engine == "osu":
                    # Supply the test benchmark directory without changing deployment paths.
                    from pulsefabric.osu import run_osu_pair
                    console = start_console(self.db, 9)
                    result = run_osu_pair("A", "B", 100, str(folder), 5, console=console)
                    self.assertTrue(result["ok"], result)
                    events = tail(self.db, 9)
                    self.assertEqual(sum(e[-2] == "cmd" for e in events), 3)
                else:
                    jid = submit_job(self.db, "standard", 1, 100, 1, 30, 100, 0, engine)
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        job = current_job(self.db)
                        if job["status"] not in ACTIVE:
                            break
                        time.sleep(.05)
                    self.assertEqual(job["status"], "complete", job)
                    events = tail(self.db, jid)
                self.assertIn("diagnostic", str(events))
                self.assertIn("stdout", str(events))
                self.assertIn("A ↔ B", str(events))
