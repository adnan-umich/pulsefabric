"""Bounded, best-effort console for concurrent dashboard benchmark processes."""
from __future__ import annotations

import codecs
import os
import selectors
import shlex
import sqlite3
import subprocess
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def _path(db_path):
    return Path(str(db_path) + ".console.sqlite")


def start_console(db_path, job_id):
    # Keep log traffic separate from the experiment and cancellation database.
    try:
        with closing(sqlite3.connect(_path(db_path), timeout=0.1)) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, job INTEGER, stamp TEXT, source TEXT, stream TEXT, body TEXT
            )""")
            conn.execute("DELETE FROM events")
        return (str(db_path), job_id)
    except sqlite3.Error:
        return None


def emit(console, source, stream, body):
    if not console or not body:
        return
    path, job = console
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    try:
        with closing(sqlite3.connect(_path(path), timeout=0.05)) as conn, conn:
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("INSERT INTO events(job,stamp,source,stream,body) VALUES(?,?,?,?,?)",
                         (job, stamp, source, stream, body[-4096:]))
            conn.execute("DELETE FROM events WHERE id <= last_insert_rowid() - 256")
    except sqlite3.Error:
        # A busy or unavailable console must never abort a benchmark.
        pass


def tail(db_path, job_id):
    path = _path(db_path)
    if not path.is_file():
        return []
    try:
        with closing(sqlite3.connect(path, timeout=0.1)) as conn:
            rows = conn.execute(
                "SELECT id,stamp,source,stream,body FROM events WHERE job=? ORDER BY id DESC LIMIT 64",
                (job_id,)).fetchall()
        return rows[::-1]
    except sqlite3.Error:
        return []


def run_command(cmd, timeout, console=None, source=""):
    """Tee both pipes to the console while keeping full output for the parsers."""
    if not console:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    emit(console, source, "cmd", shlex.join(cmd))
    output = {"stdout": [], "stderr": []}
    try:
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as proc, selectors.DefaultSelector() as poll:
            deadline = time.monotonic() + timeout
            try:
                for stream in output:
                    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    poll.register(getattr(proc, stream), selectors.EVENT_READ, (stream, decoder))
                while poll.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    for key, _ in poll.select(remaining):
                        stream, decoder = key.data
                        chunk = os.read(key.fd, 4096)
                        if not chunk:
                            poll.unregister(key.fd)
                        text = decoder.decode(chunk, final=not chunk)
                        if text:
                            output[stream].append(text)
                            emit(console, source, stream, text)
                code = proc.wait(timeout=max(0, deadline - time.monotonic()))
            except BaseException:
                proc.kill()
                raise
    except (OSError, subprocess.TimeoutExpired) as exc:
        emit(console, source, "error", str(exc))
        raise
    if code:
        emit(console, source, "error", f"Exit code {code}")
    return subprocess.CompletedProcess(cmd, code, "".join(output["stdout"]), "".join(output["stderr"]))
