#!/usr/bin/env python3
"""Runs the Playwright suite, and ends a Playwright that is done but doesn't exit.

Playwright has passed every test, written its reports and then hung for hours.
The JSON report is the last one it writes, so once that is there the process
gets a short time to exit. If it stays, the log gets what it still holds open,
the process is ended, and the report decides: only one that is complete and
clean, by the same check as the step after this one, passes.

Everything else is left alone. An exit code of Playwright's own always stands,
and without a report nothing is ended here: the step's time limit does that.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from validate_playwright_json import validate_report

POLL_SECONDS = 0.5
# How long Node gets at most to write its report, and a process to end when asked.
REPORT_SECONDS = 30
ANSWER_SECONDS = 5
MAX_LINES = 80


def _read_report(path: Path) -> object | None:
    """The finished report; None while it is missing or half written."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None


def _processes(suite: int) -> list[int]:
    """The suite and all that it started: what is in its session, and the
    children of these, as a browser gets a session of its own."""
    listed = _output("ps", "-eo", "pid=,ppid=,sid=")
    table = [tuple(map(int, line.split())) for line in listed]
    found = {pid for pid, _, session in table if session == suite}
    while more := {pid for pid, parent, _ in table if parent in found} - found:
        found |= more
    return sorted(found)


def _is_running(suite: subprocess.Popen[bytes]) -> bool:
    """Whether the suite, or anything it started, is still there."""
    suite.poll()
    try:
        os.killpg(suite.pid, 0)
    except ProcessLookupError:
        return False
    return True


def _say(title: str, lines: list[str]) -> None:
    print(f"--- {title}")
    for line in lines[:MAX_LINES]:
        print(f"  {line[:300]}")
    if len(lines) > MAX_LINES:
        print(f"  … and {len(lines) - MAX_LINES} more")


def _output(*command: str) -> list[str]:
    if not shutil.which(command[0]):
        return [f"{command[0]} isn't here"]
    ran = subprocess.run(command, capture_output=True, text=True, timeout=30)
    return ran.stdout.splitlines()


def _node_report(pid: int, directory: Path) -> list[str]:
    """What keeps a Node process alive, from the diagnostic report it writes on
    SIGUSR2 (``--report-on-signal``). Only these parts of it are printed."""
    for path in directory.glob(f"*.{pid}.*"):
        report = _read_report(path)
        if not isinstance(report, dict):
            continue
        stack = report.get("javascriptStack") or {}
        lines = ["JavaScript: " + str(stack.get("message", ""))]
        lines += [f"  {line}" for line in stack.get("stack") or []]
        lines += [
            f"native: {frame['symbol']}"
            for frame in report.get("nativeStack") or []
            if frame.get("symbol")
        ]
        handles = [h for h in report.get("libuv") or [] if h.get("is_active")]
        # The ones that keep it alive come first.
        handles.sort(key=lambda handle: not handle.get("is_referenced"))
        for handle in handles:
            handle.pop("address", None)
            keeps = "keeps it alive" if handle.get("is_referenced") else "open"
            lines.append(f"{keeps}: {json.dumps(handle, sort_keys=True)}")
        return lines
    return []


def describe(suite: int, node_reports: Path) -> None:
    """Writes into the log what the processes of the suite still hold open."""
    pids = _processes(suite)
    listed = ",".join(map(str, pids))
    _say(
        "its processes",
        _output("ps", "-p", listed, "-o", "pid,ppid,stat,etimes,wchan:24,args"),
    )
    sockets = _output("ss", "-tnp")
    held = [line for line in sockets if any(f"pid={pid}," in line for pid in pids)]
    _say("its connections", held)
    nodes = []
    for pid in pids:
        try:
            threads = [
                f"{(task / 'comm').read_text().strip()}: "
                f"{(task / 'wchan').read_text().strip()}"
                for task in sorted(Path(f"/proc/{pid}/task").iterdir())
            ]
            files = [os.readlink(fd) for fd in Path(f"/proc/{pid}/fd").iterdir()]
            is_node = Path(os.readlink(f"/proc/{pid}/exe")).name == "node"
            if is_node and _takes_signal(pid, signal.SIGUSR2):
                os.kill(pid, signal.SIGUSR2)
                nodes.append(pid)
        except OSError:
            # It went away meanwhile, or isn't ours to look at.
            continue
        _say(f"threads of {pid}", threads)
        _say(f"open files of {pid}", sorted(files))
    deadline = time.monotonic() + REPORT_SECONDS
    for pid in nodes:
        while not (lines := _node_report(pid, node_reports)):
            if time.monotonic() > deadline:
                lines = ["no answer: it is stuck, and not in JavaScript"]
                break
            time.sleep(POLL_SECONDS)
        _say(f"Node's own report of {pid}", lines)


def _takes_signal(pid: int, wanted: signal.Signals) -> bool:
    """Whether the process handles the signal, which would end it otherwise."""
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("SigCgt:"):
            return bool(int(line.split()[1], 16) & 1 << (wanted - 1))
    return False


def _kill(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _end(suite: subprocess.Popen[bytes]) -> None:
    started = _processes(suite.pid)
    for asked in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(suite.pid, asked)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + ANSWER_SECONDS
        while time.monotonic() < deadline and _is_running(suite):
            time.sleep(0.1)
    _kill(started)


def _own_exit_code(code: int) -> int:
    """As a shell gives it: 128 and the signal's number for one that ended it."""
    return code if code >= 0 else 128 - code


def run(
    command: list[str],
    report_path: Path,
    *,
    min_tests: int,
    allow_known_failures: bool,
    exit_seconds: float,
) -> int:
    # One from an earlier run must not speak for this one.
    report_path.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as node_reports:
        options = (
            f"{os.environ.get('NODE_OPTIONS', '')} --report-on-signal "
            f"--report-exclude-env --report-directory={node_reports}"
        )
        suite = subprocess.Popen(
            command,
            start_new_session=True,
            env={**os.environ, "NODE_OPTIONS": options.strip()},
        )

        def pass_on(number: int, _frame: object) -> None:
            _end(suite)
            raise SystemExit(128 + number)

        signal.signal(signal.SIGINT, pass_on)
        signal.signal(signal.SIGTERM, pass_on)

        while (code := suite.poll()) is None and _read_report(report_path) is None:
            time.sleep(POLL_SECONDS)
        deadline = time.monotonic() + exit_seconds
        while (code := suite.poll()) is None and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS)
        if code is not None:
            return _own_exit_code(code)

        print(
            f"Playwright wrote its report {exit_seconds:g} s ago and hasn't exited.",
            flush=True,
        )
        try:
            describe(suite.pid, Path(node_reports))
        except Exception as problem:
            print(f"Could not say all that it holds open: {problem!r}")
        # It may have exited by itself meanwhile. Its own code stands then: only
        # a Playwright that the kill really ended is judged by its report.
        if (code := suite.poll()) is not None:
            return _own_exit_code(code)
        started = _processes(suite.pid)
        suite.kill()
        code = suite.wait()
        _kill(started)
        if code != -signal.SIGKILL:
            return _own_exit_code(code)

    try:
        count = validate_report(
            _read_report(report_path),
            min_tests=min_tests,
            allow_known_failures=allow_known_failures,
        )
    except ValueError as problem:
        print(
            "::error title=Playwright didn't exit::It was ended, and its report "
            f"doesn't pass: {problem}"
        )
        return 1
    print(
        "::warning title=Playwright didn't exit::It was ended. Its report passed "
        f"its checks, with {count} tests. What it still held open is in this "
        "step's log."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--min-tests", type=int, required=True)
    parser.add_argument("--allow-known-failures", action="store_true")
    parser.add_argument("--exit-seconds", type=float, default=60)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.min_tests < 1 or not command:
        print("--min-tests must be at least 1, and a command must follow --")
        return 2
    return run(
        command,
        args.report,
        min_tests=args.min_tests,
        allow_known_failures=args.allow_known_failures,
        exit_seconds=args.exit_seconds,
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    raise SystemExit(main())
