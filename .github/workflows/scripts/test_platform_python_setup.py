"""Runs the install step of the platform-python-setup action against stand-ins for uv
and timeout, so that no test has to wait or to finish within a time limit."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ACTION = (
    Path(__file__).resolve().parents[2] / "actions/platform-python-setup/action.yml"
)

# Runs the command, except in the first HANGS calls: those end like the real one does
# when it has stopped a command, with HANG_STATUS.
TIMEOUT = """#!/usr/bin/env bash
[[ "$1 $2" == "--kill-after=10 $ATTEMPT_SECONDS" ]] || exit 91
echo x >> "$CALLS"
if (($(wc -l < "$CALLS") <= HANGS)); then exit "$HANG_STATUS"; fi
exec "${@:3}"
"""
UV = """#!/usr/bin/env bash
[[ "$*" == "sync --locked" ]] || exit 90
exit "$EXIT_CODE"
"""


@unittest.skipIf(sys.platform == "win32", "needs bash")
class InstallStepTests(unittest.TestCase):
    def run_step(self, *, hangs: int = 0, hang_status: int = 124, exit_code: int = 0):
        steps = yaml.safe_load(ACTION.read_text())["runs"]["steps"]
        [step] = [step for step in steps if "run" in step]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, script in (("timeout", TIMEOUT), ("uv", UV)):
                (root / name).write_text(script)
                (root / name).chmod(0o755)
            calls, github_env = root / "calls", root / "github_env"
            result = subprocess.run(
                ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
                env={
                    **os.environ,
                    "PATH": f"{root}{os.pathsep}{os.environ['PATH']}",
                    "CALLS": str(calls),
                    "GITHUB_ENV": str(github_env),
                    "HANGS": str(hangs),
                    "HANG_STATUS": str(hang_status),
                    "EXIT_CODE": str(exit_code),
                    "ATTEMPT_SECONDS": step["env"]["ATTEMPT_SECONDS"],
                },
                capture_output=True,
                text=True,
            )
            env = github_env.read_text() if github_env.exists() else ""
            return result, len(calls.read_text().splitlines()), env

    def test_an_install_that_works_runs_once(self):
        result, calls, env = self.run_step()
        self.assertEqual((result.returncode, calls), (0, 1), result.stderr)
        self.assertEqual(env, "UV_NO_SYNC=1\n")

    def test_a_stuck_install_is_stopped_and_started_again(self):
        # 137: it didn't stop when asked to, and was killed.
        for hang_status in (124, 137):
            with self.subTest(hang_status=hang_status):
                result, calls, env = self.run_step(hangs=2, hang_status=hang_status)
                self.assertEqual((result.returncode, calls), (0, 3), result.stderr)
                self.assertEqual(result.stdout.count("::warning"), 2)
                self.assertEqual(env, "UV_NO_SYNC=1\n")

    def test_an_install_that_is_always_stuck_fails(self):
        result, calls, env = self.run_step(hangs=9)
        self.assertEqual((result.returncode, calls), (124, 3), result.stderr)
        self.assertEqual(env, "")

    def test_another_failure_is_not_tried_again(self):
        # An outdated lock file, for example.
        result, calls, env = self.run_step(exit_code=1)
        self.assertEqual((result.returncode, calls), (1, 1), result.stderr)
        self.assertEqual(env, "")


if __name__ == "__main__":
    unittest.main()
