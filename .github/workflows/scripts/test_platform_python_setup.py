"""Runs the install step of the platform-python-setup action against a stand-in for uv."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ACTION = (
    Path(__file__).resolve().parents[2] / "actions/platform-python-setup/action.yml"
)


@unittest.skipIf(
    sys.platform == "win32" or shutil.which("timeout") is None,
    "needs coreutils timeout",
)
class InstallStepTests(unittest.TestCase):
    def run_step(self, *, hangs: int = 0, exit_code: int = 0):
        steps = yaml.safe_load(ACTION.read_text())["runs"]["steps"]
        [script] = [step["run"] for step in steps if "run" in step]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uv = root / "uv"
            uv.write_text(
                "#!/usr/bin/env bash\n"
                '[[ "$*" == "sync --locked" ]] || exit 90\n'
                'echo x >> "$CALLS"\n'
                'if (($(wc -l < "$CALLS") <= HANGS)); then exec sleep 60; fi\n'
                'exit "$EXIT_CODE"\n'
            )
            uv.chmod(0o755)
            calls, github_env = root / "calls", root / "github_env"
            result = subprocess.run(
                ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
                env={
                    **os.environ,
                    "PATH": f"{root}{os.pathsep}{os.environ['PATH']}",
                    "CALLS": str(calls),
                    "GITHUB_ENV": str(github_env),
                    "HANGS": str(hangs),
                    "EXIT_CODE": str(exit_code),
                    "ATTEMPT_SECONDS": "1",
                },
                timeout=50,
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
        result, calls, env = self.run_step(hangs=2)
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
