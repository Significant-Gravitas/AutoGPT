"""Offline tests for the flags orchestrate workers are launched with.

Run from this directory with ``python3 -m unittest test_worker_permissions``. A stub
``tmux`` records the line typed into the pane, and a stub ``claude`` records the
arguments that line reaches it with, so no agent or tmux server runs.
"""

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

TMUX_STUB = """#!/bin/bash
case "$1" in
  new-window) echo 3 ;;
  send-keys) printf '%s\\n' "$4" >> "$SENT_KEYS" ;;
  display-message) echo node ;;
  capture-pane) echo '❯ ' ;;
esac
exit 0
"""

CLAUDE_STUB = """#!/bin/bash
for a in "$@"; do printf '%s\\n' "$a"; done > "$CLAUDE_ARGS"
"""


def deny_list():
    out = subprocess.run(
        ["bash", "-c", '. ./worker-permissions.sh; printf "%s\\n" "${WORKER_DENY[@]}"'],
        cwd=HERE,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.splitlines()


class WorkerFlagsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        for name, body in (("tmux", TMUX_STUB), ("claude", CLAUDE_STUB)):
            stub = self.tmp / name
            stub.write_text(body)
            stub.chmod(0o755)
        self.sent = self.tmp / "sent"
        self.args = self.tmp / "args"
        self.env = {
            "PATH": f"{self.tmp}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.tmp),
            # spawn-agent's idle check greps for multibyte spinner glyphs; under the C
            # locale `❯` matches that bracket bytewise and the wait runs its full 60 s.
            "LC_ALL": "en_US.UTF-8",
            "SENT_KEYS": str(self.sent),
            "CLAUDE_ARGS": str(self.args),
            "ORCHESTRATOR_STATE_FILE": str(self.tmp / "state.json"),
        }
        (self.tmp / "state.json").write_text(json.dumps({"active": True, "agents": []}))

    def launch_line(self):
        # Match the launch command itself: an objective can mention `.claude/` paths.
        lines = [l for l in self.sent.read_text().splitlines() if "&& claude " in l]
        self.assertEqual(len(lines), 1, lines)
        return lines[0]

    def run_line(self, line):
        """Type the launch line into a shell, the way the pane would run it."""
        subprocess.run(["bash", "-c", line], env=self.env, check=True, timeout=30)
        return self.args.read_text().splitlines()

    def test_spawned_worker_gets_bypass_and_the_whole_deny_list(self):
        wt = self.tmp / "wt"
        subprocess.run(["git", "init", "-q", str(wt)], check=True)
        subprocess.run(
            ["git", "-C", str(wt), "commit", "-q", "--allow-empty", "-m", "i"],
            check=True,
        )
        subprocess.run(["git", "-C", str(wt), "branch", "-q", "spare/1"], check=True)
        subprocess.run(
            ["bash", "./spawn-agent.sh", "work", str(wt), "spare/1", "feat/x", "do it"],
            env=self.env,
            cwd=HERE,
            capture_output=True,
            timeout=120,
        )
        args = self.run_line(self.launch_line())
        deny = deny_list()
        session_id = json.loads((self.tmp / "state.json").read_text())["agents"][0][
            "session_id"
        ]
        self.assertEqual(
            args,
            [
                "--permission-mode",
                "bypassPermissions",
                "--disallowedTools",
                *deny,
                "--session-id",
                session_id,
            ],
        )
        self.assertIn("Bash(gh pr merge:*)", deny)

    def test_every_scripted_launch_uses_the_worker_flags(self):
        for script in ("spawn-agent.sh", "run-loop.sh"):
            for line in (HERE / script).read_text().splitlines():
                if "send-keys" in line and re.search(r"\bclaude --", line):
                    self.assertIn(
                        "$(worker_claude_flags)", line, f"{script}: {line.strip()}"
                    )
                    self.assertNotIn(
                        "bypassPermissions", line, f"{script}: {line.strip()}"
                    )


if __name__ == "__main__":
    unittest.main()
