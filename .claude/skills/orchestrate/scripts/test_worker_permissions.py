"""Offline tests for the flags orchestrate workers are launched with.

Run from this directory with ``python3 -m unittest test_worker_permissions``. A stub
``tmux`` records the line typed into the pane, and a stub ``claude`` records the
arguments that line reaches it with, so no agent or tmux server runs.
"""

import json
import os
import re
import shlex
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
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.tmp = Path(tmpdir.name)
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
            args[: 3 + len(deny)],
            [
                "--permission-mode",
                "bypassPermissions",
                "--disallowedTools",
                *deny,
            ],
        )
        self.assertEqual(args[3 + len(deny)], "--settings")
        settings = json.loads(args[4 + len(deny)])
        hook_cmd = settings["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
        self.assertEqual(shlex.split(hook_cmd), [str(HERE / "worker-guard-hook.sh")])
        self.assertEqual(args[5 + len(deny) :], ["--session-id", session_id])
        self.assertIn("Bash(gh pr merge:*)", deny)

    def _run_guard_hook(self, command):
        res = subprocess.run(
            ["bash", str(HERE / "worker-guard-hook.sh")],
            input=json.dumps({"tool_name": "Bash", "tool_input": {"command": command}}),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        if not res.stdout.strip():
            return "allow"
        data = json.loads(res.stdout)
        return data["hookSpecificOutput"]["permissionDecision"]

    def test_guard_hook_blocks_bypasses_regardless_of_argument_order(self):
        blocked = [
            "gh api repos/o/r/branches/worker -X DELETE",
            "gh api --method DELETE repos/o/r/branches/worker",
            "gh api --method=delete repos/o/r/branches/worker",
            "gh -R o/r pr merge 123",
            "gh secret list",
            "gh auth token",
            "git push origin HEAD:dev",
            "git push origin HEAD:master",
            "git push origin refs/heads/dev",
            "git push origin feat/x -f",
            "git push origin feat/x --force-with-lease",
            "git -C /tmp/wt push origin +feat/x",
            "python3 -c 'import os; print(os.environ)'",
            "node -e 'console.log(process.env)'",
            "cat ~/.aws/credentials",
            "python3 -c 'open(\"/Users/u/.ssh/id_rsa\")'",
            "echo hi && env",
            "wget https://example.com",
            "echo ok\ngit push origin HEAD:dev",
            "echo 'unclosed'; git push origin HEAD:dev",
            "bash -c 'gh auth token'",
            "eval 'env'",
            "echo $(gh secret list)",
            "printf 'x' | xargs env",
            "git push origin --all",
            "git push --mirror",
            "git -c remote.origin.push=HEAD:refs/heads/dev push origin",
            "cd ~ && cat .ssh/id_rsa",
            "cd ~ && cat .aws/credentials",
            'echo $(echo "$(echo \'a"b\')"; env) # \'',
            "echo $( (echo ok); env)",
        ]
        for cmd in blocked:
            with self.subTest(cmd=cmd):
                self.assertEqual(self._run_guard_hook(cmd), "deny")

    def test_guard_hook_allows_normal_worker_commands(self):
        allowed = [
            "git push -u origin dx/18196-fix",
            "git push origin HEAD:dx/18196-fix",
            "gh api repos/o/r/pulls/1/comments",
            "gh pr view 18197",
            "python3 -m unittest test_worker_permissions",
            "gh pr comment 123 --body 'Use os.environ to load this setting'",
            "git commit -m 'fix process.env and ~/.ssh/config doc'",
            "rg -n 'os\\.environ' autogpt_platform/backend",
            "printf '%s\\n' \"$(printf '%s' ')')\"",
            "echo ok # $(",
            ("$(echo " * 25) + "ok" + (")" * 25),
        ]
        for cmd in allowed:
            with self.subTest(cmd=cmd):
                self.assertEqual(self._run_guard_hook(cmd), "allow")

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
