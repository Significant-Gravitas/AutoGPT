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

    def _run_guard_hook(self, command, cwd=None):
        res = subprocess.run(
            ["bash", str(HERE / "worker-guard-hook.sh")],
            input=json.dumps({"tool_name": "Bash", "tool_input": {"command": command}}),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
            cwd=cwd,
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
            # '#' after an escaped space is still part of the word, so the
            # substitution runs. A real comment (space before '#') stays allowed.
            "echo foo\\ #$(printenv)",
            "echo foo\\ #$(",
            "bash -xc 'gh -R o/r pr merge 1'",
            "bash -xic 'env'",
            "nice -n 10 gh -R o/r pr merge 1",
            "nice --adjustment=10 env",
            "command -p env",
            "time -p env",
            "exec -a runner gh -R o/r pr merge 1",
            'target=dev; git push origin "HEAD:$target"',
            'git push origin "HEAD:${target}"',
            "python3 -c 'import os; print(os.getenv(\"AWS_SECRET_ACCESS_KEY\"))'",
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
            "echo foo #$(printenv)",
            ("$(echo " * 25) + "ok" + (")" * 25),
            "rg -F '~/.ssh/config' .",
            "rg -e ~/.ssh/config .",
            "printf '%s\\n' '" + "\n" + "' gh -R o/r pr merge 1",
            "printf '%s' '' gh -R o/r pr merge 1",
            "python3 -c 'print(1)'",
            "git push origin 'HEAD:feat/x'",
            "nice git status",
            "bash -xc 'git status'",
            "time -p git status",
            # `command -v`/`-V` prints a description and does not run the command.
            "command -v env",
            "command -V printenv",
            "command -pv env",
        ]
        for cmd in allowed:
            with self.subTest(cmd=cmd):
                self.assertEqual(self._run_guard_hook(cmd), "allow")

    def test_search_path_operands_still_deny_credential_files(self):
        for cmd in ("rg foo ~/.ssh/config", "rg -f ~/.ssh/config", "grep pattern ~/.aws/credentials"):
            with self.subTest(cmd=cmd):
                self.assertEqual(self._run_guard_hook(cmd), "deny")

    def test_plain_git_push_uses_the_branch_push_remote(self):
        repo = self.tmp / "repo"
        subprocess.run(["git", "init", "-q", "-b", "feat/x", str(repo)], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True
        )
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "i"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "remote", "add", "origin", str(self.tmp / "origin.git")],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "remote", "add", "upstream", str(self.tmp / "upstream.git")],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "config", "remote.upstream.push", "HEAD:refs/heads/dev"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "config", "branch.feat/x.pushRemote", "upstream"],
            check=True,
        )
        self.assertEqual(self._run_guard_hook("git push", cwd=repo), "deny")
        self.assertEqual(self._run_guard_hook("git push origin feat/x", cwd=repo), "allow")
        subprocess.run(
            ["git", "-C", str(repo), "config", "remote.upstream.push", "HEAD:refs/heads/feat/x"],
            check=True,
        )
        self.assertEqual(self._run_guard_hook("git push", cwd=repo), "allow")
        subprocess.run(
            ["git", "-C", str(repo), "config", "--unset", "branch.feat/x.pushRemote"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "config", "branch.feat/x.remote", "upstream"],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "config",
                "remote.upstream.push",
                "refs/heads/feat/x:refs/heads/master",
            ],
            check=True,
        )
        self.assertEqual(self._run_guard_hook("git push", cwd=repo), "deny")
        self.assertEqual(self._run_guard_hook("git push origin", cwd=repo), "allow")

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
