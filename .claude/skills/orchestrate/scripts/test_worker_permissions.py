"""Offline tests for the flags orchestrate workers are launched with.

Run from this directory with ``python3 -m unittest test_worker_permissions``. A stub
``tmux`` records the line typed into the pane, and a stub ``claude`` records the
arguments that line reaches it with, so no agent or tmux server runs. Every test
gives the scripts a temporary HOME, where sourcing worker-permissions.sh installs
the guard hook.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
INSTALLED_HOOK = Path(".claude/orchestrator/scripts/worker-guard-hook.sh")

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


def utf8_locale():
    """An installed UTF-8 locale. Under the C locale spawn-agent's idle check reads
    the `❯` prompt bytewise as a spinner glyph and waits out its full 60 s."""
    try:
        names = subprocess.run(["locale", "-a"], capture_output=True, text=True).stdout.split()
    except OSError:
        names = []
    for name in ("C.UTF-8", "C.utf8", "en_US.UTF-8", "en_US.utf8"):
        if name in names:
            return name
    return next((n for n in names if n.lower().endswith((".utf-8", ".utf8"))), "C.UTF-8")


def source_permissions(home, script, cwd=HERE, shell="bash"):
    """Source worker-permissions.sh with HOME=home, then run `script`."""
    return subprocess.run(
        [shell, "-c", f". {shlex.quote(str(HERE / 'worker-permissions.sh'))} && {script}"],
        cwd=cwd,
        env={**os.environ, "HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=30,
    )


def deny_list(home):
    out = source_permissions(home, 'printf "%s\\n" "${WORKER_DENY[@]}"')
    if out.returncode:
        raise AssertionError(out.stderr)
    return out.stdout.splitlines()


def worker_settings(home, cwd=HERE):
    out = source_permissions(home, 'printf "%s" "$WORKER_SETTINGS_JSON"', cwd=cwd)
    if out.returncode:
        raise AssertionError(out.stderr)
    return json.loads(out.stdout)


def hook_command(settings):
    return settings["hooks"]["PreToolUse"][0]["hooks"][0]["command"]


def bash_payload(command):
    return json.dumps({"tool_name": "Bash", "tool_input": {"command": command}})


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
            "LC_ALL": utf8_locale(),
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

    def git_repo(self, branch):
        repo = self.tmp / f"repo-{branch.replace('/', '-')}"
        subprocess.run(["git", "init", "-q", "-b", branch, str(repo)], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.email=t@example.com", "-c", "user.name=t",
             "commit", "-q", "--allow-empty", "-m", "i"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "remote", "add", "origin", str(self.tmp / "origin.git")],
            check=True,
        )
        return repo

    def test_spawned_worker_gets_bypass_and_the_whole_deny_list(self):
        wt = self.tmp / "wt"
        subprocess.run(["git", "init", "-q", str(wt)], check=True)
        subprocess.run(
            ["git", "-C", str(wt), "-c", "user.email=t@example.com", "-c", "user.name=t",
             "commit", "-q", "--allow-empty", "-m", "i"],
            check=True,
        )
        subprocess.run(["git", "-C", str(wt), "branch", "-q", "spare/1"], check=True)
        spawn = subprocess.run(
            ["bash", "./spawn-agent.sh", "work", str(wt), "spare/1", "feat/x", "do it"],
            env=self.env,
            cwd=HERE,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(spawn.returncode, 0, spawn.stderr)
        args = self.run_line(self.launch_line())
        deny = deny_list(self.tmp)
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
        hook_cmd = hook_command(json.loads(args[4 + len(deny)]))
        # The worker runs the copy installed outside the checkout, and it works.
        self.assertIn(str(self.tmp / INSTALLED_HOOK), hook_cmd)
        self.assertEqual(
            (self.tmp / INSTALLED_HOOK).read_bytes(), (HERE / "worker-guard-hook.sh").read_bytes()
        )
        res = subprocess.run(
            ["sh", "-c", hook_cmd], input=bash_payload("gh secret list"),
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(json.loads(res.stdout)["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(args[5 + len(deny) :], ["--session-id", session_id])
        self.assertIn("Bash(gh pr merge:*)", deny)

    def _run_hook(self, payload, path=None, cwd=None):
        env = None if path is None else {**os.environ, "PATH": path}
        return subprocess.run(
            [shutil.which("bash"), str(HERE / "worker-guard-hook.sh")],
            input=payload,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=cwd,
            env=env,
        )

    def _run_guard_hook(self, command, cwd=None):
        res = self._run_hook(bash_payload(command), cwd=cwd)
        self.assertEqual(res.returncode, 0, res.stderr)
        if not res.stdout.strip():
            return "allow"
        data = json.loads(res.stdout)
        return data["hookSpecificOutput"]["permissionDecision"]

    def assertDecisions(self, decision, commands, cwd=None):
        for cmd in commands:
            with self.subTest(cmd=cmd):
                self.assertEqual(self._run_guard_hook(cmd, cwd=cwd), decision)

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
        self.assertDecisions("deny", blocked)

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
        self.assertDecisions("allow", allowed)

    def test_heredoc_bodies_are_data_but_what_they_expand_is_checked(self):
        # Claude Code writes commit and PR bodies as heredocs; an apostrophe in one
        # is text, not an open quote, and the body's lines are not commands.
        self.assertDecisions(
            "allow",
            [
                "git commit -m \"$(cat <<'EOF'\nfix: don't drop rules\nEOF\n)\"",
                "git commit -m \"$(cat <<EOF\nfix: don't drop rules\nEOF\n)\"",
                "gh pr create --title \"Don't drop rules\" --body \"$(cat <<'EOF'\n"
                "## Why\nIt's the worker's job; don't skip it.\nEOF\n)\"",
                "git commit -F - <<'EOF'\nfix: don't drop rules\nEOF",
                "cat <<'EOF' | gh pr create --title t --body-file -\nIt's fine.\nEOF",
                "cat > notes.md <<EOF\nIt's $(date +%F); don't panic.\nEOF",
                "cat <<-'EOF'\n\tit's indented\n\tEOF",
                "cat <<'A' > a.txt && cat <<B > b.txt\nit's A\nA\nit's B\nB",
                "git commit -F - <<'EOF'\nDon't run env or gh secret list here.\n"
                "git push origin dev\n$(gh auth token) stays text\nEOF",
                "git commit -m \"fix: don't drop rules\"",
                "gh pr comment 1 --body \"It's done; don't merge yet\"",
                "gh pr comment 1 --body 'It'\\''s done'",
                "cat <<< \"it's a here-string\"",
                "printf '%s\\n' $'it\\'s'",
                "echo $((1 << 2)) && x=$((1<<3)) && (( x <<= 1 ))",
            ],
        )
        # An unquoted delimiter still runs $(...), `...` and ${...} in the body.
        self.assertDecisions(
            "deny",
            [
                "cat <<EOF\n$(gh secret list)\nEOF",
                "cat <<EOF\n`gh auth token`\nEOF",
                "cat <<EOF\n${x:-$(gh secret list)}\nEOF",
                "git commit -m \"$(cat <<EOF\nit's $(gh auth token)\nEOF\n)\"",
                "git commit -m \"$(cat <<EOF\nit's `printenv`\nEOF\n)\"",
                "git commit -F - <<'EOF'\nit's fine\nEOF\ngh secret list",
                "cat <<'EOF' && gh secret list\nit's\nEOF",
                "echo \"$(cat <<'EOF'\nit's\nEOF\nenv)\"",
                "bash -c 'cat <<EOF\n$(gh secret list)\nEOF'",
            ],
        )

    def test_lookalike_heredocs_and_continuations_hide_nothing(self):
        self.assertDecisions(
            "deny",
            [
                # With an unquoted delimiter bash joins EO\ and F into the end line.
                "cat <<EOF\nEO\\\nF\ngh secret list\nEOF",
                # << in a subscript, arithmetic or ${...} is not a here-document.
                "a[1<<X ]=1\ngh secret list\nX",
                "a[1<<'X' ]=1\ngh secret list\nX",
                "echo $((1<<X))\ngh secret list\nX",
                "echo \"$((1<<'X'\n$(gh secret list)\nX\n))\"",
                "echo $[1<<X]\ngh secret list\nX",
                "echo ${x:-<<X}\ngh secret list\nX",
                # A comment after ')' and a $'...' string end where bash ends them.
                "(echo a)#<<X\ngh secret list\nX",
                "echo $'\\' <<X ' \\'\ngh secret list\nX",
                "git push origin HEAD:de\\\nv",
                "g\\\nh secret list",
                # Shapes bash versions read differently are refused.
                "echo \"$(cat <<EOF)\"\nbody\nEOF",
                "cat <<EOF; echo $(echo a\necho b)\nbody\nEOF",
                "echo $((echo a); gh secret list)",
                "((echo a); env)",
            ],
        )

    def test_programs_are_found_in_compound_commands_and_behind_redirections(self):
        self.assertDecisions(
            "deny",
            [
                "if true; then env; fi",
                "{ env; }",
                "(env)",
                "( gh secret list )",
                "cat <(gh auth token)",
                "diff <(printenv) /dev/null",
                "while true; do gh pr merge 1; done",
                "! printenv",
                "case x in x) wget http://example.com;; esac",
                "f() { env; }; f",
                "function f { printenv; }",
                ">/dev/null gh secret list",
                "2>/dev/null env",
                "gh 2>&1 secret list",
                "git push origin dev>/tmp/out",
                "git push origin \\; dev",
                "cat < ~/.aws/credentials",
                "sudo -u root env",
                "timeout -k 5 10 gh secret list",
                "stdbuf -o0 env",
                "setsid -f printenv",
                "ionice -c 3 env",
                "taskset 0x1 env",
            ],
        )
        self.assertDecisions(
            "allow",
            [
                "if [ -f x ]; then git status; fi",
                "for f in a b; do echo \"$f\"; done",
                "for ((i = 0; i < 3; i++)); do echo $i; done",
                "(cd sub && git status)",
                "timeout 60 python3 -m unittest",
                "diff <(git show a:f) <(git show b:f)",
                "git push origin feat/x 2>&1 | tail -5",
                "echo done >/dev/null 2>&1",
                "find . -name '*.py' -exec grep -l foo {} \\;",
            ],
        )

    def test_search_path_operands_still_deny_credential_files(self):
        for cmd in ("rg foo ~/.ssh/config", "rg -f ~/.ssh/config", "grep pattern ~/.aws/credentials"):
            with self.subTest(cmd=cmd):
                self.assertEqual(self._run_guard_hook(cmd), "deny")

    def test_every_bash_deny_rule_is_also_denied_by_the_hook(self):
        rules = [re.fullmatch(r"Bash\((.*):\*\)", r) for r in deny_list(self.tmp)]
        prefixes = [m.group(1) for m in rules if m]
        self.assertGreater(len(prefixes), 10)
        self.assertDecisions("deny", [p + suffix for p in prefixes for suffix in ("", " x")])

    def test_guard_hook_fails_closed(self):
        for payload in ("not json", "[1]", json.dumps({"tool_input": {"command": 5}})):
            with self.subTest(payload=payload):
                res = self._run_hook(payload)
                self.assertEqual(
                    json.loads(res.stdout)["hookSpecificOutput"]["permissionDecision"], "deny"
                )
        self.assertEqual(self._run_guard_hook(("$(echo " * 40) + "ok" + (")" * 40)), "deny")
        # No python3, or a python3 that fails: exit 2, which refuses the command.
        empty = self.tmp / "empty"
        empty.mkdir()
        res = self._run_hook(bash_payload("git status"), path=str(empty))
        self.assertEqual(res.returncode, 2, res.stderr)
        broken = self.tmp / "broken"
        broken.mkdir()
        (broken / "python3").write_text("#!/bin/sh\nexit 3\n")
        (broken / "python3").chmod(0o755)
        res = self._run_hook(bash_payload("git status"), path=f"{broken}{os.pathsep}{os.environ['PATH']}")
        self.assertEqual(res.returncode, 2, res.stderr)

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

    def test_pushing_head_or_with_a_redirection_checks_the_current_branch(self):
        on_dev = self.git_repo("dev")
        self.assertDecisions(
            "deny",
            [
                "git push origin HEAD",
                "git push -u origin @",
                "git push origin 2>/dev/null",
                "git push origin 0<<X\nX",
            ],
            cwd=on_dev,
        )
        self.assertDecisions("allow", ["git push origin HEAD:feat/x"], cwd=on_dev)
        on_feature = self.git_repo("feat/x")
        self.assertDecisions(
            "allow",
            ["git push origin HEAD", "git push -u origin @", "git push origin 2>/dev/null"],
            cwd=on_feature,
        )

    def test_the_hook_is_installed_outside_the_checkout_and_refuses_when_missing(self):
        # Sourced from another folder, the file still finds the hook beside it.
        settings = worker_settings(self.tmp, cwd=self.tmp)
        installed = self.tmp / INSTALLED_HOOK
        self.assertEqual(installed.read_bytes(), (HERE / "worker-guard-hook.sh").read_bytes())
        self.assertTrue(os.access(installed, os.X_OK))
        cmd = hook_command(settings)
        res = subprocess.run(
            ["sh", "-c", cmd], input=bash_payload("gh secret list"),
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(json.loads(res.stdout)["hookSpecificOutput"]["permissionDecision"], "deny")
        installed.unlink()
        res = subprocess.run(
            ["sh", "-c", cmd], input=bash_payload("git status"),
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("worker guard hook missing", res.stderr)

    def test_sourcing_fails_without_the_hook_beside_it(self):
        # Even with a copy installed by an earlier spawn, which may be stale.
        worker_settings(self.tmp)
        lone = self.tmp / "lone"
        lone.mkdir()
        shutil.copy(HERE / "worker-permissions.sh", lone)
        res = subprocess.run(
            ["bash", "-c", f". {shlex.quote(str(lone / 'worker-permissions.sh'))} && echo sourced"],
            env={**os.environ, "HOME": str(self.tmp)},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("sourced", res.stdout)
        self.assertIn("worker-guard-hook.sh", res.stderr)

    @unittest.skipIf(shutil.which("zsh") is None, "zsh is not installed")
    def test_sourcing_from_zsh_finds_the_hook(self):
        res = source_permissions(
            self.tmp, 'print -r -- "$WORKER_SETTINGS_JSON"', cwd=self.tmp, shell="zsh"
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(str(self.tmp / INSTALLED_HOOK), hook_command(json.loads(res.stdout)))

    def test_every_scripted_launch_uses_the_worker_flags(self):
        launches = 0
        for script in ("spawn-agent.sh", "run-loop.sh"):
            for line in (HERE / script).read_text().splitlines():
                if "send-keys" in line and "&& claude " in line:
                    launches += 1
                    self.assertIn(
                        "$(worker_claude_flags)", line, f"{script}: {line.strip()}"
                    )
                    self.assertNotIn(
                        "bypassPermissions", line, f"{script}: {line.strip()}"
                    )
        # spawn-agent.sh's launch, and run-loop.sh's --resume and --continue.
        self.assertEqual(launches, 3)


if __name__ == "__main__":
    unittest.main()
