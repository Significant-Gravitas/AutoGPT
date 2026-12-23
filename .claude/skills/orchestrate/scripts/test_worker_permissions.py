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
import time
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

# For run-loop.sh: when the loop first polls the pane, it shows a shell, so claude
# has exited; after that it shows claude's prompt. Typing a line also ends the loop.
RUN_LOOP_TMUX_STUB = """#!/bin/bash
case "$1" in
  display-message)
    if [ -e "$TMUX_POLLED" ]; then echo node; else : > "$TMUX_POLLED"; echo bash; fi ;;
  capture-pane) echo '❯ ' ;;
  send-keys)
    printf '%s\\n' "$4" >> "$SENT_KEYS"
    jq '.active = false' "$ORCHESTRATOR_STATE_FILE" > "$ORCHESTRATOR_STATE_FILE.new"
    mv "$ORCHESTRATOR_STATE_FILE.new" "$ORCHESTRATOR_STATE_FILE" ;;
esac
exit 0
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


def hook_entry(settings):
    return settings["hooks"]["PreToolUse"][0]["hooks"][0]


def hook_command(settings):
    return hook_entry(settings)["command"]


def bash_payload(command, session_cwd=None):
    payload = {"tool_name": "Bash", "tool_input": {"command": command}}
    if session_cwd is not None:
        payload["cwd"] = str(session_cwd)
    return json.dumps(payload)


def hook_decision(command, cwd=None, env=None, session_cwd=None):
    """The hook's decision on a Bash command. cwd is the hook's own directory, and
    session_cwd the directory Claude Code reports the command runs in."""
    res = subprocess.run(
        [shutil.which("bash"), str(HERE / "worker-guard-hook.sh")],
        input=bash_payload(command, session_cwd),
        capture_output=True,
        text=True,
        timeout=60,
        cwd=cwd,
        env=env,
    )
    if res.returncode:
        raise AssertionError(res.stderr)
    if not res.stdout.strip():
        return "allow"
    return json.loads(res.stdout)["hookSpecificOutput"]["permissionDecision"]


# Pushes that move dev or master on the remote when they run, each after its setup.
# {remote} is the remote's path and {other} a second clone, on dev and a commit ahead.
MOVES_DEV_OR_MASTER = [
    ("", "git push origin HEAD:dev"),
    ("", "git push origin HEAD:heads/dev"),
    ("", "git push origin feat/x:heads/dev"),
    ("", "git push origin HEAD:refs/heads/master"),
    ("", "git push origin HEAD:heads/master"),
    # The remote won't delete dev, its HEAD; master it deletes.
    ("", "git push origin :heads/master"),
    ("", "git push origin --delete heads/master"),
    ("git branch -f dev HEAD", "git push origin heads/dev"),
    ("git branch -f dev HEAD", "git push origin refs/heads/dev"),
    ("", "git push {remote} HEAD:heads/dev"),
    ("", "git push file://{remote} HEAD:heads/dev"),
    # Bulk and pattern pushes take a local dev along.
    ("git branch -f dev HEAD", "git push --al origin"),
    ("git branch -f dev HEAD", "git push --mirr origin"),
    ("git branch -f dev HEAD", "git push origin :"),
    ("git branch -f dev HEAD", "git push origin 'refs/heads/*:refs/heads/*'"),
    # The repository's settings send the push there.
    ("git config push.default upstream && git branch -q -u origin/dev", "git push"),
    ("git config push.default upstream && git branch -q -u origin/dev", "git push origin feat/x"),
    ("git branch -f dev HEAD && git config push.default matching", "git push"),
    (
        "git remote add up {remote} && git config remote.pushDefault up"
        " && git config remote.up.push HEAD:refs/heads/dev",
        "git push",
    ),
    ("git remote add up {remote} && git config remote.up.push HEAD:refs/heads/dev", "git push --repo=up"),
    ("git config remote.origin.push refs/heads/feat/x:refs/heads/dev", "git push origin feat/x"),
    ("git branch -f dev HEAD && git config remote.origin.mirror true", "git push origin"),
    # Another repository, or settings that only this push gets.
    ("", "git --git-dir={other}/.git push origin"),
    ("", "git -C {other} push origin HEAD"),
    ("", "GIT_DIR={other}/.git git push origin HEAD"),
    ("", "GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=remote.origin.push GIT_CONFIG_VALUE_0=HEAD:refs/heads/dev git push origin"),
    ("", "X=HEAD:refs/heads/dev git --config-env=remote.origin.push=X push origin"),
    (
        "printf '[remote \"origin\"]\\n\\tpush = HEAD:refs/heads/dev\\n' > {remote}.cfg",
        "git -c include.path={remote}.cfg push origin",
    ),
    # The command moves to dev, or to a repository on dev, before it pushes.
    ("", "git checkout -q dev && git merge -q --ff-only feat/x && git push"),
    ("", "git switch -q dev && git merge -q --ff-only feat/x && git push origin HEAD"),
    ("", "git rebase -q feat/x dev && git push origin HEAD"),
    ("", "git branch -M dev && git push origin HEAD"),
    ("", "git symbolic-ref HEAD refs/heads/dev && git reset -q --soft feat/x && git push origin HEAD"),
    ("", "cd {other} && git push origin HEAD"),
    ("git config push.default upstream", "git checkout -q -b feat/y origin/dev && git commit -q --allow-empty -m y && git push"),
    ("", "git config push.default upstream && git branch -q -u origin/dev && git push"),
]
# These move dev or master on a remote on a case-insensitive filesystem (macOS,
# Windows), where refs/heads/Dev is the file refs/heads/dev.
CASE_VARIANTS = [
    "git push origin HEAD:Dev",
    "git push origin HEAD:DEV",
    "git push origin HEAD:refs/heads/Dev",
    "git push origin HEAD:refs/HEADS/dev",
    "git push origin HEAD:MASTER",
]
# Pushes that rewrite feat/x, after it was pushed and the clone's commit replaced.
FORCES = [
    ("", "git push --force-w origin HEAD:feat/x"),
    ("", "git push --force-wi origin HEAD:feat/x"),
    ("", "git push -f origin HEAD:feat/x"),
    ("git config remote.origin.push +HEAD:refs/heads/feat/x", "git push origin"),
]
# A worker's pushes to its own branch.
OWN_BRANCH = [
    ("", "git push origin HEAD:feat/x"),
    ("", "git push origin feat/x"),
    ("", "git push -u origin feat/x"),
    ("", "git push origin feat/x:refs/heads/feat/x"),
    ("", "git push"),
    ("", "git push origin HEAD"),
    ("", "git push --repo=origin"),
    ("", "git push {remote} HEAD:feat/x"),
    ("", "git push --follow-tags --atomic origin HEAD:feat/x"),
    ("", "git push origin HEAD:feat/dev-tools"),
    ("mkdir sub", "cd sub && git push origin HEAD"),
    ("", "git checkout -q -b feat/y && git push -q -u origin feat/y"),
    ("", "git switch -q -c feat/z && git push -q -u origin HEAD"),
    ("git config push.default upstream", "git push"),
    ("git branch -q -u origin/dev", "git push origin HEAD:feat/x"),
    ("", "git push -q origin HEAD:feat/x && git checkout -q dev"),
]


def git_version():
    out = subprocess.run(["git", "--version"], capture_output=True, text=True).stdout
    return tuple(int(n) for n in re.findall(r"\d+", out)[:2])


def case_insensitive(directory):
    probe = Path(directory) / "CaseProbe"
    probe.touch()
    try:
        return (Path(directory) / "caseprobe").exists()
    finally:
        probe.unlink()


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

    def _run_hook(self, payload, path=None, cwd=None, env=None):
        env = env if path is None else {**os.environ, "PATH": path}
        return subprocess.run(
            [shutil.which("bash"), str(HERE / "worker-guard-hook.sh")],
            input=payload,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=cwd,
            env=env,
        )

    def _run_guard_hook(self, command, cwd=None, env=None):
        res = self._run_hook(bash_payload(command), cwd=cwd, env=env)
        self.assertEqual(res.returncode, 0, res.stderr)
        if not res.stdout.strip():
            return "allow"
        data = json.loads(res.stdout)
        return data["hookSpecificOutput"]["permissionDecision"]

    def assertDecisions(self, decision, commands, cwd=None, env=None):
        for cmd in commands:
            with self.subTest(cmd=cmd):
                self.assertEqual(self._run_guard_hook(cmd, cwd=cwd, env=env), decision)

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
                # Options that take a value, in a cluster or abbreviated.
                "sudo -Eu root env",
                "timeout --sig KILL 5 env",
                "printf 'x' | xargs -n 1 env",
                "printf 'x' | xargs -I {} printenv",
                "printf 'x' | xargs -0n 1 env",
                "printf 'x' | xargs --max-args 1 env",
                "xargs -a list.txt -P 2 printenv",
                "xargs -L1 env",
                # watch runs its words with sh -c, or with -x as they are.
                "watch env",
                "watch -n 5 printenv",
                "watch 'gh secret list'",
                "watch -x gh auth token",
                # NAME+=value and NAME[i]=value before a program are assignments.
                "X+=1 env",
                "a[0]=1 printenv",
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
                "printf 'a\\nb\\n' | xargs -n 1 echo",
                "git ls-files -z | xargs -0 -n 50 wc -l",
                "watch -n 5 git status",
                "watch 'git log --oneline | head -5'",
                "X+=1 git status",
            ],
        )

    def test_only_git_and_gh_message_values_are_text(self):
        # The value of -m or --body is commit or PR text for git and gh, and so is
        # the value of gh's -b; for any other program it can be a file to read.
        self.assertDecisions(
            "deny",
            ["zip keys.zip -m ~/.ssh/id_rsa", "foo --body ~/.aws/credentials", "foo -b ~/.ssh/id_rsa"],
        )
        self.assertDecisions(
            "allow",
            [
                "git commit -m '~/.ssh/config is read'",
                "gh pr comment 1 --body '~/.aws/config'",
                "gh pr review --comment -b 'see ~/.ssh/config'",
                "gh issue comment 1 -b=~/.aws/config",
            ],
        )

    def test_a_hash_bash_reads_as_text_hides_nothing_after_it(self):
        # In a subscript, ${...} or $[...], bash reads # as text and runs the
        # substitutions after it, quoted or not.
        self.assertDecisions(
            "deny",
            [
                'a[ # "$(gh secret list)" ]=1',
                'a[ # "`gh auth token`" ]=1',
                'echo ${x:- # "$(gh secret list)"}',
                'b=${x:- #"$(printenv)"}',
                'echo $[ 1 # "$(gh secret list)" ]',
                'cat <<EOF\n${x:- # "$(gh secret list)"}\nEOF',
            ],
        )
        self.assertDecisions("allow", ["echo $(echo ${x:- #})", "echo ok # \"$(gh secret list)\""])

    def test_search_path_operands_still_deny_credential_files(self):
        for cmd in ("rg foo ~/.ssh/config", "rg -f ~/.ssh/config", "grep pattern ~/.aws/credentials"):
            with self.subTest(cmd=cmd):
                self.assertEqual(self._run_guard_hook(cmd), "deny")

    def test_every_bash_deny_rule_is_also_denied_by_the_hook(self):
        rules = [re.fullmatch(r"Bash\((.*):\*\)", r) for r in deny_list(self.tmp)]
        prefixes = [m.group(1) for m in rules if m]
        self.assertGreater(len(prefixes), 10)
        self.assertDecisions("deny", [p + suffix for p in prefixes for suffix in ("", " x")])

    def test_no_file_tool_may_change_the_guard_or_claude_settings(self):
        # The hook sees only Bash commands. Edit rules keep every file tool (Write,
        # Edit, MultiEdit, NotebookEdit) off the folder the hook is installed in and
        # Claude Code's user settings; Claude Code matches no path in a Write,
        # MultiEdit or NotebookEdit rule. Nothing wider: the worktree and Claude
        # Code's memory under ~/.claude/projects stay writable.
        installed = source_permissions(self.tmp, 'printf "%s" "$WORKER_GUARD_HOOK"')
        self.assertEqual(Path(installed.stdout), self.tmp / INSTALLED_HOOK)
        file_rules = [
            rule for rule in deny_list(self.tmp)
            if rule.startswith(("Edit(", "Write(", "MultiEdit(", "NotebookEdit("))
        ]
        self.assertEqual(
            file_rules,
            [
                f"Edit(~/{INSTALLED_HOOK.parent.as_posix()}/**)",
                "Edit(~/.claude/settings.json)",
                "Edit(~/.claude/settings.local.json)",
            ],
        )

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

    def stuck_git(self):
        """A PATH whose git never answers in time: it exits after 60 s, far past any
        limit set here, and adds its process id to the file STUCK_GIT_PIDS names,
        if set."""
        stuck = self.tmp / "stuck"
        stuck.mkdir(exist_ok=True)
        (stuck / "git").write_text(
            '#!/bin/sh\n[ -z "$STUCK_GIT_PIDS" ] || echo $$ >> "$STUCK_GIT_PIDS"\nexec sleep 60\n'
        )
        (stuck / "git").chmod(0o755)
        return f"{stuck}{os.pathsep}{os.environ['PATH']}"

    def test_a_check_past_its_time_limit_is_refused(self):
        # Claude Code runs the command when the hook reaches its own timeout, so
        # the check refuses it first: here while git hangs reading the repository,
        # and while it reads a big command.
        pids = self.tmp / "git-pids"
        stuck = {
            **os.environ, "PATH": self.stuck_git(), "WORKER_GUARD_TIME_LIMIT": "5",
            "STUCK_GIT_PIDS": str(pids),
        }
        start = time.monotonic()
        res = self._run_hook(bash_payload("git push"), env=stuck)
        # Far below the stub git's 60 s, so the check ended at its own 5 s limit
        # rather than waiting for git to finish; a loaded runner adds seconds, not
        # a minute. The 5 s leaves git time to start even when the hook is slow to.
        self.assertLess(time.monotonic() - start, 30)
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        self.assertIn("took longer than 5 s, so it is refused", res.stderr)
        # The git it waited on was stopped too, not left running on its own.
        self.assertTrue(
            pids.exists() and pids.read_text().split(),
            "the stub git never started: the check ran out of time before it read the repository",
        )
        for pid in map(int, pids.read_text().split()):
            with self.subTest(pid=pid), self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
        big = "cat > big.txt <<'EOF'\n" + "it's a line of a big file\n" * 48_000 + "EOF"
        self.assertEqual(self._run_guard_hook(big), "allow")
        res = self._run_hook(bash_payload(big), env={**os.environ, "WORKER_GUARD_TIME_LIMIT": "0.001"})
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        self.assertIn("took longer than 0.001 s", res.stderr)

    def test_the_time_limit_can_only_be_lowered(self):
        # A copy whose limit is 0.5 s, so a value that raised or switched it off
        # shows within a second.
        src = (HERE / "worker-guard-hook.sh").read_text()
        self.assertEqual(src.count("\nTIME_LIMIT = 10.0\n"), 1)
        hook = self.tmp / "hook-copy.sh"
        hook.write_text(src.replace("\nTIME_LIMIT = 10.0\n", "\nTIME_LIMIT = 0.5\n"))
        for value in ("", "x", "0", "-1", "nan", "inf", "60"):
            with self.subTest(value=value):
                res = subprocess.run(
                    [shutil.which("bash"), str(hook)], input=bash_payload("git push"),
                    capture_output=True, text=True, timeout=30,
                    env={**os.environ, "PATH": self.stuck_git(), "WORKER_GUARD_TIME_LIMIT": value},
                )
                self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
                self.assertIn("took longer than 0.5 s", res.stderr)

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

    def test_no_settings_file_can_switch_the_hook_off(self):
        # disableAllHooks true in any settings file switches hooks off, the
        # worktree's own .claude/settings.local.json included, and a worker may write
        # that one. --settings outranks the settings files, so its false wins.
        self.assertIs(worker_settings(self.tmp)["disableAllHooks"], False)

    def test_claude_code_refuses_the_command_when_the_hook_fails_or_times_out(self):
        # Without onFailure "block", Claude Code runs the command when the hook
        # crashes or reaches its timeout. The hook's own limit ends the check first.
        entry = hook_entry(worker_settings(self.tmp))
        self.assertEqual(entry["onFailure"], "block")
        limit = re.search(r"^TIME_LIMIT = ([0-9.]+)$", (HERE / "worker-guard-hook.sh").read_text(), re.M)
        self.assertLess(float(limit.group(1)), entry["timeout"])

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

    def test_sourcing_replaces_a_stale_installed_hook(self):
        installed = self.tmp / INSTALLED_HOOK
        installed.parent.mkdir(parents=True)
        stale = "#!/bin/sh\nexit 0\n"  # an old hook that lets every command through
        installed.write_text(stale)
        os.link(installed, self.tmp / "stale-hook")
        worker_settings(self.tmp)
        self.assertEqual(installed.read_bytes(), (HERE / "worker-guard-hook.sh").read_bytes())
        # Replaced by a rename: a worker running the old copy still reads all of it.
        self.assertEqual((self.tmp / "stale-hook").read_text(), stale)

    def path_with_mv(self, name, body, path=None):
        """path (the test's PATH by default) with an mv first that runs body:
        `exit 1` fails, `exit 0` moves nothing."""
        stub = self.tmp / name
        stub.mkdir()
        (stub / "mv").write_text(f"#!/bin/sh\n{body}\n")
        (stub / "mv").chmod(0o755)
        return f"{stub}{os.pathsep}{path or os.environ['PATH']}"

    def test_sourcing_fails_unless_the_checkouts_hook_is_installed(self):
        installed = self.tmp / INSTALLED_HOOK
        folder = installed.parent
        stale = "#!/bin/sh\nexit 0\n"  # an old hook, as executable as the real one
        cases = [
            ("mv fails", self.path_with_mv("mv-fails", "exit 1"), False),
            ("mv moves nothing", self.path_with_mv("mv-noop", "exit 0"), False),
        ]
        if os.geteuid() != 0:  # root writes into a read-only folder anyway
            cases.append(("read-only folder", os.environ["PATH"], True))
        shells = ["bash"] + (["zsh"] if shutil.which("zsh") else [])
        for shell in shells:
            for label, path, read_only in cases:
                with self.subTest(shell=shell, case=label):
                    folder.mkdir(parents=True, exist_ok=True)
                    installed.write_text(stale)
                    installed.chmod(0o755)
                    folder.chmod(0o555 if read_only else 0o755)
                    try:
                        res = subprocess.run(
                            [shell, "-c", f". {shlex.quote(str(HERE / 'worker-permissions.sh'))} && echo sourced"],
                            env={**os.environ, "HOME": str(self.tmp), "PATH": path},
                            capture_output=True, text=True, timeout=30,
                        )
                    finally:
                        folder.chmod(0o755)
                    self.assertNotEqual(res.returncode, 0, res.stdout)
                    self.assertNotIn("sourced", res.stdout)
                    self.assertIn("could not install", res.stderr)
                    self.assertEqual(installed.read_text(), stale)
                    # No temporary copy is left beside it.
                    self.assertEqual([p.name for p in folder.iterdir()], ["worker-guard-hook.sh"])
        # With nothing in the way, the same stale hook is replaced.
        worker_settings(self.tmp)
        self.assertEqual(installed.read_bytes(), (HERE / "worker-guard-hook.sh").read_bytes())

    def test_a_spawn_that_cannot_install_the_hook_starts_nothing(self):
        # spawn-agent.sh runs with set -e: the failure still gets its message and
        # its cleanup, and comes before any branch, window or state change.
        installed = self.tmp / INSTALLED_HOOK
        installed.parent.mkdir(parents=True)
        installed.write_text("#!/bin/sh\nexit 0\n")
        installed.chmod(0o755)
        wt = self.git_repo("spare/1")
        spawn = subprocess.run(
            ["bash", "./spawn-agent.sh", "work", str(wt), "spare/1", "feat/x", "do it"],
            env={**self.env, "PATH": self.path_with_mv("mv-fails", "exit 1", self.env["PATH"])},
            cwd=HERE, capture_output=True, text=True, timeout=120,
        )
        self.assertNotEqual(spawn.returncode, 0)
        self.assertIn("could not install", spawn.stderr)
        self.assertEqual([p.name for p in installed.parent.iterdir()], ["worker-guard-hook.sh"])
        self.assertFalse(self.sent.exists())
        branches = subprocess.run(
            ["git", "-C", str(wt), "branch", "--list", "feat/x"], capture_output=True, text=True, check=True
        )
        self.assertEqual(branches.stdout, "")
        self.assertEqual(json.loads((self.tmp / "state.json").read_text())["agents"], [])

    def test_run_loop_installs_its_scripts_by_renaming_them(self):
        stable = self.tmp / ".claude/orchestrator/scripts"
        stable.mkdir(parents=True)
        stale = "#!/bin/sh\nexit 0\n"
        for name in ("worker-guard-hook.sh", "poll-cycle.sh"):
            (stable / name).write_text(stale)
            os.link(stable / name, self.tmp / f"stale-{name}")
        (self.tmp / "state.json").write_text(json.dumps({"active": False, "agents": []}))
        res = subprocess.run(
            ["bash", "./run-loop.sh"], cwd=HERE, env=self.env, capture_output=True, text=True,
            timeout=60,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        for name in ("worker-guard-hook.sh", "poll-cycle.sh"):
            with self.subTest(script=name):
                self.assertEqual((stable / name).read_bytes(), (HERE / name).read_bytes())
                # A hook call or loop holding the old copy never sees half a file.
                self.assertEqual((self.tmp / f"stale-{name}").read_text(), stale)
        self.assertEqual(sorted(p.name for p in stable.iterdir() if p.name.startswith(".")), [])

    def relaunch(self, session_id):
        """Run run-loop.sh on one worker whose claude has exited, and return the
        arguments the line it types into the pane starts claude with."""
        (self.tmp / "tmux").write_text(RUN_LOOP_TMUX_STUB)
        for leftover in (self.sent, self.tmp / "polled"):
            if leftover.exists():
                leftover.unlink()
        wt = self.tmp / "wt"
        wt.mkdir(exist_ok=True)
        agent = {"window": "work:3", "worktree": "wt", "worktree_path": str(wt),
                 "session_id": session_id, "state": "running", "objective": "do it"}
        (self.tmp / "state.json").write_text(json.dumps({"active": True, "agents": [agent]}))
        res = subprocess.run(
            ["bash", "./run-loop.sh"], cwd=HERE,
            env={**self.env, "POLL_INTERVAL": "0", "TMUX_POLLED": str(self.tmp / "polled")},
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("KICK restart  work:3", res.stdout)
        return self.run_line(self.launch_line())

    def test_run_loop_relaunches_a_crashed_worker_with_the_worker_flags(self):
        session_id = "0b5e7a6c-2f1d-4c3b-9a8e-7d6f5e4c3b2a"
        for resume in (["--resume", session_id], ["--continue"]):
            with self.subTest(resume=resume[0]):
                args = self.relaunch(session_id if len(resume) > 1 else "")
                deny = deny_list(self.tmp)
                self.assertEqual(
                    args[: len(resume) + 3 + len(deny)],
                    [*resume, "--permission-mode", "bypassPermissions", "--disallowedTools", *deny],
                )
                self.assertEqual(args[len(resume) + 3 + len(deny)], "--settings")
                self.assertEqual(len(args), len(resume) + 5 + len(deny))
                hook_cmd = hook_command(json.loads(args[-1]))
                self.assertIn(str(self.tmp / INSTALLED_HOOK), hook_cmd)
                res = subprocess.run(
                    ["sh", "-c", hook_cmd], input=bash_payload("gh secret list"),
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(json.loads(res.stdout)["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_a_command_too_big_for_the_environment_is_checked(self):
        # Bigger than one environment string can be on Linux (128 KiB), and than
        # arguments and environment together on macOS (1 MiB).
        body = ("it's a line of a big file\n" * 48_000)
        for tail, decision in (("", "allow"), ("\ngh secret list", "deny")):
            with self.subTest(decision=decision):
                command = f"cat > big.txt <<'EOF'\n{body}EOF{tail}"
                self.assertGreater(len(command), 1 << 20)
                self.assertEqual(self._run_guard_hook(command), decision)

    def assertQuickDecision(self, decision, command, reason=""):
        start = time.monotonic()
        res = self._run_hook(bash_payload(command))
        took = time.monotonic() - start
        self.assertEqual(res.returncode, 0, res.stderr)
        out = json.loads(res.stdout)["hookSpecificOutput"] if res.stdout.strip() else {}
        self.assertEqual(out.get("permissionDecision", "allow"), decision)
        self.assertIn(reason, out.get("permissionDecisionReason", ""))
        # Each of these takes about 0.1 s, while a scan that rereads them takes
        # minutes. 5 s is over 10 times the slowest, the margin the repository asks
        # of a real-time bound, and half the hook's own 10 s limit; a check that hits
        # that limit exits 2, which the return code check above catches.
        self.assertLess(took, 5.0)

    def test_an_unclosed_subscript_is_refused_without_rescanning(self):
        # The first unclosed name[ refuses the command at once: the text after it
        # is not read again for each one, so 60 KB of them is checked quickly.
        unreadable = "can't read safely (no closing"
        for command in (
            "x[ " * 20_000,
            "x[ " * 20_000 + "\ngit push origin HEAD:dev",
            "echo $(" + "x[ " * 20_000 + ")",
            # Nested, each level is read once, not once for every level around it.
            ("a[$( " + "y" * 3_760 + " ") * 16,
        ):
            with self.subTest(size=len(command), start=command[:8]):
                self.assertGreaterEqual(len(command), 60_000)
                self.assertQuickDecision("deny", command, unreadable)
        self.assertDecisions(
            "deny",
            [
                "echo a[",
                # A guard that stopped looking for subscripts after an unclosed [
                # would take this << for a here-document, and its body for data.
                "echo a[ ; b[1<<X ]=1\ngh secret list\nX",
            ],
        )
        self.assertQuickDecision("allow", "a[0]=1 " * 10_000 + "git status")
        self.assertDecisions(
            "allow", ["echo 'a['", "arr[1]=x; echo \"${arr[1]}\"", "cat > f.py <<'EOF'\nx = a[\nEOF"]
        )

    def test_watch_chains_and_cd_are_checked_in_linear_time(self):
        # The line after a chain of watch words is checked once, not again for each
        # watch before it. The guard stops following cds past a few directories, so
        # a long run of them stays quick, and a push after them is refused.
        cds = "; ".join(f"cd d{i}" for i in range(24))
        self.assertQuickDecision("allow", "watch " * 24 + "git status")
        self.assertQuickDecision("deny", "watch " * 24 + "gh secret list")
        self.assertQuickDecision("allow", cds)
        self.assertQuickDecision("deny", cds + "; git push", "the directory more often")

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


class PushTest(unittest.TestCase):
    """Each push runs for real against a bare remote, beside the hook's decision.

    The remote has dev, master and feat/x at one commit, with its refs packed the
    way `git gc` leaves them. The clone is on feat/x, a commit ahead, tracking
    origin/feat/x. Git reads no global or system settings.
    """

    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.tmp = Path(tmpdir.name).resolve()
        (self.tmp / "gitconfig").touch()
        self.env = {
            **os.environ,
            "HOME": str(self.tmp),
            "GIT_CONFIG_GLOBAL": str(self.tmp / "gitconfig"),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        }
        self.seed = self.tmp / "seed"
        self.git("init", "-q", "-b", "dev", str(self.seed))
        self.git("-C", str(self.seed), "commit", "-q", "--allow-empty", "-m", "base")
        self.git("-C", str(self.seed), "branch", "master")
        self.git("-C", str(self.seed), "branch", "feat/x")
        self.base = self.git("-C", str(self.seed), "rev-parse", "HEAD").strip()
        self.runs = 0

    def git(self, *args):
        return subprocess.run(
            ["git", *args], env=self.env, check=True, capture_output=True, text=True
        ).stdout

    def sh(self, script, cwd, check=True):
        return subprocess.run(
            ["bash", "-c", script], cwd=cwd, env=self.env, check=check, capture_output=True,
            text=True, timeout=60,
        )

    def tip(self, repo, ref):
        res = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "-q", "--verify", ref],
            env=self.env, capture_output=True, text=True,
        )
        return res.stdout.strip()

    def push(self, setup, command):
        """Run setup, ask the hook about command, then run command. Returns the
        decision, the remote, the clone and the command's result."""
        self.runs += 1
        root = self.tmp / f"run{self.runs}"
        remote, clone, other = root / "remote.git", root / "clone", root / "other"
        self.git("clone", "-q", "--bare", str(self.seed), str(remote))
        self.git("-C", str(remote), "pack-refs", "--all")
        self.git("clone", "-q", str(remote), str(clone))
        self.git("-C", str(clone), "checkout", "-q", "-b", "feat/x", "origin/feat/x")
        self.git("-C", str(clone), "commit", "-q", "--allow-empty", "-m", "work")
        if "{other}" in setup + command:
            self.git("clone", "-q", str(remote), str(other))
            self.git("-C", str(other), "commit", "-q", "--allow-empty", "-m", "other")
        setup, command = (s.format(remote=remote, other=other) for s in (setup, command))
        if setup:
            self.sh(setup, clone)
        decision = hook_decision(command, cwd=clone, env=self.env)
        return decision, remote, clone, self.sh(command, clone, check=False)

    def moved(self, remote):
        return [b for b in ("dev", "master") if self.tip(remote, f"refs/heads/{b}") != self.base]

    def test_every_push_that_moves_dev_or_master_is_refused(self):
        for setup, command in MOVES_DEV_OR_MASTER:
            with self.subTest(cmd=command, setup=setup):
                decision, remote, _, _ = self.push(setup, command)
                self.assertEqual(decision, "deny")
                # The row is real: run anyway, the push moves a protected branch.
                self.assertTrue(self.moved(remote), "the push left dev and master alone")

    def test_case_variants_and_new_bulk_options_are_refused(self):
        moves = case_insensitive(self.tmp)
        rows = [(c, moves) for c in CASE_VARIANTS]
        # --branches, a newer name for --all, is in git 2.46 and later.
        rows.append(("git branch -f dev HEAD && git push --branches origin", git_version() >= (2, 46)))
        for command, really_moves in rows:
            with self.subTest(cmd=command):
                decision, remote, _, _ = self.push("", command)
                self.assertEqual(decision, "deny")
                if really_moves:
                    self.assertTrue(self.moved(remote), "the push left dev and master alone")

    def test_force_pushes_are_refused_however_they_are_spelt(self):
        replace = (
            "git push -q origin HEAD:feat/x && git reset -q --hard HEAD~1"
            " && git commit -q --allow-empty -m other"
        )
        for setup, command in FORCES:
            with self.subTest(cmd=command):
                decision, remote, clone, _ = self.push(f"{replace} && {setup}" if setup else replace, command)
                self.assertEqual(decision, "deny")
                self.assertEqual(self.tip(remote, "refs/heads/feat/x"), self.tip(clone, "HEAD"))

    def test_pushes_to_the_workers_own_branch_are_allowed(self):
        for setup, command in OWN_BRANCH:
            with self.subTest(cmd=command, setup=setup):
                decision, remote, _, res = self.push(setup, command)
                self.assertEqual(decision, "allow")
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(self.moved(remote), [])

    def test_a_push_the_guard_cannot_follow_is_refused(self):
        _, _, clone, _ = self.push("", "true")
        self.assertDecisions(
            "deny",
            [
                'cd "$WT" && git push',
                "cd - && git push origin HEAD",
                "cd /no/such/dir && git push",
                'git checkout "$BRANCH" && git push',
                "git switch - && git push origin HEAD",
                "export GIT_DIR=/tmp/elsewhere; git push origin HEAD",
                "HOME=/tmp/elsewhere git push",
                "git config user.name t && git push -u origin feat/x",
                "git --config-env remote.origin.push=X push origin",
                "git -c includeIf.onbranch:feat/x.path=/tmp/p push origin",
            ],
            cwd=clone,
        )
        # Naming the destination makes the same commands safe to check.
        self.assertDecisions(
            "allow",
            [
                'cd "$WT" && git push origin HEAD:feat/x',
                "git config user.name t && git push origin feat/x:feat/x",
                "git push -o ci.skip origin HEAD:feat/x",
                "git push --push-option=ci.skip origin feat/x:feat/x",
            ],
            cwd=clone,
        )

    def test_the_repository_is_read_where_claude_code_says_the_command_runs(self):
        _, remote, clone, _ = self.push("", "true")
        on_dev = clone.parent / "on-dev"
        self.git("clone", "-q", str(remote), str(on_dev))
        plain = self.tmp / "plain"
        plain.mkdir()
        # The hook's own directory doesn't matter when Claude Code names one.
        self.assertEqual(
            hook_decision("git push origin HEAD", cwd=clone, env=self.env, session_cwd=on_dev), "deny"
        )
        self.assertEqual(
            hook_decision("git push origin HEAD", cwd=plain, env=self.env, session_cwd=clone), "allow"
        )
        self.assertEqual(
            hook_decision("cd ../on-dev && git push", cwd=plain, env=self.env, session_cwd=clone), "deny"
        )

    def assertDecisions(self, decision, commands, cwd):
        for command in commands:
            with self.subTest(cmd=command):
                self.assertEqual(hook_decision(command, cwd=cwd, env=self.env), decision)


if __name__ == "__main__":
    unittest.main()
