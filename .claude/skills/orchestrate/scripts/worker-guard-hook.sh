#!/usr/bin/env bash
# worker-guard-hook.sh — PreToolUse hook for Bash commands run by orchestrate workers.
#
# Enforces argument-order-independent checks that Claude Code's prefix-only
# --disallowedTools rules cannot express:
#   - gh pr merge, gh secret, gh auth token, and gh api DELETE (-X/--method)
#   - git push force flags (--force, --force-with-lease, -f, +refspec), bulk pushes
#     (--all, --mirror), and pushes targeting dev or master (including configured/no-refspec pushes)
#   - env, printenv, wget, and credential/env access (.ssh, .aws, os.environ, process.env)
#     without false-positives on commit/PR message text.

set -euo pipefail

HOOK_PAYLOAD=$(cat)
export HOOK_PAYLOAD

exec python3 - <<'PY'
import json
import os
import re
import shlex
import subprocess
import sys

try:
    payload = json.loads(os.environ.get("HOOK_PAYLOAD", ""))
except Exception:
    sys.exit(0)

cmd = (payload.get("tool_input") or {}).get("command") or ""
if not cmd.strip():
    sys.exit(0)


def deny(reason: str) -> None:
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                }
            }
        )
    )
    sys.exit(0)


PROTECTED_BRANCHES = {"dev", "master", "refs/heads/dev", "refs/heads/master"}
GIT_GLOBAL_VAL_FLAGS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix"}
GIT_PUSH_VAL_FLAGS = {"-o", "--push-option", "--repo", "--receive-pack", "--exec"}
GH_VAL_FLAGS = {"-R", "--repo", "-H", "--header", "-F", "--field", "-f", "--raw-field", "-q", "--jq", "-t", "--template", "-X", "--method", "--hostname"}
INTERPRETERS = {"python", "python3", "node", "nodejs", "ruby", "perl", "php", "deno", "bun"}
SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
WRAPPERS = {"command", "builtin", "nohup", "nice", "time", "exec"}
MESSAGE_VAL_FLAGS = {"-m", "--message", "--body", "--title", "--notes"}
CRED_PATH_RE = re.compile(r"(^|[/~\\])\.?(ssh|aws)(/|$)")


def _skip_comment(command: str, i: int) -> int:
    """Advance past a shell comment starting at '#' to the end of the line."""
    nl = command.find("\n", i)
    return len(command) if nl == -1 else nl + 1


def _is_comment_start(command: str, i: int) -> bool:
    return command[i] == "#" and (i == 0 or command[i - 1] in " \t\r\n;|&(")


def _scan_cmd_subst(command: str, start: int):
    """Scan a $(...) substitution starting after '$(' with independent quote state.

    Returns the index right after the matching ')', or None if unclosed.
    """
    i = start
    n = len(command)
    in_single = False
    in_double = False
    paren_depth = 0
    while i < n:
        c = command[i]
        if c == "\\" and not in_single and i + 1 < n:
            i += 2
            continue
        if c == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if c == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        if not in_single and not in_double and _is_comment_start(command, i):
            i = _skip_comment(command, i)
            continue
        if not in_single:
            if c == "$" and i + 1 < n and command[i + 1] == "(":
                end = _scan_cmd_subst(command, i + 2)
                if end is None:
                    return None
                i = end
                continue
            if not in_double:
                if c == "(":
                    paren_depth += 1
                elif c == ")":
                    if paren_depth > 0:
                        paren_depth -= 1
                    else:
                        return i + 1
        i += 1
    return None


def extract_substitutions(command: str):
    """Extract immediate $(...) and unquoted `...` substitutions outside single quotes."""
    subs = []
    i = 0
    n = len(command)
    in_single = False
    in_double = False
    while i < n:
        ch = command[i]
        if ch == "\\" and not in_single and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue
        if not in_single and not in_double and _is_comment_start(command, i):
            i = _skip_comment(command, i)
            continue
        if not in_single:
            if ch == "$" and i + 1 < n and command[i + 1] == "(":
                end = _scan_cmd_subst(command, i + 2)
                if end is None:
                    deny("Unclosed command substitution is not allowed for orchestrate workers.")
                subs.append(command[i + 2 : end - 1])
                i = end
                continue
            if ch == "`":
                j = i + 1
                while j < n and command[j] != "`":
                    if command[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    j += 1
                if j < n:
                    subs.append(command[i + 1 : j])
                    i = j + 1
                    continue
        i += 1
    return subs


def split_commands(command: str):
    """Split shell command into simple-command token lists on ; && || | & and newline."""
    lex = shlex.shlex(command, posix=True, punctuation_chars=";&|\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    tokens = list(lex)
    cmds = []
    cur = []
    for tok in tokens:
        if tok in (";", "&&", "||", "|", "&", "\n") or all(c in ";|&\n" for c in tok):
            if cur:
                cmds.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        cmds.append(cur)
    return cmds


def check_cred_tokens(seg):
    """Check non-message tokens for .ssh or .aws path references."""
    j = 1
    while j < len(seg):
        t = seg[j]
        if t in MESSAGE_VAL_FLAGS:
            j += 2
            continue
        if any(t.startswith(f + "=") for f in MESSAGE_VAL_FLAGS):
            j += 1
            continue
        if re.search(r"(^|[/\\])(\.ssh|\.aws)(/|$)", t) or t in (".ssh", ".aws", "~/.ssh", "~/.aws"):
            deny("Reading ~/.ssh or ~/.aws is not allowed for orchestrate workers.")
        j += 1


def check_segment(seg):
    while seg:
        # Strip leading env-var assignments (FOO=bar cmd ...)
        i = 0
        while i < len(seg) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", seg[i]):
            i += 1
        seg = seg[i:]
        if not seg:
            return

        prog = seg[0].rsplit("/", 1)[-1]

        if prog in WRAPPERS:
            seg = seg[1:]
            continue
        if prog == "xargs":
            j = 1
            while j < len(seg) and seg[j].startswith("-"):
                j += 1
            seg = seg[j:]
            continue
        if prog in SHELLS:
            j = 1
            while j < len(seg):
                if seg[j] in ("-c", "-lc", "-ic") and j + 1 < len(seg):
                    check_command(seg[j + 1])
                    break
                j += 1
            return
        if prog == "eval":
            check_command(" ".join(seg[1:]))
            return
        break

    if not seg:
        return
    prog = seg[0].rsplit("/", 1)[-1]

    if prog in ("env", "printenv"):
        deny(f"{prog} is not allowed for orchestrate workers.")
    if prog == "wget":
        deny("wget is not allowed for orchestrate workers.")

    if prog in INTERPRETERS:
        joined = " ".join(seg[1:])
        if re.search(r"\b(os\.environ|process\.env)\b", joined):
            deny("Reading process environment variables from an interpreter is not allowed.")

    check_cred_tokens(seg)

    if prog == "gh":
        sub_tokens = []
        j = 1
        has_delete_method = False
        while j < len(seg):
            t = seg[j]
            if t in ("-X", "--method") and j + 1 < len(seg):
                if seg[j + 1].upper() == "DELETE":
                    has_delete_method = True
                j += 2
                continue
            if re.match(r"^(-X|--method=)DELETE$", t, re.IGNORECASE):
                has_delete_method = True
                j += 1
                continue
            if t in GH_VAL_FLAGS:
                j += 2
                continue
            if t.startswith("-"):
                j += 1
                continue
            sub_tokens.append(t)
            j += 1

        if sub_tokens[:2] == ["pr", "merge"]:
            deny("gh pr merge is not allowed for orchestrate workers.")
        if sub_tokens[:1] == ["secret"]:
            deny("gh secret is not allowed for orchestrate workers.")
        if sub_tokens[:2] == ["auth", "token"]:
            deny("gh auth token is not allowed for orchestrate workers.")
        if sub_tokens[:1] == ["api"] and has_delete_method:
            deny("gh api DELETE is not allowed for orchestrate workers.")

    if prog == "git":
        git_dir = None
        git_configs = []
        j = 1
        while j < len(seg):
            t = seg[j]
            if t == "-C" and j + 1 < len(seg):
                git_dir = seg[j + 1]
                j += 2
                continue
            if t == "-c" and j + 1 < len(seg):
                git_configs.append(seg[j + 1])
                j += 2
                continue
            if t in GIT_GLOBAL_VAL_FLAGS:
                j += 2
                continue
            if any(t.startswith(f + "=") for f in GIT_GLOBAL_VAL_FLAGS):
                j += 1
                continue
            if t.startswith("-"):
                j += 1
                continue
            break

        if j < len(seg) and seg[j] == "push":
            for cfg in git_configs:
                if re.search(r"^(remote\.[^.]+\.push|push\.|branch\.[^.]+\.merge)", cfg, re.IGNORECASE):
                    deny("Overriding push configuration via git -c is not allowed.")

            pos = []
            k = j + 1
            while k < len(seg):
                t = seg[k]
                if t in ("--all", "--mirror"):
                    deny(f"Bulk push ({t}) is not allowed for orchestrate workers.")
                if t in ("--force", "--force-with-lease", "--force-if-includes") or t.startswith("--force-with-lease="):
                    deny("Force pushes are not allowed for orchestrate workers.")
                if t.startswith("-") and not t.startswith("--") and "f" in t[1:]:
                    deny("Force pushes (-f) are not allowed for orchestrate workers.")
                if t in GIT_PUSH_VAL_FLAGS:
                    k += 2
                    continue
                if t.startswith("-"):
                    k += 1
                    continue
                pos.append(t)
                k += 1

            for idx, ref in enumerate(pos):
                if ref.startswith("+"):
                    deny("Force-push refspec (+) is not allowed for orchestrate workers.")
                if ":" in ref:
                    dst = ref.split(":", 1)[1].lstrip("+")
                    if dst in PROTECTED_BRANCHES:
                        deny(f"Pushing to protected branch '{dst}' is not allowed.")
                elif idx >= 1 and ref in PROTECTED_BRANCHES:
                    deny(f"Pushing to protected branch '{ref}' is not allowed.")

            if len(pos) < 2:
                remote = pos[0] if pos else "origin"
                base_cmd = ["git"] + (["-C", git_dir] if git_dir else [])
                head = subprocess.run(
                    base_cmd + ["rev-parse", "--abbrev-ref", "HEAD"],
                    capture_output=True,
                    text=True,
                )
                if head.returncode == 0 and head.stdout.strip() in PROTECTED_BRANCHES:
                    deny(f"Pushing from protected branch '{head.stdout.strip()}' is not allowed.")
                cfg_push = subprocess.run(
                    base_cmd + ["config", "--get-all", f"remote.{remote}.push"],
                    capture_output=True,
                    text=True,
                )
                if cfg_push.returncode == 0:
                    for line in cfg_push.stdout.splitlines():
                        dst = line.split(":", 1)[1].lstrip("+") if ":" in line else line.lstrip("+")
                        if dst in PROTECTED_BRANCHES:
                            deny(f"Configured push destination '{dst}' is protected.")


def check_command(command: str):
    if not command.strip():
        return
    for sub in extract_substitutions(command):
        check_command(sub)
    try:
        segments = split_commands(command)
    except ValueError:
        deny("Unparseable shell syntax is not allowed for orchestrate workers.")
    for seg in segments:
        if seg:
            check_segment(seg)


check_command(cmd)
PY
