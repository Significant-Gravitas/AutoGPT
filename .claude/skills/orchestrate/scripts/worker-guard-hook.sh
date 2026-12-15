#!/usr/bin/env bash
# worker-guard-hook.sh — PreToolUse hook for Bash commands run by orchestrate workers.
#
# Enforces argument-order-independent checks that Claude Code's prefix-only
# --disallowedTools rules cannot express:
#   - gh pr merge, gh secret, gh auth token, and gh api DELETE (-X/--method)
#   - git push force flags (--force, --force-with-lease, -f, +refspec) and
#     pushes targeting dev or master (including HEAD:dev, refs/heads/dev, etc.)
#   - env, printenv, wget, and inline credential/env access (.ssh, .aws, os.environ, process.env)

set -euo pipefail

HOOK_PAYLOAD=$(cat)
export HOOK_PAYLOAD

exec python3 - <<'PY'
import json
import os
import re
import shlex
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


# 1. Sensitive credential paths / inline interpreter env access
if re.search(r"(~|\$HOME|\$\{HOME\}|/home/[^/\s]+|/Users/[^/\s]+)/\.(ssh|aws)(/|\b)", cmd):
    deny("Reading ~/.ssh or ~/.aws is not allowed for orchestrate workers.")
if re.search(r"\b(os\.environ|process\.env)\b", cmd):
    deny("Reading process environment variables from an interpreter is not allowed.")


def split_commands(command: str):
    """Split shell command into simple-command token lists on ; && || | & newline."""
    lex = shlex.shlex(command, posix=True, punctuation_chars=";|&")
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


try:
    segments = split_commands(cmd)
except ValueError:
    segments = [cmd.split()]

PROTECTED_BRANCHES = {"dev", "master", "refs/heads/dev", "refs/heads/master"}
GIT_GLOBAL_VAL_FLAGS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix"}
GIT_PUSH_VAL_FLAGS = {"-o", "--push-option", "--repo", "--receive-pack", "--exec"}
GH_VAL_FLAGS = {"-R", "--repo", "-H", "--header", "-F", "--field", "-f", "--raw-field", "-q", "--jq", "-t", "--template", "-X", "--method", "--hostname"}

for seg in segments:
    if not seg:
        continue
    # Strip leading env-var assignments (FOO=bar cmd ...)
    i = 0
    while i < len(seg) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", seg[i]):
        i += 1
    seg = seg[i:]
    if not seg:
        continue

    prog = seg[0].rsplit("/", 1)[-1]

    if prog in ("env", "printenv"):
        deny(f"{prog} is not allowed for orchestrate workers.")
    if prog == "wget":
        deny("wget is not allowed for orchestrate workers.")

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
        j = 1
        while j < len(seg):
            t = seg[j]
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
            pos = []
            k = j + 1
            while k < len(seg):
                t = seg[k]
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
PY
