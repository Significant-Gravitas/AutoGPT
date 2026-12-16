#!/usr/bin/env bash
# worker-guard-hook.sh — PreToolUse hook for Bash commands run by orchestrate workers.
#
# Enforces argument-order-independent checks that Claude Code's prefix-only
# --disallowedTools rules cannot express:
#   - gh pr merge, gh secret, gh auth token, and gh api DELETE (-X/--method)
#   - git push force flags (--force, --force-with-lease, -f, +refspec), bulk pushes
#     (--all, --mirror), unresolved shell expansions in push args, and pushes
#     targeting dev or master (including the branch's configured push remote)
#   - shell -c in any short-flag cluster, and options on command wrappers
#   - env, printenv, wget, and credential/env access (.ssh, .aws, os.environ,
#     os.getenv, process.env) without false-positives on commit/PR message text,
#     search patterns, or quoted newlines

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
SHELL_VAL_FLAGS = {"-o", "--rcfile", "--init-file"}
# Placeholders stand in for metacharacters that are quoted, so shlex's
# punctuation splitting cannot mistake a quoted newline or ';' for a separator.
_META_MASK = str.maketrans({"\n": "\uE000", ";": "\uE001", "|": "\uE002", "&": "\uE003"})
_META_UNMASK = str.maketrans({"\uE000": "\n", "\uE001": ";", "\uE002": "|", "\uE003": "&"})
_RG_VAL_FLAGS = {
    "-e", "--regexp", "-f", "--file", "-g", "--glob", "--iglob", "-t", "--type", "-T", "--type-not",
    "-m", "--max-count", "-A", "--after-context", "-B", "--before-context", "-C", "--context",
    "-r", "--replace", "-M", "--max-columns", "--max-filesize", "--path-separator", "-d", "--max-depth",
}
_GREP_VAL_FLAGS = {
    "-e", "--regexp", "-f", "--file", "-m", "--max-count", "-A", "--after-context",
    "-B", "--before-context", "-C", "--context", "--exclude", "--include",
    "--exclude-dir", "--include-dir", "--label",
}
_PATTERN_FLAGS = {"-e", "--regexp"}
_FILE_FLAGS = {"-f", "--file"}
_ENV_ACCESS = re.compile(r"\b(os\.environ|os\.getenv|process\.env)\b")
_CRED_PATH = re.compile(r"(^|[/\\])(\.ssh|\.aws)(/|$)")
_PUSH_CFG = re.compile(r"^(remote\.[^.]+\.push|push\.|branch\.[^.]+\.merge)", re.IGNORECASE)
_SHELL_EXPANSION = re.compile(r"\$|`")
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _skip_comment(command: str, i: int) -> int:
    """Advance past a shell comment starting at '#' to the end of the line."""
    nl = command.find("\n", i)
    return len(command) if nl == -1 else nl + 1


def _scan_cmd_subst(command: str, start: int):
    """Scan a $(...) substitution starting after '$(' with independent quote state.

    Returns the index right after the matching ')', or None if unclosed.
    '#' starts a comment only at the beginning of a word, so an escaped space
    before '#' does not hide a substitution.
    """
    i = start
    n = len(command)
    in_single = False
    in_double = False
    paren_depth = 0
    at_word_start = True
    while i < n:
        c = command[i]
        if c == "\\" and not in_single and i + 1 < n:
            at_word_start = False
            i += 2
            continue
        if c == "'" and not in_double:
            in_single = not in_single
            at_word_start = False
            i += 1
            continue
        if c == '"' and not in_single:
            in_double = not in_double
            at_word_start = False
            i += 1
            continue
        if not in_single and not in_double and at_word_start and c == "#":
            i = _skip_comment(command, i)
            at_word_start = True
            continue
        if not in_single and c == "$" and i + 1 < n and command[i + 1] == "(":
            end = _scan_cmd_subst(command, i + 2)
            if end is None:
                return None
            at_word_start = False
            i = end
            continue
        if not in_single and not in_double and c == "(":
            paren_depth += 1
            at_word_start = True
            i += 1
            continue
        if not in_single and not in_double and c == ")":
            if paren_depth > 0:
                paren_depth -= 1
                at_word_start = True
                i += 1
                continue
            return i + 1
        if not in_single and not in_double and c in " \t\r\n;|&":
            at_word_start = True
        else:
            at_word_start = False
        i += 1
    return None


def extract_substitutions(command: str):
    """Extract immediate $(...) and unquoted `...` substitutions outside single quotes."""
    subs = []
    i = 0
    n = len(command)
    in_single = False
    in_double = False
    at_word_start = True
    while i < n:
        ch = command[i]
        if ch == "\\" and not in_single and i + 1 < n:
            at_word_start = False
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            at_word_start = False
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            at_word_start = False
            i += 1
            continue
        if not in_single and not in_double and at_word_start and ch == "#":
            i = _skip_comment(command, i)
            at_word_start = True
            continue
        if not in_single and ch == "$" and i + 1 < n and command[i + 1] == "(":
            end = _scan_cmd_subst(command, i + 2)
            if end is None:
                deny("Unclosed command substitution is not allowed for orchestrate workers.")
            subs.append(command[i + 2 : end - 1])
            at_word_start = False
            i = end
            continue
        if not in_single and ch == "`":
            j = i + 1
            while j < n and command[j] != "`":
                if command[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                j += 1
            if j < n:
                subs.append(command[i + 1 : j])
                at_word_start = False
                i = j + 1
                continue
        if not in_single and not in_double and ch in " \t\r\n;|&":
            at_word_start = True
        else:
            at_word_start = False
        i += 1
    return subs


def _mask_quoted(command: str) -> str:
    """Hide quoted newlines and separator characters from the command splitter."""
    out = []
    i = 0
    n = len(command)
    in_single = False
    in_double = False
    while i < n:
        c = command[i]
        if c == "\\" and not in_single and i + 1 < n:
            out.append(c)
            out.append(command[i + 1])
            i += 2
            continue
        if c == "'" and not in_double:
            in_single = not in_single
            out.append(c)
            i += 1
            continue
        if c == '"' and not in_single:
            in_double = not in_double
            out.append(c)
            i += 1
            continue
        if (in_single or in_double) and c in "\n;|&":
            out.append(c.translate(_META_MASK))
        else:
            out.append(c)
        i += 1
    return "".join(out)


def _is_cmd_separator(tok: str) -> bool:
    if not tok:
        return False
    if tok in (";", "&&", "||", "|", "&", "\n"):
        return True
    return all(c in ";|&\n" for c in tok)


def split_commands(command: str):
    """Split shell command into simple-command token lists on ; && || | & and newline."""
    lex = shlex.shlex(_mask_quoted(command), posix=True, punctuation_chars=";&|\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    tokens = list(lex)
    cmds = []
    cur = []
    for tok in tokens:
        if _is_cmd_separator(tok):
            if cur:
                cmds.append(cur)
                cur = []
        else:
            cur.append(tok.translate(_META_UNMASK))
    if cur:
        cmds.append(cur)
    return cmds


def _is_cred_path(token: str) -> bool:
    return bool(_CRED_PATH.search(token) or token in (".ssh", ".aws", "~/.ssh", "~/.aws"))


def _deny_cred_path(token: str) -> None:
    if _is_cred_path(token):
        deny("Reading ~/.ssh or ~/.aws is not allowed for orchestrate workers.")


def _search_file_operands(seg, val_flags):
    """Path operands of rg/grep. The pattern is not a file read."""
    saw_pattern_flag = False
    positionals = []
    j = 1
    while j < len(seg):
        token = seg[j]
        name, eq, _value = token.partition("=")
        if token == "--":
            positionals.extend(seg[j + 1 :])
            break
        if token in val_flags:
            if j + 1 < len(seg) and token in _FILE_FLAGS:
                _deny_cred_path(seg[j + 1])
            if token in _PATTERN_FLAGS:
                saw_pattern_flag = True
            j += 2
            continue
        if eq and name in val_flags:
            if name in _FILE_FLAGS:
                _deny_cred_path(token.split("=", 1)[1])
            if name in _PATTERN_FLAGS:
                saw_pattern_flag = True
            j += 1
            continue
        if token.startswith("-"):
            j += 1
            continue
        positionals.append(token)
        j += 1
    if saw_pattern_flag:
        return positionals
    return positionals[1:]


def check_cred_tokens(seg):
    """Check file operands for .ssh or .aws path references."""
    prog = seg[0].rsplit("/", 1)[-1]
    if prog == "rg":
        for token in _search_file_operands(seg, _RG_VAL_FLAGS):
            _deny_cred_path(token)
        return
    if prog in ("grep", "egrep", "fgrep"):
        for token in _search_file_operands(seg, _GREP_VAL_FLAGS):
            _deny_cred_path(token)
        return
    j = 1
    while j < len(seg):
        token = seg[j]
        if token in MESSAGE_VAL_FLAGS:
            j += 2
            continue
        if any(token.startswith(flag + "=") for flag in MESSAGE_VAL_FLAGS):
            j += 1
            continue
        _deny_cred_path(token)
        j += 1


def _skip_wrapper_options(args, val_flags, numeric_adjustment=False):
    j = 0
    while j < len(args):
        token = args[j]
        if token == "--":
            return args[j + 1 :]
        if token in val_flags:
            j += 2
            continue
        if any(token.startswith(flag + "=") for flag in val_flags):
            j += 1
            continue
        if numeric_adjustment and (
            re.match(r"^-\d+$", token) or re.match(r"^-n\d+$", token)
        ):
            j += 1
            continue
        if token.startswith("-"):
            j += 1
            continue
        break
    return args[j:]


def _command_after_builtin(args):
    """Drop `command` flags. -v/-V only describe a name, so nothing runs."""
    j = 0
    lookup = False
    while j < len(args):
        token = args[j]
        if token == "--":
            j += 1
            break
        if token.startswith("-") and not token.startswith("--"):
            if "v" in token[1:] or "V" in token[1:]:
                lookup = True
            j += 1
            continue
        break
    if lookup:
        return []
    return args[j:]


def _command_after_wrapper(prog: str, seg):
    args = seg[1:]
    if prog == "nice":
        return _skip_wrapper_options(args, {"-n", "--adjustment"}, numeric_adjustment=True)
    if prog == "time":
        return _skip_wrapper_options(args, {"-f", "--format", "-o", "--output"})
    if prog == "exec":
        return _skip_wrapper_options(args, {"-a"})
    if prog == "command":
        return _command_after_builtin(args)
    if prog in ("nohup", "builtin"):
        return _skip_wrapper_options(args, set())
    return args


def _check_shell_inline(seg) -> None:
    """Inspect the command string passed to shell -c, including clustered flags."""
    j = 1
    while j < len(seg):
        token = seg[j]
        if token in SHELL_VAL_FLAGS:
            j += 2
            continue
        if any(token.startswith(flag + "=") for flag in SHELL_VAL_FLAGS):
            j += 1
            continue
        if token.startswith("-") and not token.startswith("--") and "c" in token[1:]:
            if j + 1 < len(seg):
                check_command(seg[j + 1])
            return
        j += 1


def _check_gh(seg) -> None:
    sub_tokens = []
    j = 1
    has_delete_method = False
    while j < len(seg):
        token = seg[j]
        if token in ("-X", "--method") and j + 1 < len(seg):
            if seg[j + 1].upper() == "DELETE":
                has_delete_method = True
            j += 2
            continue
        if re.match(r"^(-X|--method=)DELETE$", token, re.IGNORECASE):
            has_delete_method = True
            j += 1
            continue
        if token in GH_VAL_FLAGS:
            j += 2
            continue
        if token.startswith("-"):
            j += 1
            continue
        sub_tokens.append(token)
        j += 1
    if sub_tokens[:2] == ["pr", "merge"]:
        deny("gh pr merge is not allowed for orchestrate workers.")
    if sub_tokens[:1] == ["secret"]:
        deny("gh secret is not allowed for orchestrate workers.")
    if sub_tokens[:2] == ["auth", "token"]:
        deny("gh auth token is not allowed for orchestrate workers.")
    if sub_tokens[:1] == ["api"] and has_delete_method:
        deny("gh api DELETE is not allowed for orchestrate workers.")


def _git_value(base_cmd, *args):
    res = subprocess.run([*base_cmd, *args], capture_output=True, text=True)
    if res.returncode != 0:
        return None
    value = res.stdout.strip()
    return value or None


def _git_lines(base_cmd, *args):
    res = subprocess.run([*base_cmd, *args], capture_output=True, text=True)
    if res.returncode != 0:
        return []
    return [line for line in res.stdout.splitlines() if line]


def _push_remote(base_cmd, head, explicit):
    """Remote git push would use: an explicit arg, else pushRemote, else upstream."""
    if explicit:
        return explicit
    if head and head != "HEAD":
        for key in (f"branch.{head}.pushRemote", f"branch.{head}.remote"):
            value = _git_value(base_cmd, "config", "--get", key)
            if value:
                return value
    return "origin"


def _refspec_destination(ref: str) -> str:
    if ":" in ref:
        return ref.split(":", 1)[1].lstrip("+")
    return ref.lstrip("+")


def _check_push_positionals(pos) -> None:
    for idx, ref in enumerate(pos):
        if _SHELL_EXPANSION.search(ref):
            deny(
                "Unresolved shell expansion in git push arguments is not allowed for orchestrate workers."
            )
        if ref.startswith("+"):
            deny("Force-push refspec (+) is not allowed for orchestrate workers.")
        if ":" in ref:
            dst = ref.split(":", 1)[1].lstrip("+")
            if dst in PROTECTED_BRANCHES:
                deny(f"Pushing to protected branch '{dst}' is not allowed.")
        elif idx >= 1 and ref in PROTECTED_BRANCHES:
            deny(f"Pushing to protected branch '{ref}' is not allowed.")


def _check_configured_push(base_cmd, pos) -> None:
    head = _git_value(base_cmd, "rev-parse", "--abbrev-ref", "HEAD")
    if head in PROTECTED_BRANCHES:
        deny(f"Pushing from protected branch '{head}' is not allowed.")
    remote = _push_remote(base_cmd, head, pos[0] if pos else None)
    for line in _git_lines(base_cmd, "config", "--get-all", f"remote.{remote}.push"):
        dst = _refspec_destination(line)
        if dst in PROTECTED_BRANCHES:
            deny(f"Configured push destination '{dst}' is protected.")


def check_git_push(seg, push_at, git_dir, git_configs) -> None:
    for cfg in git_configs:
        if _PUSH_CFG.search(cfg):
            deny("Overriding push configuration via git -c is not allowed.")
    pos = []
    k = push_at + 1
    while k < len(seg):
        token = seg[k]
        if token in ("--all", "--mirror"):
            deny(f"Bulk push ({token}) is not allowed for orchestrate workers.")
        if token in ("--force", "--force-with-lease", "--force-if-includes") or token.startswith(
            "--force-with-lease="
        ):
            deny("Force pushes are not allowed for orchestrate workers.")
        if token.startswith("-") and not token.startswith("--") and "f" in token[1:]:
            deny("Force pushes (-f) are not allowed for orchestrate workers.")
        if token in GIT_PUSH_VAL_FLAGS:
            k += 2
            continue
        if token.startswith("-"):
            k += 1
            continue
        pos.append(token)
        k += 1
    _check_push_positionals(pos)
    if len(pos) >= 2:
        return
    base_cmd = ["git"] + (["-C", git_dir] if git_dir else [])
    _check_configured_push(base_cmd, pos)


def _check_git(seg) -> None:
    git_dir = None
    git_configs = []
    j = 1
    while j < len(seg):
        token = seg[j]
        if token == "-C" and j + 1 < len(seg):
            git_dir = seg[j + 1]
            j += 2
            continue
        if token == "-c" and j + 1 < len(seg):
            git_configs.append(seg[j + 1])
            j += 2
            continue
        if token in GIT_GLOBAL_VAL_FLAGS:
            j += 2
            continue
        if any(token.startswith(flag + "=") for flag in GIT_GLOBAL_VAL_FLAGS):
            j += 1
            continue
        if token.startswith("-"):
            j += 1
            continue
        break
    if j < len(seg) and seg[j] == "push":
        check_git_push(seg, j, git_dir, git_configs)


def check_segment(seg):
    while seg:
        i = 0
        while i < len(seg) and _ASSIGNMENT.match(seg[i]):
            i += 1
        seg = seg[i:]
        if not seg:
            return
        prog = seg[0].rsplit("/", 1)[-1]
        if prog in WRAPPERS:
            seg = _command_after_wrapper(prog, seg)
            continue
        if prog == "xargs":
            j = 1
            while j < len(seg) and seg[j].startswith("-"):
                j += 1
            seg = seg[j:]
            continue
        if prog in SHELLS:
            _check_shell_inline(seg)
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
        if _ENV_ACCESS.search(" ".join(seg[1:])):
            deny("Reading process environment variables from an interpreter is not allowed.")
    check_cred_tokens(seg)
    if prog == "gh":
        _check_gh(seg)
    elif prog == "git":
        _check_git(seg)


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
