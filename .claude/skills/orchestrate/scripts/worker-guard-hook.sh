#!/usr/bin/env bash
# worker-guard-hook.sh — PreToolUse hook for Bash commands run by orchestrate workers.
#
# Enforces argument-order-independent checks that Claude Code's prefix-only
# --disallowedTools rules cannot express:
#   - gh pr merge, gh secret, gh auth token, and gh api DELETE (-X/--method)
#   - git push force flags (--force, --force-with-lease, -f, +refspec) on any branch,
#     bulk pushes (--all, --mirror), unresolved shell expansions in push args, and
#     pushes targeting dev or master (including HEAD and the branch's configured
#     push remote)
#   - shell -c in any short-flag cluster, and options on command wrappers
#   - env, printenv, wget, and credential/env access (.ssh, .aws, os.environ,
#     os.getenv, process.env) without false-positives on commit/PR message text,
#     search patterns, or quoted newlines
#
# A command is first read the way bash reads it: comments and backslash-newline
# continuations go, and here-document bodies are data, not commands. A body whose
# delimiter is unquoted still runs its $(...) and `...`, so those are checked.
# Programs are found inside { }, ( ), if/while/for/case, <(...) and >(...), after
# redirections, and behind wrappers such as sudo, timeout and nice.
#
# This is a tripwire for a worker that follows a planted instruction, not a
# sandbox. It does not see programs that interpreters or scripts start themselves
# (python3 -c "subprocess.run(...)", bash script.sh, find -exec, git aliases,
# make), other ways to print the environment (export -p, declare -p, set,
# echo "$VAR", /proc/self/environ), or gh api routes other than DELETE (a PUT to
# pulls/N/merge, GraphQL mergePullRequest).
#
# It fails closed. Claude Code runs a command when its hook fails in any way but
# exit 2, so a missing python3, an unreadable payload or a crash in the check all
# refuse the command.

set -euo pipefail

if ! command -v python3 >/dev/null 2>&1; then
  echo "worker-guard-hook: python3 is not installed, so the command can't be checked; refusing it." >&2
  exit 2
fi

HOOK_PAYLOAD=$(cat) || {
  echo "worker-guard-hook: could not read the tool call; refusing it." >&2
  exit 2
}
export HOOK_PAYLOAD

status=0
python3 - <<'PY' || status=$?
import json
import os
import re
import shlex
import subprocess
import sys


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
# Commands that run the rest of their arguments as a command: the options of each
# that take a value, and how many operands come before that command.
WRAPPER_ARGS = {
    "builtin": (set(), 0),
    "caffeinate": ({"-t", "-w"}, 0),
    "chrt": ({"-T", "--sched-runtime", "-P", "--sched-period", "-D", "--sched-deadline"}, 1),
    "doas": ({"-u", "-C"}, 0),
    "exec": ({"-a"}, 0),
    "ionice": ({"-c", "--class", "-n", "--classdata", "-p", "--pid", "-P", "--pgid", "-u", "--uid"}, 0),
    "nohup": (set(), 0),
    "setsid": (set(), 0),
    "stdbuf": ({"-i", "--input", "-o", "--output", "-e", "--error"}, 0),
    "sudo": (
        {
            "-u", "--user", "-g", "--group", "-h", "--host", "-p", "--prompt", "-C", "--close-from",
            "-D", "--chdir", "-r", "--role", "-t", "--type", "-T", "--command-timeout", "-U", "--other-user",
        },
        0,
    ),
    "taskset": (set(), 1),
    "time": ({"-f", "--format", "-o", "--output"}, 0),
    "timeout": ({"-s", "--signal", "-k", "--kill-after"}, 1),
    "unbuffer": (set(), 0),
}
WRAPPERS = set(WRAPPER_ARGS) | {"command", "nice"}
# Words that open or close a compound command; the command they lead follows them.
COMPOUND_WORDS = {"!", "{", "}", "if", "then", "elif", "else", "fi", "do", "done", "while", "until", "esac"}
MESSAGE_VAL_FLAGS = {"-m", "--message", "--body", "--title", "--notes"}
SHELL_VAL_FLAGS = {"-o", "--rcfile", "--init-file"}
FORCE_PUSH = (
    "Force pushes are not allowed for orchestrate workers, on any branch. Fix a pushed "
    "commit with a new commit on top; if the remote branch moved, run "
    "`git pull --no-rebase` and push again."
)
# Placeholders stand in for metacharacters that are quoted or escaped, so shlex's
# punctuation splitting cannot mistake a quoted newline or ';' for a separator, nor
# a quoted '>' for a redirection.
_MASKED = "\n;|&()<>"
_META_MASK = str.maketrans({c: chr(0xE000 + k) for k, c in enumerate(_MASKED)})
_META_UNMASK = str.maketrans({chr(0xE000 + k): c for k, c in enumerate(_MASKED)})
_MASKED_AMP = "&".translate(_META_MASK)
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
# A file descriptor bash takes as part of the redirection that follows it.
_FD_PREFIX = re.compile(r"[0-9]+|\{[A-Za-z_][A-Za-z0-9_]*\}")
# A token that is a redirection, once quoted '<', '>' and '&' are masked.
_REDIRECT = re.compile(
    r"(?:[0-9]+|\{[A-Za-z_][A-Za-z0-9_]*\})?"
    r"(?:<<<|<<|<>|<\uE003|>\uE003|>>|>\||\uE003>>|\uE003>|<|>)"
)
_MAX_NESTING = 32
# Bash's metacharacters: unquoted, each ends a word.
_METACHARS = frozenset(" \t\n;&|()<>")
_IDENT_START = re.compile(r"[A-Za-z_]")
_IDENT_CHAR = re.compile(r"[A-Za-z0-9_]")
# Characters a here-document delimiter may use unquoted. With any other (a $, a
# glob, a brace) the operator is left as text, so the body stays checked.
_PLAIN_DELIM_CHAR = re.compile(r"[A-Za-z0-9_.,:@%+=/-]")
_OPENERS = {")": "(", "}": "{", "]": "["}


class _Unreadable(Exception):
    """Shell text the guard can't read the way bash would."""


class _Unclosed(_Unreadable):
    """The input ended before a quote or substitution closed."""


def _ends_in_continuation(line: str) -> bool:
    return (len(line) - len(line.rstrip("\\"))) % 2 == 1


class _Reader:
    """Rewrite a command the way bash reads it, for the checks that follow.

    Drops comments and backslash-newline continuations. Drops here-document bodies,
    so their text is never taken for commands; a body whose delimiter is unquoted
    still runs its $(...) and `...`, so those are kept, one per line. Backquotes
    become $(...), and $'...' strings are spelled so the scanners below see the
    quoting bash does. Raises _Unreadable for shapes bash versions read
    differently, such as a here-document still waiting for its body when the
    substitution it is in ends.
    """

    def __init__(self, src: str):
        self.s = src
        self.n = len(src)

    def read(self, depth: int = 0) -> str:
        return self._context(0, None, depth, False)[1]

    def _peek(self, i: int):
        """The character bash reads at i, past line continuations, and its index."""
        while self.s.startswith("\\\n", i):
            i += 2
        return (self.s[i] if i < self.n else ""), i

    def _context(self, i, closer, depth, waiting, plain=False, arith=False):
        """Read from i to `closer` (")", "}", "]") or, for None, to the end.

        waiting: an enclosing context has a here-document waiting for its body.
        plain: ${...}, $[...] or a subscript, where << and # are not operators.
        arith: the inside of $((...)) or ((...)), which is plain too.
        Returns the index after the closer and the rewritten text without it.
        """
        if depth > _MAX_NESTING:
            raise _Unreadable(f"substitutions nested more than {_MAX_NESTING} deep")
        plain = plain or arith
        opener = _OPENERS.get(closer)
        out = []
        pending = []
        nest = 1 if arith else 0
        word_start = True
        word_at = 0
        while True:
            c, i = self._peek(i)
            if not c:
                if closer:
                    raise _Unclosed(f"no closing {closer}")
                return i, "".join(out)
            if c == closer and nest == 0:
                if pending:
                    raise _Unreadable("a here-document must end before the substitution it is in")
                return i + 1, "".join(out)
            here = waiting or bool(pending)
            if c == "\\":
                out.append(self.s[i : i + 2])
                i += 2
                word_start = False
                continue
            if c == "'":
                j = self.s.find("'", i + 1)
                if j == -1:
                    raise _Unclosed("no closing '")
                out.append(self.s[i : j + 1])
                i = j + 1
                word_start = False
                continue
            if c == '"':
                i = self._double_quoted(i + 1, out, depth, here)
                word_start = False
                continue
            if c == "`":
                i = self._backquoted(i + 1, out, depth, here)
                word_start = False
                continue
            if c == "$":
                end = self._dollar(i, out, depth, here, ansi_c=True)
                if end is not None:
                    i = end
                    word_start = False
                    continue
            if c == "\n":
                if closer and waiting:
                    raise _Unreadable(
                        "a line break inside a substitution while a here-document waits for its body"
                    )
                out.append("\n")
                i += 1
                if pending:
                    i = self._bodies(i, pending, out, depth)
                    pending = []
                word_start = True
                word_at = len(out)
                continue
            if not plain:
                if c == "#" and word_start:
                    j = self.s.find("\n", i)
                    i = self.n if j == -1 else j
                    continue
                if word_start and _IDENT_START.match(c):
                    end = self._subscript(i, out, depth, here)
                    if end is not None:
                        i = end
                        word_start = False
                        continue
                if c == "<":
                    end = self._heredoc_operator(i, out, pending, word_at)
                    if end is not None:
                        i = end
                        word_start = True
                        word_at = len(out)
                        continue
                if c in "<>":
                    nxt, j = self._peek(i + 1)
                    if nxt == "(":
                        out.append(c + "(")
                        i, text = self._context(j + 1, ")", depth + 1, here)
                        out.append(text + ")")
                        word_start = True
                        word_at = len(out)
                        continue
                if c == "(" and word_start:
                    nxt, j = self._peek(i + 1)
                    if nxt == "(":
                        out.append("((")
                        i, text = self._context(j + 1, ")", depth + 1, here, arith=True)
                        out.append(text + ")")
                        word_start = True
                        word_at = len(out)
                        continue
            if opener and c == opener:
                nest += 1
            elif c == closer:
                nest -= 1
                # Bash reads $((a); b) and ((a); b) as commands, not arithmetic,
                # when the first ) that closes the inner ( isn't followed by ).
                if arith and nest == 0 and self._peek(i + 1)[0] != closer:
                    raise _Unreadable("$(( or (( that is not arithmetic; put a space after the first (")
            out.append(c)
            i += 1
            word_start = c in _METACHARS
            if word_start:
                word_at = len(out)

    def _double_quoted(self, i, out, depth, waiting):
        """A "..." string from just after its opening quote."""
        out.append('"')
        while True:
            c, i = self._peek(i)
            if not c:
                raise _Unclosed('no closing "')
            if c == '"':
                out.append('"')
                return i + 1
            if c == "\\":
                out.append(self.s[i : i + 2])
                i += 2
                continue
            if c == "`":
                i = self._backquoted(i + 1, out, depth, waiting)
                continue
            if c == "$":
                end = self._dollar(i, out, depth, waiting, ansi_c=False)
                if end is not None:
                    i = end
                    continue
            out.append(c)
            i += 1

    def _backquoted(self, i, out, depth, waiting):
        """A `...` substitution from just after its opening backquote, as $(...)."""
        j = i
        while j < self.n and self.s[j] != "`":
            j += 2 if self.s[j] == "\\" else 1
        if j >= self.n:
            raise _Unclosed("no closing `")
        raw = self.s[i:j]
        if waiting and "\n" in raw:
            raise _Unreadable("a line break inside a substitution while a here-document waits for its body")
        inner = re.sub(r"\\([\\`$])", r"\1", raw)
        out.append("$(" + _Reader(inner).read(depth + 1) + ")")
        return j + 1

    def _dollar(self, i, out, depth, waiting, ansi_c):
        """$'...', $(...), $((...)), ${...} or $[...] at i: append it rewritten and
        return the index after it, or None for any other $."""
        c, j = self._peek(i + 1)
        if c == "'" and ansi_c:
            return self._ansi_c(j + 1, out)
        if c == "(":
            c2, k = self._peek(j + 1)
            if c2 == "(":
                # Arithmetic runs only the substitutions in it. Later checks read
                # what is inside $(...) as a command, so keep just those.
                end, text = self._context(k + 1, ")", depth + 1, waiting, arith=True)
                out.append("$((0))")
                out.extend("$(" + sub + ")" for sub in extract_substitutions(text))
                return end
            out.append("$(")
            end, text = self._context(j + 1, ")", depth + 1, waiting)
            out.append(text + ")")
            return end
        if c in ("{", "["):
            closer = "}" if c == "{" else "]"
            out.append("$" + c)
            end, text = self._context(j + 1, closer, depth + 1, waiting, plain=True)
            out.append(text + closer)
            return end
        return None

    def _ansi_c(self, i, out):
        """A $'...' string from just after its opening quote. An escaped quote is
        spelled '\\'' so the scanners below, which don't know $'...', agree with
        bash on where the string ends."""
        out.append("$'")
        while i < self.n:
            c = self.s[i]
            if c == "\\" and i + 1 < self.n:
                out.append("'\\''" if self.s[i + 1] == "'" else self.s[i : i + 2])
                i += 2
                continue
            out.append(c)
            i += 1
            if c == "'":
                return i
        raise _Unclosed("no closing ' for $'")

    def _subscript(self, i, out, depth, waiting):
        """name[...] at the start of a word. Bash reads an assignment's subscript as
        part of the word, so << and # in it are not operators. Taking every
        name[...] for one only keeps more text checked. None when no [ follows the
        name or the subscript never closes."""
        name = []
        j = i
        while True:
            c, j = self._peek(j)
            if not (c and _IDENT_CHAR.match(c)):
                break
            name.append(c)
            j += 1
        if c != "[":
            return None
        try:
            end, text = self._context(j + 1, "]", depth + 1, waiting, plain=True)
        except _Unclosed:
            return None
        out.append("".join(name) + "[" + text + "]")
        return end

    def _heredoc_operator(self, i, out, pending, word_at):
        """<<WORD or <<-WORD at i: queue the body, drop the operator (and any fd
        number before it) from the text, and return the index after WORD. None for
        a lone <, a here-string or a delimiter too unusual to read safely."""
        c2, j = self._peek(i + 1)
        if c2 != "<":
            return None
        c3, k = self._peek(j + 1)
        if c3 == "<":
            out.append("<<<")
            return k + 1
        strip_tabs = c3 == "-"
        parsed = self._delimiter(k + 1 if strip_tabs else k)
        if parsed is None:
            return None
        end, delim, quoted = parsed
        if _FD_PREFIX.fullmatch("".join(out[word_at:])):
            del out[word_at:]
        out.append(" ")
        pending.append((delim, strip_tabs, quoted))
        return end

    def _delimiter(self, i):
        """The here-document word at i: (index after it, delimiter, quoted)."""
        while True:
            c, i = self._peek(i)
            if c not in (" ", "\t"):
                break
            i += 1
        parts = []
        quoted = False
        while True:
            c, i = self._peek(i)
            if not c or c in _METACHARS:
                break
            if c == "\\":
                if i + 1 >= self.n:
                    return None
                parts.append(self.s[i + 1])
                quoted = True
                i += 2
            elif c in ("'", '"'):
                j = self.s.find(c, i + 1)
                if j == -1:
                    return None
                text = self.s[i + 1 : j]
                if "\n" in text or (c == '"' and any(ch in text for ch in "\\$`")):
                    return None
                parts.append(text)
                quoted = True
                i = j + 1
            elif _PLAIN_DELIM_CHAR.match(c):
                parts.append(c)
                i += 1
            else:
                return None
        delim = "".join(parts)
        return (i, delim, quoted) if delim else None

    def _bodies(self, i, pending, out, depth):
        """Read each waiting body from i. Keeps what an unquoted body runs."""
        for delim, strip_tabs, quoted in pending:
            i, body = self._body(i, delim, strip_tabs, quoted)
            if not quoted:
                for sub in _Reader(body)._substitutions(depth):
                    out.append(sub + "\n")
        return i

    def _body(self, i, delim, strip_tabs, quoted):
        """(index after the delimiter line, body). With an unquoted delimiter bash
        joins backslash-newline first, so `EO\\` then `F` ends the body. With no
        delimiter line, the body runs to the end of the input, as bash reads it."""
        lines = []
        line = None
        while i < self.n:
            j = self.s.find("\n", i)
            part = self.s[i:] if j == -1 else self.s[i:j]
            i = self.n if j == -1 else j + 1
            if line is None and strip_tabs:
                part = part.lstrip("\t")
            if not quoted and j != -1 and _ends_in_continuation(part):
                line = (line or "") + part[:-1]
                continue
            line = (line or "") + part
            if line == delim:
                return i, "\n".join(lines)
            lines.append(line)
            line = None
        if line is not None:
            lines.append(line)
        return i, "\n".join(lines)

    def _substitutions(self, depth):
        """The $(...), `...`, $((...)) and ${...} an unquoted here-document body
        expands, rewritten. Quotes are plain characters in a body."""
        found = []
        i = 0
        while i < self.n:
            c = self.s[i]
            if c == "\\":
                i += 2
                continue
            piece = []
            end = None
            if c == "`":
                end = self._backquoted(i + 1, piece, depth, False)
            elif c == "$":
                end = self._dollar(i, piece, depth, False, ansi_c=False)
            if end is None:
                i += 1
                continue
            found.append("".join(piece))
            i = end
        return found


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
    """Hide quoted and escaped metacharacters from the command splitter, and start
    each redirection a token of its own: `dev>out` is the word dev and a
    redirection, while `2>&1` stays one token."""
    out = []
    i = 0
    n = len(command)
    in_single = False
    in_double = False
    word_at = 0
    while i < n:
        c = command[i]
        if c == "\\" and not in_single and i + 1 < n:
            nxt = command[i + 1]
            masked = nxt.translate(_META_MASK)
            # Outside quotes bash drops the backslash; inside "..." it keeps it.
            out.append(masked if not in_double and masked != nxt else c + masked)
            i += 2
            continue
        if c == "'" and not in_double:
            in_single = not in_single
        elif c == '"' and not in_single:
            in_double = not in_double
        elif in_single or in_double:
            c = c.translate(_META_MASK)
        elif c in "<>" or (c == "&" and command[i + 1 : i + 2] == ">"):
            if not _FD_PREFIX.fullmatch("".join(out[word_at:])):
                out.append(" ")
            j = i + 1
            while j < n and command[j] in "<>&|" and j - i < 3:
                j += 1
            out.append(command[i:j].replace("&", _MASKED_AMP))
            word_at = len(out)
            i = j
            continue
        elif c in " \t\r\n;|&()":
            out.append(c)
            word_at = len(out)
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _is_cmd_separator(tok: str) -> bool:
    return bool(tok) and all(c in ";|&\n()" for c in tok)


def split_commands(command: str):
    """Split a shell command into simple commands on ; && || | & ( ) and newline.

    Returns (args, redirection targets) for each, with the redirections taken out
    of args, so one before the program can't stand in for it.
    """
    lex = shlex.shlex(_mask_quoted(command), posix=True, punctuation_chars=";&|\n()")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""
    cmds = []
    args, targets = [], []
    want_target = False
    for tok in lex:
        if _is_cmd_separator(tok):
            if args or targets:
                cmds.append((args, targets))
            args, targets = [], []
            want_target = False
            continue
        if want_target:
            targets.append(tok.translate(_META_UNMASK))
            want_target = False
            continue
        m = _REDIRECT.match(tok)
        if m:
            rest = tok[m.end() :]
            if rest:
                targets.append(rest.translate(_META_UNMASK))
            else:
                want_target = True
            continue
        args.append(tok.translate(_META_UNMASK))
    if args or targets:
        cmds.append((args, targets))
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
    if prog == "command":
        return _command_after_builtin(args)
    val_flags, operands = WRAPPER_ARGS[prog]
    return _skip_wrapper_options(args, val_flags)[operands:]


def _check_shell_inline(seg, depth) -> None:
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
                check_command(seg[j + 1], depth + 1)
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


def _current_branch(base_cmd):
    return _git_value(base_cmd, "rev-parse", "--abbrev-ref", "HEAD")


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


def _check_push_positionals(base_cmd, pos) -> None:
    for idx, ref in enumerate(pos):
        if _SHELL_EXPANSION.search(ref):
            deny(
                "Unresolved shell expansion in git push arguments is not allowed for orchestrate workers."
            )
        if ref.startswith("+"):
            deny(FORCE_PUSH)
        if ":" in ref:
            src, _, dst = ref.partition(":")
            dst = dst.lstrip("+") or src
        elif idx >= 1:
            dst = ref
        else:
            continue
        if dst in ("HEAD", "@"):
            dst = _current_branch(base_cmd) or dst
        if dst in PROTECTED_BRANCHES:
            deny(f"Pushing to protected branch '{dst}' is not allowed.")


def _check_configured_push(base_cmd, pos) -> None:
    head = _current_branch(base_cmd)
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
            deny(FORCE_PUSH)
        if token.startswith("-") and not token.startswith("--") and "f" in token[1:]:
            deny(FORCE_PUSH)
        if token in GIT_PUSH_VAL_FLAGS:
            k += 2
            continue
        if token.startswith("-"):
            k += 1
            continue
        pos.append(token)
        k += 1
    base_cmd = ["git"] + (["-C", git_dir] if git_dir else [])
    _check_push_positionals(base_cmd, pos)
    if len(pos) >= 2:
        return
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


def check_segment(seg, depth=0):
    while seg:
        i = 0
        while i < len(seg) and _ASSIGNMENT.match(seg[i]):
            i += 1
        seg = seg[i:]
        if not seg:
            return
        if seg[0] in COMPOUND_WORDS:
            seg = seg[1:]
            continue
        if seg[0] == "function":
            seg = seg[2:]
            continue
        if seg[0] == "coproc":
            seg = seg[2:] if len(seg) > 2 and seg[2] == "{" else seg[1:]
            continue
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
            _check_shell_inline(seg, depth)
            return
        if prog == "eval":
            check_command(" ".join(seg[1:]), depth + 1)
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


def check_command(command: str, depth: int = 0):
    if depth > _MAX_NESTING:
        deny(f"Commands nested more than {_MAX_NESTING} deep are not allowed for orchestrate workers.")
    if not command.strip():
        return
    try:
        text = _Reader(command).read(depth)
    except _Unreadable as exc:
        deny(f"Shell syntax the guard can't read safely ({exc}) is not allowed for orchestrate workers.")
    for sub in extract_substitutions(text):
        check_command(sub, depth + 1)
    try:
        segments = split_commands(text)
    except ValueError:
        deny("Unparseable shell syntax is not allowed for orchestrate workers.")
    for args, targets in segments:
        for target in targets:
            _deny_cred_path(target)
        if args:
            check_segment(args, depth)


def main():
    unreadable = "The guard hook could not read this tool call, so it is refused."
    try:
        payload = json.loads(os.environ.get("HOOK_PAYLOAD", ""))
    except ValueError:
        deny(unreadable)
    tool_input = payload.get("tool_input") if isinstance(payload, dict) else None
    if not isinstance(tool_input, dict):
        deny(unreadable)
    command = tool_input.get("command") or ""
    if not isinstance(command, str):
        deny(unreadable)
    check_command(command)


try:
    main()
except Exception as exc:
    deny(f"The guard hook failed while checking this command ({type(exc).__name__}), so it is refused.")
PY
if [ "$status" -ne 0 ]; then
  echo "worker-guard-hook: the check exited $status; refusing the command." >&2
  exit 2
fi
