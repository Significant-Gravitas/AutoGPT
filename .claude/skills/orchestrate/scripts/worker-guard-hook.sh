#!/usr/bin/env bash
# worker-guard-hook.sh — PreToolUse hook for Bash commands run by orchestrate workers.
#
# Enforces argument-order-independent checks that Claude Code's prefix-only
# --disallowedTools rules cannot express:
#   - gh pr merge, gh secret, gh auth token, and gh api DELETE (-X/--method)
#   - git push force flags (--force, --force-with-lease, -f, +refspec) on any branch,
#     bulk pushes (--all, --branches, --mirror, ':' and patterns), unresolved shell
#     expansions in push args, and pushes that can reach dev or master: under any
#     name git resolves to them (heads/dev, refs/heads/Dev), and wherever the
#     repository sends a push that names no destination or names HEAD (the branch,
#     push.default, remote.<name>.push, the push remote, a mirror remote)
#   - shell -c in any short-flag cluster, and options on command wrappers
#   - env, printenv, wget, and credential/env access (.ssh, .aws, os.environ,
#     os.getenv, process.env) without false-positives on commit/PR message text,
#     search patterns, or quoted newlines
#
# A command is first read the way bash reads it: comments and backslash-newline
# continuations go, and here-document bodies are data, not commands. A body whose
# delimiter is unquoted still runs its $(...) and `...`, so those are checked.
# Programs are found inside { }, ( ), if/while/for/case, <(...) and >(...), after
# redirections, and behind wrappers such as sudo, timeout, nice, xargs and watch.
# A push that takes its destination from the repository is checked in every
# directory the command can cd to and on every branch it checks out, and refused
# when the command changes them in a way the guard can't follow.
#
# This is a tripwire for a worker that follows a planted instruction, not a
# sandbox. It does not see programs that interpreters or scripts start themselves
# (python3 -c "subprocess.run(...)", bash script.sh, a script piped to sh,
# find -exec, git aliases, make), files a command writes (a redirection, cp or tee
# into this hook's folder or Claude Code's settings is not refused; the deny list
# only keeps the file tools off them), words xargs reads from its input, other ways to
# print the environment (export -p, declare -p, set, echo "$VAR",
# /proc/self/environ), or gh api routes other than DELETE (a PUT to pulls/N/merge,
# GraphQL mergePullRequest).
#
# It fails closed. Claude Code runs a command when its hook fails in any way but
# exit 2, so a missing python3, an unreadable payload or a crash in the check all
# refuse the command. So does a check that runs longer than TIME_LIMIT (10 s): a
# PreToolUse hook that reaches Claude Code's own timeout is cancelled without a
# decision, and the command runs, unless the hook has onFailure "block".

set -euo pipefail

if ! command -v python3 >/dev/null 2>&1; then
  echo "worker-guard-hook: python3 is not installed, so the command can't be checked; refusing it." >&2
  exit 2
fi

# The checker's program comes from the here-document on stdin, and the tool call from
# fd 3, the hook's own stdin. An environment variable would cap the call at 128 KiB,
# the most Linux allows in one, so a larger Bash call could not be checked.
status=0
python3 - 3<&0 <<'PY' || status=$?
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time

# The check refuses the command once it has run this long, well inside the hook
# timeout worker-permissions.sh gives Claude Code. WORKER_GUARD_TIME_LIMIT can only
# lower it, for tests.
TIME_LIMIT = 10.0


def _time_limit() -> float:
    try:
        lower = float(os.environ.get("WORKER_GUARD_TIME_LIMIT", ""))
    except ValueError:
        return TIME_LIMIT
    return lower if 0 < lower < TIME_LIMIT else TIME_LIMIT


def _out_of_time(signum=None, frame=None) -> None:
    # Exit 2 refuses the command even if a decision was half printed.
    sys.stderr.write(
        f"worker-guard-hook: checking this command took longer than {_LIMIT:g} s, so it is refused.\n"
    )
    sys.stderr.flush()
    os._exit(2)


_LIMIT = _time_limit()
_DEADLINE = time.monotonic() + _LIMIT
signal.signal(signal.SIGALRM, _out_of_time)
signal.setitimer(signal.ITIMER_REAL, _LIMIT)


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


PROTECTED_BRANCHES = ("dev", "master")
GIT_GLOBAL_VAL_FLAGS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env"}
# git's options that choose the repository. The guard passes them on when it reads
# the repository a push runs in.
GIT_REPO_FLAGS = {"-C", "--git-dir", "--work-tree"}
# git push's long options by their full names; git takes any unambiguous abbreviation.
GIT_PUSH_VAL_OPTS = ("repo", "push-option", "receive-pack", "exec")
GIT_PUSH_BULK_OPTS = ("all", "branches", "mirror")
GIT_PUSH_FORCE_OPTS = ("force", "force-with-lease", "force-if-includes")
# git checkout and git switch options whose value names a new branch.
_CHECKOUT_NEW_BRANCH = {"-b", "-B", "-c", "-C", "--orphan", "--create", "--force-create"}
# git config options and subcommands that only read settings.
_CONFIG_READS = {
    "-l", "--list", "--get", "--get-all", "--get-regexp", "--get-urlmatch", "--get-color",
    "--get-colorbool", "get", "list",
}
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
    # Without -x, watch also runs its words as one line with sh -c.
    "watch": ({"-n", "--interval", "-q", "--equexit", "-s", "--shotsdir"}, 0),
    # GNU and BSD xargs.
    "xargs": (
        {
            "-a", "--arg-file", "-d", "--delimiter", "-E", "-I", "-J", "-L", "-n", "--max-args",
            "-P", "--max-procs", "-R", "-S", "-s", "--max-chars", "--process-slot-var",
        },
        0,
    ),
}
WRAPPERS = set(WRAPPER_ARGS) | {"command", "nice"}
# Words that open or close a compound command; the command they lead follows them.
COMPOUND_WORDS = {"!", "{", "}", "if", "then", "elif", "else", "fi", "do", "done", "while", "until", "esac"}
MESSAGE_VAL_FLAGS = {"-m", "--message", "--body", "--title", "--notes"}
# gh's -b is --body; git's -b names a branch.
GH_MESSAGE_VAL_FLAGS = MESSAGE_VAL_FLAGS | {"-b"}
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
# Settings that decide where a push goes, and include.path and includeIf, which can
# load any of them from a file.
_PUSH_CFG = re.compile(r"^(remote|push|branch|include|includeif)\.", re.IGNORECASE)
# Variables that point git at another repository or at other settings.
_GIT_STATE_VARS = re.compile(r"GIT_(DIR|WORK_TREE|COMMON_DIR|NAMESPACE|CONFIG\w*)|HOME|XDG_CONFIG_HOME")
_SHELL_EXPANSION = re.compile(r"\$|`")
# NAME=, NAME+= and NAME[i]= before a program are assignments, not the program.
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\[[^\]]*\])?\+?=")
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
        name.

        A [ that never closes raises _Unclosed, which refuses the command, even
        where bash reads that [ as a plain character, as in echo a[ (quoting the
        word gets it checked). Reading on from such a word as plain text would
        scan the rest of the command again for every such word, in time quadratic
        in its length."""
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
        end, text = self._context(j + 1, "]", depth + 1, waiting, plain=True)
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


# The two scanners below read the _Reader's output, which has no comments left:
# the reader drops each one, and a # it keeps (in a subscript, ${...}, $[...] or
# arithmetic, after a backslash, or inside a word) is plain text to bash, which
# still runs the substitutions after it. So neither scanner takes # for the start
# of a comment, which would hide them.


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
        if not in_single and c == "$" and i + 1 < n and command[i + 1] == "(":
            end = _scan_cmd_subst(command, i + 2)
            if end is None:
                return None
            i = end
            continue
        if not in_single and not in_double and c == "(":
            paren_depth += 1
            i += 1
            continue
        if not in_single and not in_double and c == ")":
            if paren_depth > 0:
                paren_depth -= 1
                i += 1
                continue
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
        if not in_single and ch == "$" and i + 1 < n and command[i + 1] == "(":
            end = _scan_cmd_subst(command, i + 2)
            if end is None:
                deny("Unclosed command substitution is not allowed for orchestrate workers.")
            subs.append(command[i + 2 : end - 1])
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
                i = j + 1
                continue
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
    """Check file operands for .ssh or .aws path references. The value of a git or gh
    message option (-m, --body, gh's -b) is text, not a file."""
    prog = seg[0].rsplit("/", 1)[-1]
    if prog == "rg":
        for token in _search_file_operands(seg, _RG_VAL_FLAGS):
            _deny_cred_path(token)
        return
    if prog in ("grep", "egrep", "fgrep"):
        for token in _search_file_operands(seg, _GREP_VAL_FLAGS):
            _deny_cred_path(token)
        return
    message_flags = {"git": MESSAGE_VAL_FLAGS, "gh": GH_MESSAGE_VAL_FLAGS}.get(prog, set())
    j = 1
    while j < len(seg):
        token = seg[j]
        if token in message_flags:
            j += 2
            continue
        if any(token.startswith(flag + "=") for flag in message_flags):
            j += 1
            continue
        _deny_cred_path(token)
        j += 1


def _takes_value(token, val_flags) -> bool:
    """Whether an option takes the next word as its value: one of val_flags, a
    cluster such as -0n that ends in one, or an abbreviation getopt_long reads as
    one, such as --sig for --signal."""
    if token in val_flags:
        return True
    if token.startswith("--"):
        return "=" not in token and any(f.startswith(token) for f in val_flags if f.startswith("--"))
    for k, ch in enumerate(token[1:], start=1):
        if "-" + ch in val_flags:
            return k == len(token) - 1
    return False


def _skip_wrapper_options(args, val_flags, numeric_adjustment=False):
    j = 0
    while j < len(args):
        token = args[j]
        if token == "--":
            return args[j + 1 :]
        if not token.startswith("-"):
            break
        if numeric_adjustment and re.match(r"^-n?\d+$", token):
            j += 1
            continue
        j += 2 if _takes_value(token, val_flags) else 1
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


def _protected_ref(name: str) -> bool:
    """Whether a ref name a push writes can be dev or master on the remote.

    Git finds dev, heads/dev and refs/heads/dev all at refs/heads/dev, and a remote
    on a case-insensitive filesystem stores Dev or refs/HEADS/dev there too. So any
    name whose last part is dev or master counts, in any case, unless it is spelled
    out in another refs/ namespace, such as refs/tags/dev or refs/remotes/origin/dev.
    """
    parts = [p for p in name.lstrip("+").casefold().split("/") if p not in ("", ".")]
    if not parts or parts[-1] not in PROTECTED_BRANCHES:
        return False
    return not (len(parts) > 2 and parts[0] == "refs" and parts[1] != "heads" and ".." not in parts)


def _refspec_target(ref: str) -> str:
    """The name a refspec writes on the remote: its destination, or its source when
    it names none (git push origin feat/x)."""
    src, colon, dst = ref.partition(":")
    return (dst or src) if colon else ref


def _is_head(name: str) -> bool:
    return name.casefold() in ("head", "@")


def _abbreviates(name: str, options) -> bool:
    """Whether --name is one of options, or an abbreviation git reads as one."""
    return bool(name) and any(option.startswith(name) for option in options)


def _branch_name(ref: str) -> str:
    for prefix in ("refs/heads/", "heads/"):
        if ref.startswith(prefix):
            return ref[len(prefix) :]
    return ref


UNKNOWN_PUSH = (
    "This command changes {} before a git push that takes its destination from the "
    "repository, so the guard can't tell where the push goes. Push in a command of "
    "its own, or name the destination: git push origin HEAD:<branch>."
)


class _Pushes:
    """Pushes that take their destination from the repository, and what the rest of
    the command does to it.

    A push that names no destination, names HEAD, or names a branch alone goes where
    the repository's branch and settings send it. They are read once the whole
    command is checked, in every directory the command can cd to, for the branch
    the repository is on and every branch the command checks out. A change the
    guard can't follow refuses those pushes.
    """

    def __init__(self):
        self.found = []  # (git's repository options, remote, refspecs)
        self.dirs = [None]  # None: the directory the hook runs in, if the call names none
        self.heads = []  # (branch, start point) for each branch the command checks out
        self.unknown = None  # a change the guard can't follow

    def cannot_follow(self, what):
        self.unknown = self.unknown or what

    def note_cd(self, args):
        """Add where `cd ARGS` or `pushd ARGS` leads from each directory so far.

        Each cd can double the directories, so they stop growing once the guard
        stops following them. From then on they don't matter: every push that
        would read them is refused."""
        if self.unknown:
            return
        j = 0
        while j < len(args) and args[j].startswith("-") and args[j] != "-":
            j += 1
            if args[j - 1] == "--":
                break
        target = args[j] if j < len(args) else "~"
        if target == "-" or target.startswith("+") or re.search(r"[$`*?\[]", target):
            self.cannot_follow(f"the directory (cd {target})")
            return
        for d in list(self.dirs):
            path = os.path.normpath(os.path.join(d or os.getcwd(), os.path.expanduser(target)))
            if path not in self.dirs:
                self.dirs.append(path)
        if len(self.dirs) > 8:
            self.cannot_follow("the directory more often than the guard follows")

    def note_assignments(self, words):
        for word in words:
            name = re.split(r"[\[+=]", word, maxsplit=1)[0]
            if _GIT_STATE_VARS.fullmatch(name):
                self.cannot_follow(f"{name}, which git reads")

    def note_git(self, sub, args):
        """Note a git command that can move the repository to another branch, or
        change the settings a later push reads."""
        if sub in ("checkout", "switch"):
            self._note_checkout(sub, args)
        elif sub == "rebase":
            # git rebase UPSTREAM BRANCH checks out BRANCH first.
            operands = _operands(args, {"--onto", "-s", "--strategy", "-X", "--strategy-option", "-x", "--exec"})
            if len(operands) > 1:
                self._note_branch(sub, operands[1])
        elif sub == "symbolic-ref":
            operands = _operands(args, {"-m"})
            if len(operands) > 1 and operands[0] == "HEAD":
                self._note_branch(sub, _branch_name(operands[1]))
        elif sub == "branch" and any(_changes_branch(a) for a in args):
            self.cannot_follow("the branch or its upstream (git branch)")
        elif sub == "config" and not any(a in _CONFIG_READS for a in args):
            self.cannot_follow("git's settings (git config)")

    def _note_checkout(self, sub, args):
        if sub == "checkout" and "--" in args:
            return  # it restores files, and the branch stays
        new = None
        operands = []
        j = 0
        while j < len(args):
            arg = args[j]
            name, eq, value = arg.partition("=")
            if arg in _CHECKOUT_NEW_BRANCH:
                new = args[j + 1] if j + 1 < len(args) else None
                j += 1
            elif eq and name in _CHECKOUT_NEW_BRANCH:
                new = value
            elif not arg.startswith("-") or arg == "-":
                operands.append(arg)
            j += 1
        branch = new or (operands[0] if operands else None)
        if branch is not None:
            self._note_branch(sub, branch, operands[0] if new and operands else None)

    def _note_branch(self, sub, branch, start=None):
        if branch == "-" or branch.startswith("@{") or _SHELL_EXPANSION.search(branch):
            self.cannot_follow(f"the branch (git {sub} {branch})")
        else:
            self.heads.append((branch, start))


PUSHES = _Pushes()


def _operands(args, val_flags):
    """The words in args that are not options or option values."""
    operands = []
    j = 0
    while j < len(args):
        if args[j] == "--":
            return operands + args[j + 1 :]
        if args[j].startswith("-"):
            j += 2 if _takes_value(args[j], val_flags) else 1
            continue
        operands.append(args[j])
        j += 1
    return operands


def _changes_branch(arg) -> bool:
    """Whether a git branch option renames the current branch or sets its upstream."""
    if arg.startswith("--"):
        return _abbreviates(arg[2:].split("=", 1)[0], ("move", "set-upstream-to", "track", "unset-upstream"))
    return arg.startswith("-") and any(c in "mMtu" for c in arg[1:])


def _check_push_refspecs(refspecs) -> None:
    """Check the destinations a push names. HEAD and @ are left for the check
    against the repository."""
    for ref in refspecs:
        if ref.startswith("+"):
            deny(FORCE_PUSH)
        if ref == ":":
            deny("Pushing every matching branch (':') is not allowed for orchestrate workers.")
        if "*" in ref:
            deny("Pattern refspecs can push dev or master, so they are not allowed for orchestrate workers.")
        target = _refspec_target(ref)
        if not _is_head(target) and _protected_ref(target):
            deny(f"Pushing to protected branch '{target}' is not allowed.")


def check_git_push(seg, push_at, repo_flags, git_configs) -> None:
    for cfg in git_configs:
        if _PUSH_CFG.search(cfg):
            deny("Overriding push configuration via git -c or --config-env is not allowed.")
    pos = []
    repo = None
    k = push_at + 1
    while k < len(seg):
        token = seg[k]
        if token == "--":
            pos.extend(seg[k + 1 :])
            break
        if token.startswith("--"):
            name, eq, value = token[2:].partition("=")
            if _abbreviates(name, GIT_PUSH_BULK_OPTS):
                deny(f"Bulk push ({token}) is not allowed for orchestrate workers.")
            if _abbreviates(name, GIT_PUSH_FORCE_OPTS):
                deny(FORCE_PUSH)
            if _abbreviates(name, ("repo",)):
                repo = value if eq else (seg[k + 1] if k + 1 < len(seg) else "")
            k += 2 if not eq and _abbreviates(name, GIT_PUSH_VAL_OPTS) else 1
            continue
        if token.startswith("-") and token != "-":
            if "f" in token[1:]:
                deny(FORCE_PUSH)
            k += 2 if _takes_value(token, {"-o"}) else 1
            continue
        pos.append(token)
        k += 1
    for word in pos + [repo or ""]:
        if _SHELL_EXPANSION.search(word):
            deny(
                "Unresolved shell expansion in git push arguments is not allowed for orchestrate workers."
            )
    _check_push_refspecs(pos[1:])
    # git push --repo=R pushes to R when no remote follows it.
    PUSHES.found.append((repo_flags, pos[0] if pos else repo, pos[1:]))


def _git(base_cmd, *args):
    # git gets what is left of the time limit, less a quarter of the limit. The limit
    # ends the check with os._exit, which would leave a git that hangs running on its
    # own; on its timeout subprocess.run kills git first, and the command is refused
    # the same way.
    left = _DEADLINE - time.monotonic() - _LIMIT / 4
    if left <= 0:
        _out_of_time()
    try:
        return subprocess.run(
            [*base_cmd, *args], capture_output=True, encoding="utf-8", errors="surrogateescape",
            timeout=left,
        )
    except subprocess.TimeoutExpired:
        _out_of_time()


def _read_repository(base_cmd):
    """(branch, settings) of the repository base_cmd runs git in, or None when git
    can't read it. The branch is None when HEAD is detached. The settings map each
    key, spelt the way `git config --list` spells it, to its values (None for a key
    with no value)."""
    res = _git(base_cmd, "symbolic-ref", "-q", "HEAD")
    if res.returncode not in (0, 1):
        return None
    branch = _branch_name(res.stdout.strip()) or None
    res = _git(base_cmd, "config", "--list", "-z")
    if res.returncode != 0:
        return None
    settings = {}
    for entry in res.stdout.split("\0"):
        if entry:
            key, newline, value = entry.partition("\n")
            settings.setdefault(key, []).append(value if newline else None)
    return branch, settings


def _git_true(value) -> bool:
    return value is None or value.strip().lower() not in ("false", "no", "off", "0", "")


def _push_remote(settings, branch) -> str:
    """The remote a push that names none goes to, picked the way git picks it."""
    keys = ["remote.pushdefault"]
    if branch:
        keys = [f"branch.{branch}.pushremote", "remote.pushdefault", f"branch.{branch}.remote"]
    for key in keys:
        values = settings.get(key)
        if values and values[-1]:
            return values[-1]
    return "origin"


def _check_configured_refspec(spec, branch) -> None:
    spec = (spec or "").strip()
    if spec.startswith("^"):
        return  # a negative refspec only leaves refs out
    if spec.startswith("+"):
        deny(f"The configured push refspec '{spec}' forces the push. {FORCE_PUSH}")
    if spec == ":" or "*" in spec:
        deny(f"The configured push refspec '{spec}' can push dev or master, so it is not allowed.")
    dst = _refspec_target(spec)
    if _is_head(dst):
        dst = branch or dst
    if _protected_ref(dst):
        deny(f"Configured push destination '{dst}' is protected.")


def _check_push_from(settings, branch, checked_out, remote, refspecs, on_head, by_name) -> None:
    """Check one push with the repository on branch (None when detached), which the
    command itself checks out when checked_out is true."""
    remote = remote or _push_remote(settings, branch)
    mirror = settings.get(f"remote.{remote}.mirror")
    if mirror and _git_true(mirror[-1]):
        deny(f"Mirror pushes (remote.{remote}.mirror) are not allowed for orchestrate workers.")
    configured = settings.get(f"remote.{remote}.push", [])
    for spec in configured:
        _check_configured_refspec(spec, branch)
    if on_head and branch and _protected_ref(branch):
        if checked_out:
            deny(
                f"This command checks out '{branch}', a protected branch, and runs a git push "
                "that pushes whatever branch is checked out. Push in a command of its own, or "
                "name the destination: git push origin HEAD:<branch>."
            )
        deny(f"Pushing from protected branch '{branch}' is not allowed.")
    mode = ((settings.get("push.default") or [None])[-1] or "simple").lower()
    if not refspecs and not configured and mode == "matching":
        deny(
            "push.default=matching pushes every branch that is also on the remote, dev "
            "and master included. Name your branch: git push origin HEAD:<branch>."
        )
    if mode in ("upstream", "tracking"):
        names = [_branch_name(r) for r in by_name] + ([branch] if branch and not refspecs else [])
        for name in names:
            starts = [start for head, start in PUSHES.heads if head == name and start]
            for upstream in settings.get(f"branch.{name}.merge", []) + starts:
                if upstream and _protected_ref(upstream):
                    deny(
                        f"With push.default={mode}, git pushes {name} to its upstream "
                        f"'{upstream}', a protected branch. Name the destination: "
                        f"git push origin {name}:{name}."
                    )


_REPOSITORIES = {}  # each repository is read once per command


def check_pushes_against_the_repository() -> None:
    """Check each push that takes its destination from the repository."""
    for repo_flags, remote, refspecs in PUSHES.found:
        on_head = not refspecs or any(_is_head(_refspec_target(r)) for r in refspecs)
        by_name = [r for r in refspecs if ":" not in r and not _is_head(r)]
        if not on_head and not by_name:
            continue
        if PUSHES.unknown:
            deny(UNKNOWN_PUSH.format(PUSHES.unknown))
        for d in PUSHES.dirs:
            base_cmd = ("git", *(["-C", d] if d else []), *repo_flags)
            if base_cmd not in _REPOSITORIES:
                _REPOSITORIES[base_cmd] = _read_repository(base_cmd)
            repo = _REPOSITORIES[base_cmd]
            if repo is None:
                deny(
                    "The guard can't read the repository this git push runs in, so it can't "
                    "tell where the push goes. Name the destination: git push origin HEAD:<branch>."
                )
            branch, settings = repo
            _check_push_from(settings, branch, False, remote, refspecs, on_head, by_name)
            for head, _ in PUSHES.heads:
                _check_push_from(settings, head, True, remote, refspecs, on_head, by_name)


def _check_git(seg) -> None:
    repo_flags = []
    git_configs = []
    j = 1
    while j < len(seg):
        token = seg[j]
        name, eq, value = token.partition("=")
        if token in GIT_REPO_FLAGS and j + 1 < len(seg):
            repo_flags += [token, seg[j + 1]]
            j += 2
            continue
        if (eq and name in GIT_REPO_FLAGS) or token == "--bare":
            repo_flags.append(token)
            j += 1
            continue
        if token in ("-c", "--config-env") and j + 1 < len(seg):
            git_configs.append(seg[j + 1])
            j += 2
            continue
        if eq and name == "--config-env":
            git_configs.append(value)
            j += 1
            continue
        if token in GIT_GLOBAL_VAL_FLAGS:
            j += 2
            continue
        if token.startswith("-"):
            j += 1
            continue
        break
    if j >= len(seg):
        return
    if seg[j] == "push":
        check_git_push(seg, j, repo_flags, git_configs)
    else:
        PUSHES.note_git(seg[j], seg[j + 1 :])


def check_segment(seg, depth=0):
    watched = False
    while seg:
        i = 0
        while i < len(seg) and _ASSIGNMENT.match(seg[i]):
            i += 1
        PUSHES.note_assignments(seg[:i])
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
            rest = _command_after_wrapper(prog, seg)
            # The first watch's line holds every watch after it, and checking it
            # checks theirs. Checking each again here would double the work with
            # every watch in the chain.
            if prog == "watch" and not watched:
                check_command(" ".join(rest), depth + 1)
                watched = True
            seg = rest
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
    if prog in ("cd", "pushd"):
        PUSHES.note_cd(seg[1:])
    if prog in ("export", "declare", "typeset", "readonly", "local"):
        PUSHES.note_assignments(seg[1:])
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
        with os.fdopen(3, encoding="utf-8") as stream:
            payload = json.loads(stream.read())
    except (OSError, ValueError):
        deny(unreadable)
    tool_input = payload.get("tool_input") if isinstance(payload, dict) else None
    if not isinstance(tool_input, dict):
        deny(unreadable)
    command = tool_input.get("command") or ""
    if not isinstance(command, str):
        deny(unreadable)
    # The command runs in the session's directory, which Claude Code reports.
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and os.path.isdir(cwd):
        PUSHES.dirs = [cwd]
    check_command(command)
    check_pushes_against_the_repository()


try:
    main()
except Exception as exc:
    deny(f"The guard hook failed while checking this command ({type(exc).__name__}), so it is refused.")
# The check let the command through; the time limit no longer applies.
signal.setitimer(signal.ITIMER_REAL, 0)
PY
if [ "$status" -ne 0 ]; then
  echo "worker-guard-hook: the check exited $status; refusing the command." >&2
  exit 2
fi
