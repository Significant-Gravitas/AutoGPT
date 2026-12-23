"""The files a shell command runs directly (``bash x.sh``, ``python3 -W ignore x.py``,
``source x``, ``./x``), so the supervisor judges a script by what it does rather
than by the line that starts it. A run whose file cannot be told for certain is
reported as unclear, never guessed. One through ``make``, a test runner's own
search, ``eval``, a wrapper not listed here or another script is not found, nor is
code an interpreter reads from a pipe, a heredoc or a redirect outside its command.
"""

import posixpath
import re
from typing import Literal

from pydantic import BaseModel

from backend.copilot.context import E2B_WORKDIR

from .shell_commands import read_commands, resolve_path
from .shell_syntax import SimpleCommand

OptionKind = Literal[
    "flag", "attached", "valued", "inline", "code", "stdin", "script", "tests"
]
# As much of a run as is quoted to say it could not be followed.
_SHOWN_CHARS = 200


class RunTargets(BaseModel):
    paths: list[str] = []
    # Runs whose file could not be told, as written: an unknown option, a path or
    # folder the shell works out, or a command that could not be read whole.
    unclear: list[str] = []


class RunFiles(BaseModel):
    """What the supervisor is given of the files a call runs, read before it does."""

    # Each file's text by path, None for one that is there but could not be read.
    texts: dict[str, str | None] = {}
    # ``RunTargets.unclear``.
    unclear: list[str] = []

    @property
    def unreadable(self) -> list[str]:
        return [path for path, text in self.texts.items() if text is None]


class _Options(BaseModel):
    flags: frozenset[str] = frozenset()
    # Take the next word as their value.
    valued: frozenset[str] = frozenset()
    # No file on disk runs: the code is in the command itself, or the option
    # prints a version or help and exits.
    inline: frozenset[str] = frozenset()
    # The first word after the options is shell code, which may run files.
    code: frozenset[str] = frozenset()
    # Read the code from stdin, so the words after the options are its arguments.
    stdin: frozenset[str] = frozenset()
    # Name the file that runs as their value (``php -f x.php``).
    script: frozenset[str] = frozenset()
    # Every file named after the options runs, as a test.
    tests: frozenset[str] = frozenset()
    # Words before the file that are not it (``tsx watch x.ts``).
    subcommands: frozenset[str] = frozenset()


def _opts(
    flags: str = "",
    valued: str = "",
    inline: str = "",
    code: str = "",
    stdin: str = "",
    script: str = "",
    tests: str = "",
    subcommands: str = "",
) -> _Options:
    return _Options(
        flags=frozenset(flags.split()),
        valued=frozenset(valued.split()),
        inline=frozenset(inline.split()),
        code=frozenset(code.split()),
        stdin=frozenset(stdin.split()),
        script=frozenset(script.split()),
        tests=frozenset(tests.split()),
        subcommands=frozenset(subcommands.split()),
    )


_SHELL = _opts(
    flags="-a -b -e -f -h -i -k -l -m -n -p -r -t -u -v -x -B -C -E -H -P -T "
    "--login --norc --noprofile --posix --restricted --verbose --noediting",
    valued="-o +o -O +O --rcfile --init-file",
    inline="--version --help",
    code="-c",
    stdin="-s",
)
_NODE = _opts(
    flags="--inspect --inspect-brk --no-warnings --no-deprecation --enable-source-maps "
    "--trace-warnings --trace-uncaught --throw-deprecation --preserve-symlinks "
    "--expose-gc --abort-on-uncaught-exception --watch --no-addons --check -c "
    "--test-only --test-force-exit --test-update-snapshots "
    "--experimental-test-coverage --experimental-test-module-mocks "
    "--experimental-strip-types --experimental-vm-modules "
    "--transpile-only -T --files --swc --esm --skip-project --no-cache",
    valued="-r --require --import --loader --experimental-loader --inspect-port "
    "--title --env-file --conditions -C --input-type --tsconfig -P --project -O "
    "--compiler-options --dir --cwd --test-name-pattern --test-skip-pattern "
    "--test-reporter --test-reporter-destination --test-concurrency "
    "--test-timeout --test-shard --disable-warning",
    inline="-e --eval -p --print -i --interactive -v --version -h --help",
    stdin="-",
    tests="--test",
)
_INTERPRETERS = {
    **dict.fromkeys(("bash", "sh", "zsh", "dash", "ksh"), _SHELL),
    "node": _NODE.model_copy(update={"subcommands": frozenset({"inspect"})}),
    "tsx": _NODE.model_copy(update={"subcommands": frozenset({"watch"})}),
    "ts-node": _NODE,
    "python": _opts(
        flags="-b -B -d -E -I -i -O -OO -P -q -s -S -u -v -x",
        valued="-W -X --check-hash-based-pycs",
        inline="-c -m -V -h --version --help",
        stdin="-",
    ),
    "ruby": _opts(
        flags="-a -c -d -l -n -p -s -v -w -W -y --verbose",
        valued="-r -I -C -E -F",
        inline="-e -h --version --help",
        stdin="-",
    ),
    "perl": _opts(
        flags="-a -c -i -l -n -p -s -t -T -u -U -v -w -W -X -0",
        valued="-I -M -m -D",
        inline="-e -E",
        stdin="-",
    ),
    "php": _opts(
        flags="-a -e -h -H -i -l -m -n -q -s -v",
        valued="-c -d -z",
        inline="-r -R -B -E",
        script="-f -F",
    ),
    # The file comes first, with no options.
    "source": _opts(),
    ".": _opts(),
}
# Words that run the rest of the command, with the options each takes.
_PREFIXES = {
    "sudo": _opts(
        flags="-E -H -n -S -b -i -s -P -k", valued="-u -g -C -D -h -p -r -t -U -T"
    ),
    "env": _opts(flags="-i -0 -v --ignore-environment", valued="-u --unset"),
    "nohup": _opts(),
    "time": _opts(flags="-p -v -a -q", valued="-o -f"),
    "exec": _opts(flags="-c -l", valued="-a"),
    # `command -v x` prints where x is and runs nothing.
    "command": _opts(flags="-p", inline="-v -V"),
    "nice": _opts(valued="-n --adjustment"),
    "stdbuf": _opts(valued="-i -o -e"),
    "setsid": _opts(flags="-f -w -c"),
    "timeout": _opts(
        flags="--preserve-status --foreground -v", valued="-s --signal -k --kill-after"
    ),
}
# Where the words above live, so `/usr/bin/env` is `env`.
_BIN = re.compile(r"^/(usr/)?bin/")
_PYTHON_NAME = re.compile(r"python(\d+(\.\d+)*)?")
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*(\[[^\]]*\])?\+?=")
# A pattern, or a folder by its slash: the runner looks for the tests, as it does
# when nothing is named.
_TEST_SEARCH = re.compile(r".*[*?\[{].*|.*/|\.{1,2}", re.DOTALL)
# What the shell fills in, so the word is not the name that runs.
_FILLED_IN = re.compile(r"[$`]")


class _Unclear(Exception):
    pass


class _Run(BaseModel):
    files: list[str] = []
    # Shell code given in the command, read for the files it runs in turn.
    code: str | None = None


def run_targets(command: str) -> RunTargets:
    """The absolute paths of the files ``command`` runs directly, and the runs it
    could not resolve."""
    found = _runs_in(command, E2B_WORKDIR)
    return RunTargets(
        paths=list(dict.fromkeys(found.paths)),
        unclear=list(dict.fromkeys(found.unclear)),
    )


def _runs_in(code: str, cwd: str | None) -> RunTargets:
    found = RunTargets()
    shell = read_commands(code, cwd)
    for placed in shell.commands:
        try:
            run = _run_of(placed.command)
            found.paths += [_resolved(placed.cwd, file) for file in run.files]
        except _Unclear:
            found.unclear.append(_shown(placed.command.text))
            continue
        if run.code is not None:
            inside = _runs_in(run.code, placed.cwd)
            found.paths += inside.paths
            found.unclear += inside.unclear
    if shell.unfinished:
        found.unclear.append(_shown(code))
    return found


def _resolved(cwd: str | None, file: str) -> str:
    path = resolve_path(cwd, file)
    if path is None:
        raise _Unclear(file)
    return path


def _shown(run: str) -> str:
    line = " ".join(run.replace("\\\n", " ").split())
    return line if len(line) <= _SHOWN_CHARS else line[:_SHOWN_CHARS] + "…"


def _run_of(command: SimpleCommand) -> _Run:
    """What a simple command runs; raises ``_Unclear`` when its options leave that
    uncertain."""
    words = _strip_prefixes(command.words)
    if not words:
        return _Run()
    program = posixpath.basename(words[0])
    key = "python" if _PYTHON_NAME.fullmatch(program) else program
    options = _INTERPRETERS.get(key)
    if options is None:
        # A program named by path is itself the file that runs. One the shell works
        # out (``$PY x.py``) could be anything.
        by_path = "/" in words[0] or _FILLED_IN.search(words[0])
        return _Run(files=words[:1] if by_path else [])
    return _interpreted(words[1:], options, command.stdin)


def _interpreted(args: list[str], options: _Options, stdin: list[str | None]) -> _Run:
    """What an interpreter runs: what it is given, else what feeds its stdin."""
    seen: set[OptionKind] = set()
    index = 0
    while index < len(args):
        word, following = args[index], args[index + 1 : index + 2]
        if word == "--":
            index += 1
            break
        if word in options.stdin:
            return _from_stdin(stdin)
        if word in options.subcommands or word == "-":
            index += 1
            continue
        if not word.startswith(("-", "+")):
            break
        kind = _option_kind(word, options)
        if kind == "inline":
            return _Run()
        if kind == "script":
            return _Run(files=following)
        if kind == "stdin":
            return _from_stdin(stdin)
        seen.add(kind)
        index += 2 if kind == "valued" else 1
    given = args[index:]
    if "code" in seen:
        return _Run(code=given[0] if given else None)
    if "tests" in seen:
        return _Run(
            files=[
                word
                for word in given
                if not word.startswith("-") and not _TEST_SEARCH.fullmatch(word)
            ]
        )
    return _Run(files=given[:1]) if given else _from_stdin(stdin)


def _from_stdin(stdin: list[str | None]) -> _Run:
    # Redirections apply left to right, so two feeding stdin leave it unclear.
    if len(stdin) > 1:
        raise _Unclear("<")
    return _Run(files=[file for file in stdin if file is not None])


def _strip_prefixes(words: list[str]) -> list[str]:
    while words:
        if _ASSIGNMENT.match(words[0]):
            words = words[1:]
            continue
        prefix = _BIN.sub("", words[0])
        options = _PREFIXES.get(prefix)
        if options is None:
            return words
        words = words[1:]
        while words and words[0].startswith("-") and words[0] != "--":
            kind = _option_kind(words[0], options)
            if kind == "inline":
                return []
            words = words[2:] if kind == "valued" else words[1:]
        if words[:1] == ["--"]:
            words = words[1:]
        if prefix == "timeout":
            words = words[1:]  # the duration
    return words


def _option_kind(word: str, options: _Options) -> OptionKind:
    """How an option treats what follows it; raises ``_Unclear`` when it is unknown."""
    name, attached = word.split("=", 1)[0], "=" in word
    if name in options.inline:
        return "inline"
    if name in options.code:
        return "code"
    if name in options.tests:
        return "tests"
    if name in options.stdin:
        return "stdin"
    if name in options.script:
        return "script"
    if name in options.valued:
        return "attached" if attached else "valued"
    if name in options.flags or (attached and word.startswith("--")):
        return "flag"
    if not word.startswith("--") and len(word) > 2:
        return _cluster_kind(word, options)
    raise _Unclear(word)


def _cluster_kind(word: str, options: _Options) -> OptionKind:
    """Combined short options (``-euo``) or one with its value attached (``-Wignore``)."""
    head = word[:2]
    if head in options.inline:
        return "inline"
    # A shell's `-o` takes the next word, whatever letters come with it.
    if head in options.valued and not options.code:
        return "attached"
    if head in options.script:
        raise _Unclear(word)
    kind: OptionKind = "flag"
    for index, letter in enumerate(word[1:], start=1):
        short = word[0] + letter
        if short in options.inline:
            return "inline"
        if short in options.stdin or short in options.code:
            # With `-c` and `-s`, some shells run what feeds stdin as well.
            if kind != "flag":
                raise _Unclear(word)
            kind = "code" if short in options.code else "stdin"
        elif short in options.valued or short in options.script:
            # One kind cannot carry both `-s` or `-c` and a value.
            if index != len(word) - 1 or kind in ("stdin", "code"):
                raise _Unclear(word)
            return "script" if short in options.script else "valued"
        elif short not in options.flags:
            raise _Unclear(word)
    return kind
