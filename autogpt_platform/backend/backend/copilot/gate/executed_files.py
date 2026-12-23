"""The files a shell command runs directly (``bash x.sh``, ``python3 -W ignore x.py``,
``source x``, ``./x``), so the supervisor judges a script by what it does rather
than by the line that starts it. A run whose file cannot be told for certain is
reported as unclear, never guessed. One through ``make``, a test runner's own
search, ``eval`` or ``trap``, a wrapper not listed here or another script is not found,
nor is code an interpreter reads from a pipe, a heredoc or a redirect outside its
command, or loads from a package.
"""

import asyncio
import posixpath
import re
from typing import Literal

from pydantic import BaseModel

from backend.copilot.context import E2B_WORKDIR

from .shell_commands import Folders, read_commands, resolve_path
from .shell_syntax import SimpleCommand

OptionKind = Literal[
    "flag",
    "attached",
    "valued",
    "module",
    "inline",
    "code",
    "stdin",
    "script",
    "tests",
]
# As much of a run as is quoted to say it could not be followed, and as many of them.
_SHOWN_CHARS = 200
_MAX_UNCLEAR = 10
# Read in all: the command, and any code in it for a shell, which can hold more such
# code, read again at every level. The supervisor could not judge as much either.
_MAX_CHARS_READ = 64_000
# Far more than reading that much takes.
_MAX_SECONDS = 10.0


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
    # So do these, and run it first where it is a file (``node -r ./x.js``).
    module: frozenset[str] = frozenset()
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
    # What the file's name may be given without (``node app`` runs app.js).
    endings: tuple[str, ...] = ()


def _opts(
    flags: str = "",
    valued: str = "",
    module: str = "",
    inline: str = "",
    code: str = "",
    stdin: str = "",
    script: str = "",
    tests: str = "",
    subcommands: str = "",
    endings: str = "",
) -> _Options:
    return _Options(
        flags=frozenset(flags.split()),
        valued=frozenset(valued.split()),
        module=frozenset(module.split()),
        inline=frozenset(inline.split()),
        code=frozenset(code.split()),
        stdin=frozenset(stdin.split()),
        script=frozenset(script.split()),
        tests=frozenset(tests.split()),
        subcommands=frozenset(subcommands.split()),
        endings=tuple(endings.split()),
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
    valued="--inspect-port --title --env-file --conditions -C --input-type --tsconfig "
    "-P --project -O --compiler-options --dir --cwd --test-name-pattern "
    "--test-skip-pattern --test-reporter-destination --test-concurrency "
    "--test-timeout --test-shard --disable-warning",
    module="-r --require --import --loader --experimental-loader --test-reporter "
    "--test-global-setup",
    inline="-e --eval -p --print -i --interactive -v --version -h --help",
    stdin="-",
    tests="--test",
    endings=".js",
)
_TS_NODE = _NODE.model_copy(update={"endings": (".ts", ".tsx", ".js")})
_INTERPRETERS = {
    **dict.fromkeys(("bash", "sh", "zsh", "dash", "ksh"), _SHELL),
    "node": _NODE.model_copy(update={"subcommands": frozenset({"inspect"})}),
    "tsx": _TS_NODE.model_copy(update={"subcommands": frozenset({"watch"})}),
    "ts-node": _TS_NODE,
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
    "builtin": _opts(),
    # `command -v x` prints where x is and runs nothing.
    "command": _opts(flags="-p", inline="-v -V"),
    "nice": _opts(valued="-n --adjustment"),
    "stdbuf": _opts(valued="-i -o -e"),
    "setsid": _opts(flags="-f -w -c"),
    "timeout": _opts(
        flags="--preserve-status --foreground -v", valued="-s --signal -k --kill-after"
    ),
}
# What is known here by its name, unless the command makes a function of it.
_BY_NAME = frozenset({*_INTERPRETERS, *_PREFIXES, "cd", "pushd", "popd", "exit"})
# Where the words above live, so `/usr/bin/env` is `env`.
_BIN = re.compile(r"^/(usr/)?bin/")
_PYTHON_NAME = re.compile(r"python(\d+(\.\d+)*)?")
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*(\[[^\]]*\])?\+?=")
# A pattern, or a folder by its slash: the runner looks for the tests, as it does
# when nothing is named.
_TEST_SEARCH = re.compile(r".*[*?\[{].*|.*/|\.{1,2}", re.DOTALL)
# What the shell fills in, so the word is not the name that runs.
_FILLED_IN = re.compile(r"[$`]")
# A module by its path; any other name is a package's, or built in.
_MODULE_PATH = re.compile(r"[./~$`]|file:")


class _Unclear(Exception):
    pass


class _Run(BaseModel):
    files: list[str] = []
    # Shell code given in the command, read for the files it runs in turn.
    code: str | None = None


def run_targets(command: str) -> RunTargets:
    """The absolute paths of the files ``command`` runs directly, and the runs it
    could not resolve."""
    finder = _Finder()
    finder.read(command, frozenset({E2B_WORKDIR}))
    unclear = list(dict.fromkeys(finder.unclear))
    if (more := len(unclear) - _MAX_UNCLEAR) > 0:
        unclear[_MAX_UNCLEAR:] = [f"… and {more} more"]
    return RunTargets(paths=list(dict.fromkeys(finder.paths)), unclear=unclear)


async def run_targets_in_time(command: str) -> RunTargets:
    """``run_targets`` off the event loop, and unclear should it ever take too long."""
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(run_targets, command), _MAX_SECONDS
        )
    except TimeoutError:
        return RunTargets(unclear=[_shown(command)])


class _Finder:
    """Finds the runs in a command, and in the code it gives to a shell."""

    def __init__(self) -> None:
        self.paths: list[str] = []
        self.unclear: list[str] = []
        self.chars_left = _MAX_CHARS_READ

    def read(self, code: str, folders: Folders) -> None:
        self.chars_left -= len(code)
        if self.chars_left < 0:
            self.unclear.append(_shown(code))
            return
        shell = read_commands(code, folders)
        for placed in shell.commands:
            try:
                run = _run_of(placed.command)
                for file in run.files:
                    self.paths += _resolved(placed.folders, file)
            except _Unclear:
                self.unclear.append(_shown(placed.command.text))
                continue
            if run.code is not None:
                self.read(run.code, placed.folders)
        if shell.unfinished or not _BY_NAME.isdisjoint(map(_known_as, shell.functions)):
            self.unclear.append(_shown(code))


def _resolved(folders: Folders, file: str) -> list[str]:
    paths = resolve_path(folders, file)
    if paths is None:
        raise _Unclear(file)
    return sorted(paths)


def _shown(run: str) -> str:
    line = " ".join(run.replace("\\\n", " ").split())
    return line if len(line) <= _SHOWN_CHARS else line[:_SHOWN_CHARS] + "…"


def _run_of(command: SimpleCommand) -> _Run:
    """What a simple command runs; raises ``_Unclear`` when its options leave that
    uncertain."""
    words = _strip_prefixes(command.words)
    if not words:
        return _Run()
    options = _INTERPRETERS.get(_known_as(posixpath.basename(words[0])))
    if options is None:
        # A program named by path is itself the file that runs. One the shell works
        # out (``$PY x.py``) could be anything.
        by_path = "/" in words[0] or _FILLED_IN.search(words[0])
        return _Run(files=words[:1] if by_path else [])
    return _interpreted(words[1:], options, command.stdin)


def _known_as(program: str) -> str:
    return "python" if _PYTHON_NAME.fullmatch(program) else program


def _interpreted(args: list[str], options: _Options, stdin: list[str | None]) -> _Run:
    """What an interpreter runs: what its options load, then what it is given, else
    what feeds its stdin."""
    seen: set[OptionKind] = set()
    files: list[str] = []
    index = 0
    while index < len(args):
        word = args[index]
        if word == "--" or (word == "-" and options.code):
            index += 1
            break
        if word in options.subcommands or (word == "-" and not options.stdin):
            index += 1
            continue
        if not word.startswith(("-", "+")):
            break
        kind = _option_kind(word, options)
        seen.add(kind)
        # What follows these is no option, unless it follows a shell's `-s`.
        if kind in ("inline", "script") or (kind == "stdin" and not options.code):
            break
        if kind == "module":
            files += _module(word, args[index + 1 : index + 2], options)
        apart = kind == "valued" or (kind == "module" and "=" not in word)
        index += 2 if apart else 1
    given = args[index:]
    if "inline" in seen:
        return _Run(files=files)
    if {"code", "stdin"} <= seen:
        raise _Unclear("-s")
    if "code" in seen:
        return _Run(code=given[0] if given else None)
    if "script" in seen:
        files += given[1:2]
    elif "tests" in seen:
        named = [word for word in given if not word.startswith("-")]
        files += [word for word in named if not _TEST_SEARCH.fullmatch(word)]
    elif "stdin" in seen or not given:
        files += _feeding(stdin)
    else:
        files += _spelled_out(given[0], options)
    return _Run(files=files)


def _module(option: str, following: list[str], options: _Options) -> list[str]:
    """The file a module option names, with ``=`` or as the word after it, if any."""
    _, attached, value = option.partition("=")
    name = value if attached else "".join(following)
    if name.startswith("file:"):
        raise _Unclear(name)
    return _spelled_out(name, options) if _MODULE_PATH.match(name) else []


def _spelled_out(file: str, options: _Options) -> list[str]:
    """``file``, and what it can stand for: one that is not there is dropped."""
    if posixpath.splitext(file)[1]:
        return [file]
    return [file, *(file + ending for ending in options.endings)]


def _feeding(stdin: list[str | None]) -> list[str]:
    # Redirections apply left to right, so two feeding stdin leave it unclear.
    if len(stdin) > 1:
        raise _Unclear("<")
    return [file for file in stdin if file is not None]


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
    if name in options.module:
        return "module"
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
