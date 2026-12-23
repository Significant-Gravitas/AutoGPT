"""The files a shell command runs directly (``bash x.sh``, ``python3 -W ignore x.py``,
``source x``, ``./x``), so the supervisor judges a script by what it does rather
than by the line that starts it. A run whose file cannot be told for certain is
reported as unclear, never guessed.

Not found is one through ``make``, a test runner's own search, ``eval``, ``trap`` or a
quoted subscript (``let 'a[$(./x.sh)]'``), a wrapper not listed here or another script; a
program run by its name alone (``deploy``); and code an interpreter reads from a pipe, a
heredoc, a substitution or a redirect outside its command, or loads as a module, by its
name (``python3 -m x``), or for a variable (``BASH_ENV``, ``PS4``). Code for ``sh`` is
read as bash reads it, so what only ``sh`` runs (``sh -c '((./x.sh))'``) is not found
either. Nor is one that runs because a value comes out empty (``env -u $X A ./x.sh``).
"""

import asyncio
import posixpath
import re

from pydantic import BaseModel

from backend.copilot.context import E2B_WORKDIR

from .executed_files import FILLED_IN, Run, run_of
from .program_options import BY_NAME, Unclear, known_as
from .shell_commands import (
    CDS,
    Folders,
    Shell,
    ShellCommands,
    own,
    read_commands,
    resolve_path,
)

# As much of a run as is quoted to say it could not be followed, and as many of them.
_SHOWN_CHARS = 200
_MAX_SHOWN = 10
# Read in all: the command, and any code in it for a shell, which can hold more such
# code, read again at every level. The supervisor could not judge as much either.
_MAX_CHARS_READ = 64_000
# Far more than reading that much takes.
_MAX_SECONDS = 10.0
# A file is named wherever it may be, so most of these are not there.
_MAX_PATHS = 500
# With more folders on PATH, a script given by its name alone is unclear.
_MAX_ON_PATH = 32
# What is known by its name, unless the command makes a function of it.
_BY_NAME = BY_NAME | CDS | {"exit"}
# Options of the shell that change where commands run, or which: these of ``shopt`` and
# of ``set``, and the variables a shell takes them from, or the file a name runs.
_SHOPTS = frozenset({"lastpipe", "expand_aliases", "cdable_vars", "extglob"})
_SET_OPTIONS = re.compile(r"physical|posix|keyword|history|-[A-Za-z]*[Pk][A-Za-z]*")
# The option with which a builtin runs a command it is given, or has a name run one.
_RUN_WITH = {"compgen": "C", "mapfile": "C", "readarray": "C", "hash": "p", "jobs": "x"}
# The next word is an option that `set` turns off.
_OFF = re.compile(r"\+[A-Za-z]*o[A-Za-z]*")
_OPTION_VARIABLES = re.compile(
    r"(BASHOPTS|SHELLOPTS|POSIXLY_CORRECT)=|BASH_CMDS(\[|\+?=)"
)
_SETS_PATH = re.compile(r"PATH(?:\[[^\]]*\])?\+?=(.*)", re.DOTALL)


class RunTargets(BaseModel):
    paths: list[str] = []
    # Runs whose file could not be told, as written: an unknown option, a path or
    # folder the shell works out, or a command that could not be read whole.
    unclear: list[str] = []
    # There are more than are looked for; ``paths`` has the first.
    too_many: bool = False


def run_targets(command: str) -> RunTargets:
    """The absolute paths of the files ``command`` runs directly, and the runs it
    could not resolve."""
    finder = _Finder()
    finder.read(command, Shell(folders=frozenset({E2B_WORKDIR})))
    return RunTargets(
        paths=list(finder.paths),
        unclear=list(dict.fromkeys(finder.unclear)),
        too_many=finder.too_many,
    )


def shortened(names: list[str]) -> list[str]:
    """As many of them as a card or a judge is shown, and how many more there are."""
    if (more := len(names) - _MAX_SHOWN) <= 0:
        return names
    return [*names[:_MAX_SHOWN], f"… and {more} more"]


async def run_targets_in_time(command: str) -> RunTargets:
    """``run_targets`` off the event loop, and unclear should it ever take too long. Its
    thread then goes on, for as long as ``_MAX_CHARS_READ`` take to read."""
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(run_targets, command), _MAX_SECONDS
        )
    except TimeoutError:
        return RunTargets(unclear=[_shown(command)])


class _Finder:
    """Finds the runs in a command, and in the code it gives to a shell."""

    def __init__(self) -> None:
        self.paths: dict[str, None] = {}
        self.unclear: list[str] = []
        self.chars_left = _MAX_CHARS_READ
        # The files named so far, by where they were looked for: a command can run one
        # script thousands of times.
        self.named: set[tuple[Folders, tuple[str, ...], bool, tuple[str, ...]]] = set()

    @property
    def too_many(self) -> bool:
        return len(self.paths) > _MAX_PATHS

    def read(self, code: str, shell: Shell) -> None:
        self.chars_left -= len(code)
        if self.chars_left < 0:
            self.unclear.append(_shown(code))
            return
        found = read_commands(code, shell)
        on_path = _on_path(found.assigned, found.shell)
        for placed in found.commands:
            if self.too_many:
                return
            changes = {"folders": placed.folders, "on_path": on_path}
            here = found.shell.model_copy(update=changes)
            try:
                run = run_of(placed.command)
                self._name(run, here)
            except Unclear:
                self.unclear.append(_shown(placed.command.text))
                continue
            if run.code is not None:
                self.read(run.code, _started_by(placed.command.words, here))
        if found.unfinished or _is_misread(found):
            self.unclear.append(_shown(code))

    def _name(self, run: Run, shell: Shell) -> None:
        """Names every place a run's files may be, until there are too many."""
        searched = shell.on_path if run.on_path else ()
        if searched is None:
            raise Unclear("PATH")
        named = (shell.folders, searched, shell.new_home, tuple(run.files))
        if named in self.named:
            return
        # A quoted `~` can still be the home folder: to `exec`, and to `bash --rcfile`.
        homes = [file[2:] for file in run.files if file.startswith("./~/")]
        on_path = [f"{folder}/{run.on_path}" for folder in searched]
        for file in [*run.files, *homes, *on_path]:
            paths = resolve_path(shell.folders, file, shell.new_home)
            if paths is None:
                raise Unclear(file)
            self.paths |= dict.fromkeys(sorted(paths))
            if self.too_many:
                return
        self.named.add(named)


def _is_misread(found: ShellCommands) -> bool:
    """Whether what it runs may not be what was read: a function takes a name known here,
    any word may be an alias or run another file, or an option of the shell changes where
    commands run."""
    return (
        not _BY_NAME.isdisjoint(map(known_as, found.functions))
        or any(map(_OPTION_VARIABLES.match, found.assigned))
        or any(_switches(placed.command.words) for placed in found.commands)
    )


def _switches(words: list[str]) -> bool:
    """Whether it says what a name runs, or turns on such an option, or may."""
    name, *args = own(words)
    if name == "alias":  # `sh` takes it for what it stands for, as bash can.
        return any("=" in word for word in args)
    if name == "fc":  # It runs an earlier command again.
        return True
    if letter := _RUN_WITH.get(name):
        return any(word.startswith("-") and letter in word for word in args)
    if name == "shopt":  # With `-o`, it takes the options of `set`.
        off = any(word.startswith("-") and "u" in word for word in args)
        on = [w for w in args if w in _SHOPTS or _SET_OPTIONS.fullmatch(w)]
        return bool(on and not off) or any(map(FILLED_IN.search, args))
    if name != "set":
        return False
    options = args[: args.index("--")] if "--" in args else args
    return any(
        FILLED_IN.search(word) or _SET_OPTIONS.fullmatch(word) and not _OFF.match(last)
        for last, word in zip(["", *options], options)
    )


def _on_path(assigned: list[str], shell: Shell) -> tuple[str, ...] | None:
    """The folders on PATH, with those ``assigned`` puts there, wherever in a command
    that is. What ``eval`` and its like do is not followed."""
    if shell.on_path is None:
        return None
    values = [value[1] for word in assigned if (value := _SETS_PATH.fullmatch(word))]
    added = {folder for value in values for folder in value.split(":")}
    added -= {"", "$PATH", "${PATH}", *shell.on_path}
    folders = (*shell.on_path, *sorted(added))
    root = frozenset({"/"})
    known = len(folders) <= _MAX_ON_PATH and all(
        resolve_path(root, folder, shell.new_home) for folder in added
    )
    return folders if known else None


def _started_by(words: list[str], shell: Shell) -> Shell:
    """The shell that ``words`` start in ``shell``: under sudo, ``~`` is root's."""
    if "sudo" not in map(posixpath.basename, words):
        return shell
    return shell.model_copy(update={"new_home": True})


def _shown(run: str) -> str:
    line = " ".join(run.replace("\\\n", " ").split())
    return line if len(line) <= _SHOWN_CHARS else line[:_SHOWN_CHARS] + "…"
