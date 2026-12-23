"""The files a shell command runs directly (``bash x.sh``, ``python3 -W ignore x.py``,
``source x``, ``./x``), so the supervisor judges a script by what it does rather
than by the line that starts it. A run whose file cannot be told for certain is
reported as unclear, never guessed.

Not found is one through ``make``, a test runner's own search, ``eval`` or ``trap``, a
wrapper not listed here or another script; a program run by its name alone (``deploy``);
and code an interpreter reads from a pipe, a heredoc or a redirect outside its command,
or loads from a package or for a variable (``BASH_ENV``).
"""

import asyncio
import re

from pydantic import BaseModel

from backend.copilot.context import E2B_PATH, E2B_WORKDIR

from .executed_files import BY_NAME, Run, Unclear, assignments, known_as, run_of
from .shell_commands import (
    CDS,
    Folders,
    PlacedCommand,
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
# Where a shell looks for a script given by its name alone, besides its folder: the PATH
# a command starts with, and what stock login files and sudo add to it.
_ON_PATH = (
    *("~/.local/bin", "~/bin"),
    *E2B_PATH.split(":"),
    *("/usr/local/sbin", "/snap/bin"),
)
# With more than this on PATH, such a script is unclear.
_MAX_ON_PATH = 32
# A ``shopt`` that changes where commands run, or which.
_SHOPTS = frozenset({"lastpipe", "expand_aliases", "cdable_vars"})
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
    finder.read(command, frozenset({E2B_WORKDIR}))
    return RunTargets(
        paths=list(finder.paths),
        unclear=shortened(list(dict.fromkeys(finder.unclear))),
        too_many=finder.too_many,
    )


def shortened(names: list[str]) -> list[str]:
    """As many of them as a card shows, and how many more there are."""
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
        # What moves a shell, with the functions that one in the command may know.
        self.movers = CDS
        # The folders on PATH; None where they cannot be told.
        self.on_path: tuple[str, ...] | None = _ON_PATH
        # The files named so far, by the folders they were looked for in: a command can
        # run one script thousands of times.
        self.named: set[tuple[Folders, tuple[str, ...], tuple[str, ...]]] = set()

    @property
    def too_many(self) -> bool:
        return len(self.paths) > _MAX_PATHS

    def read(self, code: str, folders: Folders) -> None:
        self.chars_left -= len(code)
        if self.chars_left < 0:
            self.unclear.append(_shown(code))
            return
        shell = read_commands(code, folders, self.movers)
        self.movers |= shell.movers
        self._extend_path(shell.commands)
        for placed in shell.commands:
            if self.too_many:
                return
            try:
                run = run_of(placed.command)
                self._name(run, placed.folders)
            except Unclear:
                self.unclear.append(_shown(placed.command.text))
                continue
            if run.code is not None:
                self.read(run.code, placed.folders)
        words = (word for placed in shell.commands for word in placed.command.words)
        if (
            shell.unfinished
            or not BY_NAME.isdisjoint(map(known_as, shell.functions))
            or not _SHOPTS.isdisjoint(words)
        ):
            self.unclear.append(_shown(code))

    def _extend_path(self, commands: list[PlacedCommand]) -> None:
        """Adds the folders ``commands`` put on PATH, wherever in them that happens. What
        ``eval``, a sourced file or ``read`` puts there is not followed."""
        if self.on_path is None:
            return
        words = [w for placed in commands for w in assignments(placed.command.words)]
        values = [value[1] for word in words if (value := _SETS_PATH.fullmatch(word))]
        added = {folder for value in values for folder in value.split(":")}
        added -= {"", "$PATH", "${PATH}", *self.on_path}
        folders = (*self.on_path, *sorted(added))
        known = len(folders) <= _MAX_ON_PATH and all(
            resolve_path(frozenset({"/"}), folder) for folder in added
        )
        self.on_path = folders if known else None

    def _name(self, run: Run, folders: Folders) -> None:
        """Names every place a run's files may be, until there are too many."""
        searched = self.on_path if run.on_path else ()
        if searched is None:
            raise Unclear("PATH")
        named = (folders, searched, tuple(run.files))
        if named in self.named:
            return
        for file in [*run.files, *(f"{folder}/{run.files[0]}" for folder in searched)]:
            paths = resolve_path(folders, file)
            if paths is None:
                raise Unclear(file)
            self.paths |= dict.fromkeys(sorted(paths))
            if self.too_many:
                return
        self.named.add(named)


def _shown(run: str) -> str:
    line = " ".join(run.replace("\\\n", " ").split())
    return line if len(line) <= _SHOWN_CHARS else line[:_SHOWN_CHARS] + "…"
