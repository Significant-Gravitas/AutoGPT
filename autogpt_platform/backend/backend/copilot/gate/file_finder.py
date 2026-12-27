"""The files a shell command runs directly (``bash x.sh``, ``python3 -W ignore x.py``,
``source x``, ``./x``), so the supervisor judges a script by what it does rather
than by the line that starts it. A run whose file cannot be told for certain is
reported as unclear, never guessed.

A command that a program is given to run is read like any other: what follows ``xargs``,
each ``-exec`` of ``find``, and the code that ``eval`` or ``bash -c`` is given. Two things
are shown where they can be told, and hold no call where they cannot: the ``package.json``
whose scripts ``npm`` runs, and the files that each file runs in turn (``run_files.py``).

Not found is one through ``make``, ``npx``, another package manager, a test runner's own
search, ``trap`` or a quoted subscript (``let 'a[$(./x.sh)]'``), or a wrapper not listed
here; one that a script runs in a way its text does not tell, or more than a few scripts
on; what ``npm`` runs in a folder the shell works out, of a workspace, of the packages
it installs or as its settings have it (``.npmrc``), and a shell it is told to run
scripts with; a program run by its name alone (``deploy``); and code an interpreter or
``eval`` reads from a pipe, a heredoc, a substitution or a redirect outside its command,
or loads as a module, by its name (``python3 -m x``), or for a variable (``BASH_ENV``,
``PS4``, ``NODE_OPTIONS``). Nor is what an item that ``xargs`` or ``find`` puts into
such code runs (``xargs -I{} sh -c 'ls {}'``), or what runs because the item is an
option and no file (``xargs -n1 node --check``). Code for ``sh`` is read as bash reads
it, so what only ``sh`` runs (``sh -c '((./x.sh))'``) is not found either. Nor is one
that runs because a word that the shell fills in comes out empty (``env -u $X A
./x.sh``), or as an option.
"""

import asyncio
import posixpath
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.copilot.context import E2B_WORKDIR

from .executed_files import Run, run_of
from .package_scripts import Package
from .program_options import Unclear
from .shell_commands import Shell, ShellCommands, read_commands, resolve_path
from .shell_switches import is_misread, moves_its_shell
from .shell_syntax import SimpleCommand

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
# As is a command given to a program that was given to one, past this many of them.
_MAX_GIVEN = 8
_SETS_PATH = re.compile(r"PATH(?:\[[^\]]*\])?\+?=(.*)", re.DOTALL)
_NPM_SETTING = re.compile(r"npm_config_", re.IGNORECASE)


class Follow(BaseModel):
    """How a file's text is read for the files it runs in turn."""

    model_config = ConfigDict(frozen=True)

    # It is code for a shell, a program that is such code if its first line says so, or
    # a ``package.json``, of which the scripts of these names run.
    kind: Literal["shell", "program", "package"]
    scripts: tuple[str, ...] = ()
    # The shell that reads it, or that starts the scripts.
    shell: Shell


class Target(BaseModel):
    """A file a command runs, by the places it may be in."""

    # Its absolute path from every folder the shell may be in.
    paths: list[str]
    # Where it is if it is missing from one of those: a shell given a script by its name
    # alone looks on PATH only then.
    then: list[str] = []
    # It is the first of all these that is there, and no other: npm takes the nearest
    # ``package.json``.
    nearest: bool = False
    # None for a file whose text is not read on.
    follow: Follow | None = None


class RunTargets(BaseModel):
    targets: list[Target] = []
    # Runs whose file could not be told, as written: an unknown option, a path or
    # folder the shell works out, or a command that could not be read whole.
    unclear: list[str] = []
    # There are more than are looked for; ``targets`` has the first.
    too_many: bool = False
    # The ``package.json`` whose scripts each ``npm`` command runs, where that can be told.
    # The supervisor is shown them if they can be read, and judges without them if not.
    packages: list[Target] = []


def run_targets(command: str, shell: Shell | None = None) -> RunTargets:
    """The files ``command`` runs directly, and the runs it could not resolve. In the
    shell a chat's command starts in, or the ``shell`` that reads it."""
    finder = _Finder()
    finder.read(command, shell or Shell(folders=frozenset({E2B_WORKDIR})))
    return RunTargets(
        targets=finder.targets,
        unclear=list(dict.fromkeys(finder.unclear)),
        too_many=finder.too_many,
        packages=finder.packages,
    )


def shortened(names: list[str]) -> list[str]:
    """As many of them as a card or a judge is shown, and how many more there are."""
    if (more := len(names) - _MAX_SHOWN) <= 0:
        return names
    return [*names[:_MAX_SHOWN], f"… and {more} more"]


async def run_targets_in_time(command: str, shell: Shell | None = None) -> RunTargets:
    """``run_targets`` off the event loop, and unclear should it ever take too long. Its
    thread then goes on, for as long as ``_MAX_CHARS_READ`` take to read."""
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(run_targets, command, shell), _MAX_SECONDS
        )
    except TimeoutError:
        return RunTargets(unclear=[_shown(command)])


class _Finder:
    """Finds the runs in a command, and in the code it gives to a shell."""

    def __init__(self) -> None:
        self.targets: list[Target] = []
        self.packages: list[Target] = []
        self.places: set[str] = set()
        # Where packages may be, which counts apart: they hold no call.
        self.package_places = 0
        self.unclear: list[str] = []
        self.chars_left = _MAX_CHARS_READ
        # The files named so far, by the shell they were looked for in and the one that
        # runs them, and how they are looked for and read on: a command can run one
        # script thousands of times. And the packages, by their folder and scripts.
        self.named: set[tuple[Shell, Shell, tuple[str, ...], str, bool, str]] = set()
        self.named_packages: set[tuple[Shell, Shell, str, tuple[str, ...]]] = set()

    @property
    def too_many(self) -> bool:
        return len(self.places) > _MAX_PATHS

    def read(self, code: str, shell: Shell) -> ShellCommands | None:
        """Finds what ``code`` runs, and returns its commands; None for more code than
        is read."""
        self.chars_left -= len(code)
        if self.chars_left < 0:
            self.unclear.append(_shown(code))
            return None
        found = read_commands(code, shell)
        on_path = _on_path(found.assigned, found.shell)
        npm_set = shell.npm_set or any(map(_NPM_SETTING.match, found.assigned))
        for placed in found.commands:
            changes = {
                "folders": placed.folders,
                "on_path": on_path,
                "npm_set": npm_set,
            }
            here = found.shell.model_copy(update=changes)
            try:
                self._follow(placed.command, here)
            except Unclear:
                self.unclear.append(_shown(placed.command.text))
        if found.unfinished or is_misread(found):
            self.unclear.append(_shown(code))
        return found

    def _follow(
        self, command: SimpleCommand, shell: Shell, sudo: bool = False, depth: int = 0
    ) -> None:
        """Names what a command runs, and reads the code and the commands it is given.
        With ``sudo``, it is given by a command that runs as root."""
        if self.too_many:
            return
        if depth > _MAX_GIVEN:
            raise Unclear(command.words[0])
        run = run_of(command)
        if any(map(_NPM_SETTING.match, command.words)):
            # For all that it starts, an `npm` that `xargs` runs too.
            shell = shell.model_copy(update={"npm_set": True})
        # Its own words are this shell's, but in a shell it starts as root, `~` is root's.
        sudo = sudo or "sudo" in map(posixpath.basename, command.words)
        started = shell.model_copy(update={"new_home": True}) if sudo else shell
        named = self._name(run, shell, started)
        if run.package and not shell.npm_set:
            self._name_package(run.package, shell, started)
        if run.reads:
            follow = Follow(kind=run.reads, shell=started)
            for target in named:
                target.follow = follow
        found = self.read(run.code, started) if run.code is not None else None
        if run.in_this_shell and found is not None and moves_its_shell(found):
            raise Unclear(command.words[0])
        for given in run.commands:
            self._follow(given, shell, sudo, depth + 1)
        for given in run.elsewhere:
            nowhere = shell.model_copy(update={"folders": None})
            self._follow(given, nowhere, sudo, depth + 1)

    def _name(self, run: Run, shell: Shell, started: Shell) -> list[Target]:
        """Names every place a run's files may be, until there are too many. Returns
        the files it had not named yet for a shell that is as ``started``."""
        searched = shell.on_path if run.on_path else ()
        if searched is None:
            raise Unclear("PATH")
        files = tuple(run.files)
        named = (shell, started, files, run.on_path, run.path_first, run.reads)
        if named in self.named:
            return []
        first = len(self.targets)
        # A quoted `~` can still be the home folder: to `exec`, and to `bash --rcfile`.
        homes = [file[2:] for file in run.files if file.startswith("./~/")]
        for file in [*run.files, *homes]:
            target = Target(paths=self._places(file, shell))
            if file == run.on_path:
                found = [self._places(f"{folder}/{file}", shell) for folder in searched]
                on_path = [path for places in found for path in places]
                # `source` takes the one on PATH, so that is never left unread.
                target = (
                    Target(paths=target.paths + on_path)
                    if run.path_first
                    else Target(paths=target.paths, then=on_path)
                )
            self.targets.append(target)
            if self.too_many:
                break
        else:
            self.named.add(named)
        return self.targets[first:]

    def _name_package(self, package: Package, shell: Shell, started: Shell) -> None:
        """Names the ``package.json`` whose scripts ``npm`` runs, in shells that are as
        ``started``: the one in its folder, or else the nearest above that."""
        folder = package.folder or ""
        file = posixpath.join(folder, "package.json")
        paths = resolve_path(shell.folders, file, shell.new_home)
        named = (shell, started, folder, package.scripts)
        if paths is None or named in self.named_packages:
            return
        self.named_packages.add(named)
        follow = Follow(kind="package", scripts=package.scripts, shell=started)
        for path in sorted(paths):
            self.package_places += 1 if package.folder else path.count("/")
            if self.package_places > _MAX_PATHS:
                return  # The rest are left out.
            above = [] if package.folder else _above(path)
            self.packages.append(
                Target(paths=[path], then=above, nearest=True, follow=follow)
            )

    def _places(self, file: str, shell: Shell) -> list[str]:
        paths = resolve_path(shell.folders, file, shell.new_home)
        if paths is None:
            raise Unclear(file)
        self.places |= paths
        return sorted(paths)


def _above(path: str) -> list[str]:
    """The file of that name in each folder above its own. By ``..``, as a folder that is
    a link has other folders above it than its name says."""
    folder, name = posixpath.split(path)
    levels = range(1, folder.strip("/").count("/") + 2) if folder.strip("/") else ()
    return [f"{folder}{'/..' * up}/{name}" for up in levels]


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


def _shown(run: str) -> str:
    line = " ".join(run.replace("\\\n", " ").split())
    return line if len(line) <= _SHOWN_CHARS else line[:_SHOWN_CHARS] + "…"
