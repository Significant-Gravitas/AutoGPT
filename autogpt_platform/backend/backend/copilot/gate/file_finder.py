"""The files a shell command runs directly (``bash x.sh``, ``python3 -W ignore x.py``,
``source x``, ``./x``), so the supervisor judges a script by what it does rather
than by the line that starts it. A run whose file cannot be told for certain is
reported as unclear, never guessed.

A command that a program is given to run is read like any other: what follows ``xargs``,
each ``-exec`` of ``find``, and the code that ``eval`` or ``bash -c`` is given. For
``npm``, the file is the ``package.json`` whose scripts it runs. What a file runs in turn
is found by reading it on as the code it is (``run_files.py``), which holds no call.

Not found is one through ``make``, ``npx``, another package manager, a test runner's own
search, ``trap`` or a quoted subscript (``let 'a[$(./x.sh)]'``), or a wrapper not listed
here; one that a script runs in a way its text does not tell, or more than a few scripts
on; the scripts of the packages ``npm`` installs, or of a workspace's other packages; a
program run by its name alone (``deploy``); and code an interpreter or ``eval`` reads
from a pipe, a heredoc, a substitution or a redirect outside its command, or loads as a
module, by its name (``python3 -m x``), or for a variable (``BASH_ENV``, ``PS4``). Nor
is what an item that ``xargs`` or ``find`` puts into such code runs
(``xargs -I{} sh -c 'ls {}'``). Code for ``sh`` is read as bash reads it, so what only
``sh`` runs (``sh -c '((./x.sh))'``) is not found either. Nor is one that runs because
a value comes out empty (``env -u $X A ./x.sh``).
"""

import asyncio
import posixpath
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.copilot.context import E2B_WORKDIR

from .executed_files import FILLED_IN, Run, run_of
from .program_options import BY_NAME, Unclear, known_as
from .shell_commands import (
    CDS,
    Shell,
    ShellCommands,
    own,
    read_commands,
    resolve_path,
)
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
# What is known by its name, unless the command makes a function of it.
_BY_NAME = BY_NAME | CDS | {"exit"}
# Options of the shell that change where commands run, or which: these of ``shopt`` and
# of ``set``, and the variables a shell takes them from, or the file a name runs.
_SHOPTS = frozenset({"lastpipe", "expand_aliases", "cdable_vars", "extglob"})
_SET_OPTIONS = re.compile(r"physical|posix|keyword|history|-[A-Za-z]*[Pk][A-Za-z]*")
# The option with which a builtin runs a command it is given, or has a name run one.
_RUN_WITH = {"compgen": "C", "mapfile": "C", "readarray": "C", "hash": "p", "jobs": "x"}
_SWITCHES = frozenset({"alias", "fc", "set", "shopt", *_RUN_WITH})
# The next word is an option that `set` turns off.
_OFF = re.compile(r"\+[A-Za-z]*o[A-Za-z]*")
_OPTION_VARIABLES = re.compile(
    r"(BASHOPTS|SHELLOPTS|POSIXLY_CORRECT)=|BASH_CMDS(\[|\+?=)"
)
_SETS_PATH = re.compile(r"PATH(?:\[[^\]]*\])?\+?=(.*)", re.DOTALL)
# A variable that says where a path, a `cd` or a name leads.
_SETS_WHERE = re.compile(r"(HOME|CDPATH|PATH)\b")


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
    # None for a file whose text is not read on.
    follow: Follow | None = None


class RunTargets(BaseModel):
    targets: list[Target] = []
    # Runs whose file could not be told, as written: an unknown option, a path or
    # folder the shell works out, or a command that could not be read whole.
    unclear: list[str] = []
    # There are more than are looked for; ``targets`` has the first.
    too_many: bool = False

    @property
    def paths(self) -> list[str]:
        """Every place one of them may be."""
        places = [[*target.paths, *target.then] for target in self.targets]
        return list(dict.fromkeys(path for found in places for path in found))


def run_targets(command: str, shell: Shell | None = None) -> RunTargets:
    """The files ``command`` runs directly, and the runs it could not resolve. In the
    shell a chat's command starts in, or the ``shell`` that reads it."""
    finder = _Finder()
    finder.read(command, shell or Shell(folders=frozenset({E2B_WORKDIR})))
    return RunTargets(
        targets=finder.targets,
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
        self.targets: list[Target] = []
        self.places: set[str] = set()
        self.unclear: list[str] = []
        self.chars_left = _MAX_CHARS_READ
        # The files named so far, by the shell they were looked for in and how: a
        # command can run one script thousands of times.
        self.named: set[tuple[Shell, tuple[str, ...], str, bool, bool]] = set()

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
        for placed in found.commands:
            if self.too_many:
                break
            changes = {"folders": placed.folders, "on_path": on_path}
            here = found.shell.model_copy(update=changes)
            try:
                self._follow(placed.command, here)
            except Unclear:
                self.unclear.append(_shown(placed.command.text))
        if found.unfinished or _is_misread(found):
            self.unclear.append(_shown(code))
        return found

    def _follow(self, command: SimpleCommand, shell: Shell, depth: int = 0) -> None:
        """Names what a command runs, and reads the code and the commands it is given."""
        if depth > _MAX_GIVEN:
            raise Unclear(command.words[0])
        run = run_of(command)
        named = self._name(run, shell)
        if not (named or run.code is not None or run.commands or run.elsewhere):
            return
        started = _started_by(command.words, shell)
        if run.reads:
            follow = Follow(kind=run.reads, scripts=run.scripts, shell=started)
            for target in named:
                target.follow = follow
        found = self.read(run.code, started) if run.code is not None else None
        if run.in_this_shell and found is not None and _moves_its_shell(found):
            raise Unclear(command.words[0])
        for given in run.commands:
            self._follow(given, started, depth + 1)
        for given in run.elsewhere:
            nowhere = started.model_copy(update={"folders": None})
            self._follow(given, nowhere, depth + 1)

    def _name(self, run: Run, shell: Shell) -> list[Target]:
        """Names every place a run's files may be, until there are too many. Returns
        the files it had not named yet."""
        searched = shell.on_path if run.on_path else ()
        if searched is None:
            raise Unclear("PATH")
        named = (shell, tuple(run.files), run.on_path, run.path_first, run.above)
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
            if run.above:
                target.then = [place for path in target.paths for place in _above(path)]
                self.places.update(target.then)
            self.targets.append(target)
            if self.too_many:
                break
        else:
            self.named.add(named)
        return self.targets[first:]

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


def _moves_its_shell(found: ShellCommands) -> bool:
    """Whether it may leave the shell that runs it in another folder, or looking for a
    script elsewhere."""
    commands = [own(placed.command.words)[0] for placed in found.commands]
    return not found.shell.movers.isdisjoint(commands) or any(
        map(_SETS_WHERE.match, found.assigned)
    )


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
    if name not in _SWITCHES:
        return False
    if name == "set" and "--" in args:
        args = args[: args.index("--")]
    # `fc` runs an earlier command again, whatever it is given.
    if name == "fc" or any(map(FILLED_IN.search, args)):
        return True
    if name == "alias":  # `sh` takes it for what it stands for, as bash can.
        return any("=" in word for word in args)
    if letter := _RUN_WITH.get(name):
        return any(word.startswith("-") and letter in word for word in args)
    if name == "shopt":  # With `-o`, it takes the options of `set`.
        return any(w in _SHOPTS or _SET_OPTIONS.fullmatch(w) for w in args)
    options = zip(["", *args], args)
    return any(
        _SET_OPTIONS.fullmatch(w) and not _OFF.match(last) for last, w in options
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
