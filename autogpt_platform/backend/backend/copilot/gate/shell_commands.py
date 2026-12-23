"""The simple commands in a shell command, each with every folder it may run in.

A ``cd`` is taken to work, and counts as failing only where the command says what to do
then: behind ``||``, or in an ``else``. Any other command may fail. So after
``make && cd x;`` the shell may be in either folder, and in ``cd x || y``, y runs in the
one before.

The folder is unknown:

- in a loop with a ``cd``, up to one to a full path, and after that loop;
- in a function's body, which runs wherever it is called, and after a call to a
  function with a ``cd``;
- after a ``cd`` to a path the command does not spell out.

What ``eval``, a sourced file, ``CDPATH`` or a new ``HOME`` does to it is not followed,
nor is a ``cd`` that fails with nothing said about it.
"""

import posixpath
import re

from pydantic import BaseModel

from backend.copilot.context import E2B_WORKDIR

from .shell_syntax import Mark, SimpleCommand, Step, read_syntax

# Any one of these; None where that cannot be told.
Folders = frozenset[str] | None

_NOWHERE: Folders = frozenset()
# In more than this, the folder is unknown: a script is read in every one of them.
_MAX_FOLDERS = 8
# Linux opens no longer path.
_MAX_PATH_CHARS = 4_096
_HOME = re.compile(r"^(\$HOME|\$\{HOME\}|~)(?=/|$)")
# A pattern, a brace expansion, a descriptor, or what the shell fills in.
_NOT_LITERAL = re.compile(r"[$`*?\[{<>]|^/(dev/(stdin|fd/)|proc/)")
_OPENERS = frozenset({"subshell", "group", "loop", "branches", "function"})
_CDS = frozenset({"cd", "pushd", "popd"})
# What a command can come after and still run in the shell itself.
_IN_THIS_SHELL = re.compile(r"time|-p|--|builtin|command|[A-Za-z_]\w*\+?=.*", re.DOTALL)


class PlacedCommand(BaseModel):
    command: SimpleCommand
    folders: Folders


class ShellCommands(BaseModel):
    commands: list[PlacedCommand] = []
    # The functions it defines.
    functions: set[str]
    # The rest could not be read.
    unfinished: bool


def read_commands(text: str, folders: Folders) -> ShellCommands:
    """The simple commands in ``text``, for a shell that starts in one of ``folders``."""
    syntax = read_syntax(text)
    functions = {step.name for step in syntax.steps if step.mark == "function"}
    shell = ShellCommands(functions=functions, unfinished=syntax.unfinished)
    movers = _Movers.among(syntax.steps)
    blocks = [_Block("group", folders)]
    for index, step in enumerate(syntax.steps):
        block = blocks[-1]
        if step.command is not None:
            shell.commands.append(
                PlacedCommand(command=step.command, folders=block.here)
            )
            block.follow(step.command.words, movers.names)
        elif step.mark in _OPENERS:
            unknown = step.mark == "function" or index in movers.loops
            blocks.append(_Block(step.mark, None if unknown else block.here))
        elif step.mark == "end":
            blocks.pop()
            blocks[-1].last = block.outcome(blocks[-1].here)
        else:
            block.next_part(step.mark)
    return shell


def resolve_path(folders: Folders, word: str) -> Folders:
    """What ``word`` names from each folder; None where that is no literal path to the
    shell, or none it can open. A ``..`` stays, as it may follow a symlink."""
    word = _HOME.sub(E2B_WORKDIR, word)
    if _NOT_LITERAL.search(word) or word.startswith(("~", "-")):
        return None
    if word.startswith("/"):
        folders = frozenset({"/"})
    if folders is None:
        return None
    paths = [posixpath.join(folder, word) for folder in folders]
    if any(len(path) > _MAX_PATH_CHARS for path in paths):
        return None
    return frozenset(
        path if ".." in path.split("/") else posixpath.normpath(path) for path in paths
    )


class _Movers(BaseModel):
    """What moves the shell it runs in to another folder."""

    # Commands: a function with such a body moves whoever calls it.
    names: set[str]
    # Loops, by the step that opens each.
    loops: set[int]

    @classmethod
    def among(cls, steps: list[Step]) -> "_Movers":
        calls = _calls(steps)
        callers: dict[str, set[str]] = {}
        for block, called in calls.items():
            if steps[block].mark == "function":
                for name in called:
                    callers.setdefault(name, set()).add(steps[block].name)
        names, new = set(_CDS), list(_CDS)
        while new:
            through = callers.get(new.pop(), set()) - names
            names |= through
            new += through
        loops = {
            block
            for block, called in calls.items()
            if steps[block].mark == "loop" and called & names
        }
        return cls(names=names, loops=loops)


def _calls(steps: list[Step]) -> dict[int, set[str]]:
    """What each block runs in its own shell, blocks inside it included."""
    calls: dict[int, set[str]] = {}
    opened: list[int] = []
    for index, step in enumerate(steps):
        if step.mark in _OPENERS:
            opened.append(index)
            calls[index] = set()
        elif step.command is not None and opened:
            calls[opened[-1]].add(_own(step.command.words)[0])
        elif step.mark == "end":
            block = opened.pop()
            if opened and steps[block].mark not in ("subshell", "function"):
                calls[opened[-1]] |= calls[block]
    return calls


def _own(words: list[str]) -> list[str]:
    """``words`` without what may come before a ``cd``, as in ``X=1 cd x``."""
    for index, word in enumerate(words):
        if not _IN_THIS_SHELL.fullmatch(word):
            return words[index:]
    return words[-1:]


class _After(BaseModel):
    """Where a command, or a list of them, may leave the shell."""

    worked: Folders
    failed: Folders
    # Where a `cd` that does not work leaves it.
    stuck: Folders = _NOWHERE

    @classmethod
    def staying(cls, here: Folders) -> "_After":
        return cls(worked=here, failed=here)

    @property
    def either(self) -> Folders:
        if self.worked == _NOWHERE:
            # It exits where all of it works, so what follows runs where a part did not.
            return self.not_worked
        return _any_of(self.worked, self.failed)

    @property
    def not_worked(self) -> Folders:
        return _any_of(self.failed, self.stuck)

    @property
    def turned_round(self) -> "_After":
        return _After(worked=self.not_worked, failed=self.worked)


def _any_of(*places: Folders) -> Folders:
    known = [place for place in places if place is not None]
    folders = frozenset[str]().union(*known)
    if len(known) < len(places) or len(folders) > _MAX_FOLDERS:
        return None
    return folders


class _Block:
    """Where the shell may be as a block of commands goes on."""

    def __init__(self, mark: Mark, here: Folders) -> None:
        self.mark = mark
        # Where what comes next runs, and where the `&&`/`||` list it is in began.
        self.here = here
        self.list_from = here
        # Where the next branch, or turn of a loop, starts, and where branches ended.
        self.next_from = here
        self.ended: Folders = _NOWHERE
        # After what was read since the last mark, if anything was; after what came
        # before that, and the `&&` or `||` between the two.
        self.last: _After | None = None
        self.before = _After.staying(here)
        self.joined_by: Mark | None = None
        self.piped = False
        self.inverted = False

    def follow(self, words: list[str], movers: set[str]) -> None:
        name, *args = _own(words)
        if name == "cd":
            there = resolve_path(self.here, args[0] if args else "~")
            # Its `..` is the folder before by name, symlink or not.
            if there is not None:
                there = frozenset(posixpath.normpath(path) for path in there)
            self.last = _After(worked=there, failed=_NOWHERE, stuck=self.here)
        elif name == "exit":
            self.last = _After.staying(_NOWHERE)
        else:
            self.last = _After.staying(None if name in movers else self.here)

    def next_part(self, mark: Mark) -> None:
        """What follows ``mark``, which joins it to what came before."""
        if mark == "|":
            self.last, self.piped = None, True
            return
        if mark == "!":
            self.inverted = not self.inverted
            return
        if mark == "check":
            # The redirect of a block leaves the shell where that did.
            self.last = self.last or _After.staying(self.here)
            return
        done = self._done()
        if mark == "&&":
            here = done.worked
        elif mark == "||":
            here = done.not_worked
        elif mark == "&":
            # The whole list ran in a shell of its own.
            here = self.list_from
        elif mark == "then":
            here, self.next_from = done.worked, done.not_worked
        elif mark in ("else", ";;", ";&"):
            here = self._next_branch(mark, done.either)
        else:
            here = done.either
        # Nothing runs past an `exit`. If it does after all, it is where the list began.
        here = self.list_from if here == _NOWHERE else here
        self.before = done if mark in ("&&", "||", ";") else _After.staying(here)
        self.joined_by = mark if mark in ("&&", "||") else None
        self.list_from = self.list_from if self.joined_by else here
        self.here, self.last = here, None
        self.piped = self.inverted = False

    def outcome(self, outside: Folders) -> _After:
        """After the whole block, for the shell that came to it in ``outside``."""
        done = self._done()
        if self.mark == "group":
            return done
        if self.mark == "branches":
            return _After.staying(_any_of(self.ended, done.either, self.next_from))
        return _After.staying(self.next_from if self.mark == "loop" else outside)

    def _next_branch(self, mark: Mark, end: Folders) -> Folders:
        self.ended = _any_of(self.ended, end)
        start = self.next_from
        if mark == "else":
            self.next_from = _NOWHERE
        return _any_of(start, end) if mark == ";&" else start

    def _done(self) -> _After:
        """After the list being read, or the one before when nothing was read since."""
        before, last = self.before, self.last
        if self.piped:
            # Each part of a pipeline runs in a shell of its own.
            last = _After.staying(self.here)
        if last is None:
            return before
        if self.inverted:
            last = last.turned_round
        if self.joined_by == "&&":
            return _After(
                worked=last.worked,
                failed=_any_of(before.failed, last.failed),
                stuck=_any_of(before.stuck, last.stuck),
            )
        if self.joined_by == "||":
            worked = _any_of(before.worked, last.worked)
            return _After(worked=worked, failed=last.failed, stuck=last.stuck)
        return last
