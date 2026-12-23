"""The simple commands in a shell command, each with the folder it runs in.

A ``cd`` is taken to work, and so is what leads to it in an ``&&`` chain: what follows
``mkdir x && cd x`` runs in x. The folder is unknown where a ``cd`` may not have run, or
may have run more than once:

- after one behind ``||``, in a branch or in a loop;
- in the branches after a condition with one;
- in a loop with one, up to a ``cd`` to a full path;
- in a function's body, which runs wherever it is called, and after a call to a
  function with one.

What ``eval``, a sourced file, ``CDPATH`` or a new ``HOME`` does to it is not followed.
"""

import posixpath
import re

from pydantic import BaseModel

from backend.copilot.context import E2B_WORKDIR

from .shell_syntax import Mark, SimpleCommand, Step, read_syntax

_HOME = re.compile(r"^(\$HOME|\$\{HOME\}|~)(?=/|$)")
# A pattern, a brace expansion, a descriptor, or what the shell fills in.
_NOT_LITERAL = re.compile(r"[$`*?\[{<>]|^/(dev/(stdin|fd/)|proc/)")
_OPENERS = frozenset({"subshell", "group", "loop", "branches", "function"})
_CDS = frozenset({"cd", "pushd", "popd"})
# What a command can come after and still run in the shell itself.
_IN_THIS_SHELL = re.compile(r"time|-p|builtin|command|[A-Za-z_]\w*\+?=.*", re.DOTALL)


class PlacedCommand(BaseModel):
    command: SimpleCommand
    # None where the folder cannot be told.
    cwd: str | None


class ShellCommands(BaseModel):
    commands: list[PlacedCommand] = []
    # The rest could not be read: a quote, bracket or block was left open.
    unfinished: bool


def read_commands(text: str, cwd: str | None) -> ShellCommands:
    """The simple commands in ``text``, for a shell that starts in ``cwd``."""
    syntax = read_syntax(text)
    shell = ShellCommands(unfinished=syntax.unfinished)
    movers = _Movers.among(syntax.steps)
    blocks = [_Block.starting("group", cwd)]
    for index, step in enumerate(syntax.steps):
        block = blocks[-1]
        if step.command is not None:
            shell.commands.append(PlacedCommand(command=step.command, cwd=block.cwd))
            block.follow(step.command.words, movers.names)
        elif step.mark in _OPENERS:
            moves = index in movers.blocks
            unknown = step.mark == "function" or (step.mark == "loop" and moves)
            start = None if unknown else block.cwd
            blocks.append(_Block.starting(step.mark, start, moves))
        elif step.mark == "end":
            over = blocks.pop()
            if over.moves and over.mark not in ("subshell", "function"):
                blocks[-1].go(over.left_in())
        else:
            block.next_part(step.mark)
    return shell


def resolve_path(cwd: str | None, word: str) -> str | None:
    """None where the shell would read the word differently than a literal path."""
    word = _HOME.sub(E2B_WORKDIR, word)
    if _NOT_LITERAL.search(word) or word.startswith(("~", "-")):
        return None
    if not word.startswith("/") and cwd is None:
        return None
    return posixpath.normpath(posixpath.join(cwd or "/", word))


class _Movers(BaseModel):
    """What moves the shell it runs in to another folder."""

    # Commands: a function with such a body moves whoever calls it.
    names: set[str]
    # Blocks, by the step that opens each.
    blocks: set[int]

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
        moving = {block for block, called in calls.items() if called & names}
        return cls(names=names, blocks=moving)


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


class _Block(BaseModel):
    """Where the shell is in a block of commands, and where it was when that began,
    when the ``&&``/``||`` list in it did, and when the pipeline in that did."""

    mark: Mark
    moves: bool
    cwd: str | None
    began_in: str | None
    list_began_in: str | None
    pipe_began_in: str | None
    piped: bool = False
    # What comes next follows `||`, so it may not run.
    may_skip: bool = False
    # A branch before this one ended in another folder than it began in.
    parted: bool = False

    @classmethod
    def starting(cls, mark: Mark, cwd: str | None, moves: bool = False) -> "_Block":
        return cls(
            mark=mark,
            moves=moves,
            cwd=cwd,
            began_in=cwd,
            list_began_in=cwd,
            pipe_began_in=cwd,
        )

    def follow(self, words: list[str], movers: set[str]) -> None:
        name, *args = _own(words)
        if name == "cd":
            self.go(resolve_path(self.cwd, args[0] if args else "~"))
        elif name in movers:
            self.go(None)

    def go(self, there: str | None) -> None:
        self.cwd = None if self.may_skip and there != self.cwd else there

    def next_part(self, mark: Mark) -> None:
        """What follows ``mark``, which joins it to what came before."""
        self._end_pipe_part(into_next=mark == "|")
        if mark == "|":
            return
        if mark == "&":
            # The whole list ran in a shell of its own.
            self.cwd = self.list_began_in
        elif mark == "then" and self.cwd != self.began_in:
            # The branches after this one start here, or where it did.
            self.began_in = None
        elif mark == "else":
            self._end_branch()
        if mark not in ("&&", "||"):
            self.list_began_in = self.cwd
        self.pipe_began_in = self.cwd
        self.may_skip = mark == "||"

    def left_in(self) -> str | None:
        """Where the block, now over, leaves the shell."""
        self._end_pipe_part(into_next=False)
        if self.mark == "branches":
            self._end_branch()
        return None if self.parted or self.mark == "loop" else self.cwd

    def _end_pipe_part(self, into_next: bool) -> None:
        # Each part of a pipeline runs in a shell of its own.
        if self.piped or into_next:
            self.cwd = self.pipe_began_in
        self.piped = into_next

    def _end_branch(self) -> None:
        self.parted = self.parted or self.cwd != self.began_in
        self.cwd = self.began_in
