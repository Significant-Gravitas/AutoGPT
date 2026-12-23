"""The simple commands in a shell command, each with the folder it runs in.

A ``cd`` is taken to run and to work, so what follows ``mkdir x && cd x`` runs in x.
The folder is unknown after one written not to run every time (behind ``||``, or in a
branch of an ``if`` or a ``case``), in a function's body, which runs wherever it is
called, and after a call to a function that has a ``cd`` in it.
"""

import posixpath
import re

from pydantic import BaseModel

from backend.copilot.context import E2B_WORKDIR

from .shell_syntax import Mark, SimpleCommand, read_syntax

_HOME = re.compile(r"^(\$HOME|\$\{HOME\}|~)(?=/|$)")
_HERE = re.compile(r"^(\$PWD|\$\{PWD\}|\$\(pwd\))(?=/|$)")
# A pattern, a brace expansion, or something else the shell fills in.
_NOT_LITERAL = re.compile(r"[$`*?\[{]|[<>]\(")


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
    blocks = [_block(cwd)]
    # What moves the shell to a folder it does not name.
    movers = {"pushd", "popd"}
    for step in syntax.steps:
        block = blocks[-1]
        if step.command is not None:
            shell.commands.append(PlacedCommand(command=step.command, cwd=block.cwd))
            block.follow(step.command.words, movers)
        elif step.mark in ("(", "{", "if"):
            blocks.append(_block(block.cwd))
        elif step.mark == "function":
            blocks.append(_block(None, step.name))
        elif step.mark in (")", "}", "fi"):
            closed = blocks.pop()
            closed.close(step.mark, blocks[-1])
            if closed.function and closed.moved:
                movers.add(closed.function)
        else:
            block.next_part(step.mark)
    return shell


def resolve_path(cwd: str | None, word: str) -> str | None:
    """None where the shell would read the word differently than a literal path."""
    word = _HOME.sub(E2B_WORKDIR, word)
    if cwd is not None:
        word = _HERE.sub(lambda _: cwd, word)
    if _NOT_LITERAL.search(word) or word.startswith(("~", "-")):
        return None
    if not word.startswith("/") and cwd is None:
        return None
    return posixpath.normpath(posixpath.join(cwd or "/", word))


class _Block(BaseModel):
    """Where the shell is in a run of commands, and where it was when the run began,
    when the ``&&``/``||`` list in it did, and when the pipeline in that did."""

    cwd: str | None
    began_in: str | None
    list_began_in: str | None
    pipe_began_in: str | None
    # The function it is the body of.
    function: str = ""
    piped: bool = False
    # What comes next follows `||`, so it may not run.
    may_skip: bool = False
    # Something in it went to a folder.
    moved: bool = False
    # A branch before this one ended in another folder than it began in.
    parted: bool = False

    def follow(self, words: list[str], movers: set[str]) -> None:
        if words[0] == "cd":
            self._go(resolve_path(self.cwd, words[1] if len(words) > 1 else "~"))
        elif words[0] in movers:
            self._go(None)

    def next_part(self, mark: Mark) -> None:
        """What follows ``mark``, which joins it to the command before."""
        self._end_pipe_part(into_next=mark == "|")
        if mark == "|":
            return
        if mark == "&":
            # The whole list ran in a shell of its own.
            self.cwd = self.list_began_in
        elif mark == "else":
            self._end_branch()
        if mark not in ("&&", "||"):
            self.list_began_in = self.cwd
        self.pipe_began_in = self.cwd
        self.may_skip = mark == "||"

    def close(self, mark: Mark, outer: "_Block") -> None:
        """Leaves ``outer`` where this block, closed by ``mark``, leaves the shell."""
        self._end_pipe_part(into_next=False)
        if mark == "fi":
            self._end_branch()
            self.cwd = None if self.parted else self.cwd
        if mark != ")" and self.moved:
            outer._go(self.cwd)

    def _go(self, there: str | None) -> None:
        self.cwd = None if self.may_skip and there != self.cwd else there
        self.moved = True

    def _end_pipe_part(self, into_next: bool) -> None:
        # Each part of a pipeline runs in a shell of its own.
        if self.piped or into_next:
            self.cwd = self.pipe_began_in
        self.piped = into_next

    def _end_branch(self) -> None:
        # The next branch starts where the first one did.
        self.parted = self.parted or self.cwd != self.began_in
        self.cwd = self.began_in


def _block(cwd: str | None, function: str = "") -> _Block:
    return _Block(
        cwd=cwd,
        began_in=cwd,
        list_began_in=cwd,
        pipe_began_in=cwd,
        function=function,
    )
