"""The simple commands in a shell command, each with every folder it may run in.

Any command may fail, a ``cd`` as well. So after ``cd x;`` the shell may be in x or in
the folder before, and in ``cd x || y``, y runs in the one before.

The folder is unknown:

- in a loop with a ``cd``, and after it;
- in a function's body, which runs wherever it is called, and after a call to a
  function with a ``cd``;
- after a ``cd`` to a path the command does not spell out, to a home folder it sets, or
  to one that a CDPATH it sets may have elsewhere.

There, only what follows ``cd /x &&`` is known again.

Not followed is what ``trap``, a sourced file, a ``declare -n`` or code that a
substitution prints for ``eval`` does to any of this, what sets a variable whose name the
shell works out (``export $X=1``), or what sets one in passing: ``${CDPATH:=/x}``,
``{HOME}>x``, ``[[ HOME=1 -eq 1 ]]``. Code that is written out for ``eval`` and does any of
it is unclear.
"""

import posixpath
import re

from pydantic import BaseModel, ConfigDict

from backend.copilot.context import E2B_PATH, E2B_WORKDIR

from .executed_files import ASSIGNMENT, assignments, set_in_sum
from .shell_syntax import HOME_FOLDER, Mark, SimpleCommand, Step, read_syntax

# Any one of these; None where that cannot be told.
Folders = frozenset[str] | None

_NOWHERE: Folders = frozenset()
# In more than this, the folder is unknown: a script is read in every one of them.
_MAX_FOLDERS = 16
# Linux opens no longer path.
_MAX_PATH_CHARS = 4_096
# A word that sets HOME, but to what it is, or CDPATH.
_NEW_HOME = re.compile(
    rf"HOME(\[[^\]]*\])?(\+=|=(?!(\$HOME|\$\{{HOME\}}|~|{E2B_WORKDIR})/?$))"
)
_CDPATH = re.compile(r"CDPATH(\[[^\]]*\])?\+?=")
# What a ``cd`` finds without looking through CDPATH. A quoted ``~``, which is ``./~``
# here, it does look for.
_NOT_IN_CDPATH = re.compile(r"/|~|\$HOME\b|\$\{HOME\}|\.\.?(/(?!~)|$)")
# A pattern, a brace expansion, or what the shell fills in.
_NOT_LITERAL = re.compile(r"[$`*?\[{<>]")
# What a process has open, by a path that says nothing of the file.
_DESCRIPTOR = re.compile(r"/{1,2}(dev/(stdin|fd)|proc)(/|$)")
_OWN_SHELL = frozenset({"subshell", "substitution", "function"})
_OPENERS = _OWN_SHELL | {"group", "loop", "branches"}
CDS = frozenset({"cd", "pushd", "popd"})
# Where a shell looks for a script given by its name alone, besides its folder: the PATH
# a command starts with, and what stock login files and sudo add to it.
_ON_PATH = (
    *(f"{E2B_WORKDIR}/.local/bin", f"{E2B_WORKDIR}/bin"),
    *E2B_PATH.split(":"),
    *("/usr/local/sbin", "/snap/bin"),
)
# What a command can come after and still run in the shell itself: these, with their
# options, and `X=1`.
_RUN_THE_REST = frozenset({"time", "builtin", "command"})
_THEIR_OPTIONS = frozenset({"-p", "--"})
# An ``exit`` that cannot fail: the shell goes on past one with a redirect that does.
_EXITS = re.compile(r"exit([ \t]+(\d+|\$\?|\"\$\?\"))?")


class Shell(BaseModel):
    """What a shell starts with that says where a path, a ``cd`` or a name leads."""

    model_config = ConfigDict(frozen=True)

    folders: Folders
    # What moves it to another folder: ``cd``, and the functions it knows that do.
    movers: frozenset[str] = CDS
    # Its ``~`` is not the box's home folder.
    new_home: bool = False
    # It has a CDPATH, so ``cd x`` may go to an x elsewhere.
    cdpath: bool = False
    # The folders on its PATH; None where they cannot be told.
    on_path: tuple[str, ...] | None = _ON_PATH
    # It has a setting for npm, which may name another package, or what runs its scripts.
    npm_set: bool = False


class PlacedCommand(BaseModel):
    command: SimpleCommand
    folders: Folders


class ShellCommands(BaseModel):
    commands: list[PlacedCommand] = []
    # The functions it defines.
    functions: set[str]
    # What sets a variable for the shell, or for one it starts, as ``X=1``.
    assigned: list[str]
    # The rest could not be read.
    unfinished: bool
    # The one that runs them, with what they change of it, wherever they do.
    shell: Shell


def read_commands(text: str, shell: Shell) -> ShellCommands:
    """The simple commands in ``text``, as ``shell`` runs them."""
    syntax = read_syntax(text)
    functions = {step.name for step in syntax.steps if step.mark == "function"}
    movers = _Movers.among(syntax.steps, shell.movers)
    assigned = _assigned(syntax.steps, functions)
    changes = {
        "movers": movers.names,
        "new_home": shell.new_home or any(map(_NEW_HOME.match, assigned)),
        "cdpath": shell.cdpath or any(map(_CDPATH.match, assigned)),
    }
    shell = shell.model_copy(update=changes)
    read = ShellCommands(
        functions=functions,
        assigned=assigned,
        unfinished=syntax.unfinished,
        shell=shell,
    )
    blocks = [_Block("group", shell.folders)]
    for index, step in enumerate(syntax.steps):
        block = blocks[-1]
        if step.command is not None:
            read.commands.append(
                PlacedCommand(command=step.command, folders=block.here)
            )
            block.follow(step.command, shell)
        elif step.mark in _OPENERS:
            unknown = step.mark == "function" or index in movers.loops
            blocks.append(_Block(step.mark, None if unknown else block.here))
        elif step.mark == "end":
            blocks.pop()
            # A substitution is a part of the command it is in, which comes after it.
            if block.mark != "substitution":
                blocks[-1].last = block.outcome(blocks[-1].here)
        else:
            block.next_part(step.mark)
    return read


def _assigned(steps: list[Step], functions: set[str]) -> list[str]:
    commands = [step.command for step in steps if step.command is not None]
    # What a `for x in …` or a sum sets a variable to cannot be told.
    unknown = [step.name for step in steps if step.mark == "loop"]
    unknown += [name for step in steps for name in set_in_sum(step.total)]
    return [
        *(word for each in commands for word in assignments(each.words, functions)),
        *(f"{name}=$" for name in unknown),
    ]


def resolve_path(folders: Folders, word: str, new_home: bool = False) -> Folders:
    """What ``word`` names from each folder; None where that is no literal path to the
    shell, or none it can open. A ``..`` stays, as it may follow a symlink. With a
    ``new_home``, ``~`` cannot be told."""
    if not new_home and (home := HOME_FOLDER.match(word)):
        word = E2B_WORKDIR + word[home.end() :]
    if _NOT_LITERAL.search(word) or word.startswith(("~", "-")):
        return None
    if word.startswith("/"):
        folders = frozenset({"/"})
    if folders is None:
        return None
    paths = [posixpath.join(folder, word) for folder in folders]
    if any(len(path) > _MAX_PATH_CHARS for path in paths):
        return None
    if any(_DESCRIPTOR.match(posixpath.normpath(path)) for path in paths):
        return None
    return frozenset(
        path if ".." in path.split("/") else posixpath.normpath(path) for path in paths
    )


class _Movers(BaseModel):
    """What moves the shell it runs in to another folder."""

    # Commands: a function with such a body moves whoever calls it.
    names: frozenset[str]
    # Loops, by the step that opens each.
    loops: set[int]

    @classmethod
    def among(cls, steps: list[Step], known: frozenset[str]) -> "_Movers":
        calls = _calls(steps)
        callers: dict[str, set[str]] = {}
        for block, called in calls.items():
            if steps[block].mark == "function":
                for name in called:
                    callers.setdefault(name, set()).add(steps[block].name)
        names, new = set(known), list(known)
        while new:
            through = callers.get(new.pop(), set()) - names
            names |= through
            new += through
        loops = {
            block
            for block, called in calls.items()
            if steps[block].mark == "loop" and called & names
        }
        return cls(names=frozenset(names), loops=loops)


def _calls(steps: list[Step]) -> dict[int, set[str]]:
    """What each block runs in its own shell, blocks inside it included."""
    calls: dict[int, set[str]] = {}
    opened: list[int] = []
    for index, step in enumerate(steps):
        if step.mark in _OPENERS:
            opened.append(index)
            calls[index] = set()
        elif step.command is not None and opened:
            calls[opened[-1]].add(own(step.command.words)[0])
        elif step.mark == "end":
            block = opened.pop()
            if opened and steps[block].mark not in _OWN_SHELL:
                calls[opened[-1]] |= calls[block]
    return calls


def own(words: list[str]) -> list[str]:
    """``words`` without what may come before a ``cd``, as in ``X=1 cd x``."""
    after = False
    for index, word in enumerate(words):
        if word in _RUN_THE_REST:
            after = True
        elif not (after and word in _THEIR_OPTIONS or ASSIGNMENT.match(word)):
            return words[index:]
    return words[-1:]


def _where_cd_goes(here: Folders, args: list[str], shell: Shell) -> Folders:
    while args[:1] == ["-L"]:
        args = args[1:]
    if args[:1] == ["--"]:
        args = args[1:]
    to = args[0] if args else "~"
    if shell.cdpath and not _NOT_IN_CDPATH.match(to):
        return None
    there = resolve_path(here, to, shell.new_home)
    if there is None:
        return None
    # Its `..` is the folder before by name, symlink or not.
    return frozenset(posixpath.normpath(path) for path in there)


class _After(BaseModel):
    """Where a command, or a list of them, may leave the shell."""

    worked: Folders
    failed: Folders

    @classmethod
    def staying(cls, here: Folders) -> "_After":
        return cls(worked=here, failed=here)

    @property
    def either(self) -> Folders:
        return _any_of(self.worked, self.failed)

    @property
    def turned_round(self) -> "_After":
        return _After(worked=self.failed, failed=self.worked)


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

    def follow(self, command: SimpleCommand, shell: Shell) -> None:
        name, *args = own(command.words)
        if name == "cd":
            there = _where_cd_goes(self.here, args, shell)
            self.last = _After(worked=there, failed=self.here)
        elif _EXITS.fullmatch(command.text):
            self.last = _After.staying(_NOWHERE)
        else:
            self.last = _After.staying(None if name in shell.movers else self.here)

    def next_part(self, mark: Mark) -> None:
        """What follows ``mark``, which joins it to what came before."""
        if mark == "|":
            self.last, self.piped = None, True
            return
        if mark == "!":
            self.inverted = not self.inverted
            return
        if mark == "check":
            # A block whose redirect fails does not run.
            last = self.last or _After.staying(self.here)
            failed = _any_of(last.failed, self.here)
            self.last = _After(worked=last.worked, failed=failed)
            return
        done = self._done()
        if mark == "&&":
            here = done.worked
        elif mark == "||":
            here = done.failed
        elif mark == "&":
            # The whole list ran in a shell of its own.
            here = self.list_from
        elif mark == "then":
            here, self.next_from = done.worked, done.failed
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
            failed = _any_of(before.failed, last.failed)
            return _After(worked=last.worked, failed=failed)
        if self.joined_by == "||":
            worked = _any_of(before.worked, last.worked)
            return _After(worked=worked, failed=last.failed)
        return last
