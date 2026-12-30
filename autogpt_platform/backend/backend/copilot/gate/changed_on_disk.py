"""Which files changed on the person's own computer since a chat began, as its disk tells.

What the assistant called in the chat does not tell of them all: not of what is in a folder
that it moved, or of what a program or `git` wrote. So the app there is asked to list the
folder that a command starts in, and from there each folder where a tool that it starts
would look, with all that is in it: the ones that the command names, those that lead to
where the chat went and those of tests at its top, as a folder's own time does not tell that
a file in it was written to in place, and those that did change. Of what `git` keeps, only
its hooks and its settings count. Many tools run it without saying so.

There is only so much time and so many lists, and it is told where one of these was left. Not
found is a file that arrived with an old time, as from an archive, or that was written to in
place in any other old folder which neither the chat nor a script names, as `src/tests`.
"""

import asyncio
import contextlib
import ntpath
import posixpath
import time
import unicodedata
from collections.abc import Iterable
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from backend.copilot.context import get_allowed_dirs, get_workdir
from backend.copilot.local_executor import when_it_has_room

from .file_kinds import is_loaded_by_itself, is_of_tests, words

if TYPE_CHECKING:
    from backend.copilot.tools.local_pc_shim import LocalPCShim

_MOST_LISTED = 100
# A folder with more than this in all is listed one folder at a time.
_MOST_IN_ALL = 2_000
_MOST_ENTRIES = 5_000
_MOST_FOUND = 10_000
_AT_ONCE = 3
_SECONDS = 2.0
# Of that, for the folders where nothing says that something changed.
_SECONDS_FOR_THE_REST = 0.7
# What changed this long before the chat's first message still counts.
_MARGIN_S = 120.0
# A folder is not looked into because it changed where no one writes what is in it, or
# where a Mac would ask the person whether it may be.
_NOT_INTO = frozenset(
    "node_modules .git .hg .svn .venv venv env site-packages __pycache__ .cache .tox .nox"
    " .mypy_cache .pytest_cache .ruff_cache .next .nuxt .turbo dist build out target"
    " coverage vendor .idea .vscode .Trash Library AppData Applications Desktop Documents"
    " Downloads Movies Music Pictures".split()
)
_GIT, _HOOKS, _OWN_HOOKS = ".git", "hooks", frozenset({".husky", ".githooks"})
# Why a folder is looked into, the first of these first. The rest: a script names it, it has
# tests in it, or it is in one that is named or leads to where the chat went, and that has
# too much in it for one list.
_NAMED, _LEADS_THERE, _LINKED, _CHANGED, _THE_REST = range(5)

Went = Literal["whole", "most", "cut", "failed"]


class Found(BaseModel):
    """What there is to tell of a file without reading it."""

    changed_at: float | None = None
    size: int | None = None
    # A pipe or a device is none, and reading one can take for ever.
    is_plain: bool = True

    @property
    def mark(self) -> str:
        """Another one, as a rule, once it is written to again. None without its time."""
        return "" if self.changed_at is None else f"{self.size}:{self.changed_at}"


class Look(BaseModel):
    # Each by its path, the newest first.
    files: dict[str, Found] = {}
    # ``most``: there was no time for all of the rest. ``cut``: nor for a folder where
    # something may have changed, or it could not be listed. ``failed``: nor could the one
    # that the command starts in.
    went: Went = "whole"
    ms: int = 0
    # The folder that the command starts in is a project's of git.
    is_a_project: bool = False
    # Links to a folder, by their paths: a `..` after one leads elsewhere than it reads. And
    # those that lead out of the chat's folders, or nowhere.
    links: list[str] = []
    ways_out: list[str] = []


class _Entry(BaseModel):
    name: str
    path: str
    is_file: bool = False
    is_dir: bool = False
    is_symlink: bool = False
    size_bytes: int | None = None
    mtime: float | None = None


async def changed_there(
    command: str,
    scripts: str,
    pc: "LocalPCShim",
    began: datetime,
    spoken_of: Iterable[str],
) -> Look:
    """The files that ``command`` may load there and that changed since ``began``.
    ``scripts``: the text of those that it runs. ``spoken_of``: folders of the chat to look
    in as well, where they are there."""
    started = time.monotonic()
    looking = _Looking(command, scripts, pc, began, spoken_of)
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(_SECONDS):
            await looking.through_the_folders()
    newest_first = sorted(
        looking.files.items(), key=lambda file: -(file[1].changed_at or time.time())
    )
    return Look(
        files=dict(newest_first),
        went=looking.went(),
        ms=round((time.monotonic() - started) * 1000),
        is_a_project=looking.is_a_project,
        links=looking.links,
        ways_out=looking.ways_out,
    )


class _Looking:
    def __init__(
        self,
        command: str,
        scripts: str,
        pc: "LocalPCShim",
        began: datetime,
        spoken_of: Iterable[str],
    ) -> None:
        self._pc, self._root = pc, get_workdir(pc)
        self._path = ntpath if pc.platform == "windows" else posixpath
        self._seconds_ago = (datetime.now(UTC) - began).total_seconds() + _MARGIN_S
        self._said, self._said_by_scripts = words(command), words(scripts)
        # The folders spoken of, and each one that they are in.
        self._lead_there = {self._same(up) for of in spoken_of for up in self._up(of)}
        self.files: dict[str, Found] = {}
        self.links: list[str] = []
        self.ways_out: list[str] = []
        # Folders to look into, and why.
        self._ahead: dict[str, int] = {}
        # Those that were, and whether with all that is in them.
        self._listed: dict[str, bool] = {}
        self._one_at_a_time = {self._root}
        self._was_left = self._is_started = self.is_a_project = False

    async def through_the_folders(self) -> None:
        started = time.monotonic()
        await self._through(self._root)
        for folder in get_allowed_dirs(self._pc):
            if folder != self._root and self._same(folder) in self._lead_there:
                self._ahead[folder] = _LEADS_THERE
                self._one_at_a_time.add(folder)
        for _ in range(_MOST_LISTED // _AT_ONCE):
            is_late = time.monotonic() - started > _SECONDS_FOR_THE_REST
            now = self._next(_CHANGED if is_late else _THE_REST)
            if not now or len(self.files) >= _MOST_FOUND:
                return
            await asyncio.gather(*map(self._through, now))

    def went(self) -> Went:
        if not self._is_started:
            return "failed"
        if self._was_left or self._next(_CHANGED):
            return "cut"
        return "most" if self._next(_THE_REST) else "whole"

    def _next(self, least: int) -> list[str]:
        """The folders to list now, but for those with less of a reason than ``least``."""
        now: list[str] = []
        for folder in sorted(self._ahead, key=self._ahead.__getitem__):
            if self._was_listed(folder):
                del self._ahead[folder]
            elif len(now) < _AT_ONCE and self._ahead[folder] <= least:
                now.append(folder)
            else:
                break
        return now

    async def _through(self, folder: str) -> None:
        """Notes the files in it that changed, and more folders to look into."""
        with_all = folder not in self._one_at_a_time
        list_it = partial(
            self._pc.files.list,
            folder,
            recursive=with_all,
            include_hidden=True,
            max_entries=_MOST_IN_ALL if with_all else _MOST_ENTRIES,
        )
        try:
            listing = await when_it_has_room(list_it)
        except FileNotFoundError:
            self._listed[folder] = False
            return
        except (OSError, RuntimeError):  # The second where the app dropped off.
            self._listed[folder], self._was_left = False, True
            return
        if with_all and listing.get("truncated"):
            self._one_at_a_time.add(folder)
            return
        self._was_left |= bool(listing.get("truncated"))
        self._is_started |= folder == self._root
        self._listed[folder] = with_all
        entries = [_Entry.model_validate(entry) for entry in listing["entries"]]
        # Its own clock, which can be off.
        since = (listing.get("at") or time.time()) - self._seconds_ago
        for inside, entry in _from_within(entries):
            self._note(folder, inside, entry, since)

    def _note(self, folder: str, inside: str, entry: _Entry, since: float) -> None:
        """``inside``: its path from ``folder``."""
        path, between = self._path.join(folder, inside), self._parts(inside)[:-1]
        self.is_a_project |= folder == self._root and entry.name == _GIT
        if entry.is_symlink and not entry.is_file:
            (self.links if entry.is_dir else self.ways_out).append(path)
        # One of no known time counts as new, and the time of a link is not that of the file.
        changed_at = None if entry.is_symlink and entry.is_file else entry.mtime
        is_new = changed_at is None or not changed_at < since
        if entry.is_dir:
            why = self._why(folder, path, {*between, entry.name}, is_new=is_new)
            if why is not None:
                self._ahead.setdefault(path, _LINKED if entry.is_symlink else why)
            if entry.name == _GIT and folder in self._one_at_a_time:
                self._one_at_a_time.add(path)
                self._ahead.setdefault(self._path.join(path, _HOOKS), _NAMED)
        elif is_new and self._counts(path, between):
            # What a link leads to is not told where that is outside the chat's folders. On
            # Windows a link has no size of its own, and is not empty for that.
            size = entry.size_bytes if entry.is_file and not entry.is_symlink else None
            is_plain = entry.is_file or entry.is_symlink
            found = Found(changed_at=changed_at, size=size, is_plain=is_plain)
            self.files[path] = found

    def _counts(self, path: str, between: list[str]) -> bool:
        if _GIT in self._parts(path)[:-1]:
            # The rest that it keeps changes with every command of its.
            return is_loaded_by_itself(path)
        return not _NOT_INTO & {*between}

    def _why(
        self, folder: str, path: str, names: set[str], *, is_new: bool
    ) -> int | None:
        """Why the one at ``path``, which is in ``folder``, is looked into. ``names``: its
        own, and those of the folders in between."""
        name = self._path.basename(path)
        if _GIT in self._parts(path)[:-1]:
            return None
        if name == _GIT or name in _OWN_HOOKS:
            return _NAMED
        if self._same(path) in self._lead_there:
            return _LEADS_THERE
        if _NOT_INTO & names:
            return None
        if words(name) <= self._said:
            return _NAMED
        if is_new:
            return _CHANGED
        is_in_such = self._ahead.get(folder) in (_NAMED, _LEADS_THERE, _THE_REST)
        is_named = words(name) <= self._said_by_scripts
        is_one = is_in_such or is_named or is_of_tests(name)
        return _THE_REST if is_one else None

    def _was_listed(self, folder: str) -> bool:
        """By itself, or with a folder that it is in, but for what a link leads to."""
        if folder in self._listed or self._ahead[folder] == _LINKED:
            return folder in self._listed
        return any(
            self._listed.get(up) and not _NOT_INTO & {*self._parts(folder[len(up) :])}
            for up in self._up(folder)
        )

    def _up(self, folder: str) -> Iterable[str]:
        """The folder, and each one that it is in."""
        while True:
            yield folder
            up = self._path.dirname(folder)
            if up == folder:
                return
            folder = up

    def _parts(self, path: str) -> list[str]:
        """On macOS and Linux a name can have a backslash in it."""
        plain = path.replace("\\", "/") if self._path is ntpath else path
        return [part for part in plain.split("/") if part]

    def _same(self, name: str) -> str:
        return as_compared(name, self._pc.platform)


def as_compared(name: str, system: str) -> str:
    """On Windows and macOS neither the case of a name nor the way that an accent is
    written makes a difference."""
    if system in ("linux", "wsl2"):
        return name
    return unicodedata.normalize("NFC", name).casefold()


def _from_within(entries: list[_Entry]) -> list[tuple[str, _Entry]]:
    """Each with its path from the folder that was listed, which the app may tell by
    another name than it was asked for."""
    start = min((len(entry.path) - len(entry.name) for entry in entries), default=0)
    return [(entry.path[start:], entry) for entry in entries]
