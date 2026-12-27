"""Which places outside the chat's folders a command on the person's own computer names, or a
file that goes with it.

The app there lists and reads nothing outside of them. So whoever judges the command is told
of each place where a tool that it starts could load files that nobody looked at. Some of
them are only read or written to, which is for the judge to say.
"""

import contextlib
import ntpath
import posixpath
import re
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from backend.copilot.context import get_workdir, resolve_executor_path

from .changed_on_disk import Look, as_compared
from .command_text import (
    WorkedOut,
    apart,
    with_what_it_sets,
    without_comments,
    without_quotes,
)
from .file_kinds import (
    ends_as_code,
    is_settings_file,
    runs_in_a_shell,
    sets_up_a_tool,
)
from .path_words import PathWords

if TYPE_CHECKING:
    from backend.copilot.tools.local_pc_shim import LocalPCShim

_HOME = re.compile(r"/Users/[^/]+|/home/[^/]+|/root|[A-Za-z]:\\Users\\[^\\]+", re.I)
_AT_HOME = re.compile(
    r"^(~|\$\{?HOME\}?|%USERPROFILE%|\$env:USERPROFILE)(?=[/\\]|$)", re.I
)
_HERE = re.compile(r"^\$\{?PWD\}?(?=[/\\]|$)")
_OF_THE_PROJECT = re.compile(r"\$\(git rev-parse --show-toplevel\)")
_FILLED_IN, _FILLED_IN_THERE = re.compile(r"[$`]"), re.compile(r"[$%]")
# macOS opens no longer path, and nobody has one elsewhere.
_MOST_CHARS = 1_024
# A part of a command that the next one follows only where it worked. What a repetition has
# it keeps (`++`), or a long text would take minutes.
_PART = re.compile(r"(?:\"[^\"]*\"|'[^']*'|>&|&>|\|(?!\|)|[^\"';&|()`\n])++(?:&&|$)")
_ONLY_GOES = re.compile(
    r"\s*cd\s+(?:/d\s+)?((?:\"[^\"]*\"|'[^']*'|[^\s\"'&|;)])++)\s*&&"
)
_MOVES = re.compile(r"\b(?:cd|chdir|pushd|popd)\b")
# What code loads by such a path is looked for from the file that the code is in.
_LOADED_FROM_ITS_FOLDER = re.compile(
    r"\b(?:from|import|require(?:\.resolve)?)\s*+(?:\(\s*+)?([\"'])(\.\.?/[^\"'\n]*)\1"
    r"|\bfrom\s++\.++\s++import\b"
)
# So is each on a line that asks for that folder, and in all of a script that goes there.
_ITS_FOLDER = r"(?:dirname|__file__|BASH_SOURCE|import\.meta|\$\{0%|%~dp0|PSScriptRoot)"
_ASKS_FOR_ITS_FOLDER = re.compile(rf"^(?:[^#\n]|(?<!\s)#)*?{_ITS_FOLDER}")
# But a tool runs what is in one of these where it was started itself.
_RUN_FROM_ELSEWHERE = re.compile(r"(^|[/\\])(gnu)?makefile$|\.mk$", re.IGNORECASE)
# These have commands in them, and no other settings.
_HAS_COMMANDS = re.compile(
    r"(^|[/\\])((gnu)?makefile|justfile|\.envrc|hooks[/\\][^/\\]+|\.husky[/\\][^/\\]+)$|\.mk$",
    re.IGNORECASE,
)
_GOES_TO_ITS_FOLDER = re.compile(rf"\b(?:cd|pushd)\s[^\n;&|]{{0,200}}?{_ITS_FOLDER}")

Where = Literal["inside", "outside", "unknown"]


class Places(BaseModel):
    """Each as it is written there, the command's own first."""

    outside: list[str] = []
    # What only the shell can tell, for a tool that goes there or loads files from there.
    unknown: list[str] = []


def places_outside(
    command: str, files: Mapping[str, str], pc: "LocalPCShim", look: Look
) -> Places:
    """``files``: the text of those that go with it, by path. ``look``: at the disk there."""
    chat = _Chat(command, pc, look)
    places = dict(chat.named_by_the_command())
    for path, text in files.items():
        for place, where in chat.named_in_a_file(path, text):
            places.setdefault(place, where)
    return Places(
        outside=[place for place, where in places.items() if where == "outside"],
        unknown=[place for place, where in places.items() if where == "unknown"],
    )


class _Chat:
    """Its folders, and where in them the command runs."""

    def __init__(self, command: str, pc: "LocalPCShim", look: Look) -> None:
        self._pc, self._root = pc, get_workdir(pc)
        is_windows = pc.platform == "windows"
        self._path = ntpath if is_windows else posixpath
        self._filled_in = _FILLED_IN_THERE if is_windows else _FILLED_IN
        self._words = PathWords(is_windows)
        self._is_a_project = look.is_a_project
        self._links, self._ways_out = (
            {tuple(self._names_in(link)) for link in links}
            for links in (look.links, look.ways_out)
        )
        command = with_what_it_sets(self._with_the_project(command), is_windows)
        own, self._fed = apart(command)
        self._own = WorkedOut(own)
        self._parts = list(self._by_parts(self._own.text))
        # Where what it runs starts, which is each of these that it can be in by then.
        runs = [part for part in self._parts if not _ONLY_GOES.fullmatch(part[0])]
        starts = dict.fromkeys(it for _, folders in runs for it in folders)
        self._starts = list(starts) or [self._root]

    def named_by_the_command(self) -> Iterator[tuple[str, Where]]:
        for part, folders in self._parts:
            for text in (part, *self._own.those_in(part)):
                named = self._words.in_a_command(text)
                yield from self._not_inside(named, folders, self._own)
                for word in self._words.all_in(text) if self._ways_out else ():
                    if self._goes_by_a_link(self._path.join(folders[0], word)):
                        yield self._own.as_written(word), "outside"
                goes_to = self._words.goes_to(text)
                yield from self._not_inside(goes_to, folders, self._own)
        for path, text in self._fed:
            if path:
                path = self._path.join(self._starts[0], path)
                yield from self.named_in_a_file(path, text)
            else:
                yield from self._named_in(text, is_for_a_shell=True)

    def named_in_a_file(self, path: str, text: str) -> Iterator[tuple[str, Where]]:
        """But for what is filled in there: mostly the file itself says with what."""
        for place, where in self._named_by_its_folder(path, text):
            if where == "outside":
                yield place, where

    def _named_by_its_folder(self, path: str, text: str) -> Iterator[tuple[str, Where]]:
        folder = self._path.dirname(path)

        def but_for_its_own(loaded: re.Match[str]) -> str:
            is_inside = not loaded[2] or self._inside(folder, loaded[2])
            return " " if is_inside else loaded[0]

        text = self._with_the_project(without_comments(text))
        text = _LOADED_FROM_ITS_FOLDER.sub(but_for_its_own, text)
        # Only these are written as a command is. Settings are here where they are run.
        is_for_a_shell = is_settings_file(path) or (
            runs_in_a_shell(path)
            and (ends_as_code(path) or _HAS_COMMANDS.search(path) is not None)
        )
        is_run_there = sets_up_a_tool(path) and not _RUN_FROM_ELSEWHERE.search(path)
        if is_run_there or _GOES_TO_ITS_FOLDER.search(text):
            yield from self._named_in(text, folder, is_for_a_shell=is_for_a_shell)
            return
        lines = text.split("\n")
        asks = [line for line in lines if _ASKS_FOR_ITS_FOLDER.match(line)]
        others = [line for line in lines if not _ASKS_FOR_ITS_FOLDER.match(line)]
        yield from self._named_in("\n".join(others), is_for_a_shell=is_for_a_shell)
        yield from self._named_in(
            "\n".join(asks), folder, is_for_a_shell=is_for_a_shell
        )

    def _named_in(
        self, text: str, own: str | None = None, *, is_for_a_shell: bool
    ) -> Iterator[tuple[str, Where]]:
        """``own``: the folder of the file, where a path in it can start from there too."""
        apart_from_it = WorkedOut(text)
        whole = apart_from_it.text
        for part in (whole, *apart_from_it.those_in(whole)):
            in_it = self._words.in_a_file(part, is_for_a_shell=is_for_a_shell)
            for named in (in_it, self._words.goes_to(part)):
                yield from self._not_inside(named, self._starts, apart_from_it, own)

    def _by_parts(self, command: str) -> Iterator[tuple[str, list[str]]]:
        """Each part of it with the folders that it can run in."""
        here, before, at = self._root, "", 0
        while at < len(command) and (part := _PART.match(command, at)):
            goes = _ONLY_GOES.fullmatch(part[0])
            to = without_quotes(goes[1]) if goes else ""
            goes_back = to == "-" and before
            if not goes_back:
                yield part[0], [here]
            if goes:
                there = before if goes_back else self._inside(here, to)
                here, before = there or self._root, here
            at = part.end()
        if rest := command[at:]:
            yield rest, [here, self._root] if _MOVES.search(rest) else [here]

    def _not_inside(
        self,
        places: Iterator[str],
        folders: list[str],
        text: WorkedOut,
        own: str | None = None,
    ) -> Iterator[tuple[str, Where]]:
        for place in places:
            if own is not None and self._inside(own, place):
                continue
            if (where := self._where(place, folders)) != "inside":
                yield text.as_written(place), where

    def _where(self, place: str, folders: list[str]) -> Where:
        """From each of the ``folders``."""
        if all(self._inside(folder, place) for folder in folders):
            return "inside"
        place = self._from_home(place)
        filled_in = self._filled_in.search(place)
        if not filled_in or self._words.is_kept(place[filled_in.start() :]):
            return "outside"
        # Up to that it can lead outside already.
        lead = place[: filled_in.start()]
        is_unknown = not lead or all(self._inside(folder, lead) for folder in folders)
        return "unknown" if is_unknown else "outside"

    def _inside(self, folder: str, place: str) -> str | None:
        """Where that leads from ``folder``. None for somewhere outside, or where only the
        shell can tell."""
        place = _HERE.sub(lambda _: folder, self._from_home(place))
        if self._filled_in.search(place) or place.startswith("~"):
            return None
        path = self._path.join(folder, re.sub(r"^//+", "/", place))
        if len(path) > _MOST_CHARS or self._goes_by_a_link(path):
            return None
        with contextlib.suppress(ValueError):
            return resolve_executor_path(path, self._pc)
        return None

    def _from_home(self, place: str) -> str:
        home = _HOME.match(self._root)
        return _AT_HOME.sub(lambda _: home[0], place) if home else place

    def _goes_by_a_link(self, path: str) -> bool:
        """By one that leads outside, or up from one, to somewhere else than it reads."""
        here: list[str] = []
        for name in self._names_in(path) if self._links or self._ways_out else ():
            if name != "..":
                here.append(name)
            elif tuple(here) in self._links:
                return True
            else:
                del here[-1:]
            if tuple(here) in self._ways_out:
                return True
        return False

    def _names_in(self, path: str) -> list[str]:
        plain = path.replace("\\", "/") if self._path is ntpath else path
        same = as_compared(plain, self._pc.platform)
        return [name for name in same.split("/") if name not in ("", ".")]

    def _with_the_project(self, text: str) -> str:
        """With the chat's folder where a text asks for the project's, if that is the
        same."""
        if not self._is_a_project:
            return text
        return _OF_THE_PROJECT.sub(lambda _: self._root, text)
