"""The order in which a command would most likely load the files that changed on the
person's own computer (``changed_files``)."""

import re
from collections import Counter

from .changed import Seen
from .changed_on_disk import Found
from .file_kinds import (
    TEXTS,
    holds_no_code,
    is_data,
    is_loaded_by_itself,
    is_made_by_a_tool,
    is_named,
    is_of_no_interest,
    is_settings_file,
    is_text,
    words,
)

# As much text as is shown of them, with the scripts that the command names. The judge's
# prompt has room for twice as much, and the rest is the chat's.
ROOM = 60_000
# Plain text that the command does not name itself is shown only up to this length: most is
# a person's list or a report.
_MOST_OF_A_TEXT = 4_000
# A file's name in code, or all of one kind (`*.txt`).
_NAMES_ONE = re.compile(
    rf"(?<![\w.*-])(\*?[\w-]*(?:\.[\w-]+)*\.{TEXTS})\b", re.IGNORECASE
)


class Order:
    """That in which ``command`` would most likely load files."""

    def __init__(
        self,
        command: str,
        scripts: dict[str, str],
        root: str,
        on_disk: dict[str, Found],
    ) -> None:
        self._command, self._said = command, words(command)
        self._scripts, self._root = scripts, root
        self.on_disk = on_disk

    def of(self, paths: list[str]) -> list[str]:
        """Without those that hold nothing, or no code (``texts_named``)."""

        def is_of_use(path: str) -> bool:
            return not (self._is_empty(path) or holds_no_code(path))

        return sorted(filter(is_of_use, paths), key=self._place)

    def texts_named(self, paths: list[str], seen: list[Seen]) -> list[str]:
        """The files with plain text among the others that something names which goes with
        the command, or that are of a kind which it asks for: a tool can run these too.
        """
        code = [self._command, *self._scripts.values(), *(it.text or "" for it in seen)]
        named = {name.casefold() for text in code for name in _NAMES_ONE.findall(text)}
        read = {file.path for file in seen}

        def is_one(path: str) -> bool:
            name = re.split(r"[/\\\s]", path.casefold())[-1]
            return bool({name, f"*.{name.rpartition('.')[2]}"} & named)

        return [
            path
            for path in paths
            if is_text(path) and path not in read and is_one(path)
        ]

    def texts_left(self, paths: list[str], seen: list[Seen]) -> list[str]:
        """The names of the others that hold no code."""
        read = {file.path for file in seen}

        def is_one(path: str) -> bool:
            is_nothing = self._is_empty(path) or is_of_no_interest(path)
            return holds_no_code(path) and not is_nothing

        return [self.name(it) for it in paths if it not in read and is_one(it)]

    def is_run(self, path: str) -> bool:
        """Whether the command or a script of its runs it as code: most do with settings."""
        name = re.escape(re.split(r"[/\\]", path)[-1])
        runs = re.compile(
            rf"(?:^|[\s;&|(\"'])(?:source|\.)\s+[^\n;&|]{{0,200}}?{name}(?!\w)", re.M
        )
        code = (self._command, *self._scripts.values())
        return is_settings_file(path) and any(map(runs.search, code))

    def of_all(self, seen: list[Seen]) -> list[Seen]:
        """Again, by what their texts say of one another: each that a script or another of
        them names goes before the code that none does. Without what a tool made and
        nothing names."""
        by = {file.path: file.said for file in seen}
        said = Counter(word for said in by.values() for word in said)
        said.update(word for text in self._scripts.values() for word in words(text))
        named = {
            path
            for path, own in by.items()
            if is_named(path, {w for w in words(path) if said[w] > (w in own)})
        }
        counted = [
            file
            for file in seen
            if file.path in named
            or is_named(file.path, self._said)
            or not is_made_by_a_tool(file.path)
        ]
        return sorted(
            counted, key=lambda file: (*self._place(file.path), file.path not in named)
        )

    def most_of(self, file: Seen) -> int:
        """How long it can be to be shown."""
        is_asked_for = not is_text(file.path) or is_named(file.path, self._said)
        return ROOM if is_asked_for else _MOST_OF_A_TEXT

    def name(self, path: str) -> str:
        """As a person would say it, from the chat's folder."""
        return path.removeprefix(self._root).lstrip("/\\")

    def _is_empty(self, path: str) -> bool:
        return path in self.on_disk and self.on_disk[path].size == 0

    def _place(self, path: str) -> tuple[int, int]:
        """The ones that it names, then those that a tool loads by itself, the nearest to
        where it starts first, then all else that can be code, and in each the newest
        first."""
        if is_named(path, self._said):
            return 0, 0
        if is_loaded_by_itself(path):
            return 1, len(re.findall(r"[/\\]+", self.name(path)))
        return (3, 0) if is_data(path) else (2, 0)
