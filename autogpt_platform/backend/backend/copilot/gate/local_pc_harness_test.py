"""The app on a person's computer, for the tests of what the gate reads there.

It answers as the real one does (``local_executor/``): it refuses more requests than it
takes at a time, it lists a folder alone or with all that is in it, and it tells when each
thing in it changed. A folder's own time moves when something in it is made, renamed or
removed, and not when a file in it is written to.
"""

import asyncio
import ntpath
import posixpath
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from backend.copilot.local_executor import LocalPCBusyError
from backend.copilot.tools.local_pc_shim import LocalPCShim

MAC, WINDOWS = "/Users/sam/shop", r"C:\Users\sam\shop"
# When a chat began, unless a test says otherwise.
BEGAN = datetime.now(UTC) - timedelta(hours=1)
_LONG_BEFORE = -9_000.0


class Disk:
    """All that is in the chat's folder ``root``. Paths are given from there, with ``/``.
    Times are in minutes since the chat began."""

    def __init__(self, root: str = MAC, **there: str) -> None:
        self.root = root
        self.windows = "\\" in root
        self._path = ntpath if self.windows else posixpath
        self.texts: dict[str, bytes] = {}
        self.times: dict[str, float] = {root: _LONG_BEFORE}
        self._minute = 0.0
        self.began = BEGAN
        # Its clock, how far that is off in seconds, and what it takes at a time.
        self.ahead = 0.0
        self.room_for = 4
        # What it was asked for, and what it never answers.
        self.read: list[str] = []
        self.listed: list[str] = []
        self.silent_on: set[str] = set()
        # Links, each with where it leads to, or none where that is outside the chat's
        # folders. And what has no time.
        self.links: dict[str, str] = {}
        self.timeless: set[str] = set()
        self.pipes: set[str] = set()
        self._at_work = self.at_once = 0
        self.had({name: text for name, text in there.items()})

    def had(self, files: dict[str, str]) -> "Disk":
        """They were there before the chat."""
        for name, text in files.items():
            self._put(self.at(name), text.encode(), _LONG_BEFORE)
        return self

    def write(self, name: str, text: str = "x = 1") -> str:
        """Now, by anyone. Its path."""
        self._minute += 1
        self._put(self.at(name), text.encode(), self._minute)
        return self.at(name)

    def move(self, name: str, to: str) -> None:
        """As `mv` does: what is moved keeps its times."""
        self._minute += 1
        old, new = self.at(name), self.at(to)
        for path in [p for p in self.times if p == old or self._is_in(p, old)]:
            self.times[new + path[len(old) :]] = self.times.pop(path)
            if path in self.texts:
                self.texts[new + path[len(old) :]] = self.texts.pop(path)
        for path in (old, new):
            self.times[self._path.dirname(path)] = self._minute

    def remove(self, name: str) -> None:
        self._minute += 1
        del self.texts[self.at(name)], self.times[self.at(name)]
        self.times[self._path.dirname(self.at(name))] = self._minute

    def link_out(self, name: str) -> None:
        """To somewhere outside the folder, of which the app tells no more than that."""
        self.write(name, "")
        self.links[self.at(name)] = ""

    def link(self, name: str, to: str) -> None:
        """To another folder or file in it, which the app lists by its own name and with a
        time of its own."""
        self._minute += 1
        path, target = self.at(name), self.at(to)
        if target in self.texts:
            self._put(path, b"", self._minute)
        else:
            self._put_folder(path, self._minute)
        self.links[path] = target

    def is_from(self, name: str, minute: float) -> None:
        """Its time, as `touch -d` or an archive sets it."""
        self.times[self.at(name)] = minute

    def at(self, name: str) -> str:
        return self._path.join(self.root, *name.split("/")) if name else self.root

    def changed_at(self, name: str) -> float:
        """By its own clock."""
        return self._clock(self.times[self.at(name)])

    def names(self, paths: Any) -> list[str]:
        """From the chat's folder, as the paths here are given."""
        return [path[len(self.root) + 1 :].replace("\\", "/") or "/" for path in paths]

    def app(self) -> LocalPCShim:
        pc = LocalPCShim.__new__(LocalPCShim)
        pc.allowed_root = self.root
        pc.platform = "linux" if self.root.startswith("/home") else "darwin"
        if self.windows:
            pc.platform = "windows"
        pc.machine_id, pc.display_name = "sams-mac", "Sam's MacBook"
        pc.computer_use_driver, pc.computer_use_tools = None, []
        pc.files = MagicMock(
            read_capped=AsyncMock(side_effect=self._read),
            list=AsyncMock(side_effect=self._list),
        )
        pc.commands = MagicMock()
        return pc

    async def _read(self, path: str, most: int) -> bytes:
        self.read.append(path)
        await self._work(path)
        if path not in self.texts:
            raise FileNotFoundError(path)
        text = self.texts.get(self.links.get(path, path), b"locked")
        if text == b"locked":
            raise PermissionError(path)
        return text[: most + 1]

    async def _list(
        self, path: str, *, recursive: bool, include_hidden: bool, max_entries: int
    ) -> dict[str, Any]:
        assert include_hidden
        self.listed.append(path)
        await self._work(path)
        path = self.links.get(path) or path
        if path not in self.times:
            raise FileNotFoundError(path)
        if path in self.texts:
            raise OSError("is not a directory")
        entries = [
            {
                "name": self._path.basename(there),
                "path": there,
                "is_file": self.links.get(there, there) in self.texts
                and there not in self.pipes,
                "is_dir": there not in self.texts,
                "is_symlink": there in self.links,
                "size_bytes": len(self.texts.get(there, b"")),
                "mtime": None if there in self.timeless else self._clock(time),
            }
            for there, time in self.times.items()
            if there != path
            and (
                self._path.dirname(there) == path
                or recursive
                and self._is_in(there, path)
            )
        ]
        return {
            "entries": entries[:max_entries],
            "truncated": len(entries) > max_entries,
            "at": datetime.now(UTC).timestamp() + self.ahead,
        }

    async def _work(self, path: str) -> None:
        if self._at_work >= self.room_for:
            await asyncio.sleep(0)
            raise LocalPCBusyError("at its limit")
        self._at_work += 1
        self.at_once = max(self.at_once, self._at_work)
        if path in self.silent_on:
            # The app goes on with it, also once nobody waits for the answer.
            await asyncio.Event().wait()
        await asyncio.sleep(0)
        self._at_work -= 1

    def _put(self, path: str, text: bytes, time: float) -> None:
        folder = self._path.dirname(path)
        is_new = path not in self.times
        if folder not in self.times:
            self._put_folder(folder, time)
        self.texts[path], self.times[path] = text, time
        if is_new:
            self.times[folder] = time

    def _put_folder(self, folder: str, time: float) -> None:
        above = self._path.dirname(folder)
        if above not in self.times:
            self._put_folder(above, time)
        self.times[folder] = self.times[above] = time

    def _is_in(self, path: str, folder: str) -> bool:
        return path.startswith(folder + self._path.sep)

    def _clock(self, minutes: float) -> float:
        return (self.began + timedelta(minutes=minutes)).timestamp() + self.ahead
