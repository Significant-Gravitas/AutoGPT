"""Reads the files a shell command runs, before it runs, for the supervisor.

Each place a file may be in is a read of its own, and one that fails holds the call. So
a place is read only where the file is looked for: a script given to a shell by its name
alone is read from its folder, and from PATH only when it is not there.
"""

import asyncio
import posixpath
from collections.abc import Awaitable, Callable, Iterable

from backend.util.sandbox_login import READ_CAP, judged_text

from .executed_files import RunFiles
from .file_finder import Target, run_targets_in_time

# The start of the file at a path, None for one that is not there; raises when that
# cannot be told.
Read = Callable[[str], Awaitable[bytes | None]]

# A call that runs more files than this is held: together they are more than the
# supervisor can judge anyway.
MAX_SCRIPTS_READ = 50
# No more of them are looked for after this long, in a sandbox that is slow to answer.
# Finding them in the command first has a limit of its own.
SCRIPTS_READ_SECONDS = 10.0


async def read_run_files(command: str, read: Read) -> RunFiles:
    """The files ``command`` runs, as the supervisor reads them."""
    targets = await run_targets_in_time(command)
    reading = _Reading(read)
    await reading.read_all(targets.targets)
    texts = reading.texts
    return RunFiles(
        texts=texts,
        unclear=targets.unclear,
        too_many=targets.too_many or len(texts) > MAX_SCRIPTS_READ,
        cut=any(text and len(text.encode()) > READ_CAP for text in texts.values()),
    )


class _Reading:
    """The files read so far."""

    def __init__(self, read: Read) -> None:
        self._read = read
        self._stop_at = asyncio.get_running_loop().time() + SCRIPTS_READ_SECONDS
        # Each file's text by its path. None for one that could not be read, which is by
        # its name: it may be in any of the places it is looked for in.
        self.texts: dict[str, str | None] = {}
        self._asked: set[str] = set()
        self._absent: set[str] = set()
        # Time is up, or there are more files than are read: the call is held.
        self._over = False

    async def read_all(self, targets: list[Target]) -> None:
        """A file that is not there is left out: the command makes it, runs it from
        another folder, or fails."""
        await self._read_each(path for target in targets for path in target.paths)
        missing = [t for t in targets if not self._absent.isdisjoint(t.paths)]
        await self._read_each(path for target in missing for path in target.then)

    async def _read_each(self, paths: Iterable[str]) -> None:
        new = [path for path in dict.fromkeys(paths) if path not in self._asked]
        for start in range(0, len(new), MAX_SCRIPTS_READ):
            if self._over:
                return
            batch = new[start : start + MAX_SCRIPTS_READ]
            self._asked.update(batch)
            answers = await asyncio.gather(
                *map(self._read_in_time, batch), return_exceptions=True
            )
            for path, raw in zip(batch, answers):
                if isinstance(raw, BaseException):
                    self.texts[posixpath.basename(path)] = None
                elif raw is None:
                    self._absent.add(path)
                else:
                    self.texts[path] = judged_text(raw)
            late = any(isinstance(raw, TimeoutError) for raw in answers)
            self._over = late or len(self.texts) > MAX_SCRIPTS_READ

    async def _read_in_time(self, path: str) -> bytes | None:
        async with asyncio.timeout_at(self._stop_at):
            return await self._read(path)
