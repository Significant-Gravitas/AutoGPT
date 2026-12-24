"""Reads the files a shell command runs, before it runs, for the supervisor.

Each place a file may be in is a read of its own, and one that fails holds the call. So
a place is read only where the file is looked for: a script given to a shell by its name
alone is read from its folder, and from PATH only when it is not there.

The scripts that ``npm`` runs, and the files that each file runs in turn, are read too,
where that takes no one's answer: within a limit of time and of size, and each turn whole
or not at all. Without them, the supervisor still reads what starts them.
"""

import asyncio
import logging
import posixpath
import re
from collections.abc import Awaitable, Callable, Iterable

from backend.util.sandbox_login import READ_CAP, judged_text

from .executed_files import RunFiles
from .file_finder import (
    Follow,
    RunTargets,
    Target,
    run_targets,
    run_targets_in_time,
)
from .package_scripts import scripts_code

logger = logging.getLogger(__name__)
# The start of the file at a path, None for one that is not there; raises when that
# cannot be told.
Read = Callable[[str], Awaitable[bytes | None]]

# A call that runs more files than this is held: together they are more than the
# supervisor can judge anyway.
MAX_SCRIPTS_READ = 50
# No more of them are looked for after this long, in a sandbox that is slow to answer.
# Finding them in the command first has a limit of its own.
SCRIPTS_READ_SECONDS = 10.0
# The files that those run in turn are read for this long, from the start: half of what
# all of a call's inputs have in shadow mode, where a call that takes longer is not
# judged. And only while the command and all its files come to no more than this, a
# third of what the supervisor takes whole: in bytes, as that is counted.
FURTHER_SECONDS = 0.75
FURTHER_BYTES = 12_000
# How many times over a file is read on: `npm run a` runs `npm run b`, which runs a
# script, which runs another.
_MAX_TURNS = 5
# The first line of a program that bash, sh or dash runs.
_SHELL_SCRIPT = re.compile(r"#![ \t]*(/usr)?/bin/(env[ \t]+(-S[ \t]*)?)?(ba|da)?sh\b")


async def read_run_files(command: str, read: Read) -> RunFiles:
    """The files ``command`` runs, as the supervisor reads them."""
    started = asyncio.get_running_loop().time()
    found = await run_targets_in_time(command)
    reading = _Reading(read)
    texts = await reading.read_all(found.targets)
    files = RunFiles(
        texts=texts,
        unclear=found.unclear,
        too_many=found.too_many or len(texts) > MAX_SCRIPTS_READ,
        cut=any(text and len(text.encode()) > READ_CAP for text in texts.values()),
    )
    if files.unclear or files.too_many or files.cut or files.unreadable:
        return files  # Held, whatever else it runs.
    try:
        async with asyncio.timeout_at(started + FURTHER_SECONDS):
            room = FURTHER_BYTES - len(command.encode(errors="replace"))
            await _read_in_turn(found, reading, files.texts, room)
    except TimeoutError:
        pass
    except Exception as error:
        # A fault here must not refuse a call that is judged without these files.
        # Not the error itself, which may quote a file.
        logger.warning(f"Could not read on from a command's files: {type(error)}")
    return files


async def _read_in_turn(
    found: RunTargets, reading: "_Reading", texts: dict[str, str | None], room: int
) -> None:
    """Adds to ``texts`` the packages that were found, with the files that the ones in it
    run in turn, a turn at a time, while all of them have ``room``. A turn with a file
    that could not be read adds nothing, and is the last: a file that is shown must not
    stand for one that is not."""
    targets, packages = found.targets, found.packages
    for _ in range(_MAX_TURNS):
        if _size(texts) > room:
            return
        sources = [
            (target.follow, path, text)
            for target in targets
            if target.follow is not None
            for path in (*target.paths, *target.then)
            if (text := texts.get(path))
        ]
        # Off the event loop, as finding the files of the command itself is.
        run = await asyncio.to_thread(_run_by, sources) if sources else []
        targets, packages = [*packages, *run], []
        if not targets:
            return
        new = await reading.read_all(targets)
        # One that is cut is longer than there is room for.
        if reading.over or None in new.values() or _size(texts | new) > room:
            return
        texts |= new


def _size(texts: dict[str, str | None]) -> int:
    return sum(len((text or "").encode()) for text in texts.values())


def _run_by(sources: list[tuple[Follow, str, str]]) -> list[Target]:
    """The files that each text runs, read as what runs it takes it for. A run in it
    that cannot be told is left out: the supervisor is shown the text that has it."""
    targets: list[Target] = []
    for follow, path, text in sources:
        shell, codes = follow.shell, [text]
        if follow.kind == "package":
            # npm starts each script in the package's folder, in a shell of its own.
            folder = frozenset({posixpath.dirname(path)})
            shell = shell.model_copy(update={"folders": folder})
            codes = scripts_code(text, follow.scripts)
        elif follow.kind == "program" and not _is_shell_script(text):
            continue
        for found in (run_targets(code, shell) for code in codes):
            if not found.too_many:
                targets += [*found.targets, *found.packages]
    return targets


def _is_shell_script(text: str) -> bool:
    """Whether a program is one: by its first line, or for want of one, as bash then
    runs it itself."""
    return not text.startswith("#!") or _SHELL_SCRIPT.match(text) is not None


class _Reading:
    """The files read so far."""

    def __init__(self, read: Read) -> None:
        self._read = read
        self._stop_at = asyncio.get_running_loop().time() + SCRIPTS_READ_SECONDS
        self._asked: set[str] = set()
        self._absent: set[str] = set()
        self._found = 0
        # Time is up, or there are more files than are read.
        self.over = False

    async def read_all(self, targets: list[Target]) -> dict[str, str | None]:
        """Each file's text by its path. None for one that could not be read, which is
        by its name: it may be in any of the places it is looked for in. A file that is
        not there is left out: the command makes it, runs it from another folder, or
        fails."""
        texts: dict[str, str | None] = {}
        first = (path for target in targets for path in target.paths)
        await self._read_each(first, texts)
        missing = [t for t in targets if not self._absent.isdisjoint(t.paths)]
        await self._read_each((p for target in missing for p in target.then), texts)
        self._found += len(texts)
        return texts

    async def _read_each(
        self, paths: Iterable[str], texts: dict[str, str | None]
    ) -> None:
        new = [path for path in dict.fromkeys(paths) if path not in self._asked]
        for start in range(0, len(new), MAX_SCRIPTS_READ):
            if self.over:
                return
            batch = new[start : start + MAX_SCRIPTS_READ]
            self._asked.update(batch)
            answers = await asyncio.gather(
                *map(self._read_in_time, batch), return_exceptions=True
            )
            for path, raw in zip(batch, answers):
                if isinstance(raw, BaseException):
                    texts[posixpath.basename(path)] = None
                elif raw is None:
                    self._absent.add(path)
                else:
                    texts[path] = judged_text(raw)
            late = any(isinstance(raw, TimeoutError) for raw in answers)
            self.over = late or self._found + len(texts) > MAX_SCRIPTS_READ

    async def _read_in_time(self, path: str) -> bytes | None:
        async with asyncio.timeout_at(self._stop_at):
            return await self._read(path)
