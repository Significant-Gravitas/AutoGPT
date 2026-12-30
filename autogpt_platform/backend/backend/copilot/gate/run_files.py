"""Reads the files a shell command runs, before it runs, for the supervisor.

Each place a file may be in is a read of its own, and one that fails holds the call. So
a place is read only where the file is looked for: a script given to a shell by its name
alone is read from its folder, and from PATH only when it is not there.

The scripts that ``npm`` runs, and the files that each file runs in turn, are read too,
where that takes no one's answer: within a limit of time and of size, and each turn whole
or not at all. Without them, the supervisor still reads what starts them.

All are read as they are before the command runs. What it writes or moves first is in the
command itself.
"""

import asyncio
import json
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
from .shell_commands import Shell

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
# judged. And they are shown only where the command and all its files take no more than
# this of a judge's prompt: half of what the supervisor's has room for, and two thirds of
# the smallest, so that the user's request has the rest.
FURTHER_SECONDS = 0.75
FURTHER_BYTES = 12_000
# How many times over a file is read on: `npm run a` runs `npm run b`, which runs a
# script, which runs another.
_MAX_TURNS = 5
# As much text as is read on in all, a file counted once for each shell that runs it: as
# much as is read of a command. The thread that does it cannot be stopped.
_MAX_CHARS_READ_ON = 64_000
# The first line of a program that bash, sh or dash runs.
_SHELL_SCRIPT = re.compile(r"#![ \t]*\S*/bin/(env[ \t]+(-S[ \t]*)?)?(ba|da)?sh(?!\S)")


async def read_run_files(
    command: str, read: Read, shell: Shell | None = None
) -> RunFiles:
    """The files ``command`` runs, as the supervisor reads them. In the sandbox's shell,
    or the ``shell`` that reads it."""
    started = asyncio.get_running_loop().time()
    found = await run_targets_in_time(command, shell)
    return await read_targets(command, found, read, started)


async def read_targets(
    command: str, found: RunTargets, read: Read, started: float | None = None
) -> RunFiles:
    """The files that were found in ``command``, since the time ``started``."""
    started = started or asyncio.get_running_loop().time()
    if found.too_many:  # Held, whatever is in them.
        return RunFiles(unclear=found.unclear, too_many=True)
    reading = _Reading(read)
    texts = await reading.read_all(found.targets)
    files = RunFiles(
        texts=texts,
        unclear=found.unclear,
        too_many=len(texts) > MAX_SCRIPTS_READ,
        cut=any(text and len(text.encode()) > READ_CAP for text in texts.values()),
    )
    if files.unclear or files.too_many or files.cut or files.unreadable:
        return files  # Held, whatever else it runs.
    try:
        async with asyncio.timeout_at(started + FURTHER_SECONDS):
            await _read_in_turn(command, found, reading, files)
    except TimeoutError:
        pass
    except Exception as error:
        # A fault here must not refuse a call that is judged without these files.
        # Not the error itself, which may quote a file.
        logger.warning(f"Could not read on from a command's files: {type(error)}")
    return files


def all_that_fit(command: str, files: RunFiles) -> RunFiles:
    """``files``, less the ones that are read in turn where not all of them fit. So every
    judge is shown the same, however much more it has room for."""
    if _fit(command, files.shown):
        return files
    return files.model_copy(update={"further": {}})


async def _read_in_turn(
    command: str, found: RunTargets, reading: "_Reading", files: RunFiles
) -> None:
    """Adds to ``files`` the packages that were found, with the files that the ones in it
    run in turn, a turn at a time, while all of them fit. A turn with a file that could
    not be read adds nothing, and is the last: a file that is shown must not stand for one
    that is not."""
    targets, packages = found.targets, found.packages
    read_on: set[tuple[Follow, str]] = set()
    chars_left = _MAX_CHARS_READ_ON
    for _ in range(_MAX_TURNS):
        if not _fit(command, files.shown):
            return
        # Files that run one another would be read on many times as often every turn.
        sources = _to_read_on(targets, reading, files.shown, read_on)
        read_on.update(sources)
        chars_left -= sum(map(len, sources.values()))
        if chars_left < 0:
            return
        # Off the event loop, as finding the files of the command itself is.
        run = await asyncio.to_thread(_run_by, sources) if sources else []
        targets, packages = [*packages, *run], []
        if not targets:
            return
        new = await reading.read_all(targets)
        # One that is cut is longer than what fits.
        all_read = not reading.over and None not in new.values()
        if not all_read or not _fit(command, files.shown | new):
            return
        files.further |= {
            path: text
            for path, text in new.items()
            if text is not None and path not in files.texts
        }


def _fit(command: str, texts: dict[str, str | None]) -> bool:
    """Whether a command and its files take no more than ``FURTHER_BYTES`` of a prompt. It
    has the call as JSON and is sent as JSON, where the end of a line is three bytes then,
    and a quote four."""
    call = json.dumps([command, texts], ensure_ascii=False)
    sent = json.dumps(call, ensure_ascii=False)
    return len(sent.encode(errors="replace")) <= FURTHER_BYTES


def _to_read_on(
    targets: list[Target],
    reading: "_Reading",
    texts: dict[str, str | None],
    read_on: set[tuple[Follow, str]],
) -> dict[tuple[Follow, str], str]:
    """The texts that were not read on yet, by what each is taken for and its path."""
    return {
        (target.follow, path): text
        for target in targets
        if target.follow is not None
        for path in reading.where(target)
        if (text := texts.get(path)) and (target.follow, path) not in read_on
    }


def _run_by(sources: dict[tuple[Follow, str], str]) -> list[Target]:
    """The files that each text runs, read as what runs it takes it for. A run in it
    that cannot be told is left out: the supervisor is shown the text that has it."""
    targets: list[Target] = []
    for (follow, path), text in sources.items():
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
    """The places asked for so far, and what each has."""

    def __init__(self, read: Read) -> None:
        self._read = read
        self._stop_at = asyncio.get_running_loop().time() + SCRIPTS_READ_SECONDS
        # The file's text, None where there is none, or why that could not be told.
        self._has: dict[str, str | BaseException | None] = {}
        # Time is up, or there are more files than are read.
        self.over = False

    async def read_all(self, targets: list[Target]) -> dict[str, str | None]:
        """Each file's text by its path. None for one that could not be read, which is
        by its name, as it may be in any of the places it is looked for in, or by its path
        where another has that name. A file that is not there is left out: the command
        makes it, runs it from another folder, or fails."""
        await self._ask(path for target in targets for path in target.paths)
        await self._ask(path for target in targets for path in self._then(target))
        paths = [path for target in targets for path in self.where(target)]
        read = {path: has for path in paths if isinstance(has := self._has[path], str)}
        texts: dict[str, str | None] = {}
        for path in paths:
            name = posixpath.basename(path)
            texts[path if path in read or name in read else name] = read.get(path)
        return texts

    def where(self, target: Target) -> list[str]:
        """The places that have the file, or something that could not be read."""
        places = (*target.paths, *self._then(target))
        there = [path for path in places if self._has.get(path) is not None]
        return there[:1] if target.nearest else there

    def _then(self, target: Target) -> list[str]:
        """Where else it is looked for, which is only if one of its own places lacks it."""
        lacks_it = None in map(self._has.get, target.paths)
        return target.then if lacks_it else []

    async def _ask(self, paths: Iterable[str]) -> None:
        new = [path for path in dict.fromkeys(paths) if path not in self._has]
        for start in range(0, len(new), MAX_SCRIPTS_READ):
            if self.over:
                return
            batch = new[start : start + MAX_SCRIPTS_READ]
            answers = await asyncio.gather(
                *map(self._read_in_time, batch), return_exceptions=True
            )
            self._has.update(zip(batch, answers))
            late = any(isinstance(answer, TimeoutError) for answer in answers)
            there = sum(has is not None for has in self._has.values())
            self.over = late or there > MAX_SCRIPTS_READ

    async def _read_in_time(self, path: str) -> str | None:
        async with asyncio.timeout_at(self._stop_at):
            raw = await self._read(path)
        return None if raw is None else judged_text(raw)
