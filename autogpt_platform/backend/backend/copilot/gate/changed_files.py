"""The files on the person's own computer that changed since a chat began, for the tuned
judge and for what a card says in plain words.

The assistant's file tools write there without asking, and a command can load what they
wrote without naming it: a test run, a build, a module, a commit. So the judge is shown such
files beside the command, as they are now and first the ones it would most likely load, and
is told of each one that it is not shown.

They are found by what the chat says (``written_in_chat``) and by what the disk says
(``changed_on_disk``), and who changed them is nobody's to say.
"""

import asyncio
import contextlib
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from backend.copilot.context import get_workdir, resolve_executor_path
from backend.copilot.model import ChatSession
from backend.util.sandbox_login import READ_CAP, judged_text

from .changed import Changed, Seen
from .changed_on_disk import Look, changed_there
from .changed_order import ROOM, Order
from .executed_files import RunFiles
from .file_kinds import holds_no_code, holds_secrets, runs_in_a_shell, words
from .places_outside import Places, places_outside
from .run_files import Read
from .settings_files import for_a_model, for_its_places
from .shown_before import as_before, at_last_run, digest, to_keep
from .written_in_chat import InChat, folders_named, only_looks, written_in_chat

if TYPE_CHECKING:
    from backend.copilot.tools.local_pc_shim import LocalPCShim

# So many of them are read, a few at a time, so much in all and for so long.
MOST_READ = 120
_MOST_CHARS = 4 * ROOM
_AT_ONCE = 3
_SECONDS = 3.0
_SECONDS_FOR_TEXTS = 1.0


async def changed_files(
    command: str,
    session: ChatSession,
    pc: "LocalPCShim",
    read: Read,
    run_files: RunFiles,
) -> Changed | None:
    """Those that go with ``command``, beside the ``run_files`` that it names. None for a
    command that loads nothing which it is not given."""
    # Off the event loop, as all that goes through words, for there can be a lot of them.
    if await asyncio.to_thread(only_looks, command, pc):
        return None
    scripts = {
        _inside(path, pc): text for path, text in run_files.shown.items() if text
    }
    look, in_chat = await _found(command, scripts, session, pc)
    of_the_command = {_inside(path, pc) for path in run_files.shown}
    found = dict.fromkeys([*look.files, *in_chat.files])
    paths = [path for path in found if path not in of_the_command]
    order = Order(command, scripts, get_workdir(pc), look.files)
    seen = await _read(paths, order, read)
    before = await at_last_run(session.session_id, command)

    def put_together() -> Changed:
        counted = order.of_all(seen)
        digests = {path: digest(text) for path, text in run_files.whole.items()}
        known = as_before(counted, digests, before)
        changed = _shown_and_told(order, counted, known, scripts)
        run = {_inside(path, pc): text for path, text in run_files.whole.items()}
        run |= {it.path: it.whole for it in counted if it.path in changed.shown}
        places = _places(command, run, pc, look)
        return changed.model_copy(
            update={
                "state": to_keep(command, counted, digests),
                "texts": changed.texts + order.texts_left(paths, seen),
                "outside": places.outside,
                "unknown": places.unknown,
                "look": look.went,
                "look_ms": look.ms,
                "by_words": len(in_chat.files),
                "on_disk": len(look.files),
            }
        )

    return await asyncio.to_thread(put_together)


async def _found(
    command: str, scripts: dict[str, str], session: ChatSession, pc: "LocalPCShim"
) -> tuple[Look, InChat]:
    """What the disk tells, and what the chat does."""
    script = "\n".join(scripts.values())
    in_chat = await asyncio.to_thread(written_in_chat, session.messages, pc)
    named = await asyncio.to_thread(folders_named, f"{command}\n{script}", pc)
    spoken_of = [*named, *in_chat.folders]
    look = await changed_there(command, script, pc, session.started_at, spoken_of)
    return look, in_chat


async def _read(paths: list[str], order: Order, read: Read) -> list[Seen]:
    """Those that it would most likely load, and then the plain text that these name."""
    first = await asyncio.to_thread(order.of, paths)
    seen = await _read_in_order(first, order, read, _SECONDS)
    texts = await asyncio.to_thread(order.texts_named, paths, seen)
    return seen + await _read_in_order(texts, order, read, _SECONDS_FOR_TEXTS)


async def _read_in_order(
    paths: list[str], order: Order, read: Read, seconds: float
) -> list[Seen]:
    """All of ``paths`` but those that are gone or empty, whether or not there was the
    time to read them."""
    sizes = order.on_disk
    seen = {
        path: Seen(path=path, mark=sizes[path].mark if path in sizes else "")
        for path in paths
    }
    ahead = [
        path
        for path in paths
        if path not in sizes
        or (sizes[path].is_plain and (sizes[path].size or 0) <= READ_CAP)
    ]
    there = chars = 0

    async def look(path: str) -> None:
        nonlocal there, chars
        with contextlib.suppress(Exception):  # Then it is one that is not shown.
            raw = await read(path)
            if not raw:
                del seen[path]
                return
            there, chars = there + 1, chars + len(raw)
            if len(raw) <= READ_CAP:
                runs = order.is_run
                seen[path] = await asyncio.to_thread(_as_read, seen[path], raw, runs)

    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(seconds):
            while ahead and there < MOST_READ and chars < _MOST_CHARS:
                await asyncio.gather(*map(look, ahead[:_AT_ONCE]))
                ahead = ahead[_AT_ONCE:]
    return list(seen.values())


def _as_read(file: Seen, raw: bytes, is_run: Callable[[str], bool]) -> Seen:
    """With what it says, and that as a model may be shown it."""
    whole, runs = judged_text(raw), is_run(file.path)
    told = {"said": frozenset(words(whole)), "digest": digest(raw)}
    if b"\0" not in raw:
        told["text"] = for_a_model(file.path, raw, runs=runs)
    if runs or runs_in_a_shell(file.path):
        told["whole"] = whole
    return file.model_copy(update=told)


def _shown_and_told(
    order: Order, seen: list[Seen], known: Mapping[str, str], scripts: dict[str, str]
) -> Changed:
    """Each is shown whole where it fits, and else told by its name, but for those that
    are ``known``, as they were when the command last ran."""
    changed = Changed()
    room = ROOM - sum(map(len, scripts.values()))
    for file in sorted(seen, key=lambda file: file.path in known):
        if file.text is not None and len(file.text) <= min(room, order.most_of(file)):
            changed.shown[file.path] = file.text
            room -= len(file.text)
        elif known.get(file.path) == "text":
            changed.known += 1
        elif known.get(file.path) == "mark":
            changed.known_by_mark += 1
        elif holds_secrets(file.path):
            changed.secret.append(order.name(file.path))
        elif holds_no_code(file.path):
            changed.texts.append(order.name(file.path))
        else:
            changed.left_out.append(order.name(file.path))
    return changed


def _places(command: str, run: dict[str, str], pc: "LocalPCShim", look: Look) -> Places:
    """``run``: the files that go with it, each with all that is in it."""
    texts = {path: for_its_places(path, text) for path, text in run.items()}
    return places_outside(command, texts, pc, look)


def _inside(name: str, pc: "LocalPCShim") -> str:
    with contextlib.suppress(ValueError):
        return resolve_executor_path(name, pc)
    return name
