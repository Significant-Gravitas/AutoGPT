"""What the text of the files that changed in a chat was when a command last ran, so that
in a long one the tuned judge need not see them all again beside the same command, nor the
person a card for it each time (``changed_files``).

A command ran with them because the judge let it on what it was told, or because the
person did. It counts as run from then on, even where something else stopped it: with the
same files the same question would be asked again. Both the command and the texts are kept
only as digests. Of a file that was not read, its size and the time that it changed are.
"""

import hashlib
import json
import logging
import re
from typing import Any, Literal

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.data.redis_client import get_redis_async

from .changed import Seen
from .file_kinds import (
    ends_as_code,
    is_data,
    is_loaded_by_itself,
    is_named,
    runs_in_a_shell,
    sets_up_a_tool,
)

logger = logging.getLogger(__name__)

# On a card's payload: as they are while it waits.
STATE = "changed_files"
_KEY = "copilot:gate:shown:"
_TTL_SECONDS = 30 * 24 * 60 * 60
# So many of a chat's commands are remembered: the next one starts over.
_MOST_COMMANDS = 50
# More is not remembered of one: some 100 bytes for each file, which a card carries too.
_MOST_KEPT = 1_000
# Nobody can make two files with the same one.
_CHARS = 32
# One of these is among the words of code that starts other programs, or two that go
# together.
_STARTS_OTHERS = re.compile(
    r"subprocess|spawn|popen|procopen|shellexec|processbuilder|execa"
    r"|^(exec(sync|file\w*|[vl]\w*)?|system|childprocess|(ba|z)?sh)$"
)
_START_THEM_TOGETHER = ({"process", "start"}, {"pytest", "main"}, {"unittest", "main"})

# The text of each file then, and its size and time, by its path.
Before = dict[str, list[str]]
# By which of them one is as it was.
How = Literal["text", "mark"]


def digest(text: str | bytes) -> str:
    raw = text.encode(errors="replace") if isinstance(text, str) else text
    return hashlib.sha256(raw).hexdigest()[:_CHARS]


async def at_last_run(session_id: str, command: str) -> Before:
    """Nothing where that cannot be read: a judge is then shown them as if for the first
    time."""
    try:
        redis = await get_redis_async()
        kept = await redis.hget(_KEY + session_id, digest(command))
        return json.loads(kept) if kept else {}
    except Exception:
        logger.warning(
            f"Gate could not read what was shown in {session_id}", exc_info=True
        )
        return {}


def as_before(
    seen: list[Seen], scripts: dict[str, str], before: Before
) -> dict[str, How]:
    """Those that are as they were when the command last ran, each by its text, or where
    that was not read, then or now, by what its folder's list says. ``scripts``: a digest
    of each that the command runs.

    The command ran with them, but maybe without loading them, and what is new since then
    can make it. So none counts once a script changed, or a file that can start something
    else. And with any other new file, none does that the new one names, or one so named in
    turn, or that a tool loads by itself."""
    same: dict[str, How] = {
        file.path: how for file in seen if (how := _is_same(file, before))
    }
    texts = {file.path: file.said for file in seen}
    new = {file.path: file.said for file in seen if file.path not in same}
    is_same_run = all(
        before.get(digest(path)) == [text, ""] for path, text in scripts.items()
    )
    starts_more = (_can_start_more(file) for file in seen if file.path in new)
    if not is_same_run or any(starts_more):
        return {}
    if not new:
        return same
    while new and same:
        said = set().union(*new.values())
        new = {path: texts[path] for path in same if is_named(path, said)}
        same = {path: how for path, how in same.items() if path not in new}
    return {path: how for path, how in same.items() if not is_loaded_by_itself(path)}


def to_keep(command: str, seen: list[Seen], scripts: dict[str, str]) -> dict[str, Any]:
    """What a later run of the command is compared with."""
    files = {digest(path): [text, ""] for path, text in scripts.items()}
    files |= {digest(file.path): [file.digest, file.mark] for file in seen}
    kept = dict(list(files.items())[:_MOST_KEPT])
    return {"command": digest(command), "files": kept}


async def keep(session_id: str, state: dict[str, Any]) -> None:
    """``state``: as ``RunFiles.changed`` has it. One with no files ends what was kept of
    the command."""
    if not state:
        return
    key, command, files = _KEY + session_id, state["command"], state["files"]
    try:
        redis = await get_redis_async()
        if not files:
            await redis.hdel(key, command)
            return
        if await redis.hlen(key) >= _MOST_COMMANDS:
            await redis.delete(key)
        async with redis.pipeline(transaction=True) as pipe:
            pipe.hset(key, command, json.dumps(files))
            pipe.expire(key, _TTL_SECONDS)
            await pipe.execute()
    except Exception:
        logger.warning(
            f"Gate could not keep what was shown in {session_id}", exc_info=True
        )


async def approve(session_id: str, card: PendingHumanReviewModel) -> None:
    """The person let the call on ``card`` run."""
    payload = card.payload if isinstance(card.payload, dict) else {}
    await keep(session_id, payload.get(STATE) or {})


def _can_start_more(file: Seen) -> bool:
    """Whether it says what a tool loads, or runs in a shell, or starts other programs. One
    of no known kind can be a script, and code that was not read can say anything."""
    if sets_up_a_tool(file.path) or runs_in_a_shell(file.path):
        return True
    if is_data(file.path):
        return False
    if not ends_as_code(file.path) or not file.digest:
        return True
    together = any(both <= file.said for both in _START_THEM_TOGETHER)
    return together or any(map(_STARTS_OTHERS.search, file.said))


def _is_same(file: Seen, before: Before) -> How | None:
    text, mark = before.get(digest(file.path)) or ("", "")
    if file.digest and text:
        return "text" if file.digest == text else None
    return "mark" if file.mark and file.mark == mark else None
