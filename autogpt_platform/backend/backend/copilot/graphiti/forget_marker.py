"""When a user last forgot or erased memory, for the chats that keep recalled
blocks.

A chat's CLI session keeps the ``<temporal_context>`` block each query was
sent with while the provider caches that query, so the next request begins
with it (``copilot/session_hints.py``). A block recalled before a forget can
hold the forgotten fact, so every forget (``retract``) and erase
(``erase_scope``) notes when it started, and goes ahead only once noted; a
restore keeps only blocks sent well after the last note.
"""

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from pydantic import TypeAdapter

from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

# Longer than any turn: a block older than this is dropped whatever the note
# says, so a note that has expired has nothing left to protect.
NOTE_LIFETIME = timedelta(days=1)
# A block recalled while a forget runs (its lock wait and cascade) can still
# hold the fact; this outlasts the forget and the recall's write to the session.
_FORGET_SPAN = timedelta(minutes=10)
_REDIS_TIMEOUT_SECONDS = 2.0


class ForgetNoteError(Exception):
    """The forget could not be noted, so it must not be made."""


async def note_forget(user_id: str) -> None:
    """Note that *user_id* forgets memory now; raises ``ForgetNoteError``
    when the note cannot be written."""
    try:
        redis = await asyncio.wait_for(get_redis_async(), _REDIS_TIMEOUT_SECONDS)
        await asyncio.wait_for(
            redis.set(
                _key(user_id),
                datetime.now(UTC).isoformat(),
                ex=int(NOTE_LIFETIME.total_seconds()),
            ),
            _REDIS_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        raise ForgetNoteError("could not note the memory forget") from exc


async def keep_blocks_sent_after(user_id: str) -> datetime | None:
    """The time after which a block a session kept must have been sent for
    *user_id*'s next turn to keep it: a day ago, or ``_FORGET_SPAN`` after
    their last forget started, whichever is later. ``None`` when the note
    cannot be read, and then no block is kept."""
    try:
        redis = await asyncio.wait_for(get_redis_async(), _REDIS_TIMEOUT_SECONDS)
        note = await asyncio.wait_for(redis.get(_key(user_id)), _REDIS_TIMEOUT_SECONDS)
        forgot_at = _TIME.validate_python(note) if note is not None else None
    except Exception:
        logger.warning("Could not read the memory forget note", exc_info=True)
        return None
    oldest = datetime.now(UTC) - NOTE_LIFETIME
    return oldest if forgot_at is None else max(oldest, forgot_at + _FORGET_SPAN)


def _key(user_id: str) -> str:
    return f"copilot:memory-forgot:{user_id}"


_TIME = TypeAdapter(datetime)
