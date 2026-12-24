"""When a user's memory was last forgotten or erased, for the chats that keep
recalled blocks.

A chat's CLI session keeps the ``<temporal_context>`` block each query was
sent with while the provider caches that query, so the next request begins
with it (``copilot/session_hints.py``). A block recalled before a forget ends
can hold the forgotten fact, so every forget (``retract``) and erase
(``erase_scope``) runs inside ``forgetting``, which records it in the user's
forget record as running and then as ended, and goes ahead only once
recorded. A restore keeps a block only while no forget runs, and only one
sent well after the last forget ended and after the record began: a record
Redis lost, or never held, keeps nothing until it has run a while.
"""

import asyncio
import logging
import secrets
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import AwareDatetime, BaseModel, TypeAdapter

from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

# Longer than any turn: a block older than this is dropped whatever the
# record says.
BLOCK_LIFETIME = timedelta(days=1)
# Outlasts a turn's recall and its write to the session: a block sent this
# soon after a forget ended, or after the record began, may predate them.
RECALL_SPAN = timedelta(minutes=10)
# A forget still marked running this long after it started died unended; any
# block it could have reached is older than BLOCK_LIFETIME by then.
_RUNNING_LIMIT = 2 * BLOCK_LIFETIME
# Counted from the last forget, or from the record's start. Starting a record
# keeps blocks out for RECALL_SPAN, which a user who forgets nothing pays once
# in this long.
_RECORD_LIFETIME = timedelta(days=30)
_REDIS_TIMEOUT_SECONDS = 2.0

_SINCE = "since"
_RUNNING = "running"
_ENDED = "ended"


class ForgetNoteError(Exception):
    """The forget could not be recorded, so it must not be made."""


@asynccontextmanager
async def forgetting(user_id: str) -> AsyncIterator[None]:
    """Record a forget of *user_id*'s memory as running for the body of the
    ``async with``, then as ended. Raises ``ForgetNoteError``, running
    nothing, when it cannot be recorded; an end that cannot be recorded
    leaves it running, so no chat keeps a block until ``_RUNNING_LIMIT``."""
    running = f"{_RUNNING}|{_now()}|{secrets.token_hex(8)}"
    try:
        await _write(user_id, running)
    except Exception as exc:
        raise ForgetNoteError("could not record the memory forget") from exc
    try:
        yield
    finally:
        await _record_end(user_id, running)


async def keep_blocks_sent_after(user_id: str) -> datetime | None:
    """The time after which a block a session kept must have been sent for
    *user_id*'s next turn to keep it: a day ago, ``RECALL_SPAN`` after their
    last forget ended, or ``RECALL_SPAN`` after the record began, whichever is
    latest. ``None`` keeps no block: while a forget runs, when the record
    cannot be read, and when there is none (this starts it)."""
    now = datetime.now(UTC)
    try:
        record = _Record.read(await _members(user_id))
        if record.since is None:
            await _write(user_id, f"{_SINCE}|{now.isoformat()}")
            return None
    except Exception:
        logger.warning("Could not read the memory forget record", exc_info=True)
        return None
    if any(started > now - _RUNNING_LIMIT for started in record.running):
        return None
    return max(
        now - BLOCK_LIFETIME,
        record.since + RECALL_SPAN,
        *(ended + RECALL_SPAN for ended in record.ended),
    )


async def _record_end(user_id: str, running: str) -> None:
    try:
        outdated = await _outdated_members(user_id)
        await _write(user_id, f"{_ENDED}|{_now()}", removing=[running, *outdated])
    except Exception:
        logger.warning(
            "Could not record a memory forget's end; the user's chats keep no "
            "recalled block until it ages out",
            exc_info=True,
        )


async def _outdated_members(user_id: str) -> list[str]:
    """The forgets in *user_id*'s record that no longer keep any block out, so
    a user who forgets often doesn't grow it without limit. None when it
    cannot be read: a damaged record stays as it is."""
    before = datetime.now(UTC) - _RUNNING_LIMIT
    try:
        members = await _members(user_id)
        return [
            member
            for member in members
            if (forget := _Member.read(member)).kind != _SINCE and forget.at < before
        ]
    except Exception:
        logger.warning("Could not prune the memory forget record", exc_info=True)
        return []


async def _members(user_id: str) -> list[str]:
    redis = await asyncio.wait_for(get_redis_async(), _REDIS_TIMEOUT_SECONDS)
    members = await asyncio.wait_for(
        redis.smembers(_key(user_id)), _REDIS_TIMEOUT_SECONDS
    )
    return [_TEXT.validate_python(member) for member in members]


async def _write(user_id: str, member: str, *, removing: Iterable[str] = ()) -> None:
    # One transaction: a member left without the record's expiry, or a running
    # mark gone without its end, would outlive what it records.
    redis = await asyncio.wait_for(get_redis_async(), _REDIS_TIMEOUT_SECONDS)
    key = _key(user_id)
    async with redis.pipeline(transaction=True) as pipe:
        pipe.sadd(key, member)
        if gone := list(removing):
            pipe.srem(key, *gone)
        pipe.expire(key, int(_RECORD_LIFETIME.total_seconds()))
        await asyncio.wait_for(pipe.execute(), _REDIS_TIMEOUT_SECONDS)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _key(user_id: str) -> str:
    return f"copilot:memory-forgets:{user_id}"


class _Record(BaseModel):
    since: datetime | None
    running: list[datetime]
    ended: list[datetime]

    @classmethod
    def read(cls, members: Iterable[str]) -> "_Record":
        """Raises ``ValueError`` on a member it cannot read, so a damaged
        record keeps no block."""
        stamps: dict[str, list[datetime]] = {_SINCE: [], _RUNNING: [], _ENDED: []}
        for member in members:
            entry = _Member.read(member)
            stamps[entry.kind].append(entry.at)
        return cls(
            since=max(stamps[_SINCE], default=None),
            running=stamps[_RUNNING],
            ended=stamps[_ENDED],
        )


class _Member(BaseModel):
    kind: Literal["since", "running", "ended"]
    # One without a timezone is damaged.
    at: AwareDatetime

    @classmethod
    def read(cls, member: str) -> "_Member":
        kind, at, *_ = [*member.split("|"), ""]
        return cls.model_validate({"kind": kind, "at": at})


# Redis answers in bytes or text, depending on the client.
_TEXT = TypeAdapter(str)
