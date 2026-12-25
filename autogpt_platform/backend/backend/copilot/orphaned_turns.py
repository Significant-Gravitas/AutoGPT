"""The one rule for a chat left ``running`` by a worker that died."""

import logging
from collections.abc import Awaitable
from datetime import UTC, datetime
from typing import cast

from redis.exceptions import RedisClusterException, RedisError

from backend.copilot import stream_registry
from backend.copilot.active_turns import ORPHAN_RUNNING_RESET_SECONDS
from backend.copilot.executor.utils import get_session_lock_key
from backend.copilot.model import CHAT_STATUS_RUNNING, invalidate_session_cache
from backend.data.db_accessors import chat_db
from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)


async def release_orphaned_turn(user_id: str, session_id: str) -> bool:
    """Set the chat back to idle if its turn is provably gone. True iff this
    call did; one that lost the race to another release or admission did not."""
    orphaned_since = await find_orphaned_turn(session_id)
    if orphaned_since is None:
        return False
    if not await chat_db().release_orphaned_chat_session(
        session_id, user_id, orphaned_since
    ):
        return False
    await invalidate_session_cache(session_id)
    return True


async def find_orphaned_turn(session_id: str) -> datetime | None:
    """When the chat's dead turn last wrote to its row, or None while the chat
    isn't running or its turn may be alive. Pass the time to the release, which
    then leaves alone a turn admitted since."""
    # Read before the liveness checks: a turn that starts after them moves it.
    chat = await chat_db().get_chat_session_metadata(session_id)
    if chat is None or chat.chat_status != CHAT_STATUS_RUNNING:
        return None
    updated_at = chat.updated_at
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=UTC)
    age = (datetime.now(UTC) - updated_at).total_seconds()
    if age <= ORPHAN_RUNNING_RESET_SECONDS or await has_live_turn(session_id):
        return None
    return updated_at


async def has_live_turn(session_id: str, turn_id: str | None = None) -> bool:
    """Whether a worker holds the chat, or a stream is live in it (*turn_id*'s,
    when given). While Redis can't say, the turn counts as live."""
    try:
        redis = await get_redis_async()
        # The lock first: a live worker refreshes it whatever became of the
        # stream, and the stream lookup closes a stale turn, freeing its lock.
        if await cast(Awaitable[int], redis.exists(get_session_lock_key(session_id))):
            return True
        active, _ = await stream_registry.get_active_session(session_id, shared=True)
    except (RedisError, RedisClusterException) as error:
        logger.warning(f"Could not check chat {session_id} for a live turn: {error}")
        return True
    return active is not None and turn_id in (None, active.turn_id)
