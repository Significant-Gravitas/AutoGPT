"""Whether a user forgot memory in the last few minutes.

A chat's CLI session keeps the recalled ``<temporal_context>`` block each query
was sent with while the provider still caches that query, so the next request
begins with it (``sdk/service.py``). A fact forgotten since must not come back
through such a block: ``retract`` notes every forget here, and the next turn
drops the blocks it would resume with while the note lasts.
"""

import asyncio
import logging

from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

# Outlasts the prompt cache's 5 minutes, past which a turn drops the blocks
# whatever this says.
_NOTE_SECONDS = 15 * 60
_REDIS_TIMEOUT_SECONDS = 2.0


async def note_forget(user_id: str) -> None:
    try:
        redis = await asyncio.wait_for(get_redis_async(), _REDIS_TIMEOUT_SECONDS)
        await asyncio.wait_for(
            redis.set(_key(user_id), "1", ex=_NOTE_SECONDS), _REDIS_TIMEOUT_SECONDS
        )
    except Exception:
        logger.warning(
            "Could not note a memory forget; a chat resumed in the next minutes "
            "can still show the model a block recalled before it",
            exc_info=True,
        )


async def forgot_recently(user_id: str) -> bool:
    """True when *user_id* forgot memory in the last ``_NOTE_SECONDS``, and
    when that cannot be read."""
    try:
        redis = await asyncio.wait_for(get_redis_async(), _REDIS_TIMEOUT_SECONDS)
        note = await asyncio.wait_for(redis.get(_key(user_id)), _REDIS_TIMEOUT_SECONDS)
        return note is not None
    except Exception:
        logger.warning("Could not read the memory forget note", exc_info=True)
        return True


def _key(user_id: str) -> str:
    return f"copilot:memory-forgot:{user_id}"
