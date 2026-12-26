"""The calls that the tuned judge sent back to the assistant with no card (``deciding``),
kept for each chat: the same one is not judged again until the person has typed something
or a file it runs has changed.

Each by its review id, which is another for other arguments, another tool or another
person. What was typed and what the call runs are kept only as digests.
"""

import hashlib
import json
import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

_KEY = "copilot:gate:refused:"
_TTL_SECONDS = 7 * 24 * 60 * 60


class Refusal(BaseModel):
    model_config = ConfigDict(frozen=True)

    # What it was judged by: a digest of all that the person had typed, and one of the
    # call with the text of the files it runs.
    typed: str
    call: str
    # How often it was sent back.
    times: int = 1


def digest(judged_by: Any) -> str:
    return hashlib.sha256(json.dumps(judged_by, sort_keys=True).encode()).hexdigest()


async def earlier(session_id: str, review_id: str) -> Refusal | None:
    """The last time this call was sent back. None also where that cannot be read: it is
    then judged like any other."""
    try:
        redis = await get_redis_async()
        kept = await redis.hget(_KEY + session_id, review_id)
    except Exception:
        logger.warning(
            f"Gate could not read what was sent back in {session_id}", exc_info=True
        )
        return None
    return None if kept is None else _read(kept)


async def tries(session_id: str, typed: str) -> int:
    """How often calls were sent back since the person last typed, which ``typed`` is the
    digest of. Zero where that cannot be read."""
    try:
        redis = await get_redis_async()
        kept = await redis.hgetall(_KEY + session_id)
    except Exception:
        logger.warning(
            f"Gate could not count what was sent back in {session_id}", exc_info=True
        )
        return 0
    refusals = [_read(value) for value in kept.values()]
    return sum(
        refusal.times for refusal in refusals if refusal and refusal.typed == typed
    )


async def remember(session_id: str, review_id: str, refusal: Refusal) -> None:
    key = _KEY + session_id
    try:
        redis = await get_redis_async()
        async with redis.pipeline(transaction=True) as pipe:
            pipe.hset(key, review_id, refusal.model_dump_json())
            pipe.expire(key, _TTL_SECONDS)
            await pipe.execute()
    except Exception:
        logger.warning(
            f"Gate could not keep what was sent back in {session_id}", exc_info=True
        )


def _read(kept: str | bytes) -> Refusal | None:
    """None for one that another version of this wrote."""
    try:
        return Refusal.model_validate_json(kept)
    except ValidationError:
        return None
