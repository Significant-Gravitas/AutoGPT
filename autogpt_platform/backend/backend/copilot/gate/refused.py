"""The calls that the tuned judge sent back to the assistant with no card (``deciding``),
kept for each chat: the same one is not judged again before the person has said anything.

Each by its review id, which is another for other arguments, another tool or another
person. Nothing of the call itself is kept.
"""

import logging

from pydantic import BaseModel, ConfigDict, ValidationError

from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

_KEY = "copilot:gate:refused:"
_TTL_SECONDS = 7 * 24 * 60 * 60


class Refusal(BaseModel):
    model_config = ConfigDict(frozen=True)

    # How many messages the person had typed when it was judged.
    typed: int
    # How often it was sent back.
    times: int = 1


async def earlier(session_id: str, review_id: str) -> Refusal | None:
    """The last time this call was sent back. None also where that cannot be read: it is
    then judged like any other."""
    try:
        redis = await get_redis_async()
        kept = await redis.hget(_KEY + session_id, review_id)
        return None if kept is None else Refusal.model_validate_json(kept)
    except ValidationError:
        return None
    except Exception:
        logger.warning(
            f"Gate could not read what was sent back in {session_id}", exc_info=True
        )
        return None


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
