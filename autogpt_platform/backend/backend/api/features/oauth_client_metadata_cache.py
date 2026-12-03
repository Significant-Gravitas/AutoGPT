"""How long a client's metadata document, or its refusal, stands before the
document is fetched again: markers in Redis, keyed by a hash of the client ID.
When Redis can't answer, the document is fetched again."""

import asyncio
import hashlib
import logging
from typing import Optional

from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

REDIS_TIMEOUT_SECONDS = 2


async def still_fresh(client_id: str) -> bool:
    """Whether the stored copy of the document is recent enough to use."""
    try:
        redis = await get_redis_async()
        return bool(
            await asyncio.wait_for(
                redis.exists(_key("fresh", client_id)), timeout=REDIS_TIMEOUT_SECONDS
            )
        )
    except Exception as e:
        logger.warning(f"Couldn't read a client metadata document's freshness: {e}")
        return False


async def mark_fresh(client_id: str, seconds: int) -> None:
    await _set(_key("fresh", client_id), "1", seconds)


async def recent_refusal(client_id: str) -> Optional[str]:
    """Why the document was refused within the last few minutes, if it was,
    so it isn't fetched again for each request until then."""
    try:
        redis = await get_redis_async()
        reason = await asyncio.wait_for(
            redis.get(_key("refused", client_id)), timeout=REDIS_TIMEOUT_SECONDS
        )
    except Exception as e:
        logger.warning(f"Couldn't read a client metadata document's refusal: {e}")
        return None
    # The client decodes replies, but its types allow bytes.
    return reason.decode() if isinstance(reason, bytes) else reason


async def remember_refusal(client_id: str, reason: str, seconds: int) -> None:
    await _set(_key("refused", client_id), reason, seconds)


def _key(kind: str, client_id: str) -> str:
    return f"oauth:cimd:{kind}:{hashlib.sha256(client_id.encode()).hexdigest()}"


async def _set(key: str, value: str, seconds: int) -> None:
    try:
        redis = await get_redis_async()
        await asyncio.wait_for(
            redis.set(key, value, ex=seconds), timeout=REDIS_TIMEOUT_SECONDS
        )
    except Exception as e:
        logger.warning(f"Couldn't record a client metadata document's state: {e}")
