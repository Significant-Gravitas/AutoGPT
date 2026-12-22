"""Whether the person is using the web app right now, so a phone push can wait.

Each web tab the person is using (shown, focused, touched in the last few
minutes) reports itself about once a minute, and reports again when it is hidden.
A sorted set per person holds each tab's last report; a tab that stops
reporting falls out after PRESENCE_TTL.
"""

import logging
import time
from datetime import timedelta

from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

# A little over two of the web app's report intervals, so one late report
# does not count the tab as gone.
PRESENCE_TTL = timedelta(seconds=150)


async def report_web_tab(user_id: str, tab_id: str, active: bool) -> None:
    """Record that one of the person's tabs is in use, or no longer is."""
    redis = await get_redis_async()
    key = _key(user_id)
    if not active:
        await redis.zrem(key, tab_id)
        return
    now = time.time()
    pipeline = redis.pipeline(transaction=True)
    # Tabs closed without saying so would pile up in a key that never expires.
    pipeline.zremrangebyscore(key, "-inf", now - PRESENCE_TTL.total_seconds())
    pipeline.zadd(key, {tab_id: now})
    pipeline.expire(key, int(PRESENCE_TTL.total_seconds()))
    await pipeline.execute()


async def is_active_on_web(user_id: str) -> bool:
    """Whether a tab of the person's reported itself in use within PRESENCE_TTL.

    A failed read answers False: the phone then rings as it always did.
    """
    try:
        redis = await get_redis_async()
        since = time.time() - PRESENCE_TTL.total_seconds()
        return await redis.zcount(_key(user_id), since, "+inf") > 0
    except Exception:
        logger.warning(f"Could not read web presence for user {user_id}", exc_info=True)
        return False


def _key(user_id: str) -> str:
    return f"push:web_presence:{user_id}"
