"""Where an account's erasure last stopped, for the page about erasures that
started and did not finish (`backend/monitoring/account_erasure_monitor.py`).

The request row says only that an erasure started and has not finished. An
--apply that stops at a step, from the job or the CLI, records that step and
its note here, in Redis beside the erasure's lease, and the run that finishes
the erasure clears it. A note holds counts and IDs only (`StepReport`), never
an email or a storage path, so the page can quote it. The record is a help,
never a condition: an erasure goes on when it can't be written, and the page
goes out without it when it can't be read.
"""

import logging

from redis.exceptions import RedisClusterException, RedisError

from backend.data.redis_client import get_redis, get_redis_async

STOP_KEY_PREFIX = "account_erasure:stopped_at:"
# Every run that stops writes it again, so this only ends a record no run
# comes back to, after the 30 days the erasure is promised in.
STOP_TTL_SECONDS = 30 * 24 * 60 * 60

logger = logging.getLogger(__name__)


async def record_stop(user_id: str, stop: str) -> None:
    try:
        redis = await get_redis_async()
        await redis.set(f"{STOP_KEY_PREFIX}{user_id}", stop, ex=STOP_TTL_SECONDS)
    except (RedisError, RedisClusterException, OSError) as e:
        logger.warning(
            f"Could not record where the erasure of {user_id} stopped: "
            f"{type(e).__name__}"
        )


async def clear_stop(user_id: str) -> None:
    try:
        redis = await get_redis_async()
        await redis.delete(f"{STOP_KEY_PREFIX}{user_id}")
    except (RedisError, RedisClusterException, OSError) as e:
        logger.warning(
            f"Could not clear where the erasure of {user_id} stopped: "
            f"{type(e).__name__}"
        )


def recorded_stops(user_ids: list[str]) -> dict[str, str]:
    """Where each of these accounts' erasures last stopped, for those a run
    recorded. Raises what Redis raises when it can't answer."""
    redis = get_redis()
    stops = {user_id: redis.get(f"{STOP_KEY_PREFIX}{user_id}") for user_id in user_ids}
    return {user_id: str(stop) for user_id, stop in stops.items() if stop}
