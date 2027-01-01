"""Where an account's erasure last stopped, for the page about erasures that
started and did not finish (`backend/monitoring/account_erasure_monitor.py`).

The request row says only that an erasure started and has not finished. An
--apply that stops at a step, from the job or the CLI, records that step and
its note here, in Redis beside the erasure's lease. Each claimed --apply
clears the record first, so a run that crashes leaves none rather than an
earlier run's, which could name a step it got past. A note holds counts and
IDs only (`StepReport`), never an email or a storage path, so the page can
quote it. The record is a help, never a condition: an erasure goes on when it
can't be written, and the page goes out without it when it can't be read.
"""

import logging

from redis.exceptions import RedisClusterException, RedisError

from backend.data.redis_client import connect_once, get_redis_async

STOP_KEY_PREFIX = "account_erasure:stopped_at:"
# Every run that stops writes it again, so this only ends a record no run
# comes back to, after the 30 days the erasure is promised in.
STOP_TTL_SECONDS = 30 * 24 * 60 * 60
# The page waits this long for the records at most: one try, no retries.
READ_TIMEOUT_SECONDS = 2.0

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
    recorded, read on a client of its own with one short try, so a Redis that
    can't answer fails it at once. All of them are read in one batch, so the
    wait doesn't grow with the number of accounts. Raises what Redis raises
    then."""
    if not user_ids:
        return {}
    redis = connect_once(READ_TIMEOUT_SECONDS)
    try:
        stops = redis.mget_nonatomic(
            [f"{STOP_KEY_PREFIX}{user_id}" for user_id in user_ids]
        )
    finally:
        redis.close()
    return {user_id: str(stop) for user_id, stop in zip(user_ids, stops) if stop}
