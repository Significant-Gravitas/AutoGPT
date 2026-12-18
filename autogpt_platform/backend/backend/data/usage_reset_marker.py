"""Redis marker that tells cost recorders to reread state after a paid reset."""

from backend.data.redis_client import get_redis_async

# Longer than a recorder remembers an account's usage state.
RESET_MARK_SECONDS = 180


def usage_key_prefix(user_id: str) -> str:
    """The prefix and Redis Cluster hash tag shared by a user's counters."""
    return f"usage:v2:{{{user_id}}}"


def reset_mark_key(user_id: str) -> str:
    return f"{usage_key_prefix(user_id)}:reset-granted"


# Fixed-width components sort by week and then sequence. Delivery can be
# reordered after the database commits; an older grant must preserve the mark
# for the later one.
_MARK_RESET = """
local previous = redis.call("GET", KEYS[1])
if not previous or previous < ARGV[1] then
    redis.call("SET", KEYS[1], ARGV[1], "EX", ARGV[2])
end
"""


def reset_version(week_start: int | None, sequence: int) -> str:
    return f"v{week_start or 0:012d}:{sequence:010d}"


async def mark_reset(user_id: str, week_start: int, sequence: int) -> None:
    redis = await get_redis_async()
    await redis.eval(
        _MARK_RESET,
        1,
        reset_mark_key(user_id),
        reset_version(week_start, sequence),
        RESET_MARK_SECONDS,
    )
