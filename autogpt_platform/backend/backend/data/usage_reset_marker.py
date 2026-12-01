"""Redis marker that tells cost recorders to reread state after a paid reset."""

from backend.data.redis_client import get_redis_async

# Longer than a recorder remembers an account's usage state.
RESET_MARK_SECONDS = 180


def reset_mark_key(user_id: str) -> str:
    return f"usage:v2:{{{user_id}}}:reset-granted"


async def mark_reset(user_id: str) -> None:
    redis = await get_redis_async()
    await redis.set(reset_mark_key(user_id), "1", ex=RESET_MARK_SECONDS)
