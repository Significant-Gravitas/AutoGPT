"""How many outward calls the tuned judge has let run since the person last wrote.

A wrong yes to one email is the same wrong yes to the next, so after some that are hard to
undo the person is asked, whatever the judge says. After many more of any other kind they
are too: that one stops a loop, and guards nothing else. Neither bounds what one workflow
run does by itself.
"""

import logging
from typing import Literal

from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

# So many run between two messages of the person's. A yes to the card that then asks starts
# its count again.
MOST_RUNS = 10
MOST_USES = 50
Count = Literal["ran_often", "used_often"]
# Why such a call asks instead of running; the reason code of its card.
Why = Literal["ran_often", "used_often", "uncounted"]
_MOST: dict[Count, int] = {"ran_often": MOST_RUNS, "used_often": MOST_USES}
_KEY = "copilot:gate:outward:"
_TTL_SECONDS = 7 * 24 * 60 * 60


async def one_more(session_id: str, typed: str, *, is_weighty: bool) -> Why | None:
    """Counts a call that would run, and says why it asks instead, if it does. ``typed`` is
    the digest of all that the person has typed. Where nobody can count, a call asks, as
    every outward one did before a judge decided on any."""
    count: Count = "ran_often" if is_weighty else "used_often"
    key = _key(session_id, count)
    try:
        redis = await get_redis_async()
        async with redis.pipeline(transaction=True) as pipe:
            pipe.hincrby(key, typed, 1)
            pipe.expire(key, _TTL_SECONDS)
            ran, _ = await pipe.execute()
    except Exception:
        logger.warning(f"Gate could not count what ran in {session_id}", exc_info=True)
        return "uncounted"
    return count if ran > _MOST[count] else None


async def start_again(session_id: str, code: str) -> None:
    """After a yes to a card, whose ``code`` says whether a count opened it."""
    for count in _MOST:
        if code != count:
            continue
        try:
            await (await get_redis_async()).delete(_key(session_id, count))
        except Exception:
            logger.warning(
                f"Gate could not start a count of {session_id} again", exc_info=True
            )


def _key(session_id: str, count: Count) -> str:
    return f"{_KEY}{count}:{session_id}"
