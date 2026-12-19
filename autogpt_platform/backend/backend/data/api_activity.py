"""Each account's authenticated API requests per UTC day, counted in Redis for
the daily report of what accounts without an active plan did.

One sorted set per API surface per day, scored by request count, and another
holding only the requests an account made while it had no plan. A request only
adds to this process's tally; a background task writes the tally to Redis every
few seconds while there is something to write, reading each account's plan as
it does. So the request path never touches Redis or the database, and a slow or
unreachable one costs counts, never requests. A plan read is reused for
`_PLAN_CACHE_SECONDS`, so a request counts under its account's plan as of at
most that long before it was written.
"""

import asyncio
import logging
import math
import threading
import time
from asyncio import sleep
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel

from backend.copilot.rate_limit import is_user_paywalled
from backend.data.redis_client import get_redis_async
from backend.util.cache import cached
from backend.util.platform_payment import is_platform_payment_enabled
from backend.util.settings import Config

logger = logging.getLogger(__name__)
config = Config()

APISurface = Literal["internal", "external"]
_SURFACES: tuple[APISurface, ...] = ("internal", "external")

# Outlives the day it counts and the report that reads it the next morning.
_KEY_TTL_SECONDS = 3 * 24 * 60 * 60
_FLUSH_INTERVAL_SECONDS = 10.0
_FLUSH_TIMEOUT_SECONDS = 2.0
_FAILURE_LOG_INTERVAL_SECONDS = 60
_PLAN_CACHE_SECONDS = 300
_PLAN_LOOKUP_TIMEOUT_SECONDS = 5.0


class APIRequestCounts(BaseModel):
    internal: int = 0
    external: int = 0

    @property
    def total(self) -> int:
        return self.internal + self.external


def record_api_request(user_id: str, surface: APISurface) -> None:
    """Add one authenticated request to this process's tally, without waiting."""
    if not no_plan_report_enabled():
        return
    _tally.add(_day_key(surface, datetime.now(UTC).date()), user_id)


def no_plan_report_enabled() -> bool:
    """Whether requests are counted and the daily report runs: only where an
    account can be without a plan, which needs platform payment on."""
    return config.no_plan_activity_report_enabled and is_platform_payment_enabled()


async def flush() -> None:
    """Write this process's tally to Redis now, as its flusher does on its own."""
    await _tally.flush()


async def find_busy_accounts(
    day: date, min_requests: int
) -> dict[str, APIRequestCounts]:
    """The accounts whose requests on `day` made without a plan, both surfaces
    together, reached `min_requests`; with the counts of those requests."""
    redis = await get_redis_async()
    # A total at the threshold is at least half of it on one surface.
    floor = math.ceil(min_requests / 2)
    candidates: set[str] = set()
    for surface in _SURFACES:
        key = _without_plan_key(_day_key(surface, day))
        members = await redis.zrangebyscore(key, floor, "+inf")
        candidates.update(str(member) for member in members)
    counts = await get_request_counts(day, sorted(candidates), without_plan=True)
    return {
        user_id: count
        for user_id, count in counts.items()
        if count.total >= min_requests
    }


async def get_request_counts(
    day: date, user_ids: list[str], *, without_plan: bool = False
) -> dict[str, APIRequestCounts]:
    """Each account's requests on `day`, or only those it made without a plan."""
    if not user_ids:
        return {}

    def key(surface: APISurface) -> str:
        day_key = _day_key(surface, day)
        return _without_plan_key(day_key) if without_plan else day_key

    redis = await get_redis_async()
    internal = await redis.zmscore(key("internal"), user_ids)
    external = await redis.zmscore(key("external"), user_ids)
    return {
        user_id: APIRequestCounts(internal=int(i or 0), external=int(e or 0))
        for user_id, i, e in zip(user_ids, internal, external)
    }


async def find_accounts_without_a_plan(user_ids: set[str]) -> set[str]:
    """The accounts the paywall refuses now. One whose plan can't be read in
    time counts as having one: an alert must not name an account it can't."""
    return await _refused_by(is_user_paywalled, user_ids)


async def _refused_by(
    paywalled: Callable[[str], Awaitable[bool]], user_ids: set[str]
) -> set[str]:
    ids = sorted(user_ids)
    refused = await asyncio.gather(*(_refused(paywalled, uid) for uid in ids))
    return {user_id for user_id, no_plan in zip(ids, refused) if no_plan}


async def _refused(paywalled: Callable[[str], Awaitable[bool]], user_id: str) -> bool:
    try:
        return await asyncio.wait_for(paywalled(user_id), _PLAN_LOOKUP_TIMEOUT_SECONDS)
    except Exception as e:
        _plan_failures.record(e)
        return False


@cached(maxsize=10_000, ttl_seconds=_PLAN_CACHE_SECONDS)
async def _is_paywalled(user_id: str) -> bool:
    return await is_user_paywalled(user_id)


async def _write(counts: dict[tuple[str, str], int], without_plan: set[str]) -> None:
    redis = await get_redis_async()
    # Not MULTI/EXEC, which costs ~0.6 ms of CPU on the cluster client; a key
    # a failed write leaves without its TTL gets one from the next flush.
    pipe = redis.pipeline(transaction=False)
    keys: set[str] = set()
    for (key, user_id), amount in counts.items():
        written = [key, _without_plan_key(key)] if user_id in without_plan else [key]
        for each in written:
            pipe.zincrby(each, amount, user_id)
        keys.update(written)
    for key in keys:
        pipe.expire(key, _KEY_TTL_SECONDS)
    await pipe.execute()


def _day_key(surface: APISurface, day: date) -> str:
    return f"api_requests:{surface}:{day.isoformat()}"


def _without_plan_key(day_key: str) -> str:
    return f"without_plan:{day_key}"


class _Tally:
    """This process's counts not yet written, and the task that writes them."""

    def __init__(self):
        # Test clients serve requests from threads of their own.
        self._lock = threading.Lock()
        self._counts: Counter[tuple[str, str]] = Counter()
        self._flusher: asyncio.Task[None] | None = None

    def add(self, key: str, user_id: str) -> None:
        with self._lock:
            self._counts[(key, user_id)] += 1
        loop = asyncio.get_running_loop()
        flusher = self._flusher
        if flusher is None or flusher.done() or flusher.get_loop() is not loop:
            self._flusher = loop.create_task(self._flush_periodically())

    async def flush(self) -> bool:
        """Whether there was anything to write. A failed write drops the counts
        it carried."""
        with self._lock:
            counts, self._counts = self._counts, Counter()
        if not counts:
            return False
        without_plan = await _refused_by(
            _is_paywalled, {user_id for _, user_id in counts}
        )
        try:
            await asyncio.wait_for(
                _write(dict(counts), without_plan), _FLUSH_TIMEOUT_SECONDS
            )
        except Exception as e:
            _failures.record(e)
        return True

    async def _flush_periodically(self) -> None:
        # Ends once idle; `add` starts the next. Looping forever on the shared
        # `asyncio.sleep`, a test's mock of it froze the whole event loop.
        while True:
            await sleep(_FLUSH_INTERVAL_SECONDS)
            if not await self.flush():
                return


class _FailureLog:
    """One warning a minute while something fails, saying how many it held back."""

    def __init__(self, what: str):
        self.what = what
        self.logged_at = -math.inf
        self.held_back = 0

    def record(self, error: Exception) -> None:
        now = time.monotonic()
        if now - self.logged_at < _FAILURE_LOG_INTERVAL_SECONDS:
            self.held_back += 1
            return
        logger.warning(
            f"{self.what} ({self.held_back} more failures since the last warning): "
            f"{error!r}"
        )
        self.logged_at, self.held_back = now, 0


_tally = _Tally()
_failures = _FailureLog("Writing API request counts to Redis failed, dropping them")
_plan_failures = _FailureLog(
    "Reading an account's plan failed, counting its requests as made with one"
)
