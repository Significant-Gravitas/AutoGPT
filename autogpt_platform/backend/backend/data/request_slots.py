"""The slots for request transactions: how many one process holds open at once,
how long a request waits for one, and the metrics that show when the limit binds.

A request's live-tenancy barrier holds its transaction on the shared Prisma
pool (`backend.data.tenancy.live_request_transaction`). So a process allows
one fewer than its pool's connections, and at most 2: the queries a request
runs outside that transaction need a connection too.

Inside a request to the REST or External API (`bounded_slot_waits`, set for
each one by `backend.api.middleware.request_slots`), a wait for a slot that
lasts ``LIVE_REQUEST_SLOT_WAIT_SECONDS`` is refused with
`RequestSlotUnavailableError`, which the APIs answer with 503 and
``Retry-After``; the caller hasn't acted yet and can ask again. Every other
wait has no bound: work outside a request, such as the database manager's for
a scheduled run, has no one to retry it, and neither has the access check a
route makes after it has acted (run a block and charged for it, stored a
file), which waits inside `completion_check`.
"""

import asyncio
import os
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar

from prometheus_client import Gauge, Histogram

from backend.util.exceptions import RequestSlotUnavailableError

LIVE_REQUEST_TRANSACTION_LIMIT = max(
    1, min(2, int(os.getenv("DB_CONNECTION_LIMIT") or 5) - 1)
)
LIVE_REQUEST_SLOT_WAIT_SECONDS = 10.0

REQUEST_SLOTS_IN_USE = Gauge(
    "autogpt_live_request_slots_in_use",
    "Request-transaction slots held in this process",
)
# outcome is "granted" or "refused". A refused wait lasts the whole bound, so
# its samples land in the top bucket; read the wait's p95 from granted ones.
REQUEST_SLOT_WAIT_SECONDS = Histogram(
    "autogpt_live_request_slot_wait_seconds",
    "How long a caller waited for a request-transaction slot",
    labelnames=["outcome"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10],
)

_slots: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}
_wait_bounded: ContextVar[bool] = ContextVar("request_slot_wait_bounded", default=False)


@contextmanager
def bounded_slot_waits() -> Iterator[None]:
    """Refuse a wait for a slot that lasts the bound, inside this block: for a
    request to the API, which hasn't acted yet and can be asked to retry."""
    token = _wait_bounded.set(True)
    try:
        yield
    finally:
        _wait_bounded.reset(token)


def forget_wait_bound() -> None:
    """For work that outlives the request it started in: its waits have no
    bound (`backend.data.tenancy.context_without_live_tenancy_scopes`)."""
    _wait_bounded.set(False)


@contextmanager
def completion_check() -> Iterator[None]:
    """Wait for a slot without the bound inside this block: for the access
    check after a route has acted, where a refusal to retry would repeat what
    it did."""
    token = _wait_bounded.set(False)
    try:
        yield
    finally:
        _wait_bounded.reset(token)


@asynccontextmanager
async def request_slot() -> AsyncIterator[None]:
    """Hold one of this process's request-transaction slots while open.

    Raises:
        RequestSlotUnavailableError: inside `bounded_slot_waits`, none came
            free within ``LIVE_REQUEST_SLOT_WAIT_SECONDS``.
    """
    slots = loop_request_slots()
    bound = LIVE_REQUEST_SLOT_WAIT_SECONDS if _wait_bounded.get() else None
    asked = time.monotonic()
    try:
        async with asyncio.timeout(bound):
            await slots.acquire()
    except TimeoutError:
        REQUEST_SLOT_WAIT_SECONDS.labels(outcome="refused").observe(
            time.monotonic() - asked
        )
        raise RequestSlotUnavailableError(
            f"No request transaction came free in {LIVE_REQUEST_SLOT_WAIT_SECONDS:g}s"
        ) from None
    REQUEST_SLOT_WAIT_SECONDS.labels(outcome="granted").observe(
        time.monotonic() - asked
    )
    REQUEST_SLOTS_IN_USE.inc()
    try:
        yield
    finally:
        REQUEST_SLOTS_IN_USE.dec()
        slots.release()


def loop_request_slots() -> asyncio.Semaphore:
    """The running event loop's slots, made on first use."""
    loop = asyncio.get_running_loop()
    slots = _slots.get(loop)
    if slots is None:
        slots = asyncio.Semaphore(LIVE_REQUEST_TRANSACTION_LIMIT)
        _slots[loop] = slots
    return slots
