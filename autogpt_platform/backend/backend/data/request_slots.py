"""The slots for request transactions: how many one process holds open at once,
how long a request waits for one, and the metrics that show when the limit binds.

A request's live-tenancy barrier holds its transaction on the shared Prisma
pool (`backend.data.tenancy.live_request_transaction`). So a process allows
one fewer than its pool's connections, and at most 2: the queries a request
runs outside that transaction need a connection too.

A request that can't get a slot within ``LIVE_REQUEST_SLOT_WAIT_SECONDS`` is
refused with `RequestSlotUnavailableError`, which the APIs answer with 503 and
``Retry-After``. The wait had no bound before, and a request transaction's own
is 31 minutes. The slots are per event loop, which is per process, so the
bound applies to every caller there, inside a request or not.
"""

import asyncio
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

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
REQUEST_SLOT_WAIT_SECONDS = Histogram(
    "autogpt_live_request_slot_wait_seconds",
    "How long a caller waited for a request-transaction slot, refused waits "
    "included",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10],
)

_slots: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}


@asynccontextmanager
async def request_slot() -> AsyncIterator[None]:
    """Hold one of this process's request-transaction slots while open.

    Raises:
        RequestSlotUnavailableError: none came free within
            ``LIVE_REQUEST_SLOT_WAIT_SECONDS``.
    """
    slots = loop_request_slots()
    asked = time.monotonic()
    try:
        async with asyncio.timeout(LIVE_REQUEST_SLOT_WAIT_SECONDS):
            await slots.acquire()
    except TimeoutError:
        REQUEST_SLOT_WAIT_SECONDS.observe(time.monotonic() - asked)
        raise RequestSlotUnavailableError(
            f"No request transaction came free in {LIVE_REQUEST_SLOT_WAIT_SECONDS:g}s"
        ) from None
    REQUEST_SLOT_WAIT_SECONDS.observe(time.monotonic() - asked)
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
