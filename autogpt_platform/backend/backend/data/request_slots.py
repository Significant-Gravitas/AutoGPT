"""The slots for request transactions: how many one process holds open at once,
how long a request waits for one, and the metrics that show when the limit binds.

A request's live-tenancy barrier holds its transaction on the shared Prisma
pool (`backend.data.tenancy.live_request_transaction`). So a process allows
one fewer than its pool's connections, and at most 2: the queries a request
runs outside that transaction need a connection too.

Two waits are bounded. The check that admits a request: the live auth
dependencies (`backend.api.live_auth`) and the External API's check of a key
or token (`backend.api.external.middleware`), before the handler has done
anything. And a checked write outside a request (`backend.data.checked_calls`),
whose clients ask again: without a bound, a write's resend would queue behind
its own first send. If no slot comes free within
``LIVE_REQUEST_SLOT_WAIT_SECONDS`` there, the request is refused with
`RequestSlotUnavailableError`, which the APIs answer with 503 and
``Retry-After``, and the checked write is answered busy as a lock wait is
(`backend.data.tenancy._slot_answered_busy`), which its clients ask again on.
Every other wait has no bound: a check after a handler has acted, a webhook's
trigger, or other work outside a request would be refused after doing
something no one would retry.

One request holds one slot at most: the tasks it starts share its transaction
rather than ask for slots of their own (`backend.data.tenancy`). A task that
asks for a slot while its request holds one (`nested_slot_wait`) could wait for
the request's own slot, which waits for it, so two such requests at once would
wait on each other for good. Production counts it; the backend's tests and CI's
journeys refuse it (``FAIL_NESTED_REQUEST_SLOT_WAITS``). A task that outlives
the request's transaction while it shares it (`request_transaction_ended`) is
counted and refused everywhere: work that outlives the request starts without
it. A task still inside a barrier on that transaction when the request ends it
is cancelled and waited for first, for at most
``LIVE_REQUEST_JOINED_TASKS_WAIT_SECONDS`` (`joined_tasks_ended`), and counted
the same way: its locks go with the transaction.
"""

import asyncio
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from prometheus_client import Counter, Gauge, Histogram

from backend.util.exceptions import RequestSlotUnavailableError

logger = logging.getLogger(__name__)

LIVE_REQUEST_TRANSACTION_LIMIT = max(
    1, min(2, int(os.getenv("DB_CONNECTION_LIMIT") or 5) - 1)
)
LIVE_REQUEST_SLOT_WAIT_SECONDS = 10.0
# How long a request, ending its transaction, waits for the tasks it cancelled
# there and for a turn under way. One that ignores its cancel stays running,
# and the request ends its transaction without it.
LIVE_REQUEST_JOINED_TASKS_WAIT_SECONDS = 5.0
FAIL_NESTED_SLOT_WAITS = os.getenv("FAIL_NESTED_REQUEST_SLOT_WAITS") == "true"
"""Refuse a nested wait (`nested_slot_wait`) instead of only counting it."""

REQUEST_SLOTS_IN_USE = Gauge(
    "autogpt_live_request_slots_in_use",
    "Request-transaction slots held in this process",
)
# outcome is "granted" or "refused". A refused wait lasts the whole bound, so
# it lands past the top bucket, in +Inf; read the wait's p95 from granted ones.
REQUEST_SLOT_WAIT_SECONDS = Histogram(
    "autogpt_live_request_slot_wait_seconds",
    "How long a caller waited for a request-transaction slot",
    labelnames=["outcome"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10],
)
_GRANTED_WAIT_SECONDS = REQUEST_SLOT_WAIT_SECONDS.labels(outcome="granted")
_REFUSED_WAIT_SECONDS = REQUEST_SLOT_WAIT_SECONDS.labels(outcome="refused")
# No alert reads these yet: they are the production side of the checks the
# tests make. Each is logged with the task and its stack, to trace it.
REQUEST_SLOT_NESTED_WAITS = Counter(
    "autogpt_live_request_slot_nested_waits",
    "Times a task asked for a request-transaction slot while its request held one",
)
REQUEST_TRANSACTIONS_OUTLIVED = Counter(
    "autogpt_live_request_transactions_outlived",
    "Tasks a request started that outlived its transaction, by outcome: "
    "refused (used it after it ended), cancelled (were in a barrier on it as "
    "it ended, and ended when cancelled), unfinished (ignored that cancel; "
    "the request ended its transaction without them)",
    labelnames=["outcome"],
)

_slots: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}


class NestedRequestSlotWait(RuntimeError):
    """A task asked for a request slot while its request already held one."""


class RequestTransactionEnded(RuntimeError):
    """A task the request started used the request's transaction after it
    ended."""


def nested_slot_wait() -> None:
    """Report a task about to ask for a request slot while its request holds
    one on a transaction the task can't share: counted, and refused where
    ``FAIL_NESTED_REQUEST_SLOT_WAITS`` is on.

    Raises:
        NestedRequestSlotWait: ``FAIL_NESTED_REQUEST_SLOT_WAITS`` is on.
    """
    REQUEST_SLOT_NESTED_WAITS.inc()
    detail = f"Task {_task_name()} asked for a request slot while its request held one"
    if FAIL_NESTED_SLOT_WAITS:
        raise NestedRequestSlotWait(detail)
    logger.warning(detail, stack_info=True)


def request_transaction_ended(*, counted: bool = False) -> None:
    """Report a task the request started, still in a barrier on the request's
    transaction after the request ended it: counted, unless the request
    *counted* it already as it ended, and refused, as its statements have no
    transaction to run in. Work that outlives the request starts from
    `backend.data.tenancy.context_without_live_tenancy_scopes`.

    Raises:
        RequestTransactionEnded: always.
    """
    if not counted:
        REQUEST_TRANSACTIONS_OUTLIVED.labels(outcome="refused").inc()
    detail = (
        f"Task {_task_name()} used its request's transaction after the request "
        "ended it; work that outlives the request starts from "
        "context_without_live_tenancy_scopes()"
    )
    logger.warning(detail, stack_info=True)
    raise RequestTransactionEnded(detail)


def joined_tasks_ended(cancelled: list[str], unfinished: list[str]) -> None:
    """Report tasks the request started that were still inside a barrier on
    the request's transaction as the request ended it, which it cancelled and
    waited for: *cancelled* ended in time, *unfinished* didn't, and the request
    ends its transaction without them. Each is counted once, by outcome."""
    if cancelled:
        REQUEST_TRANSACTIONS_OUTLIVED.labels(outcome="cancelled").inc(len(cancelled))
        logger.warning(
            f"Cancelled {len(cancelled)} task(s) still in a barrier on their "
            f"request's transaction as the request ended it: {', '.join(cancelled)}",
            stack_info=True,
        )
    if unfinished:
        REQUEST_TRANSACTIONS_OUTLIVED.labels(outcome="unfinished").inc(len(unfinished))
        logger.warning(
            f"{len(unfinished)} task(s) still running "
            f"{LIVE_REQUEST_JOINED_TASKS_WAIT_SECONDS:g}s after their request "
            "cancelled them, in a barrier on its transaction; the request ends "
            f"it without them: {', '.join(unfinished)}",
            stack_info=True,
        )


def _task_name() -> str:
    task = asyncio.current_task()
    return task.get_name() if task is not None else "(no task)"


@asynccontextmanager
async def request_slot(*, bounded_wait: bool = False) -> AsyncIterator[None]:
    """Hold one of this process's request-transaction slots while open.

    Args:
        bounded_wait: refuse the wait after ``LIVE_REQUEST_SLOT_WAIT_SECONDS``;
            only for the check that admits a request.

    Raises:
        RequestSlotUnavailableError: a bounded wait found no slot.
    """
    slots = loop_request_slots()
    asked = time.monotonic()
    try:
        async with asyncio.timeout(
            LIVE_REQUEST_SLOT_WAIT_SECONDS if bounded_wait else None
        ):
            await slots.acquire()
    except TimeoutError:
        _REFUSED_WAIT_SECONDS.observe(time.monotonic() - asked)
        raise RequestSlotUnavailableError(
            f"No request transaction came free in {LIVE_REQUEST_SLOT_WAIT_SECONDS:g}s"
        ) from None
    _GRANTED_WAIT_SECONDS.observe(time.monotonic() - asked)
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
