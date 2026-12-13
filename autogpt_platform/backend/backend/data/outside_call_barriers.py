"""The calls that hold a live-tenancy barrier across a call outside the
database, and so keep a request's bounds when they run outside a request.

Outside a request a barrier's transaction lasts at most 30 s and waits at
most 10 s for a lock (`backend.data.tenancy.live_request_transaction`). These
calls hold their barrier while they register or remove a provider's webhook,
or ask the scheduler for a schedule. Under those bounds one could fail after
that outside call had succeeded, and a retry would then make it a second
time. So each keeps what it had before the bounds: a request's 31 minutes, no
bound on a lock wait, and no slot for a workflow lock it takes with nothing
open.

PR 4 or 5 of the per-write checks moves each one's outside call out of its
barrier, and the call then leaves this list. `outside_call_barriers_test.py`
pins the list, so none joins or leaves it unnoticed.
"""

import functools
import inspect
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, ParamSpec, TypeVar, cast

P = ParamSpec("P")
R = TypeVar("R")

ACROSS_OUTSIDE_CALLS: frozenset[str] = frozenset(
    {
        # A provider's webhook, registered, replaced or removed.
        "backend.api.features.library.triggers.setup_triggered_preset",
        "backend.api.features.library.triggers.update_triggered_preset",
        "backend.api.features.library.triggers.delete_preset_with_webhook_cleanup",
        # The scheduler, asked for the expert workflow's schedule.
        "backend.api.features.experts.scheduling.create_workflow_schedule",
    }
)

_request_bounds_kept: ContextVar[bool] = ContextVar(
    "request_bounds_kept", default=False
)


def full_name(f: Callable[..., Any]) -> str:
    return f"{f.__module__}.{f.__qualname__}"


def holds_its_barrier_across_outside_calls(f: Callable[P, R]) -> Callable[P, R]:
    """Mark *f*, one of `ACROSS_OUTSIDE_CALLS`: the barriers it opens keep a
    request's bounds while it runs.

    Raises:
        TypeError: *f* isn't on the list, or isn't a coroutine function.
    """
    if full_name(f) not in ACROSS_OUTSIDE_CALLS:
        raise TypeError(
            f"{full_name(f)} isn't in ACROSS_OUTSIDE_CALLS: move its outside "
            "call out of its barrier instead"
        )
    if not inspect.iscoroutinefunction(f):
        raise TypeError(f"{full_name(f)} isn't a coroutine function")
    call = cast(Callable[P, Awaitable[Any]], f)

    @functools.wraps(f)
    async def kept(*args: P.args, **kwargs: P.kwargs) -> Any:
        with request_bounds_kept():
            return await call(*args, **kwargs)

    return cast(Callable[P, R], kept)


@contextmanager
def request_bounds_kept() -> Iterator[None]:
    """While open, a barrier's transaction outside a request has a request's
    bounds (`keeps_request_bounds`)."""
    token = _request_bounds_kept.set(True)
    try:
        yield
    finally:
        _request_bounds_kept.reset(token)


def keeps_request_bounds() -> bool:
    """Whether this runs inside one of `ACROSS_OUTSIDE_CALLS`."""
    return _request_bounds_kept.get()


def forget_request_bounds() -> None:
    """For work that outlives the call it started in
    (`backend.data.tenancy.context_without_live_tenancy_scopes`): its barriers
    have the bounds of their own."""
    _request_bounds_kept.set(False)
