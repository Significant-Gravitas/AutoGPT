"""Whether this runs inside a write the database manager checks in its call
(`backend.data.scoped_writes.checked_in_call`): the one place the rule's own
behaviour applies.

There, outside a request, a barrier reads the caller's membership first and
takes no lock in the caller's own personal scope, its transaction lasts at
most 30 s and waits at most 10 s for a lock, and a workflow lock taken with
nothing open takes a slot (`backend.data.tenancy`). Every other barrier call
keeps the locks and the bounds it has always had, so a call site takes these
on only when its writes move onto the check.

Slow work outside the database that a checked write starts, such as charging
a card, waits until the barrier has let go (`after_the_check`): inside it, it
would run against those bounds.
"""

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

AfterTheCheck = list[Callable[[], Awaitable[None]]]

_checked_call: ContextVar[bool] = ContextVar("checked_call", default=False)
_after_the_check: ContextVar[AfterTheCheck | None] = ContextVar(
    "after_the_check", default=None
)


@contextmanager
def checking_in_call() -> Iterator[AfterTheCheck]:
    """While open, the barriers this call opens follow the rule's own
    behaviour (`in_a_checked_call`). Yields the work the call put off until
    its barrier has let go (`after_the_check`), for the caller to run then,
    on the write's own task, once this has closed."""
    after: AfterTheCheck = []
    token = _checked_call.set(True)
    after_token = _after_the_check.set(after)
    try:
        yield after
    finally:
        _after_the_check.reset(after_token)
        _checked_call.reset(token)


def in_a_checked_call() -> bool:
    """Whether this runs inside a checked write (`checking_in_call`)."""
    return _checked_call.get()


async def after_the_check(work: Callable[[], Awaitable[None]]) -> None:
    """Run *work*, slow work outside the database, once the checked write this
    runs in has let go of its barrier, before its call returns; anywhere else,
    now. Put off, it runs as any other call's work, not as a checked write,
    and its failure is logged rather than the write's."""
    pending = _after_the_check.get()
    if pending is None:
        await work()
        return
    pending.append(work)


def forget_checked_call() -> None:
    """For work that outlives the call it started in
    (`backend.data.tenancy.context_without_live_tenancy_scopes`): its barriers
    keep what any other call's keep, and nothing it starts waits for that
    call's barrier."""
    _checked_call.set(False)
    _after_the_check.set(None)
