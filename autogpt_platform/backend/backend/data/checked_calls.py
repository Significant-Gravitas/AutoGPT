"""Whether this runs inside a write the database manager checks in its call
(`backend.data.scoped_writes.checked_in_call`): the one place the rule's own
behaviour applies.

There, outside a request, a barrier reads the caller's membership first and
takes no lock in the caller's own personal scope, its transaction lasts at
most 30 s and waits at most 10 s for a lock, and a workflow lock taken with
nothing open takes a slot (`backend.data.tenancy`). Every other barrier call
keeps the locks and the bounds it has always had, so a call site takes these
on only when its writes move onto the check.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_checked_call: ContextVar[bool] = ContextVar("checked_call", default=False)


@contextmanager
def checking_in_call() -> Iterator[None]:
    """While open, the barriers this call opens follow the rule's own
    behaviour (`in_a_checked_call`)."""
    token = _checked_call.set(True)
    try:
        yield
    finally:
        _checked_call.reset(token)


def in_a_checked_call() -> bool:
    """Whether this runs inside a checked write (`checking_in_call`)."""
    return _checked_call.get()


def forget_checked_call() -> None:
    """For work that outlives the call it started in
    (`backend.data.tenancy.context_without_live_tenancy_scopes`): its barriers
    keep what any other call's keep."""
    _checked_call.set(False)
