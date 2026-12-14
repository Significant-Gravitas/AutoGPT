"""Whether this runs inside a write the database manager checks in its call
(`backend.data.scoped_writes.checked_in_call`): the one place the rule's own
behaviour applies.

There, outside a request, a barrier reads the caller's membership first and
takes no lock in the caller's own personal scope, its transaction lasts at
most 30 s and waits at most 10 s for a lock, and a workflow lock taken with
nothing open takes a slot (`backend.data.tenancy`). Every other barrier call
keeps the locks and the bounds it has always had, so a call site takes these
on only when its writes move onto the check.

There too, a transaction the call opens that was never handed out for data
can't fail the call once the work it guarded has returned: what that work
wrote committed on its own connections. A failure ending it is recorded on
the call instead (`transaction_overran`), which logs and counts it.

Slow work outside the database that a checked write starts, such as charging
a card, waits until the barrier has let go (`after_the_check`): inside it, it
would run against those bounds.
"""

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class CheckedCall:
    """A checked write's call while it runs: the work it put off until its
    barrier has let go (`after_the_check`), and the failures that ended its
    transactions after the work they guarded had returned
    (`transaction_overran`)."""

    __slots__ = ("after", "overruns")

    def __init__(self) -> None:
        self.after: list[Callable[[], Awaitable[None]]] = []
        self.overruns: list[Exception] = []


_checked_call: ContextVar[CheckedCall | None] = ContextVar("checked_call", default=None)


@contextmanager
def checking_in_call() -> Iterator[CheckedCall]:
    """While open, the barriers this call opens follow the rule's own
    behaviour (`in_a_checked_call`). Yields the call: the caller runs the
    work it put off once this has closed, on the write's own task, and logs
    and counts its overruns."""
    call = CheckedCall()
    token = _checked_call.set(call)
    try:
        yield call
    finally:
        _checked_call.reset(token)


def in_a_checked_call() -> bool:
    """Whether this runs inside a checked write (`checking_in_call`)."""
    return _checked_call.get() is not None


async def after_the_check(work: Callable[[], Awaitable[None]]) -> None:
    """Run *work*, slow work outside the database, once the checked write this
    runs in has let go of its barrier, before its call returns; anywhere else,
    now. Put off, it runs as any other call's work, not as a checked write,
    and its failure is logged rather than the write's."""
    call = _checked_call.get()
    if call is None:
        await work()
        return
    call.after.append(work)


def transaction_overran(error: Exception) -> None:
    """Record *error* on the checked write this runs in: it ended one of the
    write's transactions after the work that transaction guarded had
    returned (`backend.data.tenancy.live_request_transaction`). The write's
    call logs and counts it, and answers.

    Raises:
        RuntimeError: this runs in no checked write, so nothing would answer
            for the work and the failure would go unrecorded.
    """
    call = _checked_call.get()
    if call is None:
        raise RuntimeError("Only a checked write records an overrun") from error
    call.overruns.append(error)


def forget_checked_call() -> None:
    """For work that outlives the call it started in
    (`backend.data.tenancy.context_without_live_tenancy_scopes`): its barriers
    keep what any other call's keep, and nothing it starts waits for that
    call's barrier."""
    _checked_call.set(None)
