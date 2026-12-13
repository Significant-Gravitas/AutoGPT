"""The rule for a write the database manager makes for someone: take the
scope's locks, check the caller's access and write, all inside the call that
writes, then let go. Nothing is held between calls, so no replica keeps
anything for a caller, and any replica answers any call.

A write on the database manager's list (`backend.data.db_manager.SCOPED_WRITES`)
whose call names a scope (`backend.data.acting_for`) runs inside
`live_resource_access_barrier` for it (`checked_in_call`): the shared side of
the scope's locks and a read of the caller's membership under them, in a
transaction held while the write runs and ended with the call. A membership,
role, team or org change takes the exclusive side, so it waits only for the
writes under way, and a write that comes after it reads its result and is
refused (`ScopedWriteRefused`). A personal org's owner at its home or in its
default team takes no lock: no change can end their access there
(`backend.data.tenancy._live_context_barrier`).

A write commits on its own connection unless the barrier's transaction is
handed out for data while it runs, to code that may write through it
(`backend.data.tenancy.transaction_handed_out_for_data`). A barrier inside the
write that borrows the transaction only for its locks, as a workflow's
attachment barrier does, doesn't count: what it guards still commits on its
own connection (`backend.data.tenancy.Borrow`). So unless the transaction was
handed out for data, the write has happened once it returns, and a failure
ending the barrier after that, as when the barrier's transaction outlived its
bound and was rolled back under the write, is logged and counted
(``overran``) rather than answered: the client would send the write again. A
write that outlives the bound has had its locks let go before it commits, so
a change can land first; that window is counted, not prevented. If the
transaction was handed out for data, what the write may have written through
it ended with it, so the failure is the call's.

That behaviour, and the bounds on its transaction (30 s, and 10 s per lock
wait), are the checked write's own (`backend.data.checked_calls`): every other
barrier call keeps what it has always had. A write that names a scope takes
them on, so whatever it waits on inside its barrier has to fit them.

A call that names no scope is let through and counted: a close-out write, such
as a run's final status or a refund, which lands whatever the caller's access
is by then, or a caller that names no scope yet.
"""

import functools
import inspect
import logging
from collections.abc import Awaitable, Callable
from typing import Any, ParamSpec, TypeVar, cast

from prometheus_client import Counter

from backend.data.acting_for import call_scope
from backend.data.checked_calls import checking_in_call
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.tenancy import (
    live_resource_access_barrier,
    transaction_handed_out_for_data,
)
from backend.util.exceptions import NotAuthorizedError

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

# Nothing alerts on these yet. "unscoped" falls as each caller starts naming
# the scope it writes for; "refused" is a write stopped by a removal;
# "no_org" is a scope with no organization, which no change can end, so
# nothing was checked; "overran" is a checked write that was written but
# whose barrier failed to end, also counted as checked, and logged as an error.
SCOPED_WRITE_CALLS = Counter(
    "autogpt_scoped_write_calls",
    "Calls to a database manager write checked in the call that makes it, by "
    "method and outcome: checked (allowed), refused, no_org (a scope with no "
    "organization, let through unchecked), overran (allowed and written, then "
    "ending the check failed), or unscoped (no scope named: a close-out write, "
    "or a caller that names none yet)",
    labelnames=["method", "outcome"],
)


class ScopedWriteRefused(LiveResourceAccessRevoked, NotAuthorizedError):
    """The database manager refused a write: the scope its call named no
    longer gives the caller that access. A final answer, so its clients never
    retry it (`backend.util.service`)."""


def checked_in_call(f: Callable[P, R]) -> Callable[P, R]:
    """*f*, run inside the live-tenancy barrier for the scope its call names,
    as a checked write (`backend.data.checked_calls`), and refused with
    `ScopedWriteRefused` when the scope's access is gone; run as it is when
    the call names none. Work the write put off until the barrier let go
    (`after_the_check`) runs then, before the call returns; its failure is
    logged, never the write's, which has already happened. So is a failure
    ending the barrier once *f* has returned (counted as ``overran``), unless
    the barrier's transaction was handed out for data while *f* ran: then it
    is the call's failure.

    Raises:
        TypeError: *f* isn't a coroutine function, whose write the barrier
            could hold.
    """
    if not inspect.iscoroutinefunction(f):
        raise TypeError(f"{f.__name__} can't be checked in its call: not async")
    name = f.__name__
    write = cast(Callable[P, Awaitable[Any]], f)

    @functools.wraps(f)
    async def checked(*args: P.args, **kwargs: P.kwargs) -> Any:
        scope = call_scope()
        if scope is None:
            SCOPED_WRITE_CALLS.labels(name, "unscoped").inc()
            return await write(*args, **kwargs)
        written: Any = None
        wrote = False
        handed_out_for_data = False
        with checking_in_call() as after:
            try:
                async with live_resource_access_barrier(
                    scope.user_id, scope.organization_id, scope.team_id, scope.access
                ) as allowed:
                    if not allowed:
                        SCOPED_WRITE_CALLS.labels(name, "refused").inc()
                        logger.info(
                            f"Refused {name} for user {scope.user_id} in "
                            f"{scope.organization_id}/{scope.team_id}: no "
                            f"{scope.access} access there any more"
                        )
                        raise ScopedWriteRefused("workspace_access_revoked")
                    SCOPED_WRITE_CALLS.labels(
                        name, "checked" if scope.organization_id else "no_org"
                    ).inc()
                    # The count is the transaction's, shared by every task
                    # on it: a hand-out to another task while the write runs
                    # counts too, which errs toward failing the call.
                    handed_out_before = transaction_handed_out_for_data()
                    written = await write(*args, **kwargs)
                    wrote = True
                    handed_out_for_data = (
                        transaction_handed_out_for_data() != handed_out_before
                    )
            except Exception:
                # The barrier's transaction was handed out for data while the
                # write ran: what the write may have written through it ended
                # with it, so the failure is the call's.
                if not wrote or handed_out_for_data:
                    raise
                # The write has committed, on its own connection: only ending
                # the barrier failed, as when its transaction outlived its
                # bound. Answering with that failure would have the client
                # send the write again, so a spend would be debited twice.
                SCOPED_WRITE_CALLS.labels(name, "overran").inc()
                logger.exception(
                    f"{name} for user {scope.user_id} in {scope.organization_id}/"
                    f"{scope.team_id} was written, but ending its check failed"
                )
        # Run here, on the write's own task, once `checking_in_call` has
        # closed: work run inside it would run as a checked write. A task the
        # write started shares this list, so work it puts off after this loop
        # would never run; such a task starts in
        # `context_without_live_tenancy_scopes`, where it runs its work at once.
        for work in after:
            try:
                await work()
            except Exception:
                logger.exception(f"Work {name} put off until after its check failed")
        return written

    return cast(Callable[P, R], checked)
