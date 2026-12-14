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

A write commits on its own connections, and a transaction the call opens
holds only locks and the reads under them unless it was borrowed for data,
by its opener or by code that joined it (`backend.data.tenancy.Borrow`). So
once the write has returned, a failure
ending such a transaction doesn't fail the call: the check's own, or one a
barrier inside the write opened, as a workflow's attachment barrier does where
the check takes no lock. The transaction records the failure on the call
(`backend.data.tenancy.live_request_transaction`), and the call logs it,
counts it (``overran``) and answers: answering with it would have the client
send the write again, debiting a spend twice or saving a workflow twice. A
write that outlives the bound has had its locks let go before it commits, so
a change can land first; that window is counted, not prevented. A transaction
borrowed for data fails the call: what was written through it ended with it.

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
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Any, ParamSpec, TypeVar, cast

from prometheus_client import Counter

from backend.data.acting_for import ActingFor, call_scope
from backend.data.checked_calls import checking_in_call
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.tenancy import (
    ResourceAccess,
    has_live_resource_access,
    live_resource_access_barrier,
)
from backend.util.exceptions import NotAuthorizedError

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

# Nothing alerts on these yet. "unscoped" falls as each caller starts naming
# the scope it writes for; "refused" is a write stopped by a removal;
# "no_org" is a scope with no organization, which no change can end, so
# nothing was checked; "overran" is a checked write one of whose transactions
# failed to end after the work it guarded had returned, also counted as
# checked, and logged as an error.
SCOPED_WRITE_CALLS = Counter(
    "autogpt_scoped_write_calls",
    "Calls to a database manager write checked in the call that makes it, by "
    "method and outcome: checked (allowed), refused, no_org (a scope with no "
    "organization, let through unchecked), overran (allowed and written, then "
    "ending one of its transactions failed), unscoped (no scope named: a "
    "close-out write, or a caller that names none yet), or unchecked (a write "
    "that checks itself where it writes answered without making its check)",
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
    logged, never the write's, which has already happened. A failure ending
    one of the call's transactions after the work it guarded had returned is
    logged and counted as ``overran`` too, unless that transaction was handed
    out for data: then the transaction fails the call itself
    (`backend.data.tenancy.live_request_transaction`).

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
        async with _the_check(name, scope):
            written = await write(*args, **kwargs)
        return written

    return cast(Callable[P, R], checked)


def checks_where_it_writes(f: Callable[P, R]) -> Callable[P, R]:
    """*f*, a write on the list that takes its own barrier around its database
    writes (`checked_writes`), and does slow work outside the database before
    it, or puts it off until after it (`after_the_check`): refreshing a
    credential's token, registering or deregistering a webhook with its
    provider. With the scope its call names, that barrier is the call's
    check, as `checked_in_call`'s is for a whole call, so the slow work runs
    under none of the scope's locks; run as it is when the call names none.

    Raises:
        TypeError: *f* isn't a coroutine function.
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
        check = _CheckWhereItWrites(name, scope)
        token = _check_where_it_writes.set(check)
        try:
            written = await write(*args, **kwargs)
        finally:
            _check_where_it_writes.reset(token)
        if not check.made:
            # Each such write takes its barrier around its database writes; one
            # that answered without taking it wrote unchecked, or checks
            # nothing any more.
            SCOPED_WRITE_CALLS.labels(name, "unchecked").inc()
            logger.error(f"{name} answered without making its check")
        return written

    return cast(Callable[P, R], checked)


@asynccontextmanager
async def checked_writes(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
) -> AsyncIterator[None]:
    """The barrier a write that checks itself where it writes takes around
    its database writes, and only those (`checks_where_it_writes`):
    *user_id*'s *access* in the organization and team, refused with
    `NotAuthorizedError`.

    In the call of such a write that names a scope, the first one is also
    that call's check: inside the scope's barrier, a checked write
    (`backend.data.checked_calls`), counted and refused with
    `ScopedWriteRefused` as `checked_in_call`'s is. What it put off until
    after the check (`after_the_check`) runs once the check has let go.
    Anywhere else, in a request or a call that names no scope, it is the
    barrier alone."""
    check = _check_where_it_writes.get()
    if check is None or check.made:
        async with _barrier(user_id, organization_id, team_id, access):
            yield
        return
    check.made = True
    async with _the_check(check.name, check.scope):
        async with _barrier(user_id, organization_id, team_id, access):
            yield


async def refuse_without_access(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
) -> None:
    """A plain check of *user_id*'s *access* there, with no lock, for a write
    that checks itself where it writes to make before its slow work: a
    caller whose access is already gone starts none of it, refused with
    `NotAuthorizedError` as its barrier refuses. The barrier checks again,
    under the scope's locks (`checked_writes`).

    In a call that names a scope, that scope's access is read first, as the
    barrier's check reads it: once it is gone, the refusal is the call's
    check's, `ScopedWriteRefused` and counted, as it would be at the barrier,
    whatever the write's own arguments allow. Its clients get the same answer
    whichever check sees it first."""
    check = _check_where_it_writes.get()
    named = None
    if check is not None and not check.made:
        scope = check.scope
        named = (scope.user_id, scope.organization_id, scope.team_id, scope.access)
        if not await has_live_resource_access(*named):
            check.made = True
            raise _refused(check.name, scope)
    if named == (user_id, organization_id, team_id, access):
        return  # Just read: the write asks what its call names.
    if not await has_live_resource_access(user_id, organization_id, team_id, access):
        raise NotAuthorizedError("Resource scope is inactive")


class _CheckWhereItWrites:
    """A call to a write that checks itself where it writes, the scope the
    call names, and whether its check has been made (`checked_writes`)."""

    __slots__ = ("name", "scope", "made")

    def __init__(self, name: str, scope: ActingFor) -> None:
        self.name = name
        self.scope = scope
        self.made = False


_check_where_it_writes: ContextVar[_CheckWhereItWrites | None] = ContextVar(
    "check_where_it_writes", default=None
)


@asynccontextmanager
async def _the_check(name: str, scope: ActingFor) -> AsyncIterator[None]:
    """The check of a write *name* whose call names *scope*: what runs inside
    runs in the scope's barrier, as a checked write, and is refused with
    `ScopedWriteRefused` when the access is gone. Its overruns are logged and
    counted, and what it put off runs once the barrier has let go."""
    with checking_in_call() as call:
        try:
            async with live_resource_access_barrier(
                scope.user_id, scope.organization_id, scope.team_id, scope.access
            ) as allowed:
                if not allowed:
                    raise _refused(name, scope)
                SCOPED_WRITE_CALLS.labels(
                    name, "checked" if scope.organization_id else "no_org"
                ).inc()
                yield
        finally:
            _report_overruns(name, scope, call.overruns)
    # Run here, on the write's own task, once `checking_in_call` has closed:
    # work run inside it would run as a checked write. A task the write
    # started shares this list, so work it puts off after this loop would
    # never run; such a task starts in `context_without_live_tenancy_scopes`,
    # where it runs its work at once.
    for work in call.after:
        try:
            await work()
        except Exception:
            logger.exception(f"Work {name} put off until after its check failed")


def _refused(name: str, scope: ActingFor) -> ScopedWriteRefused:
    """The refusal of a write *name* whose call names *scope*, counted and
    logged."""
    SCOPED_WRITE_CALLS.labels(name, "refused").inc()
    logger.info(
        f"Refused {name} for user {scope.user_id} in "
        f"{scope.organization_id}/{scope.team_id}: no "
        f"{scope.access} access there any more"
    )
    return ScopedWriteRefused("workspace_access_revoked")


@asynccontextmanager
async def _barrier(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
) -> AsyncIterator[None]:
    async with live_resource_access_barrier(
        user_id, organization_id, team_id, access
    ) as allowed:
        if not allowed:
            raise NotAuthorizedError("Resource scope is inactive")
        yield


def _report_overruns(name: str, scope: ActingFor, overruns: list[Exception]) -> None:
    """Log each failure that ended one of the call's transactions after the
    work it guarded had returned, and count the call as ``overran`` once. Run
    however the call ends, so a recorded failure is never lost."""
    if not overruns:
        return
    SCOPED_WRITE_CALLS.labels(name, "overran").inc()
    for error in overruns:
        logger.error(
            f"{name} for user {scope.user_id} in {scope.organization_id}/"
            f"{scope.team_id} was written, but ending a transaction it opened "
            "failed",
            exc_info=error,
        )
