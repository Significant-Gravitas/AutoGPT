"""The rule for a write the database manager makes for someone: take the
scope's locks, check the caller's access and write, all inside the call that
writes, then let go. Nothing is held between calls, so no replica keeps
anything for a caller, and any replica answers any call.

A write on the database manager's list (`backend.data.db_manager.SCOPED_WRITES`)
whose call names a scope (`backend.data.acting_for`) runs inside
`live_resource_access_barrier` for it (`checked_in_call`): the shared side of
the scope's locks, a read of the caller's membership under them, then the
write, in one transaction that ends with the call. A membership, role, team or
org change takes the exclusive side, so it waits only for the writes under way,
and a write that comes after it reads its result and is refused
(`ScopedWriteRefused`). A personal org's owner at its home or in its default
team takes no lock: no change can end their access there
(`backend.data.tenancy._live_context_barrier`).

A call that names no scope is let through and counted: a close-out write, such
as a run's final status or a refund, which lands whatever the caller's access
is by then, or a caller that names no scope yet.
"""

import functools
import inspect
import logging
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from typing import Any, ParamSpec, TypeVar, cast

from prometheus_client import Counter

from backend.data.acting_for import call_scope
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.outside_call_barriers import (
    ACROSS_OUTSIDE_CALLS,
    full_name,
    request_bounds_kept,
)
from backend.data.tenancy import live_resource_access_barrier
from backend.util.exceptions import NotAuthorizedError

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

# Nothing alerts on these yet. "unscoped" falls as each caller starts naming
# the scope it writes for; "refused" is a write stopped by a removal.
SCOPED_WRITE_CALLS = Counter(
    "autogpt_scoped_write_calls",
    "Calls to a database manager write checked in the call that makes it, by "
    "method and outcome: checked (allowed), refused, or unscoped (no scope "
    "named: a close-out write, or a caller that names none yet)",
    labelnames=["method", "outcome"],
)


class ScopedWriteRefused(LiveResourceAccessRevoked, NotAuthorizedError):
    """The database manager refused a write: the scope its call named no
    longer gives the caller that access. A final answer, so its clients never
    retry it (`backend.util.service`)."""


def checked_in_call(f: Callable[P, R]) -> Callable[P, R]:
    """*f*, run inside the live-tenancy barrier for the scope its call names,
    and refused with `ScopedWriteRefused` when the scope's access is gone; run
    as it is when the call names none. For one of the calls that hold their
    barrier across a call outside the database, this barrier keeps a
    request's bounds as theirs do (`backend.data.outside_call_barriers`).

    Raises:
        TypeError: *f* isn't a coroutine function, whose write the barrier
            could hold.
    """
    if not inspect.iscoroutinefunction(f):
        raise TypeError(f"{f.__name__} can't be checked in its call: not async")
    name = f.__name__
    write = cast(Callable[P, Awaitable[Any]], f)
    keeps_request_bounds = full_name(f) in ACROSS_OUTSIDE_CALLS

    @functools.wraps(f)
    async def checked(*args: P.args, **kwargs: P.kwargs) -> Any:
        scope = call_scope()
        if scope is None:
            SCOPED_WRITE_CALLS.labels(name, "unscoped").inc()
            return await write(*args, **kwargs)
        with request_bounds_kept() if keeps_request_bounds else nullcontext():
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
                SCOPED_WRITE_CALLS.labels(name, "checked").inc()
                return await write(*args, **kwargs)

    return cast(Callable[P, R], checked)
