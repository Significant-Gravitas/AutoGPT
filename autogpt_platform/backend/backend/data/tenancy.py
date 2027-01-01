"""Shared org/team visibility predicate for tenancy-scoped reads.

One definition of "what can this user see in this org" so every list
and fetch surface applies identical semantics:

- org-home rows (``teamId`` NULL) are visible to every org member
- team rows are visible to members of that team
- a user's own rows are always visible to them within the org

Every active membership counts, whatever its role: a billing manager is a
member too (the role matrix in ``autogpt_libs.auth.permissions``).

``organization_id`` must come from a membership-verified RequestContext
(or an equally trusted source such as ExecutionContext) — this module
does not re-verify org membership.
"""

import asyncio
import logging
import time
from collections.abc import Collection, Coroutine, Iterable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from contextvars import Context, ContextVar, copy_context
from datetime import timedelta
from types import MappingProxyType
from typing import Any, AsyncIterator, Literal, LiteralString

from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import (
    OrgAction,
    TeamAction,
    check_org_permission,
    check_team_permission,
)
from prisma import Prisma
from prisma.enums import OrgMemberStatus
from prisma.errors import DataError
from prisma.models import TeamMember
from prisma.types import AgentGraphWhereInput, TeamMemberWhereInput

from backend.data import request_slots
from backend.data.checked_calls import (
    forget_checked_call,
    in_a_checked_call,
    transaction_overran,
)
from backend.data.db import (
    TRANSACTION_TIMEOUT,
    prisma,
    query_raw_with_schema,
)
from backend.data.db_errors import LOCK_NOT_AVAILABLE, sqlstate
from backend.data.lock_policy import request_needs_locks
from backend.data.org_migration import personal_org_tenancy
from backend.data.request_scopes import (
    checked_context,
    forget_request_scopes,
    in_request,
    record_checked_read,
    verified_context,
)
from backend.data.request_slots import (
    joined_tasks_ended,
    nested_slot_wait,
    request_slot,
    request_transaction_ended,
)
from backend.util.exceptions import (
    NotAuthorizedError,
    OrganizationBusyError,
    RequestSlotUnavailableError,
    ScopeLocksBusyError,
)

logger = logging.getLogger(__name__)
LIVE_ACTION_TRANSACTION_TIMEOUT = timedelta(minutes=31)
# A checked write's transaction outside a request (`backend.data.checked_calls`)
# holds a scope check and the one write it guards, so it is short, and it waits
# for a lock only this long: a change stuck holding one fails the write
# (`ScopeLocksBusyError`) and frees the slot.
OUTSIDE_REQUEST_LOCK_TIMEOUT = timedelta(seconds=10)
# How long a membership, role, team or organization change waits, in all, for
# the exclusive side of its locks before it answers busy
# (`OrganizationBusyError`). Writes in the organization take the shared side,
# and Postgres queues each new one behind a change that waits: a change that
# waited longer would stop them all for as long, each failing after its own lock
# timeout. Only the change's waits count, not the work it does between its lock
# statements, and once it has waited this long it still takes a lock nobody
# holds (`_take_a_changes_locks`). A step that ends or undoes a change already
# partly committed asks again instead of answering busy
# (`backend.api.features.orgs.member_removal._until_not_busy`).
CHANGE_LOCK_TIMEOUT = timedelta(seconds=5)


# What code that opens the request's transaction, or is handed it, runs on it
# (`live_request_transaction`, `_RequestTransaction.hand_out`). "data":
# statements of its own, writes among them, which end with the transaction, so
# in a checked write a failure ending it fails the call. "locks": only a
# barrier's locks and the reads it makes under them, in its turns. That is a
# promise: code that borrows for "locks" hands the transaction to nothing that
# writes, since what the barrier guards must write on its own connection, and
# each such borrow is reviewed and listed, as is each function that passes its
# caller's borrow on (`backend/util/architecture_lock_borrows_test.py`).
Borrow = Literal["data", "locks"]


class _RequestTransaction:
    """A request's transaction on its slot, shared while it is open by the
    task that opened it and every task that task starts
    (`live_request_transaction`). They take turns running statements on it
    (`_one_at_a_time`).

    The tasks share one database session, so the locks any of them takes
    belong to the request: they last until its transaction ends, and they
    don't exclude each other, an exclusive lock one task holds included, as
    advisory locks don't within a session. Mutual exclusion between the
    request's own tasks is the request's business.

    A task other than the opener inside a barrier on the transaction, one
    that joined it or reuses locks taken in it (`joined_by_current_task`,
    `_relying_on_the_request`), holds the request's locks only while the
    transaction lasts. So the request ends it before ending the transaction
    (`end_joined_tasks`): a sibling plain `asyncio.gather` left running when
    another raised would otherwise write after its locks were gone."""

    __slots__ = (
        "client",
        "tx",
        "turn",
        "is_open",
        "opener",
        "joined",
        "borrowed_for_data",
        "ended",
        "turn_holder",
    )

    def __init__(self, client: Prisma, tx: Prisma, *, borrow: Borrow) -> None:
        self.client = client
        self.tx = tx
        self.turn = asyncio.Lock()
        self.is_open = True
        self.opener = asyncio.current_task()
        # Each task other than the opener inside a barrier on the transaction,
        # one that joined it or reuses locks taken in it, with how many such
        # barriers it is in.
        self.joined: dict[asyncio.Task[object], int] = {}
        # How many times the transaction was handed out for data, to code that
        # may write through it: what it wrote ends with the transaction
        # (`live_request_transaction`). The opener's own *borrow* counts, as
        # each hand-out to code that joins it does (`hand_out`), and anything
        # but "locks" counts as data, so a kind added later fails safe. One
        # count for the transaction, shared by every task on it, the opener's,
        # the ones that joined it and the ones they started: a hand-out to
        # another task fails a checked write too, when it needn't, rather than
        # answer for a write that may be gone.
        self.borrowed_for_data = 0 if borrow == "locks" else 1
        # The tasks `end_joined_tasks` cancelled, already counted.
        self.ended: set[asyncio.Task[object]] = set()
        self.turn_holder: asyncio.Task[object] | None = None

    @contextmanager
    def hand_out(self, borrow: Borrow) -> Iterator[Prisma]:
        """The transaction, for code on the current task that joins it
        (`live_request_transaction`, `_request_or_direct_transaction`), to
        run on for *borrow*: a hand-out for anything but "locks" is counted as
        one for data, so a kind added later fails safe. Every hand-out of the
        transaction to code that joins it goes through here; its opener's
        borrow is counted when it is opened."""
        if borrow != "locks":
            self.borrowed_for_data += 1
        with self.joined_by_current_task():
            yield self.tx

    @contextmanager
    def joined_by_current_task(self) -> Iterator[None]:
        """The current task is inside a barrier on the transaction, one that
        joined it or reuses locks taken in it (`_relying_on_the_request`),
        unless it is the task that opened the transaction, which ends it."""
        task = asyncio.current_task()
        if task is None or task is self.opener:
            yield
            return
        self.joined[task] = self.joined.get(task, 0) + 1
        try:
            yield
        finally:
            if self.joined[task] == 1:
                del self.joined[task]
            else:
                self.joined[task] -= 1

    async def end_joined_tasks(self) -> None:
        """Once the transaction is closed to new turns: cancel the tasks still
        inside a barrier on it and wait for them, then for a turn still under
        way, so the transaction ends with no task relying on its locks.

        Both waits share one bound
        (``request_slots.LIVE_REQUEST_JOINED_TASKS_WAIT_SECONDS``): a task that
        ignores its cancel is counted unfinished, and the transaction ends
        without it rather than holding the request's slot for good."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + request_slots.LIVE_REQUEST_JOINED_TASKS_WAIT_SECONDS
        joined = [task for task in self.joined if not task.done()]
        if joined:
            self.ended.update(joined)
            for task in joined:
                task.cancel()
            _, unfinished = await asyncio.wait(joined, timeout=deadline - loop.time())
            joined_tasks_ended(
                cancelled=[
                    task.get_name() for task in joined if task not in unfinished
                ],
                unfinished=[task.get_name() for task in unfinished],
            )
        with suppress(TimeoutError):
            async with asyncio.timeout_at(deadline):
                async with self.turn:
                    pass


_active_live_request_transaction: ContextVar[_RequestTransaction | None] = ContextVar(
    "active_live_request_transaction", default=None
)


@asynccontextmanager
async def live_request_transaction(
    client: Prisma | None = None,
    *,
    bounded_wait: bool = False,
    borrow: Borrow = "data",
) -> AsyncIterator[Prisma]:
    """The request's transaction, on one of the process's request slots
    (`backend.data.request_slots`); *bounded_wait* only for the check that
    admits a request.

    One request holds one slot at most. While its transaction is open, the
    task that opened it and every task that task starts (`asyncio.gather`,
    `create_task`) share it, and their barriers take turns running statements
    on it (`_one_at_a_time`). A child that asked for a slot of its own would
    wait for the request's, which waits for the child. Work that outlives the
    request starts without it (`context_without_live_tenancy_scopes`).

    Code that opens the transaction, or joins one open already, says what it
    runs on it (*borrow*, `Borrow`): a barrier that only takes its locks and
    reads under them says "locks", and anything else is counted as borrowing
    it for data, the opener's own borrow as much as a joiner's.

    The request ends a child still inside a barrier it joined before it ends
    the transaction, and waits for a turn under way, even if cancelled again
    meanwhile (`_RequestTransaction.end_joined_tasks`).

    Outside a request the same holds for the call. In a checked write there
    (`backend.data.checked_calls`) the transaction is also bounded: it waits
    for a slot at most ``LIVE_REQUEST_SLOT_WAIT_SECONDS`` (`_slot_answered_busy`)
    and for a lock at most ``OUTSIDE_REQUEST_LOCK_TIMEOUT``, past either of
    which it raises `ScopeLocksBusyError`, which the database manager's
    clients retry; and it lasts at most ``TRANSACTION_TIMEOUT`` (30 s) rather
    than 31 minutes. A
    change stuck holding a lock then fails the write rather than keeping its
    slot. Any other call keeps the 31 minutes and waits for its locks.

    In a checked write, a transaction this opens that was never borrowed for
    data, by its opener or by code that joined it, can't fail the call once
    the work it guarded has returned: that work committed on its own
    connections, and the transaction held only locks and the reads under
    them. A failure on the way out, as when it outlived its 30 s and the
    engine rolled it back, is recorded on the call instead
    (`backend.data.checked_calls.transaction_overran`), which logs and counts
    it and answers. That holds for the check's own transaction and for one a
    barrier inside the write opens. A transaction borrowed for data fails the
    call: what was written through it ended with it."""
    request_client = client or prisma
    active = _active_live_request_transaction.get()
    if active is not None and active.is_open:
        if active.client is request_client:
            with active.hand_out(borrow) as joined:
                yield joined
            return
        nested_slot_wait()

    bounded = in_a_checked_call() and not in_request()
    opened: _RequestTransaction | None = None
    guarded_work_returned = False
    try:
        async with (
            _slot_answered_busy()
            if bounded and not bounded_wait
            else request_slot(bounded_wait=bounded_wait)
        ):
            async with request_client.tx(
                timeout=(
                    TRANSACTION_TIMEOUT if bounded else LIVE_ACTION_TRANSACTION_TIMEOUT
                )
            ) as tx:
                if bounded:
                    await tx.query_raw(
                        "SELECT set_config('lock_timeout', $1, true)",
                        f"{OUTSIDE_REQUEST_LOCK_TIMEOUT // timedelta(milliseconds=1)}ms",
                    )
                opened = _RequestTransaction(request_client, tx, borrow=borrow)
                token = _active_live_request_transaction.set(opened)
                try:
                    yield tx
                    guarded_work_returned = True
                except DataError as error:
                    if not bounded or sqlstate(error) != LOCK_NOT_AVAILABLE:
                        raise
                    busy = ScopeLocksBusyError(
                        "A lock this call needs stayed held for "
                        f"{OUTSIDE_REQUEST_LOCK_TIMEOUT.total_seconds():g}s"
                    )
                    busy.lock = getattr(error, _WAITED_FOR_LOCK, None) or "work"
                    raise busy from error
                finally:
                    _active_live_request_transaction.reset(token)
                    opened.is_open = False
                    await _to_the_end(opened.end_joined_tasks())
    except Exception as error:
        if not (
            bounded
            and guarded_work_returned
            and opened is not None
            and opened.borrowed_for_data == 0
        ):
            raise
        # The work it guarded has returned, and nothing wrote through it. So
        # any failure on the way out counts as the transaction's overrun:
        # ending it, waiting for the tasks that joined it, giving its slot
        # back. Failing the call would have the client send that work again.
        transaction_overran(error)


@asynccontextmanager
async def _slot_answered_busy() -> AsyncIterator[None]:
    """A request slot for a checked write outside a request: it waits
    ``LIVE_REQUEST_SLOT_WAIT_SECONDS`` at most, then is answered busy as a
    lock wait is (`ScopeLocksBusyError`, named "slot"), which the database
    manager's clients ask again on, rather than queue behind its own first
    send. Nothing was read or changed by then."""
    entered = False
    try:
        async with request_slot(bounded_wait=True):
            entered = True
            yield
    except RequestSlotUnavailableError as error:
        if entered:
            raise
        busy = ScopeLocksBusyError(str(error))
        busy.lock = "slot"
        raise busy from error


async def _to_the_end(work: Coroutine[object, object, None]) -> None:
    """Await *work* until it ends, even if this task is cancelled meanwhile;
    such a cancel is passed on once *work* has ended."""
    task = asyncio.ensure_future(work)
    cancelled = False
    while True:
        try:
            await asyncio.shield(task)
            break
        except asyncio.CancelledError:
            if task.done():
                raise
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError()


@asynccontextmanager
async def _one_at_a_time(tx: Prisma) -> AsyncIterator[None]:
    """A turn on *tx* for a barrier's own statements, when *tx* is the
    request's transaction that the request's tasks share
    (`live_request_transaction`): one task's statements at a time, and the
    transaction ends only between turns. Turns never nest: a turn's
    statements reach no other barrier, and the lock isn't reentrant. Any other
    transaction is its caller's alone.

    Raises:
        RequestTransactionEnded: a task the request started outlived the
            request's transaction, which it had shared.
    """
    active = _active_live_request_transaction.get()
    if active is None or active.tx is not tx:
        yield
        return
    task = asyncio.current_task()
    if task is not None and active.turn_holder is task:
        raise RuntimeError(
            "A barrier asked for a turn on the request's transaction while its "
            "task already held one; turns don't nest"
        )
    async with active.turn:
        active.turn_holder = task
        try:
            if not active.is_open:
                request_transaction_ended(counted=task in active.ended)
            yield
        finally:
            active.turn_holder = None


@asynccontextmanager
async def _live_context_transaction(
    request_limited: bool,
    client: Prisma | None = None,
    *,
    bounded_wait: bool = False,
) -> AsyncIterator[Prisma]:
    request_client = client or prisma
    if request_limited:
        # Only the scope's locks and the caller's membership, read under them,
        # run on it (`_live_context_barrier`).
        async with live_request_transaction(
            request_client, bounded_wait=bounded_wait, borrow="locks"
        ) as tx:
            yield tx
        return
    async with request_client.tx(timeout=LIVE_ACTION_TRANSACTION_TIMEOUT) as tx:
        yield tx


@asynccontextmanager
async def _request_or_direct_transaction(
    client: Prisma | None = None,
    *,
    borrow: Borrow = "data",
) -> AsyncIterator[Prisma]:
    """The request's transaction while one is open on this task, joined for
    *borrow* (`Borrow`); otherwise a transaction of the call's own."""
    request_client = client or prisma
    active = _active_live_request_transaction.get()
    if active is not None and active.is_open and active.client is request_client:
        with active.hand_out(borrow) as joined:
            yield joined
        return
    # A barrier given a client of its own takes its transaction on that
    # client, never the request's, even in a request. Any other call outside
    # a request takes a plain transaction of its own.
    if client is None and (in_request() or in_a_checked_call()):
        # Nothing is open yet: a personal owner's call, whose scopes needed no
        # locks (`_unlocked_context`, or a checked write's first read in
        # `_live_context_barrier`), or one whose first barrier is this one.
        # This one stands in for the call's own: on a slot, since the call
        # still takes other pooled connections while it is held, and more held
        # at once than the slots allow take every connection; published, so
        # every barrier nested in it, scope barriers included, shares it; and,
        # for a checked write, bounded (`live_request_transaction`).
        async with live_request_transaction(request_client, borrow=borrow) as tx:
            yield tx
        return
    async with request_client.tx(timeout=LIVE_ACTION_TRANSACTION_TIMEOUT) as tx:
        yield tx


async def tenancy_for_new_row(
    user_id: str, organization_id: str | None, team_id: str | None = None
) -> tuple[str, str | None]:
    """The org and team a new row of *user_id*'s is written with.

    The given ones, or without an org the user's personal org and its default
    team: the tenancy the org bootstrap gave every row written before tagging.
    A team given without its org is dropped, with a warning.

    It may write: without an org, a user who has no personal org yet gets one
    here, as at sign-up. So a read-only path or a dry run must not call it.
    """
    if organization_id:
        return organization_id, team_id
    if team_id:
        logger.warning(
            f"Team {team_id} was given without its organization for a new row "
            f"of user {user_id}; writing the row to their personal organization"
        )
    return await personal_org_tenancy(user_id)


async def get_user_team_ids(user_id: str, organization_id: str) -> list[str]:
    """A user's ACTIVE teams in an organization, whatever their roles there
    (`get_user_team_memberships`)."""
    memberships = await get_user_team_memberships(user_id, organization_id)
    return [membership.teamId for membership in memberships]


async def get_user_team_memberships(
    user_id: str, organization_id: str
) -> list[TeamMember]:
    """A user's ACTIVE memberships of an organization's live teams.

    Their org membership comes from what the request verified when the org's
    home takes no locks (`_unlocked_context`): a personal org's owner's, which
    no change can end. That shortcut applies only inside a request whose
    context verified this user in this org (`backend.data.request_scopes`);
    anywhere else, and for everyone else, the membership is read. Their teams
    are always read: another workspace of a personal org can be archived or
    left."""
    if _unlocked_context(user_id, organization_id, None) is None:
        org_member = await prisma.orgmember.find_first(
            where={
                "userId": user_id,
                "orgId": organization_id,
                "status": "ACTIVE",
                "Org": {"is": {"deletedAt": None}},
            }
        )
        if org_member is None:
            return []

    return await prisma.teammember.find_many(
        where={
            "userId": user_id,
            "status": "ACTIVE",
            "Team": {"is": {"orgId": organization_id, "archivedAt": None}},
        }
    )


async def live_team_memberships(user_id: str, organization_id: str) -> list[TeamMember]:
    """*user_id*'s active memberships of *organization_id*'s live teams, read
    on the request's transaction, in a turn of its own, as a barrier on the
    organization reads their roles there (`live_org_context_barrier`). Inside
    that barrier the answer holds until it ends: every team membership, role
    and archive change takes the organization's lock, which the barrier holds
    shared. Without a request transaction, as for a scope that needs no locks
    (`_unlocked_context`), they are read on the client."""
    where: TeamMemberWhereInput = {
        "userId": user_id,
        "status": OrgMemberStatus.ACTIVE,
        "Team": {"is": {"orgId": organization_id, "archivedAt": None}},
    }
    active = _active_live_request_transaction.get()
    if active is None or not active.is_open:
        return await prisma.teammember.find_many(where=where)
    with active.joined_by_current_task():
        async with _one_at_a_time(active.tx):
            return await active.tx.teammember.find_many(where=where)


async def has_live_tenancy(
    user_id: str,
    organization_id: str | None,
    team_id: str | None = None,
) -> bool:
    if not organization_id:
        return True

    return await _get_live_context(user_id, organization_id, team_id) is not None


ResourceAccess = Literal["view", "create", "execute", "delete"]

_VIEW_ORG_ACTIONS = frozenset({OrgAction.VIEW_ORG, OrgAction.VIEW_RESOURCES})
_VIEW_TEAM_ACTIONS = frozenset(
    {TeamAction.VIEW_AGENTS, TeamAction.VIEW_EXECUTIONS, TeamAction.VIEW_SPEND}
)


def only_views(org_action: OrgAction, team_action: TeamAction) -> bool:
    """Whether a check for *org_action* and *team_action* lets its caller only
    look: both are view actions. Such a check, made under its scope's locks,
    may answer a later view barrier in the same request after those locks
    are let go (`_checked_read`), and the request's live dependency lets them
    go once it has checked (`backend.api.live_auth`)."""
    return org_action in _VIEW_ORG_ACTIONS and team_action in _VIEW_TEAM_ACTIONS


class _HeldRead:
    """The context a barrier read under its scope's locks, and whether it
    still holds them."""

    __slots__ = ("ctx", "held")

    def __init__(self, ctx: RequestContext | None) -> None:
        self.ctx = ctx
        self.held = True


# The scopes whose locks a barrier in this task took, each with the context
# it read under them: no membership change can commit while they are held,
# so a barrier entered inside it on the same scope reuses that read. Each
# barrier sets a new read-only mapping, and marks its read released when it
# lets go of the locks (`_holding_read`), so a barrier entered after that by
# work that inherited the mapping takes the locks and reads again
# (`_held_read`), unless it only views: the request's record keeps what was
# read under the locks after they are let go (`_checked_read`). A barrier
# already entered keeps what it read.
_active_live_scopes: ContextVar[Mapping[tuple[str, str, str | None], _HeldRead]] = (
    ContextVar("active_live_tenancy_scopes", default=MappingProxyType({}))
)
_active_actor_scopes: ContextVar[frozenset[tuple[str, str]]] = ContextVar(
    "active_actor_tenancy_scopes", default=frozenset()
)
_active_graph_scopes: ContextVar[frozenset[str]] = ContextVar(
    "active_graph_scopes", default=frozenset()
)


def context_without_live_tenancy_scopes() -> Context:
    """This context for work that outlives the request or barrier it starts
    in: without the request's transaction, the scopes and workflows held
    around it, the request's record, or the checked write it started in
    (`backend.data.checked_calls`), so its barriers take locks of their own,
    in a transaction of their own."""
    context = copy_context()

    def clear() -> None:
        _active_live_request_transaction.set(None)
        _active_live_scopes.set(MappingProxyType({}))
        _active_actor_scopes.set(frozenset())
        _active_graph_scopes.set(frozenset())
        forget_request_scopes()
        forget_checked_call()

    context.run(clear)
    return context


async def has_live_resource_access(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
) -> bool:
    if not organization_id:
        return True

    ctx = await _get_live_context(user_id, organization_id, team_id)
    if ctx is None:
        return False

    org_action, team_action = {
        "view": (OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS),
        "create": (OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS),
        "execute": (OrgAction.EXECUTE_RESOURCES, TeamAction.EXECUTE_AGENTS),
        "delete": (OrgAction.CREATE_RESOURCES, TeamAction.DELETE_AGENTS),
    }[access]
    if not check_org_permission(ctx, org_action):
        return False
    return team_id is None or check_team_permission(ctx, team_action)


async def has_live_resource_permission(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    org_action: OrgAction,
    team_action: TeamAction,
) -> bool:
    if not organization_id:
        return True
    ctx = await _get_live_context(user_id, organization_id, team_id)
    return (
        ctx is not None
        and check_org_permission(ctx, org_action)
        and (team_id is None or check_team_permission(ctx, team_action))
    )


async def _get_live_context(
    user_id: str,
    organization_id: str,
    team_id: str | None,
    client: Prisma | None = None,
) -> RequestContext | None:
    """The caller's live roles in the org and, if one is named, its team: the
    active membership in an undeleted org, with that org's live team
    *team_id* and the caller's active membership in it, in one statement.
    Whether the org is personal and the team its default come with them, so
    the context says whether this is the caller's own personal scope
    (`RequestContext.in_own_personal_scope`)."""
    db = client or prisma
    rows = await db.query_raw(_LIVE_MEMBERSHIP, user_id, organization_id, team_id)
    return (
        _membership_context(rows[0], user_id, organization_id, team_id)
        if rows
        else None
    )


def _membership_context(
    row: Mapping[str, Any], user_id: str, organization_id: str, team_id: str | None
) -> RequestContext | None:
    """The roles one row of `_LIVE_MEMBERSHIP` gives; None when a team is named and
    they aren't in it."""
    if team_id is not None and not row["inTeam"]:
        return None

    return RequestContext(
        user_id=user_id,
        org_id=organization_id,
        team_id=team_id,
        is_org_owner=row["isOwner"],
        is_org_admin=row["isAdmin"],
        is_org_billing_manager=row["isBillingManager"],
        is_team_admin=bool(row["inTeam"] and row["teamIsAdmin"]),
        is_team_billing_manager=bool(row["inTeam"] and row["teamIsBillingManager"]),
        seat_status="ACTIVE",
        org_is_personal=row["isPersonal"],
        team_is_default=team_id is not None and bool(row["teamIsDefault"]),
    )


async def places_open_to(
    user_id: str,
    places: Collection[tuple[str | None, str | None]],
    access: ResourceAccess,
) -> set[tuple[str | None, str | None]]:
    """Which of *places*, each an organization and a team in it or None, *user_id*
    has *access* in: what `live_resource_access_barrier` answers for each, read for
    all of them in one query and without their locks."""
    rows = await prisma.query_raw(
        _LIVE_MEMBERSHIPS,
        user_id,
        list({org for org, _ in places if org is not None}),
        list({team for _, team in places if team is not None}),
    )
    contexts: dict[tuple[str, str | None], RequestContext | None] = {}
    for row in rows:
        for team_id in (None, row["teamId"]):
            contexts[row["orgId"], team_id] = _membership_context(
                row, user_id, row["orgId"], team_id
            )
    return {
        (org, team)
        for org, team in places
        if org is None
        or _allows_resource_access(contexts.get((org, team)), team, access)
    }


# The membership `_get_live_context` reads: $1 user, $2 org, $3 the team or
# NULL. One statement, so the database answers it in one go while a barrier
# holds the scope's locks.
_LIVE_MEMBERSHIP: LiteralString = """
    SELECT om."orgId", t."id" AS "teamId",
           om."isOwner", om."isAdmin", om."isBillingManager",
           o."isPersonal",
           tm."id" IS NOT NULL AS "inTeam",
           t."isDefault" AS "teamIsDefault",
           tm."isAdmin" AS "teamIsAdmin",
           tm."isBillingManager" AS "teamIsBillingManager"
    FROM "OrgMember" om
    JOIN "Organization" o ON o."id" = om."orgId" AND o."deletedAt" IS NULL
    LEFT JOIN "Team" t
      ON t."id" = $3 AND t."orgId" = om."orgId" AND t."archivedAt" IS NULL
    LEFT JOIN "TeamMember" tm
      ON tm."teamId" = t."id"
     AND tm."userId" = om."userId"
     AND tm."status" = 'ACTIVE'
    WHERE om."userId" = $1 AND om."orgId" = $2 AND om."status" = 'ACTIVE'
"""
# The same for several places at once: $2 orgs, $3 teams. A row for each of the
# teams, or one without a team for an org that has none of them.
_LIVE_MEMBERSHIPS: LiteralString = _LIVE_MEMBERSHIP.replace(
    "= $2", "= ANY($2::text[])"
).replace("= $3", "= ANY($3::text[])")


def scope_lock_keys(
    user_id: str, organization_id: str, team_id: str | None
) -> list[str]:
    """The advisory locks of a user's scope, in the order membership, role,
    team and org changes take them: org-user, org, then team when there is
    one. A check holds their shared side (`_lock_live_scope`); a membership
    change takes the exclusive side."""
    keys = [
        f"tenancy:org-user:{organization_id}:{user_id}",
        f"tenancy:org:{organization_id}",
    ]
    if team_id is not None:
        keys.append(f"tenancy:team:{team_id}")
    return keys


async def _lock_live_scope(
    client: Prisma,
    user_id: str,
    organization_id: str,
    team_id: str | None,
    *,
    actor_scope_locked: bool = False,
) -> None:
    """Take the shared side of the scope's locks in one statement, in the order
    membership, role, team and org changes take them: org-user, org, team.

    Postgres evaluates a select list left to right, so the statement waits
    for each lock in turn. The manual doesn't promise that order; a test
    pins it (`request_path/locked_scope_test.py`).

    The caller reads the membership in a later statement: under READ
    COMMITTED a statement sees what had committed when it began, so a read in
    this one would miss a change it waited for."""
    keys = scope_lock_keys(user_id, organization_id, team_id)
    if actor_scope_locked:
        # The caller holds the actor's org-user lock: whichever key that is.
        keys = [key for key in keys if not key.startswith("tenancy:org-user:")]
    if len(keys) > len(_SHARED_LOCKS):
        raise RuntimeError(f"No lock column for {keys[len(_SHARED_LOCKS)]}")
    locks = ", ".join(_SHARED_LOCKS[: len(keys)])
    with _waiting_for("scope"):
        await client.execute_raw("SELECT " + locks, *keys)


# Set on the error of a statement that waited for an advisory lock, to the
# lock's kind (`_waiting_for`), so a wait past `lock_timeout` is answered
# busy naming it (`ScopeLocksBusyError.lock`). A wait on a lock the write's
# own statements took carries none ("work").
_WAITED_FOR_LOCK = "waited_for_lock"


@contextmanager
def _waiting_for(kind: str) -> Iterator[None]:
    """Name *kind* on the database error the statement inside raises. The
    name travels with that error alone, so nothing is left to name another
    wait once this one ends, however it ends, nor is it lost on its way from
    a task of its own."""
    try:
        yield
    except DataError as error:
        setattr(error, _WAITED_FOR_LOCK, kind)
        raise


def _lock_kind(key: str) -> str:
    """The kind of an advisory lock, from its key: `tenancy:org-user:o:u` is
    "org-user", `agent-graph:g` is "agent-graph"."""
    return key.removeprefix("tenancy:").split(":", 1)[0]


# One column per key of `_lock_live_scope`, in the order of its keys.
_SHARED_LOCKS: tuple[LiteralString, ...] = (
    "pg_advisory_xact_lock_shared(hashtextextended($1, 0))",
    "pg_advisory_xact_lock_shared(hashtextextended($2, 0))",
    "pg_advisory_xact_lock_shared(hashtextextended($3, 0))",
)


async def _lock_advisory_scope(
    client: Prisma,
    scope: str,
    *more: str,
    shared: bool = False,
    change: bool = False,
) -> None:
    """*scope*'s advisory lock, then each of *more*'s in the order given, all
    in one statement: exclusive, or *shared*. A *change*'s statement waits
    for them only what is left of the change's wait (`_take_a_changes_locks`)."""
    lock = "pg_advisory_xact_lock_shared" if shared else "pg_advisory_xact_lock"
    with _waiting_for(_lock_kind(scope)):
        if change:
            await _take_a_changes_locks(client, lock, [scope, *more])
        elif not more:
            await client.execute_raw(f"SELECT {lock}(hashtextextended($1, 0))", scope)
        else:
            await client.execute_raw(
                f"SELECT {lock}(hashtextextended(k.key, 0)) "
                "FROM unnest($1::text[]) WITH ORDINALITY AS k(key, position) "
                "ORDER BY k.position",
                [scope, *more],
            )


# The clock a change's waits for its locks are counted on.
_monotonic = time.monotonic


class _ChangeLockWait:
    """What is left of a change's ``CHANGE_LOCK_TIMEOUT``, the time it may
    wait for its locks, on the transaction *tx_id* names: each of its lock
    statements spends the time it takes (`_take_a_changes_locks`)."""

    def __init__(self, tx_id: str | None) -> None:
        self.tx_id = tx_id
        self.left = CHANGE_LOCK_TIMEOUT.total_seconds()

    def left_ms(self) -> int:
        """What is left, in milliseconds, and at least 1: with nothing left,
        a lock is still taken if nobody holds it."""
        return max(1, int(self.left * 1000))


# The wait a transaction's change has left for its locks, by the
# transaction's id: its lock statements share it (`_wait_left_for_a_change`).
# The id, not the client, so an ended transaction is held by nothing. Each
# task has its own value: one started from the change's context before its
# first lock statement sets this would start a whole wait of its own; no
# caller takes a change's locks from another task.
_change_lock_wait: ContextVar[_ChangeLockWait | None] = ContextVar(
    "change_lock_wait", default=None
)


def _wait_left_for_a_change(client: Prisma) -> _ChangeLockWait:
    """The wait *client*'s change has left for its locks: in a transaction,
    the one all of the change's lock statements share; outside one, a whole
    bound for one statement."""
    tx_id = getattr(client, "_tx_id", None)
    wait = _change_lock_wait.get()
    if tx_id is not None and wait is not None and wait.tx_id == tx_id:
        return wait
    wait = _ChangeLockWait(tx_id)
    if tx_id is not None:
        _change_lock_wait.set(wait)
    return wait


async def _take_a_changes_locks(
    client: Prisma, lock: LiteralString, keys: list[str]
) -> None:
    """A change's advisory locks, in *keys*' order, in one statement that
    waits for each only what is left of the change's wait
    (`_wait_left_for_a_change`), then answers busy (`OrganizationBusyError`).
    So the writes queued behind a change wait one bound at most, however
    many statements it takes its locks in. Only the time its statements
    take counts, not the work the change does between them; with none left,
    a lock nobody holds is still taken, and only a held one answers busy.

    The statement sets the bound before each lock, and puts the
    transaction's own lock timeout back after it, so what the change does
    once it has its locks waits for any other lock as it would have. Past
    the bound the statement fails, and the transaction with it: nothing was
    changed."""
    wait = _wait_left_for_a_change(client)
    started = _monotonic()
    try:
        await client.execute_raw(
            "WITH own AS MATERIALIZED "
            "(SELECT current_setting('lock_timeout') AS lock_timeout) "
            # What is left when this lock's wait starts: the statement's
            # earlier locks spent some of it.
            "SELECT set_config('lock_timeout', greatest(1, $2::bigint - floor("
            "extract(epoch FROM clock_timestamp() - statement_timestamp()) * 1000"
            ")::bigint)::text || 'ms', true), "
            f"{lock}(hashtextextended(k.key, 0)), "
            "set_config('lock_timeout', own.lock_timeout, true) "
            "FROM own, unnest($1::text[]) WITH ORDINALITY AS k(key, position) "
            "ORDER BY k.position",
            keys,
            wait.left_ms(),
        )
    except DataError as error:
        if sqlstate(error) != LOCK_NOT_AVAILABLE:
            raise
        _answered_busy(keys[0])
        raise OrganizationBusyError() from error
    finally:
        wait.left -= _monotonic() - started


def _answered_busy(scope: str) -> None:
    logger.warning(
        "A change waited out its %gs for its locks, at %s, and answered busy",
        CHANGE_LOCK_TIMEOUT.total_seconds(),
        scope,
    )


async def lock_live_org_scope(client: Prisma, organization_id: str) -> None:
    await _lock_advisory_scope(client, f"tenancy:org:{organization_id}", change=True)


async def lock_live_org_membership_scope(
    client: Prisma, organization_id: str, user_id: str
) -> None:
    await lock_live_org_membership_scopes(client, organization_id, [user_id])


async def lock_live_org_membership_scopes(
    client: Prisma, organization_id: str, user_ids: list[str]
) -> None:
    """The exclusive side of each person's org-user lock, in sorted order and
    in one statement however many there are, then the org's."""
    keys = [
        f"tenancy:org-user:{organization_id}:{user_id}"
        for user_id in sorted(set(user_ids))
    ]
    if keys:
        await _lock_advisory_scope(client, *keys, change=True)
    await lock_live_org_scope(client, organization_id)


async def lock_live_team_scope(client: Prisma, team_id: str) -> None:
    await _lock_advisory_scope(client, f"tenancy:team:{team_id}", change=True)


async def lock_live_scope_shared(
    client: Prisma, user_id: str, organization_id: str, team_id: str | None
) -> None:
    """Hold, until *client*'s transaction ends, the shared side of the locks
    that membership, role, team and organization changes take. A write that
    checks *user_id*'s live role there, and the team, then commits before any
    such change, or waits for it and reads its result."""
    await _lock_live_scope(client, user_id, organization_id, team_id)


async def lock_expert_workflows(client: Prisma, expert_id: str) -> None:
    """One workflow is put on this expert at a time, until *client*'s transaction ends."""
    await _lock_advisory_scope(client, f"expert-workflows:{expert_id}")


async def lock_agent_graph_shared(client: Prisma, graph_id: str) -> None:
    """Hold the workflow's attachment lock, as `agent_graph_attachment_barrier`
    does, until *client*'s transaction ends: for a write that attaches it in a
    transaction of its own, after `lock_live_scope_shared`."""
    await _lock_advisory_scope(client, f"agent-graph:{graph_id}", shared=True)


async def lock_agent_graph_rows(client: Prisma, graph_id: str) -> None:
    """Hold every version of the workflow until *client*'s transaction ends, as
    writing an expert's install of it does: for a transaction that attaches it to
    something else first."""
    await query_raw_with_schema(
        'SELECT 1 FROM {schema_prefix}"AgentGraph" WHERE "id" = $1 '
        'ORDER BY "version" FOR UPDATE',
        graph_id,
        client=client,
    )


ORG_ROLE_REFUSAL = "Your role in this organization doesn't allow this."
TEAM_ROLE_REFUSAL = "Your role in this workspace doesn't allow this."


async def lock_live_org_permission_scope(
    client: Prisma,
    user_id: str,
    organization_id: str,
    action: OrgAction,
    related_user_ids: list[str] | None = None,
) -> RequestContext | None:
    """Lock the membership scopes of *user_id* and *related_user_ids* in
    *organization_id*, and read *user_id*'s live context there: None when they
    are no longer an active member of the live organization.

    Raises:
        NotAuthorizedError: they are, but their role there doesn't allow
            *action* (`ORG_ROLE_REFUSAL`), which is not access they lost.
    """
    await lock_live_org_membership_scopes(
        client,
        organization_id,
        [user_id, *(related_user_ids or [])],
    )
    ctx = await _get_live_context(user_id, organization_id, None, client)
    if ctx is not None:
        _require_role(ctx, action, None)
    return ctx


async def lock_live_org_or_team_permission_scope(
    client: Prisma,
    user_id: str,
    organization_id: str,
    team_id: str,
    org_action: OrgAction,
    team_action: TeamAction,
    related_user_ids: list[str] | None = None,
) -> RequestContext | None:
    """Lock the membership scopes of *user_id* and *related_user_ids* in
    *organization_id*, and *team_id*'s, and read *user_id*'s live context
    there: their organization's when their role there allows *org_action*,
    else their team's when their role in *team_id* allows *team_action*. None
    when they are no longer an active member of the live organization.

    Raises:
        NotAuthorizedError: they are, but neither role allows it, which is
            not access they lost: their role in the team when they are in it
            (`TEAM_ROLE_REFUSAL`), else their role in the organization
            (`ORG_ROLE_REFUSAL`).
    """
    await lock_live_org_membership_scopes(
        client,
        organization_id,
        [user_id, *(related_user_ids or [])],
    )
    await lock_live_team_scope(client, team_id)
    org_ctx = await _get_live_context(user_id, organization_id, None, client)
    if org_ctx is None:
        return None
    if check_org_permission(org_ctx, org_action):
        return org_ctx
    team_ctx = await _get_live_context(user_id, organization_id, team_id, client)
    if team_ctx is None:
        raise NotAuthorizedError(ORG_ROLE_REFUSAL)
    if not check_team_permission(team_ctx, team_action):
        raise NotAuthorizedError(TEAM_ROLE_REFUSAL)
    return team_ctx


def _unlocked_context(
    user_id: str,
    organization_id: str,
    team_id: str | None,
    *,
    request_limited: bool = True,
    client: Prisma | None = None,
) -> RequestContext | None:
    """The context this request verified for the scope when the scope needs
    no locks (`backend.data.lock_policy.request_needs_locks`), else None.

    Only a request's own barrier answers from it: not one given a client of
    its own, nor one that isn't limited to the request."""
    if not request_limited or client is not None:
        return None
    verified = verified_context(user_id, organization_id, team_id)
    if verified is None or request_needs_locks(verified):
        return None
    return verified


@asynccontextmanager
async def _live_context_barrier(
    user_id: str,
    organization_id: str,
    team_id: str | None,
    request_limited: bool = True,
    client: Prisma | None = None,
    bounded_wait: bool = False,
    *,
    for_view: bool = False,
) -> AsyncIterator[RequestContext | None]:
    """The caller's live context in the scope, read under the scope's shared
    locks and held while this is open, unless an answer this request already
    has will do: what its context verified where the scope needs no locks
    (`_unlocked_context`), what a barrier around this one read under the
    locks it still holds (`_held_read`), or, *for_view* only, what one of
    the request's barriers read under them before letting go
    (`_checked_read`).

    In a checked write outside a request (`backend.data.checked_calls`),
    where nothing was verified, the membership is read first, in one
    statement, on the write's transaction if one is open and with none
    otherwise (`_first_read`): in the caller's own personal scope
    (`RequestContext.in_own_personal_scope`) that read is the answer and no
    lock is taken, as a request's own context would answer it, and without a
    membership the barrier refuses at once. Everyone else takes the locks and
    reads again under them. The answer comes from a row read in this call,
    never from anything a process kept. Any other call outside a request
    takes the locks and reads under them."""
    scope = (user_id, organization_id, team_id)
    actor_scope = (user_id, organization_id)
    active_scopes = _active_live_scopes.get()
    active_actor_scopes = _active_actor_scopes.get()
    unlocked = _unlocked_context(*scope, request_limited=request_limited, client=client)
    if unlocked is not None:
        yield unlocked
        return
    held = _held_read(active_scopes, scope)
    if held is not None:
        # Its locks are held around this barrier: what was read under them
        # is still the answer.
        with _relying_on_the_request():
            yield held.ctx
        return
    checked = _checked_read(
        scope, for_view=for_view, request_limited=request_limited, client=client
    )
    if checked is not None:
        yield checked
        return
    if request_limited and client is None and in_a_checked_call() and not in_request():
        read = await _first_read(user_id, organization_id, team_id)
        if read is None:
            yield None
            return
        if read.in_own_personal_scope():
            # No change can end the caller's access here, so nothing waits on
            # this call; the barriers inside it answer from this read.
            with _holding_read(scope, read):
                yield read
            return

    async with _live_context_transaction(
        request_limited, client, bounded_wait=bounded_wait
    ) as tx:
        async with _one_at_a_time(tx):
            await _lock_live_scope(
                tx,
                user_id,
                organization_id,
                team_id,
                actor_scope_locked=actor_scope in active_actor_scopes,
            )
            ctx = await _get_live_context(user_id, organization_id, team_id, tx)
        if request_limited and client is None:
            record_checked_read(scope, ctx)
        actor_token = None
        if actor_scope not in active_actor_scopes:
            actor_token = _active_actor_scopes.set(active_actor_scopes | {actor_scope})
        try:
            with _holding_read(scope, ctx):
                yield ctx
        finally:
            if actor_token is not None:
                _active_actor_scopes.reset(actor_token)


async def _first_read(
    user_id: str, organization_id: str, team_id: str | None
) -> RequestContext | None:
    """A checked write's first read of the caller's membership: on the
    write's transaction when one is open, in its turn, so the read takes no
    second pooled connection while that one is held; otherwise in one
    statement with no transaction."""
    active = _active_live_request_transaction.get()
    if active is None or not active.is_open or active.client is not prisma:
        return await _get_live_context(user_id, organization_id, team_id)
    with active.joined_by_current_task():
        async with _one_at_a_time(active.tx):
            return await _get_live_context(user_id, organization_id, team_id, active.tx)


@contextmanager
def _holding_read(
    scope: tuple[str, str, str | None], ctx: RequestContext | None
) -> Iterator[None]:
    """Hold *ctx* as what this barrier read under *scope*'s locks, for the
    barriers entered inside it, until it lets go of them. Also a checked
    write's first read of the caller's own personal scope, which took no
    locks: no change can end that access, so it is still the answer."""
    read = _HeldRead(ctx)
    token = _active_live_scopes.set(
        MappingProxyType({**_active_live_scopes.get(), scope: read})
    )
    try:
        yield
    finally:
        read.held = False
        _active_live_scopes.reset(token)


def _held_read(
    active_scopes: Mapping[tuple[str, str, str | None], _HeldRead],
    scope: tuple[str, str, str | None],
) -> _HeldRead | None:
    """The read a barrier around this one made under *scope*'s locks, while
    it still holds them."""
    read = active_scopes.get(scope)
    return read if read is not None and read.held else None


def _checked_read(
    scope: tuple[str, str, str | None],
    *,
    for_view: bool,
    request_limited: bool = True,
    client: Prisma | None = None,
) -> RequestContext | None:
    """What one of this request's own barriers read under *scope*'s locks,
    for a barrier that only views (*for_view*), once those locks may be gone:
    a team-org read lets go of them after its check (`backend.api.live_auth`),
    and the view barriers in its handler answer from that check instead of
    taking them again. A membership change that commits after the check doesn't
    stop the view; the request's next check sees it. Only a request that only
    views keeps such reads (`request_scopes.answer_views_from_checks`): in any
    other a view barrier takes the locks and holds them, so a write under it
    holds them too.

    None for a barrier that creates, runs or deletes: it takes the locks
    again and holds them while it acts. None too for a barrier given a
    *client* of its own, or not *request_limited*: it takes its own locks."""
    if not for_view or not request_limited or client is not None:
        return None
    return checked_context(*scope)


def roles_already_read(
    user_id: str, organization_id: str, team_id: str | None
) -> RequestContext | None:
    """The caller's live roles in the scope, if this request or a barrier
    around this call has read them, else None; never a read of its own. For
    telling a view what its reader may do, never for allowing a write, which
    takes a barrier."""
    scope = (user_id, organization_id, team_id)
    unlocked = _unlocked_context(*scope)
    if unlocked is not None:
        return unlocked
    held = _held_read(_active_live_scopes.get(), scope)
    if held is not None:
        return held.ctx
    return _checked_read(scope, for_view=True)


@contextmanager
def _relying_on_the_request() -> Iterator[None]:
    """For a barrier that reuses locks a barrier around it took instead of
    joining a transaction: while the request's transaction is open, those
    locks are the request's, so the current task is inside a barrier on it,
    as a task that joined it is (`_RequestTransaction.joined_by_current_task`).
    """
    active = _active_live_request_transaction.get()
    if active is None or not active.is_open:
        yield
        return
    with active.joined_by_current_task():
        yield


@asynccontextmanager
async def _live_actor_context(
    user_id: str, organization_id: str, *, bounded_wait: bool = False
) -> AsyncIterator[Prisma]:
    scope = (user_id, organization_id)
    active_scopes = _active_actor_scopes.get()
    if scope in active_scopes:
        with _relying_on_the_request():
            yield prisma
        return

    # Only the actor's lock, and its callers' reads under it, run on it.
    async with live_request_transaction(
        bounded_wait=bounded_wait, borrow="locks"
    ) as tx:
        async with _one_at_a_time(tx):
            await _lock_advisory_scope(
                tx,
                f"tenancy:org-user:{organization_id}:{user_id}",
                shared=True,
            )
        token = _active_actor_scopes.set(active_scopes | {scope})
        try:
            yield tx
        finally:
            _active_actor_scopes.reset(token)


def _allows_resource_access(
    ctx: RequestContext | None,
    team_id: str | None,
    access: ResourceAccess,
) -> bool:
    if ctx is None:
        return False
    org_action, team_action = {
        "view": (OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS),
        "create": (OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS),
        "execute": (OrgAction.EXECUTE_RESOURCES, TeamAction.EXECUTE_AGENTS),
        "delete": (OrgAction.CREATE_RESOURCES, TeamAction.DELETE_AGENTS),
    }[access]
    return check_org_permission(ctx, org_action) and (
        team_id is None or check_team_permission(ctx, team_action)
    )


@asynccontextmanager
async def live_resource_access_barrier(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
    request_limited: bool = True,
    client: Prisma | None = None,
) -> AsyncIterator[bool]:
    """Whether *user_id* may still have *access* in *organization_id*, and in
    *team_id* when one is given, read under the scope's locks, which stay
    held inside. Always for a row in no organization.

    Unlike the permission barriers, False doesn't tell a role refusal from
    access that is gone, and callers word it as access gone, a row not
    found, or a row left out. Every live member may view, create and run in
    their organization and in each team they are in, so for those False is
    access gone. Only a delete in a team, by someone who isn't its admin, is
    refused here by role; the routes that delete check that role first, in
    the team the request names (`requires_resource_permission`)."""
    if organization_id is None:
        yield True
        return
    async with _live_context_barrier(
        user_id,
        organization_id,
        team_id,
        request_limited=request_limited,
        client=client,
        for_view=access == "view",
    ) as ctx:
        yield _allows_resource_access(ctx, team_id, access)


@asynccontextmanager
async def live_org_permission_barrier(
    user_id: str,
    organization_id: str,
    action: OrgAction,
    *,
    bounded_wait: bool = False,
) -> AsyncIterator[bool]:
    """Whether *user_id* is still an active member of the live organization,
    read under its locks, which stay held inside.

    Raises:
        NotAuthorizedError: they are, but their role there doesn't allow
            *action* (`ORG_ROLE_REFUSAL`), which is not access they lost.
    """
    async with _live_context_barrier(
        user_id, organization_id, None, bounded_wait=bounded_wait
    ) as ctx:
        if ctx is not None:
            _require_role(ctx, action, None)
        yield ctx is not None


@asynccontextmanager
async def live_org_context_barrier(
    user_id: str,
    organization_id: str,
    *,
    bounded_wait: bool = False,
) -> AsyncIterator[RequestContext | None]:
    async with _live_context_barrier(
        user_id, organization_id, None, bounded_wait=bounded_wait
    ) as ctx:
        yield ctx


@asynccontextmanager
async def live_actor_org_context_barrier(
    user_id: str,
    organization_id: str,
    *,
    bounded_wait: bool = False,
) -> AsyncIterator[RequestContext | None]:
    unlocked = _unlocked_context(user_id, organization_id, None)
    if unlocked is not None:
        yield unlocked
        return
    async with _live_actor_context(
        user_id, organization_id, bounded_wait=bounded_wait
    ) as client:
        async with _one_at_a_time(client):
            ctx = await _get_live_context(user_id, organization_id, None, client)
        yield ctx


@asynccontextmanager
async def live_actor_org_permission_barrier(
    user_id: str,
    organization_id: str,
    action: OrgAction,
    *,
    bounded_wait: bool = False,
) -> AsyncIterator[bool]:
    """`live_org_permission_barrier`, for an actor's org-level change."""
    async with live_actor_org_context_barrier(
        user_id, organization_id, bounded_wait=bounded_wait
    ) as ctx:
        if ctx is not None:
            _require_role(ctx, action, None)
        yield ctx is not None


@asynccontextmanager
async def live_resource_permission_barrier(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    org_action: OrgAction,
    team_action: TeamAction,
    *,
    bounded_wait: bool = False,
) -> AsyncIterator[bool]:
    """Whether *user_id* still has a live place in *organization_id*, and in
    *team_id* when one is given, read under the scope's locks, which stay held
    inside. *bounded_wait*: refuse a request that waits too long for a slot
    here (`backend.data.request_slots`); only for the check that admits it.

    Raises:
        NotAuthorizedError: they have, but their role there doesn't allow the
            action (`ORG_ROLE_REFUSAL`, `TEAM_ROLE_REFUSAL`), which is not
            access they lost.
    """
    if organization_id is None:
        yield True
        return
    async with _live_context_barrier(
        user_id,
        organization_id,
        team_id,
        bounded_wait=bounded_wait,
        for_view=only_views(org_action, team_action),
    ) as ctx:
        if ctx is not None:
            _require_role(ctx, org_action, team_action if team_id is not None else None)
        yield ctx is not None


def _require_role(
    ctx: RequestContext, org_action: OrgAction, team_action: TeamAction | None
) -> None:
    """Refuse a live member whose role lacks *org_action*, or *team_action*
    in the team."""
    if not check_org_permission(ctx, org_action):
        raise NotAuthorizedError(ORG_ROLE_REFUSAL)
    if team_action is not None and not check_team_permission(ctx, team_action):
        raise NotAuthorizedError(TEAM_ROLE_REFUSAL)


@asynccontextmanager
async def live_resource_delete_barrier(
    user_id: str, organization_id: str | None, team_id: str | None
) -> AsyncIterator[None]:
    """A delete of a workflow's run, folder or preset where it lives, by the
    role the web app deletes with there (`OrgAction.CREATE_RESOURCES`,
    `TeamAction.DELETE_AGENTS`), checked under that scope's locks and held
    until the delete is done (`live_resource_permission_barrier`): a
    membership change waits for it, and once the caller's place there is gone
    the delete is refused with `NotAuthorizedError`."""
    async with live_resource_permission_barrier(
        user_id,
        organization_id,
        team_id,
        OrgAction.CREATE_RESOURCES,
        TeamAction.DELETE_AGENTS,
    ) as allowed:
        if not allowed:
            raise NotAuthorizedError("Resource scope is inactive")
        yield


@asynccontextmanager
async def agent_graph_attachment_barrier(graph_id: str) -> AsyncIterator[None]:
    async with agent_graph_attachment_barriers([graph_id]):
        yield


def view_takes_workflow_locks(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    *,
    workflows_in: Iterable[tuple[str | None, str | None]] = (),
) -> bool:
    """Whether a view of a workflow checked in this scope takes the workflow's
    attachment lock: the shared side of ``agent-graph:{id}``
    (`agent_graph_attachment_barriers`), whose exclusive side deleting one of
    its runs or connections, a workflow grant and a transfer take. Every view
    of a workflow asks here.

    Not where the scope takes no live-tenancy locks either (`_unlocked_context`):
    the request's own context verified it, and it is a personal org's owner's,
    at the org's home or in its default team. Such a view that overlaps one
    of those changes returns the workflow as it was just before the change or
    just after. Every other view takes the lock, one in another workspace of
    a personal org included, and so does every write, everywhere.

    *workflows_in*: the organization and team of each workflow a view read
    without the lock, for a view checked in the request's scope rather than
    in each workflow's own (the graph views). One that lives in another
    workspace of the request's organization takes the lock, as a view
    checked there does, however the view reached it, a grant included. Any
    other follows the request's scope: one in another organization, such as
    a marketplace copy in the caller's library, and one at the org's home or
    in the request's own team. The access checks are the view's own either
    way."""
    if organization_id is None:
        return True
    if _unlocked_context(user_id, organization_id, team_id) is None:
        return True
    return any(
        workflow_org == organization_id
        and _unlocked_context(user_id, organization_id, workflow_team) is None
        for workflow_org, workflow_team in workflows_in
    )


@asynccontextmanager
async def agent_graph_view_barrier(
    graph_id: str,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> AsyncIterator[None]:
    """`agent_graph_attachment_barrier` for a view of *graph_id* checked in
    the scope, where the view takes it (`view_takes_workflow_locks`)."""
    if not view_takes_workflow_locks(user_id, organization_id, team_id):
        yield
        return
    async with agent_graph_attachment_barrier(graph_id):
        yield


@asynccontextmanager
async def alert_condition_delivery_barriers(
    condition_ids: list[str] | set[str] | tuple[str, ...],
    client: Prisma | None = None,
) -> AsyncIterator[Prisma]:
    """The shared side of each condition's lock, held in a transaction of its
    own, which it yields for writes to make under them."""
    request_client = client or prisma
    async with request_client.tx(timeout=LIVE_ACTION_TRANSACTION_TIMEOUT) as tx:
        for condition_id in sorted(set(condition_ids)):
            await _lock_advisory_scope(
                tx, f"alert-condition:{condition_id}", shared=True
            )
        yield tx


@asynccontextmanager
async def alert_condition_mutation_barriers(
    condition_ids: list[str] | set[str] | tuple[str, ...],
) -> AsyncIterator[None]:
    async with prisma.tx(timeout=LIVE_ACTION_TRANSACTION_TIMEOUT) as tx:
        for condition_id in sorted(set(condition_ids)):
            await _lock_advisory_scope(tx, f"alert-condition:{condition_id}")
        yield


@asynccontextmanager
async def alert_condition_identity_mutation_barrier(
    user_id: str, cause_key: str
) -> AsyncIterator[None]:
    async with prisma.tx(timeout=LIVE_ACTION_TRANSACTION_TIMEOUT) as tx:
        await _lock_advisory_scope(
            tx, f"alert-condition-identity:{user_id}:{cause_key}"
        )
        yield


@asynccontextmanager
async def agent_graph_attachment_mutation_barrier(
    graph_id: str,
) -> AsyncIterator[None]:
    async with _request_or_direct_transaction(borrow="locks") as tx:
        async with _one_at_a_time(tx):
            await _lock_advisory_scope(tx, f"agent-graph:{graph_id}")
        active_graphs = _active_graph_scopes.get()
        token = _active_graph_scopes.set(active_graphs | {graph_id})
        try:
            yield
        finally:
            _active_graph_scopes.reset(token)


@asynccontextmanager
async def agent_graph_attachment_barriers(
    graph_ids: list[str] | set[str] | tuple[str, ...],
    client: Prisma | None = None,
) -> AsyncIterator[None]:
    active_graphs = _active_graph_scopes.get()
    graph_ids_to_lock = sorted(set(graph_ids) - active_graphs)
    if not graph_ids_to_lock:
        with _relying_on_the_request():
            yield
        return

    async with _request_or_direct_transaction(client, borrow="locks") as tx:
        async with _one_at_a_time(tx):
            for graph_id in graph_ids_to_lock:
                await _lock_advisory_scope(tx, f"agent-graph:{graph_id}", shared=True)
        token = _active_graph_scopes.set(active_graphs | set(graph_ids_to_lock))
        try:
            yield
        finally:
            _active_graph_scopes.reset(token)


@asynccontextmanager
async def live_agent_graph_access_barrier(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
    graph_id: str,
    graph_version: int,
) -> AsyncIterator[bool]:
    """Whether *user_id* may *access* the workflow version, which lives in the
    scope: the scope's live check, and the workflow's attachment lock held
    while this is open. A view takes that lock only where
    `view_takes_workflow_locks` says, and then answers from what the request
    already read where it can (`_live_context_barrier`'s answers)."""
    if organization_id is None:
        async with agent_graph_attachment_barrier(graph_id):
            yield True
        return

    scope = (user_id, organization_id, team_id)
    active_scopes = _active_live_scopes.get()
    active_graphs = _active_graph_scopes.get()
    unlocked = _unlocked_context(*scope)
    where: AgentGraphWhereInput = {
        "id": graph_id,
        "version": graph_version,
        "organizationId": organization_id,
        "teamId": team_id,
    }
    if access == "view" and not view_takes_workflow_locks(*scope):
        graph = await prisma.agentgraph.find_first(where=where)
        yield graph is not None and _allows_resource_access(unlocked, team_id, access)
        return
    held = _held_read(active_scopes, scope)
    checked = (
        _checked_read(scope, for_view=access == "view")
        if unlocked is None and held is None
        else None
    )
    async with _request_or_direct_transaction(borrow="locks") as tx:
        async with _one_at_a_time(tx):
            if unlocked is not None:
                ctx = unlocked
            elif held is not None:
                ctx = held.ctx
            elif checked is not None:
                ctx = checked
            else:
                await _lock_live_scope(tx, user_id, organization_id, team_id)
                ctx = await _get_live_context(user_id, organization_id, team_id, tx)
                record_checked_read(scope, ctx)
            if graph_id not in active_graphs:
                await _lock_advisory_scope(tx, f"agent-graph:{graph_id}", shared=True)
            graph = await tx.agentgraph.find_first(where=where)
        graph_token = None
        if graph_id not in active_graphs:
            graph_token = _active_graph_scopes.set(active_graphs | {graph_id})
        holding = (
            _holding_read(scope, ctx)
            if unlocked is None and held is None and checked is None
            else nullcontext()
        )
        try:
            with holding:
                yield graph is not None and _allows_resource_access(
                    ctx, team_id, access
                )
        finally:
            if graph_token is not None:
                _active_graph_scopes.reset(graph_token)


def visibility_filter(
    user_id: str,
    organization_id: str | None,
    team_ids: list[str],
    *,
    user_field: str = "userId",
    org_field: str = "organizationId",
    team_field: str = "teamId",
    team_id_restriction: str | None = None,
) -> dict:
    """Build a Prisma OR-clause implementing the visibility rules above.

    With no org context (``organization_id`` is None) this degrades to
    plain personal ownership, preserving pre-org behaviour for internal
    callers that don't resolve a RequestContext.
    """
    if organization_id is None:
        return {user_field: user_id}
    if team_id_restriction is not None:
        return {
            org_field: organization_id,
            team_field: team_id_restriction,
        }

    return {
        "OR": [
            # Org-home rows: visible to every member of the org.
            {org_field: organization_id, team_field: None},
            # Team rows: visible to members of those teams.
            *(
                [{org_field: organization_id, team_field: {"in": team_ids}}]
                if team_ids
                else []
            ),
        ]
    }


async def writable_organization_ids(
    user_id: str, organization_id: str
) -> frozenset[str]:
    """The organizations whose rows a call acting in *organization_id* may
    change: only rows tagged with it. Every row carries an organization."""
    return frozenset({organization_id})


async def is_own_personal_org(user_id: str, organization_id: str) -> bool:
    """Whether *organization_id* is *user_id*'s own personal org: a personal,
    undeleted org they own. A tenancy question, so ask it here rather than of
    the billing ledger's cached owner lookup."""
    membership = await prisma.orgmember.find_first(
        where={
            "userId": user_id,
            "orgId": organization_id,
            "isOwner": True,
            "Org": {"isPersonal": True, "deletedAt": None},
        }
    )
    return membership is not None


def organization_filter(
    organization_ids: Collection[str | None], *, org_field: str = "organizationId"
) -> dict:
    """A Prisma clause matching rows tagged with one of *organization_ids*.
    Every row carries an organization, so ``None`` among them matches none."""
    return {org_field: {"in": sorted(o for o in organization_ids if o is not None)}}


async def require_role_where_resource_lives(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    org_action: OrgAction,
    team_action: TeamAction,
) -> None:
    """Refuse an action on an existing workflow, run or preset that the user's
    role in the resource's own org and team withholds.

    ``requires_resource_permission`` checks the org and team a request names;
    a resource can live in another team than that, so a route acting on one
    checks this too. The roles come from the user's ACTIVE memberships there
    and the role matrix decides. Without such a membership nothing is refused
    here: the route's ownership checks decide, as before.

    Raises:
        NotAuthorizedError: the user's role there withholds the action.
    """
    if not organization_id:
        return
    org_member = await prisma.orgmember.find_first(
        where={"userId": user_id, "orgId": organization_id, "status": "ACTIVE"}
    )
    if org_member is None:
        return
    team_member = (
        await prisma.teammember.find_first(
            where={
                "userId": user_id,
                "teamId": team_id,
                "status": "ACTIVE",
                "Team": {"is": {"orgId": organization_id}},
            }
        )
        if team_id
        else None
    )
    ctx = RequestContext(
        user_id=user_id,
        org_id=organization_id,
        team_id=team_member.teamId if team_member else None,
        is_org_owner=org_member.isOwner,
        is_org_admin=org_member.isAdmin,
        is_org_billing_manager=org_member.isBillingManager,
        is_team_admin=team_member is not None and team_member.isAdmin,
        is_team_billing_manager=(
            team_member is not None and team_member.isBillingManager
        ),
        seat_status="ACTIVE",
    )
    if not check_org_permission(ctx, org_action):
        raise NotAuthorizedError(ORG_ROLE_REFUSAL)
    if team_member is not None and not check_team_permission(ctx, team_action):
        raise NotAuthorizedError("Your role in this workspace doesn't allow this.")
