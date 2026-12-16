"""Tests for the shared org/team visibility predicate."""

import asyncio
from contextlib import ExitStack, asynccontextmanager, nullcontext
from datetime import timedelta
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, call
from uuid import uuid4

import pytest
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, TeamAction
from prisma.errors import DataError, RawQueryError
from prometheus_client import REGISTRY

from backend.data import request_scopes, request_slots, tenancy
from backend.data.checked_calls import (
    after_the_check,
    checking_in_call,
    in_a_checked_call,
)
from backend.data.tenancy import (
    BILLING_ONLY_ORG_ROLE,
    BILLING_ONLY_TEAM_ROLE,
    get_user_team_ids,
    has_live_resource_access,
    is_own_personal_org,
    live_agent_graph_access_barrier,
    organization_filter,
    require_role_where_resource_lives,
    resource_role_refusal,
    visibility_filter,
    writable_organization_ids,
)
from backend.util.exceptions import NotAuthorizedError, ScopeLocksBusyError
from backend.util.settings import LiveLeaseMode


def test_live_action_transaction_timeout_uses_real_minutes():
    assert tenancy.LIVE_ACTION_TRANSACTION_TIMEOUT == timedelta(minutes=31)


def _tx() -> MagicMock:
    """A transaction that answers any statement: a checked write's first one
    outside a request bounds its lock waits (`live_request_transaction`). It
    finds no workflow version (`live_agent_graph_access_barrier`)."""
    tx = MagicMock()
    tx.query_raw = AsyncMock(return_value=[])
    tx.execute_raw = AsyncMock(return_value=0)
    tx.agentgraph.find_first = AsyncMock(return_value=None)
    return tx


@pytest.mark.asyncio
async def test_live_transaction_lease_database_lifecycle_and_health(mocker):
    connected = False
    lease_client = MagicMock()

    def is_connected():
        return connected

    async def connect():
        nonlocal connected
        connected = True

    async def disconnect():
        nonlocal connected
        connected = False

    lease_client.is_connected.side_effect = is_connected
    lease_client.connect = AsyncMock(side_effect=connect)
    lease_client.disconnect = AsyncMock(side_effect=disconnect)
    lease_client.query_raw = AsyncMock(return_value=[{"health_check": 1}])
    mocker.patch.object(tenancy, "live_transaction_lease_prisma", lease_client)

    assert not tenancy.is_live_transaction_lease_database_connected()
    assert await tenancy.connect_live_transaction_lease_database()
    assert not await tenancy.connect_live_transaction_lease_database()
    assert tenancy.is_live_transaction_lease_database_connected()
    lease_client.connect.assert_awaited_once()
    assert await tenancy.check_live_transaction_lease_database()
    await tenancy.disconnect_live_transaction_lease_database()
    assert not tenancy.is_live_transaction_lease_database_connected()


@pytest.mark.asyncio
async def test_live_request_transactions_leave_pool_headroom(mocker):
    active = 0
    peak = 0
    entered = asyncio.Event()
    release = asyncio.Event()

    @asynccontextmanager
    async def transaction(**_kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == request_slots.LIVE_REQUEST_TRANSACTION_LIMIT:
            entered.set()
        try:
            await release.wait()
            yield _tx()
        finally:
            active -= 1

    fake_prisma = MagicMock()
    fake_prisma.tx.side_effect = transaction
    mocker.patch.object(tenancy, "prisma", fake_prisma)

    async def hold_transaction():
        async with tenancy.live_request_transaction():
            pass

    tasks = [
        asyncio.create_task(hold_transaction())
        for _ in range(request_slots.LIVE_REQUEST_TRANSACTION_LIMIT + 3)
    ]
    await asyncio.wait_for(entered.wait(), timeout=10)
    await asyncio.sleep(0)
    assert active == request_slots.LIVE_REQUEST_TRANSACTION_LIMIT
    release.set()
    await asyncio.gather(*tasks)
    assert peak == request_slots.LIVE_REQUEST_TRANSACTION_LIMIT


@pytest.mark.asyncio
async def test_live_request_transaction_reuses_the_current_task_transaction(mocker):
    transaction = MagicMock()
    transaction.__aenter__ = AsyncMock(return_value=MagicMock())
    transaction.__aexit__ = AsyncMock(return_value=False)
    fake_prisma = MagicMock()
    fake_prisma.tx.return_value = transaction
    mocker.patch.object(tenancy, "prisma", fake_prisma)

    async with tenancy.live_request_transaction() as outer:
        async with tenancy.live_request_transaction() as inner:
            assert inner is outer

    fake_prisma.tx.assert_called_once_with(
        timeout=tenancy.LIVE_ACTION_TRANSACTION_TIMEOUT
    )


def _where(*, inside_a_request: bool, checked: bool) -> ExitStack:
    """A request's record, a checked write (`backend.data.checked_calls`),
    both, or neither: any other call outside a request."""
    stack = ExitStack()
    if inside_a_request:
        stack.enter_context(request_scopes.request_scope_record())
    if checked:
        stack.enter_context(checking_in_call())
    return stack


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inside_a_request, checked, bounded",
    [
        (False, True, True),
        (False, False, False),
        (True, False, False),
        (True, True, False),
    ],
    ids=[
        "a checked write outside a request",
        "any other call outside a request",
        "a request",
        "a checked write in a request",
    ],
)
async def test_only_a_checked_write_outside_a_request_is_bounded(
    mocker, inside_a_request: bool, checked: bool, bounded: bool
):
    """A checked write's transaction outside a request lasts 30 s, and its
    first statement bounds every lock wait in it at 10 s. Every other
    transaction, any barrier call that isn't a checked write included, keeps
    its 31 minutes and waits for its locks as long as they take."""
    transaction = MagicMock()
    tx = _tx()
    transaction.__aenter__ = AsyncMock(return_value=tx)
    transaction.__aexit__ = AsyncMock(return_value=False)
    fake_prisma = MagicMock()
    fake_prisma.tx.return_value = transaction
    mocker.patch.object(tenancy, "prisma", fake_prisma)

    with _where(inside_a_request=inside_a_request, checked=checked):
        async with tenancy.live_request_transaction():
            pass

    if bounded:
        fake_prisma.tx.assert_called_once_with(timeout=timedelta(seconds=30))
        tx.query_raw.assert_awaited_once_with(
            "SELECT set_config('lock_timeout', $1, true)", "10000ms"
        )
    else:
        fake_prisma.tx.assert_called_once_with(
            timeout=tenancy.LIVE_ACTION_TRANSACTION_TIMEOUT
        )
        tx.query_raw.assert_not_called()


def _lock_timeout() -> DataError:
    """What Prisma raises for a statement that waited past ``lock_timeout``."""
    return RawQueryError(
        {
            "user_facing_error": {
                "error_code": "P2010",
                "message": "Raw query failed. Code: `55P03`. Message: `ERROR: "
                "canceling statement due to lock timeout`",
                "meta": {
                    "code": "55P03",
                    "message": "ERROR: canceling statement due to lock timeout",
                },
            }
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inside_a_request, checked, raised, expected",
    [
        (False, True, _lock_timeout, ScopeLocksBusyError),
        (False, False, _lock_timeout, RawQueryError),
        (True, True, _lock_timeout, RawQueryError),
        (False, True, lambda: RawQueryError({"user_facing_error": {}}), RawQueryError),
    ],
    ids=[
        "a checked write's lock wait",
        "any other call's",
        "in a request",
        "another database error",
    ],
)
async def test_a_checked_writes_lock_wait_past_the_bound_is_a_retryable_busy_error(
    mocker, inside_a_request, checked, raised, expected
):
    """In a checked write outside a request, a statement that waited out
    ``lock_timeout`` fails the write with an error its clients retry;
    anything else, anywhere else, passes as it is."""
    _fake_transactions(mocker)

    with pytest.raises(expected) as caught:
        with _where(inside_a_request=inside_a_request, checked=checked):
            async with tenancy.live_request_transaction():
                raise raised()

    assert type(caught.value) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("waits_for", "lock"),
    [("scope", "scope"), ("workflow", "agent-graph"), ("work", "work")],
)
async def test_a_busy_error_names_the_lock_its_wait_was_for(mocker, waits_for, lock):
    """The busy answer is counted by the lock the write waited out: the
    check's scope locks, an advisory lock a barrier took, such as a
    workflow's, or a lock the write's own statements took ("work")."""
    _fake_transactions(mocker)
    locks = MagicMock(execute_raw=AsyncMock(side_effect=_lock_timeout()))

    with pytest.raises(ScopeLocksBusyError) as caught:
        with _where(inside_a_request=False, checked=True):
            async with tenancy.live_request_transaction():
                if waits_for == "scope":
                    await tenancy.lock_live_scope_shared(
                        locks, "user-1", "org-1", "team-1"
                    )
                elif waits_for == "workflow":
                    await tenancy._lock_advisory_scope(
                        locks, "agent-graph:graph-1", shared=True
                    )
                else:
                    raise _lock_timeout()

    assert caught.value.lock == lock


@pytest.mark.asyncio
async def test_a_checked_write_waits_for_a_slot_only_so_long(mocker, monkeypatch):
    """Outside a request, a checked write that finds every slot taken waits
    the bound, then is answered busy as a lock wait is, named "slot", which its
    clients ask again on, rather than queueing behind its own first send; once
    a slot frees, the next attempt gets it."""
    _fake_transactions(mocker)
    monkeypatch.setattr(request_slots, "LIVE_REQUEST_SLOT_WAIT_SECONDS", 0.05)
    slots = request_slots.loop_request_slots()
    taken = 0
    try:
        while not slots.locked():
            await slots.acquire()
            taken += 1
        with _where(inside_a_request=False, checked=True):
            async with asyncio.timeout(10):
                with pytest.raises(ScopeLocksBusyError) as busy:
                    async with tenancy.live_request_transaction():
                        pass
                slots.release()
                taken -= 1
                async with tenancy.live_request_transaction():
                    pass
    finally:
        for _ in range(taken):
            slots.release()

    assert busy.value.lock == "slot"


@pytest.mark.asyncio
async def test_a_lock_wait_that_failed_otherwise_names_no_later_busy_error(mocker):
    """A wait for the scope's locks that failed some other way leaves no
    name behind: a later statement of the write's own that waits out the
    bound is answered busy on "work", not on the scope's locks."""
    _fake_transactions(mocker)
    dropped = MagicMock(execute_raw=AsyncMock(side_effect=ConnectionError("dropped")))

    with pytest.raises(ScopeLocksBusyError) as caught:
        with _where(inside_a_request=False, checked=True):
            with pytest.raises(ConnectionError):
                await tenancy.lock_live_scope_shared(
                    dropped, "user-1", "org-1", "team-1"
                )
            async with tenancy.live_request_transaction():
                raise _lock_timeout()

    assert caught.value.lock == "work"


@pytest.mark.asyncio
async def test_a_busy_error_names_a_lock_waited_for_in_a_task_of_its_own(mocker):
    """A wait for the scope's locks in a task of its own, as a barrier's
    can be, is still named on the busy answer: the name travels with the
    error, not with the task that waited."""
    _fake_transactions(mocker)
    locks = MagicMock(execute_raw=AsyncMock(side_effect=_lock_timeout()))

    with pytest.raises(ScopeLocksBusyError) as caught:
        with _where(inside_a_request=False, checked=True):
            async with tenancy.live_request_transaction():
                await asyncio.create_task(
                    tenancy.lock_live_scope_shared(locks, "user-1", "org-1", "team-1")
                )

    assert caught.value.lock == "scope"


def _fake_transactions(mocker, ended: list[str] | None = None) -> MagicMock:
    """A client whose every ``tx()`` is a new transaction; each one's end is
    appended to *ended*."""

    @asynccontextmanager
    async def transaction(**_kwargs):
        yield _tx()
        if ended is not None:
            ended.append("transaction ends")

    fake_prisma = MagicMock()
    fake_prisma.tx.side_effect = transaction
    mocker.patch.object(tenancy, "prisma", fake_prisma)
    return fake_prisma


def _outlived(outcome: str) -> float:
    """Tasks counted as outliving their request's transaction, by outcome."""
    return (
        REGISTRY.get_sample_value(
            "autogpt_live_request_transactions_outlived_total", {"outcome": outcome}
        )
        or 0.0
    )


async def _transaction_in_a_task(**task_options) -> object:
    async def use_transaction():
        async with tenancy.live_request_transaction() as tx:
            return tx

    return await asyncio.create_task(use_transaction(), **task_options)


@pytest.mark.asyncio
async def test_tasks_a_request_starts_share_its_transaction_on_its_one_slot(
    mocker, monkeypatch
):
    """With one slot, the request's: children that asked for slots of their
    own would wait for it while it waits for them. Bounded so a wait fails
    rather than hangs."""
    fake_prisma = _fake_transactions(mocker)
    monkeypatch.setitem(
        request_slots._slots, asyncio.get_running_loop(), asyncio.Semaphore(1)
    )

    async with asyncio.timeout(10):
        async with tenancy.live_request_transaction() as outer:
            children = await asyncio.gather(
                _transaction_in_a_task(), _transaction_in_a_task()
            )

    assert children == [outer, outer]
    fake_prisma.tx.assert_called_once()


@pytest.mark.asyncio
async def test_tasks_sharing_the_requests_transaction_take_turns(mocker):
    _fake_transactions(mocker)
    events: list[str] = []

    async def turn(name: str, tx) -> None:
        async with tenancy._one_at_a_time(tx):
            events.append(f"{name} starts")
            # Hands the loop to the other task, which waits for its turn.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            events.append(f"{name} ends")

    async with tenancy.live_request_transaction() as tx:
        await asyncio.gather(turn("a", tx), turn("b", tx))

    assert events == ["a starts", "a ends", "b starts", "b ends"]


_LIVE_TEAMS_WHERE = {
    "userId": "user",
    "status": "ACTIVE",
    "Team": {"is": {"orgId": "org", "archivedAt": None}},
}


@pytest.mark.asyncio
async def test_team_memberships_are_read_on_the_requests_transaction_in_a_turn(
    mocker,
):
    """Where a barrier on the organization took its locks and read the
    caller's roles, after another task's turn there has ended."""
    fake_prisma = _fake_transactions(mocker)
    events: list[str] = []

    async with tenancy.live_request_transaction() as tx:

        async def read(**_kwargs):
            events.append("read")
            return ["membership"]

        tx.teammember.find_many = AsyncMock(side_effect=read)

        async def other_turn() -> None:
            async with tenancy._one_at_a_time(tx):
                events.append("other starts")
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                events.append("other ends")

        _, memberships = await asyncio.gather(
            other_turn(), tenancy.live_team_memberships("user", "org")
        )

    assert memberships == ["membership"]
    assert events == ["other starts", "other ends", "read"]
    tx.teammember.find_many.assert_awaited_once_with(where=_LIVE_TEAMS_WHERE)
    fake_prisma.teammember.find_many.assert_not_called()


@pytest.mark.asyncio
async def test_team_memberships_outside_a_request_transaction_are_read_plainly(
    mocker,
):
    fake_prisma = _fake_transactions(mocker)
    fake_prisma.teammember.find_many = AsyncMock(return_value=["membership"])

    assert await tenancy.live_team_memberships("user", "org") == ["membership"]
    fake_prisma.teammember.find_many.assert_awaited_once_with(where=_LIVE_TEAMS_WHERE)
    fake_prisma.tx.assert_not_called()


@pytest.mark.asyncio
async def test_the_request_ends_its_transaction_only_between_turns(mocker):
    """A turn under way when the request's barrier ends finishes first."""
    order: list[str] = []
    _fake_transactions(mocker, order)
    in_turn, finish = asyncio.Event(), asyncio.Event()

    async def turn(tx) -> None:
        async with tenancy._one_at_a_time(tx):
            in_turn.set()
            await finish.wait()
            order.append("turn ends")

    turns: list[asyncio.Task] = []

    async def request() -> None:
        async with tenancy.live_request_transaction() as tx:
            turns.append(asyncio.create_task(turn(tx)))
            await in_turn.wait()

    requesting = asyncio.create_task(request())
    async with asyncio.timeout(10):
        await in_turn.wait()
        # The request reaches the end of its barrier and waits for the turn.
        for _ in range(5):
            await asyncio.sleep(0)
        assert order == []
        finish.set()
        await requesting
        await turns[0]

    assert order == ["turn ends", "transaction ends"]


@pytest.mark.asyncio
async def test_a_task_that_outlives_the_requests_transaction_opens_its_own(mocker):
    """It can't share a transaction that has ended: a turn on it is counted
    and refused, and a barrier it enters opens a transaction of its own."""
    fake_prisma = _fake_transactions(mocker)
    later = asyncio.Event()
    outcome: dict[str, object] = {}
    before = _outlived("refused")

    async def outlive(tx) -> None:
        await later.wait()
        with pytest.raises(request_slots.RequestTransactionEnded):
            async with tenancy._one_at_a_time(tx):
                pass
        async with tenancy.live_request_transaction() as own:
            outcome["own"] = own

    async with tenancy.live_request_transaction() as ended:
        outliving = asyncio.create_task(outlive(ended))
    later.set()
    async with asyncio.timeout(10):
        await outliving

    assert outcome["own"] is not ended
    assert fake_prisma.tx.call_count == 2
    assert _outlived("refused") == before + 1


@pytest.mark.asyncio
async def test_work_started_without_the_requests_tenancy_opens_its_own_transaction(
    mocker,
):
    fake_prisma = _fake_transactions(mocker)

    async with tenancy.live_request_transaction() as outer:
        own = await _transaction_in_a_task(
            context=tenancy.context_without_live_tenancy_scopes()
        )

    assert own is not outer
    assert fake_prisma.tx.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("request_transaction_open", [True, False])
async def test_a_leases_own_client_never_takes_a_request_slot(
    mocker, monkeypatch, request_transaction_open: bool
):
    """A lease's barrier passes its own client: inside a request, whether or
    not the request's transaction is open, its transaction is a direct one on
    that client, on the lease pool's slots."""
    _fake_transactions(mocker)
    lease_tx = MagicMock()
    lease_client = MagicMock()
    lease_client.tx.return_value.__aenter__ = AsyncMock(return_value=lease_tx)
    lease_client.tx.return_value.__aexit__ = AsyncMock(return_value=False)
    slots_taken = 0
    take_slot = tenancy.request_slot

    @asynccontextmanager
    async def counted_slot(*, bounded_wait: bool = False):
        nonlocal slots_taken
        slots_taken += 1
        async with take_slot(bounded_wait=bounded_wait):
            yield

    monkeypatch.setattr(tenancy, "request_slot", counted_slot)

    with request_scopes.request_scope_record():
        async with (
            tenancy.live_request_transaction()
            if request_transaction_open
            else nullcontext()
        ):
            async with tenancy._request_or_direct_transaction(lease_client) as tx:
                assert tx is lease_tx

    assert slots_taken == int(request_transaction_open)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inside_a_request, checked, slots, timeout",
    [
        (True, False, 1, tenancy.LIVE_ACTION_TRANSACTION_TIMEOUT),
        (False, True, 1, timedelta(seconds=30)),
        (False, False, 0, tenancy.LIVE_ACTION_TRANSACTION_TIMEOUT),
    ],
    ids=["in a request", "a checked write", "any other call outside a request"],
)
async def test_a_first_workflow_lock_takes_a_slot_in_a_request_or_checked_write(
    mocker,
    monkeypatch,
    inside_a_request: bool,
    checked: bool,
    slots: int,
    timeout: timedelta,
):
    """A personal owner's request or checked write has no barrier transaction
    open when it locks a workflow: that one holds a transaction while the
    call goes on using other pooled connections, so it takes a slot. Any
    other call outside a request takes a plain transaction of its own, as it
    always has."""
    fake_prisma = _fake_transactions(mocker)
    slots_taken = 0
    take_slot = tenancy.request_slot

    @asynccontextmanager
    async def counted_slot(*, bounded_wait: bool = False):
        nonlocal slots_taken
        slots_taken += 1
        async with take_slot(bounded_wait=bounded_wait):
            yield

    monkeypatch.setattr(tenancy, "request_slot", counted_slot)

    with _where(inside_a_request=inside_a_request, checked=checked):
        async with tenancy.agent_graph_attachment_barriers(["graph-1"]):
            pass

    assert slots_taken == slots
    fake_prisma.tx.assert_called_once_with(timeout=timeout)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [True, False])
async def test_asking_for_a_slot_while_the_request_holds_one_is_counted(
    monkeypatch, fail: bool
):
    """A transaction on another client can't be shared, so that one asks for
    a second slot: counted, and refused where the switch is on, as in tests."""
    monkeypatch.setattr(request_slots, "FAIL_NESTED_SLOT_WAITS", fail)
    first, second = MagicMock(), MagicMock()
    for client in (first, second):
        transaction = MagicMock()
        transaction.__aenter__ = AsyncMock(return_value=_tx())
        transaction.__aexit__ = AsyncMock(return_value=False)
        client.tx.return_value = transaction
    before = (
        REGISTRY.get_sample_value("autogpt_live_request_slot_nested_waits_total") or 0.0
    )

    async with tenancy.live_request_transaction(first):
        if fail:
            with pytest.raises(request_slots.NestedRequestSlotWait):
                async with tenancy.live_request_transaction(second):
                    pass
        else:
            async with tenancy.live_request_transaction(second):
                pass

    after = REGISTRY.get_sample_value("autogpt_live_request_slot_nested_waits_total")
    assert after == before + 1
    assert second.tx.call_count == int(not fail)


def _transactions_recording_ends(mocker, order: list[str]) -> None:
    """A client whose every ``tx()`` is a new transaction, and whose end is
    appended to *order*, however it ends."""

    @asynccontextmanager
    async def transaction(**_kwargs):
        try:
            yield _tx()
        finally:
            order.append("transaction ends")

    fake_prisma = MagicMock()
    fake_prisma.tx.side_effect = transaction
    mocker.patch.object(tenancy, "prisma", fake_prisma)


_SCOPE = ("user-1", "org-1", "team-1")
# How a task the request started is inside a barrier on its transaction: a
# barrier that joined the transaction, or one that reuses locks a barrier
# around it took in it.
_INSIDE = {
    "joined": lambda: tenancy.live_request_transaction(),
    "joined by a workflow barrier": lambda: tenancy._request_or_direct_transaction(),
    "reusing the scope's read": lambda: tenancy._live_context_barrier(*_SCOPE),
    "reusing the actor's lock": lambda: tenancy._live_actor_context(*_SCOPE[:2]),
    "reusing workflow locks": lambda: tenancy.agent_graph_attachment_barriers(
        ["graph-1"]
    ),
}


@asynccontextmanager
async def _locks_held_around(inside: str):
    """What a barrier around the task holds, for the barriers that reuse it."""
    if inside == "reusing the scope's read":
        with tenancy._holding_read(_SCOPE, None):
            yield
        return
    if inside == "reusing the actor's lock":
        token = tenancy._active_actor_scopes.set(frozenset({_SCOPE[:2]}))
    elif inside == "reusing workflow locks":
        token = tenancy._active_graph_scopes.set(frozenset({"graph-1"}))
    else:
        yield
        return
    try:
        yield
    finally:
        if inside == "reusing the actor's lock":
            tenancy._active_actor_scopes.reset(token)
        else:
            tenancy._active_graph_scopes.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("inside", list(_INSIDE))
async def test_the_request_ends_a_task_still_inside_a_barrier_on_it_first(
    mocker, inside: str
):
    """A task the request started, still inside a barrier on the request's
    transaction when the request ends it, relies on locks that go with the
    transaction. The request cancels it and waits for it before the
    transaction ends, and counts it with the tasks that outlived it."""
    order: list[str] = []
    _transactions_recording_ends(mocker, order)
    in_barrier = asyncio.Event()
    before = _outlived("cancelled")
    task: asyncio.Task | None = None

    async def stay_inside() -> None:
        try:
            async with _INSIDE[inside]():
                in_barrier.set()
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            order.append("task cancelled")
            raise

    try:
        async with asyncio.timeout(10):
            async with tenancy.live_request_transaction():
                async with _locks_held_around(inside):
                    task = asyncio.create_task(stay_inside())
                    await in_barrier.wait()
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert order == ["task cancelled", "transaction ends"]
    assert _outlived("cancelled") == before + 1


# Each barrier that joins the request's transaction only to take its locks,
# and read under them: what it guards writes on its own connection.
_LOCK_ONLY_BORROWS = {
    "a scope's check": lambda: tenancy._live_context_barrier(*_SCOPE),
    "the actor's lock": lambda: tenancy._live_actor_context(*_SCOPE[:2]),
    "a workflow's attachment": lambda: tenancy.agent_graph_attachment_barriers(
        ["graph-1"]
    ),
    "a change to a workflow's attachments": lambda: (
        tenancy.agent_graph_attachment_mutation_barrier("graph-1")
    ),
    "a workflow version's access": lambda: tenancy.live_agent_graph_access_barrier(
        *_SCOPE, "execute", "graph-1", 1
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("barrier", list(_LOCK_ONLY_BORROWS))
async def test_a_barrier_that_borrows_the_transaction_for_its_locks_isnt_counted(
    mocker, barrier: str
):
    """Joined only for its locks, it doesn't count as borrowing the
    transaction for data, so a checked write around it that has returned is
    answered once even if ending the transaction fails
    (`live_request_transaction`). Code that joins the transaction without
    saying what for is counted."""
    _transactions_recording_ends(mocker, [])

    async with tenancy.live_request_transaction(borrow="locks"):
        before = _borrowed_for_data()
        async with _LOCK_ONLY_BORROWS[barrier]():
            pass
        after_the_barrier = _borrowed_for_data()
        async with tenancy._request_or_direct_transaction():
            pass
        async with tenancy.live_request_transaction():
            pass
        after_other_code = _borrowed_for_data()

    assert (before, after_the_barrier, after_other_code) == (0, 0, 2)


def _borrowed_for_data() -> int:
    """How many times the transaction open on this task has been borrowed
    for data, by its opener or by code it was handed out to."""
    active = tenancy._active_live_request_transaction.get()
    assert active is not None, "no transaction is open on this task"
    return active.borrowed_for_data


@pytest.mark.asyncio
async def test_a_hand_out_for_anything_but_locks_counts_as_one_for_data():
    """A kind of borrow added later is counted as one for data until it is
    taught otherwise, so it errs toward failing a checked write."""
    shared = tenancy._RequestTransaction(MagicMock(), MagicMock(), borrow="locks")
    with shared.hand_out("locks"):
        pass
    with shared.hand_out(cast(tenancy.Borrow, "a kind added later")):
        pass

    assert shared.borrowed_for_data == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("opened_for", "counted"),
    [("locks", 0), ("data", 1), (cast(tenancy.Borrow, "a kind added later"), 1)],
    ids=["for locks", "for data", "for a kind added later"],
)
async def test_the_openers_own_borrow_counts_as_a_hand_out_does(
    opened_for: tenancy.Borrow, counted: int
):
    """The code that opens the transaction runs on it too: opened for
    anything but "locks", it is counted as borrowed for data, as a hand-out
    to code that joins it is."""
    opened = tenancy._RequestTransaction(MagicMock(), MagicMock(), borrow=opened_for)

    assert opened.borrowed_for_data == counted


def _transactions_failing_to_end(mocker) -> None:
    """A client whose every transaction fails to end once the work it guarded
    has returned, as one the engine ended past its bound does: its commit
    raises. Work that raises ends it with the work's own error."""

    @asynccontextmanager
    async def transaction(**_kwargs):
        yield _tx()
        raise RuntimeError("Transaction already closed")

    fake_prisma = MagicMock()
    fake_prisma.tx.side_effect = transaction
    mocker.patch.object(tenancy, "prisma", fake_prisma)


async def _join(borrow: tenancy.Borrow | None, on_another_task: bool) -> None:
    """Join the transaction open on this task for *borrow*, on this task or on
    one it starts; with None, join nothing."""
    if borrow is None:
        return

    async def joined() -> None:
        async with tenancy._request_or_direct_transaction(borrow=borrow):
            pass

    if on_another_task:
        await asyncio.create_task(joined())
    else:
        await joined()


# The two ways a checked write opens a transaction with nothing open yet:
# directly, or through a barrier's own transaction, which outside a request
# stands in for the call's (`_request_or_direct_transaction`).
_OPENERS = {
    "opened directly": lambda borrow: tenancy.live_request_transaction(borrow=borrow),
    "opened by a barrier": lambda borrow: tenancy._request_or_direct_transaction(
        borrow=borrow
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("opener", list(_OPENERS))
@pytest.mark.parametrize(
    ("opened_for", "borrow", "on_another_task", "fails_the_call"),
    [
        ("locks", None, False, False),
        ("locks", "locks", False, False),
        ("locks", "locks", True, False),
        ("locks", "data", False, True),
        ("locks", "data", True, True),
        ("data", None, False, True),
    ],
    ids=[
        "nothing borrowed",
        "a borrow for locks",
        "a borrow for locks on another task",
        "a borrow for data",
        "a borrow for data on another task",
        "opened for data",
    ],
)
async def test_in_a_checked_write_a_transaction_that_fails_to_end_fails_the_call_only_if_borrowed_for_data(
    mocker,
    opener: str,
    opened_for: tenancy.Borrow,
    borrow: tenancy.Borrow | None,
    on_another_task: bool,
    fails_the_call: bool,
):
    """The work the transaction guarded has returned when ending it fails, as
    when it outlived its bound. In a checked write that work stands unless
    the transaction was borrowed for data, by its opener, by this task or by
    one it started: the failure is recorded on the call
    (`transaction_overran`), not raised. Borrowed for data, what was written
    through it ended with it, so the failure is the call's."""
    _transactions_failing_to_end(mocker)
    failure: str | None = None

    with checking_in_call() as call:
        try:
            async with _OPENERS[opener](opened_for):
                await _join(borrow, on_another_task)
        except RuntimeError as error:
            failure = str(error)

    closed = "Transaction already closed"
    assert {
        "the call failed with": failure,
        "recorded on the call": [str(error) for error in call.overruns],
    } == (
        {"the call failed with": closed, "recorded on the call": []}
        if fails_the_call
        else {"the call failed with": None, "recorded on the call": [closed]}
    )


# The two openers, with what the transaction is borrowed for left unsaid, as
# most callers leave it.
_OPENED_UNSAID = {
    "opened directly": lambda: tenancy.live_request_transaction(),
    "opened by a barrier": lambda: tenancy._request_or_direct_transaction(),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("opener", list(_OPENED_UNSAID))
async def test_a_transaction_opened_without_saying_what_for_is_borrowed_for_data(
    mocker, opener: str
):
    """Left unsaid, a transaction is opened for data, which fails safe: in a
    checked write, its failure to end fails the call rather than being
    recorded as an overrun. A default of "locks" would let a write through
    it stand when its transaction rolled back."""
    _transactions_failing_to_end(mocker)
    failure: str | None = None

    with checking_in_call() as call:
        try:
            async with _OPENED_UNSAID[opener]():
                pass
        except RuntimeError as error:
            failure = str(error)

    assert {"the call failed with": failure, "recorded": call.overruns} == {
        "the call failed with": "Transaction already closed",
        "recorded": [],
    }


@pytest.mark.asyncio
async def test_a_transaction_whose_work_failed_fails_with_that_work(mocker):
    """Only work that has returned is answered for: in a checked write too, a
    transaction whose work raised fails the call with the work's own error."""
    _transactions_failing_to_end(mocker)

    with checking_in_call() as call:
        with pytest.raises(ValueError, match="the work failed"):
            async with tenancy.live_request_transaction():
                raise ValueError("the work failed")

    assert call.overruns == []


@pytest.mark.asyncio
async def test_outside_a_checked_write_a_transaction_that_fails_to_end_fails_the_call(
    mocker,
):
    """A request's transaction, or any other call's, fails the call when it
    fails to end, as it always has: only a checked write answers for the
    work its transaction guarded."""
    _transactions_failing_to_end(mocker)

    with pytest.raises(RuntimeError, match="Transaction already closed"):
        async with tenancy.live_request_transaction():
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["in its barrier's body", "in a turn"])
async def test_a_task_that_ignores_its_cancel_holds_the_request_only_up_to_the_bound(
    mocker, monkeypatch, where: str
):
    """A task inside a barrier on the request's transaction that ignores the
    request's cancel is waited for, and so is a turn it holds, only up to the
    bound: then the request ends its transaction without it and counts it
    unfinished, rather than holding its slot for good."""
    order: list[str] = []
    _transactions_recording_ends(mocker, order)
    monkeypatch.setattr(request_slots, "LIVE_REQUEST_JOINED_TASKS_WAIT_SECONDS", 0.2)
    in_barrier, let_go = asyncio.Event(), asyncio.Event()
    before = _outlived("unfinished")
    tasks: list[asyncio.Task] = []

    async def ignore_the_cancel() -> None:
        async with tenancy.live_request_transaction() as tx:
            turn = tenancy._one_at_a_time(tx) if where == "in a turn" else nullcontext()
            async with turn:
                in_barrier.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    # Swallowed: it goes on until the test lets it go.
                    await let_go.wait()
        order.append("task ends")

    async def request() -> None:
        async with tenancy.live_request_transaction():
            tasks.append(asyncio.create_task(ignore_the_cancel()))
            await in_barrier.wait()

    requesting = asyncio.create_task(request())
    try:
        # Far longer than the bound: the request ends without the task.
        done, _ = await asyncio.wait({requesting}, timeout=10)
        assert requesting in done
        assert order == ["transaction ends"]
        assert _outlived("unfinished") == before + 1
    finally:
        let_go.set()
        async with asyncio.timeout(10):
            await asyncio.gather(requesting, *tasks, return_exceptions=True)

    assert order == ["transaction ends", "task ends"]


@pytest.mark.asyncio
async def test_a_cancelled_task_that_then_uses_the_transaction_is_counted_once(
    mocker,
):
    """A task the request cancelled that goes on to use the ended transaction
    is refused, and counted once: as cancelled, not again as refused."""
    _transactions_recording_ends(mocker, [])
    in_barrier = asyncio.Event()
    before = {outcome: _outlived(outcome) for outcome in ("cancelled", "refused")}
    refused: list[bool] = []
    task: asyncio.Task | None = None

    async def use_it_after_the_cancel() -> None:
        async with tenancy.live_request_transaction() as tx:
            in_barrier.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                with pytest.raises(request_slots.RequestTransactionEnded):
                    async with tenancy._one_at_a_time(tx):
                        pass
                refused.append(True)
                raise

    try:
        async with asyncio.timeout(10):
            async with tenancy.live_request_transaction():
                task = asyncio.create_task(use_it_after_the_cancel())
                await in_barrier.wait()
    finally:
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    assert refused == [True]
    assert _outlived("cancelled") == before["cancelled"] + 1
    assert _outlived("refused") == before["refused"]


@pytest.mark.asyncio
@pytest.mark.parametrize("leaves", ["the inner barrier", "both barriers"])
async def test_a_task_is_inside_until_it_leaves_its_outermost_barrier(
    mocker, leaves: str
):
    """Barriers nest. A task that has left the inner of two barriers on the
    request's transaction is still inside the outer one, so the request ends
    it; one that has left both goes on, neither cancelled nor counted."""
    order: list[str] = []
    _transactions_recording_ends(mocker, order)
    paused, go_on = asyncio.Event(), asyncio.Event()
    before = _outlived("cancelled")
    task: asyncio.Task | None = None

    async def pause() -> None:
        paused.set()
        await go_on.wait()

    async def visit() -> None:
        try:
            async with tenancy.live_request_transaction():
                async with tenancy._request_or_direct_transaction():
                    pass
                if leaves == "the inner barrier":
                    await pause()
            if leaves == "both barriers":
                await pause()
            order.append("task ends")
        except asyncio.CancelledError:
            order.append("task cancelled")
            raise

    try:
        async with asyncio.timeout(10):
            async with tenancy.live_request_transaction():
                task = asyncio.create_task(visit())
                await paused.wait()
            go_on.set()
            await asyncio.gather(task, return_exceptions=True)
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    if leaves == "the inner barrier":
        assert order == ["task cancelled", "transaction ends"]
        assert _outlived("cancelled") == before + 1
    else:
        assert order == ["transaction ends", "task ends"]
        assert _outlived("cancelled") == before


@pytest.mark.asyncio
async def test_a_second_cancel_doesnt_end_the_transaction_before_a_turn_under_way(
    mocker,
):
    """Cancelled again while it waits for a turn under way, the request still
    ends its transaction only once the turn has ended, and then is cancelled."""
    order: list[str] = []
    _transactions_recording_ends(mocker, order)
    in_turn, finish, ending = asyncio.Event(), asyncio.Event(), asyncio.Event()
    end_joined_tasks = tenancy._RequestTransaction.end_joined_tasks

    async def signalling_end(self) -> None:
        ending.set()
        await end_joined_tasks(self)

    mocker.patch.object(tenancy._RequestTransaction, "end_joined_tasks", signalling_end)

    async def turn(tx) -> None:
        async with tenancy._one_at_a_time(tx):
            in_turn.set()
            await finish.wait()
            order.append("turn ends")

    turns: list[asyncio.Task] = []

    async def request() -> None:
        async with tenancy.live_request_transaction() as tx:
            turns.append(asyncio.create_task(turn(tx)))
            await in_turn.wait()

    requesting = asyncio.create_task(request())
    async with asyncio.timeout(10):
        await in_turn.wait()
        # The request has reached the end of its barrier and waits for the turn.
        await ending.wait()
        requesting.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert order == []
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await requesting
        await turns[0]

    assert order == ["turn ends", "transaction ends"]


@pytest.mark.asyncio
async def test_a_task_asking_for_a_turn_it_holds_is_refused(mocker):
    """Turns don't nest: the lock isn't reentrant, so a second turn would wait
    for the task's own first one for good. Bounded, so it fails rather than
    hangs."""
    _transactions_recording_ends(mocker, [])

    async with asyncio.timeout(10):
        async with tenancy.live_request_transaction() as tx:
            async with tenancy._one_at_a_time(tx):
                with pytest.raises(RuntimeError, match="turns don't nest"):
                    async with tenancy._one_at_a_time(tx):
                        pass


def test_no_org_degrades_to_personal_ownership():
    assert visibility_filter("u1", None, []) == {"userId": "u1"}


def test_org_filter_covers_own_orghome_and_team_rows():
    where = visibility_filter("u1", "org-1", ["team-a", "team-b"])
    assert where == {
        "OR": [
            {
                "userId": "u1",
                "organizationId": None,
            },
            {"organizationId": "org-1", "teamId": None},
            {"organizationId": "org-1", "teamId": {"in": ["team-a", "team-b"]}},
        ]
    }


def test_org_filter_without_teams_omits_team_clause():
    where = visibility_filter("u1", "org-1", [])
    assert where == {
        "OR": [
            {
                "userId": "u1",
                "organizationId": None,
            },
            {"organizationId": "org-1", "teamId": None},
        ]
    }


def test_team_restriction_is_exact_even_for_owned_rows():
    assert visibility_filter(
        "u1",
        "org-1",
        ["team-a", "team-b"],
        team_id_restriction="team-a",
    ) == {
        "organizationId": "org-1",
        "teamId": "team-a",
    }


def test_custom_field_names():
    where = visibility_filter(
        "u1",
        "org-1",
        [],
        user_field="owningUserId",
        org_field="owningOrgId",
    )
    assert where["OR"][0] == {
        "owningUserId": "u1",
        "owningOrgId": None,
    }


def _org_member(*, owner=False, admin=False, billing=False) -> SimpleNamespace:
    return SimpleNamespace(isOwner=owner, isAdmin=admin, isBillingManager=billing)


def _team_member(team_id: str, *, admin=False, billing=False) -> SimpleNamespace:
    return SimpleNamespace(teamId=team_id, isAdmin=admin, isBillingManager=billing)


@pytest.fixture
def members(mocker):
    """The org and team membership rows the lookups below read."""
    client = MagicMock()
    client.orgmember.find_first = AsyncMock(return_value=_org_member())
    client.teammember.find_many = AsyncMock(return_value=[])
    client.teammember.find_first = AsyncMock(return_value=None)
    mocker.patch.object(tenancy, "prisma", client)
    return client


@pytest.mark.asyncio
async def test_get_user_team_ids_filters_active_org_memberships(mocker):
    m1 = MagicMock()
    m1.teamId = "team-a"
    m1.isAdmin = False
    m1.isBillingManager = False
    billing_only = MagicMock()
    billing_only.teamId = "team-billing"
    billing_only.isAdmin = False
    billing_only.isBillingManager = True
    admin_and_billing = MagicMock()
    admin_and_billing.teamId = "team-admin"
    admin_and_billing.isAdmin = True
    admin_and_billing.isBillingManager = True
    mock_prisma = MagicMock()
    mock_prisma.orgmember.find_first = AsyncMock(
        return_value=MagicMock(isOwner=False, isAdmin=False, isBillingManager=False)
    )
    mock_prisma.teammember.find_many = AsyncMock(
        return_value=[m1, billing_only, admin_and_billing]
    )
    mocker.patch.object(tenancy, "prisma", mock_prisma)

    result = await get_user_team_ids("u1", "org-1")

    assert result == ["team-a", "team-admin"]
    where = mock_prisma.teammember.find_many.call_args.kwargs["where"]
    assert where["userId"] == "u1"
    assert where["status"] == "ACTIVE"
    assert where["Team"] == {"is": {"orgId": "org-1", "archivedAt": None}}


@pytest.mark.asyncio
async def test_get_user_team_ids_excludes_org_billing_only_member(mocker):
    mock_prisma = MagicMock()
    mock_prisma.orgmember.find_first = AsyncMock(
        return_value=MagicMock(isOwner=False, isAdmin=False, isBillingManager=True)
    )
    mock_prisma.teammember.find_many = AsyncMock()
    mocker.patch.object(tenancy, "prisma", mock_prisma)

    assert await get_user_team_ids("u1", "org-1") == []
    mock_prisma.teammember.find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_live_resource_lease_holds_and_releases_barrier(mocker):
    entered = False
    exited = False
    request_limited = True

    @asynccontextmanager
    async def barrier(*_args, **kwargs):
        nonlocal entered, exited, request_limited
        entered = True
        request_limited = kwargs["request_limited"]
        try:
            yield True
        finally:
            exited = True

    mocker.patch.object(tenancy, "live_resource_access_barrier", barrier)

    lease_id = await tenancy.acquire_live_resource_lease(
        "user-1", "org-1", "team-1", "execute"
    )

    assert lease_id is not None
    assert entered is True
    assert request_limited is False
    assert exited is False
    assert await tenancy.release_live_resource_lease(lease_id) is True
    assert exited is True
    assert await tenancy.release_live_resource_lease(lease_id) is False


@pytest.mark.asyncio
async def test_resource_acquisition_timeout_cleans_an_unclaimed_holder(mocker):
    entered = asyncio.Event()

    @asynccontextmanager
    async def blocked(*_args, **_kwargs):
        entered.set()
        await asyncio.Event().wait()
        yield True

    mocker.patch.object(tenancy, "live_resource_access_barrier", blocked)
    mocker.patch.object(tenancy, "LIVE_LEASE_ACQUISITION_TIMEOUT_SECONDS", 0.01)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            tenancy.acquire_live_resource_lease("owner", "org", None, "execute"), 5
        )
    assert entered.is_set()
    assert not tenancy._live_transaction_lease_holders
    assert not tenancy._live_resource_leases
    assert tenancy._get_live_transaction_lease_slots("resource")._value == 3


@pytest.mark.asyncio
async def test_abandoned_resource_holder_expires_and_restores_capacity(mocker):
    @asynccontextmanager
    async def allowed(*_args, **_kwargs):
        yield True

    mocker.patch.object(tenancy, "live_resource_access_barrier", allowed)
    mocker.patch.object(tenancy, "LIVE_RESOURCE_LEASE_TIMEOUT_SECONDS", 0.01)
    lease = await tenancy.acquire_live_resource_lease("owner", "org", None, "execute")
    assert lease is not None
    holder = tenancy._live_resource_leases[lease][1]
    await asyncio.wait_for(holder, 5)
    assert not await tenancy.is_live_resource_lease_active(lease)
    assert not tenancy._live_transaction_lease_holders
    assert tenancy._get_live_transaction_lease_slots("resource")._value == 3


@pytest.mark.asyncio
async def test_nested_persistent_lease_classes_make_progress_without_deadlock(mocker):
    active = {"resource": 0, "attachment": 0, "delivery": 0}
    peak = {"resource": 0, "attachment": 0, "delivery": 0}
    first_wave_ready = asyncio.Event()
    release_first_wave = asyncio.Event()
    innermost = 0

    @asynccontextmanager
    async def resource_barrier(*_args, **kwargs):
        assert kwargs["client"] is tenancy.live_transaction_lease_prisma
        active["resource"] += 1
        peak["resource"] = max(peak["resource"], active["resource"])
        try:
            yield True
        finally:
            active["resource"] -= 1

    @asynccontextmanager
    async def attachment_barrier(_graph_ids, *, client=None):
        assert client is tenancy.live_transaction_lease_prisma
        active["attachment"] += 1
        peak["attachment"] = max(peak["attachment"], active["attachment"])
        try:
            yield
        finally:
            active["attachment"] -= 1

    @asynccontextmanager
    async def delivery_barrier(_condition_ids, *, client=None):
        nonlocal innermost
        assert client is tenancy.live_transaction_lease_prisma
        active["delivery"] += 1
        peak["delivery"] = max(peak["delivery"], active["delivery"])
        innermost += 1
        if innermost == tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT:
            first_wave_ready.set()
        try:
            yield
        finally:
            active["delivery"] -= 1

    mocker.patch.object(tenancy, "live_resource_access_barrier", resource_barrier)
    mocker.patch.object(tenancy, "agent_graph_attachment_barriers", attachment_barrier)
    mocker.patch.object(tenancy, "alert_condition_delivery_barriers", delivery_barrier)

    async def run_nested_chain(index: int):
        resource_id = await tenancy.acquire_live_resource_lease(
            f"user-{index}", "org-1", None, "execute"
        )
        assert resource_id is not None
        attachment_id = await tenancy.acquire_agent_graph_attachment_lease(
            [f"graph-{index}"]
        )
        delivery_id = await tenancy.acquire_alert_condition_delivery_lease(
            [f"condition-{index}"]
        )
        if index < tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT:
            await release_first_wave.wait()
        assert await tenancy.release_alert_condition_delivery_lease(delivery_id)
        assert await tenancy.release_agent_graph_attachment_lease(attachment_id)
        assert await tenancy.release_live_resource_lease(resource_id)

    tasks = [
        asyncio.create_task(run_nested_chain(index))
        for index in range(tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT + 1)
    ]
    await asyncio.wait_for(first_wave_ready.wait(), timeout=10)
    await asyncio.sleep(0)
    assert active == {
        "resource": tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT,
        "attachment": tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT,
        "delivery": tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT,
    }
    assert not any(task.done() for task in tasks)

    release_first_wave.set()
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)
    assert peak == {
        "resource": tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT,
        "attachment": tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT,
        "delivery": tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT,
    }
    assert active == {"resource": 0, "attachment": 0, "delivery": 0}


@pytest.mark.asyncio
async def test_a_refused_resource_lease_holds_nothing(mocker):
    """When the barrier refuses access, no lease is granted: its body is
    closed, no holder is left and the slot is free again."""
    exited = False

    @asynccontextmanager
    async def refused(*_args, **_kwargs):
        nonlocal exited
        try:
            yield False
        finally:
            exited = True

    mocker.patch.object(tenancy, "live_resource_access_barrier", refused)

    lease_id = await tenancy.acquire_live_resource_lease(
        "user-1", "org-1", None, "execute"
    )

    assert lease_id is None
    assert exited is True
    assert not tenancy._live_resource_leases
    assert not tenancy._live_transaction_lease_holders
    assert (
        tenancy._get_live_transaction_lease_slots("resource")._value
        == tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT
    )


@pytest.mark.asyncio
async def test_a_refused_named_lease_may_be_asked_for_again(mocker):
    """A refused lease was never granted, so its name isn't remembered as
    released: a retry of the acquire asks again and is refused again, rather
    than being told its caller gave the lease up."""

    @asynccontextmanager
    async def refused(*_args, **_kwargs):
        yield False

    mocker.patch.object(tenancy, "live_resource_access_barrier", refused)

    for _ in range(2):
        lease_id = await tenancy.acquire_live_resource_lease(
            "user-1", "org-1", None, "execute", lease_id="named", idle_seconds=10
        )
        assert lease_id is None

    assert not tenancy._live_resource_leases
    assert not tenancy._live_transaction_lease_holders


@pytest.mark.asyncio
async def test_a_named_scopes_lease_is_held_under_its_name_until_released(mocker):
    """The multi-scope lease takes a caller's name too: granted under it, with
    the scopes the barrier allowed, deduplicated and sorted, and held until
    released."""
    asked: list[list[tuple[str, str | None]]] = []

    @asynccontextmanager
    async def barrier(_user_id, normalized, _access):
        asked.append(normalized)
        yield [normalized[0]]

    mocker.patch.object(tenancy, "_live_resource_scopes_lease_barrier", barrier)
    # A fresh name: a released one stays remembered in the module's table.
    name = f"scopes-lease-{uuid4()}"

    lease_id, authorized = await tenancy.acquire_live_resource_scopes_lease(
        "user-1",
        [("org-1", "team-1"), ("org-1", None), ("org-1", None)],
        "view",
        lease_id=name,
        idle_seconds=10,
    )

    assert (lease_id, authorized) == (name, [("org-1", None)])
    assert asked == [[("org-1", None), ("org-1", "team-1")]]
    assert await tenancy.is_live_resource_lease_active(name)
    assert await tenancy.release_live_resource_lease(name)
    assert not tenancy._live_resource_leases


@pytest.mark.asyncio
async def test_a_store_listing_version_lease_holds_its_row_until_released(mocker):
    tx = _store_listing_transaction(mocker, rows=[{"id": "version-1"}])

    lease_id = await tenancy.acquire_store_listing_version_delivery_lease("version-1")

    assert await tenancy.is_store_listing_version_delivery_lease_active(lease_id)
    tx.query_raw.assert_awaited_once()
    assert "FOR SHARE" in tx.query_raw.await_args.args[0]
    assert await tenancy.release_store_listing_version_delivery_lease(lease_id)
    assert not await tenancy.is_store_listing_version_delivery_lease_active(lease_id)
    assert not tenancy._live_transaction_lease_holders


@pytest.mark.asyncio
async def test_a_gone_store_listing_version_gets_no_lease(mocker):
    _store_listing_transaction(mocker, rows=[])

    with pytest.raises(ValueError, match="no longer exists"):
        await tenancy.acquire_store_listing_version_delivery_lease("version-1")

    assert not tenancy._live_transaction_lease_holders


@pytest.mark.asyncio
async def test_releasing_all_notification_source_leases_ends_every_kind(mocker):
    _store_listing_transaction(mocker, rows=[{"id": "version-1"}])

    @asynccontextmanager
    async def condition_barrier(_condition_ids, *, client=None):
        yield

    mocker.patch.object(tenancy, "alert_condition_delivery_barriers", condition_barrier)
    alert = await tenancy.acquire_alert_condition_delivery_lease(["condition-1"])
    version = await tenancy.acquire_store_listing_version_delivery_lease("version-1")

    await tenancy.release_all_notification_source_leases()

    assert not await tenancy.is_alert_condition_delivery_lease_active(alert)
    assert not await tenancy.is_store_listing_version_delivery_lease_active(version)
    assert not tenancy._live_transaction_lease_holders


def _store_listing_transaction(mocker, *, rows: list[dict]) -> MagicMock:
    """A lease slot whose transaction's ``FOR SHARE`` read returns *rows*."""
    tx = MagicMock()
    tx.query_raw = AsyncMock(return_value=rows)
    client = MagicMock()

    @asynccontextmanager
    async def transaction(*_args, **_kwargs):
        yield tx

    client.tx = transaction

    @asynccontextmanager
    async def slot(_lease_class):
        yield client

    mocker.patch.object(tenancy, "_live_transaction_lease_slot", slot)
    return tx


@pytest.mark.asyncio
async def test_personal_resource_lease_bypasses_persistent_transaction_pool(mocker):
    @asynccontextmanager
    async def barrier(*_args, **kwargs):
        assert kwargs.get("client") is None
        yield True

    slot = mocker.patch.object(tenancy, "_live_transaction_lease_slot")
    mocker.patch.object(tenancy, "live_resource_access_barrier", barrier)

    lease_id = await tenancy.acquire_live_resource_lease(
        "user-1", None, None, "execute"
    )

    assert lease_id is not None
    slot.assert_not_called()
    assert await tenancy.release_live_resource_lease(lease_id)


@pytest.mark.asyncio
async def test_cancel_queued_resource_lease_acquisition_restores_holder_registry(
    mocker,
):
    @asynccontextmanager
    async def barrier(*_args, **_kwargs):
        yield True

    mocker.patch.object(tenancy, "live_resource_access_barrier", barrier)
    active_ids = await asyncio.gather(
        *(
            tenancy.acquire_live_resource_lease(
                f"active-user-{index}", "org-1", None, "execute"
            )
            for index in range(tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT)
        )
    )
    queued = asyncio.create_task(
        tenancy.acquire_live_resource_lease("queued-user", "org-1", None, "execute")
    )
    await asyncio.sleep(0)
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(queued, timeout=10)

    assert len(tenancy._live_transaction_lease_holders) == len(active_ids)
    for lease_id in active_ids:
        assert lease_id is not None
        assert await tenancy.release_live_resource_lease(lease_id)
    assert not tenancy._live_transaction_lease_holders


@pytest.mark.asyncio
async def test_shutdown_cancels_active_and_queued_lease_holders(mocker):
    @asynccontextmanager
    async def barrier(*_args, **_kwargs):
        yield True

    mocker.patch.object(tenancy, "live_resource_access_barrier", barrier)
    active_ids = await asyncio.gather(
        *(
            tenancy.acquire_live_resource_lease(
                f"active-user-{index}", "org-1", None, "execute"
            )
            for index in range(tenancy.LIVE_TRANSACTION_LEASE_CLASS_LIMIT)
        )
    )
    queued = asyncio.create_task(
        tenancy.acquire_live_resource_lease("queued-user", "org-1", None, "execute")
    )
    for _ in range(10):
        if len(tenancy._live_transaction_lease_holders) == len(active_ids) + 1:
            break
        await asyncio.sleep(0)
    assert len(tenancy._live_transaction_lease_holders) == len(active_ids) + 1

    await tenancy.release_all_live_transaction_leases()

    for _ in range(10):
        if queued.done():
            break
        await asyncio.sleep(0)
    assert queued.done()
    with pytest.raises(asyncio.CancelledError):
        await queued
    assert not tenancy._live_transaction_lease_holders
    assert all(lease_id is not None for lease_id in active_ids)
    active_statuses = await asyncio.gather(
        *(
            tenancy.is_live_resource_lease_active(lease_id)
            for lease_id in active_ids
            if lease_id is not None
        )
    )
    assert not any(active_statuses)


@pytest.mark.asyncio
async def test_graph_attachment_lease_holds_sorted_scope_until_release(mocker):
    entered_ids: list[str] | None = None
    exited = False

    @asynccontextmanager
    async def barrier(graph_ids, *, client=None):
        nonlocal entered_ids, exited
        assert client is tenancy.live_transaction_lease_prisma
        entered_ids = sorted(graph_ids)
        try:
            yield
        finally:
            exited = True

    mocker.patch.object(tenancy, "agent_graph_attachment_barriers", barrier)

    lease_id = await tenancy.acquire_agent_graph_attachment_lease(
        ["graph-b", "graph-a", "graph-b"]
    )

    assert entered_ids == ["graph-a", "graph-b"]
    assert exited is False
    assert await tenancy.release_agent_graph_attachment_lease(lease_id) is True
    assert exited is True


def _membership_row(*, org_billing=False, team_billing=False) -> dict:
    """The one row the live membership read returns: an ordinary org member,
    in the named team."""
    return {
        "isOwner": False,
        "isAdmin": False,
        "isBillingManager": org_billing,
        "isPersonal": False,
        "inTeam": True,
        "teamIsDefault": False,
        "teamIsAdmin": False,
        "teamIsBillingManager": team_billing,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("access", ["view", "create", "execute"])
@pytest.mark.parametrize(
    "row, allowed",
    [
        (_membership_row(), True),
        (_membership_row(team_billing=True), False),
        (_membership_row(org_billing=True), False),
    ],
    ids=["plain member", "billing-only team role", "billing-only org role"],
)
async def test_live_resource_access_follows_the_roles_read(
    mocker, access, row, allowed
):
    mock_prisma = MagicMock()
    mock_prisma.query_raw = AsyncMock(return_value=[row])
    mocker.patch.object(tenancy, "prisma", mock_prisma)

    assert await has_live_resource_access("u1", "org-1", "team-1", access) is allowed
    assert mock_prisma.query_raw.await_args.args[1:] == ("u1", "org-1", "team-1")


@pytest.mark.asyncio
async def test_no_live_team_membership_is_no_access(mocker):
    mock_prisma = MagicMock()
    mock_prisma.query_raw = AsyncMock(
        return_value=[{**_membership_row(), "inTeam": False}]
    )
    mocker.patch.object(tenancy, "prisma", mock_prisma)

    assert await has_live_resource_access("u1", "org-1", "team-1", "view") is False


_LOCK = "pg_advisory_xact_lock_shared(hashtextextended(${}, 0))"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "team_id, actor_scope_locked, keys",
    [
        (
            "team-1",
            False,
            ["tenancy:org-user:org-1:u1", "tenancy:org:org-1", "tenancy:team:team-1"],
        ),
        (None, False, ["tenancy:org-user:org-1:u1", "tenancy:org:org-1"]),
        ("team-1", True, ["tenancy:org:org-1", "tenancy:team:team-1"]),
        (None, True, ["tenancy:org:org-1"]),
    ],
    ids=["team", "org home", "team, actor held", "org home, actor held"],
)
async def test_a_scope_is_locked_in_one_statement_in_writer_order(
    team_id, actor_scope_locked, keys
):
    client = MagicMock()
    client.execute_raw = AsyncMock()

    await tenancy._lock_live_scope(
        client, "u1", "org-1", team_id, actor_scope_locked=actor_scope_locked
    )

    columns = ", ".join(_LOCK.format(n) for n in range(1, len(keys) + 1))
    client.execute_raw.assert_awaited_once_with(f"SELECT {columns}", *keys)


@pytest.mark.asyncio
async def test_a_held_actor_lock_is_left_out_wherever_its_key_comes(monkeypatch):
    """The actor's org-user lock, which the caller holds already, is left out
    by what it is, not by where it comes in the scope's keys."""
    monkeypatch.setattr(
        tenancy,
        "scope_lock_keys",
        lambda *_scope: [
            "tenancy:org:org-1",
            "tenancy:org-user:org-1:u1",
            "tenancy:team:team-1",
        ],
    )
    client = MagicMock()
    client.execute_raw = AsyncMock()

    await tenancy._lock_live_scope(
        client, "u1", "org-1", "team-1", actor_scope_locked=True
    )

    keys = client.execute_raw.await_args.args[1:]
    assert keys == ("tenancy:org:org-1", "tenancy:team:team-1")


def _deadlock() -> DataError:
    """What Prisma raises for a statement Postgres ended on a deadlock: a
    database error, but not a wait past ``lock_timeout``."""
    return RawQueryError(
        {
            "user_facing_error": {
                "error_code": "P2010",
                "message": "Raw query failed. Code: `40P01`. Message: `ERROR: "
                "deadlock detected`",
                "meta": {"code": "40P01", "message": "ERROR: deadlock detected"},
            }
        }
    )


@pytest.mark.asyncio
async def test_a_changes_lock_statement_passes_on_any_other_database_error():
    """Only a wait past the bound answers busy: any other error of the
    change's lock statement is raised as it is."""
    error = _deadlock()
    client = MagicMock(_tx_id="tx-1")
    client.execute_raw = AsyncMock(side_effect=error)

    with pytest.raises(RawQueryError) as raised:
        await tenancy.lock_live_org_scope(client, "org-1")

    assert raised.value is error


@pytest.mark.asyncio
async def test_a_change_outside_a_transaction_gives_each_lock_statement_a_whole_wait(
    monkeypatch,
):
    """With no transaction for its statements to share a wait in, each lock
    statement waits the whole bound, whatever the one before it took, and
    leaves no wait behind for the task."""
    now = [1000.0]
    monkeypatch.setattr(tenancy, "_monotonic", lambda: now[0])
    bounds: list[int] = []

    async def lock_statement(_query: str, _keys: list[str], left_ms: int) -> int:
        bounds.append(left_ms)
        now[0] += 3.0
        return 1

    client = MagicMock(_tx_id=None)
    client.execute_raw = lock_statement
    before = tenancy._change_lock_wait.get()

    await tenancy.lock_live_org_scope(client, "org-1")
    await tenancy.lock_live_team_scope(client, "team-1")

    whole = int(tenancy.CHANGE_LOCK_TIMEOUT.total_seconds() * 1000)
    assert (bounds, tenancy._change_lock_wait.get()) == ([whole, whole], before)


@pytest.mark.asyncio
async def test_graph_barrier_rechecks_graph_after_lock(mocker):
    tx = MagicMock()
    tx.execute_raw = AsyncMock()
    tx.query_raw = AsyncMock(return_value=[_membership_row()])
    tx.agentgraph.find_first = AsyncMock(return_value=None)
    tx_context = MagicMock()
    tx_context.__aenter__ = AsyncMock(return_value=tx)
    tx_context.__aexit__ = AsyncMock(return_value=False)
    mock_prisma = MagicMock()
    mock_prisma.tx.return_value = tx_context
    mocker.patch.object(tenancy, "prisma", mock_prisma)
    async with live_agent_graph_access_barrier(
        "u1", "org-1", "team-1", "create", "graph-1", 2
    ) as allowed:
        assert allowed is False

    tx.execute_raw.assert_has_awaits(
        [
            call(
                "SELECT pg_advisory_xact_lock_shared(hashtextextended($1, 0)), "
                "pg_advisory_xact_lock_shared(hashtextextended($2, 0)), "
                "pg_advisory_xact_lock_shared(hashtextextended($3, 0))",
                "tenancy:org-user:org-1:u1",
                "tenancy:org:org-1",
                "tenancy:team:team-1",
            ),
            call(
                "SELECT pg_advisory_xact_lock_shared(hashtextextended($1, 0))",
                "agent-graph:graph-1",
            ),
        ]
    )
    tx.agentgraph.find_first.assert_awaited_once_with(
        where={
            "id": "graph-1",
            "version": 2,
            "organizationId": "org-1",
            "teamId": "team-1",
        }
    )


@pytest.mark.asyncio
async def test_get_user_team_ids_checks_active_org_and_team(members):
    members.teammember.find_many.return_value = [_team_member("team-a")]

    result = await get_user_team_ids("u1", "org-1")

    assert result == ["team-a"]
    where = members.teammember.find_many.call_args.kwargs["where"]
    assert where["userId"] == "u1"
    assert where["status"] == "ACTIVE"
    assert where["Team"] == {"is": {"orgId": "org-1", "archivedAt": None}}
    assert members.orgmember.find_first.call_args.kwargs["where"] == {
        "userId": "u1",
        "orgId": "org-1",
        "status": "ACTIVE",
        "Org": {"is": {"deletedAt": None}},
    }


@pytest.mark.asyncio
async def test_get_user_team_ids_leaves_out_teams_where_the_user_only_manages_billing(
    members,
):
    members.teammember.find_many.return_value = [
        _team_member("member-of"),
        _team_member("billing-only", billing=True),
        _team_member("admin-and-billing", admin=True, billing=True),
        _team_member("admin-of", admin=True),
    ]

    assert await get_user_team_ids("u1", "org-1") == [
        "member-of",
        "admin-and-billing",
        "admin-of",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "org_member, teams",
    [
        (None, []),
        (_org_member(billing=True), []),
        (_org_member(owner=True, billing=True), ["team-a"]),
        (_org_member(admin=True, billing=True), ["team-a"]),
        (_org_member(), ["team-a"]),
    ],
    ids=[
        "not-an-active-member",
        "org-billing-manager",
        "owner-and-billing-manager",
        "admin-and-billing-manager",
        "plain-member",
    ],
)
async def test_get_user_team_ids_follows_the_org_role(members, org_member, teams):
    """An org billing manager sees no team's rows, whatever teams they're on."""
    members.orgmember.find_first.return_value = org_member
    members.teammember.find_many.return_value = [_team_member("team-a")]

    assert await get_user_team_ids("u1", "org-1") == teams


def _verified_personal_owner() -> RequestContext:
    """What the request context verified for u1 in their own personal org's
    default team."""
    return RequestContext(
        user_id="u1",
        org_id="org-1",
        team_id="team-default",
        is_org_owner=True,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
        org_is_personal=True,
        team_is_default=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_id, org_id, mode, reads_the_org_membership",
    [
        ("u1", "org-1", LiveLeaseMode.OFF, False),
        ("u2", "org-1", LiveLeaseMode.OFF, True),
        ("u1", "org-2", LiveLeaseMode.OFF, True),
        ("u1", "org-1", LiveLeaseMode.ALL, True),
    ],
    ids=["the verified personal owner", "another user", "another org", "under all"],
)
async def test_get_user_team_ids_reads_the_org_membership_unless_the_request_verified_it(
    members,
    set_live_leases,
    user_id: str,
    org_id: str,
    mode: LiveLeaseMode,
    reads_the_org_membership: bool,
):
    """A personal org's owner's membership of that org, verified by the
    request where it takes no locks, isn't read again; every other user's and
    org's in the same request is, and so is the owner's under ``all``. Their
    teams are read either way."""
    set_live_leases(mode)
    members.teammember.find_many.return_value = [_team_member("team-a")]

    with request_scopes.request_scope_record():
        request_scopes.record_request_context(_verified_personal_owner())
        teams = await get_user_team_ids(user_id, org_id)

    assert teams == ["team-a"]
    assert members.orgmember.find_first.await_count == int(reads_the_org_membership)
    members.teammember.find_many.assert_awaited_once()


async def _require(team_id: str | None = "team-1", org_id: str | None = "org-1"):
    await require_role_where_resource_lives(
        "u1", org_id, team_id, OrgAction.SHARE_RESOURCES, TeamAction.VIEW_EXECUTIONS
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "org_member, team_member",
    [
        (_org_member(), _team_member("team-1")),
        (_org_member(), _team_member("team-1", admin=True, billing=True)),
        (_org_member(owner=True, billing=True), _team_member("team-1")),
        (_org_member(), None),
        (None, None),
    ],
    ids=[
        "team-member",
        "team-admin-and-billing",
        "owner-and-billing",
        "no-longer-on-the-team",
        "no-longer-in-the-org",
    ],
)
async def test_a_role_that_holds_the_action_or_no_membership_is_not_refused(
    members, org_member, team_member
):
    """Without a membership there the route's ownership checks decide, as before."""
    members.orgmember.find_first.return_value = org_member
    members.teammember.find_first.return_value = team_member

    await _require()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "org_member, team_member, refused_in",
    [
        (_org_member(billing=True), None, "organization"),
        (_org_member(billing=True), _team_member("team-1"), "organization"),
        (_org_member(), _team_member("team-1", billing=True), "workspace"),
        (_org_member(owner=True), _team_member("team-1", billing=True), "workspace"),
    ],
    ids=[
        "org-billing-manager",
        "org-billing-manager-on-the-team",
        "team-billing-manager",
        "owner-who-only-manages-the-teams-billing",
    ],
)
async def test_a_billing_manager_role_where_the_resource_lives_is_refused(
    members, org_member, team_member, refused_in
):
    members.orgmember.find_first.return_value = org_member
    members.teammember.find_first.return_value = team_member

    with pytest.raises(NotAuthorizedError, match=refused_in):
        await _require()


@pytest.mark.asyncio
async def test_the_team_lookup_is_confined_to_the_resources_org(members):
    await _require()

    assert members.teammember.find_first.call_args.kwargs["where"] == {
        "userId": "u1",
        "teamId": "team-1",
        "status": "ACTIVE",
        "Team": {"is": {"orgId": "org-1"}},
    }


@pytest.mark.asyncio
async def test_an_untagged_resource_needs_no_lookup(members):
    await _require(team_id=None, org_id=None)

    members.orgmember.find_first.assert_not_awaited()
    members.teammember.find_first.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_org_home_resource_checks_only_the_org_role(members):
    members.orgmember.find_first.return_value = _org_member(billing=True)

    with pytest.raises(NotAuthorizedError, match="organization"):
        await _require(team_id=None)
    members.teammember.find_first.assert_not_awaited()


TEAM_REFUSAL = BILLING_ONLY_TEAM_ROLE.format(team_id="team-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "org_member, team_member, team_id, refusal",
    [
        (_org_member(billing=True), None, None, BILLING_ONLY_ORG_ROLE),
        (
            _org_member(billing=True),
            _team_member("team-1"),
            "team-1",
            BILLING_ONLY_ORG_ROLE,
        ),
        (_org_member(), _team_member("team-1", billing=True), "team-1", TEAM_REFUSAL),
        (
            _org_member(owner=True),
            _team_member("team-1", billing=True),
            "team-1",
            TEAM_REFUSAL,
        ),
    ],
    ids=[
        "org-billing-manager-in-org-home",
        "org-billing-manager-on-the-team",
        "team-billing-manager",
        "owner-who-only-manages-the-teams-billing",
    ],
)
async def test_a_role_that_covers_only_billing_is_refused_the_resources(
    members, org_member, team_member, team_id, refusal
):
    members.orgmember.find_first.return_value = org_member
    members.teammember.find_first.return_value = team_member

    assert await resource_role_refusal("u1", "org-1", team_id) == refusal


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "org_member, team_member",
    [
        (_org_member(), _team_member("team-1")),
        (_org_member(owner=True, billing=True), _team_member("team-1")),
        (_org_member(admin=True, billing=True), _team_member("team-1")),
        (_org_member(), _team_member("team-1", admin=True, billing=True)),
        (_org_member(), None),
        (None, None),
    ],
    ids=[
        "plain-member",
        "owner-and-billing",
        "admin-and-billing",
        "team-admin-and-billing",
        "not-on-the-team",
        "not-in-the-org",
    ],
)
async def test_a_role_that_covers_workflows_or_no_membership_is_not_refused(
    members, org_member, team_member
):
    """Membership itself is checked where the org and team are resolved."""
    members.orgmember.find_first.return_value = org_member
    members.teammember.find_first.return_value = team_member

    assert await resource_role_refusal("u1", "org-1", "team-1") is None


@pytest.mark.asyncio
async def test_the_role_comes_from_active_memberships_within_the_org(members):
    await resource_role_refusal("u1", "org-1", "team-1")

    assert members.orgmember.find_first.call_args.kwargs["where"] == {
        "userId": "u1",
        "orgId": "org-1",
        "status": "ACTIVE",
    }
    assert members.teammember.find_first.call_args.kwargs["where"] == {
        "userId": "u1",
        "teamId": "team-1",
        "status": "ACTIVE",
        "Team": {"is": {"orgId": "org-1", "archivedAt": None}},
    }


@pytest.mark.asyncio
async def test_org_home_reads_no_team_membership(members):
    assert await resource_role_refusal("u1", "org-1", None) is None

    members.teammember.find_first.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "personal, writable", [(True, {"org-1", None}), (False, {"org-1"})]
)
async def test_untagged_rows_are_writable_only_from_the_personal_org(
    mocker, personal: bool, writable: set
):
    """They predate org tagging, and the backfill gives them the personal org."""
    mock_prisma = MagicMock()
    mock_prisma.orgmember.find_first = AsyncMock(
        return_value=MagicMock() if personal else None
    )
    mocker.patch.object(tenancy, "prisma", mock_prisma)

    assert await writable_organization_ids("u1", "org-1") == writable
    where = mock_prisma.orgmember.find_first.call_args.kwargs["where"]
    assert (where["userId"], where["orgId"]) == ("u1", "org-1")
    assert where["Org"] == {"isPersonal": True, "deletedAt": None}


@pytest.mark.asyncio
@pytest.mark.parametrize("owns_it", [True, False])
async def test_own_personal_org_is_a_live_personal_org_the_caller_owns(
    mocker, owns_it: bool
):
    mock_prisma = MagicMock()
    mock_prisma.orgmember.find_first = AsyncMock(
        return_value=MagicMock() if owns_it else None
    )
    mocker.patch.object(tenancy, "prisma", mock_prisma)

    assert await is_own_personal_org("u1", "org-1") is owns_it
    mock_prisma.orgmember.find_first.assert_awaited_once_with(
        where={
            "userId": "u1",
            "orgId": "org-1",
            "isOwner": True,
            "Org": {"isPersonal": True, "deletedAt": None},
        }
    )


def test_organization_filter_matches_untagged_rows_only_when_asked():
    assert organization_filter({"org-1"}) == {
        "OR": [{"organizationId": {"in": ["org-1"]}}]
    }
    assert organization_filter({"org-1", None}) == {
        "OR": [{"organizationId": {"in": ["org-1"]}}, {"organizationId": None}]
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("barrier", ["scope", "workflow"])
async def test_a_task_that_outlives_its_barrier_takes_the_locks_and_reads_again(
    mocker, barrier: str
):
    """A barrier nested in another on the same scope reuses the read made
    under its locks. A task started inside the barrier inherits that read
    too, but once the barrier has let go of the locks the task's own barrier
    takes them and reads again, rather than reusing a read nothing holds."""
    context = RequestContext(
        user_id="u1",
        org_id="org-1",
        team_id="team-1",
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    locked = mocker.patch.object(tenancy, "_lock_live_scope", AsyncMock())
    read = mocker.patch.object(
        tenancy, "_get_live_context", AsyncMock(return_value=context)
    )
    mocker.patch.object(tenancy, "_lock_advisory_scope", AsyncMock())
    tx = MagicMock()
    tx.agentgraph.find_first = AsyncMock(return_value=object())

    @asynccontextmanager
    async def transaction(*_args, **_kwargs):
        yield tx

    mocker.patch.object(tenancy, "_live_context_transaction", transaction)
    mocker.patch.object(tenancy, "_request_or_direct_transaction", transaction)

    def enter():
        if barrier == "scope":
            return tenancy._live_context_barrier("u1", "org-1", "team-1")
        return tenancy.live_agent_graph_access_barrier(
            "u1", "org-1", "team-1", "view", "graph-1", 1
        )

    barrier_over = asyncio.Event()

    async def outlive_the_barrier() -> None:
        await barrier_over.wait()
        async with enter():
            pass

    async with enter() as outer:
        async with enter() as inner:
            pass
        assert (locked.await_count, read.await_count) == (1, 1)
        if barrier == "scope":
            assert inner is outer
        else:
            assert outer is True and inner is True
        outliving = asyncio.create_task(outlive_the_barrier())
    barrier_over.set()
    async with asyncio.timeout(10):
        await outliving

    assert (locked.await_count, read.await_count) == (2, 2)


def _live_context(
    *, personal: bool, owner: bool = True, team_is_default: bool = True
) -> RequestContext:
    """What the membership read returns for ``u1`` in ``org-1``'s
    ``team-1``: by default the owner of a personal org, in its default
    team."""
    return RequestContext(
        user_id="u1",
        org_id="org-1",
        team_id="team-1",
        is_org_owner=owner,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
        org_is_personal=personal,
        team_is_default=team_is_default,
    )


@pytest.fixture
def barrier_statements(mocker):
    """The barrier's membership reads, lock statements and transactions, each
    counted, with the read's answer set by the test."""
    read = mocker.patch.object(tenancy, "_get_live_context", AsyncMock())
    locked = mocker.patch.object(tenancy, "_lock_live_scope", AsyncMock())
    opened: list[str] = []

    @asynccontextmanager
    async def transaction(*_args, **_kwargs):
        opened.append("transaction")
        yield _tx()

    mocker.patch.object(tenancy, "_live_context_transaction", transaction)
    return SimpleNamespace(read=read, locked=locked, opened=opened)


@pytest.mark.asyncio
async def test_a_checked_write_in_its_callers_personal_scope_reads_once_unlocked(
    barrier_statements,
):
    """Their own personal scope, read in this call: no transaction, no lock,
    and the barriers inside it answer from that one read."""
    barrier_statements.read.return_value = _live_context(personal=True)

    with checking_in_call():
        async with tenancy.live_resource_access_barrier(
            "u1", "org-1", "team-1", "execute"
        ) as allowed:
            async with tenancy.live_resource_access_barrier(
                "u1", "org-1", "team-1", "create"
            ) as nested:
                pass

    assert (allowed, nested) == (True, True)
    assert barrier_statements.read.await_count == 1
    barrier_statements.locked.assert_not_awaited()
    assert barrier_statements.opened == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "found",
    [
        _live_context(personal=False),
        _live_context(personal=True, owner=False),
        _live_context(personal=True, team_is_default=False),
    ],
    ids=["team org owner", "personal org, not its owner", "non-default team"],
)
async def test_a_checked_write_anywhere_else_takes_the_locks_and_reads_again(
    barrier_statements, found: RequestContext
):
    """The first read only skips the locks for the caller's own personal
    scope; any other membership is read again under them."""
    barrier_statements.read.return_value = found

    with checking_in_call():
        async with tenancy.live_resource_access_barrier(
            "u1", "org-1", "team-1", "view"
        ) as allowed:
            pass

    assert allowed is True
    assert barrier_statements.read.await_count == 2
    barrier_statements.locked.assert_awaited_once()
    assert barrier_statements.opened == ["transaction"]


@pytest.mark.asyncio
async def test_a_checked_write_without_a_membership_is_refused_before_any_lock(
    barrier_statements,
):
    barrier_statements.read.return_value = None

    with checking_in_call():
        async with tenancy.live_resource_access_barrier(
            "u1", "org-1", "team-1", "execute"
        ) as allowed:
            pass

    assert allowed is False
    assert barrier_statements.read.await_count == 1
    barrier_statements.locked.assert_not_awaited()
    assert barrier_statements.opened == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inside_a_request",
    [True, False],
    ids=["in a request", "any other call outside a request"],
)
async def test_any_other_barrier_reads_only_under_its_locks(
    barrier_statements, inside_a_request: bool
):
    """A request's own context already decided whether its scope needs locks
    (`_unlocked_context`); a scope it didn't verify is read once, locked. A
    barrier call outside a request that isn't a checked write takes the
    locks and reads under them, in the caller's own personal scope too, as
    it always has."""
    barrier_statements.read.return_value = _live_context(personal=True)

    with request_scopes.request_scope_record() if inside_a_request else nullcontext():
        async with tenancy.live_resource_access_barrier(
            "u1", "org-1", "team-1", "execute"
        ) as allowed:
            pass

    assert allowed is True
    assert barrier_statements.read.await_count == 1
    barrier_statements.locked.assert_awaited_once()
    assert barrier_statements.opened == ["transaction"]


@pytest.mark.asyncio
async def test_a_checked_writes_first_read_runs_on_the_transaction_it_holds(mocker):
    """When the write already holds a transaction, as a workflow lock taken
    first opens one, a barrier inside it reads the membership on that one,
    in its turn, rather than on a second pooled connection."""
    _fake_transactions(mocker)
    read = mocker.patch.object(
        tenancy,
        "_get_live_context",
        AsyncMock(return_value=_live_context(personal=True)),
    )

    with checking_in_call():
        async with tenancy._request_or_direct_transaction() as held:
            async with tenancy.live_resource_access_barrier(
                "u1", "org-1", "team-1", "execute"
            ) as allowed:
                pass

    assert allowed is True
    read.assert_awaited_once_with("u1", "org-1", "team-1", held)


@pytest.mark.asyncio
async def test_work_that_outlives_a_checked_write_is_not_one():
    """Work a checked write starts and that outlives it, as background work
    does (`context_without_live_tenancy_scopes`), keeps what any other call's
    barriers keep, and what it puts off runs at once rather than with the
    call it outlived."""
    ran: list[str] = []

    async def slow_work() -> None:
        ran.append("ran")

    with checking_in_call() as put_off:
        outliving = tenancy.context_without_live_tenancy_scopes()
        assert in_a_checked_call() is True
        await asyncio.create_task(after_the_check(slow_work), context=outliving)

    assert outliving.run(in_a_checked_call) is False
    assert (ran, put_off.after) == (["ran"], [])
