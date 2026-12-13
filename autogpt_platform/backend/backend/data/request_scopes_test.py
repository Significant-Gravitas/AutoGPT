import asyncio
from contextlib import ExitStack, asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from autogpt_libs.auth.models import RequestContext

from backend.data import request_scopes, tenancy
from backend.data.checked_calls import checking_in_call
from backend.data.lease_policy import request_needs_locks
from backend.util.settings import LiveLeaseMode


def _context(
    *,
    personal: bool | None = True,
    owner: bool = True,
    team_id: str | None = "team-1",
    default_team: bool = True,
) -> RequestContext:
    return RequestContext(
        user_id="user-1",
        org_id="org-1",
        team_id=team_id,
        is_org_owner=owner,
        is_org_admin=owner,
        is_org_billing_manager=False,
        is_team_admin=team_id is not None,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
        org_is_personal=personal,
        team_is_default=team_id is not None and default_team,
    )


@pytest.mark.parametrize(
    "mode, personal, owner, needs_locks",
    [
        (LiveLeaseMode.OFF, True, True, False),
        (LiveLeaseMode.TEAM_ORGS, True, True, False),
        (LiveLeaseMode.ALL, True, True, True),
        (LiveLeaseMode.OFF, True, False, True),
        (LiveLeaseMode.OFF, False, True, True),
        (LiveLeaseMode.TEAM_ORGS, False, True, True),
        # A context that didn't read whether its org is personal.
        (LiveLeaseMode.OFF, None, True, True),
    ],
)
def test_only_a_personal_orgs_owner_goes_without_locks_and_not_under_all(
    set_live_leases, mode, personal, owner, needs_locks
):
    set_live_leases(mode)

    assert request_needs_locks(_context(personal=personal, owner=owner)) is needs_locks


@pytest.mark.parametrize(
    "team_id, default_team, needs_locks",
    [(None, False, False), ("team-1", True, False), ("team-1", False, True)],
    ids=["the org's home", "its default team", "a workspace that isn't the default"],
)
def test_a_personal_owner_goes_without_locks_only_at_home_and_in_the_default_team(
    set_live_leases, team_id, default_team, needs_locks
):
    """A non-default workspace can be archived or left, so its owner's
    requests there take the locks."""
    set_live_leases(LiveLeaseMode.OFF)

    context = _context(team_id=team_id, default_team=default_team)

    assert request_needs_locks(context) is needs_locks


def test_a_request_records_its_scope_and_its_orgs_home_until_it_ends():
    ctx = _context()

    with request_scopes.request_scope_record():
        request_scopes.record_request_context(ctx)
        assert request_scopes.verified_context("user-1", "org-1", "team-1") == ctx
        home = request_scopes.verified_context("user-1", "org-1", None)
        assert home is not None
        assert (home.team_id, home.is_team_admin, home.team_is_default) == (
            None,
            False,
            False,
        )
        assert (home.is_org_owner, home.org_is_personal) == (True, True)
        assert request_scopes.verified_context("user-1", "org-1", "team-2") is None
        assert request_scopes.verified_context("user-2", "org-1", "team-1") is None

    assert request_scopes.verified_context("user-1", "org-1", "team-1") is None


def test_nothing_is_recorded_outside_a_request():
    request_scopes.record_request_context(_context())

    assert request_scopes.verified_context("user-1", "org-1", "team-1") is None


@pytest.mark.asyncio
async def test_a_task_the_request_started_finds_nothing_once_it_is_over():
    """A task made with a plain ``create_task`` holds the request's record; it
    is emptied when the request ends."""
    request_over = asyncio.Event()

    async def outlive_the_request() -> RequestContext | None:
        await request_over.wait()
        return request_scopes.verified_context("user-1", "org-1", "team-1")

    with request_scopes.request_scope_record():
        request_scopes.record_request_context(_context())
        outliving = asyncio.create_task(outlive_the_request())
    request_over.set()

    assert await asyncio.wait_for(outliving, timeout=10) is None


def _checked(team_id: str | None, *, admin: bool = True) -> RequestContext:
    """A team org member's context, as a barrier reads it under the locks."""
    return RequestContext(
        user_id="user-1",
        org_id="org-1",
        team_id=team_id,
        is_org_owner=False,
        is_org_admin=admin,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


def test_only_a_request_that_opened_the_record_keeps_its_checks():
    """A request that writes, or one on the External API, never opens it: a
    check its barriers make there answers no later barrier, so each of them
    takes its scope's locks and holds them while a write runs under it."""
    scope = ("user-1", "org-1", "team-1")
    with request_scopes.request_scope_record():
        request_scopes.record_checked_read(scope, _checked("team-1"))
        before = request_scopes.checked_context(*scope)
        request_scopes.answer_views_from_checks()
        request_scopes.record_checked_read(scope, _checked("team-1"))
        after = request_scopes.checked_context(*scope)

    assert before is None
    assert after is not None


@pytest.mark.asyncio
async def test_a_task_that_outlives_the_request_neither_records_nor_reads_checks():
    """Barriers record checks as the request runs, so emptying the record at
    its end isn't enough: a task made with a plain ``create_task`` could
    record a fresh check afterwards and answer from it, or open the record
    again first."""
    request_over = asyncio.Event()
    scope = ("user-1", "org-1", "team-1")

    async def outlive_the_request() -> RequestContext | None:
        await request_over.wait()
        request_scopes.answer_views_from_checks()
        request_scopes.record_checked_read(scope, _checked("team-1"))
        return request_scopes.checked_context(*scope)

    with request_scopes.request_scope_record():
        request_scopes.answer_views_from_checks()
        request_scopes.record_checked_read(scope, _checked("team-1"))
        assert request_scopes.checked_context(*scope) is not None
        outliving = asyncio.create_task(outlive_the_request())
    request_over.set()

    async with asyncio.timeout(10):
        assert await outliving is None


def test_a_check_that_finds_them_out_of_the_scope_forgets_every_check_of_the_org():
    """Whichever part of the membership ended, nothing recorded for the org
    is proven any more; another org's checks stand."""
    other_org = ("user-1", "org-2", "team-9")
    with request_scopes.request_scope_record():
        request_scopes.answer_views_from_checks()
        for team_id in ("team-1", "team-2"):
            request_scopes.record_checked_read(
                ("user-1", "org-1", team_id), _checked(team_id)
            )
        request_scopes.record_checked_read(other_org, _checked("team-9"))

        request_scopes.record_checked_read(("user-1", "org-1", None), None)

        left = [
            request_scopes.checked_context("user-1", "org-1", team_id)
            for team_id in ("team-1", "team-2", None)
        ]
        assert left == [None, None, None]
        assert request_scopes.checked_context(*other_org) is not None


@pytest.mark.parametrize("admin_now, team_check_stands", [(True, True), (False, False)])
def test_a_check_with_other_org_roles_forgets_the_checks_made_with_the_old_ones(
    admin_now: bool, team_check_stands: bool
):
    """An org admin's team check is recorded; then the org's home is checked
    again. Read with the same org roles, the team check stands; with other
    ones (no longer an admin), it is forgotten, so a view there checks again."""
    with request_scopes.request_scope_record():
        request_scopes.answer_views_from_checks()
        request_scopes.record_checked_read(
            ("user-1", "org-1", "team-1"), _checked("team-1", admin=True)
        )
        request_scopes.record_checked_read(
            ("user-1", "org-1", None), _checked(None, admin=admin_now)
        )

        team_check = request_scopes.checked_context("user-1", "org-1", "team-1")
        home = request_scopes.checked_context("user-1", "org-1", None)

    assert (team_check is not None) is team_check_stands
    assert home is not None and home.is_org_admin is admin_now


def test_work_started_to_outlive_the_request_has_no_record():
    with request_scopes.request_scope_record():
        request_scopes.record_request_context(_context())
        found = tenancy.context_without_live_tenancy_scopes().run(
            request_scopes.verified_context, "user-1", "org-1", "team-1"
        )

    assert found is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "barrier, takes_locks",
    [({}, False), ({"request_limited": False}, True), ({"client": object()}, True)],
    ids=["the request's own", "not limited to the request", "a lease's own client"],
)
async def test_only_the_requests_own_barrier_answers_from_the_record(
    set_live_leases, mocker, barrier, takes_locks
):
    """A barrier a lease holds on its own client, or one not limited to the
    request, takes the locks on a scope the request verified as needing none."""
    set_live_leases(LiveLeaseMode.OFF)
    locked = mocker.patch.object(tenancy, "_lock_live_scope", AsyncMock())
    mocker.patch.object(
        tenancy, "_get_live_context", AsyncMock(return_value=_context())
    )

    @asynccontextmanager
    async def transaction(*_args, **_kwargs):
        yield object()

    mocker.patch.object(tenancy, "_live_context_transaction", transaction)

    with request_scopes.request_scope_record():
        request_scopes.record_request_context(_context())
        async with tenancy._live_context_barrier(
            "user-1", "org-1", "team-1", **barrier
        ) as ctx:
            assert ctx is not None

    assert locked.await_count == (1 if takes_locks else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inside_a_request, checked, shared",
    [(True, False, True), (False, True, True), (False, False, False)],
    ids=["in a request", "a checked write", "any other call outside a request"],
)
async def test_a_workflow_locks_transaction_is_shared_in_a_request_or_checked_write(
    inside_a_request: bool,
    checked: bool,
    shared: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """In a request or a checked write (`backend.data.checked_calls`), a
    barrier nested in another reuses its transaction: one call holds one
    transaction, on one slot. Any other call outside a request (the
    executor, the database manager's other calls) opens its own for each,
    as it always has."""
    client = MagicMock()
    opened = 0

    @asynccontextmanager
    async def transaction(**_kwargs):
        nonlocal opened
        opened += 1
        tx = MagicMock()
        tx.query_raw = AsyncMock(return_value=[])
        yield tx

    client.tx = transaction
    # The request's own client: a lease's barrier passes one of its own.
    monkeypatch.setattr(tenancy, "prisma", client)

    with ExitStack() as where:
        if inside_a_request:
            where.enter_context(request_scopes.request_scope_record())
        if checked:
            where.enter_context(checking_in_call())
        async with tenancy._request_or_direct_transaction() as outer:
            async with tenancy._request_or_direct_transaction() as inner:
                assert (inner is outer) is shared

    assert opened == (1 if shared else 2)
