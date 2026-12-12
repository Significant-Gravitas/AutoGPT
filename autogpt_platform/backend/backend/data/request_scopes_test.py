import asyncio

import pytest
from autogpt_libs.auth.models import RequestContext

from backend.data import request_scopes, tenancy
from backend.data.lease_policy import request_needs_locks
from backend.util.settings import LiveLeaseMode


def _context(
    *,
    personal: bool | None = True,
    owner: bool = True,
    team_id: str | None = "team-1",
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
        team_is_default=team_id is not None,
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


def test_work_started_to_outlive_the_request_has_no_record():
    with request_scopes.request_scope_record():
        request_scopes.record_request_context(_context())
        found = tenancy.context_without_live_tenancy_scopes().run(
            request_scopes.verified_context, "user-1", "org-1", "team-1"
        )

    assert found is None
