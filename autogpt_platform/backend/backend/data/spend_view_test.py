"""Which of an organization's charges each role sees, from its live roles."""

from contextlib import asynccontextmanager

import pytest
from autogpt_libs.auth.models import RequestContext
from prisma.models import TeamMember

from backend.data import spend_view
from backend.data.spend_view import SpendView, live_spend_view, spend_view_for


def _ctx(
    *, owner: bool = False, admin: bool = False, billing: bool = False
) -> RequestContext:
    return RequestContext(
        user_id="reader",
        org_id="org",
        team_id=None,
        is_org_owner=owner,
        is_org_admin=admin,
        is_org_billing_manager=billing,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


def _membership(team: str, *, admin: bool = False, billing: bool = False):
    return TeamMember.model_construct(
        teamId=team, userId="reader", isAdmin=admin, isBillingManager=billing
    )


@pytest.mark.parametrize(
    "roles",
    [dict(owner=True, admin=True), dict(admin=True), dict(owner=True, billing=True)],
    ids=["owner", "admin", "owner and billing manager"],
)
def test_the_owner_and_admins_see_every_charge_in_detail(roles):
    view = spend_view_for(_ctx(**roles), [_membership("alpha")])

    assert view == SpendView(
        user_id="reader",
        organization_id="org",
        kind="org",
        every_charge=True,
        details_everywhere=True,
        opens_workflows=True,
    )


def test_a_billing_manager_sees_every_charges_money_only():
    view = spend_view_for(_ctx(billing=True), [_membership("alpha", admin=True)])

    assert view.kind == "billing"
    assert view.every_charge
    assert not view.details_everywhere
    # Their own charges they see in full (the history query) and open, as
    # every member does; everyone else's, their money only.
    assert view.opens_workflows
    assert view.detail_team_ids == []


def test_a_member_sees_their_own_charges_in_detail():
    view = spend_view_for(_ctx(), [_membership("alpha"), _membership("beta")])

    assert view == SpendView(
        user_id="reader", organization_id="org", kind="own", opens_workflows=True
    )


def test_a_team_admin_sees_their_teams_charges_in_detail():
    view = spend_view_for(
        _ctx(), [_membership("beta"), _membership("alpha", admin=True)]
    )

    assert view.kind == "teams"
    assert not view.every_charge
    assert view.team_ids == ["alpha"]
    assert view.detail_team_ids == ["alpha"]


def test_a_team_billing_manager_sees_the_teams_money_only():
    view = spend_view_for(_ctx(), [_membership("beta", billing=True)])

    assert view.kind == "teams"
    assert view.team_ids == ["beta"]
    # A member of the team who also manages its billing: what a teammate's
    # charge was for stays with its admins.
    assert view.detail_team_ids == []
    assert view.opens_workflows


def test_a_team_admin_who_manages_its_billing_too_sees_its_charges_in_detail():
    view = spend_view_for(_ctx(), [_membership("beta", admin=True, billing=True)])

    assert view.team_ids == ["beta"]
    assert view.detail_team_ids == ["beta"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ctx, reads_teams",
    [(_ctx(), True), (_ctx(billing=True), False), (_ctx(admin=True), False)],
    ids=["member", "billing manager", "admin"],
)
async def test_team_roles_are_read_inside_the_organizations_barrier(
    mocker, ctx, reads_teams
):
    """Under the locks every team role change takes, and only for a reader who
    doesn't see every charge anyway."""
    events: list[str] = []

    @asynccontextmanager
    async def barrier(user_id: str, organization_id: str, *, bounded_wait: bool):
        events.append("locked")
        yield ctx
        events.append("released")

    async def memberships(user_id: str, organization_id: str):
        events.append("read")
        return [_membership("alpha", admin=True)]

    mocker.patch.object(spend_view, "live_org_context_barrier", barrier)
    mocker.patch.object(spend_view, "live_team_memberships", memberships)

    async with live_spend_view("reader", "org") as view:
        events.append("used")

    assert view == spend_view_for(ctx, [_membership("alpha", admin=True)])
    assert events == ["locked", *(["read"] if reads_teams else []), "used", "released"]


@pytest.mark.asyncio
async def test_someone_who_is_no_member_gets_no_view(mocker):
    @asynccontextmanager
    async def barrier(user_id: str, organization_id: str, *, bounded_wait: bool):
        yield None

    mocker.patch.object(spend_view, "live_org_context_barrier", barrier)

    async with live_spend_view("reader", "org") as view:
        assert view is None
