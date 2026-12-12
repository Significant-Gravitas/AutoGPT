"""Which of an organization's charges each role sees, from its live roles."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from autogpt_libs.auth.models import RequestContext

from backend.data import spend_view
from backend.data.spend_view import SpendView, read_spend_view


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
    return SimpleNamespace(teamId=team, isAdmin=admin, isBillingManager=billing)


@pytest.fixture
def teams(mocker):
    """The reader's team memberships (none unless a test adds them), and the
    teams whose workflows their role covers."""
    database = mocker.patch.object(spend_view, "prisma")
    database.teammember.find_many = AsyncMock(return_value=[])
    return SimpleNamespace(
        memberships=database.teammember.find_many,
        covered=mocker.patch.object(
            spend_view, "get_user_team_ids", AsyncMock(return_value=[])
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "roles",
    [dict(owner=True, admin=True), dict(admin=True), dict(owner=True, billing=True)],
    ids=["owner", "admin", "owner and billing manager"],
)
async def test_the_owner_and_admins_see_every_charge_in_detail(teams, roles):
    view = await read_spend_view(_ctx(**roles))

    assert view == SpendView(
        user_id="reader",
        organization_id="org",
        kind="org",
        every_charge=True,
        details_everywhere=True,
        own_details=True,
    )
    teams.memberships.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_billing_manager_sees_every_charges_money_only(teams):
    teams.memberships.return_value = [_membership("alpha", admin=True)]

    view = await read_spend_view(_ctx(billing=True))

    assert view.kind == "billing"
    assert view.every_charge
    assert not view.details_everywhere
    # Not even their own: their role covers none of the org's workflows.
    assert not view.own_details
    assert view.detail_team_ids == []


@pytest.mark.asyncio
async def test_a_member_sees_their_own_charges_in_detail(teams):
    teams.memberships.return_value = [_membership("alpha"), _membership("beta")]
    teams.covered.return_value = ["alpha", "beta"]

    view = await read_spend_view(_ctx())

    assert view == SpendView(
        user_id="reader", organization_id="org", kind="own", own_details=True
    )
    where = teams.memberships.await_args.kwargs["where"]
    assert where["userId"] == "reader"
    assert where["Team"] == {"is": {"orgId": "org", "archivedAt": None}}


@pytest.mark.asyncio
async def test_a_team_admin_sees_their_teams_charges_in_detail(teams):
    teams.memberships.return_value = [
        _membership("beta"),
        _membership("alpha", admin=True),
    ]
    teams.covered.return_value = ["alpha", "beta"]

    view = await read_spend_view(_ctx())

    assert view.kind == "teams"
    assert not view.every_charge
    assert view.team_ids == ["alpha"]
    assert view.detail_team_ids == ["alpha"]


@pytest.mark.asyncio
async def test_a_team_billing_manager_sees_the_teams_money_only(teams):
    teams.memberships.return_value = [_membership("beta", billing=True)]
    # A billing-only role in the team covers none of its workflows.
    teams.covered.return_value = []

    view = await read_spend_view(_ctx())

    assert view.kind == "teams"
    assert view.team_ids == ["beta"]
    assert view.detail_team_ids == []
    assert view.own_details
