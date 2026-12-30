"""Tests for the org's spend route, ``GET /orgs/{org_id}/spend``.

It totals the org's ``USAGE`` ledger by the team each charge was in and the
person it was for, counting the charges the caller's view covers
(`backend.data.spend_view`): every charge for the owner, admins and billing
managers, their own and their teams' for a team's admin, their own for anyone
else. Usage with no team (org-home spend, legacy migrations) forms a bucket of
its own, top-ups are never spend, and ``total_spent`` is the positive amount
spent. The database-backed version, per role, is ``org_spend_by_role_db_test``.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from prisma.enums import CreditTransactionType

from backend.data.org_people import NamedTeam
from backend.data.spend_view import SpendView

from .routes import router

ORG_ID = "test-org"

app = fastapi.FastAPI()
app.include_router(router, prefix="/orgs")
client = fastapi.testclient.TestClient(app)

VIEWS = {
    "org": dict(every_charge=True, details_everywhere=True),
    "billing": dict(every_charge=True),
    "teams": dict(team_ids=["team-a"], detail_team_ids=["team-a"]),
    "own": dict(),
}


@pytest.fixture(autouse=True)
def _auth(mock_jwt_user, test_user_id):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id=test_user_id,
        org_id=ORG_ID,
        team_id=None,
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def view_as(mocker: pytest_mock.MockFixture, test_user_id: str):
    """Answer the caller's live view with one of VIEWS."""

    def use(kind: str) -> None:
        @asynccontextmanager
        async def live_view(user_id: str, organization_id: str, **_kwargs):
            yield SpendView(
                user_id=user_id,
                organization_id=organization_id,
                kind=kind,
                **VIEWS[kind],
            )

        mocker.patch("backend.api.live_auth.live_spend_view", live_view)

    return use


@pytest.fixture
def ledger(mocker: pytest_mock.MockFixture, test_user_id: str):
    """The org's usage by team and person: two people in team-a, one in
    team-b and one at the org's home; and their names."""
    prisma = MagicMock()
    prisma.orgcredittransaction.group_by = AsyncMock(
        return_value=[
            _row("team-a", test_user_id, -100, 2),
            _row("team-a", "colleague", -200, 3),
            _row("team-b", "other", -150, 2),
            _row(None, "admin", -50, 1),
        ]
    )
    mocker.patch("backend.data.org_spend.prisma", prisma)
    mocker.patch(
        "backend.data.org_spend.person_names",
        AsyncMock(
            return_value={
                test_user_id: "You Yourself",
                "colleague": "Casey",
                "other": "Oli",
                "admin": "Ada",
            }
        ),
    )
    mocker.patch(
        "backend.data.org_spend.named_teams",
        AsyncMock(
            return_value={
                "team-a": NamedTeam(name="Alpha", is_private=False),
                "team-b": NamedTeam(name="Bravo", is_private=True),
            }
        ),
    )
    return prisma


def _row(team: str | None, person: str, amount: int, count: int) -> dict:
    return {
        "teamId": team,
        "initiatedByUserId": person,
        "_sum": {"amount": amount},
        "_count": {"_all": count},
    }


@pytest.mark.parametrize("kind", list(VIEWS))
def test_every_member_reads_spend_through_their_view(
    kind, view_as, ledger, test_user_id
):
    view_as(kind)

    resp = client.get(f"/orgs/{ORG_ID}/spend")

    assert resp.status_code == 200, resp.text
    assert resp.json()["view"] == kind
    where = ledger.orgcredittransaction.group_by.call_args.kwargs["where"]
    assert where["orgId"] == ORG_ID
    assert where["type"] == CreditTransactionType.USAGE
    assert where["isActive"] is True
    if VIEWS[kind].get("every_charge"):
        assert "OR" not in where
    else:
        assert where["OR"] == [
            {"initiatedByUserId": test_user_id},
            {"teamId": {"in": VIEWS[kind].get("team_ids", [])}},
        ]


def test_spend_is_grouped_by_team_and_person_with_totals(view_as, ledger, test_user_id):
    view_as("org")

    body = client.get(f"/orgs/{ORG_ID}/spend").json()

    # Highest spend first; debits negated into positive amounts; the org-home
    # bucket kept with no team.
    assert body["total_spent"] == 500
    assert body["transaction_count"] == 8
    assert [
        (team["team_name"], team["total_spent"], team["transaction_count"])
        for team in body["teams"]
    ] == [("Alpha", 300, 5), ("Bravo", 150, 2), (None, 50, 1)]
    alpha = body["teams"][0]
    assert alpha["includes_everyone"] is True
    assert [
        (person["name"], person["total_spent"], person["is_you"])
        for person in alpha["people"]
    ] == [("Casey", 200, False), ("You Yourself", 100, True)]


def test_a_team_admins_other_buckets_hold_only_their_own_charges(
    view_as, ledger, test_user_id
):
    view_as("teams")
    ledger.orgcredittransaction.group_by.return_value = [
        _row("team-a", "colleague", -200, 3),
        _row("team-b", test_user_id, -40, 1),
    ]

    body = client.get(f"/orgs/{ORG_ID}/spend").json()

    by_team = {team["team_id"]: team for team in body["teams"]}
    assert by_team["team-a"]["includes_everyone"] is True
    assert by_team["team-b"]["includes_everyone"] is False


def test_no_spend_yet(view_as, ledger):
    view_as("own")
    ledger.orgcredittransaction.group_by.return_value = []

    body = client.get(f"/orgs/{ORG_ID}/spend").json()

    assert body == {
        "view": "own",
        "total_spent": 0,
        "transaction_count": 0,
        "teams": [],
    }


def test_spend_time_window_passed_to_query(view_as, ledger):
    view_as("billing")

    resp = client.get(
        f"/orgs/{ORG_ID}/spend",
        params={"from": "2026-01-01T00:00:00Z", "to": "2026-02-01T00:00:00Z"},
    )

    assert resp.status_code == 200
    where = ledger.orgcredittransaction.group_by.call_args.kwargs["where"]
    assert where["createdAt"] == {
        "gte": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "lte": datetime(2026, 2, 1, tzinfo=timezone.utc),
    }


def test_another_orgs_spend_is_refused(view_as, ledger):
    view_as("org")

    resp = client.get("/orgs/another-org/spend")

    assert resp.status_code == 403
    ledger.orgcredittransaction.group_by.assert_not_awaited()
