"""A personal organization's request acts in its default team.

Its rows live there (the database moves any written at org-home), so a request
that names no team must read and write there too. The membership, its org and
the team are one read, and the context keeps what it read about the org and
the team.
"""

import sys
import types
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException, Request
from pytest_mock import MockerFixture

from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.models import RequestContext

USER = "user-1"
PAYLOAD = {"sub": USER, "email": "a@b.c"}


def _request(headers: dict | None = None) -> Mock:
    request = Mock(spec=Request)
    request.headers = headers or {}
    request.method = "GET"
    request.url = "http://test/api/library/agents"
    return request


@pytest.fixture
def prisma(mocker: MockerFixture) -> Mock:
    """The deferred ``backend.data.db`` import. No test reads a team
    membership on its own: it comes with the org membership."""
    db_mod = types.ModuleType("backend.data.db")
    mocker.patch.object(db_mod, "prisma", Mock(), create=True)
    db_mod.prisma.teammember.find_first = AsyncMock()
    db_mod.prisma.teammember.find_unique = AsyncMock()
    mocker.patch.dict(
        sys.modules,
        {
            "backend": types.ModuleType("backend"),
            "backend.data": types.ModuleType("backend.data"),
            "backend.data.db": db_mod,
        },
    )
    return db_mod.prisma


def _team(
    team_id: str,
    *,
    default: bool,
    member: bool = True,
    joined: int = 0,
    made: int = 0,
) -> Mock:
    """A team as the read returns it, made *made* days in: the caller's active
    membership in it, made *joined* days in, or none."""
    members = (
        [
            Mock(
                isAdmin=True,
                isBillingManager=False,
                createdAt=datetime(2026, 1, 1, tzinfo=timezone.utc)
                + timedelta(days=joined),
            )
        ]
        if member
        else []
    )
    return Mock(
        id=team_id,
        isDefault=default,
        Members=members,
        createdAt=datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=made),
    )


def _org_member(prisma: Mock, *, personal: bool, teams: list[Mock]) -> None:
    """The caller's active membership with its org and the teams read with it:
    the personal-org lookup returns it, and a request that names its org reads
    the same row."""
    member = Mock(
        orgId="org-1",
        status="ACTIVE",
        isOwner=True,
        isAdmin=True,
        isBillingManager=False,
    )
    member.Org = Mock(deletedAt=None, isPersonal=personal, Teams=teams)
    prisma.orgmember.find_first = AsyncMock(return_value=member)
    prisma.orgmember.find_unique = AsyncMock(return_value=member)


def _teams_read(read: AsyncMock) -> dict:
    assert read.await_args is not None
    return read.await_args.kwargs["include"]["Org"]["include"]["Teams"]


@pytest.mark.asyncio
async def test_a_personal_request_without_a_team_acts_in_the_default_team(
    prisma: Mock,
):
    _org_member(prisma, personal=True, teams=[_team("team-default", default=True)])

    ctx = await get_request_context(_request(), PAYLOAD)

    assert (ctx.org_id, ctx.team_id) == ("org-1", "team-default")
    assert ctx.is_team_admin and not ctx.is_team_billing_manager
    assert ctx.org_is_personal is True
    assert ctx.team_is_default is True
    assert _teams_read(prisma.orgmember.find_first) == {
        "where": {"isDefault": True, "archivedAt": None},
        "include": {"Members": {"where": {"userId": USER, "status": "ACTIVE"}}},
    }
    prisma.teammember.find_first.assert_not_awaited()
    prisma.teammember.find_unique.assert_not_awaited()


@pytest.mark.asyncio
async def test_of_two_default_teams_the_one_made_first_decides(prisma: Mock):
    """As the database puts the org's rows in it and `get_user_default_team`
    and `default_team_membership` pick it: by when the team was made, not
    when the caller joined it."""
    _org_member(
        prisma,
        personal=True,
        teams=[
            _team("team-newer", default=True, joined=1, made=5),
            _team("team-older", default=True, joined=5, made=1),
        ],
    )

    ctx = await get_request_context(_request(), PAYLOAD)

    assert ctx.team_id == "team-older"


@pytest.mark.asyncio
async def test_an_explicit_personal_org_header_gets_the_default_team_too(
    prisma: Mock,
):
    _org_member(prisma, personal=True, teams=[_team("team-default", default=True)])

    ctx = await get_request_context(_request({"X-Org-Id": "org-1"}), PAYLOAD)

    assert ctx.team_id == "team-default"
    prisma.orgmember.find_first.assert_not_awaited()
    assert _teams_read(prisma.orgmember.find_unique)["where"] == {
        "isDefault": True,
        "archivedAt": None,
    }


@pytest.mark.asyncio
async def test_a_team_organization_request_without_a_team_stays_at_org_home(
    prisma: Mock,
):
    _org_member(prisma, personal=False, teams=[_team("team-default", default=True)])

    ctx = await get_request_context(_request({"X-Org-Id": "org-1"}), PAYLOAD)

    assert ctx.team_id is None
    assert not ctx.is_team_admin
    assert ctx.org_is_personal is False
    assert ctx.team_is_default is False


@pytest.mark.asyncio
async def test_without_a_live_default_membership_the_request_stays_at_org_home(
    prisma: Mock,
):
    """The database refuses writes there, so nothing is widened silently."""
    _org_member(
        prisma,
        personal=True,
        teams=[_team("team-default", default=True, member=False)],
    )

    ctx = await get_request_context(_request(), PAYLOAD)

    assert ctx.team_id is None
    assert not ctx.is_team_admin


@pytest.mark.asyncio
@pytest.mark.parametrize("default", [True, False])
async def test_an_explicit_team_is_read_with_the_membership(
    prisma: Mock, default: bool
):
    _org_member(prisma, personal=True, teams=[_team("team-named", default=default)])

    ctx = await get_request_context(_request({"X-Team-Id": "team-named"}), PAYLOAD)

    assert ctx.team_id == "team-named"
    assert ctx.is_team_admin
    assert ctx.team_is_default is default
    assert _teams_read(prisma.orgmember.find_first)["where"] == {
        "id": "team-named",
        "archivedAt": None,
    }
    prisma.teammember.find_unique.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "teams",
    [[], [_team("team-other", default=False, member=False)]],
    ids=["not a live team of the org", "not an active member of it"],
)
async def test_an_explicit_team_is_still_validated_rather_than_replaced(
    prisma: Mock, teams: list[Mock]
):
    _org_member(prisma, personal=True, teams=teams)

    with pytest.raises(HTTPException) as refused:
        await get_request_context(_request({"X-Team-Id": "team-other"}), PAYLOAD)

    assert refused.value.status_code == 403
    prisma.teammember.find_first.assert_not_awaited()


@pytest.mark.parametrize(
    "personal, owner, team_id, team_is_default, own",
    [
        (True, True, None, False, True),
        (True, True, "team-1", True, True),
        (True, True, "team-1", False, False),
        (True, False, "team-1", True, False),
        (False, True, "team-1", True, False),
        (None, True, "team-1", None, False),
    ],
    ids=[
        "the home of my personal org",
        "its default team",
        "another workspace of it",
        "someone else's personal org",
        "a team org",
        "a context built without the facts",
    ],
)
def test_my_own_personal_scope_is_its_home_or_default_team(
    personal: bool | None,
    owner: bool,
    team_id: str | None,
    team_is_default: bool | None,
    own: bool,
):
    context = RequestContext(
        user_id="user-1",
        org_id="org-1",
        team_id=team_id,
        is_org_owner=owner,
        is_org_admin=owner,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
        org_is_personal=personal,
        team_is_default=team_is_default,
    )

    assert context.in_own_personal_scope() is own
