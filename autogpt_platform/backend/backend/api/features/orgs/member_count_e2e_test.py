"""Every route that returns an organization reports how many active members it
has, end to end: the real app's ``GET /api/orgs``, ``GET /api/orgs/default``
and ``GET /api/orgs/{org_id}`` on Postgres. A suspended or removed member
isn't counted, as the members list doesn't show them.
"""

from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import BaseModel

from backend.api.features.orgs.team_plan_test_support import (
    Account,
    clean_up,
    make_account,
    make_team_org,
)
from backend.api.rest_api import app
from backend.data.db import prisma


class World(BaseModel):
    owner: Account
    members: list[Account]
    suspended: Account
    removed: Account
    team_org_id: str


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture
async def world() -> AsyncIterator[World]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    accounts: list[Account] = []
    try:
        for label in ("owner", "member-1", "member-2", "suspended", "removed"):
            accounts.append(await make_account(f"member-count-{label}", "PRO"))
        owner, member_1, member_2, suspended, removed = accounts
        team_org_id, _ = await make_team_org(owner, None, member_1, member_2)
        for account, status in ((suspended, "SUSPENDED"), (removed, "REMOVED")):
            await prisma.orgmember.create(
                data={
                    "orgId": team_org_id,
                    "userId": account.user_id,
                    "status": status,
                }
            )
        yield World(
            owner=owner,
            members=[member_1, member_2],
            suspended=suspended,
            removed=removed,
            team_org_id=team_org_id,
        )
    finally:
        try:
            await clean_up(accounts)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest_asyncio.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


async def test_a_personal_organization_counts_only_its_active_member(
    world: World, client: httpx.AsyncClient
):
    member = world.members[0]
    personal = member.personal_org_id
    await prisma.orgmember.create(
        data={
            "orgId": personal,
            "userId": world.suspended.user_id,
            "status": "SUSPENDED",
        }
    )
    _signed_in(member)

    listed = await client.get("/api/orgs")
    default = await client.get("/api/orgs/default")
    one = await client.get(f"/api/orgs/{personal}", headers={"X-Org-Id": personal})

    assert listed.status_code == 200, listed.text
    assert default.status_code == 200, default.text
    assert one.status_code == 200, one.text
    counts = {org["id"]: org["member_count"] for org in listed.json()}
    assert counts[personal] == 1
    assert (default.json()["id"], default.json()["member_count"]) == (personal, 1)
    assert one.json()["member_count"] == 1


async def test_a_team_organization_counts_only_its_active_members(
    world: World, client: httpx.AsyncClient
):
    team_org = world.team_org_id
    _signed_in(world.owner)

    listed = await client.get("/api/orgs")
    one = await client.get(f"/api/orgs/{team_org}", headers={"X-Org-Id": team_org})

    assert listed.status_code == 200, listed.text
    assert one.status_code == 200, one.text
    counts = {org["id"]: org["member_count"] for org in listed.json()}
    # The owner and two members; the suspended and removed ones aren't counted.
    assert counts == {world.owner.personal_org_id: 1, team_org: 3}
    assert one.json()["member_count"] == 3


async def test_a_suspended_member_doesnt_see_the_team_organization(
    world: World, client: httpx.AsyncClient
):
    _signed_in(world.suspended)

    listed = await client.get("/api/orgs")

    assert listed.status_code == 200, listed.text
    counts = {org["id"]: org["member_count"] for org in listed.json()}
    assert counts == {world.suspended.personal_org_id: 1}


def _signed_in(account: Account) -> None:
    """The app's requests come from *account* from here on."""
    payload = account.payload()
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
