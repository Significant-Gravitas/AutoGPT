"""An organization someone can't work in has no allowance of its own for
them, end to end: usage recorded as Otto's turns record it, read through the
real app's admin usage route, a person and their organizations in Postgres,
and their spend counters in Redis, with payments off.

A person has counters of their own in a live team organization they are an
active member of. Usage named anywhere else (an unknown id, another's
organization, one they were removed from, an archived one) counts in their own
counters, so the id starts no allowance afresh, and the admin usage route
refuses to show or reset usage there (404).
"""

from collections.abc import AsyncIterator
from datetime import datetime, timezone
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import BaseModel

from backend.api.features.orgs.team_plan_test_support import (
    Account,
    Plan,
    clean_up,
    make_account,
    make_team_org,
)
from backend.api.rest_api import app
from backend.copilot.token_tracking import persist_and_record_usage
from backend.data.db import prisma
from backend.data.subscription_trial_integration_fixtures import pin_usage_clock

# Where the person can't work, each as the request names it.
ELSEWHERE = [
    "an unknown organization id",
    "another's team organization",
    "a team organization they were removed from",
    "an archived team organization",
]


class World(BaseModel):
    admin: Account
    person: Account
    team_org_id: str
    elsewhere: dict[str, str]


@pytest.fixture(autouse=True)
def payments_off(monkeypatch: pytest.MonkeyPatch, set_platform_payment):
    set_platform_payment(False)
    pin_usage_clock(monkeypatch)


@pytest_asyncio.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest_asyncio.fixture
async def world() -> AsyncIterator[World]:
    """A person who spent in their own organization and, more, in a live team
    organization they work in; and the places they can't work in."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    accounts: list[Account] = []
    try:
        for label in ("allowance-admin", "allowance-person", "allowance-owner"):
            accounts.append(await make_account(label, "PRO"))
        admin, person, owner = accounts
        business = Plan(tier="BUSINESS")
        team_org_id, _ = await make_team_org(owner, business, person)
        foreign, _ = await make_team_org(owner, business)
        removed, _ = await make_team_org(owner, business, person)
        await prisma.orgmember.update(
            where={"orgId_userId": {"orgId": removed, "userId": person.user_id}},
            data={"status": "REMOVED"},
        )
        archived, _ = await make_team_org(owner, business, person)
        await prisma.organization.update(
            where={"id": archived}, data={"archivedAt": datetime.now(timezone.utc)}
        )
        await _spend(person, person.personal_org_id, 0.25)
        await _spend(person, team_org_id, 0.75)
        yield World(
            admin=admin,
            person=person,
            team_org_id=team_org_id,
            elsewhere=dict(zip(ELSEWHERE, [str(uuid4()), foreign, removed, archived])),
        )
    finally:
        try:
            await clean_up(accounts)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest.mark.parametrize("where", ELSEWHERE)
async def test_usage_named_in_an_organization_they_cant_work_in_is_their_own(
    world: World, client: httpx.AsyncClient, where: str
):
    before = await _daily_used(client, world, world.person.personal_org_id)

    await _spend(world.person, world.elsewhere[where], 0.1)

    after = await _daily_used(client, world, world.person.personal_org_id)
    assert after > before, (
        f"{where} has no allowance of its own for them: usage named there counts "
        "in their own counters"
    )


@pytest.mark.parametrize("where", ELSEWHERE)
async def test_the_admin_usage_route_refuses_an_organization_they_cant_work_in(
    world: World, client: httpx.AsyncClient, where: str
):
    """Refused, and nothing reset first: the counters usage named there would
    have counted in, their own, keep what they held."""
    await _spend(world.person, world.person.personal_org_id, 0.1)
    own_before = await _daily_used(client, world, world.person.personal_org_id)

    shown = await client.get(
        "/api/copilot/admin/rate_limit",
        params={"user_id": world.person.user_id, "org_id": world.elsewhere[where]},
    )
    reset = await client.post(
        "/api/copilot/admin/rate_limit/reset",
        json={"user_id": world.person.user_id, "org_id": world.elsewhere[where]},
    )
    own_after = await _daily_used(client, world, world.person.personal_org_id)

    assert (shown.status_code, reset.status_code) == (404, 404), (
        shown.text,
        reset.text,
    )
    assert own_after == own_before > 0


async def test_a_live_team_organization_they_work_in_has_their_counters_there(
    world: World, client: httpx.AsyncClient
):
    own = await _daily_used(client, world, world.person.personal_org_id)

    there = await _daily_used(client, world, world.team_org_id)

    assert there > own > 0, (there, own)


async def _spend(person: Account, org_id: str, cost_usd: float) -> None:
    """Their spend in *org_id*, as Otto's turns there record it."""
    await persist_and_record_usage(
        session=None,
        user_id=person.user_id,
        prompt_tokens=1,
        completion_tokens=1,
        cost_usd=cost_usd,
        org_id=org_id,
    )


async def _daily_used(client: httpx.AsyncClient, world: World, org_id: str) -> int:
    """The person's daily usage in *org_id*, as an admin reads it."""
    _sign_in_as_admin(world)
    shown = await client.get(
        "/api/copilot/admin/rate_limit",
        params={"user_id": world.person.user_id, "org_id": org_id},
    )
    assert shown.status_code == 200, shown.text
    return shown.json()["daily_cost_used_microdollars"]


def _sign_in_as_admin(world: World) -> None:
    admin = world.admin
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": admin.user_id,
        "role": "admin",
        "email": admin.email,
    }
    app.dependency_overrides[get_user_id] = lambda: admin.user_id
