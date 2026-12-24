"""A team organization staff give a plan answers by it from the moment the
staff route returns, even when a member's request read the organization's plan
just before, end to end: the real app, its staff plan route and a route behind
the paywall, on Postgres and the shared Redis cache, with payments on.

The member's request is held right after its read of the plan, until staff have
set one (the bad order, forced); it then stores what it read. The next request
must not be answered from that.

With Redis out of reach for the plan's generation, each request reads the plan
from the database: it still answers, and a plan staff set counts at once.
Requests that find it out of reach together share one read of the plan.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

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
    set_plan,
)
from backend.api.rest_api import app
from backend.data import org_plan
from backend.data.db import prisma
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import as_str

# Far above any step here.
WAIT_S = 30
# How long staff are given before the held read is let go regardless: with no
# fence, staff's own read of the plan waits on the held one.
STAFF_ALONE_S = 10
PAYWALLED = "/api/builder/search"
# Requests sent together while the plan's generation is out of reach.
AT_ONCE = 5


class World(BaseModel):
    staff: Account
    owner: Account
    member: Account
    org_id: str
    team_id: str


class HeldAfterRead:
    """The first call of *real* reads, then waits until released before it
    returns what it read; later calls go straight through."""

    def __init__(self, real: Callable[..., Awaitable[Any]]) -> None:
        self.real = real
        self.reached = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        first = not self.reached.is_set()
        self.reached.set()
        result = await self.real(*args, **kwargs)
        if first:
            await asyncio.wait_for(self.release.wait(), WAIT_S)
        return result


class CountedReads:
    """*real*, counting its calls."""

    def __init__(self, real: Callable[..., Awaitable[Any]]) -> None:
        self.real = real
        self.calls = 0

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return await self.real(*args, **kwargs)


class OutOfReachTogether:
    """Redis for the plan's generation, out of reach: it answers its callers
    only once *parties* of them wait, so their reads fail at the same moment
    (the overlap, forced)."""

    def __init__(self, parties: int) -> None:
        self.barrier = asyncio.Barrier(parties)

    async def __call__(self) -> Any:
        await asyncio.wait_for(self.barrier.wait(), WAIT_S)
        raise ConnectionError("Redis is out of reach")


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, set_platform_payment):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    set_platform_payment(True)


@pytest_asyncio.fixture
async def world() -> AsyncIterator[World]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    accounts: list[Account] = []
    try:
        for label, tier in (
            ("staff", "NO_TIER"),
            ("owner", "PRO"),
            ("member", "NO_TIER"),
        ):
            accounts.append(await make_account(f"plan-race-{label}", tier))
        staff, owner, member = accounts
        org_id, team_id = await make_team_org(owner, None, member)
        yield World(
            staff=staff, owner=owner, member=member, org_id=org_id, team_id=team_id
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


async def test_a_plan_staff_set_counts_at_once_though_a_request_read_it_before(
    world: World,
    client: httpx.AsyncClient,
    real_entitlement: None,
    monkeypatch: pytest.MonkeyPatch,
):
    held = HeldAfterRead(org_plan.query_org_plan_snapshot)
    monkeypatch.setattr(org_plan, "query_org_plan_snapshot", held)
    in_the_org = {"X-Org-Id": world.org_id, "X-Team-Id": world.team_id}

    _signed_in(world.member)
    before = asyncio.create_task(client.get(PAYWALLED, headers=in_the_org))
    staff: asyncio.Task[httpx.Response] | None = None
    try:
        await asyncio.wait_for(held.reached.wait(), WAIT_S)
        _signed_in(world.staff, role="admin")
        staff = asyncio.create_task(
            client.put(
                f"/api/admin/org-plans/orgs/{world.org_id}",
                json={"tier": "BUSINESS", "seats": 5},
            )
        )
        await asyncio.wait({staff}, timeout=STAFF_ALONE_S)
        held.release.set()
        set_plan = await asyncio.wait_for(staff, WAIT_S)
        read_before = await asyncio.wait_for(before, WAIT_S)
    finally:
        held.release.set()
        running = [task for task in (before, staff) if task is not None]
        for task in running:
            if not task.done():
                task.cancel()
        # A request left running would outlive the client it was made with.
        await asyncio.gather(*running, return_exceptions=True)

    assert set_plan.status_code == 200, set_plan.text
    # The request that read the organization before it had a plan.
    assert read_before.status_code == 402, read_before.text
    _signed_in(world.member)
    after = await client.get(PAYWALLED, headers=in_the_org)
    assert after.status_code == 200, after.text


async def test_servers_of_two_versions_drop_each_others_snapshots(
    world: World, client: httpx.AsyncClient, real_entitlement: None
):
    """While a deploy runs both versions, a change made through either counts
    at once on the other: both start snapshots over under this one key, which
    the version before this one has too."""
    shared_key = f"org-plan-generation:v2:{world.org_id}"
    in_the_org = {"X-Org-Id": world.org_id, "X-Team-Id": world.team_id}
    redis = await get_redis_async()
    _signed_in(world.member)
    before = await client.get(PAYWALLED, headers=in_the_org)

    # The other version's staff route: the plan's row, then the shared key.
    await set_plan(world.org_id, Plan(tier="BUSINESS"))
    await redis.set(shared_key, "from-the-other-version", ex=3600)
    after = await client.get(PAYWALLED, headers=in_the_org)

    _signed_in(world.staff, role="admin")
    changed_here = await client.put(
        f"/api/admin/org-plans/orgs/{world.org_id}", json={"tier": "MAX", "seats": 5}
    )

    assert before.status_code == 402, before.text
    assert after.status_code == 200, after.text
    assert changed_here.status_code == 200, changed_here.text
    assert as_str(await redis.get(shared_key)) != "from-the-other-version"


async def test_with_the_plan_generation_out_of_reach_the_plan_is_read_from_the_database(
    world: World,
    client: httpx.AsyncClient,
    real_entitlement: None,
    monkeypatch: pytest.MonkeyPatch,
):
    async def redis_out_of_reach() -> Any:
        raise ConnectionError("Redis is out of reach")

    monkeypatch.setattr(org_plan, "get_async_redis", redis_out_of_reach)
    in_the_org = {"X-Org-Id": world.org_id, "X-Team-Id": world.team_id}

    _signed_in(world.member)
    before = await client.get(PAYWALLED, headers=in_the_org)
    _signed_in(world.staff, role="admin")
    set_plan = await client.put(
        f"/api/admin/org-plans/orgs/{world.org_id}",
        json={"tier": "BUSINESS", "seats": 5},
    )
    _signed_in(world.member)
    after = await client.get(PAYWALLED, headers=in_the_org)

    assert before.status_code == 402, before.text
    assert set_plan.status_code == 200, set_plan.text
    assert after.status_code == 200, after.text


async def test_requests_that_find_the_plan_generation_out_of_reach_together_share_a_read(
    world: World,
    client: httpx.AsyncClient,
    real_entitlement: None,
    monkeypatch: pytest.MonkeyPatch,
):
    reads = CountedReads(org_plan.query_org_plan_snapshot)
    monkeypatch.setattr(org_plan, "query_org_plan_snapshot", reads)
    # The requests' reads of the generation wait for one another, which
    # Redis's own timeout must not cut short.
    monkeypatch.setattr(org_plan, "REDIS_OP_TIMEOUT_S", WAIT_S)
    in_the_org = {"X-Org-Id": world.org_id, "X-Team-Id": world.team_id}
    _signed_in(world.member)

    monkeypatch.setattr(org_plan, "get_async_redis", OutOfReachTogether(1))
    alone = await client.get(PAYWALLED, headers=in_the_org)
    reads_of_one_request = reads.calls

    monkeypatch.setattr(org_plan, "get_async_redis", OutOfReachTogether(AT_ONCE))
    reads.calls = 0
    together = await asyncio.wait_for(
        asyncio.gather(
            *(client.get(PAYWALLED, headers=in_the_org) for _ in range(AT_ONCE))
        ),
        WAIT_S,
    )

    assert alone.status_code == 402, alone.text
    assert [response.status_code for response in together] == [402] * AT_ONCE
    assert reads_of_one_request > 0
    # As many reads as one request makes alone, not one per request.
    assert reads.calls == reads_of_one_request


def _signed_in(account: Account, role: str = "user") -> None:
    """The app's requests come from *account* from here on."""
    payload = {**account.payload(), "role": role}
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
