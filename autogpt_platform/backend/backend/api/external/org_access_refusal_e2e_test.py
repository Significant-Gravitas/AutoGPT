"""Someone who may no longer act in a team organization is refused as not
allowed (403), never asked to pay (402), by every External API route that
checks the plan, end to end: the real app, a real key held by a member of a
team organization on a plan, in Postgres and Redis, with payments on.

Every route reads the membership and the organization live before the plan
check, which reads them again: a removal that begins (``start_org_member_removal``
suspends the membership), or a deletion, between the two reads leaves the plan
check alone to refuse. Each route's request is held at the plan check's own read
until that has happened (the bad order, forced). A route refused another way,
before the plan check, never reaches the hold and fails here.
"""

import asyncio
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi import params
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute
from pydantic import BaseModel

from backend.api.external.v2.app import v2_app
from backend.api.features.orgs import db as org_db
from backend.api.features.orgs.team_plan_test_support import (
    Account,
    Plan,
    clean_up,
    make_account,
    make_team_org,
)
from backend.api.rest_api import app
from backend.data import entitlement, org_plan
from backend.data.db import prisma
from backend.data.org_plan import get_org_plan_snapshot

from .v2.key_scope_test_support import make_key

NOT_A_MEMBER = "You aren't an active member of this organization."
NOT_ACTIVE = "This organization is no longer active."
# Far above any step here: a request that never reaches the plan check fails.
WAIT_S = 30


class PaidRoute(BaseModel):
    method: str
    path: str
    multipart: bool = False

    def __str__(self) -> str:
        return f"{self.method} {self.path}"


def _checks_the_plan(dependant: Dependant) -> bool:
    return any(
        getattr(dependency.call, "__qualname__", "").startswith(
            "require_paid_permission."
        )
        or _checks_the_plan(dependency)
        for dependency in dependant.dependencies
    )


def _paid_routes() -> list[PaidRoute]:
    """Every v2 route behind ``require_paid_permission``, and v1's run route,
    which checks the plan in its handler."""
    routes = [
        PaidRoute(
            method=method,
            path=f"/api/v2{route.path}",
            multipart=any(
                isinstance(field.field_info, params.Form)
                for field in route.dependant.body_params
            ),
        )
        for route in v2_app.routes
        if isinstance(route, APIRoute) and _checks_the_plan(route.dependant)
        for method in sorted(route.methods)
    ]
    assert routes, "no v2 route checks the plan"
    routes.append(
        PaidRoute(
            method="POST", path="/external-api/v1/graphs/{graph_id}/execute/{version}"
        )
    )
    return routes


PAID_ROUTES = _paid_routes()


class Held:
    """The first call of *real* waits, once it has started, until released;
    later calls go straight through."""

    def __init__(self, real: Callable[..., Awaitable[Any]]) -> None:
        self.real = real
        self.reached = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not self.reached.is_set():
            self.reached.set()
            await asyncio.wait_for(self.release.wait(), WAIT_S)
        return await self.real(*args, **kwargs)


class World(BaseModel):
    owner: Account
    member: Account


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
        accounts.append(await make_account("refusal-owner", "PRO"))
        accounts.append(await make_account("refusal-member", "NO_TIER"))
        yield World(owner=accounts[0], member=accounts[1])
    finally:
        try:
            await clean_up(accounts)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest_asyncio.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.parametrize("route", PAID_ROUTES, ids=str)
async def test_a_member_whose_removal_begins_mid_request_is_refused_as_not_allowed(
    world: World,
    client: httpx.AsyncClient,
    real_entitlement: None,
    monkeypatch: pytest.MonkeyPatch,
    route: PaidRoute,
):
    org_id, _ = await make_team_org(world.owner, Plan(tier="BUSINESS"), world.member)
    key = await make_key(world.member.user_id, org_id)
    held = Held(org_plan.query_active_membership)
    monkeypatch.setattr(org_plan, "query_active_membership", held)

    async def removal_begins() -> None:
        await org_db.start_org_member_removal(
            org_id, world.member.user_id, world.owner.user_id
        )

    answer = await _ask_while(client, key, route, held, removal_begins)

    assert answer.status_code == 403, f"{route}: {answer.text}"
    assert NOT_A_MEMBER in answer.text, f"{route}: {answer.text}"


@pytest.mark.parametrize("route", PAID_ROUTES, ids=str)
async def test_a_member_of_an_organization_deleted_mid_request_is_refused_as_not_allowed(
    world: World,
    client: httpx.AsyncClient,
    real_entitlement: None,
    monkeypatch: pytest.MonkeyPatch,
    route: PaidRoute,
):
    """Its plan was read, and so cached, before it was deleted."""
    org_id, _ = await make_team_org(world.owner, Plan(tier="BUSINESS"), world.member)
    key = await make_key(world.member.user_id, org_id)
    assert (await get_org_plan_snapshot(org_id)).is_live
    held = Held(entitlement.get_org_plan_snapshot)
    monkeypatch.setattr(entitlement, "get_org_plan_snapshot", held)

    async def deleted() -> None:
        await org_db.delete_org(org_id, world.owner.user_id)

    answer = await _ask_while(client, key, route, held, deleted)

    assert answer.status_code == 403, f"{route}: {answer.text}"
    assert NOT_ACTIVE in answer.text, f"{route}: {answer.text}"


async def _ask_while(
    client: httpx.AsyncClient,
    key: str,
    route: PaidRoute,
    held: Held,
    meanwhile: Callable[[], Awaitable[None]],
) -> httpx.Response:
    """*route*, run until the plan check is held, then *meanwhile*, then the
    rest of the request. A placeholder fills each path parameter and the body
    is empty: the plan is checked before either is read."""
    request = asyncio.create_task(_ask(client, key, route))
    try:
        await asyncio.wait_for(held.reached.wait(), WAIT_S)
        await meanwhile()
        held.release.set()
        return await asyncio.wait_for(request, WAIT_S)
    finally:
        held.release.set()
        if not request.done():
            request.cancel()


async def _ask(client: httpx.AsyncClient, key: str, route: PaidRoute) -> httpx.Response:
    url = re.sub(r"\{[^}]+\}", "1", route.path)
    headers = {"X-API-Key": key, "Idempotency-Key": str(uuid.uuid4())}
    if route.multipart:
        return await client.request(
            route.method, url, headers=headers, files={"file": ("a.txt", b"a")}
        )
    if route.method in ("GET", "DELETE"):
        return await client.request(route.method, url, headers=headers)
    return await client.request(route.method, url, headers=headers, json={})
