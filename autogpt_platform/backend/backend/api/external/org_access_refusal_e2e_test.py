"""Someone who may no longer act in a team organization is refused as not
allowed (403), never asked to pay (402), end to end: the real app, a member of
a team organization on a plan, in Postgres and Redis, with payments on. Every
External API route that checks the plan is asked with a real key, and the web
app as the signed-in member.

Every route reads the membership and the organization live before the plan
check, which reads them again: a removal that begins (``start_org_member_removal``
suspends the membership), or a deletion, between the two reads leaves the plan
check alone to refuse. Each route's request is held at the plan check's own read
until that has happened (the bad order, forced). A route refused another way,
before the plan check, never reaches the hold and fails here. The plan check
then refuses in the request context's own words, so the web app does what it
does when the request context refuses: it opens the person's personal
organization (``lost-organization.ts``). The web app's case is a route behind
the paywall (``GET /api/builder/search``): a chat send holds its organization
for the whole request, and that hold answers a removal first.

An archived organization stays open to read: a paid action there is refused
with words of its own, which the web app shows rather than leaving it.
"""

import asyncio
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.dependencies import (
    NOT_AN_ACTIVE_MEMBER_DETAIL,
    ORGANIZATION_DELETED_DETAIL,
)
from autogpt_libs.auth.jwt_utils import get_jwt_payload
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
from backend.copilot.model import create_chat_session
from backend.data import entitlement, org_plan
from backend.data.db import prisma
from backend.data.org_plan import forget_org_plan, get_org_plan_snapshot

from .v2.key_scope_test_support import make_key

ARCHIVED = entitlement.paywall_message("org_archived")
LOST_ORGANIZATION = (NOT_AN_ACTIVE_MEMBER_DETAIL, ORGANIZATION_DELETED_DETAIL)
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


class Chat(BaseModel):
    """The member's chat in the team organization, as the web app names it."""

    org_id: str
    team_id: str
    session_id: str

    def headers(self) -> dict[str, str]:
        return {"X-Org-Id": self.org_id, "X-Team-Id": self.team_id}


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
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest_asyncio.fixture
async def chat(world: World) -> Chat:
    org_id, team_id = await make_team_org(
        world.owner, Plan(tier="BUSINESS"), world.member
    )
    session = await create_chat_session(
        world.member.user_id, dry_run=False, organization_id=org_id, team_id=team_id
    )
    return Chat(org_id=org_id, team_id=team_id, session_id=session.session_id)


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

    answer = await _ask_while(_ask(client, key, route), held, removal_begins)

    assert answer.status_code == 403, f"{route}: {answer.text}"
    assert NOT_AN_ACTIVE_MEMBER_DETAIL in answer.text, f"{route}: {answer.text}"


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

    answer = await _ask_while(_ask(client, key, route), held, deleted)

    assert answer.status_code == 403, f"{route}: {answer.text}"
    assert ORGANIZATION_DELETED_DETAIL in answer.text, f"{route}: {answer.text}"


@pytest.mark.parametrize("route", PAID_ROUTES, ids=str)
async def test_a_paid_action_in_an_archived_organization_is_refused_as_archived(
    world: World,
    client: httpx.AsyncClient,
    real_entitlement: None,
    route: PaidRoute,
):
    org_id, _ = await make_team_org(world.owner, Plan(tier="BUSINESS"), world.member)
    key = await make_key(world.member.user_id, org_id)
    await _archive(org_id)

    answer = await _ask(client, key, route)

    assert answer.status_code == 403, f"{route}: {answer.text}"
    assert ARCHIVED in answer.text, f"{route}: {answer.text}"
    assert not any(lost in answer.text for lost in LOST_ORGANIZATION), answer.text


async def test_a_web_app_request_whose_sender_is_removed_mid_request_is_refused_as_the_request_context_refuses(
    world: World,
    chat: Chat,
    client: httpx.AsyncClient,
    real_entitlement: None,
    monkeypatch: pytest.MonkeyPatch,
):
    held = Held(org_plan.query_active_membership)
    monkeypatch.setattr(org_plan, "query_active_membership", held)

    async def removal_begins() -> None:
        await org_db.start_org_member_removal(
            chat.org_id, world.member.user_id, world.owner.user_id
        )

    answer = await _ask_while(_search(client, world.member, chat), held, removal_begins)
    after = await _search(client, world.member, chat)

    assert answer.status_code == 403, answer.text
    assert answer.json()["detail"] == NOT_AN_ACTIVE_MEMBER_DETAIL, answer.text
    # The next send is refused before the plan check, by the request context.
    assert (after.status_code, after.json()["detail"]) == (403, answer.json()["detail"])


async def test_a_web_app_request_in_an_organization_deleted_mid_request_is_refused_as_the_request_context_refuses(
    world: World,
    chat: Chat,
    client: httpx.AsyncClient,
    real_entitlement: None,
    monkeypatch: pytest.MonkeyPatch,
):
    assert (await get_org_plan_snapshot(chat.org_id)).is_live
    held = Held(entitlement.get_org_plan_snapshot)
    monkeypatch.setattr(entitlement, "get_org_plan_snapshot", held)

    async def deleted() -> None:
        await org_db.delete_org(chat.org_id, world.owner.user_id)

    answer = await _ask_while(_search(client, world.member, chat), held, deleted)
    after = await _search(client, world.member, chat)

    assert answer.status_code == 403, answer.text
    assert answer.json()["detail"] == ORGANIZATION_DELETED_DETAIL, answer.text
    assert (after.status_code, after.json()["detail"]) == (403, answer.json()["detail"])


async def test_a_chat_send_in_an_archived_organization_is_refused_and_the_chat_stays_open(
    world: World, chat: Chat, client: httpx.AsyncClient, real_entitlement: None
):
    await _archive(chat.org_id)

    sent = await _send(client, world.member, chat)
    read = await client.get(
        f"/api/chat/sessions/{chat.session_id}", headers=chat.headers()
    )

    assert sent.status_code == 403, sent.text
    assert sent.json()["detail"] == ARCHIVED, sent.text
    assert read.status_code == 200, read.text


async def _archive(org_id: str) -> None:
    """The organization archived, as staff would; nothing in the app archives
    one yet."""
    await prisma.organization.update(
        where={"id": org_id}, data={"archivedAt": datetime.now(timezone.utc)}
    )
    forget_org_plan(org_id)


async def _ask_while(
    asking: Awaitable[httpx.Response],
    held: Held,
    meanwhile: Callable[[], Awaitable[None]],
) -> httpx.Response:
    """The request *asking* makes, run until the plan check is held, then
    *meanwhile*, then the rest of the request."""
    request = asyncio.ensure_future(asking)
    try:
        await asyncio.wait_for(held.reached.wait(), WAIT_S)
        await meanwhile()
        held.release.set()
        return await asyncio.wait_for(request, WAIT_S)
    finally:
        held.release.set()
        if not request.done():
            request.cancel()
        # A request left running would outlive the client it was made with.
        await asyncio.gather(request, return_exceptions=True)


async def _ask(client: httpx.AsyncClient, key: str, route: PaidRoute) -> httpx.Response:
    """*route* with a placeholder for each path parameter and an empty body:
    the plan is checked before either is read."""
    url = re.sub(r"\{[^}]+\}", "1", route.path)
    headers = {"X-API-Key": key, "Idempotency-Key": str(uuid.uuid4())}
    if route.multipart:
        return await client.request(
            route.method, url, headers=headers, files={"file": ("a.txt", b"a")}
        )
    if route.method in ("GET", "DELETE"):
        return await client.request(route.method, url, headers=headers)
    return await client.request(route.method, url, headers=headers, json={})


async def _send(
    client: httpx.AsyncClient, member: Account, chat: Chat
) -> httpx.Response:
    """A message the member sends in the chat, from the web app."""
    _signed_in(member)
    return await client.post(
        f"/api/chat/sessions/{chat.session_id}/stream",
        headers=chat.headers(),
        json={"message": "Draft the weekly update", "is_user_message": True},
    )


async def _search(
    client: httpx.AsyncClient, member: Account, chat: Chat
) -> httpx.Response:
    """A search in the builder, a route behind the paywall, from the web app
    in the chat's organization."""
    _signed_in(member)
    return await client.get(
        "/api/builder/search",
        params={"search_query": "report"},
        headers=chat.headers(),
    )


def _signed_in(member: Account) -> None:
    app.dependency_overrides[get_jwt_payload] = member.payload
    app.dependency_overrides[get_user_id] = lambda: member.user_id
