"""Who may run Otto on the Advanced model in a chat, end to end.

In a team organization's chat the organization's plan decides, whatever plan
the member has of their own; in a personal chat the person's own does. The real
app, the test database, Redis, RabbitMQ and the scheduler service, as a hosted
installation with payments on: a message sent while the member is at their
running-turn cap waits in the queue, and is published to Otto's executor with
its model once a slot frees, so both checks an Advanced turn passes are run.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import aio_pika
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import BaseModel

from backend.api.features.chat.published_turns_test_support import (
    published_turns,
    turn_published_for,
)
from backend.api.features.orgs.team_plan_test_support import (
    Account,
    Plan,
    clean_up,
    make_account,
    make_team_org,
)
from backend.api.rest_api import app
from backend.copilot import turn_queue
from backend.copilot.active_turns import get_running_turn_limit
from backend.copilot.model import create_chat_session
from backend.copilot.offers import (
    ADVANCED_TIER_LOCK_REASON,
    TEAM_ADVANCED_TIER_LOCK_REASON,
    advanced_tier_entitled,
)
from backend.copilot.turn_queue import TEAM_LACKS_ADVANCED
from backend.data.db import prisma
from backend.data.org_plan import forget_org_plan
from backend.data.subscription_trial_integration_fixtures import pin_usage_clock
from backend.platform_linking.chat_experts import (
    ADVANCED_FALLBACK_NOTICE,
    resolve_turn_model,
)
from backend.util import entitlements
from backend.util.clients import get_scheduler_client
from backend.util.json import SafeJson
from backend.util.settings import BehaveAs
from backend.util.test import SpinTestServer

REFUSED = {"detail": "advanced_tier_not_entitled"}


class World(BaseModel):
    member: Account
    staff: Account
    org_id: str
    team_id: str
    # The member's chat in the team organization, and one of their own.
    team_chat: str
    own_chat: str
    # Chats of theirs that hold every running slot they have.
    running: list[str]

    def in_team(self) -> dict[str, str]:
        return {"X-Org-Id": self.org_id, "X-Team-Id": self.team_id}

    def in_own(self) -> dict[str, str]:
        return {"X-Org-Id": self.member.personal_org_id}


MakeWorld = Callable[..., Awaitable[World]]


@pytest.fixture(autouse=True)
def hosted(monkeypatch: pytest.MonkeyPatch, set_platform_payment, real_entitlement):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(entitlements.settings.config, "behave_as", BehaveAs.CLOUD)
    set_platform_payment(True)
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
async def published() -> AsyncIterator[aio_pika.abc.AbstractQueue]:
    async with published_turns() as copies:
        yield copies


@pytest_asyncio.fixture
async def make_world(server: SpinTestServer) -> AsyncIterator[MakeWorld]:
    await get_scheduler_client(should_retry=True).health_check_async()
    accounts: list[Account] = []

    async def make(
        own_tier: str, plan: Plan | None, features: dict[str, Any] | None = None
    ) -> World:
        for label, tier in (
            ("adv-owner", "PRO"),
            ("adv-member", own_tier),
            ("adv-staff", "NO_TIER"),
        ):
            accounts.append(await make_account(label, tier))
        owner, member, staff = accounts[-3:]
        org_id, team_id = await make_team_org(owner, plan, member)
        if features is not None:
            await _set_features(org_id, features)
        team_chat = await create_chat_session(
            member.user_id, dry_run=False, organization_id=org_id, team_id=team_id
        )
        own_chat = await create_chat_session(
            member.user_id, dry_run=False, organization_id=member.personal_org_id
        )
        running = [
            (await create_chat_session(member.user_id, dry_run=False)).session_id
            for _ in range(get_running_turn_limit())
        ]
        await prisma.chatsession.update_many(
            where={"id": {"in": running}}, data={"chatStatus": "running"}
        )
        return World(
            member=member,
            staff=staff,
            org_id=org_id,
            team_id=team_id,
            team_chat=team_chat.session_id,
            own_chat=own_chat.session_id,
            running=running,
        )

    try:
        yield make
    finally:
        await clean_up(accounts)


async def test_a_member_without_a_plan_runs_advanced_in_a_max_team(
    make_world: MakeWorld,
    client: httpx.AsyncClient,
    published: aio_pika.abc.AbstractQueue,
):
    world = await make_world("NO_TIER", Plan(tier="MAX"))
    _signed_in(world.member)

    assert await _advanced_lock(client, world.in_team()) is None
    await _runs_advanced(client, published, world, world.team_chat, world.in_team())


async def test_a_members_own_max_plan_doesnt_give_advanced_in_a_pro_team(
    make_world: MakeWorld,
    client: httpx.AsyncClient,
    published: aio_pika.abc.AbstractQueue,
):
    world = await make_world("MAX", Plan(tier="PRO"))
    _signed_in(world.member)

    refused = await _send(client, world.team_chat, world.in_team())

    assert (refused.status_code, refused.json()) == (403, REFUSED)
    lock = await _advanced_lock(client, world.in_team())
    assert lock == TEAM_ADVANCED_TIER_LOCK_REASON
    # Their own chats still go by their own plan.
    assert await _advanced_lock(client, world.in_own()) is None
    await _runs_advanced(client, published, world, world.own_chat, world.in_own())


@pytest.mark.parametrize(
    "own_tier, plan_tier, allowed", [("MAX", "PRO", True), ("NO_TIER", "MAX", False)]
)
async def test_on_chatgpt_the_members_own_plan_decides_in_a_team_too(
    make_world: MakeWorld,
    client: httpx.AsyncClient,
    own_tier: str,
    plan_tier: str,
    allowed: bool,
):
    """A ChatGPT connection is the member's own and costs the team nothing."""
    world = await make_world(own_tier, Plan(tier=plan_tier))
    chat = await create_chat_session(
        world.member.user_id,
        dry_run=False,
        organization_id=world.org_id,
        team_id=world.team_id,
        llm_auth_provider="codex",
        llm_credential_id="cred-1",
    )
    _signed_in(world.member)

    sent = await _send(client, chat.session_id, world.in_team())
    from_a_bot = await resolve_turn_model(world.member.user_id, "advanced", chat)

    if allowed:
        assert sent.status_code == 200, sent.text
        assert await _status_of(chat.session_id) == "queued"
        assert from_a_bot == ("advanced", None)
        return
    assert (sent.status_code, sent.json()) == (403, REFUSED)
    assert from_a_bot == ("standard", ADVANCED_FALLBACK_NOTICE)


async def test_a_personal_account_below_max_is_refused_as_before(
    make_world: MakeWorld, client: httpx.AsyncClient
):
    """The team's Max plan gives nothing outside the team."""
    world = await make_world("PRO", Plan(tier="MAX"))
    _signed_in(world.member)

    refused = await _send(client, world.own_chat, world.in_own())

    assert (refused.status_code, refused.json()) == (403, REFUSED)
    lock = await _advanced_lock(client, world.in_own())
    assert lock == ADVANCED_TIER_LOCK_REASON


@pytest.mark.parametrize(
    "tier, features, allowed",
    [
        ("PRO", {"advanced_model_tier": True}, True),
        ("MAX", {"advanced_model_tier": False}, False),
        ("MAX", {"advanced_model_tier": "no", "something_else": False}, True),
        ("PRO", {"advanced_model_tier": 1, "something_else": True}, False),
        ("MAX", ["advanced_model_tier"], True),
    ],
    ids=["sold", "withheld", "wrong-type-max", "wrong-type-pro", "not-an-object"],
)
async def test_an_override_beats_the_tier_and_survives_a_plan_change(
    make_world: MakeWorld,
    client: httpx.AsyncClient,
    published: aio_pika.abc.AbstractQueue,
    tier: str,
    features: Any,
    allowed: bool,
):
    world = await make_world("NO_TIER", Plan(tier=tier), features)
    await _staff_set_plan(client, world, tier)
    row = await prisma.organizationsubscription.find_unique_or_raise(
        where={"organizationId": world.org_id}
    )
    assert row.entitlements == features
    _signed_in(world.member)

    if allowed:
        await _runs_advanced(client, published, world, world.team_chat, world.in_team())
        return
    refused = await _send(client, world.team_chat, world.in_team())
    assert (refused.status_code, refused.json()) == (403, REFUSED)


async def test_an_ended_plan_gives_no_advanced_even_with_an_override(
    make_world: MakeWorld, client: httpx.AsyncClient
):
    world = await make_world(
        "MAX", Plan(tier="MAX", ended=True), {"advanced_model_tier": True}
    )
    _signed_in(world.member)

    refused = await _send(client, world.team_chat, world.in_team())

    assert (refused.status_code, refused.json()) == (403, REFUSED)
    lock = await _advanced_lock(client, world.in_team())
    assert lock == TEAM_ADVANCED_TIER_LOCK_REASON


@pytest.mark.parametrize(
    "own_tier, plan_tier, status", [("MAX", "PRO", 403), ("NO_TIER", "MAX", 202)]
)
async def test_a_teams_chat_goes_by_the_team_after_switching_organization(
    make_world: MakeWorld,
    client: httpx.AsyncClient,
    own_tier: str,
    plan_tier: str,
    status: int,
):
    """Keep going acts on the chat it names, whichever organization is open."""
    world = await make_world(own_tier, Plan(tier=plan_tier))
    await _free_a_slot(world)
    _signed_in(world.member)

    kept_going = await client.post(
        f"/api/chat/sessions/{world.team_chat}/continue",
        headers=world.in_own(),
        json={"model": "advanced"},
    )

    assert kept_going.status_code == status, kept_going.text


async def test_a_removed_member_gets_nothing_from_the_teams_plan(
    make_world: MakeWorld, client: httpx.AsyncClient
):
    world = await make_world("MAX", Plan(tier="MAX"))
    assert await advanced_tier_entitled(world.member.user_id, world.org_id, "platform")
    await prisma.orgmember.delete_many(
        where={"orgId": world.org_id, "userId": world.member.user_id}
    )
    _signed_in(world.member)

    sent = await _send(client, world.team_chat, world.in_team())

    assert sent.status_code == 403, sent.text
    assert not await advanced_tier_entitled(
        world.member.user_id, world.org_id, "platform"
    )


async def test_a_queued_turn_goes_back_when_the_teams_plan_loses_advanced(
    make_world: MakeWorld,
    client: httpx.AsyncClient,
    published: aio_pika.abc.AbstractQueue,
):
    """The turn was accepted on Max; staff then move the team to Pro. The
    member's chat says why Otto didn't start and what to do, takes their next
    message, and never held up a turn in their own chat."""
    world = await make_world("MAX", Plan(tier="MAX"))
    _signed_in(world.member)
    await _queue_advanced(client, world.team_chat, world.in_team())
    await _queue_advanced(client, world.own_chat, world.in_own())
    await _staff_set_plan(client, world, "PRO")
    await turn_queue.dispatch_next_for_user(world.member.user_id)

    # Told without waiting for a running turn to end.
    await _until_status(world.team_chat, "idle")
    chat = await client.get(
        f"/api/chat/sessions/{world.team_chat}", headers=world.in_team()
    )
    assert chat.status_code == 200, chat.text
    last = chat.json()["messages"][-1]
    assert (last["role"], last["content"]) == ("assistant", TEAM_LACKS_ADVANCED)

    await _free_a_slot(world)
    await turn_queue.dispatch_next_for_user(world.member.user_id)
    assert (await turn_published_for(published, world.own_chat)).model == "advanced"

    resent = await _send(client, world.team_chat, world.in_team(), model="standard")
    assert resent.status_code == 200, resent.text
    assert await _status_of(world.team_chat) == "queued"


async def test_a_queued_turn_on_a_personal_plan_still_waits_for_it(
    make_world: MakeWorld, client: httpx.AsyncClient
):
    world = await make_world("MAX", Plan(tier="MAX"))
    _signed_in(world.member)
    await _queue_advanced(client, world.own_chat, world.in_own())
    await prisma.user.update(
        where={"id": world.member.user_id}, data={"subscriptionTier": "PRO"}
    )
    await _free_a_slot(world)

    assert not await turn_queue.dispatch_next_for_user(world.member.user_id)
    assert await _status_of(world.own_chat) == "queued"


async def test_self_hosted_gives_advanced_in_a_team_without_a_plan(
    make_world: MakeWorld,
    client: httpx.AsyncClient,
    published: aio_pika.abc.AbstractQueue,
    monkeypatch: pytest.MonkeyPatch,
    set_platform_payment,
):
    monkeypatch.setattr(entitlements.settings.config, "behave_as", BehaveAs.LOCAL)
    set_platform_payment(False)
    world = await make_world("NO_TIER", None)
    _signed_in(world.member)

    assert await _advanced_lock(client, world.in_team()) is None
    await _runs_advanced(client, published, world, world.team_chat, world.in_team())


@pytest.mark.parametrize(
    "own_tier, ended, allowed",
    [("MAX", None, True), ("PRO", None, False), ("MAX", True, True)],
    ids=["own-max", "own-pro", "own-max-after-the-teams-plan-ended"],
)
async def test_with_payments_off_a_team_without_a_plan_goes_by_the_members_own(
    make_world: MakeWorld,
    client: httpx.AsyncClient,
    set_platform_payment,
    own_tier: str,
    ended: bool | None,
    allowed: bool,
):
    """An installation that keeps plans' rules (``BEHAVE_AS=cloud``) but sells
    none: the team can't get a plan there."""
    set_platform_payment(False)
    plan = Plan(tier="PRO", ended=True) if ended else None
    world = await make_world(own_tier, plan)
    _signed_in(world.member)

    sent = await _send(client, world.team_chat, world.in_team())
    lock = await _advanced_lock(client, world.in_team())

    if allowed:
        assert (sent.status_code, lock) == (200, None), sent.text
        return
    assert (sent.status_code, sent.json()) == (403, REFUSED)
    assert lock == ADVANCED_TIER_LOCK_REASON


async def _runs_advanced(
    client: httpx.AsyncClient,
    published: aio_pika.abc.AbstractQueue,
    world: World,
    session_id: str,
    headers: dict[str, str],
) -> None:
    """An Advanced message to the chat is accepted, and its turn reaches
    Otto's executor on Advanced."""
    await _queue_advanced(client, session_id, headers)
    await _free_a_slot(world)
    # A plan staff just set tries the queue in the background too, so which
    # try starts the turn, and what this one returns, varies.
    await turn_queue.dispatch_next_for_user(world.member.user_id)
    assert (await turn_published_for(published, session_id)).model == "advanced"


async def _queue_advanced(
    client: httpx.AsyncClient, session_id: str, headers: dict[str, str]
) -> None:
    sent = await _send(client, session_id, headers)
    assert sent.status_code == 200, sent.text
    assert await _status_of(session_id) == "queued"


async def _send(
    client: httpx.AsyncClient,
    session_id: str,
    headers: dict[str, str],
    model: str = "advanced",
) -> httpx.Response:
    return await client.post(
        f"/api/chat/sessions/{session_id}/stream",
        headers=headers,
        json={
            "message": "Draft the weekly update",
            "is_user_message": True,
            "model": model,
        },
    )


async def _advanced_lock(
    client: httpx.AsyncClient, headers: dict[str, str]
) -> str | None:
    """Why the picker locks Advanced on AutoGPT's own connection."""
    shown = await client.get("/api/chat/connections", headers=headers)
    assert shown.status_code == 200, shown.text
    [platform] = [o for o in shown.json()["offers"] if o["auth_provider"] == "platform"]
    [advanced] = [t for t in platform["tiers"] if t["tier"] == "advanced"]
    return advanced["lock_reason"]


async def _staff_set_plan(client: httpx.AsyncClient, world: World, tier: str) -> None:
    """Staff set the team's plan on the admin route, then the member is signed
    in again."""
    _signed_in(world.staff, role="admin")
    changed = await client.put(
        f"/api/admin/org-plans/orgs/{world.org_id}", json={"tier": tier, "seats": 5}
    )
    assert changed.status_code == 200, changed.text
    _signed_in(world.member)


async def _set_features(org_id: str, features: Any) -> None:
    await prisma.organizationsubscription.update(
        where={"organizationId": org_id}, data={"entitlements": SafeJson(features)}
    )
    forget_org_plan(org_id)


async def _free_a_slot(world: World) -> None:
    await prisma.chatsession.update(
        where={"id": world.running[0]}, data={"chatStatus": "idle"}
    )


async def _until_status(session_id: str, status: str) -> None:
    async with asyncio.timeout(30):
        while await _status_of(session_id) != status:
            await asyncio.sleep(0.05)


async def _status_of(session_id: str) -> str:
    row = await prisma.chatsession.find_unique_or_raise(where={"id": session_id})
    return row.chatStatus


def _signed_in(account: Account, role: str = "user") -> None:
    payload = {**account.payload(), "role": role}
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
