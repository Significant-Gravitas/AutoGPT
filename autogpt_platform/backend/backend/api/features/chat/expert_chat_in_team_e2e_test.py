"""A member whom only their company's plan covers starts a chat with an expert
they hired in the company's organization while their personal organization
is open, and sends one message: the turn is counted on the company's plan,
and nothing on their own (ruling 12-20 on design call 12, T2).

End to end with the real app, the test database, Redis, RabbitMQ and the
scheduler service, payments on. The chat route admits the chat on the plan of
the organization the expert was hired into, and opens it there. The message
goes to that chat in its own organization, as the app sends a chat's
messages. Sending publishes the turn to Otto's executor, whose attribution
step (``trial_cost_context`` over the turn's entry) records what the model
cost, and whose end of turn (``mark_session_completed``) ends the stream.
Staff read where it went on the usage the admin routes report.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator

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
from backend.copilot import transports
from backend.copilot.executor.utils import CoPilotExecutionEntry
from backend.copilot.model import get_chat_session
from backend.copilot.stream_registry import mark_session_completed
from backend.copilot.token_tracking import persist_and_record_usage
from backend.copilot.trial_cost_context import trial_cost_context
from backend.data.db import prisma
from backend.data.subscription_trial_integration_fixtures import pin_usage_clock
from backend.util.clients import get_scheduler_client
from backend.util.settings import BehaveAs
from backend.util.test import SpinTestServer

TURN_COST_USD = 0.25
# Far longer than the stream takes to end once the turn has; only a stream
# the end of the turn never reached waits this long.
STREAM_END_DEADLINE_S = 60


class World(BaseModel):
    admin: Account
    member: Account
    org_id: str
    personal_team_id: str
    expert_id: str

    def personal_open(self) -> dict[str, str]:
        return {
            "X-Org-Id": self.member.personal_org_id,
            "X-Team-Id": self.personal_team_id,
        }


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, set_platform_payment):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    # The deployment offers chats on its own model route, as the hosted
    # platform does; this stack has no model key, so its dummy engine stands
    # in. Without a route, a chat with an expert is refused before its plan.
    monkeypatch.setattr(transports.config, "test_mode", True)
    set_platform_payment(True)
    pin_usage_clock(monkeypatch)
    # Off the cloud, a chat opens only with a provider key, and fork CI has none.
    monkeypatch.setattr(transports.settings.config, "behave_as", BehaveAs.CLOUD)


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
async def world(server: SpinTestServer) -> AsyncIterator[World]:
    """A member with no plan of their own in a company on Business, with an
    expert they hired in the company's organization."""
    # Sending a message cancels the chat's pending "Resume at reset" on the
    # scheduler service, which may still be starting.
    await get_scheduler_client(should_retry=True).health_check_async()
    accounts: list[Account] = []
    try:
        admin = await make_account("expert-chat-admin", "PRO")
        accounts.append(admin)
        owner = await make_account("expert-chat-owner", "PRO")
        accounts.append(owner)
        member = await make_account("expert-chat-member", "NO_TIER")
        accounts.append(member)
        org_id, team_id = await make_team_org(owner, Plan(tier="BUSINESS"), member)
        personal_team = await prisma.team.find_first_or_raise(
            where={"orgId": member.personal_org_id, "isDefault": True}
        )
        expert = await prisma.expert.create(
            data={
                "ownerUserId": member.user_id,
                "name": f"Nova {uuid.uuid4().hex[:6]}",
                "role": "Analyst",
                "identity": "You are Nova, an analyst.",
                "organizationId": org_id,
                "teamId": team_id,
            }
        )
        yield World(
            admin=admin,
            member=member,
            org_id=org_id,
            personal_team_id=personal_team.id,
            expert_id=expert.id,
        )
    finally:
        await clean_up(accounts)


async def test_a_chat_with_an_expert_hired_in_the_company_is_counted_on_its_plan(
    world: World,
    client: httpx.AsyncClient,
    published: aio_pika.abc.AbstractQueue,
    real_entitlement: None,
):
    assert await _used(client, world, world.org_id) == 0
    _signed_in(world.member)

    started = await client.post(
        "/api/chat/sessions",
        headers=world.personal_open(),
        json={"expert_id": world.expert_id},
    )
    assert started.status_code == 200, started.text
    chat = started.json()
    sending = asyncio.create_task(
        client.post(
            f"/api/chat/sessions/{chat['id']}/stream",
            headers={"X-Org-Id": chat["organization_id"], "X-Team-Id": chat["team_id"]},
            json={"message": "Draft the weekly update", "is_user_message": True},
        )
    )
    try:
        entry = await _turn_unless_answered(published, chat["id"], sending)
        await _run_as_the_executor_does(entry)
        sent = await asyncio.wait_for(sending, STREAM_END_DEADLINE_S)
    finally:
        sending.cancel()
    assert sent.status_code == 200, sent.text

    in_company = await _used(client, world, world.org_id)
    in_own = await _used(client, world, world.member.personal_org_id)
    assert in_company > 0, "the turn should be counted on the company's plan"
    assert in_own == 0, f"none of it should be counted on their own: {in_own}"


async def _turn_unless_answered(
    published: aio_pika.abc.AbstractQueue,
    session_id: str,
    sending: "asyncio.Task[httpx.Response]",
) -> CoPilotExecutionEntry:
    """The turn the message published, or, when the send was answered first
    (refused before any turn started), a failure that says how it was."""
    waiting = asyncio.create_task(turn_published_for(published, session_id))
    try:
        await asyncio.wait({waiting, sending}, return_when=asyncio.FIRST_COMPLETED)
        if not waiting.done():
            answered = sending.result()
            raise AssertionError(
                "the message was answered before any turn started: "
                f"{answered.status_code} {answered.text}"
            )
        return waiting.result()
    finally:
        waiting.cancel()


async def _run_as_the_executor_does(entry: CoPilotExecutionEntry) -> None:
    """The turn under the attribution its entry carries, as Otto's executor
    runs it, with the cost its model call reports, then its end."""
    assert entry.user_id is not None
    session = await get_chat_session(entry.session_id, entry.user_id)
    async with trial_cost_context(entry.user_id, entry.cost_context):
        await persist_and_record_usage(
            session=session,
            user_id=entry.user_id,
            prompt_tokens=1_000,
            completion_tokens=200,
            cost_usd=TURN_COST_USD,
        )
    await mark_session_completed(entry.session_id, turn_id=entry.turn_id)


async def _used(client: httpx.AsyncClient, world: World, org_id: str) -> int:
    """What the member has spent today in *org_id*, as staff read it."""
    app.dependency_overrides[get_jwt_payload] = lambda: {
        **world.admin.payload(),
        "role": "admin",
    }
    app.dependency_overrides[get_user_id] = lambda: world.admin.user_id
    response = await client.get(
        "/api/copilot/admin/rate_limit",
        params={"user_id": world.member.user_id, "org_id": org_id},
    )
    _signed_in(world.member)
    assert response.status_code == 200, response.text
    return response.json()["daily_cost_used_microdollars"]


def _signed_in(account: Account) -> None:
    app.dependency_overrides[get_jwt_payload] = account.payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
