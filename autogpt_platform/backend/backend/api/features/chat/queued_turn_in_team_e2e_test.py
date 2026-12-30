"""A message a member sends to their chat in a team organization while they
are at their running-turn cap waits in the queue, and when it starts, its turn
spends from their allowance in that organization: never their personal one.

End to end with the real app, the test database, Redis, RabbitMQ and the
scheduler service: the chat route queues the message, the slot-free hook
(``dispatch_next_for_user``) promotes it and publishes the turn to Otto's
executor, and the executor's own attribution step (``trial_cost_context`` over
the turn's entry) is where its spend is recorded. The member reads where it
went on the usage display.
"""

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
from backend.copilot import turn_queue
from backend.copilot.active_turns import get_running_turn_limit
from backend.copilot.executor.utils import CoPilotExecutionEntry
from backend.copilot.model import create_chat_session, get_chat_session
from backend.copilot.token_tracking import persist_and_record_usage
from backend.copilot.trial_cost_context import trial_cost_context
from backend.data.db import prisma
from backend.data.subscription_trial_integration_fixtures import pin_usage_clock
from backend.util.clients import get_scheduler_client
from backend.util.test import SpinTestServer

TURN_COST_USD = 0.25


class World(BaseModel):
    member: Account
    org_id: str
    team_id: str
    # The member's chat in the team organization, and chats of theirs
    # running elsewhere, which hold every running slot they have.
    session_id: str
    running_session_ids: list[str]

    def team_headers(self) -> dict[str, str]:
        return {"X-Org-Id": self.org_id, "X-Team-Id": self.team_id}


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, set_platform_payment):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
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
async def world(server: SpinTestServer) -> AsyncIterator[World]:
    """A member on Pro of their own in a team organization on Business, with
    a chat there, and as many turns of theirs running in chats of their own as
    they may run at once."""
    # Sending a message cancels the chat's pending "Resume at reset" on the
    # scheduler service, which may still be starting.
    await get_scheduler_client(should_retry=True).health_check_async()
    accounts: list[Account] = []
    try:
        owner = await make_account("queued-owner", "PRO")
        accounts.append(owner)
        member = await make_account("queued-member", "PRO")
        accounts.append(member)
        org_id, team_id = await make_team_org(owner, Plan(tier="BUSINESS"), member)
        chat = await create_chat_session(
            member.user_id, dry_run=False, organization_id=org_id, team_id=team_id
        )
        running = [
            await create_chat_session(member.user_id, dry_run=False)
            for _ in range(get_running_turn_limit())
        ]
        await prisma.chatsession.update_many(
            where={"id": {"in": [r.session_id for r in running]}},
            data={"chatStatus": "running"},
        )
        yield World(
            member=member,
            org_id=org_id,
            team_id=team_id,
            session_id=chat.session_id,
            running_session_ids=[r.session_id for r in running],
        )
    finally:
        await clean_up(accounts)


async def test_a_queued_turn_in_a_team_organization_spends_its_allowance_there(
    world: World,
    client: httpx.AsyncClient,
    published: aio_pika.abc.AbstractQueue,
    real_entitlement: None,
):
    _signed_in(world.member)
    sent = await client.post(
        f"/api/chat/sessions/{world.session_id}/stream",
        headers=world.team_headers(),
        json={"message": "Draft the weekly update", "is_user_message": True},
    )
    assert sent.status_code == 200, sent.text
    assert await _status_of(world.session_id) == "queued"

    # One of the running turns ends, which frees a slot.
    await prisma.chatsession.update(
        where={"id": world.running_session_ids[0]}, data={"chatStatus": "idle"}
    )
    assert await turn_queue.dispatch_next_for_user(world.member.user_id)
    entry = await turn_published_for(published, world.session_id)
    await _run_as_the_executor_does(entry, world)

    in_team = await client.get("/api/chat/usage", headers=world.team_headers())
    in_own = await client.get("/api/chat/usage")
    assert in_team.status_code == 200, in_team.text
    assert in_own.status_code == 200, in_own.text
    assert in_team.json()["daily"]["percent_used"] > 0, in_team.text
    assert in_own.json()["daily"]["percent_used"] == 0, in_own.text


async def _run_as_the_executor_does(entry: CoPilotExecutionEntry, world: World):
    """The turn under the attribution its entry carries, as Otto's executor
    runs it, with the cost its model call reports."""
    session = await get_chat_session(world.session_id, world.member.user_id)
    async with trial_cost_context(entry.user_id, entry.cost_context):
        await persist_and_record_usage(
            session=session,
            user_id=entry.user_id,
            prompt_tokens=1_000,
            completion_tokens=200,
            cost_usd=TURN_COST_USD,
        )


async def _status_of(session_id: str) -> str:
    row = await prisma.chatsession.find_unique_or_raise(where={"id": session_id})
    return row.chatStatus


def _signed_in(account: Account) -> None:
    app.dependency_overrides[get_jwt_payload] = account.payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
