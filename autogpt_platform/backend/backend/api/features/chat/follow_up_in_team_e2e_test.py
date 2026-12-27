"""A follow-up Otto set in a member's chat in a team organization is admitted,
when it falls due, by that organization: the one its turn runs and spends in.
End to end: the scheduler's own job (``_execute_copilot_turn``, as APScheduler
runs it) against the test database, Redis, RabbitMQ and the scheduler
service, with payments on.

With the member's allowance in the organization used up for the day, the
follow-up doesn't start, though their own allowance is untouched: it waits for
the organization's daily window to reset.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone

import aio_pika
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import BaseModel

from backend.api.features.chat.published_turns_test_support import (
    published_turns,
    turns_published,
)
from backend.api.features.orgs.team_plan_test_support import (
    Account,
    Plan,
    clean_up,
    make_account,
    make_team_org,
)
from backend.api.rest_api import app
from backend.copilot.config import ChatConfig
from backend.copilot.model import create_chat_session
from backend.copilot.token_tracking import persist_and_record_usage
from backend.data.entitlement_limits import get_global_rate_limits
from backend.data.subscription_trial_integration_fixtures import pin_usage_clock
from backend.executor import scheduler
from backend.executor.scheduler_models import CopilotTurnJobArgs, CopilotTurnJobInfo
from backend.util.clients import get_scheduler_client
from backend.util.test import SpinTestServer

# Far longer than the job takes; only one stuck on a service would wait this
# long.
JOB_DEADLINE_S = 120


class World(BaseModel):
    member: Account
    org_id: str
    team_id: str
    session_id: str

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
    """A member on Pro of their own, their allowance untouched, in a team
    organization on Business where they have used up today's, with a chat
    there."""
    # The scheduler service may still be starting when the session's first
    # test gets here, and nothing under test retries a call to it.
    await get_scheduler_client(should_retry=True).health_check_async()
    accounts: list[Account] = []
    try:
        owner = await make_account("follow-up-owner", "PRO")
        accounts.append(owner)
        member = await make_account("follow-up-member", "PRO")
        accounts.append(member)
        org_id, team_id = await make_team_org(owner, Plan(tier="BUSINESS"), member)
        chat = await create_chat_session(
            member.user_id, dry_run=False, organization_id=org_id, team_id=team_id
        )
        await _allowance_used_up(member, org_id)
        yield World(
            member=member, org_id=org_id, team_id=team_id, session_id=chat.session_id
        )
    finally:
        try:
            await _delete_schedules_of(accounts)
        finally:
            await clean_up(accounts)


async def test_a_follow_up_waits_for_the_organizations_window_to_reset(
    world: World,
    client: httpx.AsyncClient,
    published: aio_pika.abc.AbstractQueue,
    real_entitlement: None,
):
    # As Otto's follow-up tool sets it in the chat, due now.
    job = CopilotTurnJobArgs(
        schedule_id=str(uuid.uuid4()),
        user_id=world.member.user_id,
        session_id=world.session_id,
        message="How did the launch go? Pull the numbers.",
        run_at=datetime.now(timezone.utc),
        user_timezone="UTC",
        organization_id=world.org_id,
        team_id=world.team_id,
        created_at=datetime.now(timezone.utc) - timedelta(hours=1),
    )

    async with asyncio.timeout(JOB_DEADLINE_S):
        await scheduler._execute_copilot_turn(**job.model_dump(mode="json"))

    started = [
        e for e in await turns_published(published) if e.session_id == job.session_id
    ]
    assert started == []
    _signed_in(world.member)
    usage = await client.get("/api/chat/usage", headers=world.team_headers())
    assert usage.status_code == 200, usage.text
    resets_at = datetime.fromisoformat(usage.json()["daily"]["resets_at"])
    later = await _follow_ups_in(world)
    assert len(later) == 1, later
    assert datetime.fromisoformat(later[0].next_run_time) >= resets_at, later


async def _allowance_used_up(member: Account, org_id: str) -> None:
    """Their spend in the organization today, as Otto's turns there record
    it, up to the daily limit its plan gives them."""
    config = ChatConfig()
    daily, _, _ = await get_global_rate_limits(
        member.user_id,
        config.daily_cost_limit_microdollars,
        config.weekly_cost_limit_microdollars,
        org_id,
    )
    assert daily > 0, daily
    await persist_and_record_usage(
        session=None,
        user_id=member.user_id,
        prompt_tokens=1,
        completion_tokens=1,
        cost_usd=daily / 1_000_000,
        org_id=org_id,
    )


async def _follow_ups_in(world: World) -> list[CopilotTurnJobInfo]:
    jobs = await get_scheduler_client().get_execution_schedules(
        user_id=world.member.user_id,
        session_id=world.session_id,
        kind="copilot_turn",
    )
    return [job for job in jobs if isinstance(job, CopilotTurnJobInfo)]


async def _delete_schedules_of(accounts: list[Account]) -> None:
    jobs = get_scheduler_client()
    for account in accounts:
        for job in await jobs.get_execution_schedules(
            user_id=account.user_id, include_paused=True
        ):
            await jobs.delete_schedule(job.id, user_id=account.user_id)


def _signed_in(account: Account) -> None:
    app.dependency_overrides[get_jwt_payload] = account.payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
