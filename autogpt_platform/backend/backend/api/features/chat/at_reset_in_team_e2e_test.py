"""A "Resume at reset" a member set on their chat in a team organization goes
by the organization's plan when it fires, end to end: the scheduler's own job
(``_execute_copilot_turn``, as APScheduler runs it) against the test database
and Redis, reporting to the journeys' fake PostHog, with payments on.

When the organization has no plan, its windows allow the member nothing and
never refill, so the turn is dropped. The refusal reported to analytics is the
organization's: its weekly window of nothing, under the tier it gives (none).
The member's own plan, here a trial of their own, doesn't come into it.
"""

import asyncio
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.features.orgs.team_plan_test_support import (
    Account,
    clean_up,
    make_account,
    make_team_org,
)
from backend.api.features.user.posthog_e2e_test_support import (
    fake_posthog_running,
    received,
    send_analytics_to,
)
from backend.copilot.at_reset import at_reset_schedule_id
from backend.copilot.model import create_chat_session
from backend.data.db import prisma
from backend.executor import scheduler
from backend.executor.scheduler_models import CopilotTurnJobArgs

# Far longer than the job takes; only a turn wrongly put back on the
# scheduler, which no test runs, would wait this long.
JOB_DEADLINE_S = 120


class World(BaseModel):
    member: Account
    org_id: str
    team_id: str
    session_id: str


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, set_platform_payment):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    set_platform_payment(True)


@pytest.fixture
def fake_posthog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The journeys stack's fake PostHog, which the app's PostHog client sends
    each event to as it is captured."""
    with fake_posthog_running(tmp_path) as url:
        send_analytics_to(url, monkeypatch)
        yield url


@pytest_asyncio.fixture
async def world() -> AsyncIterator[World]:
    """A member on a trial of their own in a team organization with no plan,
    with a chat there on the platform's AI."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    accounts: list[Account] = []
    try:
        owner = await make_account("at-reset-owner", "PRO")
        accounts.append(owner)
        member = await make_account("at-reset-member", "TRIAL")
        accounts.append(member)
        org_id, team_id = await make_team_org(owner, None, member)
        chat = await create_chat_session(
            member.user_id, dry_run=False, organization_id=org_id, team_id=team_id
        )
        yield World(
            member=member, org_id=org_id, team_id=team_id, session_id=chat.session_id
        )
    finally:
        try:
            await clean_up(accounts)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


async def test_a_resume_at_reset_with_no_plan_is_dropped_as_the_organizations_window(
    world: World, fake_posthog: str, real_entitlement: None
):
    # As the chat's at-reset route sets it, an hour before it falls due.
    job = CopilotTurnJobArgs(
        schedule_id=at_reset_schedule_id("resume", world.session_id),
        user_id=world.member.user_id,
        session_id=world.session_id,
        message="Resume the paused task",
        run_at=datetime.now(timezone.utc),
        user_timezone="UTC",
        organization_id=world.org_id,
        team_id=world.team_id,
        purpose="resume",
        created_at=datetime.now(timezone.utc) - timedelta(hours=1),
    )

    async with asyncio.timeout(JOB_DEADLINE_S):
        await scheduler._execute_copilot_turn(**job.model_dump(mode="json"))

    blocked = [
        event["properties"]
        for event in received(fake_posthog, world.member.user_id)
        if event["event"] == "chat_blocked"
    ]
    assert [(b["limit"], b["tier"], b["outcome"], b["surface"]) for b in blocked] == [
        ("weekly", "NO_TIER", "refused", "schedule")
    ]
