"""After the CLI compacts a member's chat in a team organization, the
first-turn context Otto is handed again is the chat's, as the first turn's
was. End to end from the hook's own call (``context_after_compaction``)
against the test database and the scheduler service:

- the user context names the plan that applies there, the organization's,
  never the member's own;
- the session context lists the follow-up set in the chat.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.features.orgs.team_plan_test_support import (
    Account,
    Plan,
    clean_up,
    make_account,
    make_team_org,
)
from backend.copilot.model import create_chat_session, get_chat_session
from backend.copilot.sdk.first_turn_context import context_after_compaction
from backend.data.understanding import (
    BusinessUnderstandingInput,
    upsert_business_understanding,
)
from backend.util.clients import get_scheduler_client
from backend.util.test import SpinTestServer


class World(BaseModel):
    member: Account
    org_id: str
    team_id: str
    session_id: str


@pytest.fixture(autouse=True)
def payments_on(set_platform_payment):
    set_platform_payment(True)


@pytest_asyncio.fixture
async def world(server: SpinTestServer) -> AsyncIterator[World]:
    """A member on Pro of their own in a team organization on Business, who
    told Otto about their business, with a chat there and a follow-up set in
    it."""
    # The scheduler service may still be starting when the session's first
    # test gets here, and nothing under test retries a call to it.
    await get_scheduler_client(should_retry=True).health_check_async()
    accounts: list[Account] = []
    try:
        owner = await make_account("compaction-owner", "PRO")
        accounts.append(owner)
        member = await make_account("compaction-member", "PRO")
        accounts.append(member)
        org_id, team_id = await make_team_org(owner, Plan(tier="BUSINESS"), member)
        await upsert_business_understanding(
            member.user_id,
            BusinessUnderstandingInput(business_name=f"Bakery {uuid.uuid4().hex[:6]}"),
        )
        chat = await create_chat_session(
            member.user_id, dry_run=False, organization_id=org_id, team_id=team_id
        )
        await get_scheduler_client().add_copilot_turn_schedule(
            user_id=member.user_id,
            message="How did the launch go? Pull the numbers.",
            name="Check the launch numbers",
            session_id=chat.session_id,
            run_at=datetime.now(timezone.utc) + timedelta(days=30),
            user_timezone="UTC",
            organization_id=org_id,
            team_id=team_id,
        )
        yield World(
            member=member, org_id=org_id, team_id=team_id, session_id=chat.session_id
        )
    finally:
        try:
            await _delete_schedules_of(accounts)
        finally:
            await clean_up(accounts)


async def test_the_user_context_after_compaction_names_the_organizations_plan(
    world: World, real_entitlement: None
):
    handed = await _handed_after_compaction(world)

    assert "Plan: BUSINESS" in handed, handed
    assert "Plan: PRO" not in handed, handed


async def test_the_session_context_after_compaction_lists_the_chats_follow_up(
    world: World, real_entitlement: None
):
    handed = await _handed_after_compaction(world)

    assert "pending_followups: 1" in handed, handed
    assert "Check the launch numbers" in handed, handed


async def _handed_after_compaction(world: World) -> str:
    """What the hook hands Otto right after the CLI compacts the chat."""
    session = await get_chat_session(world.session_id, world.member.user_id)
    assert session is not None
    parts = await context_after_compaction(
        session,
        world.member.user_id,
        env_ctx="",
        hidden_tools=(),
        log_prefix="[compaction e2e]",
    )
    return "\n".join(parts)


async def _delete_schedules_of(accounts: list[Account]) -> None:
    scheduler = get_scheduler_client()
    for account in accounts:
        for job in await scheduler.get_execution_schedules(
            user_id=account.user_id, include_paused=True
        ):
            await scheduler.delete_schedule(job.id, user_id=account.user_id)
