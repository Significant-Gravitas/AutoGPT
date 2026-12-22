"""A member of a team organization on a plan uses Otto there by the
organization's plan alone, end to end: the real app, the member's chat in the
organization, its spend counters in Redis, and the journeys' fake PostHog the
app reports to, with payments on.

Their own plan doesn't come into it: not its tier, and not its activation,
which may still be processing (a paid plan whose ``PaidUsageActivation`` has no
``readyAt``), which keeps their personal counters from being read. In the team
organization:

- the usage display shows the organization's plan;
- once their allowance there is used up, sending is refused for the limit
  (429, never "can't be checked", 503), and the refusal reported to analytics
  names the organization's plan;
- so is a call the MCP server checks before a tool that spends what a turn
  does (``check_spend_allowance``; no such tool is offered to clients yet).
"""

import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from backend.api.external.v2.mcp_calls import check_spend_allowance
from backend.api.features.orgs.team_plan_test_support import (
    Account,
    Plan,
    clean_up,
    make_account,
    make_team_org,
)
from backend.api.features.user.posthog_e2e_test_support import (
    fake_posthog_running,
    received,
    send_analytics_to,
)
from backend.api.rest_api import app
from backend.copilot.config import ChatConfig
from backend.copilot.model import create_chat_session
from backend.copilot.token_tracking import persist_and_record_usage
from backend.data.db import prisma
from backend.data.entitlement_limits import get_global_rate_limits
from backend.data.subscription_trial_integration_fixtures import pin_usage_clock

# The member's own plan, in each way it could get in the way.
OWN_PLANS = ["Pro, still activating", "Pro"]


class World(BaseModel):
    member: Account
    org_id: str
    team_id: str
    session_id: str

    def headers(self) -> dict[str, str]:
        return {"X-Org-Id": self.org_id, "X-Team-Id": self.team_id}


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, set_platform_payment):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    set_platform_payment(True)
    pin_usage_clock(monkeypatch)


@pytest.fixture
def fake_posthog(tmp_path: Path) -> Iterator[str]:
    """The journeys stack's fake PostHog, at the URL this yields."""
    with fake_posthog_running(tmp_path) as url:
        yield url


@pytest_asyncio.fixture
async def client(
    fake_posthog: str, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[httpx.AsyncClient]:
    """The real app, its PostHog client sending each event to the fake as it
    is captured."""
    send_analytics_to(fake_posthog, monkeypatch)
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest_asyncio.fixture(params=OWN_PLANS)
async def world(request: pytest.FixtureRequest) -> AsyncIterator[World]:
    """A member on Pro of their own, its activation still processing or not, in
    a team organization on Business, with a chat there."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    accounts: list[Account] = []
    try:
        owner = await make_account("allowance-owner", "PRO")
        accounts.append(owner)
        member = await make_account("allowance-member", "PRO")
        accounts.append(member)
        if request.param == "Pro, still activating":
            await prisma.paidusageactivation.create(
                data={
                    "userId": member.user_id,
                    "stripeSubscriptionId": f"sub_{uuid.uuid4().hex}",
                    "stripeInvoiceId": f"in_{uuid.uuid4().hex}",
                }
            )
        org_id, team_id = await make_team_org(owner, Plan(tier="BUSINESS"), member)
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


async def test_the_usage_display_shows_the_organizations_plan(
    world: World, client: httpx.AsyncClient, real_entitlement: None
):
    _signed_in(world.member)

    shown = await client.get("/api/chat/usage", headers=world.headers())

    assert shown.status_code == 200, shown.text
    assert shown.json()["tier"] == "BUSINESS", shown.text


async def test_a_used_up_allowance_is_refused_for_the_limit_with_the_organizations_plan(
    world: World, client: httpx.AsyncClient, fake_posthog: str, real_entitlement: None
):
    await _allowance_used_up(world)
    _signed_in(world.member)

    sent = await client.post(
        f"/api/chat/sessions/{world.session_id}/stream",
        headers=world.headers(),
        json={"message": "Draft the weekly update", "is_user_message": True},
    )

    assert sent.status_code == 429, sent.text
    blocked = [
        event["properties"]
        for event in received(fake_posthog, world.member.user_id)
        if event["event"] == "chat_blocked"
    ]
    assert [(b["limit"], b["tier"]) for b in blocked] == [("daily", "BUSINESS")]


async def test_an_mcp_spend_check_at_a_used_up_allowance_names_the_organizations_plan(
    world: World, client: httpx.AsyncClient, fake_posthog: str, real_entitlement: None
):
    await _allowance_used_up(world)

    with pytest.raises(ToolError, match="daily"):
        await check_spend_allowance(world.member.user_id, world.org_id)

    blocked = [
        event["properties"]
        for event in received(fake_posthog, world.member.user_id)
        if event["event"] == "chat_blocked"
    ]
    assert [(b["limit"], b["tier"]) for b in blocked] == [("daily", "BUSINESS")]


async def _allowance_used_up(world: World) -> None:
    """Their spend in the organization, as Otto's turns there record it, up to
    the daily limit its plan gives them."""
    config = ChatConfig()
    daily, _, _ = await get_global_rate_limits(
        world.member.user_id,
        config.daily_cost_limit_microdollars,
        config.weekly_cost_limit_microdollars,
        world.org_id,
    )
    assert daily > 0, daily
    await persist_and_record_usage(
        session=None,
        user_id=world.member.user_id,
        prompt_tokens=1,
        completion_tokens=1,
        cost_usd=daily / 1_000_000,
        org_id=world.org_id,
    )


def _signed_in(account: Account) -> None:
    app.dependency_overrides[get_jwt_payload] = account.payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
