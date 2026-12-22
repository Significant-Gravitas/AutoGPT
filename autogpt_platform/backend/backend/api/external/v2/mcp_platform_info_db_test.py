"""``get_platform_info`` tells each caller the plan that applies where it asks,
end to end: an MCP client over HTTP through the MCP mount with a real key, and
Otto's call of the same tool in a real chat, for an account and its
organizations in Postgres, with payments on.

An MCP client's model answers to its own instructions, so it gets the facts
alone; Otto gets them followed by its guidance. In a team organization the
organization's plan applies, and one with no plan reads as having none, never as
a plan of that name.
"""

import json
from collections.abc import AsyncIterator

import httpx2
import pytest
import pytest_asyncio
from mcp.client import Client
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel

from backend.api.external.v2.mcp_server import MCPMount
from backend.api.features.orgs.team_plan_test_support import (
    Account,
    Plan,
    clean_up,
    make_account,
    make_team_org,
)
from backend.copilot.model import create_chat_session
from backend.copilot.tools import TOOL_REGISTRY
from backend.data.db import prisma

from .key_scope_test_support import make_key

# What only Otto is told about talking about the platform.
GUIDANCE = ("OpenRouter", "Claude SDK", "only mention", "Never direct")
# What each caller is told first, wherever it asks: the plan that applies.
FACTS = {
    "personal org": "You are on the Pro plan.",
    "team org with a plan": (
        "This chat is in a team organization on the Business plan."
    ),
    "team org without a plan": (
        "This chat is in a team organization with no active plan."
    ),
}


class World(BaseModel):
    account: Account
    orgs: dict[str, str]
    teams: dict[str, str | None]


@pytest_asyncio.fixture
async def world() -> AsyncIterator[World]:
    """An account on Pro, in its personal organization and as the owner of a
    team organization on Business and of one with no plan."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    accounts: list[Account] = []
    try:
        account = await make_account("platform-info", "PRO")
        accounts.append(account)
        planned, planned_team = await make_team_org(account, Plan(tier="BUSINESS"))
        unplanned, unplanned_team = await make_team_org(account, None)
        yield World(
            account=account,
            orgs={
                "personal org": account.personal_org_id,
                "team org with a plan": planned,
                "team org without a plan": unplanned,
            },
            teams={
                "personal org": None,
                "team org with a plan": planned_team,
                "team org without a plan": unplanned_team,
            },
        )
    finally:
        try:
            await clean_up(accounts)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest.mark.parametrize("where", list(FACTS))
async def test_an_mcp_client_never_gets_ottos_guidance(
    world: World, real_entitlement: None, set_platform_payment, where: str
):
    """In every organization its key acts in, over HTTP. Where the
    organization has no plan, MCP asks for one before any tool runs."""
    set_platform_payment(True)
    key = await make_key(world.account.user_id, world.orgs[where], world.teams[where])
    mount = MCPMount()

    async with (
        mount.running(),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=mount),
            headers={"Authorization": f"Bearer {key}"},
        ) as http,
        Client(
            streamable_http_client("https://mcp.agpt.co/", http_client=http)
        ) as client,
    ):
        reply = await client.call_tool("get_platform_info", {"topic": "subscription"})

    text = "\n".join(block.text for block in reply.content)
    for phrase in GUIDANCE:
        assert (
            phrase.lower() not in text.lower()
        ), f"An MCP client's model gets the facts alone, never Otto's guidance: {text}"
    if where == "team org without a plan":
        assert reply.is_error, text
        assert "needs an active plan" in text, text
        return
    assert not reply.is_error, text
    assert json.loads(text)["message"].startswith(FACTS[where]), text


@pytest.mark.parametrize("where", list(FACTS))
async def test_otto_is_told_the_plan_that_applies_and_its_guidance(
    world: World, real_entitlement: None, set_platform_payment, where: str
):
    """A team organization's plan, or that it has none: a chat on the person's
    own AI connection runs there without one."""
    set_platform_payment(True)
    chat = await create_chat_session(
        world.account.user_id,
        dry_run=False,
        organization_id=world.orgs[where],
        team_id=world.teams[where],
        llm_auth_provider="platform" if where != "team org without a plan" else "codex",
    )

    answer = await TOOL_REGISTRY["get_platform_info"].execute(
        world.account.user_id, chat, "call-1", topic="subscription"
    )

    output = (
        answer.output if isinstance(answer.output, dict) else json.loads(answer.output)
    )
    message = output["message"]
    assert message.startswith(FACTS[where]), message
    assert "No active subscription plan" not in message, message
    for phrase in GUIDANCE:
        assert phrase.lower() in message.lower(), message
