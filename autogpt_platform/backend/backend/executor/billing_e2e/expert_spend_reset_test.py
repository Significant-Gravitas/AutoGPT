"""An owner's Reset starts an expert's limit over, and the expert's chat says
so again when the limit is used up again.

A daily or 5-hour limit that is used up stops the expert's new runs, and the
expert says so in its chat once for each window, however many runs the limit
refuses. When the owner resets the limit and the expert uses it up again in the
same window, the expert says so again.

The counters are the test stack's Redis, written as metering writes them, and
the owner acts through the routes the Team page calls.
"""

from collections.abc import AsyncIterator

import prisma.models
import pytest
import pytest_asyncio

from backend.api.features.experts import routes as expert_routes
from backend.api.features.experts.models import ExpertBudgetReset
from backend.api.model import CreateGraph
from backend.data import expert_spend
from backend.data.redis_client import get_redis_async
from backend.util.exceptions import ExpertRunPausedError
from backend.util.test import SpinTestServer

from .chat_block_billing_test import _text_nodes
from .expert_spend_test import (
    _AtSpendNow,
    _expert_of,
    _start_expert_run,
    _user_with_credits,
)

# $3.00, whichever limit it is.
LIMIT = 300
# What the expert's chat says when its daily limit stops a run on the
# Wednesday afternoon every counter here is keyed to.
DAILY_LIMIT_REACHED = (
    "I've reached my daily credit limit (300 of 300 credits), so new runs are "
    "skipped until it resets at 00:00 UTC. You can also reset it from the "
    "Team page."
)
DAILY_LIMIT_REFUSED = (
    r"daily credit limit \(300/300\); new runs can start again when it resets"
)


@pytest.fixture(autouse=True)
def spend_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every spend counter is keyed to one Wednesday afternoon, so no test
    crosses into another window."""
    monkeypatch.setattr(expert_spend, "datetime", _AtSpendNow)


@pytest_asyncio.fixture(loop_scope="session")
async def experts() -> AsyncIterator[list[str]]:
    """The experts a test makes. They go when it ends, with their counters."""
    made: list[str] = []
    yield made
    await prisma.models.Expert.prisma().delete_many(where={"id": {"in": made}})
    redis = await get_redis_async()
    for expert_id in made:
        async for key in redis.scan_iter(match=f"*{expert_id}*"):
            await redis.delete(key)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_limit_reset_and_used_up_again_in_its_window_is_said_again(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, experts: list[str]
):
    """The expert's daily limit is used up. Its runs are refused, and its chat
    says so once, however many are refused. The owner resets the limit, the
    expert runs again and uses the limit up again the same day: its next runs
    are refused, and its chat says so a second time."""
    user_id = await _user_with_credits()
    expert_id = await _expert_of(user_id, experts, weekly_budget=0, daily_budget=LIMIT)
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=_text_nodes(1)), user_id
    )

    await expert_spend.add_weekly_spend(expert_id, LIMIT)
    for _ in range(2):
        with pytest.raises(ExpertRunPausedError, match=DAILY_LIMIT_REFUSED):
            await _start_expert_run(graph, user_id, expert_id, monkeypatch)

    assert await _daily_limit_messages(user_id, expert_id) == [DAILY_LIMIT_REACHED]

    await expert_routes.reset_expert_budget_window(
        expert_id, ExpertBudgetReset(window="day"), user_id=user_id
    )
    await _start_expert_run(graph, user_id, expert_id, monkeypatch)
    await expert_spend.add_weekly_spend(expert_id, LIMIT)
    for _ in range(2):
        with pytest.raises(ExpertRunPausedError, match=DAILY_LIMIT_REFUSED):
            await _start_expert_run(graph, user_id, expert_id, monkeypatch)

    assert await _daily_limit_messages(user_id, expert_id) == [
        DAILY_LIMIT_REACHED,
        DAILY_LIMIT_REACHED,
    ]


async def _daily_limit_messages(user_id: str, expert_id: str) -> list[str]:
    """What the expert has said in its chats about its daily limit, oldest
    first."""
    rows = await prisma.models.ChatMessage.prisma().find_many(
        where={
            "Session": {"is": {"userId": user_id, "expertId": expert_id}},
            "content": {"contains": "daily credit limit"},
        },
        order={"sequence": "asc"},
    )
    return [row.content or "" for row in rows]
