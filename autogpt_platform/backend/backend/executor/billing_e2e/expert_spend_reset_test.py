"""An owner's Reset and Resume start an expert's counts over, and the expert's
chat and Team page agree with what they did.

A daily or 5-hour limit that is used up stops the expert's new runs, and the
expert says so in its chat once for each window, however many runs the limit
refuses. When the owner resets the limit and the expert uses it up again in the
same window, the expert says so again.

Resume starts every one of the expert's counts over, the week's and its daily
and 5-hour limits', before it lifts the pause: an expert resumed with a limit
still used up would stop the runs the owner was just told can start. Each count
is tried even when another can't be started over; then Resume says to try
again and leaves the expert paused, and trying again resumes it.

The counters are the test stack's Redis, written as metering writes them, and
the owner acts through the routes the Team page calls. Where Redis fails, it is
the Redis client's own call that fails.
"""

from collections.abc import AsyncIterator

import fastapi
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth import RequestContext
from redis.exceptions import ConnectionError as RedisConnectionError

from backend.api.features.experts import routes as expert_routes
from backend.api.features.experts.models import ExpertBudgetReset
from backend.api.features.orgs.db import get_user_default_team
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
    _team_card,
    _user_with_credits,
)

# $3.00, whichever limit it is.
LIMIT = 300
# What the expert's chat says when its daily limit stops a run on the
# Wednesday afternoon every counter here is keyed to.
DAILY_LIMIT_REACHED = (
    "I've reached my daily credit limit (300 of 300 credits), so new chat turns "
    "and runs are skipped until it resets at 00:00 UTC. You can also reset it on "
    "my page, which you can open from the Team page. Resetting the weekly budget "
    "does not clear this limit."
)
DAILY_LIMIT_REFUSED = (
    r"daily credit limit \(300/300\); new chat turns and runs can start again "
    r"when it resets"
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
        expert_id,
        ExpertBudgetReset(window="day"),
        user_id=user_id,
        ctx=await _in_their_organization(user_id),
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


@pytest.mark.asyncio(loop_scope="session")
async def test_resume_keeps_the_expert_paused_until_every_count_starts_over(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, experts: list[str]
):
    """The expert's spend uses up its weekly budget and its daily and 5-hour
    limits, so the weekly budget pauses it. The owner resumes it while Redis
    fails to start the day's count over. Resume says to try again; the week's
    and the 5-hour counts start over all the same, and the expert stays
    paused with its daily limit still used up. Trying again resumes it with
    every count at zero, and its next run starts."""
    user_id = await _user_with_credits()
    expert_id = await _expert_of(
        user_id,
        experts,
        weekly_budget=LIMIT,
        daily_budget=LIMIT,
        five_hour_budget=LIMIT,
    )
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=_text_nodes(1)), user_id
    )
    await expert_spend.add_weekly_spend(expert_id, LIMIT)
    with pytest.raises(ExpertRunPausedError, match="weekly credit budget"):
        await _start_expert_run(graph, user_id, expert_id, monkeypatch)
    await _redis_fails_to_reset_once(
        monkeypatch, expert_spend.spend_key(expert_id, "day")
    )

    with pytest.raises(fastapi.HTTPException) as refused:
        await expert_routes.resume_expert_schedules(
            expert_id, user_id=user_id, ctx=await _in_their_organization(user_id)
        )

    assert refused.value.status_code == 503
    card = await _team_card(user_id, expert_id)
    assert card.schedules_paused_at is not None
    assert (card.weekly_spend, card.daily_spend, card.five_hour_spend) == (
        0,
        LIMIT,
        0,
    )
    assert await _open_pauses(expert_id) == 1
    with pytest.raises(ExpertRunPausedError, match="paused"):
        await _start_expert_run(graph, user_id, expert_id, monkeypatch)

    resumed = await expert_routes.resume_expert_schedules(
        expert_id, user_id=user_id, ctx=await _in_their_organization(user_id)
    )

    assert resumed.schedules_paused_at is None
    assert (resumed.weekly_spend, resumed.daily_spend, resumed.five_hour_spend) == (
        0,
        0,
        0,
    )
    assert await _open_pauses(expert_id) == 0
    await _start_expert_run(graph, user_id, expert_id, monkeypatch)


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


async def _open_pauses(expert_id: str) -> int:
    return await prisma.models.ExpertPauseEvent.prisma().count(
        where={"expertId": expert_id, "clearedAt": None}
    )


async def _redis_fails_to_reset_once(
    monkeypatch: pytest.MonkeyPatch, counter: str
) -> None:
    """The next time a reset of *counter* reaches Redis, the call fails as a
    dropped connection does; everything else goes through."""
    redis = await get_redis_async()
    send = redis.eval
    failed: list[str] = []

    async def eval_(script: str, numkeys: int, *keys_and_args: str):
        if not failed and "DEL" in script and keys_and_args[0] == counter:
            failed.append(counter)
            raise RedisConnectionError("Connection reset by peer")
        return await send(script, numkeys, *keys_and_args)

    monkeypatch.setattr(redis, "eval", eval_)


async def _in_their_organization(user_id: str) -> RequestContext:
    """The request context of the owner's personal organization, where their
    expert works, as the experts router gives its routes."""
    organization_id, team_id = await get_user_default_team(user_id)
    assert organization_id is not None
    return RequestContext(
        user_id=user_id,
        org_id=organization_id,
        team_id=team_id,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
        org_is_personal=True,
        team_is_default=True,
    )
