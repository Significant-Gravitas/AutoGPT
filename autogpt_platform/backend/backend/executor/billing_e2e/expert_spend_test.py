"""Everything an expert's work costs shows on the Team page and counts against
the expert's weekly budget, and against its daily and 5-hour limits when the
owner sets them.

A chat with an expert is the expert's work, as are the workflows it runs, so
both are its spend: the figure the Team page shows for it this week, and the
one its weekly budget is checked against before each run it starts. A daily
or 5-hour limit that is used up stops the expert's next run without pausing
its schedules, until the owner resets it or its window ends.

The chat goes the way a user's does on the baseline engine: three turns, one
of them a tool round, against a fake model provider on localhost that keeps
its own invoice (``backend.copilot.billing_e2e``). The workflow is saved and
started through the handlers the API uses and runs on an executor pod with
credits on, as in ``chat_block_billing_test``. The spend counters are the test
stack's Redis, and nothing that writes or reads them is replaced. The tests
read only what the user sees: the Team page's weekly spend and pause, what the
wallet paid, and whether the expert's next run starts.

Part of a credit counts as a whole one, as billing charges it, so the Team page
shows what was billed rounded up to whole credits (100 credits = $1).
"""

import math
import textwrap
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone

import prisma.models
import pytest
import pytest_asyncio

from backend.api.features.experts import routes as expert_routes
from backend.api.features.experts.models import Expert, ExpertBudgetReset
from backend.api.model import CreateGraph
from backend.copilot.baseline import service as baseline_service
from backend.copilot.billing_e2e.baseline_turns import BaselineTurns
from backend.copilot.billing_e2e.ledger import PlatformLedger
from backend.copilot.billing_e2e.provider import FakeProvider
from backend.copilot.billing_e2e.replies import TOOL_MARKER
from backend.copilot.billing_e2e.scenarios import SCENARIOS, Scenario
from backend.copilot.config import ChatConfig
from backend.copilot.model import ChatMessage, ChatSession
from backend.data import expert_spend
from backend.data import graph as graph_model
from backend.data.credit import UserCredit
from backend.data.redis_client import get_redis_async
from backend.executor import utils as executor_utils
from backend.util.exceptions import ExpertRunPausedError
from backend.util.test import SpinTestServer

from .chat_block_billing_test import (
    CREDITS_PER_RUN,
    EXECUTOR_POD,
    FakeOpenRouter,
    _bill_credits_on_the_platform_key,
    _new_user,
    _run_on_an_executor_pod,
    _text_nodes,
)

# One answer, a tool round of two model calls, one answer.
PROMPTS = ("Say hello.", f"Look something up for me. {TOOL_MARKER}", "Thanks!")
MODEL_CALLS = 4
# $0.05 a week: less than the three turns cost, so the chat alone uses it up.
WEEKLY_BUDGET = 5
# A Wednesday afternoon. Every spend counter the tests write and read, here and
# on the executor pod, is keyed to this week and day, so a run that crosses
# Monday 00:00 UTC can't split the expert's spend across two weeks.
SPEND_NOW = datetime(2026, 9, 9, 15, 30, tzinfo=timezone.utc)
# The executor pod pins the same clock before it runs anything.
EXECUTOR_POD_AT_SPEND_NOW = (
    textwrap.dedent(
        f"""
        from datetime import datetime

        from backend.data import expert_spend

        class _AtSpendNow(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.fromisoformat("{SPEND_NOW.isoformat()}")

        expert_spend.datetime = _AtSpendNow
        """
    )
    + EXECUTOR_POD
)


class _AtSpendNow(datetime):
    @classmethod
    def now(cls, tz=None):
        return SPEND_NOW


@pytest.fixture(autouse=True)
def spend_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(expert_spend, "datetime", _AtSpendNow)


@pytest_asyncio.fixture(loop_scope="session")
async def experts() -> AsyncIterator[list[str]]:
    """The experts a test makes. They go when it ends, with their counters."""
    made: list[str] = []
    yield made
    await prisma.models.Expert.prisma().delete_many(where={"id": {"in": made}})
    redis = await get_redis_async()
    for expert_id in made:
        # Every window's counter, at every time a test set, and its reset time.
        async for key in redis.scan_iter(match=f"*{expert_id}*"):
            await redis.delete(key)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_experts_chat_shows_on_the_team_page_and_counts_against_its_budget(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, experts: list[str]
):
    _bill_credits_on_the_platform_key(monkeypatch)
    user_id = await _user_with_credits()
    expert_id = await _expert_of(user_id, experts, weekly_budget=WEEKLY_BUDGET)
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=_text_nodes(1)), user_id
    )

    # Nothing spent yet, so a run the expert starts goes ahead.
    assert (await _team_card(user_id, expert_id)).weekly_spend == 0
    await _start_expert_run(graph, user_id, expert_id, monkeypatch)

    async with FakeProvider() as provider:
        await _chat_with_the_expert(user_id, expert_id, provider)
    billed = _billed_credits(provider)
    assert billed > WEEKLY_BUDGET

    # The Team page shows what the chat was billed, and that is over the
    # budget: the expert's next run is refused and its schedules pause.
    assert (await _team_card(user_id, expert_id)).weekly_spend == math.ceil(billed)
    with pytest.raises(ExpertRunPausedError, match="weekly credit budget"):
        await _start_expert_run(graph, user_id, expert_id, monkeypatch)
    assert (await _team_card(user_id, expert_id)).schedules_paused_at is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_an_experts_chat_and_workflow_spend_add_up_on_the_team_page(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, experts: list[str]
):
    """The chat leaves a fraction of a credit on the counter, then the
    workflow adds whole credits from the executor. Redis refuses INCRBY on a
    counter that holds a fraction, so a workflow charge after a chat was
    dropped before the counters moved to INCRBYFLOAT."""
    _bill_credits_on_the_platform_key(monkeypatch)
    wallet = UserCredit()
    user_id = await _user_with_credits()
    # 0 turns the budget off, so the workflow starts whatever the chat cost.
    expert_id = await _expert_of(user_id, experts, weekly_budget=0)
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=_text_nodes(1)), user_id
    )

    async with FakeProvider() as provider:
        await _chat_with_the_expert(user_id, expert_id, provider)
    chat = _billed_credits(provider)
    assert chat != math.ceil(chat)

    balance_before = await wallet.get_credits(user_id)
    async with FakeOpenRouter() as openrouter:
        run_entry = await _start_expert_run(graph, user_id, expert_id, monkeypatch)
        await _run_on_an_executor_pod(
            run_entry, openrouter.url, EXECUTOR_POD_AT_SPEND_NOW
        )
    paid = balance_before - await wallet.get_credits(user_id)

    assert openrouter.calls == 1
    assert paid == CREDITS_PER_RUN
    card = await _team_card(user_id, expert_id)
    assert card.weekly_spend == math.ceil(chat + paid)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_spent_daily_limit_stops_the_experts_runs_until_the_owner_resets_it(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, experts: list[str]
):
    """One workflow run uses the expert's whole daily limit. Its next run is
    refused, naming the limit, and its schedules stay on; the Team page shows
    the day's spend and when it resets. The owner's Reset starts the day's
    count over and the expert runs again, while the week keeps what it was
    billed."""
    _bill_credits_on_the_platform_key(monkeypatch)
    user_id = await _user_with_credits()
    expert_id = await _expert_of(
        user_id, experts, weekly_budget=0, daily_budget=CREDITS_PER_RUN
    )
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=_text_nodes(1)), user_id
    )

    async with FakeOpenRouter() as openrouter:
        run_entry = await _start_expert_run(graph, user_id, expert_id, monkeypatch)
        await _run_on_an_executor_pod(
            run_entry, openrouter.url, EXECUTOR_POD_AT_SPEND_NOW
        )

    card = await _team_card(user_id, expert_id)
    assert (card.daily_spend, card.daily_budget) == (CREDITS_PER_RUN, CREDITS_PER_RUN)
    assert card.daily_resets_at == datetime(2026, 9, 10, tzinfo=timezone.utc)
    with pytest.raises(ExpertRunPausedError, match="daily credit limit"):
        await _start_expert_run(graph, user_id, expert_id, monkeypatch)
    assert (await _team_card(user_id, expert_id)).schedules_paused_at is None

    await expert_routes.reset_expert_budget_window(
        expert_id, ExpertBudgetReset(window="day"), user_id=user_id
    )

    card = await _team_card(user_id, expert_id)
    assert (card.daily_spend, card.weekly_spend) == (0, CREDITS_PER_RUN)
    await _start_expert_run(graph, user_id, expert_id, monkeypatch)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_spent_five_hour_limit_lifts_when_the_next_window_starts(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, experts: list[str]
):
    """One workflow run uses the expert's whole 5-hour limit, so its next run
    is refused until the window ends, at the time the Team page shows. Five
    hours later a new window has started from zero and the expert runs
    again; the day still counts the first run."""
    _bill_credits_on_the_platform_key(monkeypatch)
    user_id = await _user_with_credits()
    expert_id = await _expert_of(
        user_id, experts, weekly_budget=0, five_hour_budget=CREDITS_PER_RUN
    )
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=_text_nodes(1)), user_id
    )

    async with FakeOpenRouter() as openrouter:
        run_entry = await _start_expert_run(graph, user_id, expert_id, monkeypatch)
        await _run_on_an_executor_pod(
            run_entry, openrouter.url, EXECUTOR_POD_AT_SPEND_NOW
        )

    card = await _team_card(user_id, expert_id)
    assert card.five_hour_spend == CREDITS_PER_RUN
    window_ends = card.five_hour_resets_at
    assert window_ends == datetime(2026, 9, 9, 20, tzinfo=timezone.utc)
    with pytest.raises(ExpertRunPausedError, match="5-hour credit limit"):
        await _start_expert_run(graph, user_id, expert_id, monkeypatch)

    later = SPEND_NOW + timedelta(hours=5)

    class _FiveHoursLater(datetime):
        @classmethod
        def now(cls, tz=None):
            return later

    monkeypatch.setattr(expert_spend, "datetime", _FiveHoursLater)

    card = await _team_card(user_id, expert_id)
    assert (card.five_hour_spend, card.daily_spend) == (0, CREDITS_PER_RUN)
    assert card.five_hour_resets_at == window_ends + timedelta(hours=5)
    await _start_expert_run(graph, user_id, expert_id, monkeypatch)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_spent_weekly_budget_pauses_the_expert_while_its_daily_limit_is_spent(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, experts: list[str]
):
    """One workflow run uses the expert's whole daily limit and its whole
    weekly budget. The daily limit would lift on its own at midnight, but the
    weekly budget pauses the expert's schedules until the owner resumes
    them, so the next run is refused for the weekly budget and the Team page
    shows the expert paused."""
    _bill_credits_on_the_platform_key(monkeypatch)
    user_id = await _user_with_credits()
    expert_id = await _expert_of(
        user_id,
        experts,
        weekly_budget=CREDITS_PER_RUN,
        daily_budget=CREDITS_PER_RUN,
    )
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=_text_nodes(1)), user_id
    )

    async with FakeOpenRouter() as openrouter:
        run_entry = await _start_expert_run(graph, user_id, expert_id, monkeypatch)
        await _run_on_an_executor_pod(
            run_entry, openrouter.url, EXECUTOR_POD_AT_SPEND_NOW
        )

    card = await _team_card(user_id, expert_id)
    assert (card.daily_spend, card.weekly_spend) == (CREDITS_PER_RUN, CREDITS_PER_RUN)
    with pytest.raises(ExpertRunPausedError, match="weekly credit budget"):
        await _start_expert_run(graph, user_id, expert_id, monkeypatch)
    assert (await _team_card(user_id, expert_id)).schedules_paused_at is not None


async def _user_with_credits() -> str:
    user_id = await _new_user()
    await UserCredit().grant_credits(user_id, 1_000, "expert spend e2e")
    return user_id


async def _expert_of(
    user_id: str,
    experts: list[str],
    *,
    weekly_budget: int,
    daily_budget: int | None = None,
    five_hour_budget: int | None = None,
) -> str:
    """A hired expert of the user's own, with its weekly budget and optional
    daily and 5-hour limits in credits."""
    expert = await prisma.models.Expert.prisma().create(
        data={
            "ownerUserId": user_id,
            "name": "Nova",
            "role": "Researcher",
            "identity": "Nova looks things up for the user.",
            "weeklyBudget": weekly_budget,
            "dailyBudget": daily_budget,
            "fiveHourBudget": five_hour_budget,
        }
    )
    experts.append(expert.id)
    return expert.id


async def _team_card(user_id: str, expert_id: str) -> Expert:
    """The expert as the Team page lists it."""
    experts = await expert_routes.list_experts(user_id=user_id)
    (card,) = [expert for expert in experts if expert.id == expert_id]
    return card


async def _chat_with_the_expert(
    user_id: str, expert_id: str, provider: FakeProvider
) -> None:
    """The user's three turns with the expert, run as ``thread_billing_test``
    runs them. Its ledger stands in for the user's own plan counters and the
    cost log, which that test checks; the expert's counters are not in it."""
    scenario = next(s for s in SCENARIOS if s.id == "baseline-openrouter")
    session = ChatSession.new(user_id, dry_run=False, expert_id=expert_id)
    # A titled chat skips title generation, a call the invoice doesn't expect.
    session.title = "Expert spend e2e"
    with pytest.MonkeyPatch.context() as patch:
        ledger = PlatformLedger()
        ledger.install(patch)
        run_turn = BaselineTurns(
            patch,
            _baseline_config(scenario, provider),
            provider,
            path=scenario.client_path,
            model=scenario.model,
        )
        for turn, prompt in enumerate(PROMPTS):
            provider.turn = ledger.turn = turn
            session.messages.append(ChatMessage(role="user", content=prompt))
            await run_turn(session, prompt, new_pod=False)
            await ledger.settle()
    assert not provider.unexpected, provider.unexpected
    assert len(provider.calls) == MODEL_CALLS


def _baseline_config(scenario: Scenario, provider: FakeProvider) -> ChatConfig:
    overrides = {
        name: value.format(provider=provider.url) if isinstance(value, str) else value
        for name, value in scenario.config.items()
    }
    return baseline_service.config.model_copy(
        update={
            "use_local": False,
            "use_claude_code_subscription": False,
            "use_e2b_sandbox": False,
            **overrides,
        }
    )


def _billed_credits(provider: FakeProvider) -> float:
    """What the provider billed the platform for the chat, in credits."""
    return sum(call.invoice_usd for call in provider.calls) * 100


async def _start_expert_run(
    graph: graph_model.GraphModel,
    user_id: str,
    expert_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    """Start a run attributed to the expert, as its schedules and chat do, and
    return the message the executor would receive. As in
    ``agent_run_billing_test``, the run is taken off the queue here rather
    than left to the shared test server's executor."""
    queued: list[str] = []

    class _Queue:
        async def publish_message(self, *, message: str, **_: object) -> None:
            queued.append(message)

    async def _execution_queue() -> _Queue:
        return _Queue()

    monkeypatch.setattr(executor_utils, "get_async_execution_queue", _execution_queue)
    await executor_utils.add_graph_execution(
        graph_id=graph.id,
        user_id=user_id,
        graph_version=graph.version,
        expert_id=expert_id,
    )
    (message,) = queued
    return message
