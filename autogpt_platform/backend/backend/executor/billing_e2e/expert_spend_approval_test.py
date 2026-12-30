"""A run of an expert's that waits for the owner's approval starts or stops when
the owner answers, whatever the expert's daily or 5-hour limit reads.

Those limits stop the expert's new runs. They don't hold up a run it has
already started: one waiting for approval runs once the owner approves it and
stops once the owner declines it, while the limits still refuse the expert's
new runs until they reset. The weekly budget holds such a run as it holds a
new one: approved while the budget is spent, the run doesn't start, and the
expert is paused until the owner resumes it.

The run waits the way an expert's work is held once its spend this week has
reached the approval amount (``experts.spend_approval``), and the owner answers
it through the review routes the run page uses. A run the answer starts is
taken off the queue and run on an executor pod with credits on, as in
``expert_spend_test``. The expert's other work, which uses up its limits while
the run waits, is added to the test stack's Redis counters as metering adds it.
"""

from collections.abc import AsyncIterator

import httpx
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.experts import spend_approval
from backend.api.features.graph_executions.review.model import ReviewItem, ReviewRequest
from backend.api.model import CreateGraph
from backend.api.rest_api import app
from backend.data import expert_spend
from backend.data import graph as graph_model
from backend.data.execution import (
    ExecutionStatus,
    GraphExecutionWithNodes,
    get_graph_execution_meta,
)
from backend.data.redis_client import get_redis_async
from backend.executor import utils as executor_utils
from backend.util.exceptions import ExpertRunPausedError
from backend.util.test import SpinTestServer

from .chat_block_billing_test import (
    FakeOpenRouter,
    _bill_credits_on_the_platform_key,
    _run_on_an_executor_pod,
    _text_nodes,
)
from .expert_spend_test import (
    EXECUTOR_POD_AT_SPEND_NOW,
    _AtSpendNow,
    _expert_of,
    _team_card,
    _user_with_credits,
)

# The expert's new work waits for the owner once its spend this week reaches
# $2.50, the default amount.
APPROVAL_AMOUNT = 250
# $3.00, so the expert's next run waits for approval before a limit this size
# is used up.
LIMIT = 300


@pytest.fixture(autouse=True)
def spend_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every spend counter is keyed to one Wednesday afternoon, here and on the
    executor pod, so no run crosses into another window."""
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
@pytest.mark.parametrize(
    ("approved", "outcome", "model_calls"),
    [(True, ExecutionStatus.COMPLETED, 1), (False, ExecutionStatus.TERMINATED, 0)],
    ids=["approved", "declined"],
)
async def test_a_run_waiting_for_approval_starts_or_stops_while_a_5_hour_limit_is_spent(
    server: SpinTestServer,
    monkeypatch: pytest.MonkeyPatch,
    experts: list[str],
    approved: bool,
    outcome: ExecutionStatus,
    model_calls: int,
):
    """The expert's next run waits for approval, and while it waits the
    expert's other work uses up its 5-hour limit. Approved, the run makes its
    model call and completes; declined, it is stopped without one. Either way
    the limit still refuses the expert's new runs."""
    _bill_credits_on_the_platform_key(monkeypatch)
    _ask_for_approval_at(APPROVAL_AMOUNT, monkeypatch)
    queued = _execution_queue(monkeypatch)
    user_id = await _user_with_credits()
    expert_id = await _expert_of(
        user_id, experts, weekly_budget=0, five_hour_budget=LIMIT
    )
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=_text_nodes(1)), user_id
    )
    run = await _a_run_waiting_for_approval(graph, user_id, expert_id, queued)

    await expert_spend.add_weekly_spend(expert_id, LIMIT - APPROVAL_AMOUNT)
    with pytest.raises(ExpertRunPausedError, match="5-hour credit limit"):
        await _start_a_run(graph, user_id, expert_id)

    await _answer_its_approval(user_id, run.id, approved=approved)
    async with FakeOpenRouter() as openrouter:
        for message in queued:
            await _run_on_an_executor_pod(
                message, openrouter.url, EXECUTOR_POD_AT_SPEND_NOW
            )

    assert openrouter.calls == model_calls
    assert await _status_of(user_id, run.id) == outcome
    with pytest.raises(ExpertRunPausedError, match="5-hour credit limit"):
        await _start_a_run(graph, user_id, expert_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approved_run_waits_while_the_experts_weekly_budget_is_spent(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch, experts: list[str]
):
    """The expert's next run waits for approval, and while it waits the
    expert's other work uses up its weekly budget. The owner's approval
    doesn't start the run: the budget pauses the expert, as it does when a
    new run would start, and the Team page shows the expert paused."""
    _bill_credits_on_the_platform_key(monkeypatch)
    _ask_for_approval_at(APPROVAL_AMOUNT, monkeypatch)
    queued = _execution_queue(monkeypatch)
    user_id = await _user_with_credits()
    expert_id = await _expert_of(user_id, experts, weekly_budget=LIMIT)
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=_text_nodes(1)), user_id
    )
    run = await _a_run_waiting_for_approval(graph, user_id, expert_id, queued)

    await expert_spend.add_weekly_spend(expert_id, LIMIT - APPROVAL_AMOUNT)
    await _answer_its_approval(user_id, run.id, approved=True)

    assert queued == []
    assert await _status_of(user_id, run.id) == ExecutionStatus.REVIEW
    assert (await _team_card(user_id, expert_id)).schedules_paused_at is not None


def _ask_for_approval_at(credits: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Spending approval on, as where the credit system is: an expert's new
    work waits for the owner once its spend this week reaches *credits*."""
    config = spend_approval.settings.config
    monkeypatch.setattr(config, "enable_credit", True)
    monkeypatch.setattr(config, "expert_spend_approval_threshold_default", credits)
    monkeypatch.setattr(config, "expert_spend_approval_window", "week")


def _execution_queue(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The messages runs are queued with for an executor. As in
    ``expert_spend_test``, they are taken here rather than left to the shared
    test server's executor."""
    queued: list[str] = []

    class _Queue:
        async def publish_message(self, *, message: str, **_: object) -> None:
            queued.append(message)

    async def _execution_queue() -> _Queue:
        return _Queue()

    monkeypatch.setattr(executor_utils, "get_async_execution_queue", _execution_queue)
    return queued


async def _a_run_waiting_for_approval(
    graph: graph_model.GraphModel, user_id: str, expert_id: str, queued: list[str]
) -> GraphExecutionWithNodes:
    """The expert's next run once its work this week has reached the approval
    amount: it waits for the owner, with nothing queued for an executor."""
    await expert_spend.add_weekly_spend(expert_id, APPROVAL_AMOUNT)
    run = await _start_a_run(graph, user_id, expert_id)
    assert run.status == ExecutionStatus.REVIEW
    assert queued == []
    return run


async def _start_a_run(
    graph: graph_model.GraphModel, user_id: str, expert_id: str
) -> GraphExecutionWithNodes:
    """A run attributed to the expert, started as its schedules and chat do."""
    return await executor_utils.add_graph_execution(
        graph_id=graph.id,
        user_id=user_id,
        graph_version=graph.version,
        expert_id=expert_id,
    )


async def _answer_its_approval(user_id: str, run_id: str, *, approved: bool) -> None:
    """The owner answers the run's approval on its run page: the review
    routes through the app, with the run's own organization and team open."""
    run = await get_graph_execution_meta(user_id=user_id, execution_id=run_id)
    assert run is not None and run.organization_id is not None
    in_their_team = {"X-Org-Id": run.organization_id, "X-Team-Id": run.team_id or ""}
    previous = dict(app.dependency_overrides)
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": user_id,
        "role": "user",
        "email": f"{user_id}@example.com",
    }
    app.dependency_overrides[get_user_id] = lambda: user_id
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            pending = await client.get(
                f"/api/review/execution/{run_id}", headers=in_their_team
            )
            assert pending.status_code == 200, pending.text
            (review,) = pending.json()
            answered = await client.post(
                "/api/review/action",
                headers=in_their_team,
                json=ReviewRequest(
                    reviews=[
                        ReviewItem(
                            node_exec_id=review["node_exec_id"], approved=approved
                        )
                    ]
                ).model_dump(mode="json"),
            )
            assert answered.status_code == 200, answered.text
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


async def _status_of(user_id: str, run_id: str) -> ExecutionStatus:
    """The run's status, as its run page shows it."""
    run = await get_graph_execution_meta(user_id=user_id, execution_id=run_id)
    assert run is not None
    return run.status
