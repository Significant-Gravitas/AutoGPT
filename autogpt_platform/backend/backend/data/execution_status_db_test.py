"""DB-backed: the stop path's status-only reads and write, and the narrow read
that scores a finished run."""

import uuid
from typing import AsyncIterator

import prisma.models
import pytest
import pytest_asyncio
from prisma import Json

from backend.data.execution import (
    ExecutionStatus,
    GraphExecutionOwner,
    get_graph_execution_meta,
    get_graph_execution_owners,
    get_graph_execution_status,
    update_graph_execution_status,
)
from backend.notifications.scoring import compute_score, score_completed_run
from backend.util.testing import join_test_org


@pytest.mark.asyncio(loop_scope="session")
async def test_a_runs_status_and_owner_are_read_from_the_visible_runs(
    server, users: list[str]
):
    user_id, graph_id = await _user_with_graph(users)
    other_user_id, other_graph_id = await _user_with_graph(users)
    running = await _run(user_id, graph_id, ExecutionStatus.RUNNING)
    hidden = await _run(user_id, graph_id, ExecutionStatus.QUEUED, deleted=True)
    others = await _run(other_user_id, other_graph_id, ExecutionStatus.QUEUED)

    assert await get_graph_execution_status(user_id, running) == (
        ExecutionStatus.RUNNING
    )
    assert await get_graph_execution_status(user_id, others) is None
    assert await get_graph_execution_status(user_id, hidden) is None

    unknown = str(uuid.uuid4())
    assert await get_graph_execution_owners([running, others, hidden, unknown]) == {
        running: GraphExecutionOwner(user_id=user_id, status=ExecutionStatus.RUNNING),
        others: GraphExecutionOwner(
            user_id=other_user_id, status=ExecutionStatus.QUEUED
        ),
    }
    assert await get_graph_execution_owners([]) == {}


@pytest.mark.asyncio(loop_scope="session")
async def test_a_deleted_run_is_read_whole_only_when_the_caller_asks_for_it(
    server, users: list[str]
):
    user_id, graph_id = await _user_with_graph(users)
    deleted = await _run(user_id, graph_id, ExecutionStatus.TERMINATED, deleted=True)

    assert await get_graph_execution_meta(user_id, deleted) is None
    read = await get_graph_execution_meta(user_id, deleted, include_deleted=True)
    assert read and read.id == deleted


@pytest.mark.asyncio(loop_scope="session")
async def test_the_status_write_applies_only_from_a_status_it_may_follow(
    server, users: list[str]
):
    user_id, graph_id = await _user_with_graph(users)
    queued = await _run(user_id, graph_id, ExecutionStatus.QUEUED)
    completed = await _run(user_id, graph_id, ExecutionStatus.COMPLETED)

    assert await update_graph_execution_status(queued, ExecutionStatus.TERMINATED)
    assert not await update_graph_execution_status(
        completed, ExecutionStatus.TERMINATED
    )

    stopped = await prisma.models.AgentGraphExecution.prisma().find_unique(
        where={"id": queued}
    )
    finished = await prisma.models.AgentGraphExecution.prisma().find_unique(
        where={"id": completed}
    )
    assert stopped and stopped.executionStatus == ExecutionStatus.TERMINATED
    assert stopped.endedAt is not None
    assert finished and finished.executionStatus == ExecutionStatus.COMPLETED


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "status, first_success",
    [(ExecutionStatus.TERMINATED, False), (ExecutionStatus.COMPLETED, True)],
)
async def test_a_finished_run_is_scored_from_its_status_and_stats(
    server, users: list[str], status: ExecutionStatus, first_success: bool
):
    user_id, graph_id = await _user_with_graph(users)
    run_id = await _run(
        user_id,
        graph_id,
        status,
        stats={"cost": 5, "node_error_count": 1, "activity_status": "sent it"},
    )

    score = await score_completed_run(run_id)

    assert score == compute_score(
        status=status,
        cost_cents=5,
        node_error_count=1,
        has_activity=True,
        first_success=first_success,
        cost_baseline=None,
    )
    row = await prisma.models.AgentGraphExecution.prisma().find_unique(
        where={"id": run_id}
    )
    assert row and row.interestingness == pytest.approx(score)


@pytest_asyncio.fixture(loop_scope="session")
async def users() -> AsyncIterator[list[str]]:
    """Ids of the users a test makes; deleting one takes its graphs and runs too."""
    made: list[str] = []
    try:
        yield made
    finally:
        await prisma.models.User.prisma().delete_many(where={"id": {"in": made}})


async def _user_with_graph(users: list[str]) -> tuple[str, str]:
    user_id = str(uuid.uuid4())
    graph_id = str(uuid.uuid4())
    await prisma.models.User.prisma().create(
        data={"id": user_id, "email": f"execution-status-{user_id}@example.com"}
    )
    users.append(user_id)
    await join_test_org(user_id)
    await prisma.models.AgentGraph.prisma().create(
        data={
            "organizationId": "org-test",
            "id": graph_id,
            "version": 1,
            "name": "execution-status",
            "userId": user_id,
        }
    )
    return user_id, graph_id


async def _run(
    user_id: str,
    graph_id: str,
    status: ExecutionStatus,
    deleted: bool = False,
    stats: dict | None = None,
) -> str:
    run = await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "organizationId": "org-test",
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "userId": user_id,
            "executionStatus": status,
            "isDeleted": deleted,
            **({"stats": Json(stats)} if stats else {}),
        }
    )
    return run.id
