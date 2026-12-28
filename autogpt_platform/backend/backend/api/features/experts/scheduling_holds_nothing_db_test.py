"""An expert workflow's schedule holds the workflow's attachment lock only
while it reads the workflow and while it records the schedule, never across
the call to the scheduler (`create_workflow_schedule`), against Postgres. A
change that takes the lock, as a grant or a transfer does, commits while the
scheduler is still making the job, and the schedule is recorded after it."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma.models import ExpertWorkflow

from backend.api.features.experts import scheduling
from backend.data.db import prisma
from backend.data.tenancy import agent_graph_attachment_mutation_barrier
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def connected() -> AsyncIterator[None]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    try:
        yield
    finally:
        if connected_here:
            await prisma.disconnect()


async def _changed(graph_id: str) -> None:
    """A change to the workflow's attachments: its lock's exclusive side."""
    async with agent_graph_attachment_mutation_barrier(graph_id):
        pass


@pytest.mark.usefixtures("connected")
async def test_a_workflow_change_during_an_experts_scheduler_call_commits_at_once():
    graph_id = str(uuid4())
    scheduling_job, let_go = asyncio.Event(), asyncio.Event()

    async def add_execution_schedule(**_kwargs: Any) -> MagicMock:
        scheduling_job.set()
        await let_go.wait()
        return MagicMock(id="job-1")

    scheduler = MagicMock(
        add_execution_schedule=AsyncMock(side_effect=add_execution_schedule)
    )
    rows = MagicMock(update_many=AsyncMock(return_value=1))
    changing: asyncio.Task[None] | None = None
    with (
        patch.object(scheduling, "_load_workflow_graph", AsyncMock(return_value=None)),
        patch.object(scheduling, "get_scheduler_client", return_value=scheduler),
        patch.object(ExpertWorkflow, "prisma", return_value=rows),
    ):
        created = asyncio.create_task(
            scheduling.create_workflow_schedule(
                workflow_row_id="row-1",
                expert_id="expert-1",
                user_id="owner-1",
                cron="0 9 * * *",
                graph_id=graph_id,
                graph_version=1,
                name="QA",
                user_timezone="UTC",
            )
        )
        try:
            async with asyncio.timeout(10):
                await scheduling_job.wait()
            changing = asyncio.create_task(_changed(graph_id))
            done, _ = await asyncio.wait([changing], timeout=10)
            if changing not in done:
                # The scheduler call goes first, so a regression that holds
                # the lock across it fails this test rather than hangs it.
                let_go.set()
                await asyncio.wait([changing, created], timeout=10)
                pytest.fail("A change to the workflow waited for the scheduler")
            let_go.set()
            async with asyncio.timeout(10):
                recorded = await created
        finally:
            let_go.set()
            await cancel_left_running(
                *(task for task in (created, changing) if task is not None)
            )

    assert recorded is True
    rows.update_many.assert_awaited_once_with(
        where={"id": "row-1", "scheduleId": None}, data={"scheduleId": "job-1"}
    )
