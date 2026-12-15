"""Otto schedules a workflow holding nothing across the call to the scheduler
(`RunAgentTool._schedule_agent`), against Postgres with every lease held, as
tests run. A change that takes the workflow's attachment lock, as a grant or
a transfer does, commits while the scheduler is still making the job. The
library attach is checked in its own call, and the scheduler checks the
access again just before it writes the job."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio

from backend.api.request_path.conftest import Accounts
from backend.copilot.model import ChatSession
from backend.copilot.tools.run_agent import RunAgentTool
from backend.data.db import prisma
from backend.data.tenancy import agent_graph_attachment_mutation_barrier
from backend.executor.scheduler import GraphExecutionJobInfo
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")

_PATH = "backend.copilot.tools.run_agent"


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


async def _changed(graph_id: str) -> None:
    """A change to the workflow's attachments: its lock's exclusive side."""
    async with agent_graph_attachment_mutation_barrier(graph_id):
        pass


async def test_a_workflow_change_during_ottos_scheduler_call_commits_at_once(
    accounts: Accounts,
):
    owner = (await accounts.personal()).user_id
    session = ChatSession.new(owner, dry_run=False)
    graph_id = str(uuid4())
    scheduling, let_go = asyncio.Event(), asyncio.Event()

    async def add_execution_schedule(**_kwargs: Any) -> GraphExecutionJobInfo:
        scheduling.set()
        await let_go.wait()
        return GraphExecutionJobInfo(
            id="job-1",
            name="QA",
            next_run_time="",
            timezone="UTC",
            user_id=owner,
            graph_id=graph_id,
            graph_version=1,
            cron="0 9 * * *",
            input_data={},
        )

    scheduler = MagicMock(
        get_execution_schedules=AsyncMock(return_value=[]),
        add_execution_schedule=AsyncMock(side_effect=add_execution_schedule),
    )
    library_agent = MagicMock(
        graph_id=graph_id, graph_version=1, id="lib-1", organization_id=None
    )
    library_agent.name = "QA"
    changing: asyncio.Task[None] | None = None
    with (
        patch(
            f"{_PATH}.get_or_create_library_agent",
            AsyncMock(return_value=library_agent),
        ),
        patch(f"{_PATH}.get_scheduler_client", return_value=scheduler),
        patch(f"{_PATH}.emit_tool_display_name"),
        patch(f"{_PATH}.track_chat_outcome"),
    ):
        scheduled = asyncio.create_task(
            RunAgentTool()._schedule_agent(
                owner,
                session,
                MagicMock(id=graph_id, version=1, organization_id=None),
                {},
                {},
                "QA",
                "0 9 * * *",
                "UTC",
            )
        )
        try:
            async with asyncio.timeout(10):
                await scheduling.wait()
            changing = asyncio.create_task(_changed(graph_id))
            done, _ = await asyncio.wait([changing], timeout=10)
            if changing not in done:
                # The scheduler call goes first, so a regression that holds
                # the lock across it fails this test rather than hangs it.
                let_go.set()
                await asyncio.wait([changing, scheduled], timeout=10)
                pytest.fail("A change to the workflow waited for the scheduler")
            let_go.set()
            async with asyncio.timeout(10):
                await scheduled
        finally:
            let_go.set()
            await cancel_left_running(
                *(task for task in (scheduled, changing) if task is not None)
            )

    scheduler.add_execution_schedule.assert_awaited_once()
