"""A run started the way every caller starts one (`add_graph_execution`),
against Postgres, its start sent through the database manager's own app and
the retrying client a process without its own database uses.

The answer to the start is lost on its way back, after the run is stored, so
the client sends the start again. The start path mints the run's id before
it sends, and the resend carries it (`backend.data.keyed_writes`): one run
is stored, and that run is the one queued."""

import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.models import AgentGraphExecution

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.basic import StoreValueBlock
from backend.data import graph as graph_db
from backend.data.checked_writes_test_support import (
    LosesTheFirstAnswer,
    database_manager,
)
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager
from backend.data.execution import GraphExecutionEntry
from backend.executor import utils as executor_utils

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    block = StoreValueBlock()
    await prisma.agentblock.upsert(
        where={"id": block.id},
        data={
            "create": {
                "id": block.id,
                "name": block.name,
                "inputSchema": "{}",
                "outputSchema": "{}",
            },
            "update": {},
        },
    )
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


async def _workflow(account: Account) -> tuple[str, int]:
    """A one-step workflow *account* made in its personal org, in its
    library."""
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(
                name="Keyed start",
                description="",
                nodes=[
                    graph_db.Node(
                        block_id=StoreValueBlock().id, input_default={"input": "a"}
                    )
                ],
            ),
            account.user_id,
        ),
        account.user_id,
        organization_id=account.org_id,
        team_id=account.team_id,
    )
    await prisma.libraryagent.create(
        data={
            "userId": account.user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": account.org_id,
            "teamId": account.team_id,
        }
    )
    return graph.id, graph.version


async def test_a_run_whose_start_answer_is_lost_is_stored_and_queued_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    me = await accounts.personal()
    graph_id, version = await _workflow(me)
    queued: list[str] = []

    class _Queue:
        async def publish_message(self, *, message: str, **_: object) -> None:
            queued.append(message)

    async def _execution_queue() -> _Queue:
        return _Queue()

    transport = LosesTheFirstAnswer(
        DatabaseManager().build_fastapi_app(), "create_graph_execution"
    )
    async with database_manager(monkeypatch, transport) as (client, _):
        monkeypatch.setattr(executor_utils, "execution_db", client)
        monkeypatch.setattr(
            executor_utils, "get_async_execution_queue", _execution_queue
        )
        started = await executor_utils.add_graph_execution(
            graph_id=graph_id,
            user_id=me.user_id,
            graph_version=version,
            inputs={},
            organization_id=me.org_id,
            team_id=me.team_id,
        )

    runs = await AgentGraphExecution.prisma().find_many(
        where={"agentGraphId": graph_id}
    )
    assert {
        "lost": transport.lost,
        "attempts": transport.attempts,
        "stored": [run.id for run in runs],
        "queued": [
            GraphExecutionEntry.model_validate_json(message).graph_exec_id
            for message in queued
        ],
    } == {
        "lost": ["create_graph_execution"],
        "attempts": ["1", "2"],
        "stored": [started.id],
        "queued": [started.id],
    }
    assert uuid.UUID(started.id).version == 4
