"""Keyed creates of a run's writes sent twice, against Postgres, through the
database manager's own app and the retrying client its callers use
(`backend.data.keyed_writes`): a node's output, an activity event, and a run's
start.

The client sends a call again when its answer is lost. The caller mints one id
for the row it means, and the resend carries it. A run's start looks the id up
first and answers with the run its first send started. A node's output and an
activity event check nothing before their insert, so they insert first, and,
refused on the id, read the row under it and answer with that. Two sends of
one key at once are held at their inserts until both have reached them: the
second is refused on the key, and answers with the first one's row."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio
from prisma.models import ActivityEvent, AgentGraphExecution

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.io import AgentInputBlock
from backend.data.activity_event import ActivityEventDraft
from backend.data.checked_writes_test_support import (
    LosesTheFirstAnswer,
    database_manager,
    row_held,
)
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.execution import create_graph_execution

pytestmark = pytest.mark.asyncio(loop_scope="session")

_EVENT = ActivityEventDraft(category="RUN", event_type="run.completed", title="Done")


class _Runs(Accounts):
    """Accounts, a workflow of theirs with one node, and its runs, which go
    first when the test ends."""

    def __init__(self) -> None:
        super().__init__()
        self.graph_ids: list[str] = []

    async def workflow_with_a_node(self, account: Account) -> tuple[str, str]:
        workflow = await self.workflow(account)
        node = await prisma.agentnode.create(
            data={
                "agentBlockId": AgentInputBlock().id,
                "agentGraphId": workflow.graph_id,
                "agentGraphVersion": 1,
            }
        )
        self.graph_ids.append(workflow.graph_id)
        return workflow.graph_id, node.id

    async def node_run(self, account: Account) -> str:
        """A queued node in a run of a workflow *account* made."""
        graph_id, node_id = await self.workflow_with_a_node(account)
        run = await create_graph_execution(**_start(account, graph_id, node_id))
        return run.node_executions[0].node_exec_id

    async def clean_up(self) -> None:
        await prisma.agentgraphexecution.delete_many(
            where={"agentGraphId": {"in": self.graph_ids}}
        )
        await super().clean_up()


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[_Runs]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    block = AgentInputBlock()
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
    made = _Runs()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


def _start(account: Account, graph_id: str, node_id: str, **key: str) -> dict[str, Any]:
    """The arguments of a start of the workflow's run, in *account*'s
    personal org, under *key* (``graph_exec_id``) when given."""
    return {
        "graph_id": graph_id,
        "graph_version": 1,
        "starting_nodes_input": [(node_id, {"name": "in", "value": 1})],
        "inputs": {},
        "user_id": account.user_id,
        "organization_id": account.org_id,
        "team_id": account.team_id,
        **key,
    }


async def _outputs(node_exec_id: str) -> list[tuple[str, Any]]:
    rows = await prisma.agentnodeexecutioninputoutput.find_many(
        where={"referencedByOutputExecId": node_exec_id}
    )
    return [(row.name, row.data) for row in rows]


async def _output(client: DatabaseManagerAsyncClient, node_exec_id: str, key: str):
    return await client.upsert_execution_output(
        node_exec_id=node_exec_id,
        output_name="out",
        output_data={"n": 1},
        output_id=key,
    )


async def test_an_output_whose_answer_is_lost_is_stored_once(
    accounts: _Runs, monkeypatch: pytest.MonkeyPatch
):
    """The output is stored and its answer lost on the way back; the client
    sends it again, with the same id, and nothing more is stored."""
    me = await accounts.personal()
    node_exec_id = await accounts.node_run(me)
    transport = LosesTheFirstAnswer(
        DatabaseManager().build_fastapi_app(), "upsert_execution_output"
    )

    async with database_manager(monkeypatch, transport) as (client, _):
        await _output(client, node_exec_id, str(uuid.uuid4()))

    assert {
        "lost": transport.lost,
        "attempts": transport.attempts,
        "answers": transport.statuses,
        "outputs": await _outputs(node_exec_id),
    } == {
        "lost": ["upsert_execution_output"],
        "attempts": ["1", "2"],
        "answers": [200, 200],
        "outputs": [("out", {"n": 1})],
    }


async def test_two_sends_of_one_output_at_once_store_it_once(
    accounts: _Runs, monkeypatch: pytest.MonkeyPatch
):
    """Both sends insert at once, and wait there behind the node's row held
    here: the second is refused on the id once the first commits, reads the
    row the first stored, and answers as the first did."""
    me = await accounts.personal()
    node_exec_id = await accounts.node_run(me)
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        async with row_held("AgentNodeExecution", node_exec_id) as held:
            sends = asyncio.gather(
                _output(client, node_exec_id, key), _output(client, node_exec_id, key)
            )
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    assert {"answers": answers, "outputs": await _outputs(node_exec_id)} == {
        "answers": [None, None],
        "outputs": [("out", {"n": 1})],
    }


async def _event(client: DatabaseManagerAsyncClient, account: Account, key: str):
    return await client.create_activity_event(
        user_id=account.user_id, draft=_EVENT, event_id=key
    )


async def _events(account: Account) -> list[str]:
    rows = await ActivityEvent.prisma().find_many(where={"userId": account.user_id})
    return [row.id for row in rows]


async def test_an_activity_event_whose_answer_is_lost_is_recorded_once(
    accounts: _Runs, monkeypatch: pytest.MonkeyPatch
):
    me = await accounts.personal()
    key = str(uuid.uuid4())
    transport = LosesTheFirstAnswer(
        DatabaseManager().build_fastapi_app(), "create_activity_event"
    )

    async with database_manager(monkeypatch, transport) as (client, _):
        recorded = await _event(client, me, key)

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "answered": recorded.id,
        "events": await _events(me),
    } == {
        "lost": ["create_activity_event"],
        "answers": [200, 200],
        "answered": key,
        "events": [key],
    }


async def test_two_sends_of_one_activity_event_at_once_record_it_once(
    accounts: _Runs, monkeypatch: pytest.MonkeyPatch
):
    me = await accounts.personal()
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        async with row_held("User", me.user_id) as held:
            sends = asyncio.gather(_event(client, me, key), _event(client, me, key))
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    assert {
        "answered": [event.id for event in answers],
        "events": await _events(me),
    } == {"answered": [key, key], "events": [key]}


async def _runs_of(graph_id: str) -> list[str]:
    runs = await AgentGraphExecution.prisma().find_many(
        where={"agentGraphId": graph_id}
    )
    return [run.id for run in runs]


async def test_a_run_start_whose_answer_is_lost_starts_one_run(
    accounts: _Runs, monkeypatch: pytest.MonkeyPatch
):
    """The run is started and its answer lost on the way back; the client
    sends the start again, with the run's id, and gets the run the first
    send started, its queued node with it, rather than a second run."""
    me = await accounts.personal()
    graph_id, node_id = await accounts.workflow_with_a_node(me)
    key = str(uuid.uuid4())
    transport = LosesTheFirstAnswer(
        DatabaseManager().build_fastapi_app(), "create_graph_execution"
    )

    async with database_manager(monkeypatch, transport) as (client, _):
        run = await client.create_graph_execution(
            **_start(me, graph_id, node_id, graph_exec_id=key)
        )

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "answered": (run.id, len(run.node_executions)),
        "runs": await _runs_of(graph_id),
    } == {
        "lost": ["create_graph_execution"],
        "answers": [200, 200],
        "answered": (key, 1),
        "runs": [key],
    }


async def test_two_sends_of_one_run_start_at_once_start_one_run(
    accounts: _Runs, monkeypatch: pytest.MonkeyPatch
):
    """Both sends look the run up before either has started it, and both
    wait at the run's insert, behind its owner's row held here."""
    me = await accounts.personal()
    graph_id, node_id = await accounts.workflow_with_a_node(me)
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        async with row_held("User", me.user_id) as held:
            sends = asyncio.gather(
                *(
                    client.create_graph_execution(
                        **_start(me, graph_id, node_id, graph_exec_id=key)
                    )
                    for _ in range(2)
                )
            )
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    assert {
        "answered": [run.id for run in answers],
        "runs": await _runs_of(graph_id),
    } == {"answered": [key, key], "runs": [key]}
