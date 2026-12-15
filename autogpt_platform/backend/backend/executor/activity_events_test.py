"""Tests for the executor's activity-event emission."""

import uuid
from unittest.mock import AsyncMock, MagicMock

from backend.blocks.airtable.schema import AirtableCreateTableBlock
from backend.data.execution import ExecutionStatus, NodeExecutionEntry
from backend.data.model import GraphExecutionStats
from backend.executor.activity_events import (
    handle_run_completed,
    log_node_integration_activity,
)


async def test_an_integration_action_is_titled_in_words() -> None:
    block = AirtableCreateTableBlock()
    node_exec = NodeExecutionEntry(
        user_id="user-1",
        graph_exec_id="run-1",
        graph_id="graph-1",
        graph_version=1,
        node_exec_id="node-exec-1",
        node_id="node-1",
        block_id=block.id,
        inputs={"credentials": {"id": "cred-1", "provider": "airtable"}},
    )
    db_client = AsyncMock()

    await log_node_integration_activity(node_exec, block, db_client)

    draft = db_client.create_activity_event.await_args.kwargs["draft"]
    assert draft.title == "Airtable Create Table"
    assert draft.provider == "airtable"


async def test_each_integration_action_is_keyed_by_an_id_of_its_own() -> None:
    """Each event is sent with an id minted for it, so the client's resend
    after a lost answer records it once; two events never share one."""
    block = AirtableCreateTableBlock()
    node_exec = NodeExecutionEntry(
        user_id="user-1",
        graph_exec_id="run-1",
        graph_id="graph-1",
        graph_version=1,
        node_exec_id="node-exec-1",
        node_id="node-1",
        block_id=block.id,
        inputs={"credentials": {"id": "cred-1", "provider": "airtable"}},
    )
    db_client = AsyncMock()

    await log_node_integration_activity(node_exec, block, db_client)
    await log_node_integration_activity(node_exec, block, db_client)

    keys = [
        call.kwargs["event_id"]
        for call in db_client.create_activity_event.await_args_list
    ]
    assert len(set(keys)) == 2
    assert all(uuid.UUID(key).version == 4 for key in keys)


def test_a_run_completion_is_keyed_by_an_id_of_its_own() -> None:
    db_client = MagicMock()
    graph_exec = MagicMock(user_id="user-1", graph_exec_id="run-1", graph_id="g-1")
    exec_meta = MagicMock(status=ExecutionStatus.COMPLETED, expert_id=None)

    handle_run_completed(
        db_client, graph_exec, exec_meta, GraphExecutionStats(activity_status="Done")
    )

    key = db_client.create_activity_event.call_args.kwargs["event_id"]
    assert uuid.UUID(key).version == 4
