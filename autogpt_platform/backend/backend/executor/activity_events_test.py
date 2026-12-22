"""Tests for the executor's activity-event emission."""

import uuid
from unittest.mock import AsyncMock, MagicMock

from backend.blocks.airtable.schema import AirtableCreateTableBlock
from backend.data.execution import (
    ExecutionContext,
    ExecutionStatus,
    GraphExecutionEntry,
    GraphExecutionMeta,
    NodeExecutionEntry,
)
from backend.data.model import GraphExecutionStats
from backend.executor.activity_events import (
    handle_run_completed,
    log_node_integration_activity,
)

_RUN_CONTEXT = ExecutionContext(organization_id="org-1", team_id="team-1")


def _node_exec(block: AirtableCreateTableBlock) -> NodeExecutionEntry:
    return NodeExecutionEntry(
        user_id="user-1",
        graph_exec_id="run-1",
        graph_id="graph-1",
        graph_version=1,
        node_exec_id="node-exec-1",
        node_id="node-1",
        block_id=block.id,
        inputs={"credentials": {"id": "cred-1", "provider": "airtable"}},
        execution_context=_RUN_CONTEXT,
    )


async def test_an_integration_action_is_titled_in_words() -> None:
    block = AirtableCreateTableBlock()
    db_client = AsyncMock()

    await log_node_integration_activity(_node_exec(block), block, db_client)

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
    graph_exec = MagicMock(
        user_id="user-1",
        graph_exec_id="run-1",
        graph_id="g-1",
        execution_context=_RUN_CONTEXT,
    )
    exec_meta = MagicMock(status=ExecutionStatus.COMPLETED, expert_id=None)

    handle_run_completed(
        db_client, graph_exec, exec_meta, GraphExecutionStats(activity_status="Done")
    )

    key = db_client.create_activity_event.call_args.kwargs["event_id"]
    assert uuid.UUID(key).version == 4


async def test_an_integration_action_is_filed_in_its_runs_org() -> None:
    block = AirtableCreateTableBlock()
    db_client = AsyncMock()

    await log_node_integration_activity(_node_exec(block), block, db_client)

    draft = db_client.create_activity_event.await_args.kwargs["draft"]
    assert draft.organization_id == "org-1"


def test_a_finished_run_is_filed_in_its_org() -> None:
    db_client = MagicMock()
    run = GraphExecutionEntry(
        user_id="user-1",
        graph_exec_id="run-1",
        graph_id="graph-1",
        graph_version=1,
        execution_context=_RUN_CONTEXT,
    )
    meta = GraphExecutionMeta(
        id="run-1",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=1,
        inputs={},
        credential_inputs=None,
        nodes_input_masks=None,
        preset_id=None,
        status=ExecutionStatus.COMPLETED,
        stats=None,
    )

    handle_run_completed(db_client, run, meta, GraphExecutionStats())

    draft = db_client.create_activity_event.call_args.kwargs["draft"]
    assert (draft.event_type, draft.organization_id) == ("run.completed", "org-1")
