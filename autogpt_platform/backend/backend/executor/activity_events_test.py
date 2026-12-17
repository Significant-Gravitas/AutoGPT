"""Tests for the executor's activity-event emission."""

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
