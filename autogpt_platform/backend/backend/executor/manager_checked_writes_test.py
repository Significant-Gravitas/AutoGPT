"""A node's writes are checked in the call that makes them, or are close-out
writes, which land whatever the run's user's access is by then
(`backend.executor.manager`).

Each output names the run's scope (`acting_for`), so the database manager
checks it in its call (`backend.data.scoped_writes`); no lease is taken for
it. The node's settle, its reconciled charge or refund, cost record, final
status and the run's stats, names none. The database manager's side of both
is tested against Postgres in `backend/data/scoped_writes_db_test.py`."""

import logging
import threading
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.data.acting_for import ActingFor
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.execution import ExecutionContext, ExecutionStatus, NodeExecutionEntry
from backend.data.graph import Node
from backend.data.model import GraphExecutionStats, NodeExecutionStats
from backend.data.scoped_writes import ScopedWriteRefused
from backend.executor.manager import ExecutionProcessor
from backend.executor.run_scope_test_support import RUN_SCOPE, named_scope
from backend.executor.utils import LogMetadata, NodeExecutionProgress

_GRAPH_EXEC_ID = str(uuid.uuid4())


def _node_exec() -> NodeExecutionEntry:
    return NodeExecutionEntry(
        user_id="user-1",
        graph_exec_id=_GRAPH_EXEC_ID,
        graph_id="graph-1",
        graph_version=1,
        node_exec_id="node-exec-1",
        node_id="node-1",
        block_id="block-1",
        inputs={},
        execution_context=ExecutionContext(
            user_id="user-1",
            graph_exec_id=_GRAPH_EXEC_ID,
            organization_id="org-1",
            team_id="team-1",
        ),
    )


def _log_metadata() -> LogMetadata:
    return LogMetadata(
        logger=logging.getLogger(__name__),
        user_id="user-1",
        graph_eid=_GRAPH_EXEC_ID,
        graph_id="graph-1",
        node_eid="node-exec-1",
        node_id="node-1",
        block_name="Block",
    )


async def _run_block(**_: Any) -> AsyncIterator[tuple[str, str]]:
    yield "first", "a"
    yield "second", "b"


async def _run_node(db_client: MagicMock) -> tuple[Any, list[Any]]:
    """Run the node as the executor does, with a block that outputs twice;
    return its status and the data it output."""
    progress = NodeExecutionProgress()
    with (
        patch("backend.executor.manager.execute_node", new=_run_block),
        patch(
            "backend.executor.manager.async_update_node_execution_status",
            new=AsyncMock(),
        ),
        patch(
            "backend.data.graph.get_block_definition",
            return_value=SimpleNamespace(execution_timeout_seconds=60),
        ),
    ):
        _, status = await ExecutionProcessor()._on_node_execution(
            node=Node(id="node-1", block_id="block-1"),
            node_exec=_node_exec(),
            node_exec_progress=progress,
            stats=NodeExecutionStats(),
            db_client=db_client,
            log_metadata=_log_metadata(),
        )
    outputs = progress.output.get("node-exec-1", [])
    return status, [output.data[1] for output in outputs]


@pytest.mark.asyncio
async def test_each_output_is_written_for_the_runs_scope():
    """One checked call per output, naming the run's scope; no lease is
    taken (the client has no lease methods to call)."""
    named: list[ActingFor | None] = []

    async def upsert(**_kwargs: Any) -> None:
        named.append(named_scope())

    db_client = MagicMock(spec=["upsert_execution_output", "get_node_execution"])
    db_client.upsert_execution_output = AsyncMock(side_effect=upsert)
    db_client.get_node_execution = AsyncMock(return_value=None)

    status, outputs = await _run_node(db_client)

    assert status == ExecutionStatus.COMPLETED
    assert outputs == ["a", "b"]
    assert named == [RUN_SCOPE, RUN_SCOPE]
    assert named_scope() is None


@pytest.mark.asyncio
async def test_each_output_is_keyed_by_an_id_of_its_own():
    """Each output is sent with an id minted for it, which the database
    manager stores it under: a resend after a lost answer carries the same
    id and stores nothing more, and two outputs never share one."""
    db_client = MagicMock(spec=["upsert_execution_output", "get_node_execution"])
    db_client.upsert_execution_output = AsyncMock()
    db_client.get_node_execution = AsyncMock(return_value=None)

    await _run_node(db_client)

    keys = [
        call.kwargs.get("output_id")
        for call in db_client.upsert_execution_output.await_args_list
    ]
    assert len(keys) == 2
    assert len(set(keys)) == 2
    assert all(uuid.UUID(key).version == 4 for key in keys)


@pytest.mark.asyncio
async def test_a_refused_output_stops_the_node_and_writes_nothing_more():
    """The database manager refused the first output: the run's user has no
    access where it runs any more. The block's next output is never written,
    and the node ends with the refusal, a `LiveResourceAccessRevoked`."""
    db_client = MagicMock(spec=["upsert_execution_output", "get_node_execution"])
    db_client.upsert_execution_output = AsyncMock(
        side_effect=ScopedWriteRefused("workspace_access_revoked")
    )
    db_client.get_node_execution = AsyncMock(return_value=None)

    status, outputs = await _run_node(db_client)

    assert isinstance(status, LiveResourceAccessRevoked)
    assert outputs == []
    written = [
        call.kwargs["output_name"]
        for call in db_client.upsert_execution_output.await_args_list
    ]
    # The first output, then the error output the failed node tries to leave.
    assert written == ["first", "error"]


@pytest.mark.asyncio
async def test_a_node_names_its_scope_on_its_outputs_and_none_on_its_close_out():
    """The whole node, as the executor runs it: its outputs name the run's
    scope. Its reconciled charge or refund, its cost record, its statuses and
    the run's stats land whatever the run's user's access is by then, so none
    of them names one."""
    named: dict[str, list[ActingFor | None]] = defaultdict(list)

    def recording(name: str, result: Any = None):
        async def record(*_args: Any, **_kwargs: Any) -> Any:
            named[name].append(named_scope())
            return result

        return record

    db_client = MagicMock()
    db_client.has_live_resource_access = AsyncMock(return_value=True)
    db_client.get_node = AsyncMock(return_value=Node(id="node-1", block_id="block-1"))
    db_client.upsert_execution_output = AsyncMock(side_effect=recording("output"))
    db_client.get_node_execution = AsyncMock(return_value=None)

    with (
        patch("backend.executor.manager.get_db_async_client", return_value=db_client),
        patch("backend.executor.manager.execute_node", new=_run_block),
        patch(
            "backend.data.graph.get_block_definition",
            return_value=SimpleNamespace(execution_timeout_seconds=60),
        ),
        patch(
            "backend.executor.manager.log_system_credential_cost",
            new=recording("cost record"),
        ),
        patch(
            "backend.executor.manager.activity_events.log_node_integration_activity",
            new=recording("integration activity"),
        ),
        patch(
            "backend.executor.manager.billing.charge_reconciled_usage",
            new=recording("reconciled charge", (-3, 97)),
        ),
        patch(
            "backend.executor.manager.async_update_node_execution_status",
            new=recording("status"),
        ),
        patch(
            "backend.executor.manager.async_update_graph_execution_state",
            new=recording("run stats"),
        ),
    ):
        await ExecutionProcessor()._run_node(
            _node_exec(),
            MagicMock(),
            NodeExecutionProgress(),
            None,
            (GraphExecutionStats(), threading.Lock()),
            None,
            MagicMock(),
        )

    assert named.pop("output") == [RUN_SCOPE, RUN_SCOPE]
    assert set(named) == {
        "cost record",
        "integration activity",
        "reconciled charge",
        "status",
        "run stats",
    }
    assert all(scope is None for scopes in named.values() for scope in scopes)
