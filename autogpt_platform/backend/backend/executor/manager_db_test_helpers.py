"""Shared fixtures and helpers for executor DB tests (#17200)."""

from backend.api.model import CreateGraph
from backend.data import graph
from backend.data.execution import (
    ExecutionStatus,
    GraphExecutionEntry,
    create_graph_execution,
    update_graph_execution_stats,
)
from backend.usecases.sample import create_test_user
from backend.util.test import SpinTestServer

HELD_FOR = 60


async def _a_queued_run(
    server: SpinTestServer, the_graph: graph.Graph
) -> GraphExecutionEntry:
    """A run of `the_graph`, QUEUED as `add_graph_execution` leaves it."""
    user = await create_test_user()
    workflow = await server.agent_server.test_create_graph(
        CreateGraph(graph=the_graph),
        user.id,
    )
    run = await create_graph_execution(
        graph_id=workflow.id,
        graph_version=workflow.version,
        starting_nodes_input=[(node.id, node.input_default) for node in workflow.nodes],
        inputs={},
        user_id=user.id,
    )
    await update_graph_execution_stats(run.id, status=ExecutionStatus.QUEUED)
    return GraphExecutionEntry(
        user_id=user.id,
        graph_exec_id=run.id,
        graph_id=workflow.id,
        graph_version=workflow.version,
    )


a_queued_run = _a_queued_run
