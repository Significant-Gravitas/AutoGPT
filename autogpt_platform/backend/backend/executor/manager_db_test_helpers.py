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
    # Read back with the organization and team it was saved in, where its run goes.
    saved = await graph.get_graph(workflow.id, workflow.version, user_id=user.id)
    assert saved is not None
    run = await create_graph_execution(
        graph_id=workflow.id,
        graph_version=workflow.version,
        starting_nodes_input=[(node.id, node.input_default) for node in workflow.nodes],
        inputs={},
        user_id=user.id,
        organization_id=saved.organization_id,
        team_id=saved.team_id,
    )
    await update_graph_execution_stats(run.id, status=ExecutionStatus.QUEUED)
    return GraphExecutionEntry(
        user_id=user.id,
        graph_exec_id=run.id,
        graph_id=workflow.id,
        graph_version=workflow.version,
    )
