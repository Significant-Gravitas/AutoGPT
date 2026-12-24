"""POST /graphs/{graph_id}/executions/{graph_exec_id}/stop against Postgres: a
run paused for a review is stopped like any other unfinished run."""

import uuid

import prisma.models
import pytest
from prisma.enums import AgentExecutionStatus

from backend.api.features.graph_executions import routes
from backend.api.model import CreateGraph
from backend.api.rest_api import _test_request_context
from backend.blocks.basic import StoreValueBlock
from backend.data.graph import Graph, Node
from backend.data.user import DEFAULT_USER_ID
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_a_run_waiting_for_review_is_stopped(server: SpinTestServer):
    graph = await server.agent_server.test_create_graph(
        CreateGraph(
            graph=Graph(
                name=f"Stop me {uuid.uuid4()}",
                description="",
                nodes=[Node(id="node_1", block_id=StoreValueBlock().id)],
                links=[],
            )
        ),
        DEFAULT_USER_ID,
    )
    stored = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": graph.id}
    )
    run = await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "userId": DEFAULT_USER_ID,
            "organizationId": stored.organizationId,
            "teamId": stored.teamId,
            "executionStatus": AgentExecutionStatus.REVIEW,
            "inputs": SafeJson({}),
        }
    )

    ctx = await _test_request_context(DEFAULT_USER_ID)
    stopped = await routes.stop_graph_run(graph.id, run.id, DEFAULT_USER_ID, ctx)

    assert stopped is not None and stopped.id == run.id
    after = await prisma.models.AgentGraphExecution.prisma().find_unique(
        where={"id": run.id}
    )
    assert after is not None
    assert after.executionStatus == AgentExecutionStatus.TERMINATED
