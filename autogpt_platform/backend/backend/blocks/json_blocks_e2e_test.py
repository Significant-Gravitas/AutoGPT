"""The JSON Decoder in a saved workflow, run end to end by the executor:
input -> JSON Decoder -> output."""

import json

import pytest

from backend.api.model import CreateGraph
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.blocks.json_blocks import JSONDecoderBlock
from backend.data import graph
from backend.data.execution import (
    ExecutionStatus,
    GraphExecutionWithNodes,
    get_graph_execution,
)
from backend.usecases.sample import create_test_user
from backend.util.service_e2e_test_support import until
from backend.util.test import SpinTestServer

_FINISHED = (ExecutionStatus.COMPLETED, ExecutionStatus.FAILED)


async def _decode_in_a_run(
    server: SpinTestServer, json_str: str
) -> GraphExecutionWithNodes:
    user = await create_test_user()
    nodes = [
        graph.Node(block_id=AgentInputBlock().id, input_default={"name": "json"}),
        graph.Node(block_id=JSONDecoderBlock().id),
        graph.Node(block_id=AgentOutputBlock().id, input_default={"name": "data"}),
    ]
    links = [
        graph.Link(
            source_id=nodes[0].id,
            sink_id=nodes[1].id,
            source_name="result",
            sink_name="json_str",
        ),
        graph.Link(
            source_id=nodes[1].id,
            sink_id=nodes[2].id,
            source_name="data",
            sink_name="value",
        ),
    ]
    workflow = await server.agent_server.test_create_graph(
        CreateGraph(
            graph=graph.Graph(
                name="Decode JSON", description="", nodes=nodes, links=links
            )
        ),
        user.id,
    )
    run = await server.agent_server.test_execute_graph(
        user_id=user.id,
        graph_id=workflow.id,
        graph_version=workflow.version,
        node_input={"json": json_str},
    )

    async def finished() -> bool:
        stored = await get_graph_execution(user.id, run.id)
        return stored is not None and stored.status in _FINISHED

    await until(finished, "the run finishing")
    stored = await get_graph_execution(user.id, run.id, include_node_executions=True)
    assert isinstance(stored, GraphExecutionWithNodes)
    return stored


@pytest.mark.asyncio(loop_scope="session")
async def test_a_run_fails_on_a_whole_number_it_would_round(server: SpinTestServer):
    stored = await _decode_in_a_run(
        server, '{"tx":{"value_wei":1234567890123456789012},"fee":0.5}'
    )

    # A block error fails its node; the run itself completes, as for any
    # untyped node error (see the executor's final status), so a workflow
    # can still wire the error output onward.
    assert stored.status == ExecutionStatus.COMPLETED
    assert stored.outputs == {}
    [decoder] = [
        node
        for node in stored.node_executions
        if node.block_id == JSONDecoderBlock().id
    ]
    assert decoder.status == ExecutionStatus.FAILED
    [error] = decoder.output_data["error"]
    assert "the whole number at tx.value_wei is too large to keep exactly" in error
    # Nothing downstream received a rounded value.
    assert not [
        node
        for node in stored.node_executions
        if node.block_id == AgentOutputBlock().id
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_run_outputs_json_that_fits_exactly(server: SpinTestServer):
    json_str = (
        '{"max":18446744073709551615,"min":-9223372036854775808,'
        '"id":"123456789012345678901234","deep":' + "[" * 50 + "0" + "]" * 50 + ","
        '"keep":[{},"x"],"price":0.1234567890123456789}'
    )

    stored = await _decode_in_a_run(server, json_str)

    assert stored.status == ExecutionStatus.COMPLETED
    assert stored.outputs == {"data": [json.loads(json_str)]}
