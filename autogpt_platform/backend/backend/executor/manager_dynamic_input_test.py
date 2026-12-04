from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.blocks.basic import StoreValueBlock
from backend.data.execution import ExecutionContext, NodeExecutionEntry
from backend.data.graph import Node
from backend.executor.manager import execute_node


@pytest.mark.asyncio
async def test_inline_node_merges_dynamic_input_before_running():
    block = StoreValueBlock()
    node = Node(id="store", block_id=block.id)
    entry = NodeExecutionEntry(
        user_id="user-1",
        graph_exec_id="graph-exec-1",
        graph_id="graph-1",
        graph_version=1,
        node_exec_id="node-exec-1",
        node_id=node.id,
        block_id=block.id,
        inputs={"input_#_name": "Ada"},
        execution_context=ExecutionContext(),
    )

    outputs = [
        output
        async for output in execute_node(
            node, entry, SimpleNamespace(creds_manager=MagicMock())
        )
    ]

    assert outputs == [("output", {"name": "Ada"})]
