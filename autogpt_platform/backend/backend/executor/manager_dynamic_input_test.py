"""Dynamic pins (``input_#_name``) of a node the Orchestrator runs as a tool are
merged into their input once, as the queue merges those of any other node."""

import threading
from collections import defaultdict
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.blocks.basic import StoreValueBlock
from backend.blocks.data_manipulation import CreateDictionaryBlock
from backend.blocks.orchestrator import ExecutionParams, OrchestratorBlock
from backend.blocks.text import TextReplaceBlock
from backend.data.execution import ExecutionContext, NodeExecutionEntry
from backend.data.graph import Node
from backend.data.model import GraphExecutionStats
from backend.executor.manager import _validate_queued_input, execute_node


async def _run_as_tool(
    node: Node,
    pins: list[str],
    arguments: dict[str, Any],
    stored: dict[str, Any] | None = None,
) -> tuple:
    """Have the Orchestrator call *node*, linked to *pins*, with *arguments* by
    pin name. Returns the input it was charged on and what its block put out;
    *stored* collects the inputs written to the node's row."""
    clean = {OrchestratorBlock.cleanup(pin): pin for pin in pins}
    stored = {} if stored is None else stored

    async def store(*, input_name: str, input_data: Any, **_: Any):
        stored[input_name] = input_data
        return SimpleNamespace(node_exec_id="node-exec-1"), dict(stored)

    db = AsyncMock()
    db.get_node.return_value = node
    db.upsert_execution_input.side_effect = store
    db.get_execution_outputs_by_node_exec_id.return_value = {}
    charged: list[dict[str, Any]] = []
    outputs: list[tuple[str, Any]] = []

    async def charge(entry: NodeExecutionEntry) -> tuple[int, int]:
        charged.append(dict(entry.inputs))
        return 0, 0

    async def run(node_exec: NodeExecutionEntry, **_: Any):
        async for output in execute_node(
            node, node_exec, SimpleNamespace(creds_manager=MagicMock())
        ):
            outputs.append(output)
        return SimpleNamespace(error=None)

    processor = MagicMock(
        nodes_input_masks=None,
        running_node_execution=defaultdict(MagicMock),
        execution_stats=GraphExecutionStats(),
        execution_stats_lock=threading.Lock(),
        charge_node_usage=charge,
        on_node_execution=run,
    )
    tool = OrchestratorBlock._build_tool_info_from_args(
        "call-1",
        "tool",
        {OrchestratorBlock.cleanup(pin): value for pin, value in arguments.items()},
        {
            "function": {
                "name": "tool",
                "parameters": {"properties": dict.fromkeys(clean, {})},
                "_field_mapping": clean,
                "_sink_node_id": node.id,
            }
        },
    )
    params = ExecutionParams(
        user_id="user-1",
        graph_id="graph-1",
        node_id="orchestrator",
        graph_version=1,
        graph_exec_id="graph-exec-1",
        node_exec_id="orchestrator-exec",
        execution_context=ExecutionContext(),
    )
    with patch(
        "backend.blocks.orchestrator.get_database_manager_async_client",
        return_value=db,
    ):
        await OrchestratorBlock()._execute_single_tool_with_manager(
            tool, params, processor
        )
    [charged_on] = charged
    return charged_on, outputs


@pytest.mark.asyncio
async def test_a_tool_call_merges_dynamic_pins_before_it_is_charged_and_run():
    node = Node(id="store", block_id=StoreValueBlock().id)

    charged_on, outputs = await _run_as_tool(
        node,
        ["input_#_name", "input_#_tags_$_0"],
        {"input_#_name": "Ada", "input_#_tags_$_0": "new"},
    )

    assert charged_on["input"] == {"name": "Ada", "tags": ["new"]}
    assert outputs == [("output", {"name": "Ada", "tags": ["new"]})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments, expected",
    [
        pytest.param({}, {"name": "Ada"}, id="left-out"),
        pytest.param(
            {"values_#_nickname": None}, {"name": "Ada", "nickname": None}, id="null"
        ),
    ],
)
async def test_a_dynamic_pin_the_model_left_out_adds_nothing(
    arguments: dict[str, Any], expected: dict[str, Any]
):
    node = Node(id="dict", block_id=CreateDictionaryBlock().id)

    _, outputs = await _run_as_tool(
        node,
        ["values_#_name", "values_#_nickname"],
        {"values_#_name": "Ada", **arguments},
    )

    assert outputs == [("dictionary", expected)]


@pytest.mark.asyncio
async def test_pins_that_cannot_be_merged_leave_no_row_behind():
    """Each index is allowed, but together they pad more than one merge may."""
    node = Node(id="store", block_id=StoreValueBlock().id)
    pins = ["input_#_a_$_9000", "input_#_b_$_9000"]
    stored: dict[str, Any] = {}

    with pytest.raises(ValueError, match="padding"):
        await _run_as_tool(node, pins, dict.fromkeys(pins, "x"), stored)

    assert stored == {}


@pytest.mark.asyncio
async def test_a_queued_node_does_not_merge_its_dynamic_pins_again():
    """Its input was merged and converted when it was queued: here into text,
    which a second merge would replace with the pins alone."""
    node = Node(
        id="replace",
        block_id=TextReplaceBlock().id,
        input_default={"text": {"greeting": "hi"}, "old": "hi", "new": "hello"},
    )
    queued, _, input_error = _validate_queued_input(
        node, {"text_#_name": "Ada"}, dry_run=False
    )
    assert queued is not None and input_error is None
    entry = NodeExecutionEntry(
        user_id="user-1",
        graph_exec_id="graph-exec-1",
        graph_id="graph-1",
        graph_version=1,
        node_exec_id="node-exec-1",
        node_id=node.id,
        block_id=node.block_id,
        inputs=queued,
        execution_context=ExecutionContext(),
    )

    outputs = [
        output
        async for output in execute_node(
            node, entry, SimpleNamespace(creds_manager=MagicMock())
        )
    ]

    assert outputs == [("output", '{"greeting": "hello", "name": "Ada"}')]
