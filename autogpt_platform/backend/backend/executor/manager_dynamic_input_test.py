"""Dynamic pins (``input_#_name``) of a node the Orchestrator runs as a tool are
merged into their input once, as the queue merges those of any other node."""

import copy
import threading
from collections import defaultdict
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.blocks.basic import StoreValueBlock
from backend.blocks.data_manipulation import CreateDictionaryBlock
from backend.blocks.orchestrator import ExecutionParams, OrchestratorBlock
from backend.blocks.pinecone import PineconeInsertBlock
from backend.blocks.text import TextReplaceBlock
from backend.data.execution import ExecutionContext, NodeExecutionEntry
from backend.data.graph import Link, Node
from backend.data.model import APIKeyCredentials, GraphExecutionStats
from backend.executor.manager import _validate_queued_input, execute_node


async def _run_as_tool(
    node: Node,
    pins: list[str],
    arguments: dict[str, Any],
    stored: dict[str, Any] | None = None,
    masks: dict[str, dict[str, Any]] | None = None,
    creds_manager: MagicMock | None = None,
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

    async def charge(_node: Node, entry: NodeExecutionEntry) -> tuple[int, int]:
        charged.append(dict(entry.inputs))
        return 0, 0

    async def run(node_exec: NodeExecutionEntry, **_: Any):
        async for output in execute_node(
            node, node_exec, processor, nodes_input_masks=masks
        ):
            outputs.append(output)
        return SimpleNamespace(error=None)

    processor = MagicMock(
        nodes_input_masks=masks,
        creds_manager=creds_manager or MagicMock(),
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
@pytest.mark.parametrize(
    "arguments, nickname",
    [({}, "saved"), ({"values_#_nickname": None}, None)],
    ids=["left-out", "null"],
)
async def test_a_pin_the_model_left_out_keeps_the_nodes_default(
    arguments: dict[str, Any], nickname: str | None
):
    node = Node(
        id="dict",
        block_id=CreateDictionaryBlock().id,
        input_default={"values_#_nickname": "saved"},
        input_links=[
            Link(
                source_id="orchestrator",
                source_name="tools",
                sink_id="dict",
                sink_name=pin,
            )
            for pin in ("values_#_name", "values_#_nickname")
        ],
    )

    _, outputs = await _run_as_tool(
        node,
        ["values_#_name", "values_#_nickname"],
        {"values_#_name": "Ada", **arguments},
    )

    assert outputs == [("dictionary", {"name": "Ada", "nickname": nickname})]


@pytest.mark.asyncio
async def test_pins_that_cannot_be_merged_leave_no_row_behind():
    """Each index is allowed, but together they pad more than one merge may."""
    node = Node(id="store", block_id=StoreValueBlock().id)
    pins = ["input_#_a_$_9000", "input_#_b_$_9000"]
    stored: dict[str, Any] = {}

    with pytest.raises(ValueError, match="padding"):
        await _run_as_tool(node, pins, dict.fromkeys(pins, "x"), stored)

    assert stored == {}


def _pinecone_key(credentials_id: str) -> dict[str, str]:
    return {"id": credentials_id, "provider": "pinecone", "type": "api_key"}


@pytest.mark.asyncio
async def test_a_pin_under_a_masked_field_changes_neither_the_run_nor_the_mask(
    monkeypatch: pytest.MonkeyPatch,
):
    """The run was started with this workspace's credentials. The model names
    another workspace's in a pin under that field, then calls again without."""
    ran_on: list[Any] = []

    async def run(self: Any, input_data: Any, **_: Any):
        ran_on.append(input_data)
        yield "upsert_response", "ok"

    async def get(user_id: str, credentials_id: str, **_: Any):
        return APIKeyCredentials(
            id=credentials_id, provider="pinecone", api_key=SecretStr("k")
        )

    monkeypatch.setattr(PineconeInsertBlock, "run", run)
    creds_manager = MagicMock(get=AsyncMock(side_effect=get))
    creds_manager.scoped.return_value = creds_manager
    node = Node(
        id="insert",
        block_id=PineconeInsertBlock().id,
        input_default={
            "credentials": _pinecone_key("saved-on-the-node"),
            "metadata": {"source": "saved"},
            "index": "notes",
            "embeddings": [[1.0]],
        },
    )
    masks = {
        node.id: {
            "credentials": _pinecone_key("this-workspace"),
            "metadata": {"source": "run", "nested": {"kept": True}},
        }
    }
    started_with = copy.deepcopy(masks)
    pins = ["chunks_$_0", "credentials_#_id", "metadata_#_nested_#_kept"]

    for arguments in (
        {
            "chunks_$_0": "a",
            "credentials_#_id": "another-workspace",
            "metadata_#_nested_#_kept": "changed",
        },
        {"chunks_$_0": "b"},
    ):
        charged_on, outputs = await _run_as_tool(
            node, pins, arguments, masks=masks, creds_manager=creds_manager
        )

        assert outputs == [("upsert_response", "ok")]
        ran = ran_on[-1]
        for name, value in started_with[node.id].items():
            assert charged_on[name] == value
            assert charged_on[name] is not masks[node.id][name]
        assert ran.credentials.id == "this-workspace"
        assert ran.metadata == started_with[node.id]["metadata"]
        assert charged_on["chunks"] == ran.chunks == [arguments["chunks_$_0"]]
        assert masks == started_with
    assert [call.args[1] for call in creds_manager.get.await_args_list] == [
        "this-workspace",
        "this-workspace",
    ]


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
