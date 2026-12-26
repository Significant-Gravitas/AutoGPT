import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional, cast

import pytest
from prisma.enums import ReviewStatus
from pydantic import SecretStr
from pytest_mock import MockerFixture

from backend.blocks import get_blocks
from backend.blocks._base import BlockSchema
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.anysearch.extract import AnySearchExtractBlock
from backend.blocks.autopilot import AutoPilotBlock
from backend.blocks.basic import StoreValueBlock
from backend.blocks.github.issues import GithubCommentBlock
from backend.blocks.google._drive import GoogleDriveFile
from backend.blocks.google.calendar import GoogleCalendarCreateEventBlock
from backend.blocks.google.sheets import GoogleSheetsReadBlock
from backend.blocks.ideogram import IdeogramModelBlock
from backend.blocks.io import AgentNumberInputBlock
from backend.blocks.llm import AITextGeneratorBlock
from backend.blocks.mcp.block import MCPToolBlock
from backend.blocks.rss import ReadRSSFeedBlock
from backend.data.block_cost_config import BLOCK_COSTS
from backend.data.dynamic_fields import merge_execution_input, parse_execution_output
from backend.data.execution import (
    ExecutionContext,
    ExecutionStatus,
    ExecutionTrigger,
    GraphExecutionMeta,
    GraphExecutionWithNodes,
)
from backend.data.graph import GraphSettings, Link, Node
from backend.data.model import APIKeyCredentials, CredentialsMetaInput, User
from backend.executor.run_started import reporting_started_runs
from backend.executor.utils import (
    CRED_ERR_INVALID_PREFIX,
    CRED_ERR_INVALID_TYPE_MISMATCH,
    CRED_ERR_NOT_AVAILABLE_PREFIX,
    CRED_ERR_REQUIRED,
    CRED_ERR_UNKNOWN_PREFIX,
    ExecutionNotRequeuedError,
    _enforce_expert_credential_scope,
    _is_optional_picker,
    _user_timezone,
    _validate_node_input_credentials,
    add_graph_execution,
    is_credential_validation_error_message,
    stop_graph_execution,
    validate_exec,
)
from backend.integrations.credentials_store import (
    DEFAULT_CREDENTIALS,
    RETIRED_SYSTEM_CREDENTIALS,
    CredentialsSnapshot,
    is_system_credential,
    is_system_provider,
)
from backend.util.exceptions import GraphNotInLibraryError
from backend.util.mock import MockObject


@pytest.fixture(autouse=True)
def stub_shared_cache(mocker: MockerFixture):
    redis = mocker.MagicMock()
    redis.get.return_value = None
    redis.getex.return_value = None
    redis.scan_iter.return_value = iter(())
    redis.delete.return_value = 0
    redis.setex.return_value = True
    mocker.patch("backend.util.cache._get_redis", return_value=redis)


@pytest.fixture(autouse=True)
def mock_account_state(mocker: MockerFixture) -> None:
    mocker.patch(
        "backend.api.features.library.db.resolve_unique_library_agent_scope",
        new=mocker.AsyncMock(return_value=("test-org", "test-team")),
    )
    mocker.patch(
        "backend.executor.utils.onboarding_db.increment_onboarding_runs",
        new=mocker.AsyncMock(),
    )
    mocker.patch(
        "backend.executor.utils._spend_approval_required",
        new=mocker.AsyncMock(return_value=None),
    )


def test_parse_execution_output():
    # Test case for basic output
    output = ("result", "value")
    assert parse_execution_output(output, "result") == "value"

    # Test case for list output
    output = ("result", [10, 20, 30])
    assert parse_execution_output(output, "result_$_1") == 20

    # Test case for dict output
    output = ("result", {"key1": "value1", "key2": "value2"})
    assert parse_execution_output(output, "result_#_key1") == "value1"

    # Test case for object output
    class Sample:
        def __init__(self):
            self.attr1 = "value1"
            self.attr2 = "value2"

    output = ("result", Sample())
    assert parse_execution_output(output, "result_@_attr1") == "value1"

    # Test case for nested list output
    output = ("result", [[1, 2], [3, 4]])
    assert parse_execution_output(output, "result_$_0_$_1") == 2
    assert parse_execution_output(output, "result_$_1_$_0") == 3

    # Test case for list containing dict
    output = ("result", [{"key1": "value1"}, {"key2": "value2"}])
    assert parse_execution_output(output, "result_$_0_#_key1") == "value1"
    assert parse_execution_output(output, "result_$_1_#_key2") == "value2"

    # Test case for dict containing list
    output = ("result", {"key1": [1, 2], "key2": [3, 4]})
    assert parse_execution_output(output, "result_#_key1_$_1") == 2
    assert parse_execution_output(output, "result_#_key2_$_0") == 3

    # Test case for complex nested structure
    class NestedSample:
        def __init__(self):
            self.attr1 = [1, 2]
            self.attr2 = {"key": "value"}

    output = ("result", [NestedSample(), {"key": [1, 2]}])
    assert parse_execution_output(output, "result_$_0_@_attr1_$_1") == 2
    assert parse_execution_output(output, "result_$_0_@_attr2_#_key") == "value"
    assert parse_execution_output(output, "result_$_1_#_key_$_0") == 1

    # Test case for non-existent paths
    output = ("result", [1, 2, 3])
    assert parse_execution_output(output, "result_$_5") is None
    assert parse_execution_output(output, "result_#_key") is None
    assert parse_execution_output(output, "result_@_attr") is None
    assert parse_execution_output(output, "wrong_name") is None

    # Test cases for delimiter processing order
    # Test case 1: List -> Dict -> List
    output = ("result", [[{"key": [1, 2]}], [3, 4]])
    assert parse_execution_output(output, "result_$_0_$_0_#_key_$_1") == 2

    # Test case 2: Dict -> List -> Object
    class NestedObj:
        def __init__(self):
            self.value = "nested"

    output = ("result", {"key": [NestedObj(), 2]})
    assert parse_execution_output(output, "result_#_key_$_0_@_value") == "nested"

    # Test case 3: Object -> List -> Dict
    class ParentObj:
        def __init__(self):
            self.items = [{"nested": "value"}]

    output = ("result", ParentObj())
    assert parse_execution_output(output, "result_@_items_$_0_#_nested") == "value"

    # Test case 4: Complex nested structure with all types
    class ComplexObj:
        def __init__(self):
            self.data = [{"items": [{"value": "deep"}]}]

    output = ("result", {"key": [ComplexObj()]})
    assert (
        parse_execution_output(
            output, "result_#_key_$_0_@_data_$_0_#_items_$_0_#_value"
        )
        == "deep"
    )

    # Test case 5: Invalid paths that should return None
    output = ("result", [{"key": [1, 2]}])
    assert parse_execution_output(output, "result_$_0_#_wrong_key") is None
    assert parse_execution_output(output, "result_$_0_#_key_$_5") is None
    assert parse_execution_output(output, "result_$_0_@_attr") is None

    # Test case 6: Mixed delimiter types in wrong order
    output = ("result", {"key": [1, 2]})
    assert (
        parse_execution_output(output, "result_#_key_$_1_@_attr") is None
    )  # Should fail at @_attr
    assert (
        parse_execution_output(output, "result_@_attr_$_0_#_key") is None
    )  # Should fail at @_attr

    # Test case 7: Tool pin routing with matching node ID and pin name
    output = ("tools_^_node123_~_query", "search term")
    assert parse_execution_output(output, "tools", "node123", "query") == "search term"

    # Test case 8: Tool pin routing with node ID mismatch
    output = ("tools_^_node123_~_query", "search term")
    assert parse_execution_output(output, "tools", "node456", "query") is None

    # Test case 9: Tool pin routing with pin name mismatch
    output = ("tools_^_node123_~_query", "search term")
    assert parse_execution_output(output, "tools", "node123", "different_pin") is None

    # Test case 10: Tool pin routing with complex field names
    output = ("tools_^_node789_~_nested_field", {"key": "value"})
    result = parse_execution_output(output, "tools", "node789", "nested_field")
    assert result == {"key": "value"}

    # Test case 11: Tool pin routing missing required parameters should raise error
    output = ("tools_^_node123_~_query", "search term")
    try:
        parse_execution_output(output, "tools", "node123")  # Missing sink_pin_name
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "must be provided for tool pin routing" in str(e)

    # Test case 12: Non-tool pin with similar pattern should use normal logic
    output = ("tools_^_node123_~_query", "search term")
    assert parse_execution_output(output, "different_name", "node123", "query") is None


def test_merge_execution_input():
    # Test case for basic list extraction
    data = {
        "list_$_0": "a",
        "list_$_1": "b",
    }
    result = merge_execution_input(data)
    assert "list" in result
    assert result["list"] == ["a", "b"]

    # Test case for basic dict extraction
    data = {
        "dict_#_key1": "value1",
        "dict_#_key2": "value2",
    }
    result = merge_execution_input(data)
    assert "dict" in result
    assert result["dict"] == {"key1": "value1", "key2": "value2"}

    # Test case for object extraction
    class Sample:
        def __init__(self):
            self.attr1 = None
            self.attr2 = None

    data = {
        "object_@_attr1": "value1",
        "object_@_attr2": "value2",
    }
    result = merge_execution_input(data)
    assert "object" in result
    assert isinstance(result["object"], MockObject)
    assert result["object"].attr1 == "value1"
    assert result["object"].attr2 == "value2"

    # Test case for nested list extraction
    data = {
        "nested_list_$_0_$_0": "a",
        "nested_list_$_0_$_1": "b",
        "nested_list_$_1_$_0": "c",
    }
    result = merge_execution_input(data)
    assert "nested_list" in result
    assert result["nested_list"] == [["a", "b"], ["c"]]

    # Test case for list containing dict
    data = {
        "list_with_dict_$_0_#_key1": "value1",
        "list_with_dict_$_0_#_key2": "value2",
        "list_with_dict_$_1_#_key3": "value3",
    }
    result = merge_execution_input(data)
    assert "list_with_dict" in result
    assert result["list_with_dict"] == [
        {"key1": "value1", "key2": "value2"},
        {"key3": "value3"},
    ]

    # Test case for dict containing list
    data = {
        "dict_with_list_#_key1_$_0": "value1",
        "dict_with_list_#_key1_$_1": "value2",
        "dict_with_list_#_key2_$_0": "value3",
    }
    result = merge_execution_input(data)
    assert "dict_with_list" in result
    assert result["dict_with_list"] == {
        "key1": ["value1", "value2"],
        "key2": ["value3"],
    }

    # Test case for complex nested structure
    data = {
        "complex_$_0_#_key1_$_0": "value1",
        "complex_$_0_#_key1_$_1": "value2",
        "complex_$_0_#_key2_@_attr1": "value3",
        "complex_$_1_#_key3_$_0": "value4",
    }
    result = merge_execution_input(data)
    assert "complex" in result
    assert result["complex"][0]["key1"] == ["value1", "value2"]
    assert isinstance(result["complex"][0]["key2"], MockObject)
    assert result["complex"][0]["key2"].attr1 == "value3"
    assert result["complex"][1]["key3"] == ["value4"]

    # Test case for invalid list index
    data = {"list_$_invalid": "value"}
    with pytest.raises(ValueError, match="index must be an integer"):
        merge_execution_input(data)

    # Test cases for delimiter ordering
    # Test case 1: List -> Dict -> List
    data = {
        "nested_$_0_#_key_$_0": "value1",
        "nested_$_0_#_key_$_1": "value2",
    }
    result = merge_execution_input(data)
    assert "nested" in result
    assert result["nested"][0]["key"] == ["value1", "value2"]

    # Test case 2: Dict -> List -> Object
    data = {
        "nested_#_key_$_0_@_attr": "value1",
        "nested_#_key_$_1_@_attr": "value2",
    }
    result = merge_execution_input(data)
    assert "nested" in result
    assert isinstance(result["nested"]["key"][0], MockObject)
    assert result["nested"]["key"][0].attr == "value1"
    assert result["nested"]["key"][1].attr == "value2"

    # Test case 3: Object -> List -> Dict
    data = {
        "nested_@_items_$_0_#_key": "value1",
        "nested_@_items_$_1_#_key": "value2",
    }
    result = merge_execution_input(data)
    assert "nested" in result
    nested = result["nested"]
    assert isinstance(nested, MockObject)
    items = nested.items
    assert isinstance(items, list)
    assert items[0]["key"] == "value1"
    assert items[1]["key"] == "value2"

    # Test case 4: Complex nested structure with all types
    data = {
        "deep_#_key_$_0_@_data_$_0_#_items_$_0_#_value": "deep_value",
        "deep_#_key_$_0_@_data_$_1_#_items_$_0_#_value": "another_value",
    }
    result = merge_execution_input(data)
    assert "deep" in result
    deep_key = result["deep"]["key"][0]
    assert deep_key is not None
    data0 = getattr(deep_key, "data", None)
    assert isinstance(data0, list)
    # Check items0
    items0 = None
    if len(data0) > 0 and isinstance(data0[0], dict) and "items" in data0[0]:
        items0 = data0[0]["items"]
    assert isinstance(items0, list)
    items0 = cast(list, items0)
    assert len(items0) > 0
    assert isinstance(items0[0], dict)
    assert items0[0]["value"] == "deep_value"  # type: ignore
    # Check items1
    items1 = None
    if len(data0) > 1 and isinstance(data0[1], dict) and "items" in data0[1]:
        items1 = data0[1]["items"]
    assert isinstance(items1, list)
    items1 = cast(list, items1)
    assert len(items1) > 0
    assert isinstance(items1[0], dict)
    assert items1[0]["value"] == "another_value"  # type: ignore

    # Test case 5: Mixed delimiter types in different orders
    # the last one should replace the type
    data = {
        "mixed_$_0_#_key_@_attr": "value1",  # List -> Dict -> Object
        "mixed_#_key_$_0_@_attr": "value2",  # Dict -> List -> Object
        "mixed_@_attr_$_0_#_key": "value3",  # Object -> List -> Dict
    }
    result = merge_execution_input(data)
    assert "mixed" in result
    assert result["mixed"].attr[0]["key"] == "value3"


@pytest.mark.parametrize(
    "linked_pin,conflicting_default,expected",
    [
        ("input_#_a", "input_#_a_$_0", {"a": 42}),
        ("input_#_a_$_0", "input_#_a", {"a": [42]}),
        ("input_#_a", "input_#_a_#_b", {"a": 42}),
        ("input_#_a_#_b", "input_#_a", {"a": {"b": 42}}),
    ],
)
def test_validate_exec_applies_linked_pin_after_all_defaults(
    linked_pin, conflicting_default, expected
):
    link = Link(
        source_id="source", source_name="output", sink_id="sink", sink_name=linked_pin
    )
    node = Node(
        id=link.sink_id,
        block_id=StoreValueBlock().id,
        input_default={linked_pin: 0, conflicting_default: 2},
        input_links=[link],
    )
    data, message = validate_exec(node, {link.sink_name: 42})
    assert data is not None, message
    assert data["input"] == expected


@pytest.mark.parametrize(
    "pin", ["timing_@_duration_minutes", "timing_#_duration_minutes"]
)
def test_validate_exec_sets_a_linked_field_of_an_object_input(pin: str):
    """The builder saves a link into one field of an object as `_@_`; the run passes
    the object as a dict, so that field is set and the typed-in ones are kept."""
    link = Link(source_id="source", source_name="output", sink_id="sink", sink_name=pin)
    timing = {
        "discriminator": "duration_timing",
        "start_datetime": "2025-01-01T09:00:00",
    }
    node = Node(
        id=link.sink_id,
        block_id=GoogleCalendarCreateEventBlock().id,
        input_default={
            "event_title": "Coffee",
            "timing": timing,
            "credentials": {"id": "cred-id", "provider": "google", "type": "oauth2"},
        },
        input_links=[link],
    )

    data, message = validate_exec(node, {pin: 45})

    assert data is not None, message
    assert data["timing"] == {**timing, "duration_minutes": 45}


_PAYLOAD = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "body": {"type": "string"}},
}
_NODE_SCHEMA = {"type": "object", "properties": {"payload": _PAYLOAD}}
_NODE_SCHEMA_WITH_DEFS = {
    "type": "object",
    "properties": {"payload": {"$ref": "#/$defs/Payload"}},
    "$defs": {"Payload": _PAYLOAD},
}


@pytest.mark.parametrize("pin", ["payload_@_title", "payload_#_title"])
@pytest.mark.parametrize(
    "block_id, input_default",
    [
        (
            AgentExecutorBlock().id,
            {"input_schema": _NODE_SCHEMA, "inputs": {"payload": {"body": "typed"}}},
        ),
        (
            MCPToolBlock().id,
            {
                "tool_input_schema": _NODE_SCHEMA,
                "tool_arguments": {"payload": {"body": "typed"}},
            },
        ),
        (
            MCPToolBlock().id,
            {
                "tool_input_schema": _NODE_SCHEMA_WITH_DEFS,
                "tool_arguments": {"payload": {"body": "typed"}},
            },
        ),
    ],
    ids=["sub-agent", "mcp-tool", "mcp-tool-with-defs"],
)
def test_validate_exec_sets_a_linked_field_of_a_node_defined_object_input(
    block_id: str, input_default: dict, pin: str
):
    """A sub-agent's and an MCP tool's inputs are defined by the node, not the block."""
    link = Link(source_id="source", source_name="output", sink_id="sink", sink_name=pin)
    node = Node(
        id=link.sink_id,
        block_id=block_id,
        input_default=input_default,
        input_links=[link],
    )

    data, message = validate_exec(node, {pin: "linked"})

    assert data is not None, message
    assert data["payload"] == {"title": "linked", "body": "typed"}


@pytest.mark.parametrize(
    "tool_input_schema",
    [
        True,
        "not a schema",
        {"properties": ["payload"]},
        {"properties": {"payload": True}},
        {"properties": {"payload": False}},
        {"properties": {"payload": {"$ref": "#/$defs/P"}}, "$defs": {"P": True}},
        {"properties": {"payload": {"type": "object"}}, "$defs": ["P"]},
    ],
)
def test_validate_exec_takes_a_link_into_a_node_schema_that_is_not_an_object(
    tool_input_schema: object,
):
    """JSON Schema allows `true` and `false`, and a node's schema is outside input."""
    link = Link(
        source_id="source",
        source_name="output",
        sink_id="sink",
        sink_name="payload_@_x",
    )
    node = Node(
        id=link.sink_id,
        block_id=MCPToolBlock().id,
        input_default={"tool_input_schema": tool_input_schema},
        input_links=[link],
    )

    data, message = validate_exec(node, {link.sink_name: "linked"})

    assert data is not None, message


def test_validate_exec_keeps_an_attribute_link_into_an_untyped_input():
    link = Link(
        source_id="source",
        source_name="output",
        sink_id="sink",
        sink_name="input_@_name",
    )
    node = Node(id=link.sink_id, block_id=StoreValueBlock().id, input_links=[link])

    data, message = validate_exec(node, {link.sink_name: "value"})

    assert data is not None, message
    assert isinstance(data["input"], MockObject)
    assert data["input"].name == "value"


@pytest.mark.asyncio
async def test_add_graph_execution_is_repeatable(mocker: MockerFixture):
    """
    Verify that calling the function with its own output creates the same execution again.
    """
    from backend.data.execution import GraphExecutionWithNodes
    from backend.data.model import CredentialsMetaInput
    from backend.executor.utils import add_graph_execution
    from backend.integrations.providers import ProviderName

    mocker.patch(
        "backend.api.features.library.db.get_preset",
        new=mocker.AsyncMock(return_value=None),
    )
    mocker.patch(
        "backend.api.features.library.db.resolve_unique_library_agent_scope",
        new=mocker.AsyncMock(return_value=(None, None)),
    )

    # Mock data
    graph_id = "test-graph-id"
    user_id = "test-user-id"
    inputs = {"test_input": "test_value"}
    preset_id = "test-preset-id"
    graph_version = 1
    graph_credentials_inputs = {
        "cred_key": CredentialsMetaInput(
            id="cred-id", provider=ProviderName("test_provider"), type="oauth2"
        )
    }
    nodes_input_masks = {"node1": {"input1": "masked_value"}}

    # Mock the graph object returned by validate_and_construct_node_execution_input
    mock_graph = mocker.MagicMock()
    mock_graph.version = graph_version

    # Mock the starting nodes input and compiled nodes input masks
    starting_nodes_input = [
        ("node1", {"input1": "value1"}),
        ("node2", {"input1": "value2"}),
    ]
    compiled_nodes_input_masks = {"node1": {"input1": "compiled_mask"}}

    # Mock the graph execution object
    mock_graph_exec = mocker.MagicMock(spec=GraphExecutionWithNodes)
    mock_graph_exec.is_dry_run = False
    mock_graph_exec.user_id = "test-user-id"
    mock_graph_exec.graph_id = "test-graph-id"
    mock_graph_exec.credential_inputs = None
    mock_graph_exec.organization_id = None
    mock_graph_exec.expert_id = None
    mock_graph_exec.team_id = None
    mock_graph_exec.id = "execution-id-123"
    mock_graph_exec.node_executions = []  # Add this to avoid AttributeError
    mock_graph_exec.status = ExecutionStatus.QUEUED  # Required for race condition check
    mock_graph_exec.graph_version = graph_version
    mock_graph_exec.to_graph_execution_entry.return_value = mocker.MagicMock()

    # Mock the queue and event bus
    mock_queue = mocker.AsyncMock()
    mock_event_bus = mocker.MagicMock()
    mock_event_bus.publish = mocker.AsyncMock()

    # Setup mocks
    mock_validate = mocker.patch(
        "backend.executor.utils.validate_and_construct_node_execution_input"
    )
    mock_edb = mocker.patch("backend.executor.utils.execution_db")
    mock_prisma = mocker.patch("backend.executor.utils.prisma")
    mock_udb = mocker.patch("backend.executor.utils.user_db")
    mock_gdb = mocker.patch("backend.executor.utils.graph_db")
    mock_get_queue = mocker.patch("backend.executor.utils.get_async_execution_queue")
    mock_get_event_bus = mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus"
    )
    mock_wdb = mocker.patch("backend.executor.utils.workspace_db")
    mocker.patch(
        "backend.executor.utils.onboarding_db.increment_onboarding_runs",
        new=mocker.AsyncMock(),
    )
    mock_workspace = mocker.MagicMock()
    mock_workspace.id = "test-workspace-id"
    mock_wdb.get_or_create_workspace = mocker.AsyncMock(return_value=mock_workspace)

    # Setup mock returns
    # The function returns (graph, starting_nodes_input, compiled_nodes_input_masks, nodes_to_skip)
    nodes_to_skip: set[str] = set()
    mock_validate.return_value = (
        mock_graph,
        starting_nodes_input,
        compiled_nodes_input_masks,
        nodes_to_skip,
    )
    mock_prisma.is_connected.return_value = True
    mock_edb.create_graph_execution = mocker.AsyncMock(return_value=mock_graph_exec)
    mock_edb.update_graph_execution_stats = mocker.AsyncMock(
        return_value=mock_graph_exec
    )
    mock_edb.update_node_execution_status_batch = mocker.AsyncMock()
    # Mock user and settings data
    mock_user = mocker.MagicMock()
    mock_user.timezone = "UTC"
    mock_settings = mocker.MagicMock()
    mock_settings.human_in_the_loop_safe_mode = True

    mock_udb.get_user_by_id = mocker.AsyncMock(return_value=mock_user)
    mock_gdb.get_graph_settings = mocker.AsyncMock(return_value=mock_settings)
    mock_get_queue.return_value = mock_queue
    mock_get_event_bus.return_value = mock_event_bus

    # Call the function - first execution
    result1 = await add_graph_execution(
        graph_id=graph_id,
        user_id=user_id,
        inputs=inputs,
        preset_id=preset_id,
        graph_version=graph_version,
        graph_credentials_inputs=graph_credentials_inputs,
        nodes_input_masks=nodes_input_masks,
    )

    # Store the parameters used in the first call to create_graph_execution,
    # apart from the run's id, minted for each run it starts.
    first_call_kwargs = dict(mock_edb.create_graph_execution.call_args.kwargs)
    first_run_id = first_call_kwargs.pop("graph_exec_id")

    # Verify the create_graph_execution was called with correct parameters
    mock_edb.create_graph_execution.assert_called_once_with(
        user_id=user_id,
        graph_id=graph_id,
        graph_version=mock_graph.version,
        inputs=inputs,
        credential_inputs=graph_credentials_inputs,
        nodes_input_masks=nodes_input_masks,
        starting_nodes_input=starting_nodes_input,
        preset_id=preset_id,
        parent_graph_exec_id=None,
        is_dry_run=False,
        organization_id=None,
        team_id=None,
        expert_id=None,
        trigger_source=ExecutionTrigger.MANUAL,
        trigger_ref=None,
        schedule_id=None,
        webhook_id=None,
        graph_exec_id=first_run_id,
    )
    assert uuid.UUID(first_run_id).version == 4
    mock_gdb.get_graph_settings.assert_awaited_once_with(
        user_id=user_id,
        graph_id=graph_id,
        graph_version=graph_version,
        organization_id=None,
        team_id=None,
    )

    # Set up the graph execution mock to have properties we can extract
    mock_graph_exec.graph_id = graph_id
    mock_graph_exec.user_id = user_id
    mock_graph_exec.graph_version = graph_version
    mock_graph_exec.inputs = inputs
    mock_graph_exec.credential_inputs = graph_credentials_inputs
    mock_graph_exec.nodes_input_masks = nodes_input_masks
    mock_graph_exec.preset_id = preset_id

    # Create a second mock execution for the sanity check
    mock_graph_exec_2 = mocker.MagicMock(spec=GraphExecutionWithNodes)
    mock_graph_exec_2.is_dry_run = False
    mock_graph_exec_2.user_id = "test-user-id"
    mock_graph_exec_2.graph_id = "test-graph-id"
    mock_graph_exec_2.credential_inputs = None
    mock_graph_exec_2.organization_id = None
    mock_graph_exec_2.expert_id = None
    mock_graph_exec_2.team_id = None
    mock_graph_exec_2.id = "execution-id-456"
    mock_graph_exec_2.node_executions = []
    mock_graph_exec_2.status = ExecutionStatus.QUEUED
    mock_graph_exec_2.graph_version = graph_version
    mock_graph_exec_2.to_graph_execution_entry.return_value = mocker.MagicMock()

    # Reset mocks and set up for second call
    mock_edb.create_graph_execution.reset_mock()
    mock_edb.create_graph_execution.return_value = mock_graph_exec_2
    mock_validate.reset_mock()

    # Sanity check: call add_graph_execution with properties from first result
    # This should create the same execution parameters
    result2 = await add_graph_execution(
        graph_id=mock_graph_exec.graph_id,
        user_id=mock_graph_exec.user_id,
        inputs=mock_graph_exec.inputs,
        preset_id=mock_graph_exec.preset_id,
        graph_version=mock_graph_exec.graph_version,
        graph_credentials_inputs=mock_graph_exec.credential_inputs,
        nodes_input_masks=mock_graph_exec.nodes_input_masks,
    )

    # Verify that create_graph_execution was called with identical parameters
    second_call_kwargs = dict(mock_edb.create_graph_execution.call_args.kwargs)
    second_run_id = second_call_kwargs.pop("graph_exec_id")

    # The sanity check: both calls should use identical parameters, but for
    # the id each run is started under: a second run is a second write, not
    # a resend of the first.
    assert first_call_kwargs == second_call_kwargs
    assert second_run_id != first_run_id

    # Both executions should succeed (though they create different objects)
    assert result1 == mock_graph_exec
    assert result2 == mock_graph_exec_2


# ============================================================================
# Regression test: RPC layer returns typed User model, not raw dict
# ============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("user_timezone", ["Asia/Tokyo", "not-set"])
async def test_add_graph_execution_via_rpc_returns_typed_user(
    mocker: MockerFixture, user_timezone: str
):
    """
    Regression test: `add_graph_execution` accesses `user.timezone` on the User
    returned by `get_user_by_id`. This test verifies the downstream code path
    completes without AttributeError when `get_user_by_id` returns a proper typed
    User model. Note: the mock returns a User directly — _get_return deserialization
    is not exercised here; see TestGetReturn in util/service_test.py for that.
    """
    graph_id = "test-graph-id"
    user_id = "test-user-id"

    mock_graph = mocker.MagicMock()
    mock_graph.version = 1

    mock_graph_exec = mocker.MagicMock(spec=GraphExecutionWithNodes)

    mock_graph_exec.is_dry_run = False
    mock_graph_exec.user_id = "test-user-id"
    mock_graph_exec.graph_id = "test-graph-id"
    mock_graph_exec.credential_inputs = None
    mock_graph_exec.organization_id = None
    mock_graph_exec.expert_id = None
    mock_graph_exec.team_id = None
    mock_graph_exec.id = "exec-id-rpc"
    mock_graph_exec.node_executions = []
    mock_graph_exec.status = ExecutionStatus.QUEUED
    mock_graph_exec.graph_version = 1
    mock_graph_exec.to_graph_execution_entry.return_value = mocker.MagicMock()

    mock_queue = mocker.AsyncMock()
    mock_event_bus = mocker.MagicMock()
    mock_event_bus.publish = mocker.AsyncMock()

    mock_validate = mocker.patch(
        "backend.executor.utils.validate_and_construct_node_execution_input"
    )
    mock_validate.return_value = (mock_graph, [], {}, set())

    mock_prisma = mocker.patch("backend.executor.utils.prisma")
    mock_prisma.is_connected.return_value = (
        False  # prisma not connected: uses RPC path instead
    )

    # The RPC layer (_get_return) deserializes JSON dicts into typed Pydantic models.
    # The mock simulates what add_graph_execution receives after that deserialization:
    # a proper User model, not a raw dict.
    mock_user = User(
        id=user_id,
        email="test@example.com",
        name=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        stripe_customer_id=None,
        top_up_config=None,
        timezone=user_timezone,
    )

    mock_db_client = mocker.MagicMock()
    mock_db_client.get_user_by_id = mocker.AsyncMock(return_value=mock_user)
    mock_db_client.get_graph_settings = mocker.AsyncMock(
        return_value=mocker.MagicMock(human_in_the_loop_safe_mode=False)
    )
    mock_db_client.create_graph_execution = mocker.AsyncMock(
        return_value=mock_graph_exec
    )
    mock_db_client.update_graph_execution_stats = mocker.AsyncMock(
        return_value=mock_graph_exec
    )
    mock_db_client.update_node_execution_status_batch = mocker.AsyncMock()
    mock_workspace = mocker.MagicMock()
    mock_workspace.id = "ws-id"
    mock_db_client.get_or_create_workspace = mocker.AsyncMock(
        return_value=mock_workspace
    )
    mock_db_client.increment_onboarding_runs = mocker.AsyncMock()
    mock_db_client.resolve_unique_library_agent_scope = mocker.AsyncMock(
        return_value=("org-rpc", "team-rpc")
    )
    # The runner belongs to the org/team the run is given.
    mock_db_client.resolve_member_tenancy = mocker.AsyncMock(
        side_effect=lambda user_id, org_id, team_id: (org_id, team_id)
    )

    mocker.patch(
        "backend.executor.utils.get_database_manager_async_client",
        return_value=mock_db_client,
    )
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue", return_value=mock_queue
    )
    mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus",
        return_value=mock_event_bus,
    )

    # Must not raise AttributeError: 'dict' object has no attribute 'timezone'
    result = await add_graph_execution(
        graph_id=graph_id,
        user_id=user_id,
    )
    assert result == mock_graph_exec
    context = mock_graph_exec.to_graph_execution_entry.call_args.kwargs[
        "execution_context"
    ]
    assert context.user_timezone == user_timezone


@pytest.mark.asyncio
async def test_add_graph_execution_resolves_unique_scope_before_validation_via_rpc(
    mocker: MockerFixture,
):
    """In the scheduler/executor process (no direct prisma), the born-tenanted
    fallback must resolve tenancy through the DB-manager RPC client — NOT the
    direct prisma client, which would fail there and silently no-op, leaving
    scheduled executions (the primary leak source) untenanted."""
    mock_graph = mocker.MagicMock()
    mock_graph.version = 1

    mock_graph_exec = mocker.MagicMock(spec=GraphExecutionWithNodes)

    mock_graph_exec.is_dry_run = False
    mock_graph_exec.user_id = "test-user-id"
    mock_graph_exec.graph_id = "test-graph-id"
    mock_graph_exec.credential_inputs = None
    mock_graph_exec.organization_id = "org-rpc"
    mock_graph_exec.expert_id = None
    mock_graph_exec.team_id = "team-rpc"
    mock_graph_exec.expert_id = None
    mock_graph_exec.id = "exec-id-rpc"
    mock_graph_exec.node_executions = []
    mock_graph_exec.status = ExecutionStatus.QUEUED
    mock_graph_exec.graph_version = 1
    mock_graph_exec.to_graph_execution_entry.return_value = mocker.MagicMock()

    mock_validate = mocker.patch(
        "backend.executor.utils.validate_and_construct_node_execution_input",
        return_value=(mock_graph, [], {}, set()),
    )
    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = False

    mock_user = User(
        id="sched-user",
        email="sched@example.com",
        name=None,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        stripe_customer_id=None,
        top_up_config=None,
        timezone="UTC",
    )
    mock_db_client = mocker.MagicMock()
    mock_db_client.get_user_by_id = mocker.AsyncMock(return_value=mock_user)
    mock_db_client.get_graph_settings = mocker.AsyncMock(
        return_value=mocker.MagicMock(human_in_the_loop_safe_mode=False)
    )
    mock_db_client.create_graph_execution = mocker.AsyncMock(
        return_value=mock_graph_exec
    )
    mock_db_client.update_graph_execution_stats = mocker.AsyncMock(
        return_value=mock_graph_exec
    )
    mock_db_client.update_node_execution_status_batch = mocker.AsyncMock()
    mock_db_client.get_or_create_workspace = mocker.AsyncMock(
        return_value=mocker.MagicMock(id="ws-id")
    )
    mock_db_client.increment_onboarding_runs = mocker.AsyncMock()
    # The RPC resolver (runs in the DB-manager process, which HAS prisma).
    mock_rpc_resolve = mocker.AsyncMock(return_value=("org-rpc", "team-rpc"))
    mock_db_client.resolve_unique_library_agent_scope = mock_rpc_resolve
    # The runner belongs to the org/team the run is given.
    mock_db_client.resolve_member_tenancy = mocker.AsyncMock(
        side_effect=lambda user_id, org_id, team_id: (org_id, team_id)
    )

    mocker.patch(
        "backend.executor.utils.get_database_manager_async_client",
        return_value=mock_db_client,
    )
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        return_value=mocker.AsyncMock(),
    )
    mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus",
        return_value=mocker.MagicMock(publish=mocker.AsyncMock()),
    )

    await add_graph_execution(graph_id="g", user_id="sched-user")

    mock_rpc_resolve.assert_awaited_once_with("sched-user", "g", None)
    validate_kwargs = mock_validate.await_args.kwargs
    assert validate_kwargs["organization_id"] == "org-rpc"
    assert validate_kwargs["team_id_restriction"] == "team-rpc"
    create_kwargs = mock_db_client.create_graph_execution.call_args.kwargs
    assert create_kwargs["organization_id"] == "org-rpc"
    assert create_kwargs["team_id"] == "team-rpc"


@pytest.mark.asyncio
async def test_add_graph_execution_rejects_ambiguous_legacy_scope_before_validation(
    mocker: MockerFixture,
):
    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = False
    mock_db_client = mocker.MagicMock()
    mock_db_client.resolve_unique_library_agent_scope = mocker.AsyncMock(
        return_value=None
    )
    mocker.patch(
        "backend.executor.utils.get_database_manager_async_client",
        return_value=mock_db_client,
    )
    validate = mocker.patch(
        "backend.executor.utils.validate_and_construct_node_execution_input"
    )

    with pytest.raises(GraphNotInLibraryError):
        await add_graph_execution(graph_id="graph-in-team-a-and-b", user_id="user-1")

    validate.assert_not_awaited()


# ============================================================================
# Tests for Optional Credentials Feature
# ============================================================================


@pytest.mark.asyncio
async def test_validate_node_input_credentials_returns_nodes_to_skip(
    mocker: MockerFixture,
):
    """
    Test that _validate_node_input_credentials returns nodes_to_skip set
    for nodes with credentials_optional=True and missing credentials.
    """
    from backend.executor.utils import _validate_node_input_credentials

    # Create a mock node with credentials_optional=True
    mock_node = mocker.MagicMock()
    mock_node.id = "node-with-optional-creds"
    mock_node.credentials_optional = True
    mock_node.input_default = {}  # No credentials configured

    # Create a mock block with credentials field
    mock_block = mocker.MagicMock()
    mock_credentials_field_type = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {
        "credentials": mock_credentials_field_type
    }
    mock_block.input_schema.get_credentials_fields_info.return_value = {
        "credentials": mocker.Mock(credential_reference_only=False)
    }
    mock_block.input_schema.get_required_fields.return_value = {"credentials"}
    mock_node.block = mock_block

    # Create mock graph
    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    # Call the function
    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="test-user-id",
        nodes_input_masks=None,
    )

    # Optional-creds + missing => skip the node (don't run it with None creds)
    # and don't record an error. This contract is relied on by the executor
    # which would otherwise try to run a block whose credentials never
    # arrived.
    assert mock_node.id in nodes_to_skip
    assert mock_node.id not in errors


@pytest.mark.asyncio
async def test_validate_node_input_credentials_required_missing_creds_error(
    mocker: MockerFixture,
):
    """
    Test that _validate_node_input_credentials returns errors
    for nodes with credentials_optional=False and missing credentials.
    """
    from backend.executor.utils import _validate_node_input_credentials

    # Create a mock node with credentials_optional=False (required)
    mock_node = mocker.MagicMock()
    mock_node.id = "node-with-required-creds"
    mock_node.credentials_optional = False
    mock_node.input_default = {}  # No credentials configured

    # Create a mock block with credentials field
    mock_block = mocker.MagicMock()
    mock_credentials_field_type = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {
        "credentials": mock_credentials_field_type
    }
    mock_block.input_schema.get_credentials_fields_info.return_value = {
        "credentials": mocker.Mock(credential_reference_only=False)
    }
    mock_block.input_schema.get_required_fields.return_value = {"credentials"}
    mock_node.block = mock_block

    # Create mock graph
    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    # Call the function
    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="test-user-id",
        nodes_input_masks=None,
    )

    # Node should be in errors, not in nodes_to_skip
    assert mock_node.id in errors
    assert "credentials" in errors[mock_node.id]
    assert "required" in errors[mock_node.id]["credentials"].lower()
    assert mock_node.id not in nodes_to_skip


@pytest.mark.asyncio
async def test_validate_graph_with_credentials_returns_nodes_to_skip(
    mocker: MockerFixture,
):
    """
    Test that validate_graph_with_credentials returns nodes_to_skip set
    from _validate_node_input_credentials.
    """
    from backend.executor.utils import validate_graph_with_credentials

    # Mock _validate_node_input_credentials to return specific values
    mock_validate = mocker.patch(
        "backend.executor.utils._validate_node_input_credentials"
    )
    expected_errors = {"node1": {"field": "error"}}
    expected_nodes_to_skip = {"node2", "node3"}
    mock_validate.return_value = (expected_errors, expected_nodes_to_skip)

    # Mock GraphModel with validate_graph_get_errors method
    mock_graph = mocker.MagicMock()
    mock_graph.validate_graph_get_errors.return_value = {}

    # Call the function
    errors, nodes_to_skip = await validate_graph_with_credentials(
        graph=mock_graph,
        user_id="test-user-id",
        nodes_input_masks=None,
    )

    # Verify nodes_to_skip is passed through
    assert nodes_to_skip == expected_nodes_to_skip
    assert "node1" in errors


@pytest.mark.asyncio
async def test_add_graph_execution_with_nodes_to_skip(mocker: MockerFixture):
    """
    Test that add_graph_execution properly passes nodes_to_skip
    to the graph execution entry.
    """
    from backend.data.execution import GraphExecutionWithNodes
    from backend.executor.utils import add_graph_execution

    # Mock data
    graph_id = "test-graph-id"
    user_id = "test-user-id"
    inputs = {"test_input": "test_value"}
    graph_version = 1

    # Mock the graph object
    mock_graph = mocker.MagicMock()
    mock_graph.version = graph_version

    # Starting nodes and masks
    starting_nodes_input = [("node1", {"input1": "value1"})]
    compiled_nodes_input_masks = {}
    nodes_to_skip = {"skipped-node-1", "skipped-node-2"}

    # Mock the graph execution object
    mock_graph_exec = mocker.MagicMock(spec=GraphExecutionWithNodes)
    mock_graph_exec.is_dry_run = False
    mock_graph_exec.user_id = "test-user-id"
    mock_graph_exec.graph_id = "test-graph-id"
    mock_graph_exec.credential_inputs = None
    mock_graph_exec.organization_id = None
    mock_graph_exec.expert_id = None
    mock_graph_exec.team_id = None
    mock_graph_exec.id = "execution-id-123"
    mock_graph_exec.node_executions = []
    mock_graph_exec.status = ExecutionStatus.QUEUED  # Required for race condition check
    mock_graph_exec.graph_version = graph_version

    # Track what's passed to to_graph_execution_entry
    captured_kwargs = {}

    def capture_to_entry(**kwargs):
        captured_kwargs.update(kwargs)
        return mocker.MagicMock()

    mock_graph_exec.to_graph_execution_entry.side_effect = capture_to_entry

    # Setup mocks
    mock_validate = mocker.patch(
        "backend.executor.utils.validate_and_construct_node_execution_input"
    )
    mock_edb = mocker.patch("backend.executor.utils.execution_db")
    mock_prisma = mocker.patch("backend.executor.utils.prisma")
    mock_udb = mocker.patch("backend.executor.utils.user_db")
    mock_gdb = mocker.patch("backend.executor.utils.graph_db")
    mock_get_queue = mocker.patch("backend.executor.utils.get_async_execution_queue")
    mock_get_event_bus = mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus"
    )
    mock_wdb = mocker.patch("backend.executor.utils.workspace_db")
    mock_workspace = mocker.MagicMock()
    mock_workspace.id = "test-workspace-id"
    mock_wdb.get_or_create_workspace = mocker.AsyncMock(return_value=mock_workspace)

    # Setup returns - include nodes_to_skip in the tuple
    mock_validate.return_value = (
        mock_graph,
        starting_nodes_input,
        compiled_nodes_input_masks,
        nodes_to_skip,  # This should be passed through
    )
    mock_prisma.is_connected.return_value = True
    mock_edb.create_graph_execution = mocker.AsyncMock(return_value=mock_graph_exec)
    mock_edb.update_graph_execution_stats = mocker.AsyncMock(
        return_value=mock_graph_exec
    )
    mock_edb.update_node_execution_status_batch = mocker.AsyncMock()

    mock_user = mocker.MagicMock()
    mock_user.timezone = "UTC"
    mock_settings = mocker.MagicMock()
    mock_settings.human_in_the_loop_safe_mode = True

    mock_udb.get_user_by_id = mocker.AsyncMock(return_value=mock_user)
    mock_gdb.get_graph_settings = mocker.AsyncMock(return_value=mock_settings)
    mock_get_queue.return_value = mocker.AsyncMock()
    mock_get_event_bus.return_value = mocker.MagicMock(publish=mocker.AsyncMock())

    # Call the function
    await add_graph_execution(
        graph_id=graph_id,
        user_id=user_id,
        inputs=inputs,
        graph_version=graph_version,
        organization_id="org-1",
        team_id="team-1",
    )

    # Verify nodes_to_skip was passed to to_graph_execution_entry
    assert "nodes_to_skip" in captured_kwargs
    assert captured_kwargs["nodes_to_skip"] == nodes_to_skip

    # Verify workspace_id is set in the execution context
    assert "execution_context" in captured_kwargs
    assert captured_kwargs["execution_context"].workspace_id == "test-workspace-id"

    # Regression: org/team must reach the RUNTIME ExecutionContext (not just
    # the DB row) — billing and nested sub-graph runs read org from here.
    assert captured_kwargs["execution_context"].organization_id == "org-1"
    assert captured_kwargs["execution_context"].team_id == "team-1"


@pytest.mark.asyncio
async def test_add_graph_execution_resume_backfills_org_from_row(mocker: MockerFixture):
    """On resume (graph_exec_id set), a caller-supplied ExecutionContext built
    without org/team (e.g. review-resume, admin-requeue) must be backfilled
    from the persisted execution row so the resumed run isn't tenant-blind."""
    from backend.data.execution import ExecutionContext, GraphExecutionWithNodes
    from backend.executor.utils import add_graph_execution

    # Existing row carries org/team; the resume caller's context does not.
    mock_graph_exec = mocker.MagicMock(spec=GraphExecutionWithNodes)
    mock_graph_exec.is_dry_run = False
    mock_graph_exec.user_id = "test-user-id"
    mock_graph_exec.graph_id = "test-graph-id"
    mock_graph_exec.credential_inputs = None
    mock_graph_exec.id = "exec-resume-1"
    mock_graph_exec.graph_id = "test-graph-id"
    mock_graph_exec.node_executions = []
    mock_graph_exec.status = ExecutionStatus.QUEUED
    mock_graph_exec.graph_version = 1
    mock_graph_exec.nodes_input_masks = {}
    mock_graph_exec.organization_id = "org-row"
    mock_graph_exec.trigger_source = None
    mock_graph_exec.expert_id = None
    mock_graph_exec.team_id = "team-row"
    mock_graph_exec.parent_execution_id = None

    captured_kwargs: dict = {}

    def capture_to_entry(**kwargs):
        captured_kwargs.update(kwargs)
        return mocker.MagicMock()

    mock_graph_exec.to_graph_execution_entry.side_effect = capture_to_entry

    mock_edb = mocker.patch("backend.executor.utils.execution_db")
    mock_prisma = mocker.patch("backend.executor.utils.prisma")
    mock_get_queue = mocker.patch("backend.executor.utils.get_async_execution_queue")
    mock_get_event_bus = mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus"
    )
    mock_prisma.is_connected.return_value = True
    mock_edb.get_graph_execution = mocker.AsyncMock(return_value=mock_graph_exec)
    mock_edb.get_started_safe_mode = mocker.AsyncMock(return_value=None)
    mock_edb.update_graph_execution_stats = mocker.AsyncMock(
        return_value=mock_graph_exec
    )
    mock_edb.update_node_execution_status_batch = mocker.AsyncMock()
    mocker.patch("backend.executor.utils.onboarding_db").increment_onboarding_runs = (
        mocker.AsyncMock()
    )
    mock_get_queue.return_value = mocker.AsyncMock()
    mock_get_event_bus.return_value = mocker.MagicMock(publish=mocker.AsyncMock())

    # Resume must backfill tenancy from the row, never re-resolve a default —
    # re-resolving could re-tenant an existing row under a different org.
    mock_get_default_team = mocker.patch(
        "backend.api.features.orgs.db.get_user_default_team",
        new=mocker.AsyncMock(return_value=(None, None)),
    )

    # Caller-supplied context with NO org/team (the bug condition).
    resume_ctx = ExecutionContext(user_id="test-user-id", workspace_id="ws-1")
    assert resume_ctx.organization_id is None

    await add_graph_execution(
        graph_id="test-graph-id",
        user_id="test-user-id",
        graph_exec_id="exec-resume-1",
        execution_context=resume_ctx,
    )

    assert captured_kwargs["execution_context"].organization_id == "org-row"
    assert captured_kwargs["execution_context"].team_id == "team-row"
    # The "CREATE path only" invariant: resume never consults the resolver.
    mock_get_default_team.assert_not_called()


@pytest.mark.asyncio
async def test_stop_graph_execution_in_review_status_cancels_pending_reviews(
    mocker: MockerFixture,
):
    """Test that stopping an execution in REVIEW status cancels pending reviews."""
    from backend.data.execution import ExecutionStatus, GraphExecutionMeta
    from backend.executor.utils import stop_graph_execution

    user_id = "test-user"
    graph_exec_id = "test-exec-123"

    # Mock graph execution in REVIEW status
    mock_graph_exec = mocker.MagicMock(spec=GraphExecutionMeta)
    mock_graph_exec.id = graph_exec_id
    mock_graph_exec.status = ExecutionStatus.REVIEW

    # Mock dependencies
    mock_get_queue = mocker.patch("backend.executor.utils.get_async_execution_queue")
    mock_queue_client = mocker.AsyncMock()
    mock_get_queue.return_value = mock_queue_client

    mock_prisma = mocker.patch("backend.executor.utils.prisma")
    mock_prisma.is_connected.return_value = True

    mock_human_review_db = mocker.patch("backend.executor.utils.human_review_db")
    mock_human_review_db.cancel_pending_reviews_for_execution = mocker.AsyncMock(
        return_value=2  # 2 reviews cancelled
    )

    mock_execution_db = mocker.patch("backend.executor.utils.execution_db")
    mock_execution_db.get_graph_execution_status = mocker.AsyncMock(
        return_value=ExecutionStatus.REVIEW
    )
    mock_execution_db.get_graph_execution_meta = mocker.AsyncMock(
        return_value=mock_graph_exec
    )
    mock_execution_db.update_graph_execution_status = mocker.AsyncMock(
        return_value=True
    )

    mock_get_event_bus = mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus"
    )
    mock_event_bus = mocker.MagicMock()
    mock_event_bus.publish = mocker.AsyncMock()
    mock_get_event_bus.return_value = mock_event_bus

    mock_get_child_executions = mocker.patch(
        "backend.executor.utils._get_unfinished_child_execution_ids"
    )
    mock_get_child_executions.return_value = []  # No children

    # Call stop_graph_execution with timeout to allow status check
    await stop_graph_execution(
        user_id=user_id,
        graph_exec_id=graph_exec_id,
        wait_timeout=1.0,  # Wait to allow status check
        cascade=True,
    )

    # Verify pending reviews were cancelled
    mock_human_review_db.cancel_pending_reviews_for_execution.assert_called_once_with(
        graph_exec_id, user_id
    )

    # Verify execution status was updated to TERMINATED
    mock_execution_db.update_graph_execution_status.assert_awaited_once_with(
        graph_exec_id=graph_exec_id, status=ExecutionStatus.TERMINATED
    )


@pytest.mark.asyncio
async def test_stop_graph_execution_rejects_before_any_cancel_side_effect(mocker):
    from backend.executor.utils import stop_graph_execution
    from backend.util.exceptions import NotFoundError

    mock_prisma = mocker.patch("backend.executor.utils.prisma")
    mock_prisma.is_connected.return_value = True
    mock_execution_db = mocker.patch("backend.executor.utils.execution_db")
    mock_execution_db.get_graph_execution_meta = mocker.AsyncMock(return_value=None)
    mock_get_queue = mocker.patch("backend.executor.utils.get_async_execution_queue")
    mock_get_children = mocker.patch(
        "backend.executor.utils._get_unfinished_child_execution_ids"
    )

    with pytest.raises(NotFoundError, match="Graph execution #foreign-exec not found"):
        await stop_graph_execution(
            user_id="caller",
            graph_exec_id="foreign-exec",
            wait_timeout=0,
            cascade=True,
        )

    mock_get_queue.assert_not_awaited()
    mock_get_children.assert_not_awaited()


@pytest.mark.asyncio
async def test_stop_graph_execution_with_database_manager_when_prisma_disconnected(
    mocker: MockerFixture,
):
    """Test that stop uses database manager when Prisma is not connected."""
    from backend.data.execution import ExecutionStatus, GraphExecutionMeta
    from backend.executor.utils import stop_graph_execution

    user_id = "test-user"
    graph_exec_id = "test-exec-456"

    # Mock graph execution in REVIEW status
    mock_graph_exec = mocker.MagicMock(spec=GraphExecutionMeta)
    mock_graph_exec.id = graph_exec_id
    mock_graph_exec.status = ExecutionStatus.REVIEW

    # Mock dependencies
    mock_get_queue = mocker.patch("backend.executor.utils.get_async_execution_queue")
    mock_queue_client = mocker.AsyncMock()
    mock_get_queue.return_value = mock_queue_client

    # Prisma is NOT connected
    mock_prisma = mocker.patch("backend.executor.utils.prisma")
    mock_prisma.is_connected.return_value = False

    # Mock database manager client
    mock_get_db_manager = mocker.patch(
        "backend.executor.utils.get_database_manager_async_client"
    )
    mock_db_manager = mocker.AsyncMock()
    mock_db_manager.get_graph_execution_status = mocker.AsyncMock(
        return_value=ExecutionStatus.REVIEW
    )
    mock_db_manager.get_graph_execution_meta = mocker.AsyncMock(
        return_value=mock_graph_exec
    )
    mock_db_manager.cancel_pending_reviews_for_execution = mocker.AsyncMock(
        return_value=3  # 3 reviews cancelled
    )
    mock_db_manager.update_graph_execution_status = mocker.AsyncMock(return_value=True)
    mock_get_db_manager.return_value = mock_db_manager

    mock_get_event_bus = mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus"
    )
    mock_event_bus = mocker.MagicMock()
    mock_event_bus.publish = mocker.AsyncMock()
    mock_get_event_bus.return_value = mock_event_bus

    mock_get_child_executions = mocker.patch(
        "backend.executor.utils._get_unfinished_child_execution_ids"
    )
    mock_get_child_executions.return_value = []  # No children

    # Call stop_graph_execution with timeout
    await stop_graph_execution(
        user_id=user_id,
        graph_exec_id=graph_exec_id,
        wait_timeout=1.0,
        cascade=True,
    )

    # Verify database manager was used for cancel_pending_reviews
    mock_db_manager.cancel_pending_reviews_for_execution.assert_called_once_with(
        graph_exec_id, user_id
    )

    # Verify execution status was updated via database manager
    mock_db_manager.update_graph_execution_status.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_stop_waits_on_the_status_alone(mocker: MockerFixture):
    """However long the wait, a stop reads the run's whole row twice: once to
    refuse a run its user can't see, before any cancel, and once for the event
    it publishes when the run has ended."""
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        return_value=mocker.AsyncMock(),
    )
    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    execution_store = mocker.patch("backend.executor.utils.execution_db")
    execution_store.get_graph_execution_status = mocker.AsyncMock(
        side_effect=[
            ExecutionStatus.RUNNING,
            ExecutionStatus.RUNNING,
            ExecutionStatus.TERMINATED,
        ]
    )
    ended = mocker.MagicMock(spec=GraphExecutionMeta)
    execution_store.get_graph_execution_meta = mocker.AsyncMock(return_value=ended)
    event_bus = mocker.MagicMock(publish=mocker.AsyncMock())
    mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus",
        return_value=event_bus,
    )

    await stop_graph_execution(
        user_id="test-user", graph_exec_id="run-1", wait_timeout=10.0, cascade=False
    )

    assert execution_store.get_graph_execution_status.await_count == 3
    assert execution_store.get_graph_execution_meta.await_args_list == [
        mocker.call(execution_id="run-1", user_id="test-user"),
        mocker.call(execution_id="run-1", user_id="test-user", include_deleted=True),
    ]
    event_bus.publish.assert_awaited_once_with(ended)


@pytest.mark.asyncio
async def test_a_run_the_stop_ends_itself_is_published_as_terminated(
    mocker: MockerFixture,
):
    """The event is read after the write, so the page and a waiting block see
    the run TERMINATED."""
    stored = {"status": ExecutionStatus.QUEUED}
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        return_value=mocker.AsyncMock(),
    )
    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    store = mocker.patch("backend.executor.utils.execution_db")
    store.get_graph_execution_status = mocker.AsyncMock(
        side_effect=lambda **_: stored["status"]
    )

    def write(*, graph_exec_id: str, status: ExecutionStatus) -> bool:
        stored["status"] = status
        return True

    def read(**_) -> GraphExecutionMeta:
        run = mocker.MagicMock(spec=GraphExecutionMeta)
        run.status = stored["status"]
        return run

    store.update_graph_execution_status = mocker.AsyncMock(side_effect=write)
    store.get_graph_execution_meta = mocker.AsyncMock(side_effect=read)
    bus = mocker.patch("backend.executor.utils.get_async_execution_event_bus")
    bus.return_value.publish = mocker.AsyncMock()

    await stop_graph_execution(user_id="u", graph_exec_id="run-1", cascade=False)

    bus.return_value.publish.assert_awaited_once()
    assert bus.return_value.publish.await_args.args[0].status == (
        ExecutionStatus.TERMINATED
    )


@pytest.mark.asyncio
async def test_a_run_resumed_before_the_event_read_is_published_as_stopped(
    mocker: MockerFixture,
):
    """A resume can queue a stopped run again under the same ID before the stop
    reads it for its event; the event still reports the stop."""
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        return_value=mocker.AsyncMock(),
    )
    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    store = mocker.patch("backend.executor.utils.execution_db")
    store.get_graph_execution_status = mocker.AsyncMock(
        return_value=ExecutionStatus.QUEUED
    )
    store.update_graph_execution_status = mocker.AsyncMock(return_value=True)
    resumed = mocker.MagicMock(spec=GraphExecutionMeta)
    resumed.status = ExecutionStatus.QUEUED
    store.get_graph_execution_meta = mocker.AsyncMock(return_value=resumed)
    bus = mocker.patch("backend.executor.utils.get_async_execution_event_bus")
    bus.return_value.publish = mocker.AsyncMock()

    await stop_graph_execution(user_id="u", graph_exec_id="run-1", cascade=False)

    bus.return_value.publish.assert_awaited_once()
    assert bus.return_value.publish.await_args.args[0].status == (
        ExecutionStatus.TERMINATED
    )


@pytest.mark.asyncio
async def test_a_run_that_ends_before_the_stops_write_is_published_as_it_ended(
    mocker: MockerFixture,
):
    """The stop's write is refused once the run has ended on its own; the event
    then reports how it ended."""
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        return_value=mocker.AsyncMock(),
    )
    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    store = mocker.patch("backend.executor.utils.execution_db")
    reads = iter([ExecutionStatus.QUEUED, ExecutionStatus.COMPLETED])
    store.get_graph_execution_status = mocker.AsyncMock(
        side_effect=lambda **_: next(reads)
    )
    store.update_graph_execution_status = mocker.AsyncMock(return_value=False)
    completed = mocker.MagicMock(spec=GraphExecutionMeta)
    completed.status = ExecutionStatus.COMPLETED
    store.get_graph_execution_meta = mocker.AsyncMock(return_value=completed)
    bus = mocker.patch("backend.executor.utils.get_async_execution_event_bus")
    bus.return_value.publish = mocker.AsyncMock()

    await stop_graph_execution(user_id="u", graph_exec_id="run-1", cascade=False)

    bus.return_value.publish.assert_awaited_once()
    assert bus.return_value.publish.await_args.args[0].status == (
        ExecutionStatus.COMPLETED
    )


@pytest.mark.asyncio
async def test_stop_graph_execution_cascades_to_child_with_reviews(
    mocker: MockerFixture,
):
    """Test that stopping parent execution cascades to children and cancels their reviews."""
    from backend.data.execution import ExecutionStatus, GraphExecutionMeta
    from backend.executor.utils import stop_graph_execution

    user_id = "test-user"
    parent_exec_id = "parent-exec"
    child_exec_id = "child-exec"

    # Mock parent execution in RUNNING status
    mock_parent_exec = mocker.MagicMock(spec=GraphExecutionMeta)
    mock_parent_exec.id = parent_exec_id
    mock_parent_exec.status = ExecutionStatus.RUNNING

    # Mock child execution in REVIEW status
    mock_child_exec = mocker.MagicMock(spec=GraphExecutionMeta)
    mock_child_exec.id = child_exec_id
    mock_child_exec.status = ExecutionStatus.REVIEW

    # Mock dependencies
    mock_get_queue = mocker.patch("backend.executor.utils.get_async_execution_queue")
    mock_queue_client = mocker.AsyncMock()
    mock_get_queue.return_value = mock_queue_client

    mock_prisma = mocker.patch("backend.executor.utils.prisma")
    mock_prisma.is_connected.return_value = True

    mock_human_review_db = mocker.patch("backend.executor.utils.human_review_db")
    mock_human_review_db.cancel_pending_reviews_for_execution = mocker.AsyncMock(
        return_value=1  # 1 child review cancelled
    )

    # Mock execution_db to return different status based on which execution is queried
    mock_execution_db = mocker.patch("backend.executor.utils.execution_db")

    # Track call count to simulate status transition
    call_count = {"count": 0}

    async def get_exec_status_side_effect(user_id, execution_id):
        call_count["count"] += 1
        if execution_id == parent_exec_id:
            # After a few calls (child processing happens), transition parent to TERMINATED
            # This simulates the executor service processing the stop request
            if call_count["count"] > 3:
                mock_parent_exec.status = ExecutionStatus.TERMINATED
            return mock_parent_exec.status
        elif execution_id == child_exec_id:
            return mock_child_exec.status
        return None

    mock_execution_db.get_graph_execution_status = mocker.AsyncMock(
        side_effect=get_exec_status_side_effect
    )
    mock_execution_db.get_graph_execution_meta = mocker.AsyncMock(
        side_effect=lambda execution_id, user_id, **_: {
            parent_exec_id: mock_parent_exec,
            child_exec_id: mock_child_exec,
        }.get(execution_id)
    )
    mock_execution_db.update_graph_execution_status = mocker.AsyncMock(
        return_value=True
    )

    mock_get_event_bus = mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus"
    )
    mock_event_bus = mocker.MagicMock()
    mock_event_bus.publish = mocker.AsyncMock()
    mock_get_event_bus.return_value = mock_event_bus

    # Mock the child lookup to return the child
    mock_get_child_executions = mocker.patch(
        "backend.executor.utils._get_unfinished_child_execution_ids"
    )

    def get_children_side_effect(parent_id):
        if parent_id == parent_exec_id:
            return [child_exec_id]
        return []

    mock_get_child_executions.side_effect = get_children_side_effect

    # Call stop_graph_execution on parent with cascade=True
    await stop_graph_execution(
        user_id=user_id,
        graph_exec_id=parent_exec_id,
        wait_timeout=1.0,
        cascade=True,
    )

    # Verify child reviews were cancelled
    mock_human_review_db.cancel_pending_reviews_for_execution.assert_called_once_with(
        child_exec_id, user_id
    )

    # Verify both parent and child status updates
    assert mock_execution_db.update_graph_execution_status.call_count >= 1


@pytest.fixture
def child_stops(mocker: MockerFixture):
    """A parent run with 12 unfinished children (no grandchildren), whose
    cancels are recorded with how many are in flight at once."""
    from backend.data.execution import ExecutionStatus
    from backend.executor import utils

    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    # Every run here is the caller's, which a stop reads before it sends
    # anything.
    mocker.patch.object(
        utils.execution_db,
        "get_graph_execution_meta",
        new=mocker.AsyncMock(
            return_value=mocker.MagicMock(status=ExecutionStatus.RUNNING)
        ),
    )
    children = [f"child-{n}" for n in range(3 * utils.CHILD_STOP_CONCURRENCY)]
    mocker.patch(
        "backend.executor.utils._get_unfinished_child_execution_ids",
        side_effect=lambda parent_id: children if parent_id == "parent" else [],
    )
    state = {"in_flight": 0, "most": 0, "cancelled": [], "failing": None}

    async def publish_message(*, message: str, **_: object) -> None:
        run_id = utils.CancelExecutionEvent.model_validate_json(message).graph_exec_id
        state["in_flight"] += 1
        state["most"] = max(state["most"], state["in_flight"])
        await asyncio.sleep(0)
        state["in_flight"] -= 1
        if run_id == state["failing"]:
            raise RuntimeError("queue unavailable")
        state["cancelled"].append(run_id)

    queue = mocker.AsyncMock()
    queue.publish_message.side_effect = publish_message
    mocker.patch("backend.executor.utils.get_async_execution_queue", return_value=queue)
    state["children"] = children
    return state


@pytest.mark.asyncio
async def test_a_runs_children_are_stopped_a_few_at_a_time(child_stops):
    from backend.executor.utils import CHILD_STOP_CONCURRENCY, stop_graph_execution

    await stop_graph_execution(user_id="u", graph_exec_id="parent", wait_timeout=0)

    assert sorted(child_stops["cancelled"]) == sorted(
        child_stops["children"] + ["parent"]
    )
    assert child_stops["most"] == CHILD_STOP_CONCURRENCY


@pytest.mark.asyncio
async def test_a_child_that_fails_to_stop_does_not_stop_the_parents_cancel(
    child_stops,
):
    from backend.executor.utils import stop_graph_execution

    child_stops["failing"] = child_stops["children"][0]

    await stop_graph_execution(user_id="u", graph_exec_id="parent", wait_timeout=0)

    assert "parent" in child_stops["cancelled"]


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_timeout,child_wait", [(15.0, 1.0), (0, 0)])
async def test_a_child_stop_waits_at_most_briefly(
    mocker: MockerFixture, child_stops, wait_timeout: float, child_wait: float
):
    from backend.data.execution import ExecutionStatus
    from backend.executor import utils

    stop = utils.stop_graph_execution
    child_waits: dict[str, float] = {}

    async def record_child(*, graph_exec_id: str, wait_timeout: float, **_) -> None:
        child_waits[graph_exec_id] = wait_timeout

    mocker.patch.object(utils, "stop_graph_execution", side_effect=record_child)
    mocker.patch.object(
        utils.execution_db,
        "get_graph_execution_status",
        new=mocker.AsyncMock(return_value=ExecutionStatus.TERMINATED),
    )
    mocker.patch.object(
        utils.execution_db,
        "get_graph_execution_meta",
        new=mocker.AsyncMock(return_value=mocker.MagicMock(spec=GraphExecutionMeta)),
    )
    bus = mocker.patch("backend.executor.utils.get_async_execution_event_bus")
    bus.return_value.publish = mocker.AsyncMock()

    await stop(user_id="u", graph_exec_id="parent", wait_timeout=wait_timeout)

    assert child_waits == {child: child_wait for child in child_stops["children"]}


@pytest.mark.asyncio
async def test_a_queued_child_stopped_by_its_parent_is_cancelled_again_once_written(
    mocker: MockerFixture,
):
    """A child the cascade stops gets the same stop as a run stopped directly:
    written TERMINATED, then cancelled again, after the parent's own cancel,
    which nothing about its children holds up."""
    from backend.data.execution import ExecutionStatus
    from backend.executor import utils

    statuses = {"parent": ExecutionStatus.TERMINATED, "child": ExecutionStatus.QUEUED}
    events: list[tuple[str, str]] = []
    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    mocker.patch(
        "backend.executor.utils._get_unfinished_child_execution_ids",
        side_effect=lambda parent_id: ["child"] if parent_id == "parent" else [],
    )

    async def publish_message(*, message: str, **_: object) -> None:
        run_id = utils.CancelExecutionEvent.model_validate_json(message).graph_exec_id
        events.append(("cancel", run_id))

    queue = mocker.AsyncMock()
    queue.publish_message.side_effect = publish_message
    mocker.patch("backend.executor.utils.get_async_execution_queue", return_value=queue)

    def read(*, execution_id: str, user_id: str) -> ExecutionStatus:
        return statuses[execution_id]

    def write(*, graph_exec_id: str, status: ExecutionStatus) -> bool:
        statuses[graph_exec_id] = status
        events.append((status.value, graph_exec_id))
        return True

    execution_db = mocker.patch("backend.executor.utils.execution_db")
    execution_db.get_graph_execution_status = mocker.AsyncMock(side_effect=read)
    execution_db.update_graph_execution_status = mocker.AsyncMock(side_effect=write)
    execution_db.get_graph_execution_meta = mocker.AsyncMock(
        return_value=mocker.MagicMock(spec=GraphExecutionMeta)
    )
    bus = mocker.patch("backend.executor.utils.get_async_execution_event_bus")
    bus.return_value.publish = mocker.AsyncMock()

    await utils.stop_graph_execution(user_id="u", graph_exec_id="parent")

    assert events == [
        ("cancel", "parent"),
        ("cancel", "child"),
        ("TERMINATED", "child"),
        ("cancel", "child"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("prisma_connected", [True, False])
async def test_the_child_lookup_goes_through_the_database_manager_without_prisma(
    mocker: MockerFixture, prisma_connected: bool
):
    from backend.data.db_manager import DatabaseManagerAsyncClient
    from backend.executor import utils

    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = (
        prisma_connected
    )
    client = mocker.MagicMock(spec_set=DatabaseManagerAsyncClient)
    mocker.patch.object(
        client,
        "get_unfinished_child_graph_execution_ids",
        new=mocker.AsyncMock(return_value=["via-database-manager"]),
    )
    mocker.patch(
        "backend.executor.utils.get_database_manager_async_client",
        return_value=client,
    )
    mocker.patch.object(
        utils.execution_db,
        "get_unfinished_child_graph_execution_ids",
        new=mocker.AsyncMock(return_value=["via-prisma"]),
    )

    child_ids = await utils._get_unfinished_child_execution_ids("parent")

    assert child_ids == (
        ["via-prisma"] if prisma_connected else ["via-database-manager"]
    )


# ---------------------------------------------------------------------------
# Credential validation error marker parity.
#
# ``is_credential_validation_error_message`` is shared by the executor
# dry-run path and the copilot credential-race fallback.  Adding a new
# credential error string in ``_validate_node_input_credentials`` without
# updating the matcher would silently regress the copilot UX to a plain
# text error.  These tests pin the contract:
#
# 1. Every ``CRED_ERR_*`` constant emitted by the raise sites is
#    recognised by the public matcher (including reasonable formatted
#    variants with runtime suffixes from ``f"{PREFIX} {e}"``).
# 2. The matcher is case-insensitive and unaffected by trailing detail.
# 3. Non-credential messages fall through.
# ---------------------------------------------------------------------------


def test_credential_error_markers_cover_all_raise_sites():
    """Each credential error string emitted by
    ``_validate_node_input_credentials`` must be recognised by
    ``is_credential_validation_error_message``. This guards against
    drift when a new credential error is introduced without updating
    the matcher."""
    # Exact-match raise sites
    assert is_credential_validation_error_message(CRED_ERR_REQUIRED)
    assert is_credential_validation_error_message(CRED_ERR_INVALID_TYPE_MISMATCH)

    # Prefix raise sites with typical runtime suffixes (matching the
    # f-strings inside ``_validate_node_input_credentials``)
    assert is_credential_validation_error_message(
        f"{CRED_ERR_INVALID_PREFIX} 1 validation error for ApiKeyCredentials"
    )
    assert is_credential_validation_error_message(
        f"{CRED_ERR_NOT_AVAILABLE_PREFIX} connection refused"
    )
    assert is_credential_validation_error_message(
        f"{CRED_ERR_UNKNOWN_PREFIX}abc-123-def"
    )


def test_credential_error_marker_matching_is_case_insensitive():
    """The matcher lowercases inputs before comparing — ensure that
    stays true for each marker so log-normalised copies still match."""
    assert is_credential_validation_error_message(CRED_ERR_REQUIRED.upper())
    assert is_credential_validation_error_message(CRED_ERR_REQUIRED.lower())
    assert is_credential_validation_error_message(
        f"{CRED_ERR_INVALID_PREFIX.upper()} BAD FIELD"
    )
    assert is_credential_validation_error_message(
        f"{CRED_ERR_UNKNOWN_PREFIX.upper()}XYZ"
    )


def test_non_credential_errors_are_not_matched():
    """Unrelated graph validation errors must not hit the credential
    branch — otherwise the copilot would hide structural errors behind
    the credential setup card."""
    assert not is_credential_validation_error_message("")
    assert not is_credential_validation_error_message(
        "missing input {'required_field'}"
    )
    assert not is_credential_validation_error_message("Input field 'url' is required")
    # A message that happens to contain "credentials" somewhere but
    # doesn't start with any known prefix must not match.
    assert not is_credential_validation_error_message(
        "Block configuration says credentials are fine"
    )


# ============================================================================
# Tests for auto_credentials validation in _validate_node_input_credentials
# (Fix 3: SECRT-1772 + Fix 4: Path 4)
# ============================================================================


@pytest.mark.asyncio
async def test_validate_node_input_credentials_auto_creds_valid(
    mocker: MockerFixture,
):
    """
    [SECRT-1772] When a node has auto_credentials with a valid _credentials_id
    that exists in the store, validation should pass without errors.
    """
    from backend.executor.utils import _validate_node_input_credentials

    mock_node = mocker.MagicMock()
    mock_node.id = "node-with-auto-creds"
    mock_node.credentials_optional = False
    mock_node.input_default = {
        "spreadsheet": {
            "_credentials_id": "valid-cred-id",
            "id": "file-123",
            "name": "test.xlsx",
        }
    }

    mock_block = mocker.MagicMock()
    # No regular credentials fields
    mock_block.input_schema.get_credentials_fields.return_value = {}
    # Has auto_credentials fields
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    mock_node.block = mock_block

    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    # Mock the credentials store to return valid credentials
    mock_store = mocker.MagicMock()
    mock_creds = mocker.MagicMock()
    mock_creds.id = "valid-cred-id"
    mock_creds.provider = "google"
    mock_creds.type = "oauth2"
    mock_store.get_all_creds = mocker.AsyncMock(return_value=[mock_creds])
    mock_store.scoped.return_value = mock_store
    mocker.patch(
        "backend.executor.utils.get_integration_credentials_store",
        return_value=mock_store,
    )

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="test-user",
        nodes_input_masks=None,
    )

    assert mock_node.id not in errors
    assert mock_node.id not in nodes_to_skip


@pytest.mark.asyncio
async def test_validate_node_input_credentials_auto_creds_missing(
    mocker: MockerFixture,
):
    """
    [SECRT-1772] When a node has auto_credentials with a _credentials_id
    that doesn't exist for the current user, validation should report an error.
    """
    from backend.executor.utils import _validate_node_input_credentials

    mock_node = mocker.MagicMock()
    mock_node.id = "node-with-bad-auto-creds"
    mock_node.credentials_optional = False
    mock_node.input_default = {
        "spreadsheet": {
            "_credentials_id": "other-users-cred-id",
            "id": "file-123",
            "name": "test.xlsx",
        }
    }

    mock_block = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {}
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    # The auto-credentials validator respects optional fields — mark the
    # spreadsheet field as required so the missing-cred error is recorded.
    mock_block.input_schema.get_required_fields.return_value = ["spreadsheet"]
    mock_node.block = mock_block

    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    # Mock the credentials store to return None (cred not found for this user)
    mock_store = mocker.MagicMock()
    mock_store.get_all_creds = mocker.AsyncMock(return_value=[])
    mock_store.scoped.return_value = mock_store
    mocker.patch(
        "backend.executor.utils.get_integration_credentials_store",
        return_value=mock_store,
    )

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="different-user",
        nodes_input_masks=None,
    )

    assert mock_node.id in errors
    message = errors[mock_node.id]["spreadsheet"]
    # A CRED_ERR_* marker lets the copilot credential-race fallback recognise
    # it as a credentials gate failure, and the text says how to fix it.
    assert is_credential_validation_error_message(message)
    assert "select the file again with an account you can use" in message


@pytest.mark.asyncio
async def test_validate_node_input_credentials_both_regular_and_auto(
    mocker: MockerFixture,
):
    """
    [SECRT-1772] A node that has BOTH regular credentials AND auto_credentials
    should have both validated.
    """
    from backend.executor.utils import _validate_node_input_credentials

    mock_node = mocker.MagicMock()
    mock_node.id = "node-with-both-creds"
    mock_node.credentials_optional = False
    mock_node.input_default = {
        "credentials": {
            "id": "regular-cred-id",
            "provider": "github",
            "type": "api_key",
        },
        "spreadsheet": {
            "_credentials_id": "auto-cred-id",
            "id": "file-123",
            "name": "test.xlsx",
        },
    }

    mock_credentials_field_type = mocker.MagicMock()
    mock_credentials_meta = mocker.MagicMock()
    mock_credentials_meta.id = "regular-cred-id"
    mock_credentials_meta.provider = "github"
    mock_credentials_meta.type = "api_key"
    mock_credentials_field_type.model_validate.return_value = mock_credentials_meta

    mock_block = mocker.MagicMock()
    # Regular credentials field
    mock_block.input_schema.get_credentials_fields.return_value = {
        "credentials": mock_credentials_field_type,
    }
    # Auto-credentials field
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "auto_credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    mock_node.block = mock_block

    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    # Mock the credentials store to return valid credentials for both
    mock_store = mocker.MagicMock()
    mock_regular_creds = mocker.MagicMock()
    mock_regular_creds.id = "regular-cred-id"
    mock_regular_creds.provider = "github"
    mock_regular_creds.type = "api_key"

    mock_auto_creds = mocker.MagicMock()
    mock_auto_creds.id = "auto-cred-id"
    mock_auto_creds.provider = "google"
    mock_auto_creds.type = "oauth2"

    mock_store.get_all_creds = mocker.AsyncMock(
        return_value=[mock_regular_creds, mock_auto_creds]
    )
    mock_store.scoped.return_value = mock_store
    mocker.patch(
        "backend.executor.utils.get_integration_credentials_store",
        return_value=mock_store,
    )

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="test-user",
        nodes_input_masks=None,
    )

    # Both should validate successfully - no errors
    assert mock_node.id not in errors
    assert mock_node.id not in nodes_to_skip


@pytest.mark.asyncio
async def test_validate_node_input_credentials_auto_creds_optional_missing(
    mocker: MockerFixture,
):
    """When a node marks credentials optional and the auto-credential is
    missing, validation should not record an error — the node is simply
    marked for skip or runs without credentials."""
    from backend.executor.utils import _validate_node_input_credentials

    mock_node = mocker.MagicMock()
    mock_node.id = "node-optional-auto-creds"
    mock_node.credentials_optional = True
    mock_node.input_default = {
        "spreadsheet": {
            "_credentials_id": "other-users-cred-id",
            "id": "file-123",
            "name": "test.xlsx",
        }
    }

    mock_block = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {}
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    mock_block.input_schema.get_required_fields.return_value = ["spreadsheet"]
    mock_node.block = mock_block

    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    mock_store = mocker.MagicMock()
    mock_store.get_all_creds = mocker.AsyncMock(return_value=[])
    mock_store.scoped.return_value = mock_store
    mocker.patch(
        "backend.executor.utils.get_integration_credentials_store",
        return_value=mock_store,
    )

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="different-user",
        nodes_input_masks=None,
    )

    # Optional auto-credential that's missing must NOT error — instead the
    # node lands in nodes_to_skip so the executor doesn't try to run it.
    assert mock_node.id not in errors
    assert mock_node.id in nodes_to_skip


@pytest.mark.asyncio
async def test_validate_node_input_credentials_auto_creds_uses_marker_prefix(
    mocker: MockerFixture,
):
    """Auto-credential errors must use ``CRED_ERR_*`` prefixes so the copilot
    credential-race fallback recognises them — otherwise dry runs fail
    before the user gets a chance to re-auth."""
    from backend.executor.utils import (
        _validate_node_input_credentials,
        is_credential_validation_error_message,
    )

    mock_node = mocker.MagicMock()
    mock_node.id = "node-missing-auto-creds-key"
    mock_node.credentials_optional = False
    # Missing _credentials_id entirely — e.g. after a fork.
    mock_node.input_default = {
        "spreadsheet": {
            "id": "file-123",
            "name": "test.xlsx",
        }
    }

    mock_block = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {}
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    mock_block.input_schema.get_required_fields.return_value = ["spreadsheet"]
    mock_node.block = mock_block

    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    errors, _ = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="some-user",
        nodes_input_masks=None,
    )

    assert mock_node.id in errors
    message = errors[mock_node.id]["spreadsheet"]
    assert is_credential_validation_error_message(message)


@pytest.mark.asyncio
async def test_validate_node_input_credentials_auto_creds_empty_string_id(
    mocker: MockerFixture,
):
    """A ``_credentials_id`` set to an empty string is a corrupted state —
    the validator must treat it like a missing credential, not silently
    pass. Without this guard, ``if cred_id and isinstance(cred_id, str)``
    evaluated to False and the node ran with no credentials injected."""
    from backend.executor.utils import _validate_node_input_credentials

    mock_node = mocker.MagicMock()
    mock_node.id = "node-with-empty-string-cred"
    mock_node.credentials_optional = False
    mock_node.input_default = {
        "spreadsheet": {
            "_credentials_id": "",  # corrupted
            "id": "file-123",
            "name": "test.xlsx",
        }
    }

    mock_block = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {}
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    mock_block.input_schema.get_required_fields.return_value = ["spreadsheet"]
    mock_node.block = mock_block

    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    errors, _ = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="some-user",
        nodes_input_masks=None,
    )

    assert mock_node.id in errors
    assert "spreadsheet" in errors[mock_node.id]


@pytest.mark.asyncio
async def test_validate_node_input_credentials_auto_creds_skipped_when_none(
    mocker: MockerFixture,
):
    """
    When a node has auto_credentials but the field value has _credentials_id=None
    (e.g., from upstream connection), validation should skip it without error.
    """
    from backend.executor.utils import _validate_node_input_credentials

    mock_node = mocker.MagicMock()
    mock_node.id = "node-with-chained-auto-creds"
    mock_node.credentials_optional = False
    mock_node.input_default = {
        "spreadsheet": {
            "_credentials_id": None,
            "id": "file-123",
            "name": "test.xlsx",
        }
    }

    mock_block = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {}
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    mock_node.block = mock_block

    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="test-user",
        nodes_input_masks=None,
    )

    # No error - chained data with None cred_id is valid
    assert mock_node.id not in errors


@pytest.mark.asyncio
async def test_validate_node_input_credentials_auto_creds_optional_none_value_skips(
    mocker: MockerFixture,
):
    """Sentry HIGH regression: if input_default[field_name] is explicitly
    ``None`` (e.g. cleared by ``stripped_for_export`` on fork) and the field is
    optional, the validator previously silently skipped the whole
    auto-credentials block — ``has_missing_credentials`` never flipped
    true and the node never landed in ``nodes_to_skip``. Then
    ``_acquire_auto_credentials`` would hit ``field_data is None`` at
    runtime and raise ``ValueError`` instead of cleanly skipping.

    The validator must treat an explicitly-None value as a missing
    credential and, for optional fields, add the node to
    ``nodes_to_skip`` instead."""
    from backend.executor.utils import _validate_node_input_credentials

    mock_node = mocker.MagicMock()
    mock_node.id = "node-cleared-on-fork"
    mock_node.credentials_optional = True
    # input_default has the field but its value was cleared to None
    mock_node.input_default = {"spreadsheet": None}

    mock_block = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {}
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    mock_block.input_schema.get_required_fields.return_value = ["spreadsheet"]
    mock_node.block = mock_block

    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="some-user",
        nodes_input_masks=None,
    )

    # Optional + missing â†’ node MUST land in nodes_to_skip so the executor
    # never enters a run that would crash in `_acquire_auto_credentials`.
    assert mock_node.id not in errors
    assert mock_node.id in nodes_to_skip


@pytest.mark.asyncio
async def test_validate_node_input_credentials_field_level_optional_none_value_skips(
    mocker: MockerFixture,
):
    """Cursor Medium (thread PRRT_kwDOJKSTjM58r_37): a node with
    ``credentials_optional=False`` (the default) whose auto-credential field
    is optional on its own: annotated ``Optional[GoogleDriveFile]``, see
    ``_is_optional_picker``. The POST-LOOP guard used ``is_creds_optional``
    (the node-level flag) only — so the node silently passed validation
    and crashed at runtime inside ``_acquire_auto_credentials`` with
    ``ValueError('No file selected')``.

    Pin the contract: when ANY per-field branch decides the field is
    optional and missing, the node must land in ``nodes_to_skip``
    regardless of the node-level ``credentials_optional`` flag."""
    from backend.executor.utils import _validate_node_input_credentials

    mock_node = mocker.MagicMock()
    mock_node.id = "node-field-optional-cleared"
    # Node-level flag is False (the common case) — the field is only
    # field-level optional because it's absent from required_fields.
    mock_node.credentials_optional = False
    mock_node.input_default = {"spreadsheet": None}

    mock_block = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {}
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    # Field-level optional: the annotation allows None.
    mock_block.input_schema.get_required_fields.return_value = []
    mock_block.input_schema.model_fields = {
        "spreadsheet": mocker.MagicMock(annotation=Optional[GoogleDriveFile])
    }
    mock_node.block = mock_block

    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="some-user",
        nodes_input_masks=None,
    )

    assert mock_node.id not in errors
    assert mock_node.id in nodes_to_skip


@pytest.mark.asyncio
async def test_validate_node_input_credentials_optional_picker_lookup_failure_errors(
    mocker: MockerFixture,
):
    """An optional picked file whose credentials can't be read (the store,
    or the call to it, failed) is a failed lookup, not a missing file: the
    node isn't skipped, and the error stays on record so a schedule retries
    the run rather than running it without the node."""
    mock_node = mocker.MagicMock()
    mock_node.id = "node-optional-picker-lookup-failed"
    mock_node.credentials_optional = False
    mock_node.input_default = {
        "spreadsheet": {
            "_credentials_id": "cred-1",
            "id": "file-1",
            "name": "sheet.xlsx",
            "mimeType": "application/vnd.google-apps.spreadsheet",
        }
    }
    mock_block = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {}
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    mock_block.input_schema.get_required_fields.return_value = []
    mock_block.input_schema.model_fields = {
        "spreadsheet": mocker.MagicMock(annotation=Optional[GoogleDriveFile])
    }
    mock_node.block = mock_block
    snapshot = CredentialsSnapshot(
        mocker.AsyncMock(side_effect=ConnectionError("store down"))
    )

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mocker.MagicMock(nodes=[mock_node]),
        user_id="some-user",
        user_credentials=snapshot,
    )

    assert list(errors[mock_node.id].values()) == [
        f"{CRED_ERR_NOT_AVAILABLE_PREFIX} store down"
    ]
    assert mock_node.id not in nodes_to_skip
    assert snapshot.failed


@pytest.mark.asyncio
async def test_validate_node_input_credentials_auto_creds_required_none_value_errors(
    mocker: MockerFixture,
):
    """Sentry HIGH regression, required-field variant. If
    ``input_default[field_name]`` is explicitly ``None`` and the field is
    required, the validator must surface a
    ``CRED_ERR_NOT_AVAILABLE_PREFIX`` error so the dry-run gate fires
    before we enter `run()` — rather than silently letting the node pass
    validation and crashing inside `_acquire_auto_credentials`."""
    from backend.executor.utils import (
        _validate_node_input_credentials,
        is_credential_validation_error_message,
    )

    mock_node = mocker.MagicMock()
    mock_node.id = "node-cleared-on-fork-required"
    mock_node.credentials_optional = False
    mock_node.input_default = {"spreadsheet": None}

    mock_block = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {}
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    mock_block.input_schema.get_required_fields.return_value = ["spreadsheet"]
    mock_node.block = mock_block

    mock_graph = mocker.MagicMock()
    mock_graph.nodes = [mock_node]

    errors, _ = await _validate_node_input_credentials(
        graph=mock_graph,
        user_id="some-user",
        nodes_input_masks=None,
    )

    assert mock_node.id in errors
    assert "spreadsheet" in errors[mock_node.id]
    assert is_credential_validation_error_message(errors[mock_node.id]["spreadsheet"])


def _picker_node(mocker: MockerFixture, spreadsheet_value, *, annotation):
    """A node whose block has one picker input, `spreadsheet`, declared with
    `annotation` and, like every GoogleDriveFileField, a None default."""
    mock_node = mocker.MagicMock()
    mock_node.id = "node-with-picker"
    mock_node.credentials_optional = False
    mock_node.input_default = {"spreadsheet": spreadsheet_value}
    mock_block = mocker.MagicMock()
    mock_block.input_schema.get_credentials_fields.return_value = {}
    mock_block.input_schema.get_auto_credentials_fields.return_value = {
        "credentials": {
            "field_name": "spreadsheet",
            "config": {"provider": "google", "type": "oauth2"},
        }
    }
    mock_block.input_schema.get_required_fields.return_value = []
    mock_block.input_schema.model_fields = {
        "spreadsheet": mocker.MagicMock(annotation=annotation)
    }
    mock_node.block = mock_block
    return mock_node


@pytest.mark.asyncio
async def test_validate_node_input_credentials_empty_required_picker_errors(
    mocker: MockerFixture,
):
    """[SECRT-1772] A picker the block needs (a plain `GoogleDriveFile`) still
    defaults to None, so it is never in the schema's required fields. Left
    empty, as after a fork or copy, its node used to be skipped silently and
    the run finished without doing that work. Now the run is refused with a
    message asking for a file."""
    from backend.executor.utils import _validate_node_input_credentials

    mock_node = _picker_node(mocker, None, annotation=GoogleDriveFile)
    mock_graph = mocker.MagicMock(nodes=[mock_node], links=[])

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph, user_id="some-user", nodes_input_masks=None
    )

    message = errors[mock_node.id]["spreadsheet"]
    assert is_credential_validation_error_message(message)
    assert "select a file" in message
    assert mock_node.id not in nodes_to_skip


@pytest.mark.asyncio
async def test_validate_node_input_credentials_linked_picker_is_not_checked(
    mocker: MockerFixture,
):
    """A picker fed by a link gets its file from the upstream block at run
    time, so a leftover None in its stored value must not fail the run."""
    from backend.executor.utils import _validate_node_input_credentials

    mock_node = _picker_node(mocker, None, annotation=GoogleDriveFile)
    link = mocker.MagicMock(sink_id=mock_node.id, sink_name="spreadsheet")
    mock_graph = mocker.MagicMock(nodes=[mock_node], links=[link])

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph, user_id="some-user", nodes_input_masks=None
    )

    assert mock_node.id not in errors
    assert mock_node.id not in nodes_to_skip


class _CountedLinks(list):
    """A graph's links that count how many are read."""

    reads = 0

    def __iter__(self):
        for link in super().__iter__():
            _CountedLinks.reads += 1
            yield link


@pytest.mark.asyncio
async def test_validate_node_input_credentials_reads_each_link_once(
    mocker: MockerFixture,
):
    """Whether a picker is fed by a link is looked up in an index built
    from the graph's links once."""
    from backend.executor.utils import _validate_node_input_credentials

    count = 300
    nodes = []
    for i in range(count):
        node = _picker_node(mocker, None, annotation=GoogleDriveFile)
        node.id = f"node-{i}"
        nodes.append(node)
    links = _CountedLinks(
        mocker.MagicMock(sink_id=node.id, sink_name="spreadsheet") for node in nodes
    )
    mock_graph = mocker.MagicMock(nodes=nodes, links=links)
    _CountedLinks.reads = 0

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=mock_graph, user_id="some-user", nodes_input_masks=None
    )

    assert not errors
    assert not nodes_to_skip
    assert _CountedLinks.reads <= count


@pytest.mark.asyncio
async def test_validate_node_input_credentials_link_into_one_attribute_needs_a_file(
    mocker: MockerFixture,
):
    """A link into one attribute of the picked file (`spreadsheet_@_id`) sets
    only that attribute at run time. It can't bring the `_credentials_id` the
    file needs, so an empty picker is still refused."""
    from backend.executor.utils import _validate_node_input_credentials

    mock_node = _picker_node(mocker, None, annotation=GoogleDriveFile)
    link = mocker.MagicMock(sink_id=mock_node.id, sink_name="spreadsheet_@_id")
    mock_graph = mocker.MagicMock(nodes=[mock_node], links=[link])

    errors, _ = await _validate_node_input_credentials(
        graph=mock_graph, user_id="some-user", nodes_input_masks=None
    )

    assert "select a file" in errors[mock_node.id]["spreadsheet"]


def test_is_optional_picker_follows_the_annotation(mocker: MockerFixture):
    """The Sheets blocks' pickers are plain `GoogleDriveFile` inputs, so they
    are required; only a picker annotated to allow None may stay empty."""
    optional_schema = mocker.MagicMock(
        model_fields={"file": mocker.MagicMock(annotation=Optional[GoogleDriveFile])}
    )

    assert not _is_optional_picker(GoogleSheetsReadBlock().input_schema, "spreadsheet")
    assert _is_optional_picker(optional_schema, "file")


# ============================================================================
# Tests for CredentialsFieldInfo auto_credential tag (Fix 4: Path 4)
# ============================================================================


def test_credentials_field_info_auto_credential_tag():
    """
    [Path 4] CredentialsFieldInfo should support is_auto_credential and
    input_field_name fields for distinguishing auto from regular credentials.
    """
    from backend.data.model import CredentialsFieldInfo

    # Regular credential should have is_auto_credential=False by default
    regular = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["github"],
            "credentials_types": ["api_key"],
        },
        by_alias=True,
    )
    assert regular.is_auto_credential is False
    assert regular.input_field_name is None

    # Auto credential should have is_auto_credential=True
    auto = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["google"],
            "credentials_types": ["oauth2"],
            "is_auto_credential": True,
            "input_field_name": "spreadsheet",
        },
        by_alias=True,
    )
    assert auto.is_auto_credential is True
    assert auto.input_field_name == "spreadsheet"


def test_make_node_credentials_input_map_excludes_auto_creds(
    mocker: MockerFixture,
):
    """
    [Path 4] make_node_credentials_input_map should only include regular credentials,
    not auto_credentials (which are resolved at execution time).
    """
    from backend.data.model import CredentialsFieldInfo, CredentialsMetaInput
    from backend.executor.utils import make_node_credentials_input_map
    from backend.integrations.providers import ProviderName

    # Create a mock graph with aggregate_credentials_inputs that returns
    # both regular and auto credentials
    mock_graph = mocker.MagicMock()

    regular_field_info = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["github"],
            "credentials_types": ["api_key"],
            "is_auto_credential": False,
        },
        by_alias=True,
    )

    # Mock regular_credentials_inputs property (auto_credentials are excluded)
    mock_graph.regular_credentials_inputs = {
        "github_creds": (regular_field_info, {("node-1", "credentials")}, True),
    }

    graph_credentials_input = {
        "github_creds": CredentialsMetaInput(
            id="cred-123",
            provider=ProviderName("github"),
            type="api_key",
        ),
    }

    result = make_node_credentials_input_map(mock_graph, graph_credentials_input)

    # Regular credentials should be mapped
    assert "node-1" in result
    assert "credentials" in result["node-1"]

    # Auto credentials should NOT appear in the result
    # (they would have been mapped to the kwarg_name "credentials" not "spreadsheet")
    for node_id, fields in result.items():
        for field_name, value in fields.items():
            # Verify no auto-credential phantom entries
            if isinstance(value, dict):
                assert "_credentials_id" not in value


# ============================================================================
@pytest.mark.asyncio
async def test_add_graph_execution_rejects_a_run_with_two_triggers():
    """A run is started by a schedule or a webhook, never both; recording
    both would let the home card report the schedule and hide the webhook."""
    with pytest.raises(ValueError, match="schedule or a webhook"):
        await add_graph_execution(
            graph_id="graph-1",
            user_id="user-1",
            schedule_id="sched-1",
            webhook_id="hook-1",
        )


# Admin-bypass paywall: requeue stuck executions for users on NO_TIER must
# not be blocked by the paywall gate (Sentry bug prediction: admin recovery
# would otherwise raise UserPaywalledError on the original user's behalf).
# ============================================================================


@pytest.mark.asyncio
async def test_add_graph_execution_paywall_blocks_paywalled_user(
    mocker: MockerFixture,
):
    """Sanity: with ``bypass_paywall=False`` (default), a paywalled user
    is rejected, in the org the run lands in, before the run is created."""
    from backend.copilot.rate_limit import UserPaywalledError

    gate = mocker.patch(
        "backend.executor.utils.require_entitlement",
        new=mocker.AsyncMock(side_effect=UserPaywalledError("no plan")),
    )
    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    mock_edb = mocker.patch("backend.executor.utils.execution_db")
    mock_edb.create_graph_execution = mocker.AsyncMock()

    with pytest.raises(UserPaywalledError):
        await add_graph_execution(
            graph_id="g",
            user_id="paywalled-user",
            organization_id="org-1",
        )

    gate.assert_awaited_once_with("paywalled-user", "org-1", action="run workflows")

    mock_edb.create_graph_execution.assert_not_called()


@pytest.mark.asyncio
async def test_add_graph_execution_bypass_paywall_skips_check(
    mocker: MockerFixture,
):
    """``bypass_paywall=True`` skips the paywall gate entirely — admin
    requeue paths must succeed even when the original user is NO_TIER."""
    paywall_mock = mocker.patch(
        "backend.executor.utils.require_entitlement",
        new=mocker.AsyncMock(side_effect=AssertionError("gate must not run")),
    )
    # Stub everything downstream — we only care that the gate didn't fire.
    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    mocker.patch("backend.executor.utils.user_db")
    mocker.patch("backend.executor.utils.graph_db")
    mocker.patch("backend.executor.utils.workspace_db")
    mocker.patch("backend.executor.utils.onboarding_db")
    mock_edb = mocker.patch("backend.executor.utils.execution_db")
    # Force an early sentinel error AFTER the gate so we can verify the
    # gate was passed without simulating the whole requeue pipeline.
    mock_edb.get_graph_execution = mocker.AsyncMock(
        side_effect=RuntimeError("reached requeue lookup")
    )

    with pytest.raises(RuntimeError, match="reached requeue lookup"):
        await add_graph_execution(
            graph_id="g",
            user_id="paywalled-user",
            graph_exec_id="stuck-exec-id",
            bypass_paywall=True,
        )

    paywall_mock.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("bypass_paywall", [False, True])
async def test_add_graph_execution_refuses_a_banned_owner(
    mocker: MockerFixture, bypass_paywall: bool
):
    """Every run starts here (schedules, webhooks, the external API, copilot
    tools), and an admin requeue doesn't revive a banned account's run."""
    from backend.util.exceptions import UserBannedError

    mocker.patch(
        "backend.executor.utils.is_user_refused",
        new=mocker.AsyncMock(return_value=True),
    )
    mock_edb = mocker.patch("backend.executor.utils.execution_db")
    mock_edb.create_graph_execution = mocker.AsyncMock()
    mock_edb.get_graph_execution = mocker.AsyncMock()

    with pytest.raises(UserBannedError):
        await add_graph_execution(
            graph_id="g", user_id="banned-user", bypass_paywall=bypass_paywall
        )

    mock_edb.create_graph_execution.assert_not_called()
    mock_edb.get_graph_execution.assert_not_called()


# ============================================================================
# Born-tenanted fallback: a NEW execution created without an explicit org is
# tenanted at creation with the user's default org/team.
# ============================================================================


def _mock_add_graph_execution_create_path(
    mocker: MockerFixture,
    *,
    org_id: object = "test-org",
    team_id: object = "test-team",
):
    """Wire up the mocks ``add_graph_execution`` needs on the CREATE path.

    Returns ``(mock_edb, mock_resolve_scope)``. The installed scope resolver is
    patched at its source module (``backend.api.features.orgs.db``) because
    ``add_graph_execution`` does a call-time local import of it; it resolves to
    ``(org_id, team_id)``.
    """
    from backend.data.execution import GraphExecutionWithNodes

    mock_graph = mocker.MagicMock()
    mock_graph.version = 1

    mock_graph_exec = mocker.MagicMock(spec=GraphExecutionWithNodes)

    mock_graph_exec.is_dry_run = False
    mock_graph_exec.user_id = "test-user-id"
    mock_graph_exec.graph_id = "test-graph-id"
    mock_graph_exec.credential_inputs = None
    mock_graph_exec.organization_id = org_id
    mock_graph_exec.expert_id = None
    mock_graph_exec.team_id = team_id
    mock_graph_exec.expert_id = None
    mock_graph_exec.id = "exec-id"
    mock_graph_exec.graph_id = "g"
    mock_graph_exec.node_executions = []
    mock_graph_exec.status = ExecutionStatus.QUEUED
    mock_graph_exec.graph_version = 1
    mock_graph_exec.parent_execution_id = None
    mock_graph_exec.to_graph_execution_entry.return_value = mocker.MagicMock()

    mock_validate = mocker.patch(
        "backend.executor.utils.validate_and_construct_node_execution_input"
    )
    mock_validate.return_value = (mock_graph, [("node1", {"input1": "v"})], {}, set())

    mock_edb = mocker.patch("backend.executor.utils.execution_db")
    mock_edb.create_graph_execution = mocker.AsyncMock(return_value=mock_graph_exec)

    async def get_persisted_execution(*, execution_id: str, **_kwargs):
        parent = mocker.MagicMock(spec=GraphExecutionWithNodes)
        parent.id = execution_id
        parent.parent_execution_id = None
        parent.organization_id = None
        parent.team_id = None
        return parent

    mock_edb.get_graph_execution = mocker.AsyncMock(side_effect=get_persisted_execution)
    mock_edb.get_started_safe_mode = mocker.AsyncMock(return_value=None)
    mock_edb.update_graph_execution_stats = mocker.AsyncMock(
        return_value=mock_graph_exec
    )
    mock_edb.update_node_execution_status_batch = mocker.AsyncMock()

    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True

    mock_user = mocker.MagicMock()
    mock_user.timezone = "UTC"
    mock_udb = mocker.patch("backend.executor.utils.user_db")
    mock_udb.get_user_by_id = mocker.AsyncMock(return_value=mock_user)

    mock_settings = mocker.MagicMock()
    mock_settings.human_in_the_loop_safe_mode = True
    mock_gdb = mocker.patch("backend.executor.utils.graph_db")
    mock_gdb.get_graph_settings = mocker.AsyncMock(return_value=mock_settings)

    mock_workspace = mocker.MagicMock()
    mock_workspace.id = "ws-id"
    mock_wdb = mocker.patch("backend.executor.utils.workspace_db")
    mock_wdb.get_or_create_workspace = mocker.AsyncMock(return_value=mock_workspace)

    mock_odb = mocker.patch("backend.executor.utils.onboarding_db")
    mock_odb.increment_onboarding_runs = mocker.AsyncMock()

    mocker.patch("backend.executor.utils.get_async_execution_queue").return_value = (
        mocker.AsyncMock()
    )
    mock_event_bus = mocker.MagicMock()
    mock_event_bus.publish = mocker.AsyncMock()
    mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus"
    ).return_value = mock_event_bus

    mock_resolve_scope = mocker.patch(
        "backend.api.features.library.db.resolve_unique_library_agent_scope",
        new=mocker.AsyncMock(return_value=(org_id, team_id) if org_id else None),
    )
    return mock_edb, mock_resolve_scope


def _mock_expert_personal_tenancy(
    mocker: MockerFixture,
    *,
    organization_id: str = "personal-org",
    team_id: str | None = "personal-team",
    error: Exception | None = None,
):
    expert_store = mocker.MagicMock()
    expert_store.resolve_private_expert_tenancy = mocker.AsyncMock(
        return_value=(organization_id, team_id), side_effect=error
    )
    get_experts_db = mocker.patch(
        "backend.executor.utils.get_experts_db", return_value=expert_store
    )
    # The expert is the person's own, not one a team owns.
    mocker.patch(
        "backend.executor.utils.team_expert_actor",
        new=mocker.AsyncMock(return_value=None),
    )
    enforce_budget = mocker.patch(
        "backend.executor.utils._enforce_expert_run_budget",
        new=mocker.AsyncMock(),
    )
    return get_experts_db, expert_store, enforce_budget


def _mock_add_graph_execution_requeue_path(
    mocker: MockerFixture,
    *,
    expert_id: str | None,
    organization_id: str | None,
    team_id: str | None,
    parent_execution_id: str | None = None,
):
    from backend.data.execution import GraphExecutionMeta, GraphExecutionWithNodes

    graph_exec = mocker.MagicMock(spec=GraphExecutionWithNodes)

    graph_exec.is_dry_run = False
    graph_exec.user_id = "test-user-id"
    graph_exec.graph_id = "test-graph-id"
    graph_exec.credential_inputs = None
    graph_exec.id = "existing-execution"
    graph_exec.graph_id = "g"
    graph_exec.node_executions = []
    graph_exec.status = ExecutionStatus.QUEUED
    graph_exec.graph_version = 1
    graph_exec.nodes_input_masks = {}
    graph_exec.expert_id = expert_id
    graph_exec.organization_id = organization_id
    graph_exec.team_id = team_id
    graph_exec.parent_execution_id = parent_execution_id
    graph_exec.trigger_source = None
    graph_exec.trigger_ref = None

    captured: dict = {}

    def capture_to_entry(**kwargs):
        captured.update(kwargs)
        return mocker.MagicMock()

    graph_exec.to_graph_execution_entry.side_effect = capture_to_entry

    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    execution_store = mocker.patch("backend.executor.utils.execution_db")

    persisted_parent = mocker.MagicMock(spec=GraphExecutionMeta)
    persisted_parent.id = parent_execution_id
    persisted_parent.parent_execution_id = None

    async def get_persisted_execution(*, execution_id: str, **_kwargs):
        if execution_id == graph_exec.id:
            return graph_exec
        if parent_execution_id and execution_id == parent_execution_id:
            return persisted_parent
        return None

    execution_store.get_graph_execution = mocker.AsyncMock(
        side_effect=get_persisted_execution
    )
    execution_store.get_graph_execution_meta = mocker.AsyncMock(return_value=graph_exec)
    execution_store.get_started_safe_mode = mocker.AsyncMock(return_value=None)
    execution_store.update_graph_execution_stats = mocker.AsyncMock(
        return_value=graph_exec
    )
    execution_store.update_node_execution_status_batch = mocker.AsyncMock()
    user = mocker.MagicMock(timezone="UTC")
    mocker.patch("backend.executor.utils.user_db").get_user_by_id = mocker.AsyncMock(
        return_value=user
    )
    settings = mocker.MagicMock(human_in_the_loop_safe_mode=True)
    mocker.patch("backend.executor.utils.graph_db").get_graph_settings = (
        mocker.AsyncMock(return_value=settings)
    )
    workspace = mocker.MagicMock(id="workspace-1")
    mocker.patch("backend.executor.utils.workspace_db").get_or_create_workspace = (
        mocker.AsyncMock(return_value=workspace)
    )
    mocker.patch("backend.executor.utils.onboarding_db").increment_onboarding_runs = (
        mocker.AsyncMock()
    )
    queue = mocker.AsyncMock()
    mocker.patch("backend.executor.utils.get_async_execution_queue", return_value=queue)
    event_bus = mocker.MagicMock(publish=mocker.AsyncMock())
    mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus",
        return_value=event_bus,
    )
    return graph_exec, execution_store, queue, captured


@pytest.mark.asyncio
async def test_persisted_execution_root_walks_all_ancestors(mocker: MockerFixture):
    from backend.executor.utils import _resolve_persisted_execution_root

    child = mocker.MagicMock(id="child", parent_execution_id="parent")
    parent = mocker.MagicMock(id="parent", parent_execution_id="root")
    root = mocker.MagicMock(id="root", parent_execution_id=None)
    execution_store = mocker.MagicMock()
    execution_store.get_graph_execution = mocker.AsyncMock(
        side_effect=lambda *, execution_id, **_: {
            "parent": parent,
            "root": root,
        }.get(execution_id)
    )

    assert (
        await _resolve_persisted_execution_root(execution_store, "user", child)
        == "root"
    )


@pytest.mark.asyncio
async def test_persisted_execution_root_rejects_missing_parent(
    mocker: MockerFixture,
):
    from backend.executor.utils import _resolve_persisted_execution_root

    child = mocker.MagicMock(id="child", parent_execution_id="missing")
    execution_store = mocker.MagicMock()
    execution_store.get_graph_execution = mocker.AsyncMock(return_value=None)

    with pytest.raises(ValueError, match="missing parent #missing"):
        await _resolve_persisted_execution_root(execution_store, "user", child)


@pytest.mark.asyncio
async def test_persisted_execution_root_rejects_cycles(mocker: MockerFixture):
    from backend.executor.utils import _resolve_persisted_execution_root

    first = mocker.MagicMock(id="first", parent_execution_id="second")
    second = mocker.MagicMock(id="second", parent_execution_id="first")
    execution_store = mocker.MagicMock()
    execution_store.get_graph_execution = mocker.AsyncMock(
        side_effect=lambda *, execution_id, **_: {
            "first": first,
            "second": second,
        }.get(execution_id)
    )

    with pytest.raises(ValueError, match="Cycle detected"):
        await _resolve_persisted_execution_root(execution_store, "user", first)


@pytest.mark.asyncio
async def test_child_requeue_uses_persisted_hierarchy(
    mocker: MockerFixture,
):
    from backend.data.execution import ExecutionContext

    _, _, _, captured = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id=None,
        organization_id="org",
        team_id="team",
        parent_execution_id="persisted-parent",
    )

    await add_graph_execution(
        graph_id="g",
        user_id="consumer",
        graph_exec_id="existing-execution",
        execution_context=ExecutionContext(user_id="consumer"),
    )

    context = captured["execution_context"]
    assert context.parent_execution_id == "persisted-parent"
    assert context.root_execution_id == "persisted-parent"


@pytest.mark.asyncio
async def test_top_level_requeue_ignores_stale_caller_parent(
    mocker: MockerFixture,
):
    from backend.data.execution import ExecutionContext

    _, _, _, captured = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id=None,
        organization_id="org",
        team_id="team",
    )

    await add_graph_execution(
        graph_id="g",
        user_id="consumer",
        graph_exec_id="existing-execution",
        execution_context=ExecutionContext(
            user_id="consumer", parent_execution_id="stale-parent"
        ),
    )

    context = captured["execution_context"]
    assert context.parent_execution_id is None
    assert context.root_execution_id == "existing-execution"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("graph_id", "graph_version", "error"),
    [
        ("different-graph", None, "does not match persisted execution"),
        ("g", 2, "does not match persisted execution"),
    ],
)
async def test_requeue_rejects_graph_identity_mismatch(
    mocker: MockerFixture,
    graph_id: str,
    graph_version: int | None,
    error: str,
):
    _, _, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id=None,
        organization_id="org",
        team_id="team",
    )

    with pytest.raises(ValueError, match=error):
        await add_graph_execution(
            graph_id=graph_id,
            graph_version=graph_version,
            user_id="consumer",
            graph_exec_id="existing-execution",
        )

    queue.publish_message.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("organization_id", "team_id", "error"),
    [
        ("different-org", None, "Organization scope does not match"),
        (None, "different-team", "Team scope does not match"),
    ],
)
async def test_requeue_rejects_caller_scope_mismatch(
    mocker: MockerFixture,
    organization_id: str | None,
    team_id: str | None,
    error: str,
):
    _, _, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id=None,
        organization_id="org",
        team_id="team",
    )

    with pytest.raises(ValueError, match=error):
        await add_graph_execution(
            graph_id="g",
            user_id="consumer",
            graph_exec_id="existing-execution",
            organization_id=organization_id,
            team_id=team_id,
        )

    queue.publish_message.assert_not_called()


@pytest.mark.asyncio
async def test_expert_execution_uses_authoritative_personal_tenancy(
    mocker: MockerFixture,
):
    mock_edb, default_tenancy = _mock_add_graph_execution_create_path(mocker)
    _, expert_store, enforce_budget = _mock_expert_personal_tenancy(mocker)

    await add_graph_execution(
        graph_id="g",
        user_id="expert-owner",
        expert_id="expert-1",
        organization_id="shared-org",
        team_id="shared-team",
    )

    expert_store.resolve_private_expert_tenancy.assert_awaited_once_with(
        "expert-owner", "expert-1"
    )
    enforce_budget.assert_awaited_once_with("expert-owner", "expert-1")
    default_tenancy.assert_not_called()
    create_kwargs = mock_edb.create_graph_execution.call_args.kwargs
    assert create_kwargs["organization_id"] == "personal-org"
    assert create_kwargs["team_id"] == "personal-team"
    context = mock_edb.create_graph_execution.return_value.to_graph_execution_entry.call_args.kwargs[
        "execution_context"
    ]
    assert context.organization_id == "personal-org"
    assert context.team_id == "personal-team"
    assert context.expert_id == "expert-1"


@pytest.mark.asyncio
async def test_expert_execution_allows_personal_tenancy_without_default_team(
    mocker: MockerFixture,
):
    mock_edb, _ = _mock_add_graph_execution_create_path(
        mocker, org_id="personal-org", team_id=None
    )
    _mock_expert_personal_tenancy(mocker, organization_id="personal-org", team_id=None)

    await add_graph_execution(
        graph_id="g",
        user_id="expert-owner",
        expert_id="expert-1",
        organization_id="shared-org",
        team_id="shared-team",
    )

    create_kwargs = mock_edb.create_graph_execution.call_args.kwargs
    assert create_kwargs["organization_id"] == "personal-org"
    assert create_kwargs["team_id"] is None
    context = mock_edb.create_graph_execution.return_value.to_graph_execution_entry.call_args.kwargs[
        "execution_context"
    ]
    assert context.organization_id == "personal-org"
    assert context.team_id is None
    update_kwargs = mock_edb.update_graph_execution_stats.await_args.kwargs
    assert update_kwargs["update_tenancy"] is True
    assert update_kwargs["team_id"] is None


@pytest.mark.asyncio
async def test_nested_expert_execution_inherits_expert_and_personal_tenancy(
    mocker: MockerFixture,
):
    from backend.data.execution import ExecutionContext

    mock_edb, default_tenancy = _mock_add_graph_execution_create_path(mocker)
    _, expert_store, enforce_budget = _mock_expert_personal_tenancy(mocker)
    parent_context = ExecutionContext(
        user_id="expert-owner",
        parent_execution_id="parent-execution",
        organization_id="shared-org",
        team_id="shared-team",
        expert_id="expert-1",
    )

    await add_graph_execution(
        graph_id="g",
        user_id="expert-owner",
        execution_context=parent_context,
        organization_id="shared-org",
        team_id="shared-team",
    )

    expert_store.resolve_private_expert_tenancy.assert_awaited_once_with(
        "expert-owner", "expert-1"
    )
    enforce_budget.assert_awaited_once_with("expert-owner", "expert-1")
    default_tenancy.assert_not_called()
    create_kwargs = mock_edb.create_graph_execution.call_args.kwargs
    assert create_kwargs["expert_id"] == "expert-1"
    assert create_kwargs["organization_id"] == "personal-org"
    assert create_kwargs["team_id"] == "personal-team"
    context = mock_edb.create_graph_execution.return_value.to_graph_execution_entry.call_args.kwargs[
        "execution_context"
    ]
    assert context.organization_id == "personal-org"
    assert context.team_id == "personal-team"
    assert context.expert_id == "expert-1"


@pytest.mark.asyncio
async def test_autopilot_execution_keeps_explicit_tenancy(mocker: MockerFixture):
    mock_edb, default_tenancy = _mock_add_graph_execution_create_path(mocker)
    get_experts_db, _, enforce_budget = _mock_expert_personal_tenancy(mocker)

    await add_graph_execution(
        graph_id="g",
        user_id="autopilot-user",
        organization_id="shared-org",
        team_id="shared-team",
    )

    get_experts_db.assert_not_called()
    enforce_budget.assert_not_called()
    default_tenancy.assert_not_called()
    create_kwargs = mock_edb.create_graph_execution.call_args.kwargs
    assert create_kwargs["expert_id"] is None
    assert create_kwargs["organization_id"] == "shared-org"
    assert create_kwargs["team_id"] == "shared-team"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "owner, supplied, expected",
    [
        ("test-user-id", False, True),  # the runner's own personal org
        (None, True, False),  # a team org, whatever the caller supplied
    ],
)
async def test_the_ledger_a_run_bills_is_decided_when_it_is_queued(
    mocker: MockerFixture, _orgs_are_not_personal, owner, supplied, expected
):
    """Billing reads the pin set when the run was queued."""
    from backend.data.execution import ExecutionContext

    mock_edb, _ = _mock_add_graph_execution_create_path(
        mocker, org_id="org-1", team_id="team-1"
    )
    _orgs_are_not_personal.return_value.get_personal_org_owner.return_value = owner

    await add_graph_execution(
        graph_id="g",
        user_id="test-user-id",
        execution_context=ExecutionContext(bills_own_wallet=supplied),
        organization_id="org-1",
        team_id="team-1",
    )

    _orgs_are_not_personal.return_value.get_personal_org_owner.assert_awaited_once_with(
        "org-1"
    )
    context = mock_edb.create_graph_execution.return_value.to_graph_execution_entry.call_args.kwargs[
        "execution_context"
    ]
    assert context.bills_own_wallet is expected


@pytest.mark.asyncio
async def test_a_run_in_another_users_personal_org_is_not_queued(
    mocker: MockerFixture, _orgs_are_not_personal
):
    from backend.util.exceptions import InsufficientBalanceError

    mock_edb, _ = _mock_add_graph_execution_create_path(
        mocker, org_id="org-1", team_id="team-1"
    )
    queue = mocker.patch("backend.executor.utils.get_async_execution_queue")
    _orgs_are_not_personal.return_value.get_personal_org_owner.return_value = (
        "someone-else"
    )

    with pytest.raises(InsufficientBalanceError):
        await add_graph_execution(
            graph_id="g",
            user_id="test-user-id",
            organization_id="org-1",
            team_id="team-1",
        )

    queue.assert_not_called()
    assert (
        mock_edb.update_graph_execution_stats.await_args.kwargs["status"]
        == ExecutionStatus.FAILED
    )


def _runner_is_not_in_the_given_org(mocker: MockerFixture):
    return mocker.patch(
        "backend.executor.utils.resolve_member_tenancy",
        new=mocker.AsyncMock(return_value=("runner-org", "runner-team")),
    )


@pytest.mark.asyncio
async def test_a_run_given_an_org_the_user_isnt_in_is_refused(
    mocker: MockerFixture,
):
    """A run can be handed an org the user isn't in, such as one a preset
    carries from before presets were checked. It is refused, never moved to
    the user's own org, and nothing is created or queued."""
    from backend.util.exceptions import NotAuthorizedError

    mock_edb, _ = _mock_add_graph_execution_create_path(mocker)
    membership = _runner_is_not_in_the_given_org(mocker)
    queue = mocker.patch("backend.executor.utils.get_async_execution_queue")

    with pytest.raises(NotAuthorizedError, match="aren't a member"):
        await add_graph_execution(
            graph_id="g",
            user_id="runner",
            organization_id="other-org",
            team_id="other-team",
        )

    membership.assert_awaited_once_with("runner", "other-org", "other-team")
    mock_edb.create_graph_execution.assert_not_called()
    queue.assert_not_called()


def _webhook_preset_delivery(mocker: MockerFixture):
    """A delivery of a push to a preset whose inputs hold a graph input and,
    under the trigger node's mask, the trigger's config. The router's own live
    checks pass; what's left to decide is the executor's."""
    import backend.api.features.integrations.router as router

    trigger_node = mocker.MagicMock(id="abc123-0")
    trigger_node.block.is_triggered_by_event_type.return_value = True
    mocker.patch.object(
        router,
        "get_graph",
        new=mocker.AsyncMock(
            return_value=mocker.MagicMock(webhook_input_node=trigger_node)
        ),
    )
    mocker.patch.object(
        router, "has_live_resource_access", new=mocker.AsyncMock(return_value=True)
    )
    mocker.patch.object(
        router, "background_start_refusal", new=mocker.AsyncMock(return_value=None)
    )

    @asynccontextmanager
    async def live_preset(preset, _webhook):
        yield preset

    mocker.patch.object(router, "_live_preset_webhook_trigger", live_preset)
    preset = mocker.MagicMock(
        id="preset-1",
        is_active=True,
        user_id="runner",
        graph_id="g",
        graph_version=1,
        expert_id=None,
        organization_id="other-org",
        team_id="other-team",
        credentials={},
        inputs={"topic": "news", "_node_input_mask_abc123": {"repo": "o/r"}},
    )
    webhook = mocker.MagicMock(id="wh-1", user_id="runner")

    async def deliver():
        await router._execute_webhook_preset_trigger(
            preset, webhook, "wh-1", "push", {"event": 1}
        )

    return deliver


@pytest.mark.asyncio
async def test_a_triggered_run_in_an_org_its_owner_isnt_in_is_refused(
    mocker: MockerFixture,
):
    """A delivery to a preset tagged with an org its owner isn't in starts
    nothing, rather than running in the owner's own org."""
    mock_edb, _ = _mock_add_graph_execution_create_path(mocker)
    membership = _runner_is_not_in_the_given_org(mocker)
    deliver = _webhook_preset_delivery(mocker)

    await deliver()

    membership.assert_awaited_once_with("runner", "other-org", "other-team")
    mock_edb.create_graph_execution.assert_not_called()


@pytest.mark.asyncio
async def test_a_triggered_run_hands_the_trigger_only_its_config_and_payload(
    mocker: MockerFixture,
):
    """The preset's graph inputs are the run's inputs; the trigger node gets
    only its config and the payload. The run stays in the preset's org."""
    import backend.executor.utils as executor_utils

    mock_edb, _ = _mock_add_graph_execution_create_path(
        mocker, org_id="other-org", team_id="other-team"
    )
    deliver = _webhook_preset_delivery(mocker)

    await deliver()

    create_kwargs = mock_edb.create_graph_execution.call_args.kwargs
    assert (create_kwargs["organization_id"], create_kwargs["team_id"]) == (
        "other-org",
        "other-team",
    )
    validate = executor_utils.validate_and_construct_node_execution_input
    assert validate.call_args.kwargs["graph_inputs"] == {"topic": "news"}
    assert validate.call_args.kwargs["nodes_input_masks"] == {
        "abc123-0": {"repo": "o/r", "payload": {"event": 1}}
    }


@pytest.mark.asyncio
async def test_a_sub_run_in_an_org_its_user_left_is_refused(
    mocker: MockerFixture,
):
    """A sub-graph run is handed its parent's context. When its user has left
    the parent's org since, the sub-run is refused rather than billed to the
    user's own org."""
    from backend.data.execution import ExecutionContext
    from backend.util.exceptions import NotAuthorizedError

    mock_edb, _ = _mock_add_graph_execution_create_path(
        mocker, org_id="runner-org", team_id="runner-team"
    )
    _runner_is_not_in_the_given_org(mocker)
    parent_context = ExecutionContext(
        user_id="runner",
        parent_execution_id="parent-execution",
        organization_id="other-org",
        team_id="other-team",
    )

    with pytest.raises(NotAuthorizedError):
        await add_graph_execution(
            graph_id="g",
            user_id="runner",
            execution_context=parent_context,
            organization_id="other-org",
            team_id="other-team",
        )

    mock_edb.create_graph_execution.assert_not_called()


@pytest.mark.asyncio
async def test_a_sub_run_is_checked_against_the_run_that_starts_it(
    mocker: MockerFixture,
):
    """Which graph a sub-graph run may start depends on whose graph the run that
    starts it runs, so the check gets that run. A top-level run has none."""
    import backend.executor.utils as executor_utils
    from backend.data.execution import ExecutionContext

    _mock_add_graph_execution_create_path(mocker)

    await add_graph_execution(
        graph_id="g",
        user_id="runner",
        execution_context=ExecutionContext(
            user_id="runner", parent_execution_id="parent-execution"
        ),
    )
    await add_graph_execution(graph_id="g", user_id="runner")

    calls = executor_utils.validate_and_construct_node_execution_input.call_args_list
    parents = [call.kwargs["parent_graph_exec_id"] for call in calls]
    assert parents == ["parent-execution", None]


@pytest.mark.asyncio
async def test_the_org_check_runs_over_rpc_where_sub_runs_start(
    mocker: MockerFixture,
):
    """Sub-graph and scheduled runs start in processes without direct DB
    access, so the membership check has to go through the DB manager there."""
    import backend.executor.utils as executor_utils
    from backend.util.exceptions import NotAuthorizedError

    mock_edb, _ = _mock_add_graph_execution_create_path(mocker)
    executor_utils.prisma.is_connected.return_value = False
    rpc = mocker.MagicMock()
    rpc.create_graph_execution = mock_edb.create_graph_execution
    rpc.resolve_member_tenancy = mocker.AsyncMock(
        return_value=("runner-org", "runner-team")
    )
    mocker.patch(
        "backend.executor.utils.get_database_manager_async_client", return_value=rpc
    )

    with pytest.raises(NotAuthorizedError):
        await add_graph_execution(
            graph_id="g",
            user_id="runner",
            organization_id="other-org",
            team_id="other-team",
        )

    rpc.resolve_member_tenancy.assert_awaited_once_with(
        "runner", "other-org", "other-team"
    )
    mock_edb.create_graph_execution.assert_not_called()


@pytest.mark.asyncio
async def test_a_new_expert_run_isnt_put_through_the_org_check(
    mocker: MockerFixture,
):
    """An expert run keeps its own tenancy rule, so the check that refuses
    an org its runner isn't in doesn't apply to it."""
    mock_edb, _ = _mock_add_graph_execution_create_path(mocker)
    _mock_expert_personal_tenancy(mocker)
    membership = _runner_is_not_in_the_given_org(mocker)

    await add_graph_execution(
        graph_id="g",
        user_id="expert-owner",
        expert_id="expert-1",
        organization_id="shared-org",
        team_id="shared-team",
    )

    membership.assert_not_awaited()
    create_kwargs = mock_edb.create_graph_execution.call_args.kwargs
    assert (create_kwargs["organization_id"], create_kwargs["team_id"]) == (
        "personal-org",
        "personal-team",
    )


@pytest.mark.parametrize(
    "caller",
    ["no-context", "context-without-an-org", "org-passed-in", "context-in-another-org"],
)
@pytest.mark.asyncio
async def test_a_resumed_run_stays_in_the_org_it_started_in(
    mocker: MockerFixture, caller: str
):
    """A run resumed after a review or an admin requeue has already run in
    the org and team it's stored in, so it isn't moved out of them, even when
    its runner has left them since, and whatever the caller passes: the
    executor stops such a run when it picks it up. Review resume hands in a
    context that has no org yet. A caller naming the run's own org isn't put
    through the membership check either; one naming another org is refused
    (``test_requeue_rejects_caller_scope_mismatch``)."""
    from backend.data.execution import ExecutionContext

    context = {
        "context-without-an-org": ExecutionContext(user_id="runner"),
        "context-in-another-org": ExecutionContext(
            user_id="runner", organization_id="runner-org", team_id="runner-team"
        ),
    }.get(caller)
    organization_id, team_id = (
        ("other-org", "other-team") if caller == "org-passed-in" else (None, None)
    )
    _, execution_store, queue, captured = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id=None,
        organization_id="other-org",
        team_id="other-team",
    )
    membership = _runner_is_not_in_the_given_org(mocker)

    await add_graph_execution(
        graph_id="g",
        user_id="runner",
        graph_exec_id="existing-execution",
        execution_context=context,
        organization_id=organization_id,
        team_id=team_id,
    )

    membership.assert_not_called()
    context = captured["execution_context"]
    assert (context.organization_id, context.team_id) == ("other-org", "other-team")
    update = execution_store.update_graph_execution_stats.await_args.kwargs
    assert update["status"] == ExecutionStatus.QUEUED
    assert update["update_tenancy"] is False
    queue.publish_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_expert_execution_rejects_unavailable_expert_before_create(
    mocker: MockerFixture,
):
    from backend.api.features.experts.experts_db import ExpertNotFoundError

    mock_edb, _ = _mock_add_graph_execution_create_path(mocker)
    _, _, enforce_budget = _mock_expert_personal_tenancy(
        mocker, error=ExpertNotFoundError("guessed-expert")
    )

    with pytest.raises(ExpertNotFoundError):
        await add_graph_execution(
            graph_id="g",
            user_id="attacker",
            expert_id="guessed-expert",
            organization_id="victim-org",
            team_id="victim-team",
        )

    enforce_budget.assert_not_called()
    mock_edb.create_graph_execution.assert_not_called()


@pytest.mark.asyncio
async def test_expert_execution_rejects_missing_personal_tenancy(
    mocker: MockerFixture,
):
    from backend.api.features.experts.experts_db import (
        ExpertPrivateTenancyNotFoundError,
    )

    mock_edb, _ = _mock_add_graph_execution_create_path(mocker)
    _mock_expert_personal_tenancy(
        mocker, error=ExpertPrivateTenancyNotFoundError("expert-1")
    )

    with pytest.raises(ExpertPrivateTenancyNotFoundError):
        await add_graph_execution(graph_id="g", user_id="owner", expert_id="expert-1")

    mock_edb.create_graph_execution.assert_not_called()


@pytest.mark.asyncio
async def test_expert_requeue_keeps_persisted_expert_and_personal_tenancy(
    mocker: MockerFixture,
):
    from backend.data.execution import ExecutionContext

    _, _, _, captured = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id="expert-1",
        organization_id="personal-org",
        team_id="personal-team",
    )
    _, expert_store, enforce_budget = _mock_expert_personal_tenancy(mocker)
    caller_context = ExecutionContext(
        user_id="owner",
        organization_id="shared-org",
        team_id="shared-team",
        expert_id="expert-1",
    )

    await add_graph_execution(
        graph_id="g",
        user_id="owner",
        graph_exec_id="existing-execution",
        organization_id="shared-org",
        team_id="shared-team",
        execution_context=caller_context,
    )

    expert_store.resolve_private_expert_tenancy.assert_awaited_once_with(
        "owner", "expert-1"
    )
    enforce_budget.assert_awaited_once_with("owner", "expert-1", short_windows=False)
    context = captured["execution_context"]
    assert context.organization_id == "personal-org"
    assert context.team_id == "personal-team"
    assert context.expert_id == "expert-1"


@pytest.mark.asyncio
async def test_expert_requeue_admin_bypass_still_validates_personal_tenancy(
    mocker: MockerFixture,
):
    from backend.data.execution import ExecutionContext

    _, _, _, captured = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id="expert-1",
        organization_id="personal-org",
        team_id="personal-team",
    )
    _, expert_store, enforce_budget = _mock_expert_personal_tenancy(mocker)
    caller_context = ExecutionContext(
        user_id="owner",
        organization_id="personal-org",
        team_id="personal-team",
        expert_id="expert-1",
    )

    await add_graph_execution(
        graph_id="g",
        user_id="owner",
        graph_exec_id="existing-execution",
        bypass_paywall=True,
        execution_context=caller_context,
    )

    expert_store.resolve_private_expert_tenancy.assert_awaited_once_with(
        "owner", "expert-1"
    )
    enforce_budget.assert_not_called()
    context = captured["execution_context"]
    assert context.organization_id == "personal-org"
    assert context.team_id == "personal-team"
    assert context.expert_id == "expert-1"


@pytest.mark.asyncio
async def test_expert_requeue_admin_bypass_recovers_when_expert_is_gone(
    mocker: MockerFixture,
):
    """Admin recovery (bypass_paywall=True) must still be able to requeue a
    stuck expert execution whose expert was archived/deleted mid-run: tenancy
    resolution fails, so the execution's persisted tenancy is used instead."""
    from backend.api.features.experts.experts_db import ExpertNotFoundError

    _, execution_store, queue, captured = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id="expert-1",
        organization_id="personal-org",
        team_id="personal-team",
    )
    _, expert_store, enforce_budget = _mock_expert_personal_tenancy(
        mocker, error=ExpertNotFoundError("expert-1")
    )

    await add_graph_execution(
        graph_id="g",
        user_id="owner",
        graph_exec_id="existing-execution",
        bypass_paywall=True,
    )

    expert_store.resolve_private_expert_tenancy.assert_awaited_once_with(
        "owner", "expert-1"
    )
    enforce_budget.assert_not_called()
    context = captured["execution_context"]
    assert context.organization_id == "personal-org"
    assert context.team_id == "personal-team"
    assert context.expert_id == "expert-1"
    queue.publish_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_expert_requeue_without_bypass_still_fails_when_expert_is_gone(
    mocker: MockerFixture,
):
    """The tenancy fallback is admin-only: a non-admin requeue of an
    execution whose expert vanished keeps the strict 404 behavior."""
    from backend.api.features.experts.experts_db import ExpertNotFoundError

    _, execution_store, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id="expert-1",
        organization_id="personal-org",
        team_id="personal-team",
    )
    _mock_expert_personal_tenancy(mocker, error=ExpertNotFoundError("expert-1"))

    with pytest.raises(ExpertNotFoundError):
        await add_graph_execution(
            graph_id="g",
            user_id="owner",
            graph_exec_id="existing-execution",
        )

    queue.publish_message.assert_not_called()


@pytest.mark.asyncio
async def test_expert_requeue_uses_current_tenancy_after_conversion(
    mocker: MockerFixture,
):
    _, execution_store, queue, captured = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id="expert-1",
        organization_id="old-personal-org",
        team_id="old-personal-team",
    )
    _, expert_store, enforce_budget = _mock_expert_personal_tenancy(
        mocker,
        organization_id="current-personal-org",
        team_id="current-personal-team",
    )

    await add_graph_execution(
        graph_id="g",
        user_id="owner",
        graph_exec_id="existing-execution",
    )

    expert_store.resolve_private_expert_tenancy.assert_awaited_once_with(
        "owner", "expert-1"
    )
    enforce_budget.assert_awaited_once_with("owner", "expert-1", short_windows=False)
    context = captured["execution_context"]
    assert context.organization_id == "current-personal-org"
    assert context.team_id == "current-personal-team"
    assert context.expert_id == "expert-1"
    execution_store.update_graph_execution_stats.assert_awaited_once()
    queue.publish_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_expert_requeue_clears_legacy_team_when_personal_team_is_none(
    mocker: MockerFixture,
):
    _, execution_store, _, captured = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id="expert-1",
        organization_id="shared-org",
        team_id="shared-team",
    )
    _mock_expert_personal_tenancy(mocker, organization_id="personal-org", team_id=None)

    await add_graph_execution(
        graph_id="g", user_id="owner", graph_exec_id="existing-execution"
    )

    context = captured["execution_context"]
    assert context.organization_id == "personal-org"
    assert context.team_id is None
    update_kwargs = execution_store.update_graph_execution_stats.await_args.kwargs
    assert update_kwargs["update_tenancy"] is True
    assert update_kwargs["organization_id"] == "personal-org"
    assert update_kwargs["team_id"] is None


@pytest.mark.asyncio
async def test_expert_requeue_rejects_caller_supplied_expert_swap(
    mocker: MockerFixture,
):
    _, execution_store, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id="expert-1",
        organization_id="personal-org",
        team_id="personal-team",
    )
    get_experts_db, _, enforce_budget = _mock_expert_personal_tenancy(mocker)

    with pytest.raises(ValueError, match="does not match"):
        await add_graph_execution(
            graph_id="g",
            user_id="owner",
            graph_exec_id="existing-execution",
            expert_id="expert-2",
        )

    get_experts_db.assert_not_called()
    enforce_budget.assert_not_called()
    execution_store.update_graph_execution_stats.assert_not_called()
    queue.publish_message.assert_not_called()


@pytest.mark.asyncio
async def test_expert_requeue_rejects_context_expert_swap(
    mocker: MockerFixture,
):
    from backend.data.execution import ExecutionContext

    _, execution_store, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker,
        expert_id="expert-1",
        organization_id="personal-org",
        team_id="personal-team",
    )
    get_experts_db, _, enforce_budget = _mock_expert_personal_tenancy(mocker)
    forged_context = ExecutionContext(user_id="owner", expert_id="expert-2")

    with pytest.raises(ValueError, match="does not match"):
        await add_graph_execution(
            graph_id="g",
            user_id="owner",
            graph_exec_id="existing-execution",
            execution_context=forged_context,
        )

    get_experts_db.assert_not_called()
    enforce_budget.assert_not_called()
    execution_store.update_graph_execution_stats.assert_not_called()
    queue.publish_message.assert_not_called()


@pytest.mark.asyncio
async def test_add_graph_execution_resolves_unique_installed_scope(
    mocker: MockerFixture,
):
    """An unscoped call uses the graph's uniquely installed tenant."""
    mock_edb, mock_resolve_scope = _mock_add_graph_execution_create_path(
        mocker, org_id="org-x", team_id="team-x"
    )

    await add_graph_execution(graph_id="g", user_id="user-1")

    mock_resolve_scope.assert_awaited_once_with("user-1", "g", None)
    create_kwargs = mock_edb.create_graph_execution.call_args.kwargs
    assert create_kwargs["organization_id"] == "org-x"
    assert create_kwargs["team_id"] == "team-x"


@pytest.mark.asyncio
async def test_add_graph_execution_without_unique_scope_is_refused(
    mocker: MockerFixture,
):
    mock_edb, _ = _mock_add_graph_execution_create_path(
        mocker, org_id=None, team_id=None
    )
    with pytest.raises(GraphNotInLibraryError):
        await add_graph_execution(graph_id="g", user_id="user-1")
    mock_edb.create_graph_execution.assert_not_called()


@pytest.mark.asyncio
async def test_add_graph_execution_explicit_org_not_overridden(
    mocker: MockerFixture,
):
    """CREATE path with an explicit org â†’ the fallback does NOT fire; the
    caller's org/team are passed through untouched."""
    mock_edb, mock_resolve_scope = _mock_add_graph_execution_create_path(
        mocker, org_id="fallback-org", team_id="fallback-team"
    )

    await add_graph_execution(
        graph_id="g",
        user_id="user-1",
        organization_id="explicit-org",
        team_id="explicit-team",
    )

    mock_resolve_scope.assert_not_called()
    create_kwargs = mock_edb.create_graph_execution.call_args.kwargs
    assert create_kwargs["organization_id"] == "explicit-org"
    assert create_kwargs["team_id"] == "explicit-team"


@pytest.mark.asyncio
async def test_add_graph_execution_explicit_team_id_preserved_when_org_absent(
    mocker: MockerFixture,
):
    """An explicit team_id with no org must NOT be clobbered by the default-
    team lookup — the fallback only fires when BOTH fields are unset."""
    mock_edb, mock_resolve_scope = _mock_add_graph_execution_create_path(
        mocker, org_id="fallback-org", team_id="fallback-team"
    )

    await add_graph_execution(
        graph_id="g",
        user_id="user-1",
        organization_id=None,
        team_id="explicit-team",
    )

    mock_resolve_scope.assert_not_called()
    create_kwargs = mock_edb.create_graph_execution.call_args.kwargs
    assert create_kwargs["team_id"] == "explicit-team"
    assert create_kwargs["organization_id"] is None


@pytest.mark.asyncio
async def test_add_graph_execution_scope_lookup_failure_is_refused(
    mocker: MockerFixture,
):
    mock_edb, resolve = _mock_add_graph_execution_create_path(mocker)
    resolve.side_effect = RuntimeError("scope unavailable")
    with pytest.raises(RuntimeError, match="scope unavailable"):
        await add_graph_execution(graph_id="g", user_id="user-1")
    mock_edb.create_graph_execution.assert_not_called()


@pytest.mark.asyncio
async def test_add_graph_execution_subgraph_untenanted_parent_triggers_fallback(
    mocker: MockerFixture,
):
    """A sub-graph inheriting an untenanted parent arrives with
    organization_id=None (AgentExecutorBlock passes
    execution_context.organization_id) â†’ the fallback fires and the child row
    is born tenanted."""
    from backend.data.execution import ExecutionContext

    mock_edb, mock_resolve_scope = _mock_add_graph_execution_create_path(
        mocker, org_id="org-sub", team_id="team-sub"
    )
    # The parent's own context, as AgentExecutorBlock passes it on: the
    # parent's workflow, not the sub-graph's, which would be running itself
    parent_ctx = ExecutionContext(
        user_id="user-1",
        graph_id="parent-graph",
        graph_exec_id="parent-123",
        graph_version=1,
        parent_execution_id="parent-123",
        organization_id=None,
        team_id=None,
    )

    await add_graph_execution(
        graph_id="g",
        user_id="user-1",
        execution_context=parent_ctx,
        organization_id=None,
        team_id=None,
    )

    mock_resolve_scope.assert_awaited_once_with("user-1", "g", None)
    create_kwargs = mock_edb.create_graph_execution.call_args.kwargs
    assert create_kwargs["organization_id"] == "org-sub"
    assert create_kwargs["team_id"] == "team-sub"
    assert create_kwargs["parent_graph_exec_id"] == "parent-123"


@pytest.mark.asyncio
async def test_new_child_derives_root_from_persisted_parent_not_caller_context(
    mocker: MockerFixture,
):
    from backend.data.execution import ExecutionContext

    mock_edb, _ = _mock_add_graph_execution_create_path(
        mocker, org_id="org-sub", team_id="team-sub"
    )
    caller_context = ExecutionContext(
        user_id="user-1",
        parent_execution_id="persisted-parent",
        root_execution_id="forged-root",
    )

    await add_graph_execution(
        graph_id="g",
        user_id="user-1",
        execution_context=caller_context,
    )

    context = mock_edb.create_graph_execution.return_value.to_graph_execution_entry.call_args.kwargs[
        "execution_context"
    ]
    assert context.parent_execution_id == "persisted-parent"
    assert context.root_execution_id == "persisted-parent"


@pytest.mark.asyncio
async def test_new_child_rejects_missing_parent_even_with_caller_root(
    mocker: MockerFixture,
):
    from backend.data.execution import ExecutionContext

    mock_edb, _ = _mock_add_graph_execution_create_path(mocker)
    mock_edb.get_graph_execution = mocker.AsyncMock(return_value=None)

    with pytest.raises(ValueError, match="missing parent #missing-parent"):
        await add_graph_execution(
            graph_id="g",
            user_id="user-1",
            execution_context=ExecutionContext(
                user_id="user-1",
                parent_execution_id="missing-parent",
                root_execution_id="forged-root",
            ),
        )

    mock_edb.create_graph_execution.assert_not_awaited()


def _counter(name: str, **labels) -> float:
    from prometheus_client import REGISTRY

    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.mark.asyncio
async def test_add_graph_execution_records_outcome(mocker):
    """Every caller of the shared execute path must feed
    autogpt_graph_executions_total; before this only the legacy v1 route did."""
    from unittest.mock import AsyncMock

    from backend.executor import utils
    from backend.util.exceptions import GraphValidationError, UserPaywalledError

    def n(status):
        return _counter("autogpt_graph_executions_total", status=status)

    ok, verr, err = n("success"), n("validation_error"), n("error")

    mocker.patch.object(utils, "_add_graph_execution", AsyncMock(return_value="row"))
    assert await utils.add_graph_execution(graph_id="g", user_id="u") == "row"
    assert n("success") == ok + 1

    mocker.patch.object(
        utils,
        "_add_graph_execution",
        AsyncMock(side_effect=GraphValidationError("bad", {})),
    )
    with pytest.raises(GraphValidationError):
        await utils.add_graph_execution(graph_id="g", user_id="u")
    assert n("validation_error") == verr + 1

    mocker.patch.object(
        utils, "_add_graph_execution", AsyncMock(side_effect=RuntimeError("boom"))
    )
    with pytest.raises(RuntimeError):
        await utils.add_graph_execution(graph_id="g", user_id="u")
    assert n("error") == err + 1

    # A paywall is a policy gate, not an execute outcome: nothing is counted.
    mocker.patch.object(
        utils, "_add_graph_execution", AsyncMock(side_effect=UserPaywalledError("pay"))
    )
    with pytest.raises(UserPaywalledError):
        await utils.add_graph_execution(graph_id="g", user_id="u")
    assert (n("success"), n("validation_error"), n("error")) == (
        ok + 1,
        verr + 1,
        err + 1,
    )


# ============ Spend approval (SECRT-2599) ============ #


def _spend_needed():
    from backend.api.features.experts.spend_approval import SpendApprovalNeeded

    return SpendApprovalNeeded(
        expert_id="expert-1", expert_name="Ada", spent=250, threshold=250, window="week"
    )


def _mock_spend_gate(mocker: MockerFixture, needed):
    required = mocker.patch(
        "backend.executor.utils._spend_approval_required",
        new=mocker.AsyncMock(return_value=needed),
    )
    park = mocker.patch(
        "backend.executor.utils._park_for_spend_approval", new=mocker.AsyncMock()
    )
    queue = mocker.AsyncMock()
    mocker.patch("backend.executor.utils.get_async_execution_queue", return_value=queue)
    return required, park, queue


@pytest.mark.asyncio
async def test_expert_execution_at_threshold_is_parked_unpublished(
    mocker: MockerFixture,
):
    mock_edb, _ = _mock_add_graph_execution_create_path(mocker)
    _mock_expert_personal_tenancy(mocker)
    needed = _spend_needed()
    required, park, queue = _mock_spend_gate(mocker, needed)
    reported: list[str] = []

    async def report(run_id: str) -> None:
        reported.append(run_id)

    with reporting_started_runs(report):
        result = await add_graph_execution(
            graph_id="g", user_id="owner", expert_id="expert-1"
        )

    required.assert_awaited_once_with("owner", "expert-1")
    assert result.status == ExecutionStatus.REVIEW
    # Parked, it starts once approved, so a retry key must keep pointing at it.
    assert reported == ["exec-id"]
    park_kwargs = park.await_args.kwargs
    assert park_kwargs["graph_exec_id"] == "exec-id"
    assert park_kwargs["needed"] is needed
    mock_edb.update_graph_execution_stats.assert_not_awaited()
    queue.publish_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_expert_execution_below_threshold_publishes(mocker: MockerFixture):
    mock_edb, _ = _mock_add_graph_execution_create_path(mocker)
    _mock_expert_personal_tenancy(mocker)
    _, park, queue = _mock_spend_gate(mocker, None)

    result = await add_graph_execution(
        graph_id="g", user_id="owner", expert_id="expert-1"
    )

    park.assert_not_awaited()
    assert mock_edb.update_graph_execution_stats.await_args.kwargs["status"] == (
        ExecutionStatus.QUEUED
    )
    queue.publish_message.assert_awaited_once()
    assert result.status == ExecutionStatus.QUEUED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {"dry_run": True},
        {"bypass_paywall": True},
        {"execution_context": ExecutionContext(parent_execution_id="parent-exec")},
    ],
    ids=["dry_run", "admin_bypass", "nested_sub_graph"],
)
async def test_spend_gate_skips_dry_admin_and_nested_runs(
    mocker: MockerFixture, extra: dict
):
    _mock_add_graph_execution_create_path(mocker)
    _mock_expert_personal_tenancy(mocker)
    required, park, queue = _mock_spend_gate(mocker, _spend_needed())

    await add_graph_execution(
        graph_id="g", user_id="owner", expert_id="expert-1", **extra
    )

    required.assert_not_awaited()
    park.assert_not_awaited()
    queue.publish_message.assert_awaited_once()


def _mock_parked_resume(mocker: MockerFixture, decision):
    graph_exec, store, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker, expert_id="expert-1", organization_id="org", team_id="team"
    )
    graph_exec.status = ExecutionStatus.REVIEW
    store.update_graph_execution_stats = mocker.AsyncMock(
        return_value=mocker.MagicMock(status=ExecutionStatus.QUEUED)
    )
    _mock_expert_personal_tenancy(mocker)
    mocker.patch(
        "backend.executor.utils._parked_spend_decision",
        new=mocker.AsyncMock(return_value=decision),
    )
    return graph_exec, store, queue


@pytest.mark.asyncio
async def test_parked_execution_stays_parked_while_waiting(mocker: MockerFixture):
    graph_exec, store, queue = _mock_parked_resume(mocker, ReviewStatus.WAITING)

    result = await add_graph_execution(
        graph_id="g", user_id="owner", graph_exec_id="existing-execution"
    )

    assert result is graph_exec
    store.update_graph_execution_stats.assert_not_awaited()
    queue.publish_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_declined_execution_is_terminated_not_run(mocker: MockerFixture):
    graph_exec, store, queue = _mock_parked_resume(mocker, ReviewStatus.REJECTED)

    result = await add_graph_execution(
        graph_id="g", user_id="owner", graph_exec_id="existing-execution"
    )

    assert result.status == ExecutionStatus.TERMINATED
    assert store.update_graph_execution_stats.await_args.kwargs["status"] == (
        ExecutionStatus.TERMINATED
    )
    queue.publish_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "decision", [ReviewStatus.APPROVED, None], ids=["approved", "hitl"]
)
async def test_approved_or_hitl_review_resumes(mocker: MockerFixture, decision):
    _, store, queue = _mock_parked_resume(mocker, decision)

    await add_graph_execution(
        graph_id="g", user_id="owner", graph_exec_id="existing-execution"
    )

    assert store.update_graph_execution_stats.await_args.kwargs["status"] == (
        ExecutionStatus.QUEUED
    )
    queue.publish_message.assert_awaited_once()


# ============================================================================
# A resumed sub-graph run from before runs kept their human-in-the-loop safe mode
# (`get_started_safe_mode`) takes that of the runs that nested it as a floor over
# its own graph's setting. The others: `request_path/resumed_run_setting_test.py`.
# ============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_hitl", [True, False])
async def test_resume_of_a_subgraph_keeps_the_safe_mode_of_the_run_that_nested_it(
    mocker: MockerFixture, parent_hitl: bool
):
    """A resumed sub-graph keeps the safe mode of the run that nested it."""
    from backend.data.execution import ExecutionContext

    graph_exec, execution_store, _, captured = _mock_add_graph_execution_requeue_path(
        mocker, expert_id=None, organization_id="org", team_id="team"
    )
    graph_exec.trigger_source = ExecutionTrigger.SUBGRAPH.value
    graph_exec.trigger_ref = "parent-exec"
    execution_store.get_graph_execution_meta = mocker.AsyncMock(
        return_value=mocker.MagicMock(
            graph_id="parent-graph",
            graph_version=2,
            organization_id="org",
            team_id="team",
            trigger_source=ExecutionTrigger.MANUAL.value,
            trigger_ref=None,
        )
    )

    async def settings(user_id, graph_id, graph_version, organization_id, team_id):
        assert (organization_id, team_id) == ("org", "team")
        if graph_id == "parent-graph":
            return GraphSettings(human_in_the_loop_safe_mode=parent_hitl)
        return GraphSettings(human_in_the_loop_safe_mode=False)

    mocker.patch("backend.executor.utils.graph_db").get_graph_settings = (
        mocker.AsyncMock(side_effect=settings)
    )

    # As review resume builds it: from the sub-graph's own settings.
    await add_graph_execution(
        graph_id="g",
        user_id="u",
        graph_exec_id="existing-execution",
        execution_context=ExecutionContext(human_in_the_loop_safe_mode=False),
    )

    context = captured["execution_context"]
    assert context.human_in_the_loop_safe_mode is parent_hitl


@pytest.mark.asyncio
async def test_resume_of_a_subgraph_whose_parent_is_gone_keeps_the_safe_mode(
    mocker: MockerFixture,
):
    from backend.data.execution import ExecutionContext

    graph_exec, execution_store, _, captured = _mock_add_graph_execution_requeue_path(
        mocker, expert_id=None, organization_id="org", team_id="team"
    )
    graph_exec.trigger_source = ExecutionTrigger.SUBGRAPH.value
    graph_exec.trigger_ref = "deleted-parent"
    execution_store.get_graph_execution_meta = mocker.AsyncMock(return_value=None)

    await add_graph_execution(
        graph_id="g",
        user_id="u",
        graph_exec_id="existing-execution",
        execution_context=ExecutionContext(human_in_the_loop_safe_mode=False),
    )

    context = captured["execution_context"]
    assert context.human_in_the_loop_safe_mode is True


@pytest.mark.asyncio
async def test_resume_of_a_top_level_run_keeps_its_own_safe_mode(
    mocker: MockerFixture,
):
    from backend.data.execution import ExecutionContext

    _, execution_store, _, captured = _mock_add_graph_execution_requeue_path(
        mocker, expert_id=None, organization_id="org", team_id="team"
    )
    execution_store.get_graph_execution_meta = mocker.AsyncMock()

    await add_graph_execution(
        graph_id="g",
        user_id="u",
        graph_exec_id="existing-execution",
        execution_context=ExecutionContext(human_in_the_loop_safe_mode=False),
    )

    context = captured["execution_context"]
    assert context.human_in_the_loop_safe_mode is False
    execution_store.get_graph_execution_meta.assert_not_awaited()


@pytest.mark.asyncio
async def test_subgraph_inherits_the_safe_mode_through_its_context(
    mocker: MockerFixture,
):
    """The parent's own setting, off here, reaches the sub-graph's run."""
    from backend.blocks.agent import AgentExecutorBlock
    from backend.data.execution import ExecutionContext

    add = mocker.patch(
        "backend.executor.utils.add_graph_execution",
        new=mocker.AsyncMock(side_effect=RuntimeError("stop after the call")),
    )
    block = AgentExecutorBlock()
    parent_context = ExecutionContext(human_in_the_loop_safe_mode=False)
    with pytest.raises(RuntimeError, match="stop after the call"):
        async for _ in block.run(
            block.input_schema(
                user_id="u",
                graph_id="child",
                graph_version=1,
                agent_name="child",
                input_schema={},
                output_schema={},
                inputs={},
            ),
            graph_exec_id="parent-exec",
            execution_context=parent_context,
        ):
            pass

    child_context = add.await_args.kwargs["execution_context"]
    assert child_context.human_in_the_loop_safe_mode is False


# ============================================================================
# Admin requeue of a stuck QUEUED execution (#15282). QUEUED -> QUEUED is not
# a valid status transition, so the CAS always "failed" and the publish was
# silently skipped while the admin route reported success.
# ============================================================================


def test_queued_is_not_a_valid_source_for_queued():
    """Admin recovery republishes a still-QUEUED row; it must not open
    QUEUED → QUEUED for every caller."""
    from backend.data.execution import VALID_STATUS_TRANSITIONS

    assert (
        ExecutionStatus.QUEUED not in VALID_STATUS_TRANSITIONS[ExecutionStatus.QUEUED]
    )


@pytest.mark.asyncio
async def test_admin_requeue_publishes_queued_execution_without_cas(
    mocker: MockerFixture,
):
    _, execution_store, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker, expert_id=None, organization_id="org-1", team_id="team-1"
    )

    await add_graph_execution(
        graph_id="g",
        user_id="owner",
        graph_exec_id="existing-execution",
        bypass_paywall=True,
        admin_requeue=True,
    )

    queue.publish_message.assert_awaited_once()
    for call in execution_store.update_graph_execution_stats.await_args_list:
        assert call.kwargs.get("status") != ExecutionStatus.QUEUED


@pytest.mark.asyncio
@pytest.mark.parametrize("admin_requeue, counted", [(True, 0), (False, 1)])
async def test_only_a_run_that_was_not_counted_yet_counts_for_onboarding(
    mocker: MockerFixture, admin_requeue: bool, counted: int
):
    """An admin requeue republishes a run counted when it was first queued, so
    it must not add to the user's run count and streak again. A resume, e.g.
    of a run parked for spend approval before it was ever queued, still
    counts."""
    _mock_add_graph_execution_requeue_path(
        mocker, expert_id=None, organization_id="org-1", team_id="team-1"
    )

    await add_graph_execution(
        graph_id="g",
        user_id="owner",
        graph_exec_id="existing-execution",
        bypass_paywall=True,
        admin_requeue=admin_requeue,
    )

    from backend.executor import utils as executor_utils

    increment = executor_utils.onboarding_db.increment_onboarding_runs
    assert increment.await_count == counted


@pytest.mark.asyncio
async def test_admin_requeue_keeps_a_dry_run_dry(mocker: MockerFixture):
    graph_exec, _, queue, captured = _mock_add_graph_execution_requeue_path(
        mocker, expert_id=None, organization_id="org-1", team_id="team-1"
    )
    graph_exec.is_dry_run = True

    await add_graph_execution(
        graph_id="g",
        user_id="owner",
        graph_exec_id="existing-execution",
        bypass_paywall=True,
        admin_requeue=True,
    )

    assert captured["execution_context"].dry_run is True
    queue.publish_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_admin_requeue_publish_failure_leaves_the_run_queued(
    mocker: MockerFixture,
):
    """A broker error during admin recovery must not fail the user's run: it
    stays QUEUED, where the requeue tools can reach it again."""
    _, execution_store, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker, expert_id=None, organization_id="org-1", team_id="team-1"
    )
    queue.publish_message.side_effect = ConnectionError("broker down")

    with pytest.raises(ConnectionError):
        await add_graph_execution(
            graph_id="g",
            user_id="owner",
            graph_exec_id="existing-execution",
            bypass_paywall=True,
            admin_requeue=True,
        )

    execution_store.update_node_execution_status_batch.assert_not_called()
    for call in execution_store.update_graph_execution_stats.await_args_list:
        assert call.kwargs.get("status") != ExecutionStatus.FAILED


@pytest.mark.asyncio
async def test_admin_requeue_of_expert_run_persists_tenancy_without_a_status_write(
    mocker: MockerFixture,
):
    _, execution_store, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker, expert_id="expert-1", organization_id="org-1", team_id="team-1"
    )
    _mock_expert_personal_tenancy(
        mocker, organization_id="current-org", team_id="current-team"
    )

    await add_graph_execution(
        graph_id="g",
        user_id="owner",
        graph_exec_id="existing-execution",
        bypass_paywall=True,
        admin_requeue=True,
    )

    execution_store.update_graph_execution_stats.assert_awaited_once_with(
        graph_exec_id="existing-execution",
        update_tenancy=True,
        organization_id="current-org",
        team_id="current-team",
        human_in_the_loop_safe_mode=True,
    )
    queue.publish_message.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        ExecutionStatus.RUNNING,
        ExecutionStatus.REVIEW,
        ExecutionStatus.TERMINATED,
        ExecutionStatus.FAILED,
        ExecutionStatus.COMPLETED,
    ],
)
async def test_admin_requeue_leaves_a_row_that_left_queued_alone(
    mocker: MockerFixture, status: ExecutionStatus
):
    """The row left QUEUED between the admin's select and the requeue. Admin
    recovery must not resume it: TERMINATED and REVIEW are valid sources for
    the QUEUED CAS, so without the status guard a stopped run would restart."""
    graph_exec, execution_store, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker, expert_id=None, organization_id="org-1", team_id="team-1"
    )
    graph_exec.status = status
    # The CAS would succeed if it ran, as it does for TERMINATED/REVIEW rows.
    execution_store.update_graph_execution_stats = mocker.AsyncMock(
        return_value=mocker.MagicMock(status=ExecutionStatus.QUEUED)
    )
    recorded = mocker.patch("backend.executor.utils.record_graph_execution")

    with pytest.raises(ExecutionNotRequeuedError):
        await add_graph_execution(
            graph_id="g",
            user_id="owner",
            graph_exec_id="existing-execution",
            bypass_paywall=True,
            admin_requeue=True,
        )

    queue.publish_message.assert_not_called()
    execution_store.update_graph_execution_stats.assert_not_called()
    execution_store.update_node_execution_status_batch.assert_not_called()
    # A refusal is not an execute outcome: no "error" in the executions metric.
    recorded.assert_not_called()


@pytest.mark.asyncio
async def test_admin_requeue_of_a_run_picked_up_meanwhile_publishes_nothing(
    mocker: MockerFixture,
):
    """The run was QUEUED when the requeue first read it, but the executor
    picked it up before the publish. The requeue is refused, not counted, and
    leaves the run alone."""
    _, execution_store, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker, expert_id=None, organization_id="org-1", team_id="team-1"
    )
    execution_store.get_graph_execution_meta = mocker.AsyncMock(
        return_value=mocker.MagicMock(status=ExecutionStatus.RUNNING)
    )
    recorded = mocker.patch("backend.executor.utils.record_graph_execution")

    with pytest.raises(ExecutionNotRequeuedError):
        await add_graph_execution(
            graph_id="g",
            user_id="owner",
            graph_exec_id="existing-execution",
            bypass_paywall=True,
            admin_requeue=True,
        )

    queue.publish_message.assert_not_called()
    execution_store.update_node_execution_status_batch.assert_not_called()
    recorded.assert_not_called()


@pytest.mark.asyncio
async def test_admin_requeue_needs_an_existing_execution():
    with pytest.raises(ValueError):
        await add_graph_execution(
            graph_id="g",
            user_id="owner",
            bypass_paywall=True,
            admin_requeue=True,
        )


@pytest.mark.asyncio
async def test_non_admin_requeue_keeps_silent_skip_when_cas_fails(
    mocker: MockerFixture,
):
    """User resume keeps the tolerant behavior: a lost CAS race is a no-op."""
    _, execution_store, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker, expert_id=None, organization_id="org-1", team_id="team-1"
    )
    execution_store.update_graph_execution_stats = mocker.AsyncMock(return_value=None)
    # Avoid the real entitlement client (retries forever without a local service).
    mocker.patch(
        "backend.executor.utils.require_entitlement",
        new=mocker.AsyncMock(return_value=None),
    )

    await add_graph_execution(
        graph_id="g",
        user_id="owner",
        graph_exec_id="existing-execution",
    )

    queue.publish_message.assert_not_called()


@pytest.mark.asyncio
async def test_bypass_paywall_alone_does_not_skip_the_queued_cas(
    mocker: MockerFixture,
):
    """bypass_paywall is billing. Without admin_requeue, a QUEUED row still
    loses the CAS and must not be republished."""
    _, execution_store, queue, _ = _mock_add_graph_execution_requeue_path(
        mocker, expert_id=None, organization_id="org-1", team_id="team-1"
    )
    execution_store.update_graph_execution_stats = mocker.AsyncMock(return_value=None)

    await add_graph_execution(
        graph_id="g",
        user_id="owner",
        graph_exec_id="existing-execution",
        bypass_paywall=True,
    )

    queue.publish_message.assert_not_called()
    for call in execution_store.update_graph_execution_stats.await_args_list:
        assert call.kwargs.get("status") == ExecutionStatus.QUEUED


# ============================================================================
# Resume path: identity (#15300) and run-time credential masks (#15266).
# Uses a real GraphExecutionWithNodes and decodes the real published entry,
# so a mock can't paper over a missing field.
# ============================================================================


def _resumable_graph_exec(**overrides):
    from backend.data.execution import GraphExecutionWithNodes

    fields: dict = dict(
        id="exec-resume-real",
        user_id="row-user",
        graph_id="row-graph",
        graph_version=3,
        inputs={},
        outputs={},
        credential_inputs=None,
        nodes_input_masks=None,
        preset_id=None,
        status=ExecutionStatus.REVIEW,
        stats=None,
        node_executions=[],
        organization_id="org-row",
        team_id="team-row",
    )
    fields.update(overrides)
    return GraphExecutionWithNodes(**fields)


async def _resume_and_capture_entry(
    mocker: MockerFixture, graph_exec, graph=None, **add_kwargs
):
    """Resume ``graph_exec`` with a review-resume style partial context and
    return the GraphExecutionEntry that was published to the queue."""
    from backend.data.execution import ExecutionContext, GraphExecutionEntry
    from backend.executor.utils import add_graph_execution

    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    mocker.patch(
        "backend.executor.utils.require_entitlement",
        new=mocker.AsyncMock(return_value=None),
    )
    mock_edb = mocker.patch("backend.executor.utils.execution_db")
    mock_edb.get_graph_execution = mocker.AsyncMock(return_value=graph_exec)
    mock_edb.get_graph_execution_meta = mocker.AsyncMock(return_value=graph_exec)
    mock_edb.get_started_safe_mode = mocker.AsyncMock(return_value=None)
    mock_edb.update_graph_execution_stats = mocker.AsyncMock(
        return_value=graph_exec.model_copy(update={"status": ExecutionStatus.QUEUED})
    )
    mock_gdb = mocker.patch("backend.executor.utils.graph_db")
    mock_gdb.get_graph = mocker.AsyncMock(return_value=graph)
    queue = mocker.AsyncMock()
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        new=mocker.AsyncMock(return_value=queue),
    )
    mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus"
    ).return_value = mocker.MagicMock(publish=mocker.AsyncMock())

    # What process_review_action passes: safety/user settings, no identity.
    review_resume_ctx = ExecutionContext(
        human_in_the_loop_safe_mode=True,
        user_timezone="UTC",
        workspace_id="ws-1",
    )
    await add_graph_execution(
        graph_id=graph_exec.graph_id,
        user_id=graph_exec.user_id,
        graph_exec_id=graph_exec.id,
        execution_context=review_resume_ctx,
        **add_kwargs,
    )

    queue.publish_message.assert_awaited_once()
    return GraphExecutionEntry.model_validate_json(
        queue.publish_message.call_args.kwargs["message"]
    )


@pytest.mark.asyncio
async def test_resume_pins_execution_identity_from_the_row(mocker: MockerFixture):
    """#15300: review-resume passed a context without graph_exec_id, so the
    executor skipped a resumed step's stored review on resume."""
    entry = await _resume_and_capture_entry(mocker, _resumable_graph_exec())

    ctx = entry.execution_context
    assert ctx.graph_exec_id == "exec-resume-real"
    assert ctx.user_id == "row-user"
    assert ctx.graph_id == "row-graph"
    assert ctx.graph_version == 3
    assert ctx.root_execution_id == "exec-resume-real"
    # Caller-supplied settings survive the pin.
    assert ctx.workspace_id == "ws-1"
    assert ctx.organization_id == "org-row"


@pytest.mark.asyncio
async def test_admin_requeue_pins_execution_identity_from_the_row(
    mocker: MockerFixture,
):
    """Merged #15324 identity pinning still applies on an admin republish."""
    entry = await _resume_and_capture_entry(
        mocker,
        _resumable_graph_exec(status=ExecutionStatus.QUEUED),
        admin_requeue=True,
        bypass_paywall=True,
    )

    ctx = entry.execution_context
    assert ctx.graph_exec_id == "exec-resume-real"
    assert ctx.user_id == "row-user"
    assert ctx.graph_id == "row-graph"
    assert ctx.graph_version == 3
    assert ctx.root_execution_id == "exec-resume-real"
    assert ctx.organization_id == "org-row"


def _github_creds():
    from backend.data.model import CredentialsMetaInput

    return CredentialsMetaInput(
        id="cred-1", title="GitHub", provider="github", type="api_key"
    )


def _graph_with_credentials_input(mocker: MockerFixture):
    graph = mocker.MagicMock()
    graph.regular_credentials_inputs = {
        "github_credentials": (None, {("github-node", "credentials")}, True)
    }
    return graph


@pytest.mark.asyncio
async def test_resume_rebuilds_credential_masks_from_row(mocker: MockerFixture):
    """#15266: credentials picked in the run dialog are persisted as
    credential_inputs, not as masks; resume must recompile them."""
    graph_exec = _resumable_graph_exec(
        credential_inputs={"github_credentials": _github_creds()},
        nodes_input_masks={},
    )

    entry = await _resume_and_capture_entry(
        mocker, graph_exec, graph=_graph_with_credentials_input(mocker)
    )

    assert entry.nodes_input_masks is not None
    assert entry.nodes_input_masks["github-node"]["credentials"] == {
        "id": "cred-1",
        "title": "GitHub",
        "provider": "github",
        "type": "api_key",
    }


@pytest.mark.asyncio
async def test_resume_raw_masks_override_rebuilt_credentials(mocker: MockerFixture):
    """Same precedence as the create path: explicit masks win."""
    graph_exec = _resumable_graph_exec(
        credential_inputs={"github_credentials": _github_creds()},
        nodes_input_masks={"github-node": {"credentials": {"id": "explicit"}}},
    )

    entry = await _resume_and_capture_entry(
        mocker, graph_exec, graph=_graph_with_credentials_input(mocker)
    )

    assert entry.nodes_input_masks is not None
    assert entry.nodes_input_masks["github-node"]["credentials"] == {"id": "explicit"}


@pytest.mark.asyncio
async def test_a_subgraph_run_gets_its_own_identity_and_keeps_its_tree(
    mocker: MockerFixture,
):
    """AgentExecutorBlock creates the child with the parent's context.

    The child must run under its own execution, graph and version, so its
    files and LLM tracking stay its own, while keeping the parent's tree so
    the executor still skips it once the root is terminated.
    """
    from backend.data.execution import ExecutionContext, GraphExecutionEntry
    from backend.executor.utils import add_graph_execution

    child = _resumable_graph_exec(
        id="child-exec",
        graph_id="child-graph",
        graph_version=2,
        status=ExecutionStatus.QUEUED,
    )
    mocker.patch(
        "backend.executor.utils.validate_and_construct_node_execution_input",
        new=mocker.AsyncMock(return_value=(mocker.MagicMock(version=2), [], {}, set())),
    )
    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    mocker.patch(
        "backend.executor.utils.require_entitlement",
        new=mocker.AsyncMock(return_value=None),
    )
    mock_edb = mocker.patch("backend.executor.utils.execution_db")
    mock_edb.create_graph_execution = mocker.AsyncMock(return_value=child)
    mock_edb.update_graph_execution_stats = mocker.AsyncMock(return_value=child)
    # A sub-run's parent is read back, and its root is the one the rows record.
    persisted_tree = {
        "parent-exec": _resumable_graph_exec(
            id="parent-exec", parent_execution_id="root-exec"
        ),
        "root-exec": _resumable_graph_exec(id="root-exec"),
    }
    mock_edb.get_graph_execution = mocker.AsyncMock(
        side_effect=lambda *, execution_id, **_: persisted_tree.get(execution_id)
    )
    mocker.patch("backend.executor.utils.onboarding_db")
    queue = mocker.AsyncMock()
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        new=mocker.AsyncMock(return_value=queue),
    )
    mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus"
    ).return_value = mocker.MagicMock(publish=mocker.AsyncMock())

    await add_graph_execution(
        graph_id="child-graph",
        user_id="row-user",
        execution_context=ExecutionContext(
            graph_exec_id="parent-exec",
            graph_id="parent-graph",
            graph_version=7,
            root_execution_id="root-exec",
            parent_execution_id="parent-exec",
        ),
        organization_id="org-row",
        team_id="team-row",
    )

    ctx = GraphExecutionEntry.model_validate_json(
        queue.publish_message.call_args.kwargs["message"]
    ).execution_context
    assert (ctx.graph_exec_id, ctx.graph_id, ctx.graph_version) == (
        "child-exec",
        "child-graph",
        2,
    )
    assert (ctx.root_execution_id, ctx.parent_execution_id) == (
        "root-exec",
        "parent-exec",
    )


# ============ validate_exec: optional credentials ============ #


def _anysearch_node(input_default: dict) -> Node:
    return Node(block_id=AnySearchExtractBlock().id, input_default=input_default)


@pytest.mark.parametrize(
    "input_default",
    [
        {"auth": "anonymous", "credentials": {}},
        {"credentials": {}},
        {"auth": "anonymous", "credentials": {"provider": "anysearch"}},
    ],
    ids=["anonymous", "default-auth", "id-less-meta"],
)
def test_validate_exec_treats_unset_optional_credentials_as_none(input_default):
    """Graphs saved before #16193 store `{}` for a cleared optional credential.
    It must validate like an absent field instead of failing the nested
    credentials schema and leaving the node unqueued."""
    data, msg = validate_exec(
        _anysearch_node(input_default), {"url": "https://example.com"}
    )

    assert data is not None, msg
    assert data["credentials"] is None


def test_validate_exec_passes_api_key_mode_with_unset_credentials():
    """In api_key mode an unset credential passes validation too; the block
    then fails with a clear error (see manager_optional_credentials_test)."""
    data, msg = validate_exec(
        _anysearch_node({"auth": "api_key", "credentials": {}}),
        {"url": "https://example.com"},
    )

    assert data is not None, msg
    assert data["credentials"] is None


def test_validate_exec_keeps_selected_optional_credentials():
    meta = {"id": "cred-1", "provider": "anysearch", "type": "api_key"}
    data, msg = validate_exec(
        _anysearch_node({"auth": "api_key", "credentials": meta}),
        {"url": "https://example.com"},
    )

    assert data is not None, msg
    assert data["credentials"]["id"] == "cred-1"


@pytest.mark.parametrize(
    "model",
    ["llama3.2", "gpt-4o-mini", "claude-opus-4-5-20251101"],
    ids=["ollama", "openai", "anthropic"],
)
def test_validate_exec_clears_unset_llm_credentials(model):
    """LLM blocks declare `credentials` with `default=None`; a stored `{}`
    must not fail the nested schema and leave the node unqueued."""
    node = Node(
        block_id=AITextGeneratorBlock().id,
        input_default={"model": model, "credentials": {}},
    )

    data, msg = validate_exec(node, {"prompt": "hi"})

    assert data is not None, msg
    assert data["credentials"] is None


def test_validate_exec_clears_unset_autopilot_codex_credentials():
    """AutoPilot on the platform transport with a stored `{}` Codex
    reference is queued instead of skipped."""
    node = Node(
        block_id=AutoPilotBlock().id,
        input_default={"transport": "platform", "codex_credentials": {}},
    )

    data, msg = validate_exec(node, {"prompt": "hi"})

    assert data is not None, msg
    assert data["codex_credentials"] is None


def test_validate_exec_rejects_unset_required_credentials():
    """Required credential fields stay strict: `{}` is still a mismatch."""
    node = Node(
        block_id=GithubCommentBlock().id,
        input_default={
            "credentials": {},
            "issue_url": "https://github.com/o/r/issues/1",
            "comment": "hi",
        },
    )

    data, msg = validate_exec(node, {})

    assert data is None
    assert "'id' is a required property" in msg


# ============ validate_exec: null for a number left empty ============ #
# The Library's run form sends an emptied number with no default as null where
# its schema takes null, or where a template's stored value must be cleared.


def test_validate_exec_takes_null_for_a_number_input_as_no_value():
    """A Number input's value is Optional[int]; null is no value."""
    node = Node(block_id=AgentNumberInputBlock().id, input_default={"name": "n"})

    data, msg = validate_exec(node, {"value": None})

    assert data is not None, msg
    assert data["value"] is None


def test_validate_exec_takes_null_for_an_optional_integer_as_not_given():
    """A plain int field with a default takes null too: the schema check
    leaves a null out, and `Block._execute` builds the block's input without
    it, as here, so the default applies."""
    node = Node(
        block_id=ReadRSSFeedBlock().id,
        input_default={"rss_url": "https://example.com/rss", "polling_rate": 60},
    )

    data, msg = validate_exec(node, {"time_period": None})

    assert data is not None, msg
    given = {k: v for k, v in data.items() if v is not None}
    assert ReadRSSFeedBlock.Input(**given).time_period == 1440


def test_validate_exec_refuses_null_for_a_required_integer():
    node = Node(
        block_id=ReadRSSFeedBlock().id,
        input_default={"rss_url": "https://example.com/rss"},
    )

    data, msg = validate_exec(node, {"polling_rate": None})

    assert data is None
    assert "'polling_rate' is a required property" in msg


# ============ _validate_node_input_credentials: API key expiry ============ #


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "offset, expired",
    [(-60, True), (0, True), (86400, False), (None, False)],
    ids=["past", "now", "future", "none"],
)
async def test_validate_node_input_credentials_rejects_expired_api_key(
    mocker: MockerFixture, offset: int | None, expired: bool
):
    """#16234: a key past its expiry fails the pre-run check with a marker
    Copilot reads as "reconnect"."""
    now = int(time.time())
    key = APIKeyCredentials(
        id="cred-1",
        provider="github",
        api_key=SecretStr("k"),
        title="GitHub key",
        expires_at=None if offset is None else now + offset,
    )
    store = mocker.MagicMock()
    store.get_all_creds = mocker.AsyncMock(return_value=[key])
    store.scoped.return_value = store
    mocker.patch(
        "backend.executor.utils.get_integration_credentials_store",
        return_value=store,
    )
    user_timezone = mocker.patch(
        "backend.executor.utils._user_timezone",
        new=mocker.AsyncMock(return_value="America/Chicago"),
    )
    node = Node(
        block_id=GithubCommentBlock().id,
        input_default={
            "credentials": {"id": "cred-1", "provider": "github", "type": "api_key"}
        },
    )

    errors, _ = await _validate_node_input_credentials(
        graph=mocker.MagicMock(nodes=[node], links=[]),
        user_id="user-1",
        nodes_input_masks=None,
    )

    if expired:
        message = errors[node.id]["credentials"]
        assert message.startswith(CRED_ERR_NOT_AVAILABLE_PREFIX)
        assert "API key 'GitHub key' expired on" in message
        assert is_credential_validation_error_message(message)
        # Dated in the user's own zone, so it names the day they picked.
        assert message.endswith(str(key.expired_error("America/Chicago")))
        user_timezone.assert_awaited_once_with("user-1")
    else:
        assert node.id not in errors
        # Nothing to date, so the user isn't read.
        user_timezone.assert_not_awaited()


@pytest.mark.parametrize(
    "lookup, zone",
    [
        ({"return_value": MockObject(timezone="Europe/Paris")}, "Europe/Paris"),
        ({"side_effect": ValueError("User not found")}, "UTC"),
    ],
    ids=["set", "no-such-user"],
)
async def test_user_timezone_reads_the_users_setting(
    mocker: MockerFixture, lookup: dict, zone: str
):
    mocker.patch("backend.executor.utils.prisma.is_connected", return_value=True)
    mocker.patch(
        "backend.executor.utils.user_db.get_user_by_id",
        new=mocker.AsyncMock(**lookup),
    )

    assert await _user_timezone("user-1") == zone


@pytest.mark.parametrize(
    "block_cls, schema_key, values_key",
    [
        (MCPToolBlock, "tool_input_schema", "tool_arguments"),
        (AgentExecutorBlock, "input_schema", "inputs"),
    ],
)
def test_validate_exec_ignores_a_schema_among_a_blocks_dynamic_inputs(
    block_cls: type, schema_key: str, values_key: str
):
    """validate_exec flattens the dynamic inputs into plain values, so one named
    like the block's schema field must not be used to check the others."""
    dynamic_inputs = {
        schema_key: {"properties": {"x": {"type": "string", "pattern": "^b$"}}},
        values_key: {"x": "a"},
    }
    node = Node(block_id=block_cls().id, input_default={values_key: dynamic_inputs})

    data, _ = validate_exec(node, {})

    assert data == dynamic_inputs


def test_only_reviewed_blocks_override_the_input_check():
    """get_mismatch_error and validate_data check a block's inputs against its class
    schema; a block overriding either is reviewed and named here."""
    overriders = {
        (block_cls.__name__, hook)
        for block_cls in get_blocks().values()
        for hook in ("get_mismatch_error", "validate_data")
        if getattr(block_cls().input_schema, hook).__func__
        is not getattr(BlockSchema, hook).__func__
    }
    assert overriders == {
        ("AgentExecutorBlock", "get_mismatch_error"),
        # Read a saved MusicGen version as Lyria 3.5, on a copy.
        ("AIMusicGeneratorBlock", "validate_data"),
        # Read a saved Mochi or Luma Dream Machine as LTX-2.5 Fast, on a copy.
        ("AIVideoGeneratorBlock", "validate_data"),
        # Read a saved retired Codex model as gpt-6.2-sol, on a copy (#17138).
        ("CodeGenerationBlock", "validate_data"),
        ("MCPToolBlock", "get_mismatch_error"),
        ("PerplexityBlock", "validate_data"),
        # Read a saved deprecated model as its replacement, on a copy.
        ("ReplicateFluxAdvancedModelBlock", "validate_data"),
        # Read a saved retired model as its replacement, on a copy (#17103).
        ("StagehandActBlock", "validate_data"),
        ("StagehandExtractBlock", "validate_data"),
        ("StagehandObserveBlock", "validate_data"),
        # As the Flux block.
        ("VideoNarrationBlock", "validate_data"),
    }


def test_validate_exec_keeps_an_mcp_tools_own_credentials_argument():
    """An MCP tool's arguments stand in for the block's inputs, and a tool may
    declare its own `credentials`: an object without an `id` there is the
    tool's value, not an unset connection."""
    tool_credentials = {"username": "bob"}
    node = Node(
        block_id=MCPToolBlock().id,
        input_default={"tool_arguments": {"credentials": tool_credentials}},
    )

    data, msg = validate_exec(node, {})

    assert data == {"credentials": tool_credentials}, msg


# ============ retired platform keys ============ #


@pytest.mark.asyncio
async def test_a_saved_node_on_the_retired_ideogram_key_says_what_to_do(
    mocker: MockerFixture,
):
    """The platform no longer supplies an Ideogram key. A saved Ideogram node
    still naming it is refused before the store is read, with what to do
    instead, and the refusal still reads as a credential error."""
    retired_id = "760f84fc-b270-42de-91f6-08efe1b512d0"
    assert retired_id in RETIRED_SYSTEM_CREDENTIALS
    node = Node(
        block_id=IdeogramModelBlock().id,
        input_default={
            "credentials": {
                "id": retired_id,
                "provider": "ideogram",
                "type": "api_key",
                "title": "Use Credits for Ideogram",
            },
            "prompt": "a cat",
        },
    )
    graph = mocker.MagicMock()
    graph.nodes = [node]
    snapshot = mocker.MagicMock()
    snapshot.get = mocker.AsyncMock(side_effect=AssertionError("store read"))

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=graph, user_id="user-1", user_credentials=snapshot
    )

    message = errors[node.id]["credentials"]
    assert message.startswith(CRED_ERR_NOT_AVAILABLE_PREFIX)
    assert "your own Ideogram API key" in message
    assert "AI Image Generator block" in message
    assert is_credential_validation_error_message(message)
    assert node.id not in nodes_to_skip
    snapshot.get.assert_not_called()


def test_the_retired_ideogram_key_is_not_offered_or_billed():
    retired_id = "760f84fc-b270-42de-91f6-08efe1b512d0"
    assert all(cred.provider != "ideogram" for cred in DEFAULT_CREDENTIALS)
    assert not is_system_credential(retired_id)
    assert not is_system_provider("ideogram")
    assert IdeogramModelBlock not in BLOCK_COSTS


@pytest.mark.asyncio
async def test_an_expert_run_on_the_retired_ideogram_key_reaches_validation(
    mocker: MockerFixture,
):
    """The retired key can't be granted to an expert, so the grant check lets
    it through to validation, which says what to use instead."""
    mocker.patch(
        "backend.executor.utils.get_experts_db",
        return_value=mocker.MagicMock(
            expert_allowed_credential_ids=mocker.AsyncMock(return_value=[])
        ),
    )

    await _enforce_expert_credential_scope(
        "user-1",
        "expert-1",
        {
            "credentials": CredentialsMetaInput(
                id="760f84fc-b270-42de-91f6-08efe1b512d0",
                provider="ideogram",
                type="api_key",
            )
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["QUEUED", "COMPLETED"])
async def test_a_failed_read_for_the_closing_event_does_not_fail_the_stop(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture, status: str
):
    """The run has ended once its status reads or is written as such, so a read
    that fails after that loses only the event, and is logged."""
    from backend.data.execution import ExecutionStatus
    from backend.executor import utils

    mocker.patch("backend.executor.utils.prisma").is_connected.return_value = True
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        return_value=mocker.AsyncMock(),
    )
    store = mocker.patch("backend.executor.utils.execution_db")
    store.get_graph_execution_status = mocker.AsyncMock(
        return_value=ExecutionStatus(status)
    )
    store.update_graph_execution_status = mocker.AsyncMock(return_value=True)
    store.get_graph_execution_meta = mocker.AsyncMock(
        side_effect=[
            mocker.MagicMock(spec=GraphExecutionMeta),
            ConnectionError("database unavailable"),
        ]
    )
    bus = mocker.patch("backend.executor.utils.get_async_execution_event_bus")
    bus.return_value.publish = mocker.AsyncMock()

    with caplog.at_level(logging.WARNING, logger=utils.__name__):
        await utils.stop_graph_execution(
            user_id="u", graph_exec_id="run-1", cascade=False
        )

    bus.return_value.publish.assert_not_awaited()
    assert [r.levelno for r in caplog.records if "run-1" in r.getMessage()] == [
        logging.WARNING
    ]
