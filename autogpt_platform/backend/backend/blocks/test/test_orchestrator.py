import logging
import threading
from collections import defaultdict
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest

import backend.blocks.llm as llm
from backend.api.model import CreateGraph
from backend.api.rest_api import AgentServer
from backend.blocks._base import BlockCost, BlockCostType
from backend.blocks.ai_condition import AIConditionBlock
from backend.blocks.llm import AITextGeneratorBlock, LLMModel
from backend.blocks.orchestrator import OrchestratorBlock
from backend.data.block_cost_config import BLOCK_COSTS, MODEL_COST
from backend.data.dynamic_fields import merge_execution_input
from backend.data.execution import ExecutionContext
from backend.data.model import (
    GraphExecutionStats,
    NodeExecutionStats,
    ProviderName,
    User,
)
from backend.executor import billing
from backend.executor import utils as executor_utils
from backend.integrations.credentials_store import anthropic_credentials
from backend.usecases.sample import create_test_graph, create_test_user
from backend.util.test import SpinTestServer, wait_execution

logger = logging.getLogger(__name__)


async def create_graph(s: SpinTestServer, g, u: User):
    logger.info("Creating graph for user %s", u.id)
    return await s.agent_server.test_create_graph(CreateGraph(graph=g), u.id)


async def create_credentials(s: SpinTestServer, u: User):
    import backend.blocks.llm as llm_module

    provider = ProviderName.OPENAI
    credentials = llm_module.TEST_CREDENTIALS
    return await s.agent_server.test_create_credentials(u.id, provider, credentials)


async def execute_graph(
    agent_server: AgentServer,
    test_graph,
    test_user: User,
    input_data: dict,
    num_execs: int = 4,
) -> str:
    logger.info("Executing graph %s for user %s", test_graph.id, test_user.id)
    logger.info("Input data: %s", input_data)

    # --- Test adding new executions --- #
    graph_exec = await agent_server.test_execute_graph(
        user_id=test_user.id,
        graph_id=test_graph.id,
        graph_version=test_graph.version,
        node_input=input_data,
    )
    logger.info("Created execution with ID: %s", graph_exec.id)

    # Execution queue should be empty
    logger.info("Waiting for execution to complete...")
    result = await wait_execution(test_user.id, graph_exec.id, 30)
    logger.info("Execution completed with %d results", len(result))
    return graph_exec.id


@pytest.mark.asyncio(loop_scope="session")
async def test_graph_validation_with_tool_nodes_correct(server: SpinTestServer):
    from backend.blocks.agent import AgentExecutorBlock
    from backend.blocks.orchestrator import OrchestratorBlock
    from backend.data import graph

    test_user = await create_test_user()
    test_tool_graph = await create_graph(server, create_test_graph(), test_user)
    creds = await create_credentials(server, test_user)

    nodes = [
        graph.Node(
            block_id=OrchestratorBlock().id,
            input_default={
                "prompt": "Hello, World!",
                "credentials": creds,
            },
        ),
        graph.Node(
            block_id=AgentExecutorBlock().id,
            input_default={
                "graph_id": test_tool_graph.id,
                "graph_version": test_tool_graph.version,
                "input_schema": test_tool_graph.input_schema,
                "output_schema": test_tool_graph.output_schema,
            },
        ),
    ]

    links = [
        graph.Link(
            source_id=nodes[0].id,
            sink_id=nodes[1].id,
            source_name="tools_^_sample_tool_input_1",
            sink_name="input_1",
        ),
        graph.Link(
            source_id=nodes[0].id,
            sink_id=nodes[1].id,
            source_name="tools_^_sample_tool_input_2",
            sink_name="input_2",
        ),
    ]

    test_graph = graph.Graph(
        name="TestGraph",
        description="Test graph",
        nodes=nodes,
        links=links,
    )
    test_graph = await create_graph(server, test_graph, test_user)


@pytest.mark.asyncio(loop_scope="session")
async def test_orchestrator_function_signature(server: SpinTestServer):
    from backend.blocks.agent import AgentExecutorBlock
    from backend.blocks.basic import StoreValueBlock
    from backend.blocks.orchestrator import OrchestratorBlock
    from backend.data import graph

    test_user = await create_test_user()
    test_tool_graph = await create_graph(server, create_test_graph(), test_user)
    creds = await create_credentials(server, test_user)

    nodes = [
        graph.Node(
            block_id=OrchestratorBlock().id,
            input_default={
                "prompt": "Hello, World!",
                "credentials": creds,
            },
        ),
        graph.Node(
            block_id=AgentExecutorBlock().id,
            input_default={
                "graph_id": test_tool_graph.id,
                "graph_version": test_tool_graph.version,
                "input_schema": test_tool_graph.input_schema,
                "output_schema": test_tool_graph.output_schema,
            },
        ),
        graph.Node(
            block_id=StoreValueBlock().id,
        ),
    ]

    links = [
        graph.Link(
            source_id=nodes[0].id,
            sink_id=nodes[1].id,
            source_name="tools_^_sample_tool_input_1",
            sink_name="input_1",
        ),
        graph.Link(
            source_id=nodes[0].id,
            sink_id=nodes[1].id,
            source_name="tools_^_sample_tool_input_2",
            sink_name="input_2",
        ),
        graph.Link(
            source_id=nodes[0].id,
            sink_id=nodes[2].id,
            source_name="tools_^_store_value_input",
            sink_name="input",
        ),
    ]

    test_graph = graph.Graph(
        name="TestGraph",
        description="Test graph",
        nodes=nodes,
        links=links,
    )
    test_graph = await create_graph(server, test_graph, test_user)

    tool_functions = await OrchestratorBlock._create_tool_node_signatures(
        test_graph.nodes[0].id
    )
    assert tool_functions is not None, "Tool functions should not be None"

    assert (
        len(tool_functions) == 2
    ), f"Expected 2 tool functions, got {len(tool_functions)}"

    # Check the first tool function (testgraph)
    assert tool_functions[0]["type"] == "function"
    assert tool_functions[0]["function"]["name"] == "testgraph"
    assert tool_functions[0]["function"]["description"] == "Test graph description"
    assert "input_1" in tool_functions[0]["function"]["parameters"]["properties"]
    assert "input_2" in tool_functions[0]["function"]["parameters"]["properties"]

    # Check the second tool function (storevalueblock)
    assert tool_functions[1]["type"] == "function"
    assert tool_functions[1]["function"]["name"] == "storevalueblock"
    assert "input" in tool_functions[1]["function"]["parameters"]["properties"]
    assert (
        tool_functions[1]["function"]["parameters"]["properties"]["input"][
            "description"
        ]
        == "Trigger the block to produce the output. The value is only used when `data` is None."
    )


@pytest.mark.asyncio
async def test_orchestrator_tracks_llm_stats():
    """Test that OrchestratorBlock correctly tracks LLM usage stats."""
    import backend.blocks.llm as llm_module
    from backend.blocks.orchestrator import OrchestratorBlock

    block = OrchestratorBlock()

    # Mock the llm.llm_call function to return controlled data
    mock_response = MagicMock()
    mock_response.response = "I need to think about this."
    mock_response.tool_calls = None  # No tool calls for simplicity
    mock_response.prompt_tokens = 50
    mock_response.completion_tokens = 25
    mock_response.reasoning = None
    mock_response.raw_response = {
        "role": "assistant",
        "content": "I need to think about this.",
    }

    # Mock the _create_tool_node_signatures method to avoid database calls

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        return_value=mock_response,
    ), patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=[],
    ):

        # Create test input
        input_data = OrchestratorBlock.Input(
            prompt="Should I continue with this task?",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=llm_module.TEST_CREDENTIALS_INPUT,  # type: ignore
            agent_mode_max_iterations=0,
        )

        # Execute the block
        outputs = {}
        # Create execution context

        mock_execution_context = ExecutionContext(human_in_the_loop_safe_mode=False)

        # Create a mock execution processor for tests

        mock_execution_processor = MagicMock()

        async for output_name, output_data in block.run(
            input_data,
            credentials=llm_module.TEST_CREDENTIALS,
            graph_id="test-graph-id",
            node_id="test-node-id",
            graph_exec_id="test-exec-id",
            node_exec_id="test-node-exec-id",
            user_id="test-user-id",
            graph_version=1,
            execution_context=mock_execution_context,
            execution_processor=mock_execution_processor,
        ):
            outputs[output_name] = output_data

        # Verify stats tracking
        assert block.execution_stats is not None
        assert block.execution_stats.input_token_count == 50
        assert block.execution_stats.output_token_count == 25
        assert block.execution_stats.llm_call_count == 1

        # Verify outputs
        assert "finished" in outputs  # Should have finished since no tool calls
        assert outputs["finished"] == "I need to think about this."


@pytest.mark.asyncio
async def test_one_off_attempts_stop_at_the_retry_cap():
    block = OrchestratorBlock()
    input_data = OrchestratorBlock.Input(
        prompt="Search for keywords",
        model=llm.DEFAULT_LLM_MODEL,
        credentials=cast(llm.AICredentials, llm.TEST_CREDENTIALS_INPUT),
        retry=llm.MAX_LLM_RETRIES + 40,
        agent_mode_max_iterations=0,
    )

    with patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=[],
    ), patch.object(
        OrchestratorBlock,
        "_attempt_llm_call_with_validation",
        new_callable=AsyncMock,
        side_effect=ValueError("bad tool call"),
    ) as attempt:
        with pytest.raises(ValueError, match="bad tool call"):
            async for _ in block.run(
                input_data,
                credentials=llm.TEST_CREDENTIALS,
                graph_id="test-graph-id",
                node_id="test-node-id",
                graph_exec_id="test-exec-id",
                node_exec_id="test-node-exec-id",
                user_id="test-user-id",
                graph_version=1,
                execution_context=ExecutionContext(human_in_the_loop_safe_mode=False),
                execution_processor=MagicMock(),
            ):
                pass

    assert attempt.call_count == llm.MAX_LLM_RETRIES


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ['["query"]', '"query"', "42", "null", "true"])
async def test_non_object_tool_arguments_are_retried_not_crash(arguments):
    """Valid JSON that is not an object must go through the same
    retry-with-feedback path as invalid JSON, not crash the run."""
    block = OrchestratorBlock()
    tool_functions = [
        {
            "type": "function",
            "function": {
                "name": "search_keywords",
                "description": "Search for keywords",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
                "_sink_node_id": "test-sink-node-id",
            },
        }
    ]
    mock_tool_call = MagicMock()
    mock_tool_call.function.name = "search_keywords"
    mock_tool_call.function.arguments = arguments
    mock_response = MagicMock()
    mock_response.response = None
    mock_response.tool_calls = [mock_tool_call]
    mock_response.prompt_tokens = 50
    mock_response.completion_tokens = 25
    mock_response.cache_read_tokens = 0
    mock_response.cache_creation_tokens = 0
    mock_response.provider_cost = None
    mock_response.reasoning = None
    mock_response.raw_response = {"role": "assistant", "content": None}

    input_data = OrchestratorBlock.Input(
        prompt="Search for keywords",
        model=llm.DEFAULT_LLM_MODEL,
        credentials=cast(llm.AICredentials, llm.TEST_CREDENTIALS_INPUT),
        retry=2,
        agent_mode_max_iterations=0,
    )

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        return_value=mock_response,
    ) as mock_llm_call, patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=tool_functions,
    ):
        with pytest.raises(ValueError, match="must be a JSON object"):
            async for _ in block.run(
                input_data,
                credentials=llm.TEST_CREDENTIALS,
                graph_id="test-graph-id",
                node_id="test-node-id",
                graph_exec_id="test-exec-id",
                node_exec_id="test-node-exec-id",
                user_id="test-user-id",
                graph_version=1,
                execution_context=ExecutionContext(human_in_the_loop_safe_mode=False),
                execution_processor=MagicMock(),
            ):
                pass

    assert mock_llm_call.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ['["query"]', '"query"', "42", "null", "true"])
async def test_agent_mode_non_object_tool_arguments_return_tool_error(arguments):
    """The agent-mode executor degrades non-object arguments to a tool
    error the model can see, instead of raising AttributeError."""
    from backend.util.tool_call_loop import LLMToolCall

    block = OrchestratorBlock()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_keywords",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]

    result = await block._agent_mode_tool_executor(
        LLMToolCall(id="tc-1", name="search_keywords", arguments=arguments),
        tools,
        execution_params=MagicMock(),
        execution_processor=MagicMock(),
        use_responses_api=False,
    )

    assert result.is_error
    assert "must be a JSON object" in result.content


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ['["query"]', '"query"', "42", "null", "true"])
async def test_agent_mode_caller_defers_non_object_tool_arguments(arguments):
    """Agent mode must pass malformed arguments to the tool executor,
    which reports them as a tool error, instead of raising here."""
    block = OrchestratorBlock()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_keywords",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    mock_tool_call = MagicMock()
    mock_tool_call.id = "tc-1"
    mock_tool_call.function.name = "search_keywords"
    mock_tool_call.function.arguments = arguments
    mock_response = MagicMock()
    mock_response.response = None
    mock_response.tool_calls = [mock_tool_call]
    mock_response.prompt_tokens = 50
    mock_response.completion_tokens = 25
    mock_response.cache_read_tokens = 0
    mock_response.cache_creation_tokens = 0
    mock_response.provider_cost = None
    mock_response.reasoning = None

    input_data = OrchestratorBlock.Input(
        prompt="Search for keywords",
        model=llm.DEFAULT_LLM_MODEL,
        credentials=cast(llm.AICredentials, llm.TEST_CREDENTIALS_INPUT),
    )

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        result = await block._agent_mode_llm_caller(
            [{"role": "user", "content": "Search"}],
            tools,
            credentials=llm.TEST_CREDENTIALS,
            input_data=input_data,
        )

    assert result.raw_response is mock_response
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].arguments == arguments


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ['["query"]', '"query"', "42", "null", "true"])
async def test_agent_mode_non_object_arguments_reach_tool_error(arguments):
    """End to end in agent mode: the LLM caller must not raise on
    non-object arguments, and the executor must turn the same call into
    an is_error tool result paired by tool_call_id."""
    block = OrchestratorBlock()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_keywords",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    mock_tool_call = MagicMock()
    mock_tool_call.id = "tc-1"
    mock_tool_call.function.name = "search_keywords"
    mock_tool_call.function.arguments = arguments
    mock_response = MagicMock()
    mock_response.response = None
    mock_response.tool_calls = [mock_tool_call]
    mock_response.prompt_tokens = 50
    mock_response.completion_tokens = 25
    mock_response.cache_read_tokens = 0
    mock_response.cache_creation_tokens = 0
    mock_response.provider_cost = None
    mock_response.reasoning = None

    input_data = OrchestratorBlock.Input(
        prompt="Search for keywords",
        model=llm.DEFAULT_LLM_MODEL,
        credentials=cast(llm.AICredentials, llm.TEST_CREDENTIALS_INPUT),
    )

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        return_value=mock_response,
    ):
        loop_response = await block._agent_mode_llm_caller(
            [{"role": "user", "content": "Search"}],
            tools,
            credentials=llm.TEST_CREDENTIALS,
            input_data=input_data,
        )

    assert loop_response.raw_response is mock_response
    assert len(loop_response.tool_calls) == 1

    result = await block._agent_mode_tool_executor(
        loop_response.tool_calls[0],
        tools,
        execution_params=MagicMock(),
        execution_processor=MagicMock(),
        use_responses_api=False,
    )

    assert result.is_error
    assert result.tool_call_id == "tc-1"
    assert "must be a JSON object" in result.content


@pytest.mark.asyncio
async def test_orchestrator_parameter_validation():
    """Test that OrchestratorBlock correctly validates tool call parameters."""
    import backend.blocks.llm as llm_module
    from backend.blocks.orchestrator import OrchestratorBlock

    block = OrchestratorBlock()

    # Mock tool functions with specific parameter schema
    mock_tool_functions = [
        {
            "type": "function",
            "function": {
                "name": "search_keywords",
                "description": "Search for keywords with difficulty filtering",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "max_keyword_difficulty": {
                            "type": "integer",
                            "description": "Maximum keyword difficulty (required)",
                        },
                        "optional_param": {
                            "type": "string",
                            "description": "Optional parameter with default",
                            "default": "default_value",
                        },
                    },
                    "required": ["query", "max_keyword_difficulty"],
                },
                "_sink_node_id": "test-sink-node-id",
            },
        }
    ]

    # Test case 1: Tool call with TYPO in parameter name (should retry and eventually fail)
    mock_tool_call_with_typo = MagicMock()
    mock_tool_call_with_typo.function.name = "search_keywords"
    mock_tool_call_with_typo.function.arguments = '{"query": "test", "maximum_keyword_difficulty": 50}'  # TYPO: maximum instead of max

    mock_response_with_typo = MagicMock()
    mock_response_with_typo.response = None
    mock_response_with_typo.tool_calls = [mock_tool_call_with_typo]
    mock_response_with_typo.prompt_tokens = 50
    mock_response_with_typo.completion_tokens = 25
    mock_response_with_typo.reasoning = None
    mock_response_with_typo.raw_response = {"role": "assistant", "content": None}

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        return_value=mock_response_with_typo,
    ) as mock_llm_call, patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=mock_tool_functions,
    ):

        input_data = OrchestratorBlock.Input(
            prompt="Search for keywords",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=llm_module.TEST_CREDENTIALS_INPUT,  # type: ignore
            retry=2,  # Set retry to 2 for testing
            agent_mode_max_iterations=0,
        )

        # Create execution context

        mock_execution_context = ExecutionContext(human_in_the_loop_safe_mode=False)

        # Create a mock execution processor for tests

        mock_execution_processor = MagicMock()

        # Should raise ValueError after retries due to typo'd parameter name
        with pytest.raises(ValueError) as exc_info:
            outputs = {}
            async for output_name, output_data in block.run(
                input_data,
                credentials=llm_module.TEST_CREDENTIALS,
                graph_id="test-graph-id",
                node_id="test-node-id",
                graph_exec_id="test-exec-id",
                node_exec_id="test-node-exec-id",
                user_id="test-user-id",
                graph_version=1,
                execution_context=mock_execution_context,
                execution_processor=mock_execution_processor,
            ):
                outputs[output_name] = output_data

        # Verify error message contains details about the typo
        error_msg = str(exc_info.value)
        assert "Tool call 'search_keywords' has parameter errors" in error_msg
        assert "Unknown parameters: ['maximum_keyword_difficulty']" in error_msg

        # Verify that LLM was called the expected number of times (retries)
        assert mock_llm_call.call_count == 2  # Should retry based on input_data.retry

    # Test case 2: Tool call missing REQUIRED parameter (should raise ValueError)
    mock_tool_call_missing_required = MagicMock()
    mock_tool_call_missing_required.function.name = "search_keywords"
    mock_tool_call_missing_required.function.arguments = (
        '{"query": "test"}'  # Missing required max_keyword_difficulty
    )

    mock_response_missing_required = MagicMock()
    mock_response_missing_required.response = None
    mock_response_missing_required.tool_calls = [mock_tool_call_missing_required]
    mock_response_missing_required.prompt_tokens = 50
    mock_response_missing_required.completion_tokens = 25
    mock_response_missing_required.reasoning = None
    mock_response_missing_required.raw_response = {"role": "assistant", "content": None}

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        return_value=mock_response_missing_required,
    ), patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=mock_tool_functions,
    ):

        input_data = OrchestratorBlock.Input(
            prompt="Search for keywords",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=llm_module.TEST_CREDENTIALS_INPUT,  # type: ignore
            agent_mode_max_iterations=0,
        )

        # Create execution context

        mock_execution_context = ExecutionContext(human_in_the_loop_safe_mode=False)

        # Create a mock execution processor for tests

        mock_execution_processor = MagicMock()

        # Should raise ValueError due to missing required parameter
        with pytest.raises(ValueError) as exc_info:
            outputs = {}
            async for output_name, output_data in block.run(
                input_data,
                credentials=llm_module.TEST_CREDENTIALS,
                graph_id="test-graph-id",
                node_id="test-node-id",
                graph_exec_id="test-exec-id",
                node_exec_id="test-node-exec-id",
                user_id="test-user-id",
                graph_version=1,
                execution_context=mock_execution_context,
                execution_processor=mock_execution_processor,
            ):
                outputs[output_name] = output_data

        error_msg = str(exc_info.value)
        assert "Tool call 'search_keywords' has parameter errors" in error_msg
        assert "Missing required parameters: ['max_keyword_difficulty']" in error_msg

    # Test case 3: Valid tool call with OPTIONAL parameter missing (should succeed)
    mock_tool_call_valid = MagicMock()
    mock_tool_call_valid.function.name = "search_keywords"
    mock_tool_call_valid.function.arguments = '{"query": "test", "max_keyword_difficulty": 50}'  # optional_param missing, but that's OK

    mock_response_valid = MagicMock()
    mock_response_valid.response = None
    mock_response_valid.tool_calls = [mock_tool_call_valid]
    mock_response_valid.prompt_tokens = 50
    mock_response_valid.completion_tokens = 25
    mock_response_valid.reasoning = None
    mock_response_valid.raw_response = {"role": "assistant", "content": None}

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        return_value=mock_response_valid,
    ), patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=mock_tool_functions,
    ):

        input_data = OrchestratorBlock.Input(
            prompt="Search for keywords",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=llm_module.TEST_CREDENTIALS_INPUT,  # type: ignore
            agent_mode_max_iterations=0,
        )

        # Should succeed - optional parameter missing is OK
        outputs = {}
        # Create execution context

        mock_execution_context = ExecutionContext(human_in_the_loop_safe_mode=False)

        # Create a mock execution processor for tests

        mock_execution_processor = MagicMock()

        async for output_name, output_data in block.run(
            input_data,
            credentials=llm_module.TEST_CREDENTIALS,
            graph_id="test-graph-id",
            node_id="test-node-id",
            graph_exec_id="test-exec-id",
            node_exec_id="test-node-exec-id",
            user_id="test-user-id",
            graph_version=1,
            execution_context=mock_execution_context,
            execution_processor=mock_execution_processor,
        ):
            outputs[output_name] = output_data

        # Verify tool outputs were generated correctly
        assert "tools_^_test-sink-node-id_~_query" in outputs
        assert outputs["tools_^_test-sink-node-id_~_query"] == "test"
        assert "tools_^_test-sink-node-id_~_max_keyword_difficulty" in outputs
        assert outputs["tools_^_test-sink-node-id_~_max_keyword_difficulty"] == 50
        # Optional parameter should be None when not provided
        assert "tools_^_test-sink-node-id_~_optional_param" in outputs
        assert outputs["tools_^_test-sink-node-id_~_optional_param"] is None

    # Test case 4: Valid tool call with ALL parameters (should succeed)
    mock_tool_call_all_params = MagicMock()
    mock_tool_call_all_params.function.name = "search_keywords"
    mock_tool_call_all_params.function.arguments = '{"query": "test", "max_keyword_difficulty": 50, "optional_param": "custom_value"}'

    mock_response_all_params = MagicMock()
    mock_response_all_params.response = None
    mock_response_all_params.tool_calls = [mock_tool_call_all_params]
    mock_response_all_params.prompt_tokens = 50
    mock_response_all_params.completion_tokens = 25
    mock_response_all_params.reasoning = None
    mock_response_all_params.raw_response = {"role": "assistant", "content": None}

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        return_value=mock_response_all_params,
    ), patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=mock_tool_functions,
    ):

        input_data = OrchestratorBlock.Input(
            prompt="Search for keywords",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=llm_module.TEST_CREDENTIALS_INPUT,  # type: ignore
            agent_mode_max_iterations=0,
        )

        # Should succeed with all parameters
        outputs = {}
        # Create execution context

        mock_execution_context = ExecutionContext(human_in_the_loop_safe_mode=False)

        # Create a mock execution processor for tests

        mock_execution_processor = MagicMock()

        async for output_name, output_data in block.run(
            input_data,
            credentials=llm_module.TEST_CREDENTIALS,
            graph_id="test-graph-id",
            node_id="test-node-id",
            graph_exec_id="test-exec-id",
            node_exec_id="test-node-exec-id",
            user_id="test-user-id",
            graph_version=1,
            execution_context=mock_execution_context,
            execution_processor=mock_execution_processor,
        ):
            outputs[output_name] = output_data

        # Verify all tool outputs were generated correctly
        assert outputs["tools_^_test-sink-node-id_~_query"] == "test"
        assert outputs["tools_^_test-sink-node-id_~_max_keyword_difficulty"] == 50
        assert outputs["tools_^_test-sink-node-id_~_optional_param"] == "custom_value"


@pytest.mark.asyncio
async def test_orchestrator_does_not_retry_a_refused_prompt():
    """A refusal is not a tool-call mistake to send back to the model."""
    import backend.blocks.llm as llm_module
    from backend.blocks.orchestrator import OrchestratorBlock
    from backend.util.llm.prompt_refusal import PromptRefusedError

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        side_effect=PromptRefusedError(),
    ) as mock_llm_call, patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=[],
    ):
        input_data = OrchestratorBlock.Input(
            prompt="Search for keywords",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=cast(
                llm_module.AICredentials, llm_module.TEST_CREDENTIALS_INPUT
            ),
            retry=3,
            agent_mode_max_iterations=0,
        )
        with pytest.raises(PromptRefusedError):
            async for _ in OrchestratorBlock().run(
                input_data,
                credentials=llm_module.TEST_CREDENTIALS,
                graph_id="test-graph-id",
                node_id="test-node-id",
                graph_exec_id="test-exec-id",
                node_exec_id="test-node-exec-id",
                user_id="test-user-id",
                graph_version=1,
                execution_context=ExecutionContext(human_in_the_loop_safe_mode=False),
                execution_processor=MagicMock(),
            ):
                pass

    assert mock_llm_call.call_count == 1


@pytest.mark.asyncio
async def test_orchestrator_does_not_retry_a_request_too_large():
    """The provider refuses the same oversized request every time, and the
    user is told to shorten it rather than shown the provider's raw error."""
    import backend.blocks.llm as llm_module
    from backend.blocks.orchestrator import OrchestratorBlock

    too_large = openai.RateLimitError(
        "Error code: 429 - Request too large for gpt-4.1-mini-2025-04-14 on "
        "tokens per min (TPM): Limit 400000, Requested 520131.",
        response=httpx.Response(
            429, request=httpx.Request("POST", "https://api.openai.com")
        ),
        body={"code": "rate_limit_exceeded", "type": "tokens"},
    )
    with patch(
        "backend.blocks.llm._llm_call",
        new_callable=AsyncMock,
        side_effect=too_large,
    ) as mock_provider_call, patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=[],
    ):
        input_data = OrchestratorBlock.Input(
            prompt="Search for keywords",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=cast(
                llm_module.AICredentials, llm_module.TEST_CREDENTIALS_INPUT
            ),
            retry=3,
            agent_mode_max_iterations=0,
        )
        # A ValueError, so the executor treats it as the user's to fix.
        with pytest.raises(ValueError, match="Shorten the input"):
            async for _ in OrchestratorBlock().run(
                input_data,
                credentials=llm_module.TEST_CREDENTIALS,
                graph_id="test-graph-id",
                node_id="test-node-id",
                graph_exec_id="test-exec-id",
                node_exec_id="test-node-exec-id",
                user_id="test-user-id",
                graph_version=1,
                execution_context=ExecutionContext(human_in_the_loop_safe_mode=False),
                execution_processor=MagicMock(),
            ):
                pass

    assert mock_provider_call.call_count == 1


@pytest.mark.asyncio
async def test_orchestrator_raw_response_conversion():
    """Test that Orchestrator correctly handles different raw_response types with retry mechanism."""
    import backend.blocks.llm as llm_module
    from backend.blocks.orchestrator import OrchestratorBlock

    block = OrchestratorBlock()

    # Mock tool functions
    mock_tool_functions = [
        {
            "type": "function",
            "function": {
                "name": "test_tool",
                "parameters": {
                    "type": "object",
                    "properties": {"param": {"type": "string"}},
                    "required": ["param"],
                },
                "_sink_node_id": "test-sink-node-id",
            },
        }
    ]

    # Test case 1: Simulate ChatCompletionMessage raw_response that caused the original error
    class MockChatCompletionMessage:
        """Simulate OpenAI's ChatCompletionMessage object that lacks .get() method"""

        def __init__(self, role, content, tool_calls=None):
            self.role = role
            self.content = content
            self.tool_calls = tool_calls or []

        # This is what caused the error - no .get() method
        # def get(self, key, default=None):  # Intentionally missing

    # First response: has invalid parameter name (triggers retry)
    mock_tool_call_invalid = MagicMock()
    mock_tool_call_invalid.function.name = "test_tool"
    mock_tool_call_invalid.function.arguments = (
        '{"wrong_param": "test_value"}'  # Invalid parameter name
    )

    mock_response_retry = MagicMock()
    mock_response_retry.response = None
    mock_response_retry.tool_calls = [mock_tool_call_invalid]
    mock_response_retry.prompt_tokens = 50
    mock_response_retry.completion_tokens = 25
    mock_response_retry.reasoning = None
    # This would cause the original error without our fix
    mock_response_retry.raw_response = MockChatCompletionMessage(
        role="assistant", content=None, tool_calls=[mock_tool_call_invalid]
    )

    # Second response: successful (correct parameter name)
    mock_tool_call_valid = MagicMock()
    mock_tool_call_valid.function.name = "test_tool"
    mock_tool_call_valid.function.arguments = (
        '{"param": "test_value"}'  # Correct parameter name
    )

    mock_response_success = MagicMock()
    mock_response_success.response = None
    mock_response_success.tool_calls = [mock_tool_call_valid]
    mock_response_success.prompt_tokens = 50
    mock_response_success.completion_tokens = 25
    mock_response_success.reasoning = None
    mock_response_success.raw_response = MockChatCompletionMessage(
        role="assistant", content=None, tool_calls=[mock_tool_call_valid]
    )

    # Mock llm_call to return different responses on different calls

    with patch(
        "backend.blocks.llm.llm_call", new_callable=AsyncMock
    ) as mock_llm_call, patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=mock_tool_functions,
    ):
        # First call returns response that will trigger retry due to validation error
        # Second call returns successful response
        mock_llm_call.side_effect = [mock_response_retry, mock_response_success]

        input_data = OrchestratorBlock.Input(
            prompt="Test prompt",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=llm_module.TEST_CREDENTIALS_INPUT,  # type: ignore
            retry=2,
            agent_mode_max_iterations=0,
        )

        # Should succeed after retry, demonstrating our helper function works
        outputs = {}
        # Create execution context

        mock_execution_context = ExecutionContext(human_in_the_loop_safe_mode=False)

        # Create a mock execution processor for tests

        mock_execution_processor = MagicMock()

        async for output_name, output_data in block.run(
            input_data,
            credentials=llm_module.TEST_CREDENTIALS,
            graph_id="test-graph-id",
            node_id="test-node-id",
            graph_exec_id="test-exec-id",
            node_exec_id="test-node-exec-id",
            user_id="test-user-id",
            graph_version=1,
            execution_context=mock_execution_context,
            execution_processor=mock_execution_processor,
        ):
            outputs[output_name] = output_data

        # Verify the tool output was generated successfully
        assert "tools_^_test-sink-node-id_~_param" in outputs
        assert outputs["tools_^_test-sink-node-id_~_param"] == "test_value"

        # Verify conversation history was properly maintained
        assert "conversations" in outputs
        conversations = outputs["conversations"]
        assert len(conversations) > 0

        # The conversations should contain properly converted raw_response objects as dicts
        # This would have failed with the original bug due to ChatCompletionMessage.get() error
        for msg in conversations:
            assert isinstance(msg, dict), f"Expected dict, got {type(msg)}"
            if msg.get("role") == "assistant":
                # Should have been converted from ChatCompletionMessage to dict
                assert "role" in msg

        # Verify LLM was called twice (initial + 1 retry)
        assert mock_llm_call.call_count == 2

    # Test case 2: Test with different raw_response types (Ollama string, dict)
    # Test Ollama string response
    mock_response_ollama = MagicMock()
    mock_response_ollama.response = "I'll help you with that."
    mock_response_ollama.tool_calls = None
    mock_response_ollama.prompt_tokens = 30
    mock_response_ollama.completion_tokens = 15
    mock_response_ollama.reasoning = None
    mock_response_ollama.raw_response = (
        "I'll help you with that."  # Ollama returns string
    )

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        return_value=mock_response_ollama,
    ), patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=[],  # No tools for this test
    ):
        input_data = OrchestratorBlock.Input(
            prompt="Simple prompt",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=llm_module.TEST_CREDENTIALS_INPUT,  # type: ignore
            agent_mode_max_iterations=0,
        )

        outputs = {}
        # Create execution context

        mock_execution_context = ExecutionContext(human_in_the_loop_safe_mode=False)

        # Create a mock execution processor for tests

        mock_execution_processor = MagicMock()

        async for output_name, output_data in block.run(
            input_data,
            credentials=llm_module.TEST_CREDENTIALS,
            graph_id="test-graph-id",
            node_id="test-node-id",
            graph_exec_id="test-exec-id",
            node_exec_id="test-node-exec-id",
            user_id="test-user-id",
            graph_version=1,
            execution_context=mock_execution_context,
            execution_processor=mock_execution_processor,
        ):
            outputs[output_name] = output_data

        # Should finish since no tool calls
        assert "finished" in outputs
        assert outputs["finished"] == "I'll help you with that."

    # Test case 3: Test with dict raw_response (some providers/tests)
    mock_response_dict = MagicMock()
    mock_response_dict.response = "Test response"
    mock_response_dict.tool_calls = None
    mock_response_dict.prompt_tokens = 25
    mock_response_dict.completion_tokens = 10
    mock_response_dict.reasoning = None
    mock_response_dict.raw_response = {
        "role": "assistant",
        "content": "Test response",
    }  # Dict format

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        return_value=mock_response_dict,
    ), patch.object(
        OrchestratorBlock,
        "_create_tool_node_signatures",
        new_callable=AsyncMock,
        return_value=[],
    ):
        input_data = OrchestratorBlock.Input(
            prompt="Another test",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=llm_module.TEST_CREDENTIALS_INPUT,  # type: ignore
            agent_mode_max_iterations=0,
        )

        outputs = {}
        # Create execution context

        mock_execution_context = ExecutionContext(human_in_the_loop_safe_mode=False)

        # Create a mock execution processor for tests

        mock_execution_processor = MagicMock()

        async for output_name, output_data in block.run(
            input_data,
            credentials=llm_module.TEST_CREDENTIALS,
            graph_id="test-graph-id",
            node_id="test-node-id",
            graph_exec_id="test-exec-id",
            node_exec_id="test-node-exec-id",
            user_id="test-user-id",
            graph_version=1,
            execution_context=mock_execution_context,
            execution_processor=mock_execution_processor,
        ):
            outputs[output_name] = output_data

        assert "finished" in outputs
        assert outputs["finished"] == "Test response"


@pytest.mark.asyncio
async def test_orchestrator_agent_mode():
    """Test that agent mode executes tools directly and loops until finished."""
    import backend.blocks.llm as llm_module
    from backend.blocks.orchestrator import OrchestratorBlock

    block = OrchestratorBlock()

    # Mock tool call that requires multiple iterations
    mock_tool_call_1 = MagicMock()
    mock_tool_call_1.id = "call_1"
    mock_tool_call_1.function.name = "search_keywords"
    mock_tool_call_1.function.arguments = (
        '{"query": "test", "max_keyword_difficulty": 50}'
    )

    mock_response_1 = MagicMock()
    mock_response_1.response = None
    mock_response_1.tool_calls = [mock_tool_call_1]
    mock_response_1.prompt_tokens = 50
    mock_response_1.completion_tokens = 25
    mock_response_1.reasoning = "Using search tool"
    mock_response_1.raw_response = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call_1", "type": "function"}],
    }

    # Final response with no tool calls (finished)
    mock_response_2 = MagicMock()
    mock_response_2.response = "Task completed successfully"
    mock_response_2.tool_calls = []
    mock_response_2.prompt_tokens = 30
    mock_response_2.completion_tokens = 15
    mock_response_2.reasoning = None
    mock_response_2.raw_response = {
        "role": "assistant",
        "content": "Task completed successfully",
    }

    # Mock the LLM call to return different responses on each iteration
    llm_call_mock = AsyncMock()
    llm_call_mock.side_effect = [mock_response_1, mock_response_2]

    # Mock tool node signatures
    mock_tool_signatures = [
        {
            "type": "function",
            "function": {
                "name": "search_keywords",
                "_sink_node_id": "test-sink-node-id",
                "_field_mapping": {},
                "parameters": {
                    "properties": {
                        "query": {"type": "string"},
                        "max_keyword_difficulty": {"type": "integer"},
                    },
                    "required": ["query", "max_keyword_difficulty"],
                },
            },
        }
    ]

    # Mock database and execution components
    mock_db_client = AsyncMock()
    mock_node = MagicMock()
    mock_node.block_id = "test-block-id"
    mock_db_client.get_node.return_value = mock_node

    # Mock upsert_execution_input to return proper NodeExecutionResult and input data
    mock_node_exec_result = MagicMock()
    mock_node_exec_result.node_exec_id = "test-tool-exec-id"
    mock_input_data = {"query": "test", "max_keyword_difficulty": 50}
    mock_db_client.upsert_execution_input.return_value = (
        mock_node_exec_result,
        mock_input_data,
    )

    # No longer need mock_execute_node since we use execution_processor.on_node_execution

    with patch("backend.blocks.llm.llm_call", llm_call_mock), patch.object(
        block, "_create_tool_node_signatures", return_value=mock_tool_signatures
    ), patch(
        "backend.blocks.orchestrator.get_database_manager_async_client",
        return_value=mock_db_client,
    ), patch(
        "backend.executor.manager.async_update_node_execution_status",
        new_callable=AsyncMock,
    ), patch(
        "backend.integrations.creds_manager.IntegrationCredentialsManager"
    ):

        # Create a mock execution context

        mock_execution_context = ExecutionContext(
            human_in_the_loop_safe_mode=False,
        )

        # Create a mock execution processor for agent mode tests

        mock_execution_processor = AsyncMock()
        # Configure the execution processor mock with required attributes
        mock_execution_processor.running_node_execution = defaultdict(MagicMock)
        mock_execution_processor.execution_stats = MagicMock()
        mock_execution_processor.execution_stats_lock = threading.Lock()

        # Mock the on_node_execution method to return successful stats
        mock_node_stats = MagicMock()
        mock_node_stats.error = None  # No error
        mock_execution_processor.on_node_execution = AsyncMock(
            return_value=mock_node_stats
        )
        # Mock charge_node_usage (called before the tool executes; pins the baseline).
        # Returns (cost, remaining_balance). Must be AsyncMock because it is
        # an async method and is directly awaited in _execute_single_tool_with_manager.
        mock_execution_processor.charge_node_usage = AsyncMock(return_value=(10, 990))

        # Mock the get_execution_outputs_by_node_exec_id method
        mock_db_client.get_execution_outputs_by_node_exec_id.return_value = {
            "result": {"status": "success", "data": "search completed"}
        }

        # Test agent mode with max_iterations = 3
        input_data = OrchestratorBlock.Input(
            prompt="Complete this task using tools",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=llm_module.TEST_CREDENTIALS_INPUT,  # type: ignore
            agent_mode_max_iterations=3,  # Enable agent mode with 3 max iterations
        )

        outputs = {}
        async for output_name, output_data in block.run(
            input_data,
            credentials=llm_module.TEST_CREDENTIALS,
            graph_id="test-graph-id",
            node_id="test-node-id",
            graph_exec_id="test-exec-id",
            node_exec_id="test-node-exec-id",
            user_id="test-user-id",
            graph_version=1,
            execution_context=mock_execution_context,
            execution_processor=mock_execution_processor,
        ):
            outputs[output_name] = output_data

        # Verify agent mode behavior
        assert "tool_functions" in outputs  # tool_functions is yielded in both modes
        assert "finished" in outputs
        assert outputs["finished"] == "Task completed successfully"
        assert "conversations" in outputs

        # Verify the conversation includes tool responses
        conversations = outputs["conversations"]
        assert len(conversations) > 2  # Should have multiple conversation entries

        # Verify LLM was called twice (once for tool call, once for finish)
        assert llm_call_mock.call_count == 2

        # Verify tool was executed via execution processor
        assert mock_execution_processor.on_node_execution.call_count == 1

        # Verify charge_node_usage was actually called for the successful
        # tool execution — this guards against regressions where the
        # tool charging is accidentally removed.
        assert mock_execution_processor.charge_node_usage.call_count == 1


@pytest.mark.asyncio
async def test_orchestrator_traditional_mode_default():
    """Test that default behavior (agent_mode_max_iterations=0) works as traditional mode."""
    import backend.blocks.llm as llm_module
    from backend.blocks.orchestrator import OrchestratorBlock

    block = OrchestratorBlock()

    # Mock tool call
    mock_tool_call = MagicMock()
    mock_tool_call.function.name = "search_keywords"
    mock_tool_call.function.arguments = (
        '{"query": "test", "max_keyword_difficulty": 50}'
    )

    mock_response = MagicMock()
    mock_response.response = None
    mock_response.tool_calls = [mock_tool_call]
    mock_response.prompt_tokens = 50
    mock_response.completion_tokens = 25
    mock_response.reasoning = None
    mock_response.raw_response = {"role": "assistant", "content": None}

    mock_tool_signatures = [
        {
            "type": "function",
            "function": {
                "name": "search_keywords",
                "_sink_node_id": "test-sink-node-id",
                "_field_mapping": {},
                "parameters": {
                    "properties": {
                        "query": {"type": "string"},
                        "max_keyword_difficulty": {"type": "integer"},
                    },
                    "required": ["query", "max_keyword_difficulty"],
                },
            },
        }
    ]

    with patch(
        "backend.blocks.llm.llm_call",
        new_callable=AsyncMock,
        return_value=mock_response,
    ), patch.object(
        block, "_create_tool_node_signatures", return_value=mock_tool_signatures
    ):

        # Test default behavior (traditional mode)
        input_data = OrchestratorBlock.Input(
            prompt="Test prompt",
            model=llm_module.DEFAULT_LLM_MODEL,
            credentials=llm_module.TEST_CREDENTIALS_INPUT,  # type: ignore
            agent_mode_max_iterations=0,  # Traditional mode
        )

        # Create execution context

        mock_execution_context = ExecutionContext(human_in_the_loop_safe_mode=False)

        # Create a mock execution processor for tests

        mock_execution_processor = MagicMock()

        outputs = {}
        async for output_name, output_data in block.run(
            input_data,
            credentials=llm_module.TEST_CREDENTIALS,
            graph_id="test-graph-id",
            node_id="test-node-id",
            graph_exec_id="test-exec-id",
            node_exec_id="test-node-exec-id",
            user_id="test-user-id",
            graph_version=1,
            execution_context=mock_execution_context,
            execution_processor=mock_execution_processor,
        ):
            outputs[output_name] = output_data

        # Verify traditional mode behavior
        assert (
            "tool_functions" in outputs
        )  # Should yield tool_functions in traditional mode
        assert (
            "tools_^_test-sink-node-id_~_query" in outputs
        )  # Should yield individual tool parameters
        assert "tools_^_test-sink-node-id_~_max_keyword_difficulty" in outputs
        assert "conversations" in outputs


@pytest.mark.asyncio
async def test_orchestrator_uses_customized_name_for_blocks():
    """Test that OrchestratorBlock uses customized_name from node metadata for tool names."""
    from unittest.mock import MagicMock

    from backend.blocks.basic import StoreValueBlock
    from backend.blocks.orchestrator import OrchestratorBlock
    from backend.data.graph import Link, Node

    # Create a mock node with customized_name in metadata
    mock_node = MagicMock(spec=Node)
    mock_node.id = "test-node-id"
    mock_node.block_id = StoreValueBlock().id
    mock_node.metadata = {"customized_name": "My Custom Tool Name"}
    mock_node.block = StoreValueBlock()
    mock_node.input_default = {}

    # Create a mock link
    mock_link = MagicMock(spec=Link)
    mock_link.sink_name = "input"

    # Call the function directly
    result = await OrchestratorBlock._create_block_function_signature(
        mock_node, [mock_link]
    )

    # Verify the tool name uses the customized name (cleaned up)
    assert result["type"] == "function"
    assert result["function"]["name"] == "my_custom_tool_name"  # Cleaned version
    assert result["function"]["_sink_node_id"] == "test-node-id"


@pytest.mark.asyncio
async def test_orchestrator_falls_back_to_block_name():
    """Test that OrchestratorBlock falls back to block.name when no customized_name."""
    from unittest.mock import MagicMock

    from backend.blocks.basic import StoreValueBlock
    from backend.blocks.orchestrator import OrchestratorBlock
    from backend.data.graph import Link, Node

    # Create a mock node without customized_name
    mock_node = MagicMock(spec=Node)
    mock_node.id = "test-node-id"
    mock_node.block_id = StoreValueBlock().id
    mock_node.metadata = {}  # No customized_name
    mock_node.block = StoreValueBlock()
    mock_node.input_default = {}

    # Create a mock link
    mock_link = MagicMock(spec=Link)
    mock_link.sink_name = "input"

    # Call the function directly
    result = await OrchestratorBlock._create_block_function_signature(
        mock_node, [mock_link]
    )

    # Verify the tool name uses the block's default name
    assert result["type"] == "function"
    assert result["function"]["name"] == "storevalueblock"  # Default block name cleaned
    assert result["function"]["_sink_node_id"] == "test-node-id"


@pytest.mark.asyncio
async def test_orchestrator_uses_customized_name_for_agents():
    """Test that OrchestratorBlock uses customized_name from metadata for agent nodes."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from backend.blocks.orchestrator import OrchestratorBlock
    from backend.data.graph import Link, Node

    # Create a mock node with customized_name in metadata
    mock_node = MagicMock(spec=Node)
    mock_node.id = "test-agent-node-id"
    mock_node.metadata = {"customized_name": "My Custom Agent"}
    mock_node.input_default = {
        "graph_id": "test-graph-id",
        "graph_version": 1,
        "input_schema": {"properties": {"test_input": {"description": "Test input"}}},
    }

    # Create a mock link
    mock_link = MagicMock(spec=Link)
    mock_link.sink_name = "test_input"

    # Mock the database client
    mock_graph_meta = MagicMock()
    mock_graph_meta.name = "Original Agent Name"
    mock_graph_meta.description = "Agent description"

    mock_db_client = AsyncMock()
    mock_db_client.get_graph_metadata.return_value = mock_graph_meta

    with patch(
        "backend.blocks.orchestrator.get_database_manager_async_client",
        return_value=mock_db_client,
    ):
        result = await OrchestratorBlock._create_agent_function_signature(
            mock_node, [mock_link]
        )

    # Verify the tool name uses the customized name (cleaned up)
    assert result["type"] == "function"
    assert result["function"]["name"] == "my_custom_agent"  # Cleaned version
    assert result["function"]["_sink_node_id"] == "test-agent-node-id"


@pytest.mark.asyncio
async def test_orchestrator_agent_falls_back_to_graph_name():
    """Test that agent node falls back to graph name when no customized_name."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from backend.blocks.orchestrator import OrchestratorBlock
    from backend.data.graph import Link, Node

    # Create a mock node without customized_name
    mock_node = MagicMock(spec=Node)
    mock_node.id = "test-agent-node-id"
    mock_node.metadata = {}  # No customized_name
    mock_node.input_default = {
        "graph_id": "test-graph-id",
        "graph_version": 1,
        "input_schema": {"properties": {"test_input": {"description": "Test input"}}},
    }

    # Create a mock link
    mock_link = MagicMock(spec=Link)
    mock_link.sink_name = "test_input"

    # Mock the database client
    mock_graph_meta = MagicMock()
    mock_graph_meta.name = "Original Agent Name"
    mock_graph_meta.description = "Agent description"

    mock_db_client = AsyncMock()
    mock_db_client.get_graph_metadata.return_value = mock_graph_meta

    with patch(
        "backend.blocks.orchestrator.get_database_manager_async_client",
        return_value=mock_db_client,
    ):
        result = await OrchestratorBlock._create_agent_function_signature(
            mock_node, [mock_link]
        )

    # Verify the tool name uses the graph's default name
    assert result["type"] == "function"
    assert result["function"]["name"] == "original_agent_name"  # Graph name cleaned
    assert result["function"]["_sink_node_id"] == "test-agent-node-id"


async def _run_nested_tool(
    *,
    events: list[str],
    seen_baseline: list,
    charge_side_effect,
    dry_run: bool = False,
    tool_error: Exception | None = None,
    settle=None,
    tool_block_id: str = "1f292d4a-41a4-4977-9684-7c8d560b9f91",
    tool_input: dict | None = None,
    input_defaults: dict | None = None,
) -> GraphExecutionStats:
    """Run ``_execute_single_tool_with_manager`` against a tool node, with the
    charge and the node run replaced by fakes that record what the executor
    would see; the pre-flight is whatever ``charge_side_effect`` charges.
    ``events`` collects "charge" / "run" in call order and ``seen_baseline``
    the ``pre_flight_charge`` each run was started with. ``settle``, if given,
    is awaited with the entry after the run, where the executor reconciles,
    and the delta it returns is added to the run's stats as the manager does.
    ``tool_block_id`` and ``tool_input`` are the tool node's block and the
    input supplied by the model. Returns the run's stats.
    """
    from backend.blocks.orchestrator import ExecutionParams, OrchestratorBlock, ToolInfo

    block = OrchestratorBlock()
    mock_db_client = AsyncMock()
    target_node = MagicMock()
    target_node.input_default = (
        input_defaults if input_defaults is not None else {"model": "gpt-5.5-pro"}
    )
    target_node.block_id = tool_block_id
    mock_db_client.get_node.return_value = target_node
    node_exec_result = MagicMock()
    node_exec_result.node_exec_id = "nested-exec-id"
    stored = {}

    async def upsert_input(*, input_name, input_data, **_kwargs):
        stored[input_name] = input_data
        return node_exec_result, stored.copy()

    mock_db_client.upsert_execution_input.side_effect = upsert_input
    mock_db_client.get_execution_outputs_by_node_exec_id.return_value = {}

    async def charge(entry):
        events.append("charge")
        return await charge_side_effect(entry)

    async def run_node(node_exec, graph_stats_pair, **_kwargs):
        events.append("run")
        seen_baseline.append(node_exec.pre_flight_charge)
        if settle:
            delta = await settle(node_exec)
            graph_stats, lock = graph_stats_pair
            with lock:
                graph_stats.cost += delta
        stats = MagicMock()
        stats.error = tool_error
        return stats

    processor = MagicMock()
    processor.nodes_input_masks = None
    processor.running_node_execution = defaultdict(MagicMock)
    processor.execution_stats = GraphExecutionStats()
    processor.execution_stats_lock = threading.Lock()
    processor.charge_node_usage = AsyncMock(side_effect=charge)
    processor.on_node_execution = AsyncMock(side_effect=run_node)

    tool_info = ToolInfo(
        tool_call=MagicMock(id="call_1"),
        tool_name="write_text",
        tool_def={"function": {"name": "write_text", "_sink_node_id": "sink"}},
        input_data=tool_input if tool_input is not None else {"prompt": "x"},
        field_mapping={},
    )
    params = ExecutionParams(
        user_id="u",
        graph_id="g",
        node_id="n",
        graph_version=1,
        graph_exec_id="ge",
        node_exec_id="ne",
        execution_context=ExecutionContext(dry_run=dry_run),
    )
    with patch(
        "backend.blocks.orchestrator.get_database_manager_async_client",
        return_value=mock_db_client,
    ):
        await block._execute_single_tool_with_manager(tool_info, params, processor)
    return processor.execution_stats


@pytest.mark.asyncio
async def test_tool_call_model_pin_overrides_exact_and_nested_defaults():
    charge = AsyncMock(return_value=(0, 0))
    await _run_nested_tool(
        events=[],
        seen_baseline=[],
        charge_side_effect=charge,
        input_defaults={"input_#_a": 0, "input_#_a_$_0": 2},
        tool_input={"input_#_a": 42},
    )
    charge.assert_awaited_once()
    assert charge.await_args is not None
    entry = charge.await_args.args[0]
    assert merge_execution_input(entry.inputs.copy())["input"] == {"a": 42}


@pytest.mark.asyncio
async def test_nested_tool_reconciles_against_the_charge_actually_collected():
    """A nested tool execution is charged before it runs, and reaches
    reconciliation with a pre-flight baseline equal to what was charged.

    Kills: charging the tool only after it runs (the old flow), where a call
    that fails before any usage is tracked is reconciled against a pre-flight
    that was never collected. A missing baseline is caught by the zero-baseline
    and wallet tests below.
    """

    async def charge(entry):
        entry.pre_flight_charge = 60
        return 60, 40

    events: list[str] = []
    seen_baseline: list = []
    await _run_nested_tool(
        events=events,
        seen_baseline=seen_baseline,
        charge_side_effect=charge,
        tool_error=RuntimeError("tool failed before any usage was tracked"),
    )

    assert events == ["charge", "run"]
    assert seen_baseline == [60]


@pytest.mark.asyncio
async def test_nested_tool_is_charged_for_the_model_it_runs():
    """A tool call's arguments reach the charge before the block coerces them
    to its input types, so a model named as the block resolves it from a
    provider prefix is charged as that model, through the real charge."""
    wallet = MagicMock()
    wallet.spend_credits.return_value = 1_000
    events: list[str] = []

    with (
        patch("backend.executor.billing.get_db_client", return_value=wallet),
        # Nothing is charged where credits are off.
        patch.object(billing.settings.config, "enable_credit", True),
    ):
        await _run_nested_tool(
            events=events,
            seen_baseline=[],
            charge_side_effect=billing.charge_node_usage,
            tool_block_id=AIConditionBlock().id,
            tool_input={
                "input_value": "hi",
                "condition": "is a greeting",
                "model": "anthropic/claude-sonnet-5.5",
                "credentials": {
                    "id": anthropic_credentials.id,
                    "provider": anthropic_credentials.provider,
                    "type": anthropic_credentials.type,
                },
            },
        )

    assert events == ["charge", "run"]
    [spend] = wallet.spend_credits.call_args_list
    assert spend.kwargs["cost"] == MODEL_COST[LLMModel.CLAUDE_5_5_SONNET] > 0


@pytest.mark.asyncio
async def test_nested_tool_baseline_is_zero_when_nothing_was_charged():
    """If the charge does not happen (dry run) or fails for a reason other than
    the balance, the tool runs with a baseline of 0, so reconciliation can
    never refund a pre-flight that was not collected, and nothing is added to
    the run's cost."""

    async def broken_charge(_entry):
        raise RuntimeError("database unavailable")

    async def no_charge(_entry):  # pragma: no cover - must not be called
        raise AssertionError("dry runs are not charged")

    events: list[str] = []
    seen_baseline: list = []
    run_stats = await _run_nested_tool(
        events=events, seen_baseline=seen_baseline, charge_side_effect=broken_charge
    )
    assert events == ["charge", "run"]
    assert seen_baseline == [0]
    assert run_stats.cost == 0

    events, seen_baseline = [], []
    run_stats = await _run_nested_tool(
        events=events,
        seen_baseline=seen_baseline,
        charge_side_effect=no_charge,
        dry_run=True,
    )
    assert events == ["run"]
    assert seen_baseline == [0]
    assert run_stats.cost == 0


@pytest.mark.asyncio
async def test_nested_tool_is_not_run_when_the_balance_cannot_cover_it():
    """The pre-flight is charged before the tool runs, so an insufficient
    balance stops the agent loop instead of letting the tool run unpaid."""
    from backend.util.exceptions import InsufficientBalanceError

    async def refused(_entry):
        raise InsufficientBalanceError(
            user_id="u", message="not enough credits", balance=0, amount=60
        )

    events: list[str] = []
    with pytest.raises(InsufficientBalanceError):
        await _run_nested_tool(
            events=events, seen_baseline=[], charge_side_effect=refused
        )
    assert events == ["charge"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_error", "used_usd", "expected_ledger"),
    [
        (RuntimeError("tool failed before any usage was tracked"), None, [25, -25]),
        (None, 0.40, [25, 35]),
    ],
    ids=["failed-before-usage", "succeeded-with-usage"],
)
async def test_a_tool_call_bills_its_usage_and_the_run_cost_shows_it(
    monkeypatch, tool_error, used_usd, expected_ledger
):
    """Through the real charge and reconciliation, a tool call's pre-flight is
    charged and then settled to its tracked usage, and the run's cost shows
    what the wallet paid. A call that fails before any usage nets 0; the old
    flow charged only after a successful run, so the refund landed with no
    charge before it and credited the wallet 25. The run's cost used to miss
    every tool call's pre-flight and show only the reconciliation delta."""
    ledger: list[int] = []

    def spend(*, cost: int, **_kwargs) -> int:
        ledger.append(cost)
        return 1000 - sum(ledger)

    sync_db = MagicMock()
    sync_db.spend_credits.side_effect = spend
    async_db = MagicMock()
    async_db.spend_credits = AsyncMock(side_effect=spend)
    # Nothing is charged where credits are off.
    monkeypatch.setattr(billing.settings.config, "enable_credit", True)
    monkeypatch.setattr(billing, "get_db_client", lambda: sync_db)
    monkeypatch.setattr(billing, "get_database_manager_async_client", lambda: async_db)
    monkeypatch.setattr(billing, "get_block", lambda _id: AITextGeneratorBlock())
    monkeypatch.setattr(billing, "handle_low_balance", lambda *_args: None)
    monkeypatch.setattr(executor_utils, "get_preflight_estimate", lambda _id: 25)
    monkeypatch.setitem(
        BLOCK_COSTS,
        AITextGeneratorBlock,
        [BlockCost(cost_amount=150, cost_type=BlockCostType.COST_USD)],
    )

    async def reconcile(node_exec):
        delta, _ = await billing.charge_reconciled_usage(
            node_exec=node_exec,
            stats=NodeExecutionStats(
                provider_cost=used_usd,
                provider_cost_type="cost_usd" if used_usd else None,
            ),
            pre_flight_charge=node_exec.pre_flight_charge,
        )
        return delta

    run_stats = await _run_nested_tool(
        events=[],
        seen_baseline=[],
        charge_side_effect=billing.charge_node_usage,
        tool_error=tool_error,
        settle=reconcile,
    )

    assert ledger == expected_ledger
    assert run_stats.cost == sum(ledger)
