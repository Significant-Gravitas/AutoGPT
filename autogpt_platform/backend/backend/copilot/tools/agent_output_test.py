"""Tests for AgentOutputTool response building — run-health surfacing.

A COMPLETED graph run can contain FAILED nodes (node errors don't fail the
run) or produce no outputs; the response message must surface that instead
of reading as success.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.data.execution import (
    ExecutionStatus,
    GraphExecution,
    GraphExecutionMeta,
    GraphExecutionWithNodes,
)

from .agent_output import AgentOutputTool, check_back_seconds

_MODULE = "backend.copilot.tools.agent_output"


def _agent() -> MagicMock:
    agent = MagicMock()
    agent.id = "lib-1"
    agent.name = "Test Agent"
    agent.graph_id = "graph-1"
    return agent


def _execution(
    *,
    with_nodes: bool,
    outputs: dict,
    node_executions: list,
    node_error_count: int = 0,
):
    spec = GraphExecutionWithNodes if with_nodes else GraphExecution
    execution = MagicMock(spec=spec)
    execution.id = "exec-1"
    execution.status = ExecutionStatus.COMPLETED
    execution.started_at = None
    execution.ended_at = None
    execution.outputs = outputs
    execution.inputs = None
    execution.stats = GraphExecutionMeta.Stats(node_error_count=node_error_count)
    if with_nodes:
        execution.node_executions = node_executions
    return execution


def _failed_node() -> MagicMock:
    ne = MagicMock()
    ne.status = ExecutionStatus.FAILED
    ne.node_id = "n1"
    ne.block_id = "block-x"
    ne.output_data = {"error": ["boom exploded"]}
    ne.input_data = {}
    ne.start_time = None
    ne.end_time = None
    return ne


def test_completed_with_failed_node_warns():
    response = AgentOutputTool()._build_response(
        agent=_agent(),
        execution=_execution(
            with_nodes=True,
            outputs={"result": ["ok"]},
            node_executions=[_failed_node()],
        ),
        available_executions=[],
        session_id="sess-1",
    )
    assert "FAILED despite the COMPLETED" in response.message
    assert response.execution.nodes_failed is not None
    assert "show_execution_details" not in response.message


_NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)


def _past_run(status: ExecutionStatus, seconds: float) -> SimpleNamespace:
    started = _NOW - timedelta(hours=1)
    return SimpleNamespace(
        status=status,
        started_at=started,
        ended_at=started + timedelta(seconds=seconds),
    )


@pytest.mark.parametrize(
    ("recent", "elapsed", "expected"),
    [
        # Nothing finished to go by.
        ([], 0, 10),
        ([_past_run(ExecutionStatus.FAILED, 30)], 0, 10),
        # The median finished run, less what this one has had.
        (
            [
                _past_run(ExecutionStatus.COMPLETED, 20),
                _past_run(ExecutionStatus.COMPLETED, 30),
                _past_run(ExecutionStatus.COMPLETED, 400),
            ],
            5,
            25,
        ),
        # Never sooner than 5 s, nor later than a minute.
        ([_past_run(ExecutionStatus.COMPLETED, 30)], 40, 5),
        ([_past_run(ExecutionStatus.COMPLETED, 900)], 0, 60),
    ],
)
def test_a_running_run_says_when_to_check_back(recent, elapsed, expected):
    running = SimpleNamespace(started_at=_NOW - timedelta(seconds=elapsed))

    assert check_back_seconds(running, recent, now=_NOW) == expected


@pytest.mark.parametrize("external_caller", [True, False])
def test_a_running_result_tells_an_mcp_client_when_to_look_again(
    external_caller: bool,
):
    """An MCP client can't wait inside the call (it has no wait_if_running),
    so it gets a time to come back instead of an argument it doesn't have."""
    execution = _execution(with_nodes=False, outputs={}, node_executions=[])
    execution.status = ExecutionStatus.RUNNING

    response = AgentOutputTool()._build_response(
        _agent(), execution, [], "sess-1", external_caller=external_caller
    )

    assert response.check_after_seconds == 10
    if external_caller:
        assert "Check back in about 10 seconds" in response.message
        assert "wait_if_running" not in response.message
    else:
        assert "wait_if_running" in response.message


def test_a_finished_result_carries_no_check_back():
    execution = _execution(with_nodes=False, outputs={"r": ["ok"]}, node_executions=[])

    response = AgentOutputTool()._build_response(
        _agent(), execution, [], "sess-1", external_caller=True
    )

    assert response.check_after_seconds is None


def test_failed_run_exposes_bounded_error_as_untrusted_detail():
    execution = _execution(with_nodes=True, outputs={}, node_executions=[])
    execution.status = ExecutionStatus.FAILED
    execution.stats = GraphExecutionMeta.Stats(error="Unable to start " * 80)
    tool = AgentOutputTool()
    response = tool._build_response(
        _agent(), execution, [], "sess-1", include_run_error=True
    )
    assert response.execution is not None
    assert response.execution.run_error == execution.stats.error[:500]
    assert response.outside == (response.execution,)
    assert "Unable to start" not in response.message

    response = tool._build_response(_agent(), execution, [], "sess-1")
    assert response.execution is not None
    assert response.execution.run_error is None


def test_completed_empty_outputs_without_nodes_nudges_details():
    """Without the per-node trace loaded, the warning nudges a re-call with
    show_execution_details=true."""
    response = AgentOutputTool()._build_response(
        agent=_agent(),
        execution=_execution(with_nodes=False, outputs={}, node_executions=[]),
        available_executions=[],
        session_id="sess-1",
    )
    assert "produced no outputs" in response.message
    assert "show_execution_details=true" in response.message


def test_completed_with_output_and_failed_node_warns_without_the_trace():
    """The default call loads no per-node trace. A run that produced output
    while a node failed must still warn, from the run's own failure count."""
    response = AgentOutputTool()._build_response(
        agent=_agent(),
        execution=_execution(
            with_nodes=False,
            outputs={"result": ["partial"]},
            node_executions=[],
            node_error_count=1,
        ),
        available_executions=[],
        session_id="sess-1",
    )
    assert "1 node(s) FAILED despite the COMPLETED" in response.message
    assert "show_execution_details=true" in response.message


def test_healthy_completed_has_no_warning():
    response = AgentOutputTool()._build_response(
        agent=_agent(),
        execution=_execution(
            with_nodes=True, outputs={"result": ["ok"]}, node_executions=[]
        ),
        available_executions=[],
        session_id="sess-1",
    )
    assert "WARNING" not in response.message
    assert response.execution.nodes_failed is None


def _library(**methods) -> MagicMock:
    lib = MagicMock()
    for name, mock in methods.items():
        setattr(lib, name, mock)
    return lib


async def _resolve(lib: MagicMock, **kwargs) -> tuple:
    args = {"agent_name": None, "library_agent_id": None, "store_slug": None}
    args.update(kwargs)
    with patch(f"{_MODULE}.library_db", return_value=lib):
        return await AgentOutputTool()._resolve_agent(user_id="user-1", **args)


async def test_resolve_unknown_library_id_names_the_workflow():
    lib = _library(get_library_agent=AsyncMock(side_effect=ValueError("missing")))
    agent, error = await _resolve(lib, library_agent_id="lib-9")
    assert agent is None
    assert error == "Library workflow 'lib-9' not found"


async def test_resolve_unknown_store_slug_names_the_workflow():
    with patch(
        f"{_MODULE}.fetch_graph_from_store_slug",
        AsyncMock(return_value=(None, None)),
    ):
        agent, error = await _resolve(_library(), store_slug="alice/digest")
    assert agent is None
    assert error == "Workflow 'alice/digest' not found in marketplace"


async def test_resolve_store_workflow_missing_from_library_says_add_it():
    graph = MagicMock()
    graph.id = "graph-7"
    lib = _library(get_library_agent_by_graph_id=AsyncMock(return_value=None))
    with patch(
        f"{_MODULE}.fetch_graph_from_store_slug",
        AsyncMock(return_value=(graph, None)),
    ):
        agent, error = await _resolve(lib, store_slug="alice/digest")
    assert agent is None
    assert error == (
        "Workflow 'alice/digest' is not in your library. "
        "Add it first to see outputs."
    )


async def test_resolve_name_with_no_match_names_workflows():
    lib = _library(list_library_agents=AsyncMock(return_value=MagicMock(agents=[])))
    agent, error = await _resolve(lib, agent_name="Digest")
    assert agent is None
    assert error == "No workflows matching 'Digest' found in your library"


async def test_resolve_name_search_failure_names_the_workflow():
    lib = _library(list_library_agents=AsyncMock(side_effect=RuntimeError("db down")))
    agent, error = await _resolve(lib, agent_name="Digest")
    assert agent is None
    assert error == "Error searching for workflow: db down"


async def test_resolve_with_no_identifier_asks_for_a_workflow_name():
    agent, error = await _resolve(_library())
    assert agent is None
    assert error == "Please specify a workflow name, library_agent_id, or store_slug"
