"""Tests for AgentOutputTool response building — run-health surfacing.

A COMPLETED graph run can contain FAILED nodes (node errors don't fail the
run) or produce no outputs; the response message must surface that instead
of reading as success.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.data.execution import (
    ExecutionStatus,
    GraphExecution,
    GraphExecutionMeta,
    GraphExecutionWithNodes,
)
from backend.util.exceptions import NotFoundError

from ._test_data import make_session
from .agent_output import AgentMiss, AgentOutputTool
from .models import ErrorResponse, NoResultsResponse

_MODULE = "backend.copilot.tools.agent_output"


async def test_an_unknown_workflow_id_is_an_error_but_an_unmatched_name_is_not():
    """An id that names nothing is an error, as in every tool; a name search
    that matched nothing is an answer."""
    lib = MagicMock()
    lib.get_library_agent = AsyncMock(return_value=None)
    lib.list_library_agents = AsyncMock(return_value=MagicMock(agents=[]))
    session = make_session("user-1")

    with patch(f"{_MODULE}.library_db", return_value=lib):
        by_id = await AgentOutputTool()._execute(
            user_id="user-1", session=session, library_agent_id="lib-9"
        )
        by_name = await AgentOutputTool()._execute(
            user_id="user-1", session=session, agent_name="Digest"
        )

    assert isinstance(by_id, ErrorResponse)
    assert by_id.error == "agent_not_found"
    assert isinstance(by_name, NoResultsResponse)


async def test_a_run_whose_workflow_left_the_library_is_an_error():
    run = MagicMock(graph_id="graph-7", expert_id=None, organization_id=None)
    executions = MagicMock(get_graph_execution=AsyncMock(return_value=run))
    lib = MagicMock(get_library_agent_by_graph_id=AsyncMock(return_value=None))

    with (
        patch(f"{_MODULE}.execution_db", return_value=executions),
        patch(f"{_MODULE}.library_db", return_value=lib),
    ):
        result = await AgentOutputTool()._execute(
            user_id="user-1", session=make_session("user-1"), execution_id="run-1"
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "agent_not_found"
    assert "graph-7" in result.message


@pytest.mark.parametrize(
    "arguments, error",
    [
        ({}, "missing_identifier"),
        ({"execution_id": "run-9"}, "execution_not_found"),
        ({"library_agent_id": "lib-1", "execution_id": "run-9"}, "execution_not_found"),
    ],
    ids=["no identifier", "an unknown run", "an unknown run of a workflow"],
)
async def test_a_call_naming_nothing_answers_with_its_code(arguments, error):
    executions = MagicMock(get_graph_execution=AsyncMock(return_value=None))
    lib = MagicMock(get_library_agent=AsyncMock(return_value=_agent()))

    with (
        patch(f"{_MODULE}.execution_db", return_value=executions),
        patch(f"{_MODULE}.library_db", return_value=lib),
    ):
        result = await AgentOutputTool()._execute(
            user_id="user-1", session=make_session("user-1"), **arguments
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == error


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
    lib = _library(get_library_agent=AsyncMock(side_effect=NotFoundError("missing")))
    agent, miss = await _resolve(lib, library_agent_id="lib-9")
    assert agent is None
    assert miss == AgentMiss(
        message="Library workflow 'lib-9' not found", error="agent_not_found"
    )


async def test_resolve_a_failed_read_is_not_a_miss():
    """A read that fails says nothing about whether the workflow exists, so it
    goes to the tool's failure handling rather than out as agent_not_found."""
    lib = _library(get_library_agent=AsyncMock(side_effect=RuntimeError("db down")))
    with pytest.raises(RuntimeError, match="db down"):
        await _resolve(lib, library_agent_id="lib-1")


async def test_resolve_unknown_store_slug_names_the_workflow():
    with patch(
        f"{_MODULE}.fetch_graph_from_store_slug",
        AsyncMock(return_value=(None, None)),
    ):
        agent, miss = await _resolve(_library(), store_slug="alice/digest")
    assert agent is None
    assert miss == AgentMiss(
        message="Workflow 'alice/digest' not found in marketplace",
        error="agent_not_found",
    )


async def test_resolve_store_workflow_missing_from_library_says_add_it():
    graph = MagicMock()
    graph.id = "graph-7"
    lib = _library(get_library_agent_by_graph_id=AsyncMock(return_value=None))
    with patch(
        f"{_MODULE}.fetch_graph_from_store_slug",
        AsyncMock(return_value=(graph, None)),
    ):
        agent, miss = await _resolve(lib, store_slug="alice/digest")
    assert agent is None
    assert miss == AgentMiss(
        message="Workflow 'alice/digest' is not in your library. "
        "Add it first to see outputs.",
        error="agent_not_found",
    )


async def test_resolve_name_with_no_match_names_workflows():
    """A name search that matched nothing is an answer, not an error."""
    lib = _library(list_library_agents=AsyncMock(return_value=MagicMock(agents=[])))
    agent, miss = await _resolve(lib, agent_name="Digest")
    assert agent is None
    assert miss == AgentMiss(
        message="No workflows matching 'Digest' found in your library", error=None
    )


async def test_resolve_name_search_failure_names_the_workflow():
    lib = _library(list_library_agents=AsyncMock(side_effect=RuntimeError("db down")))
    agent, miss = await _resolve(lib, agent_name="Digest")
    assert agent is None
    assert miss == AgentMiss(
        message="Error searching for workflow: db down", error="agent_search_failed"
    )


async def test_resolve_with_no_identifier_asks_for_a_workflow_name():
    agent, miss = await _resolve(_library())
    assert agent is None
    assert miss == AgentMiss(
        message="Please specify a workflow name, library_agent_id, or store_slug",
        error="missing_identifier",
    )
