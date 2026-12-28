"""Tests for AgentOutputTool response building — run-health surfacing.

A COMPLETED graph run can contain FAILED nodes (node errors don't fail the
run) or produce no outputs; the response message must surface that instead
of reading as success.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.model import ChatSessionMetadata
from backend.data.execution import (
    ExecutionStatus,
    GraphExecution,
    GraphExecutionMeta,
    GraphExecutionWithNodes,
)
from backend.util.exceptions import NotFoundError

from ._test_data import make_session
from .agent_output import AgentOutputTool, Miss, _finished_runs, check_back_seconds
from .models import AgentOutputResponse, ErrorResponse, NoResultsResponse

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
    run = MagicMock(
        graph_id="graph-7", expert_id=None, organization_id=None, team_id=None
    )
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
    """A library entry in the chat's own org and team, which `make_session`
    leaves unset: the tool reads only an exact match of both."""
    agent = MagicMock()
    agent.id = "lib-1"
    agent.name = "Test Agent"
    agent.graph_id = "graph-1"
    agent.organization_id = None
    agent.team_id = None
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
        ([_past_run(ExecutionStatus.COMPLETED, 30)], 28, 5),
        ([_past_run(ExecutionStatus.COMPLETED, 900)], 0, 60),
        # Past its median, as long again as the run has overrun: a stuck run is
        # asked about less and less often, not every 5 s.
        ([_past_run(ExecutionStatus.COMPLETED, 30)], 33, 5),
        ([_past_run(ExecutionStatus.COMPLETED, 30)], 70, 40),
        ([_past_run(ExecutionStatus.COMPLETED, 30)], 1000, 60),
        # Queued, not started yet: the whole median is still ahead.
        ([_past_run(ExecutionStatus.COMPLETED, 30)], None, 30),
    ],
)
def test_a_running_run_says_when_to_check_back(recent, elapsed, expected):
    running = SimpleNamespace(
        started_at=None if elapsed is None else _NOW - timedelta(seconds=elapsed)
    )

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

    # Otto is told to wait instead, so only a client gets a time.
    assert response.check_after_seconds == (10 if external_caller else None)
    if external_caller:
        assert (
            "Call this tool again with execution_id 'exec-1' in about 10 seconds"
            in response.message
        )
        assert "wait_if_running" not in response.message
    else:
        assert "wait_if_running" in response.message


def _in_org(
    run: SimpleNamespace, organization_id: str, team_id: str | None = None
) -> SimpleNamespace:
    run.organization_id = organization_id
    run.team_id = team_id
    return run


async def test_a_credential_restricted_to_a_team_is_timed_by_that_teams_runs():
    """Its call reaches its team's runs alone (`tenancy.reaches`), so another
    team's, or the organization's home ones, don't time its run."""
    execution = SimpleNamespace(status=ExecutionStatus.RUNNING, graph_id="graph-1")
    session = MagicMock(
        external_caller=True,
        expert_id=None,
        organization_id="org-1",
        external_team_id_restriction="team-1",
    )
    ours = _in_org(_past_run(ExecutionStatus.COMPLETED, 40), "org-1", "team-1")
    others = [
        _in_org(_past_run(ExecutionStatus.COMPLETED, 900), "org-1", "team-2"),
        _in_org(_past_run(ExecutionStatus.COMPLETED, 900), "org-1"),
    ]
    executions = MagicMock(get_graph_executions=AsyncMock(return_value=[ours, *others]))

    with patch(f"{_MODULE}.execution_db", return_value=executions):
        runs = await _finished_runs(execution, [], "user-1", session)

    assert runs == [ours]


@pytest.mark.parametrize(
    ("status", "held", "external_caller", "fetches"),
    [
        (ExecutionStatus.RUNNING, [], True, True),
        (ExecutionStatus.QUEUED, [_past_run(ExecutionStatus.FAILED, 30)], True, True),
        (
            ExecutionStatus.RUNNING,
            [_past_run(ExecutionStatus.COMPLETED, 30)],
            True,
            False,
        ),
        (ExecutionStatus.COMPLETED, [], True, False),
        # Otto waits with wait_if_running, so it never needs them.
        (ExecutionStatus.RUNNING, [], False, False),
    ],
)
async def test_past_runs_are_fetched_only_for_an_mcp_clients_running_run(
    status: ExecutionStatus, held: list, external_caller: bool, fetches: bool
):
    """Only a run still going needs a check-back time, and runs that came with
    it are enough to time it by. The fetch is the caller's own runs of the
    workflow, its expert's when it is one; another organization's don't count."""
    execution = SimpleNamespace(status=status, graph_id="graph-1")
    session = MagicMock(
        external_caller=external_caller,
        expert_id="expert-1",
        organization_id="org-1",
        external_team_id_restriction=None,
    )
    ours = _in_org(_past_run(ExecutionStatus.COMPLETED, 40), "org-1")
    theirs = _in_org(_past_run(ExecutionStatus.COMPLETED, 900), "org-2")
    executions = MagicMock(get_graph_executions=AsyncMock(return_value=[ours, theirs]))

    with patch(f"{_MODULE}.execution_db", return_value=executions):
        runs = await _finished_runs(execution, held, "user-1", session)

    assert runs == ([ours] if fetches else [])
    if fetches:
        executions.get_graph_executions.assert_awaited_once_with(
            graph_id="graph-1",
            user_id="user-1",
            statuses=[ExecutionStatus.COMPLETED],
            limit=10,
            expert_id="expert-1",
        )
    else:
        executions.get_graph_executions.assert_not_awaited()


@pytest.mark.parametrize(
    "identifiers",
    [
        {"execution_id": "exec-1"},
        {"agent_name": "Digest", "execution_id": "exec-1"},
        {"library_agent_id": "lib-1", "execution_id": "exec-1"},
    ],
    ids=["by its id alone", "with the workflow's name", "with its library id"],
)
async def test_a_run_read_by_its_id_is_timed_by_its_workflows_past_runs(
    identifiers: dict[str, str],
):
    """A run read by its id comes without the workflow's other runs, however
    the workflow is named, so the check-back time comes from runs fetched for
    it, not the default."""
    running = _execution(with_nodes=False, outputs={}, node_executions=[])
    running.status = ExecutionStatus.RUNNING
    running.graph_id = "graph-1"
    running.graph_version = 1
    running.started_at = datetime.now(timezone.utc)
    running.expert_id = None
    running.organization_id = "org-1"
    running.team_id = None
    executions = MagicMock(
        get_graph_execution=AsyncMock(return_value=running),
        get_graph_executions=AsyncMock(
            return_value=[_in_org(_past_run(ExecutionStatus.COMPLETED, 900), "org-1")]
        ),
    )
    agent = _agent()
    agent.organization_id = "org-1"
    library = _library(
        get_library_agent_by_graph_id=AsyncMock(return_value=agent),
        get_library_agent=AsyncMock(return_value=agent),
        list_library_agents=AsyncMock(return_value=MagicMock(agents=[agent])),
    )
    session = MagicMock(
        session_id="sess-1",
        metadata=ChatSessionMetadata(),
        external_caller=True,
        organization_id="org-1",
        team_id=None,
        expert_id=None,
        external_team_id_restriction=None,
    )

    with (
        patch(f"{_MODULE}.execution_db", return_value=executions),
        patch(f"{_MODULE}.library_db", return_value=library),
    ):
        response = await AgentOutputTool()._execute("user-1", session, **identifiers)

    assert isinstance(response, AgentOutputResponse)
    assert response.check_after_seconds == 60
    assert "in about 60 seconds" in response.message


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
    lib = _library(get_library_agent=AsyncMock(side_effect=NotFoundError("missing")))
    agent, miss = await _resolve(lib, library_agent_id="lib-9")
    assert agent is None
    assert miss == Miss(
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
    assert miss == Miss(
        message="Workflow 'alice/digest' not found in marketplace",
        error="agent_not_found",
    )


async def test_resolve_unavailable_store_version_names_the_workflow():
    """A listing whose version is no longer available names no workflow either,
    so it is the same coded miss, not a failure."""
    with patch(
        f"{_MODULE}.fetch_graph_from_store_slug",
        AsyncMock(side_effect=NotFoundError("version unavailable")),
    ):
        agent, miss = await _resolve(_library(), store_slug="alice/digest")
    assert agent is None
    assert miss == Miss(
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
    assert miss == Miss(
        message="Workflow 'alice/digest' is not in your library. "
        "Add it first to see outputs.",
        error="agent_not_found",
    )


async def test_resolve_name_with_no_match_names_workflows():
    """A name search that matched nothing is an answer, not an error."""
    lib = _library(list_library_agents=AsyncMock(return_value=MagicMock(agents=[])))
    agent, miss = await _resolve(lib, agent_name="Digest")
    assert agent is None
    assert miss == Miss(
        message="No workflows matching 'Digest' found in your library", error=None
    )


async def test_resolve_name_search_failure_names_the_workflow():
    lib = _library(list_library_agents=AsyncMock(side_effect=RuntimeError("db down")))
    agent, miss = await _resolve(lib, agent_name="Digest")
    assert agent is None
    assert miss == Miss(
        message="Error searching for workflow: db down", error="agent_search_failed"
    )
    # Analytics names the failure by its code, which only a Miss declares.
    reply = ErrorResponse(message=miss.message, error=miss.error, session_id=None)
    assert reply.failure_reason() == "agent_search_failed"


async def test_resolve_with_no_identifier_asks_for_a_workflow_name():
    agent, miss = await _resolve(_library())
    assert agent is None
    assert miss == Miss(
        message="Please specify a workflow name, library_agent_id, or store_slug",
        error="missing_identifier",
    )
