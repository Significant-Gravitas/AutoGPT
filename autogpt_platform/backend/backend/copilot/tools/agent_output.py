"""Tool for retrieving agent execution outputs from user's library."""

import logging
import re
import statistics
from datetime import datetime, timedelta, timezone
from typing import Any

from prisma.enums import APIKeyPermission
from pydantic import BaseModel, Field, field_validator

from backend.api.features.library.model import LibraryAgent
from backend.copilot.constants import MAX_TOOL_WAIT_SECONDS
from backend.copilot.gate.workflow import awaiting_whom, card_chat_for_run
from backend.copilot.model import ChatSession
from backend.copilot.session_permissions import is_unwatched_run
from backend.data.db_accessors import execution_db, library_db
from backend.data.execution import (
    ExecutionStatus,
    GraphExecution,
    GraphExecutionMeta,
    GraphExecutionWithNodes,
)
from backend.data.tenancy import ResourceAccess
from backend.util.exceptions import NotFoundError
from backend.util.tenancy_urls import library_agent_path

from .base import BaseTool, parameters_without
from .execution_utils import (
    TERMINAL_STATUSES,
    NodeFailureSummary,
    build_run_health_warning,
    summarize_node_failures,
    wait_for_execution,
)
from .external_scope import external_tenant, in_external_reach, in_tenant
from .models import (
    AgentOutputResponse,
    ErrorResponse,
    ExecutionOutputInfo,
    NoResultsResponse,
    ToolResponseBase,
)
from .utils import fetch_graph_from_store_slug

logger = logging.getLogger(__name__)
_RUN_ERROR_MAX_CHARS = 500

# When to look again at a run still going, in seconds.
_CHECK_BACK_DEFAULT = 10
_CHECK_BACK_MIN = 5
_CHECK_BACK_MAX = 60
# How many of a workflow's runs a read lists, and times a run still going by.
_RECENT_RUNS_LIMIT = 10

# A run in one of these hasn't finished, so its outputs may be incomplete.
_STILL_GOING = (
    ExecutionStatus.RUNNING,
    ExecutionStatus.QUEUED,
    ExecutionStatus.INCOMPLETE,
)


def check_back_seconds(
    execution: GraphExecutionMeta,
    recent: list[GraphExecutionMeta],
    now: datetime | None = None,
) -> int:
    """When a run still going is worth looking at again, kept between
    _CHECK_BACK_MIN and _CHECK_BACK_MAX: the time left to its workflow's median
    finished run or, once past that, as long again as it has overrun, so a
    stuck run is asked about less and less often. _CHECK_BACK_DEFAULT with no
    finished run to go by."""
    durations = [
        (run.ended_at - run.started_at).total_seconds()
        for run in recent
        if run.status == ExecutionStatus.COMPLETED and run.started_at and run.ended_at
    ]
    if not durations:
        return _CHECK_BACK_DEFAULT
    elapsed = (
        ((now or datetime.now(timezone.utc)) - execution.started_at).total_seconds()
        if execution.started_at
        else 0.0
    )
    median = statistics.median(durations)
    wait = median - elapsed if elapsed < median else elapsed - median
    return int(min(max(wait, _CHECK_BACK_MIN), _CHECK_BACK_MAX))


async def _finished_runs(
    execution: GraphExecution | GraphExecutionWithNodes | None,
    held: list[GraphExecutionMeta],
    user_id: str,
    session: ChatSession,
) -> list[GraphExecutionMeta]:
    """The workflow's recent finished runs, for timing an MCP client's next
    look at a run still going, when none came with it: a run read by its id
    comes alone, and an MCP caller, which can't wait, lists only finished runs.
    Otto waits with wait_if_running instead, so it never reads them."""
    if not session.external_caller:
        return []
    if execution is None or execution.status not in _STILL_GOING:
        return []
    if any(run.status == ExecutionStatus.COMPLETED for run in held):
        return []
    runs = await execution_db().get_graph_executions(
        graph_id=execution.graph_id,
        user_id=user_id,
        statuses=[ExecutionStatus.COMPLETED],
        limit=_RECENT_RUNS_LIMIT,
        expert_id=session.expert_id,
    )
    # Filtered here, not in the query, because an untagged run counts in every
    # organization. Runs the call doesn't reach can fill the ten, which leaves
    # the default and only makes the client look sooner.
    return [
        run
        for run in runs
        if in_external_reach(session, run.organization_id, run.team_id)
    ]


class Miss(BaseModel):
    """Why the call's identifiers found no workflow or run."""

    message: str
    # An id or slug that names nothing is an error, as an unknown id is in
    # every tool; a name search that matched nothing is an answer (None).
    # Required, so each miss names its own code.
    error: str | None


class AgentOutputInput(BaseModel):
    """Input parameters for the agent_output tool."""

    agent_name: str = ""
    library_agent_id: str = ""
    store_slug: str = ""
    execution_id: str = ""
    run_time: str = "latest"
    wait_if_running: int = Field(default=0, ge=0, le=MAX_TOOL_WAIT_SECONDS)
    show_execution_details: bool = False

    @field_validator(
        "agent_name",
        "library_agent_id",
        "store_slug",
        "execution_id",
        "run_time",
        mode="before",
    )
    @classmethod
    def strip_strings(cls, v: Any) -> Any:
        """Strip whitespace from string fields."""
        return v.strip() if isinstance(v, str) else v


def parse_time_expression(
    time_expr: str | None,
) -> tuple[datetime | None, datetime | None]:
    """
    Parse time expression into datetime range (start, end).

    Supports: "latest", "yesterday", "today", "last week", "last 7 days",
    "last month", "last 30 days", ISO date "YYYY-MM-DD", ISO datetime.
    """
    if not time_expr or time_expr.lower() == "latest":
        return None, None

    now = datetime.now(timezone.utc)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    expr = time_expr.lower().strip()

    # Relative time expressions lookup
    relative_times: dict[str, tuple[datetime, datetime]] = {
        "yesterday": (today_start - timedelta(days=1), today_start),
        "today": (today_start, now),
        "last week": (now - timedelta(days=7), now),
        "last 7 days": (now - timedelta(days=7), now),
        "last month": (now - timedelta(days=30), now),
        "last 30 days": (now - timedelta(days=30), now),
    }
    if expr in relative_times:
        return relative_times[expr]

    # Try ISO date format (YYYY-MM-DD)
    date_match = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", expr)
    if date_match:
        try:
            year, month, day = map(int, date_match.groups())
            start = datetime(year, month, day, 0, 0, 0, tzinfo=timezone.utc)
            return start, start + timedelta(days=1)
        except ValueError:
            # Invalid date components (e.g., month=13, day=32)
            pass

    # Try ISO datetime
    try:
        parsed = datetime.fromisoformat(expr.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed - timedelta(hours=1), parsed + timedelta(hours=1)
    except ValueError:
        return None, None


def _run_visible(
    execution: GraphExecutionMeta,
    expert_id: str | None,
    tenant: str | None = None,
    started_in: str | None = None,
) -> bool:
    """Personal AutoPilot sees every run; an expert only runs it started, and with
    *started_in* only those it started in that chat.

    An External API call sees only runs in its organization.
    """
    return (
        (expert_id is None or execution.expert_id == expert_id)
        and in_tenant(execution.organization_id, tenant)
        and (started_in is None or execution.trigger_ref == started_in)
    )


def _only_its_own(session: ChatSession) -> str | None:
    """The chat, if it reads only the runs started in it: a run of a team expert's
    routine, whose result the team reads. Whoever is responsible for the routine may
    have started others with the expert, which are theirs alone."""
    return session.session_id if is_unwatched_run(session) else None


def _in_exact_scope(
    row: LibraryAgent | GraphExecutionMeta,
    organization_id: str | None,
    team_id: str | None,
) -> bool:
    """Whether a workflow or run belongs to exactly the chat's org and team."""
    return (row.organization_id, row.team_id) == (organization_id, team_id)


def run_in_chat_scope(execution: GraphExecutionMeta, session: ChatSession) -> bool:
    """Whether the chat may act on a run it read by id: an expert's chat only on
    runs that expert started, an External API call only in its organization,
    and every chat only in exactly its own org and team. share_run and
    unshare_run hold a run to this rule too."""
    return _run_visible(
        execution, session.expert_id, external_tenant(session), _only_its_own(session)
    ) and _in_exact_scope(execution, session.organization_id, session.team_id)


class AgentOutputTool(BaseTool):
    """Tool for retrieving execution outputs from user's library agents."""

    digest_large_output = True

    @property
    def name(self) -> str:
        return "view_agent_output"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.READ_RUN]

    @property
    def external_parameters(self) -> dict[str, Any]:
        # An external caller polls instead: each wait holds the request and an
        # event-bus connection open for as long as the run takes.
        return parameters_without(self.parameters, "wait_if_running")

    @property
    def description(self) -> str:
        return (
            "Retrieve execution outputs from a library agent. "
            "Identify by agent_name, library_agent_id, or store_slug. "
            "Filter by execution_id or run_time. "
            "Optionally wait for running executions."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "agent_name": {
                    "type": "string",
                    "description": "Agent name (fuzzy match).",
                },
                "library_agent_id": {
                    "type": "string",
                    "description": "Library agent ID.",
                },
                "store_slug": {
                    "type": "string",
                    "description": "Marketplace 'username/agent-name'.",
                },
                "execution_id": {
                    "type": "string",
                    "description": "Specific execution ID.",
                },
                "run_time": {
                    "type": "string",
                    "description": "Time filter: 'latest', 'today', 'yesterday', 'last week', 'last 7 days', 'last month', 'last 30 days', 'YYYY-MM-DD', or ISO datetime.",
                },
                "wait_if_running": {
                    "type": "integer",
                    "description": (
                        "Max seconds to wait if still running "
                        f"(0-{MAX_TOOL_WAIT_SECONDS}). "
                        "Returns current state on timeout."
                    ),
                    "minimum": 0,
                    "maximum": MAX_TOOL_WAIT_SECONDS,
                },
                "show_execution_details": {
                    "type": "boolean",
                    "description": "If true, include full node-by-node execution trace (inputs, outputs, status, timing for each node). Useful for debugging agent wiring. Default: false.",
                },
            },
            "required": [],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "view"

    async def _resolve_agent(
        self,
        user_id: str,
        agent_name: str | None,
        library_agent_id: str | None,
        store_slug: str | None,
        organization_id: str | None = None,
        team_id: str | None = None,
        tenant: str | None = None,
        external_caller: bool = False,
    ) -> tuple[LibraryAgent | None, Miss | None]:
        """
        Resolve agent from provided identifiers.
        Returns (library_agent, why none was found).

        Agents outside the exact ``organization_id`` / ``team_id`` scope or
        outside ``tenant`` count as not found.
        """
        lib_db = library_db()

        # Priority 1: Exact library agent ID
        if library_agent_id:
            # Only a miss is a miss: a read that fails for another reason goes
            # to the tool's failure handling, not out as agent_not_found.
            try:
                agent = await lib_db.get_library_agent(
                    library_agent_id,
                    user_id,
                    organization_id=organization_id,
                    team_id_restriction=team_id,
                )
            except NotFoundError:
                agent = None
            if (
                agent is None
                or not in_tenant(agent.organization_id, tenant)
                or not _in_exact_scope(agent, organization_id, team_id)
            ):
                return None, Miss(
                    message=f"Library workflow '{library_agent_id}' not found",
                    error="agent_not_found",
                )
            return agent, None

        # Priority 2: Store slug (username/agent-name)
        if store_slug and "/" in store_slug:
            username, agent_slug = store_slug.split("/", 1)
            try:
                graph, _ = await fetch_graph_from_store_slug(username, agent_slug)
            except NotFoundError:
                # The listing names a version that is no longer available.
                graph = None
            if not graph:
                return None, Miss(
                    message=f"Workflow '{store_slug}' not found in marketplace",
                    error="agent_not_found",
                )

            # Find in user's library by graph_id
            agent = await lib_db.get_library_agent_by_graph_id(
                user_id,
                graph.id,
                organization_id=organization_id,
                team_id_restriction=team_id,
                exact_scope=True,
            )
            if (
                not agent
                or not in_tenant(agent.organization_id, tenant)
                or not _in_exact_scope(agent, organization_id, team_id)
            ):
                return None, Miss(
                    message=f"Workflow '{store_slug}' is not in your library. "
                    "Add it first to see outputs.",
                    error="agent_not_found",
                )
            return agent, None

        # Priority 3: Fuzzy name search in library
        if agent_name:
            try:
                response = await lib_db.list_library_agents(
                    user_id=user_id,
                    search_term=agent_name,
                    page_size=5,
                    organization_id=organization_id,
                    team_id_restriction=team_id,
                )
                agents = [
                    agent
                    for agent in response.agents
                    if in_tenant(agent.organization_id, tenant)
                    and _in_exact_scope(agent, organization_id, team_id)
                ]
                if not agents:
                    return None, Miss(
                        message=f"No workflows matching '{agent_name}' found "
                        "in your library",
                        error=None,
                    )

                # Return best match (first result from search)
                return agents[0], None
            except Exception as e:
                logger.error(f"Error searching library agents: {e}")
                # AutoPilot's model reads the text to recover; an External
                # API client gets none, as `error_detail` gives it none.
                detail = "an internal error" if external_caller else str(e)
                return None, Miss(
                    message=f"Error searching for workflow: {detail}",
                    error="agent_search_failed",
                )

        return None, Miss(
            message="Please specify a workflow name, library_agent_id, or store_slug",
            error="missing_identifier",
        )

    async def _get_execution(
        self,
        user_id: str,
        graph_id: str,
        execution_id: str | None,
        time_start: datetime | None,
        time_end: datetime | None,
        include_running: bool = False,
        include_node_executions: bool = False,
        organization_id: str | None = None,
        team_id: str | None = None,
        expert_id: str | None = None,
        tenant: str | None = None,
        started_in: str | None = None,
    ) -> tuple[
        GraphExecution | GraphExecutionWithNodes | None,
        list[GraphExecutionMeta],
        Miss | None,
    ]:
        """
        Fetch execution(s) based on filters.
        Returns (single_execution, available_executions_meta, miss).

        Args:
            include_running: If True, also look for running/queued executions (for waiting)
            include_node_executions: If True, include node-by-node execution details
            expert_id: Only runs this expert started; None sees every run.
            tenant: Only runs in this organization; None sees every run.
            started_in: Only runs started in this chat; None sees every run.
        """
        exec_db = execution_db()

        # If specific execution_id provided, fetch it directly
        if execution_id:
            execution = await exec_db.get_graph_execution(
                user_id=user_id,
                execution_id=execution_id,
                include_node_executions=include_node_executions,
                organization_id=organization_id,
                team_id_restriction=team_id,
            )
            if (
                not execution
                or not _run_visible(execution, expert_id, tenant, started_in)
                or not _in_exact_scope(execution, organization_id, team_id)
            ):
                return (
                    None,
                    [],
                    Miss(
                        message=f"Execution '{execution_id}' not found",
                        error="execution_not_found",
                    ),
                )
            return execution, [], None

        # Determine which statuses to query
        statuses = [ExecutionStatus.COMPLETED]
        if include_running:
            statuses.extend(
                [
                    ExecutionStatus.RUNNING,
                    ExecutionStatus.QUEUED,
                    ExecutionStatus.INCOMPLETE,
                    ExecutionStatus.REVIEW,
                    ExecutionStatus.FAILED,
                    ExecutionStatus.TERMINATED,
                ]
            )

        # Get executions with time filters
        executions = await exec_db.get_graph_executions(
            graph_id=graph_id,
            user_id=user_id,
            statuses=statuses,
            created_time_gte=time_start,
            created_time_lte=time_end,
            limit=_RECENT_RUNS_LIMIT,
            organization_id=organization_id,
            team_id=team_id,
            expert_id=expert_id,
            trigger_ref=started_in,
        )
        executions = [
            execution
            for execution in executions
            if _run_visible(execution, expert_id, tenant, started_in)
            and _in_exact_scope(execution, organization_id, team_id)
        ]

        if not executions:
            return None, [], None  # No error, just no executions

        # If only one execution, fetch full details
        if len(executions) == 1:
            full_execution = await exec_db.get_graph_execution(
                user_id=user_id,
                execution_id=executions[0].id,
                include_node_executions=include_node_executions,
                organization_id=organization_id,
                team_id_restriction=team_id,
            )
            return full_execution, [], None

        # Multiple executions - return latest with full details, plus list of available
        full_execution = await exec_db.get_graph_execution(
            user_id=user_id,
            execution_id=executions[0].id,
            include_node_executions=include_node_executions,
            organization_id=organization_id,
            team_id_restriction=team_id,
        )
        return full_execution, executions, None

    def _build_response(
        self,
        agent: LibraryAgent,
        execution: GraphExecution | GraphExecutionWithNodes | None,
        available_executions: list[GraphExecutionMeta],
        session_id: str | None,
        card_chat: str | None = None,
        *,
        include_run_error: bool = False,
        external_caller: bool = False,
        finished_runs: list[GraphExecutionMeta] | None = None,
    ) -> AgentOutputResponse:
        """Build the response based on execution data. ``card_chat``: the chat
        whose approval card a parked run waits on. An external caller can't
        wait in the call, so a run still going tells it when to look again,
        timed by the runs listed and ``finished_runs``."""
        library_agent_link = library_agent_path(
            agent.id,
            agent.organization_id,
            agent.team_id,
        )

        if not execution:
            return AgentOutputResponse(
                message=f"No completed executions found for workflow '{agent.name}'",
                session_id=session_id,
                agent_name=agent.name,
                agent_id=agent.graph_id,
                library_agent_id=agent.id,
                library_agent_link=library_agent_link,
                total_executions=0,
            ).from_outside()

        node_executions_data = None
        node_failures: list[NodeFailureSummary] = []
        if isinstance(execution, GraphExecutionWithNodes):
            node_failures = summarize_node_failures(execution.node_executions)
            node_executions_data = [
                {
                    "node_id": ne.node_id,
                    "block_id": ne.block_id,
                    "status": ne.status.value,
                    "input_data": ne.input_data,
                    "output_data": dict(ne.output_data),
                    "start_time": ne.start_time.isoformat() if ne.start_time else None,
                    "end_time": ne.end_time.isoformat() if ne.end_time else None,
                }
                for ne in execution.node_executions
            ]

        run_error = None
        if (
            include_run_error
            and execution.status == ExecutionStatus.FAILED
            and execution.stats
            and execution.stats.error
        ):
            run_error = execution.stats.error[:_RUN_ERROR_MAX_CHARS]

        execution_info = ExecutionOutputInfo(
            execution_id=execution.id,
            status=execution.status.value,
            started_at=execution.started_at,
            ended_at=execution.ended_at,
            outputs=dict(execution.outputs),
            inputs_summary=execution.inputs if execution.inputs else None,
            node_executions=node_executions_data,
            nodes_failed=node_failures or None,
            run_error=run_error,
        )

        available_list = None
        if len(available_executions) > 1:
            available_list = [
                {
                    "id": e.id,
                    "status": e.status.value,
                    "started_at": e.started_at.isoformat() if e.started_at else None,
                }
                for e in available_executions[:5]
            ]

        # Build appropriate message based on execution status
        check_after_seconds: int | None = None
        if execution.status == ExecutionStatus.COMPLETED:
            message = f"Found execution outputs for workflow '{agent.name}'"
            health_warning = build_run_health_warning(
                execution.outputs,
                node_failures,
                failed_node_count=(
                    execution.stats.node_error_count if execution.stats else 0
                ),
            )
            if health_warning:
                if not isinstance(execution, GraphExecutionWithNodes):
                    health_warning += (
                        " Re-call with show_execution_details=true to see the "
                        "per-node trace."
                    )
                message += f". {health_warning}"
        elif execution.status == ExecutionStatus.FAILED:
            message = f"Execution for workflow '{agent.name}' failed"
        elif execution.status == ExecutionStatus.TERMINATED:
            message = f"Execution for workflow '{agent.name}' was terminated"
        elif execution.status == ExecutionStatus.REVIEW:
            message = (
                f"Execution for workflow '{agent.name}' "
                f"{awaiting_whom(card_chat, session_id)}. "
                "The user needs to approve it before it can continue."
            )
        elif execution.status in _STILL_GOING:
            # Only an MCP client gets a time: Otto is told to wait instead.
            if external_caller:
                check_after_seconds = check_back_seconds(
                    execution, [*available_executions, *(finished_runs or [])]
                )
                then = (
                    f"Call this tool again with execution_id '{execution.id}' "
                    f"in about {check_after_seconds} seconds."
                )
            else:
                then = "Use wait_if_running to wait for completion."
            message = (
                f"Execution for workflow '{agent.name}' is still "
                f"{execution.status.value}. Results may be incomplete. {then}"
            )
        else:
            message = f"Found execution for workflow '{agent.name}' (status: {execution.status.value})"

        if len(available_executions) > 1:
            message += (
                f" Showing latest of {len(available_executions)} matching executions."
            )

        return AgentOutputResponse(
            message=message,
            session_id=session_id,
            agent_name=agent.name,
            agent_id=agent.graph_id,
            library_agent_id=agent.id,
            library_agent_link=library_agent_link,
            execution=execution_info,
            available_executions=available_list,
            total_executions=len(available_executions) if available_executions else 1,
            check_after_seconds=check_after_seconds,
        ).from_outside(execution_info)

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        **kwargs,
    ) -> ToolResponseBase:
        """Execute the agent_output tool.

        Note: This tool accepts **kwargs and delegates to AgentOutputInput
        for validation because the parameter set has cross-field validators
        defined in the Pydantic model.
        """
        session_id = session.session_id
        tenant = external_tenant(session)

        # Parse and validate input
        try:
            input_data = AgentOutputInput(**kwargs)
        except Exception as e:
            logger.error(f"Invalid input: {e}")
            return ErrorResponse(
                message="Invalid input parameters",
                error=str(e),
                session_id=session_id,
            ).from_outside()

        # Ensure user_id is present (should be guaranteed by requires_auth)
        if not user_id:
            return ErrorResponse(
                message="User authentication required",
                session_id=session_id,
            ).from_outside()

        # Check if at least one identifier is provided
        if not any(
            [
                input_data.agent_name,
                input_data.library_agent_id,
                input_data.store_slug,
                input_data.execution_id,
            ]
        ):
            return ErrorResponse(
                message=(
                    "Please specify at least one of: agent_name, "
                    "library_agent_id, store_slug, or execution_id"
                ),
                error="missing_identifier",
                session_id=session_id,
            ).from_outside()

        # If only execution_id provided, we need to find the agent differently
        if (
            input_data.execution_id
            and not input_data.agent_name
            and not input_data.library_agent_id
            and not input_data.store_slug
        ):
            # Fetch execution directly to get graph_id
            # The exact-scope check below holds it to the chat's org and team.
            execution = await execution_db().get_graph_execution(
                user_id=user_id,
                execution_id=input_data.execution_id,
                include_node_executions=input_data.show_execution_details,
                organization_id=session.organization_id,
                team_id_restriction=session.team_id,
            )
            if not execution or not run_in_chat_scope(execution, session):
                return ErrorResponse(
                    message=f"Execution '{input_data.execution_id}' not found",
                    error="execution_not_found",
                    session_id=session_id,
                ).from_outside()

            # Find library agent by graph_id
            agent = await library_db().get_library_agent_by_graph_id(
                user_id,
                execution.graph_id,
                execution.graph_version,
                organization_id=session.organization_id,
                team_id_restriction=session.team_id,
                exact_scope=True,
            )
            if (
                not agent
                or not in_tenant(agent.organization_id, tenant)
                or not _in_exact_scope(agent, session.organization_id, session.team_id)
            ):
                return ErrorResponse(
                    message=(
                        f"Execution found but workflow not in your library. "
                        f"Workflow ID: {execution.graph_id}. Add the workflow to "
                        "your library to see more details."
                    ),
                    error="agent_not_found",
                    session_id=session_id,
                ).from_outside()

            return self._build_response(
                agent,
                execution,
                [],
                session_id,
                await _card_chat(user_id, execution),
                include_run_error=(
                    input_data.show_execution_details and not session.external_caller
                ),
                external_caller=session.external_caller,
                finished_runs=await _finished_runs(execution, [], user_id, session),
            )

        # Resolve agent from identifiers
        agent, miss = await self._resolve_agent(
            user_id=user_id,
            agent_name=input_data.agent_name or None,
            library_agent_id=input_data.library_agent_id or None,
            store_slug=input_data.store_slug or None,
            organization_id=session.organization_id,
            team_id=session.team_id,
            tenant=tenant,
            external_caller=session.external_caller,
        )

        if agent is None:
            assert miss is not None  # _resolve_agent says why for every miss
            if miss.error is not None:
                return ErrorResponse(
                    message=miss.message, error=miss.error, session_id=session_id
                )
            return NoResultsResponse(
                message=miss.message,
                session_id=session_id,
                suggestions=[
                    "Check the workflow name or ID",
                    "Make sure the workflow is in your library",
                ],
            )

        # Parse time expression
        time_start, time_end = parse_time_expression(input_data.run_time)

        # Check if we should wait for running executions
        wait_timeout = input_data.wait_if_running

        # Fetch execution(s) - include running if we're going to wait
        execution, available_executions, exec_miss = await self._get_execution(
            expert_id=session.expert_id,
            tenant=tenant,
            started_in=_only_its_own(session),
            user_id=user_id,
            graph_id=agent.graph_id,
            execution_id=input_data.execution_id or None,
            time_start=time_start,
            time_end=time_end,
            include_running=wait_timeout > 0,
            include_node_executions=input_data.show_execution_details,
            organization_id=session.organization_id,
            team_id=session.team_id,
        )

        if exec_miss:
            return ErrorResponse(
                message=exec_miss.message,
                error=exec_miss.error,
                session_id=session_id,
            )

        # If we have an execution that's still running and we should wait
        if execution and wait_timeout > 0 and execution.status not in TERMINAL_STATUSES:
            logger.info(
                f"Execution {execution.id} is {execution.status}, "
                f"waiting up to {wait_timeout}s for completion"
            )
            execution = await wait_for_execution(
                user_id=user_id,
                graph_id=agent.graph_id,
                execution_id=execution.id,
                timeout_seconds=wait_timeout,
                organization_id=session.organization_id,
                team_id=session.team_id,
            )

        return self._build_response(
            agent,
            execution,
            available_executions,
            session_id,
            await _card_chat(user_id, execution),
            include_run_error=(
                input_data.show_execution_details and not session.external_caller
            ),
            external_caller=session.external_caller,
            finished_runs=await _finished_runs(
                execution, available_executions, user_id, session
            ),
        )


async def _card_chat(
    user_id: str, execution: GraphExecution | GraphExecutionWithNodes | None
) -> str | None:
    if execution is None or execution.status != ExecutionStatus.REVIEW:
        return None
    return await card_chat_for_run(user_id, execution.id)
