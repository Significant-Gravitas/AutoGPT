import asyncio
import logging
import queue
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from enum import Enum, StrEnum
from typing import (
    Annotated,
    Any,
    AsyncGenerator,
    Generic,
    Literal,
    LiteralString,
    Mapping,
    Optional,
    TypeVar,
    cast,
    overload,
)

from prisma import Json
from prisma.enums import AgentExecutionStatus, SharedVia
from prisma.errors import ForeignKeyViolationError, UniqueViolationError
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    AgentNode,
    AgentNodeExecution,
    AgentNodeExecutionInputOutput,
    AgentNodeExecutionKeyValueData,
    AgentPreset,
    Expert,
    LibraryAgent,
    SharedExecutionFile,
    UserWorkspace,
    UserWorkspaceFile,
)
from prisma.types import (
    AgentGraphExecutionOrderByInput,
    AgentGraphExecutionUpdateManyMutationInput,
    AgentGraphExecutionWhereInput,
    AgentNodeExecutionCreateInput,
    AgentNodeExecutionInputOutputCreateInput,
    AgentNodeExecutionKeyValueDataCreateInput,
    AgentNodeExecutionUpdateInput,
    AgentNodeExecutionWhereInput,
    AgentNodeExecutionWhereUniqueInput,
)
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError
from pydantic.fields import Field

from backend.blocks import get_block, get_io_block_ids, get_webhook_block_ids
from backend.blocks._base import BlockType
from backend.data.alerts import resolve_alert_conditions_for_source_execution
from backend.data.expert_access import owner_access_where, team_expert_at_work_where
from backend.data.expert_run_output import reconstruct_run_outputs
from backend.data.expert_spend import SpendReceipt
from backend.data.keyed_writes import created_once, inserted_once
from backend.data.personal_scope import personal_org_ids
from backend.data.run_visibility import run_access_filters
from backend.data.sharing.execution_shares import (
    live_execution_share,
    soft_delete_and_unshare_execution,
)
from backend.data.tenancy import (
    agent_graph_attachment_barrier,
    agent_graph_attachment_mutation_barrier,
    get_user_team_ids,
    has_live_resource_access,
    live_resource_access_barrier,
    tenancy_for_new_row,
    visibility_filter,
)
from backend.data.workspace import WorkspaceFile as WorkspaceFileModel
from backend.notifications.scoring import score_completed_run
from backend.util import type as type_utils
from backend.util.exceptions import (
    DatabaseError,
    ExecutionFailureReason,
    InvalidInputError,
    NotAuthorizedError,
    NotFoundError,
    get_execution_failure_reason,
)
from backend.util.json import SafeJson, loads, sanitize_json
from backend.util.models import Pagination
from backend.util.retry import func_retry
from backend.util.settings import Config
from backend.util.truncate import truncate

from .block import BlockInput, CompletedBlockOutput
from .db import BaseDbModel, get_database_schema, query_raw_with_schema, transaction
from .event_bus import AsyncRedisEventBus, RedisEventBus
from .includes import (
    EXECUTION_RESULT_INCLUDE,
    EXECUTION_RESULT_INCLUDE_WITHOUT_NODE,
    EXECUTION_RESULT_ORDER,
    GRAPH_EXECUTION_INCLUDE_WITH_NODES,
    MAX_NODE_INPUT_OUTPUT_FETCH,
    graph_execution_include,
)
from .model import (
    CredentialsMetaInput,
    GraphExecutionStats,
    GraphInput,
    NodeExecutionStats,
)
from .sharing.workspace_refs import extract_workspace_file_ids

T = TypeVar("T")

logger = logging.getLogger(__name__)
config = Config()


class ExecutionContext(BaseModel):
    """
    Unified context that carries execution-level data throughout the entire execution flow.
    This includes information needed by blocks, sub-graphs, and execution management.
    """

    model_config = {"extra": "ignore"}

    # Execution identity
    user_id: Optional[str] = None
    graph_id: Optional[str] = None
    graph_exec_id: Optional[str] = None
    graph_version: Optional[int] = None
    node_id: Optional[str] = None
    node_exec_id: Optional[str] = None

    # Safety settings
    human_in_the_loop_safe_mode: bool = True
    dry_run: bool = False  # When True, blocks are LLM-simulated, no real execution

    # User settings
    # As stored on the profile, "not-set" included, so a block with a time zone
    # of its own can tell that from UTC. Whoever reads it handles both.
    user_timezone: str = "UTC"

    # Execution hierarchy
    root_execution_id: Optional[str] = None
    parent_execution_id: Optional[str] = None
    # The workflows of the runs this run is nested in, outermost first; empty
    # for a top-level run.
    ancestor_graph_ids: list[str] = Field(default_factory=list)

    # File workspace (UserWorkspace — NOT the Team concept)
    workspace_id: Optional[str] = None
    session_id: Optional[str] = None

    # Org/team tenancy context
    organization_id: Optional[str] = None
    team_id: Optional[str] = None
    # Set when the run is queued, never after: its charges go to its user's own
    # wallet, as its org was their personal org. False bills organization_id.
    bills_own_wallet: bool = False

    # Expert attribution: carried at runtime so billing can meter per-expert
    # spend and the executor can post run results into the expert's thread.
    expert_id: Optional[str] = None
    # The chat whose files a team's expert may open and add to in the run. It
    # opens no others: they are the files of the person the run is for.
    files_session_id: Optional[str] = None
    # Which of its connections the run may use, where a run of a team expert's
    # routine started it. None for all it was given.
    only_connections: Optional[list[str]] = None


# -------------------------- Models -------------------------- #


class BlockErrorStats(BaseModel):
    """Typed data structure for block error statistics."""

    block_id: str
    total_executions: int
    failed_executions: int

    @property
    def error_rate(self) -> float:
        """Calculate error rate as a percentage."""
        if self.total_executions == 0:
            return 0.0
        return (self.failed_executions / self.total_executions) * 100


ExecutionStatus = AgentExecutionStatus


class ExecutionTrigger(StrEnum):
    """How a graph execution was started. Persisted on the execution row.

    ``manual``   a person clicked run (UI surface in triggerRef) or ran a preset
    ``api``      external API key (key id in triggerRef)
    ``schedule`` a cron/one-shot schedule fired (schedule id in triggerRef)
    ``webhook``  an integration webhook fired (webhook id in triggerRef)
    ``copilot``  the copilot run_agent tool (chat session id in triggerRef)
    ``subgraph`` nested run started by an AgentExecutorBlock (parent exec id)
    ``admin``    reserved for future admin-initiated executions
    """

    MANUAL = "manual"
    API = "api"
    SCHEDULE = "schedule"
    WEBHOOK = "webhook"
    COPILOT = "copilot"
    SUBGRAPH = "subgraph"
    ADMIN = "admin"


NodeInputMask = Mapping[str, JsonValue]
NodesInputMasks = Mapping[str, NodeInputMask]

# dest: source
VALID_STATUS_TRANSITIONS = {
    ExecutionStatus.QUEUED: [
        ExecutionStatus.INCOMPLETE,
        # A step's only: `_write_graph_execution_stats` leaves it out for a run.
        ExecutionStatus.TERMINATED,
        ExecutionStatus.REVIEW,  # For resuming after review
    ],
    ExecutionStatus.RUNNING: [
        ExecutionStatus.INCOMPLETE,
        ExecutionStatus.QUEUED,
        ExecutionStatus.TERMINATED,  # For resuming halted execution
        ExecutionStatus.REVIEW,  # For resuming after review
    ],
    ExecutionStatus.COMPLETED: [
        ExecutionStatus.RUNNING,
    ],
    ExecutionStatus.FAILED: [
        ExecutionStatus.INCOMPLETE,
        ExecutionStatus.QUEUED,
        ExecutionStatus.RUNNING,
        ExecutionStatus.REVIEW,
    ],
    ExecutionStatus.TERMINATED: [
        ExecutionStatus.INCOMPLETE,
        ExecutionStatus.QUEUED,
        ExecutionStatus.RUNNING,
        ExecutionStatus.REVIEW,
    ],
    ExecutionStatus.REVIEW: [
        ExecutionStatus.RUNNING,
        ExecutionStatus.INCOMPLETE,  # Parked for spend approval, never published
    ],
}


class GraphExecutionMeta(BaseDbModel):
    id: str  # type: ignore # Override base class to make this required
    user_id: str
    graph_id: str
    graph_version: int
    inputs: Optional[GraphInput]  # no default -> required in the OpenAPI spec
    credential_inputs: Optional[dict[str, CredentialsMetaInput]]
    nodes_input_masks: Optional[dict[str, BlockInput]]
    preset_id: Optional[str]
    status: ExecutionStatus
    started_at: Optional[datetime] = Field(
        None,
        description="When execution started running. Null if not yet started (QUEUED).",
    )
    ended_at: Optional[datetime] = Field(
        None,
        description="When execution finished. Null if not yet completed (QUEUED, RUNNING, INCOMPLETE, REVIEW).",
    )
    is_shared: bool = False
    share_token: Optional[str] = None
    is_dry_run: bool = False
    # Org/team tenancy. Surfaced from the DB row so the runtime
    # ExecutionContext (and billing) can recover org/team on resume/requeue
    # paths where the caller doesn't re-supply them.
    organization_id: Optional[str] = None
    team_id: Optional[str] = None
    parent_execution_id: Optional[str] = None

    # Expert attribution, surfaced from the DB row for the same
    # resume/requeue recovery reason as org/team above.
    expert_id: Optional[str] = None

    # How the run was started (ExecutionTrigger value) and by what. Null on
    # rows created before the columns existed.
    trigger_source: Optional[str] = None
    trigger_ref: Optional[str] = None
    # What started this run, when it was not a person: the scheduler job or
    # the webhook that fired. Soft references; either may be gone by now.
    schedule_id: Optional[str] = None
    webhook_id: Optional[str] = None

    class Stats(BaseModel):
        model_config = ConfigDict(
            extra="allow",
            arbitrary_types_allowed=True,
        )

        cost: int = Field(
            default=0,
            description="Execution cost (cents)",
        )
        duration: float = Field(
            default=0,
            description="Seconds from start to end of run",
        )
        duration_cpu_only: float = Field(
            default=0,
            description="CPU sec of duration",
        )
        node_exec_time: float = Field(
            default=0,
            description="Seconds of total node runtime",
        )
        node_exec_time_cpu_only: float = Field(
            default=0,
            description="CPU sec of node_exec_time",
        )
        node_exec_count: int = Field(
            default=0,
            description="Number of node executions",
        )
        node_error_count: int = Field(
            default=0,
            description="Number of node errors",
        )
        error: str | None = Field(
            default=None,
            description="Error message if any",
        )
        failure_reason: ExecutionFailureReason | None = Field(
            default=None,
            description="Structured reason for a terminal execution failure",
        )
        activity_status: str | None = Field(
            default=None,
            description="AI-generated summary of what the agent did",
        )
        correctness_score: float | None = Field(
            default=None,
            description="AI-generated score (0.0-1.0) indicating how well the execution achieved its intended purpose",
        )

        def to_db(self) -> GraphExecutionStats:
            return GraphExecutionStats(
                cost=self.cost,
                walltime=self.duration,
                cputime=self.duration_cpu_only,
                nodes_walltime=self.node_exec_time,
                nodes_cputime=self.node_exec_time_cpu_only,
                node_count=self.node_exec_count,
                node_error_count=self.node_error_count,
                error=self.error,
                failure_reason=self.failure_reason,
                activity_status=self.activity_status,
                correctness_score=self.correctness_score,
            )

        def without_activity_features(self) -> "GraphExecutionMeta.Stats":
            """Return a copy of stats with activity features (activity_status, correctness_score) set to None."""
            return self.model_copy(
                update={"activity_status": None, "correctness_score": None}
            )

    stats: Stats | None

    def stats_to_write(self) -> GraphExecutionStats:
        """The run's stats for a write that replaces them. `Stats` alone doesn't know
        that it was a dry run, which only this keeps."""
        stats = self.stats.to_db() if self.stats else GraphExecutionStats()
        stats.is_dry_run = self.is_dry_run
        return stats

    @staticmethod
    def from_db(_graph_exec: AgentGraphExecution):
        start_time = _graph_exec.startedAt
        end_time = _graph_exec.endedAt
        execution_status = ExecutionStatus(_graph_exec.executionStatus)

        try:
            stats = GraphExecutionStats.model_validate(_graph_exec.stats)
        except ValueError as e:
            if _graph_exec.stats is not None:
                logger.warning(
                    "Failed to parse invalid graph execution stats "
                    f"{_graph_exec.stats}: {e}"
                )
            stats = None

        failure_reason = stats.failure_reason if stats else None
        if (
            stats
            and failure_reason is None
            and execution_status == ExecutionStatus.FAILED
        ):
            # Historical error text may include provider-controlled content, so
            # this compatibility path accepts only the anchored full-message forms.
            failure_reason = get_execution_failure_reason(
                stats.error,
                allow_legacy_text=True,
            )

        return GraphExecutionMeta(
            id=_graph_exec.id,
            user_id=_graph_exec.userId,
            graph_id=_graph_exec.agentGraphId,
            graph_version=_graph_exec.agentGraphVersion,
            inputs=cast(GraphInput | None, _graph_exec.inputs),
            credential_inputs=(
                {
                    name: CredentialsMetaInput.model_validate(cmi)
                    for name, cmi in cast(dict, _graph_exec.credentialInputs).items()
                }
                if _graph_exec.credentialInputs
                else None
            ),
            nodes_input_masks=cast(
                dict[str, BlockInput] | None, _graph_exec.nodesInputMasks
            ),
            preset_id=_graph_exec.agentPresetId,
            status=execution_status,
            started_at=start_time,
            ended_at=end_time,
            stats=(
                GraphExecutionMeta.Stats(
                    cost=stats.cost,
                    duration=stats.walltime,
                    duration_cpu_only=stats.cputime,
                    node_exec_time=stats.nodes_walltime,
                    node_exec_time_cpu_only=stats.nodes_cputime,
                    node_exec_count=stats.node_count,
                    node_error_count=stats.node_error_count,
                    error=(
                        str(stats.error)
                        if isinstance(stats.error, Exception)
                        else stats.error
                    ),
                    failure_reason=failure_reason,
                    activity_status=stats.activity_status,
                    correctness_score=stats.correctness_score,
                )
                if stats
                else None
            ),
            is_shared=_graph_exec.isShared,
            share_token=_graph_exec.shareToken,
            is_dry_run=stats.is_dry_run if stats else False,
            organization_id=_graph_exec.organizationId,
            team_id=_graph_exec.teamId,
            parent_execution_id=_graph_exec.parentGraphExecutionId,
            expert_id=_graph_exec.expertId,
            trigger_source=_graph_exec.triggerSource,
            trigger_ref=_graph_exec.triggerRef,
            schedule_id=_graph_exec.scheduleId,
            webhook_id=_graph_exec.webhookId,
        )


class GraphExecution(GraphExecutionMeta):
    inputs: GraphInput  # type: ignore - incompatible override is intentional
    outputs: CompletedBlockOutput

    @staticmethod
    def from_db(_graph_exec: AgentGraphExecution):
        if _graph_exec.NodeExecutions is None:
            raise ValueError("Node executions must be included in query")

        graph_exec = GraphExecutionMeta.from_db(_graph_exec)

        complete_node_executions = sorted(
            [
                NodeExecutionResult.from_db(ne, graph_execution=_graph_exec)
                for ne in _graph_exec.NodeExecutions
                if ne.executionStatus != ExecutionStatus.INCOMPLETE
            ],
            key=lambda ne: (ne.queue_time is None, ne.queue_time or ne.add_time),
        )

        inputs = {
            **(
                graph_exec.inputs
                or {
                    # fallback: extract inputs from Agent Input Blocks
                    exec.input_data["name"]: exec.input_data.get("value")
                    for exec in complete_node_executions
                    if (
                        (block := get_block(exec.block_id))
                        and block.block_type == BlockType.INPUT
                        and "name" in exec.input_data
                    )
                }
            ),
            **{
                # input from webhook-triggered block
                "payload": exec.input_data.get("payload")
                for exec in complete_node_executions
                if (
                    (block := get_block(exec.block_id))
                    and block.block_type
                    in [BlockType.WEBHOOK, BlockType.WEBHOOK_MANUAL]
                )
            },
        }

        outputs: CompletedBlockOutput = reconstruct_run_outputs(
            (exec.queue_time, exec.add_time, exec.input_data, exec.output_data)
            for exec in complete_node_executions
            if (block := get_block(exec.block_id))
            and block.block_type == BlockType.OUTPUT
        )

        return GraphExecution(
            **{
                field_name: getattr(graph_exec, field_name)
                for field_name in GraphExecutionMeta.model_fields
                if field_name != "inputs"
            },
            inputs=inputs,
            outputs=outputs,
        )


class GraphExecutionWithNodes(GraphExecution):
    node_executions: list["NodeExecutionResult"]

    @staticmethod
    def from_db(_graph_exec: AgentGraphExecution):
        if _graph_exec.NodeExecutions is None:
            raise ValueError("Node executions must be included in query")

        graph_exec_with_io = GraphExecution.from_db(_graph_exec)

        node_executions = sorted(
            [
                NodeExecutionResult.from_db(ne, graph_execution=_graph_exec)
                for ne in _graph_exec.NodeExecutions
            ],
            key=lambda ne: (ne.queue_time is None, ne.queue_time or ne.add_time),
        )

        return GraphExecutionWithNodes(
            **{
                field_name: getattr(graph_exec_with_io, field_name)
                for field_name in GraphExecution.model_fields
            },
            node_executions=node_executions,
        )

    def to_graph_execution_entry(
        self,
        execution_context: ExecutionContext,
        compiled_nodes_input_masks: Optional[NodesInputMasks] = None,
        nodes_to_skip: Optional[set[str]] = None,
    ):
        return GraphExecutionEntry(
            user_id=self.user_id,
            graph_id=self.graph_id,
            graph_version=self.graph_version or 0,
            graph_exec_id=self.id,
            nodes_input_masks=compiled_nodes_input_masks,
            nodes_to_skip=nodes_to_skip or set(),
            execution_context=execution_context,
        )


class NodeExecutionResult(BaseModel):
    user_id: str
    graph_id: str
    graph_version: int
    graph_exec_id: str
    node_exec_id: str
    node_id: str
    block_id: str
    status: ExecutionStatus
    input_data: BlockInput
    output_data: CompletedBlockOutput
    add_time: datetime
    queue_time: datetime | None
    start_time: datetime | None
    end_time: datetime | None

    @staticmethod
    def from_db(
        _node_exec: AgentNodeExecution,
        user_id: Optional[str] = None,
        graph_execution: AgentGraphExecution | None = None,
    ):
        """`graph_execution` is the parent run, for a node execution read
        without it (`NESTED_EXECUTION_RESULT_INCLUDE`)."""
        try:
            stats = NodeExecutionStats.model_validate(_node_exec.stats or {})
        except (ValueError, ValidationError):
            stats = NodeExecutionStats()

        if stats.cleared_inputs:
            input_data: BlockInput = defaultdict()
            for name, messages in stats.cleared_inputs.items():
                input_data[name] = messages[-1] if messages else ""
        elif _node_exec.executionData:
            input_data = type_utils.convert(_node_exec.executionData, BlockInput)
        else:
            input_data: BlockInput = defaultdict()
            inputs = _node_exec.Input or []
            if len(inputs) >= MAX_NODE_INPUT_OUTPUT_FETCH:
                logger.warning(
                    "NodeExecution %s Input rows hit MAX_NODE_INPUT_OUTPUT_FETCH "
                    "cap; result may be truncated",
                    _node_exec.id,
                )
            for data in inputs:
                input_data[data.name] = type_utils.convert(data.data, JsonValue)

        output_data: CompletedBlockOutput = defaultdict(list)

        if stats.cleared_outputs:
            for name, messages in stats.cleared_outputs.items():
                output_data[name].extend(messages)
        else:
            outputs = _node_exec.Output or []
            if len(outputs) >= MAX_NODE_INPUT_OUTPUT_FETCH:
                logger.warning(
                    "NodeExecution %s Output rows hit MAX_NODE_INPUT_OUTPUT_FETCH "
                    "cap; result may be truncated",
                    _node_exec.id,
                )
            for data in outputs:
                output_data[data.name].append(type_utils.convert(data.data, JsonValue))

        graph_execution = _node_exec.GraphExecution or graph_execution
        if graph_execution:
            user_id = graph_execution.userId
        elif not user_id:
            raise ValueError(
                "AgentGraphExecution must be included or user_id passed in"
            )

        return NodeExecutionResult(
            user_id=user_id,
            graph_id=graph_execution.agentGraphId if graph_execution else "",
            graph_version=graph_execution.agentGraphVersion if graph_execution else 0,
            graph_exec_id=_node_exec.agentGraphExecutionId,
            block_id=_node_exec.Node.agentBlockId if _node_exec.Node else "",
            node_exec_id=_node_exec.id,
            node_id=_node_exec.agentNodeId,
            status=_node_exec.executionStatus,
            input_data=input_data,
            output_data=output_data,
            add_time=_node_exec.addedTime,
            queue_time=_node_exec.queuedTime,
            start_time=_node_exec.startedTime,
            end_time=_node_exec.endedTime,
        )

    def to_node_execution_entry(
        self, execution_context: ExecutionContext
    ) -> "NodeExecutionEntry":
        return NodeExecutionEntry(
            user_id=self.user_id,
            graph_exec_id=self.graph_exec_id,
            graph_id=self.graph_id,
            graph_version=self.graph_version,
            node_exec_id=self.node_exec_id,
            node_id=self.node_id,
            block_id=self.block_id,
            inputs=self.input_data,
            execution_context=execution_context,
        )


# --------------------- Model functions --------------------- #


async def get_graph_executions(
    graph_exec_id: Optional[str] = None,
    execution_ids: Optional[list[str]] = None,
    graph_id: Optional[str] = None,
    graph_version: Optional[int] = None,
    user_id: Optional[str] = None,
    statuses: Optional[list[ExecutionStatus]] = None,
    created_time_gte: Optional[datetime] = None,
    created_time_lte: Optional[datetime] = None,
    started_time_gte: Optional[datetime] = None,
    started_time_lte: Optional[datetime] = None,
    limit: Optional[int] = None,
    team_id: Optional[str] = None,
    organization_id: Optional[str] = None,
    offset: Optional[int] = None,
    order_by: Literal["createdAt", "startedAt", "updatedAt"] = "createdAt",
    order_direction: Literal["asc", "desc"] = "desc",
    personal_only: bool = False,
    expert_id: Optional[str] = None,
    deleted: bool = False,
    trigger_ref: Optional[str] = None,
) -> list[GraphExecutionMeta]:
    """
    Get graph executions with optional filters and ordering.

    ⚠️ **Optional `user_id` check**: MUST USE check in user-facing endpoints.

    Args:
        graph_exec_id: Filter by single execution ID (mutually exclusive with execution_ids)
        execution_ids: Filter by list of execution IDs (mutually exclusive with graph_exec_id)
        order_by: Field to order by. Defaults to "createdAt"
        order_direction: Sort direction. Defaults to "desc"
        organization_id: Only executions stored in this org. An exact match,
            unlike in `get_graph_executions_paginated`, where it also lists the
            runs other members shared with the user's team or organization
        deleted: List the executions deleted from history instead of the
            visible ones
        trigger_ref: Only those started by it, such as a chat
    """
    where_filter: AgentGraphExecutionWhereInput = {
        "isDeleted": deleted,
    }
    if trigger_ref is not None:
        where_filter["triggerRef"] = trigger_ref
    if graph_exec_id:
        where_filter["id"] = graph_exec_id
    elif execution_ids:
        where_filter["id"] = {"in": execution_ids}

    # Scope by user_id and optionally team_id or organization_id. Don't
    # conflate them: they are separate columns in the schema, and a
    # team_id/user_id value is not a valid organizationId.
    if user_id:
        where_filter["userId"] = user_id
    if team_id:
        where_filter["teamId"] = team_id
    if organization_id is not None:
        where_filter["organizationId"] = organization_id
    if personal_only:
        if organization_id is not None or team_id is not None:
            raise ValueError("personal_only cannot be combined with org/team filters")
        if not user_id:
            raise ValueError("personal_only requires a user_id")
        where_filter["organizationId"] = {"in": await personal_org_ids(user_id)}
    if graph_id:
        where_filter["agentGraphId"] = graph_id
    if graph_version is not None:
        where_filter["agentGraphVersion"] = graph_version
    if expert_id:
        where_filter["expertId"] = expert_id
    if created_time_gte or created_time_lte:
        where_filter["createdAt"] = {
            "gte": created_time_gte or datetime.min.replace(tzinfo=timezone.utc),
            "lte": created_time_lte or datetime.max.replace(tzinfo=timezone.utc),
        }
    if started_time_gte or started_time_lte:
        where_filter["startedAt"] = {
            "gte": started_time_gte or datetime.min.replace(tzinfo=timezone.utc),
            "lte": started_time_lte or datetime.max.replace(tzinfo=timezone.utc),
        }
    if statuses:
        where_filter["OR"] = [{"executionStatus": status} for status in statuses]

    # Build properly typed order clause
    # Prisma wants specific typed dicts for each field, so we construct them explicitly
    order_clause: AgentGraphExecutionOrderByInput
    match order_by:
        case "startedAt":
            order_clause = {
                "startedAt": order_direction,
            }
        case "updatedAt":
            order_clause = {
                "updatedAt": order_direction,
            }
        case _:
            order_clause = {
                "createdAt": order_direction,
            }

    executions = await AgentGraphExecution.prisma().find_many(
        where=where_filter,
        order=order_clause,
        take=limit,
        skip=offset,
    )
    return [GraphExecutionMeta.from_db(execution) for execution in executions]


async def get_graph_execution_ids(
    user_id: str,
    statuses: list[ExecutionStatus],
    organization_id: Optional[str] = None,
    deleted: bool = False,
    team_id: Optional[str] = None,
) -> list[str]:
    """
    The IDs of a user's graph executions, newest first.

    Reads the `id` column alone, for a caller that needs nothing else from
    what may be many rows.

    Args:
        statuses: Only executions in one of these statuses
        organization_id: Only executions stored in this org (an exact match);
            every org's when not given
        deleted: List the executions deleted from history instead of the
            visible ones
        team_id: Only executions stored in this team (an exact match); every
            team's when not given
    """
    args: list[Any] = [user_id, deleted, [status.value for status in statuses]]
    scope_filters = ""
    for column, value in (("organizationId", organization_id), ("teamId", team_id)):
        if value is not None:
            args.append(value)
            scope_filters += f' AND "{column}" = ${len(args)}'
    rows = await query_raw_with_schema(
        f"""
        SELECT "id"
        FROM {{schema_prefix}}"AgentGraphExecution"
        WHERE "userId" = $1
          AND "isDeleted" = $2
          AND "executionStatus"::text = ANY($3::text[])
          {scope_filters}
        ORDER BY "createdAt" DESC
        """,
        *args,
    )
    return [row["id"] for row in rows]


async def get_graph_execution_status(
    user_id: str, execution_id: str
) -> ExecutionStatus | None:
    """A user's graph execution's status, reading that column alone; None
    when the user has no such execution in their history."""
    rows = await query_raw_with_schema(
        """
        SELECT "executionStatus"::text AS "status"
        FROM {schema_prefix}"AgentGraphExecution"
        WHERE "id" = $1 AND "userId" = $2 AND "isDeleted" = false
        """,
        execution_id,
        user_id,
    )
    return ExecutionStatus(rows[0]["status"]) if rows else None


async def get_graph_execution_owners(
    execution_ids: list[str],
) -> dict[str, "GraphExecutionOwner"]:
    """The owner and status of each listed graph execution still in its owner's
    history, by execution ID, reading those columns alone.

    ⚠️ No `user_id` check: for admin routes only.
    """
    rows = await query_raw_with_schema(
        """
        SELECT "id", "userId", "executionStatus"
        FROM {schema_prefix}"AgentGraphExecution"
        WHERE "id" = ANY($1::text[]) AND "isDeleted" = false
        """,
        execution_ids,
    )
    return {
        row["id"]: GraphExecutionOwner(
            user_id=row["userId"], status=row["executionStatus"]
        )
        for row in rows
    }


class GraphExecutionOwner(BaseModel):
    user_id: str
    status: ExecutionStatus


async def get_graph_executions_count(
    user_id: Optional[str] = None,
    graph_id: Optional[str] = None,
    statuses: Optional[list[ExecutionStatus]] = None,
    created_time_gte: Optional[datetime] = None,
    created_time_lte: Optional[datetime] = None,
    started_time_gte: Optional[datetime] = None,
    started_time_lte: Optional[datetime] = None,
    updated_time_gte: Optional[datetime] = None,
    updated_time_lte: Optional[datetime] = None,
    ended_time_gte: Optional[datetime] = None,
) -> int:
    """
    Get count of graph executions with optional filters.

    Args:
        user_id: Optional user ID to filter by
        graph_id: Optional graph ID to filter by
        statuses: Optional list of execution statuses to filter by
        created_time_gte: Optional minimum creation time
        created_time_lte: Optional maximum creation time
        started_time_gte: Optional minimum start time (when execution started running)
        started_time_lte: Optional maximum start time (when execution started running)
        updated_time_gte: Optional minimum update time
        updated_time_lte: Optional maximum update time
        ended_time_gte: Optional minimum end time (terminal status reached)

    Returns:
        Count of matching graph executions
    """
    where_filter: AgentGraphExecutionWhereInput = {
        "isDeleted": False,
    }

    if user_id:
        where_filter["userId"] = user_id

    if graph_id:
        where_filter["agentGraphId"] = graph_id

    if created_time_gte or created_time_lte:
        where_filter["createdAt"] = {
            "gte": created_time_gte or datetime.min.replace(tzinfo=timezone.utc),
            "lte": created_time_lte or datetime.max.replace(tzinfo=timezone.utc),
        }

    if started_time_gte or started_time_lte:
        where_filter["startedAt"] = {
            "gte": started_time_gte or datetime.min.replace(tzinfo=timezone.utc),
            "lte": started_time_lte or datetime.max.replace(tzinfo=timezone.utc),
        }

    if updated_time_gte or updated_time_lte:
        where_filter["updatedAt"] = {
            "gte": updated_time_gte or datetime.min.replace(tzinfo=timezone.utc),
            "lte": updated_time_lte or datetime.max.replace(tzinfo=timezone.utc),
        }

    if ended_time_gte:
        where_filter["endedAt"] = {"gte": ended_time_gte}

    if statuses:
        where_filter["OR"] = [{"executionStatus": status} for status in statuses]

    count = await AgentGraphExecution.prisma().count(where=where_filter)
    return count


async def get_schedules_run_since(
    user_id: str, since: list[tuple[str, datetime]]
) -> list[bool]:
    """For each (schedule, time) in *since*, whether a run of *user_id*'s
    started from that schedule after that time: a schedule working again
    since its skipped-runs alert was raised
    (``Scheduler.skipped_runs_alerts_current``). A run that fails the
    workflow's checks is skipped before its execution is created, so each one
    found passed them.

    One read for all of them: each schedule's latest run since the earliest
    time asked, grouped in the database, so only the schedule ids and their
    times come back. ``scheduleId`` has no index of its own; the read is
    bounded by ``(userId, isDeleted, createdAt)``, the owner's runs since that
    earliest time."""
    if not since:
        return []
    rows = await AgentGraphExecution.prisma().group_by(
        by=["scheduleId"],
        where={
            "userId": user_id,
            "isDeleted": False,
            "createdAt": {"gt": min(after for _, after in since)},
            "scheduleId": {"in": sorted({schedule_id for schedule_id, _ in since})},
        },
        max={"createdAt": True},
    )
    latest: dict[str, datetime] = {}
    for row in rows:
        schedule_id = row.get("scheduleId")
        created = (row.get("_max") or {}).get("createdAt")
        if schedule_id is not None and created is not None:
            # Grouped results come back as the engine sends them: times as
            # text. The column is UTC, so a time without an offset is too.
            parsed = datetime.fromisoformat(str(created))
            latest[schedule_id] = (
                parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
            )
    return [
        schedule_id in latest and latest[schedule_id] > after
        for schedule_id, after in since
    ]


class GraphExecutionsPaginated(BaseModel):
    """Response schema for paginated graph executions."""

    executions: list[GraphExecutionMeta]
    pagination: Pagination


def _execution_visibility_filters(
    user_id: str,
    organization_id: str,
    team_ids: list[str],
) -> list[AgentGraphExecutionWhereInput]:
    """The runs *user_id* may read in an organization (``run_access_filters``),
    of those placed where they can see (``visibility_filter``)."""
    placement = cast(
        AgentGraphExecutionWhereInput,
        visibility_filter(user_id, organization_id, team_ids),
    )
    return run_access_filters(user_id, placement)


async def get_graph_executions_paginated(
    user_id: str,
    graph_id: Optional[str] = None,
    page: int = 1,
    page_size: int = 25,
    statuses: Optional[list[ExecutionStatus]] = None,
    created_time_gte: Optional[datetime] = None,
    created_time_lte: Optional[datetime] = None,
    organization_id: Optional[str] = None,
    team_id_restriction: str | None = None,
) -> GraphExecutionsPaginated:
    """Get paginated graph executions for a specific graph.

    With ``organization_id`` (from a membership-verified RequestContext), the
    run rules apply (``_execution_visibility_filters``): the user's own runs,
    and runs shared with a team or the organization where they can see them.
    Nested in ``AND`` so it can't collide with the ``statuses`` OR-clause.
    """
    where_filter: AgentGraphExecutionWhereInput = {
        "isDeleted": False,
    }
    if organization_id is not None:
        if team_id_restriction is not None:
            where_filter["organizationId"] = organization_id
            where_filter["teamId"] = team_id_restriction
            where_filter["AND"] = _execution_visibility_filters(
                user_id, organization_id, [team_id_restriction]
            )
        else:
            team_ids = await get_user_team_ids(user_id, organization_id)
            where_filter["AND"] = _execution_visibility_filters(
                user_id, organization_id, team_ids
            )
    else:
        where_filter["userId"] = user_id

    if graph_id:
        where_filter["agentGraphId"] = graph_id
    if created_time_gte or created_time_lte:
        where_filter["createdAt"] = {
            "gte": created_time_gte or datetime.min.replace(tzinfo=timezone.utc),
            "lte": created_time_lte or datetime.max.replace(tzinfo=timezone.utc),
        }
    if statuses:
        where_filter["OR"] = [{"executionStatus": status} for status in statuses]

    offset = (page - 1) * page_size
    total_count, executions = await asyncio.gather(
        AgentGraphExecution.prisma().count(where=where_filter),
        AgentGraphExecution.prisma().find_many(
            where=where_filter,
            order={"createdAt": "desc"},
            take=page_size,
            skip=offset,
        ),
    )
    total_pages = (total_count + page_size - 1) // page_size

    return GraphExecutionsPaginated(
        executions=[GraphExecutionMeta.from_db(execution) for execution in executions],
        pagination=Pagination(
            total_items=total_count,
            total_pages=total_pages,
            current_page=page,
            page_size=page_size,
        ),
    )


async def get_graph_execution_meta(
    user_id: str,
    execution_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    include_deleted: bool = False,
) -> GraphExecutionMeta | None:
    where: AgentGraphExecutionWhereInput = {"id": execution_id}
    if not include_deleted:
        where["isDeleted"] = False
    if organization_id is not None:
        if team_id_restriction is not None:
            where["organizationId"] = organization_id
            where["teamId"] = team_id_restriction
            where["AND"] = _execution_visibility_filters(
                user_id, organization_id, [team_id_restriction]
            )
        else:
            team_ids = await get_user_team_ids(user_id, organization_id)
            where["AND"] = _execution_visibility_filters(
                user_id, organization_id, team_ids
            )
    else:
        where["userId"] = user_id
    execution = await AgentGraphExecution.prisma().find_first(where=where)
    return GraphExecutionMeta.from_db(execution) if execution else None


@overload
async def get_graph_execution(
    user_id: str,
    execution_id: str,
    include_node_executions: Literal[True],
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> GraphExecutionWithNodes | None: ...


@overload
async def get_graph_execution(
    user_id: str,
    execution_id: str,
    include_node_executions: Literal[False] = False,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> GraphExecution | None: ...


@overload
async def get_graph_execution(
    user_id: str,
    execution_id: str,
    include_node_executions: bool = False,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> GraphExecution | GraphExecutionWithNodes | None: ...


async def get_graph_execution(
    user_id: str,
    execution_id: str,
    include_node_executions: bool = False,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> GraphExecution | GraphExecutionWithNodes | None:
    where: AgentGraphExecutionWhereInput = {"id": execution_id, "isDeleted": False}
    if organization_id is not None:
        if team_id_restriction is not None:
            where["organizationId"] = organization_id
            where["teamId"] = team_id_restriction
            where["AND"] = _execution_visibility_filters(
                user_id, organization_id, [team_id_restriction]
            )
        else:
            team_ids = await get_user_team_ids(user_id, organization_id)
            where["AND"] = _execution_visibility_filters(
                user_id, organization_id, team_ids
            )
    else:
        where["userId"] = user_id
    execution = await AgentGraphExecution.prisma().find_first(
        where=where,
        include=(
            GRAPH_EXECUTION_INCLUDE_WITH_NODES
            if include_node_executions
            else graph_execution_include(
                [*get_io_block_ids(), *get_webhook_block_ids()]
            )
        ),
    )
    if not execution:
        return None

    return (
        GraphExecutionWithNodes.from_db(execution)
        if include_node_executions
        else GraphExecution.from_db(execution)
    )


async def get_graph_execution_exact_scope(
    user_id: str,
    execution_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> GraphExecution | None:
    execution = await AgentGraphExecution.prisma().find_first(
        where={
            "id": execution_id,
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "isDeleted": False,
        },
        include=graph_execution_include(
            [*get_io_block_ids(), *get_webhook_block_ids()]
        ),
    )
    return GraphExecution.from_db(execution) if execution else None


async def has_exact_graph_execution_scope(
    user_id: str,
    execution_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> bool:
    execution = await AgentGraphExecution.prisma().find_first(
        where={
            "id": execution_id,
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "isDeleted": False,
        },
    )
    return execution is not None


async def get_unfinished_child_graph_execution_ids(
    parent_exec_id: str, user_id: str | None = None
) -> list[str]:
    """The IDs of a run's child runs that have not finished, running ones
    first, reading the `id` column alone; only `user_id`'s when given."""
    user_filter = 'AND "userId" = $3' if user_id is not None else ""
    rows = await query_raw_with_schema(
        f"""
        SELECT "id"
        FROM {{schema_prefix}}"AgentGraphExecution"
        WHERE "parentGraphExecutionId" = $1
          AND "isDeleted" = false
          AND "executionStatus"::text = ANY($2::text[])
          {user_filter}
        ORDER BY "executionStatus"::text = 'RUNNING' DESC
        """,
        parent_exec_id,
        [
            ExecutionStatus.QUEUED.value,
            ExecutionStatus.INCOMPLETE.value,
            ExecutionStatus.RUNNING.value,
            ExecutionStatus.REVIEW.value,
        ],
        *([user_id] if user_id is not None else []),
    )
    return [row["id"] for row in rows]


async def get_child_graph_executions(
    parent_exec_id: str,
) -> list[GraphExecutionMeta]:
    """
    Get all child executions of a parent execution.

    Args:
        parent_exec_id: Parent graph execution ID

    Returns:
        List of child graph executions
    """
    children = await AgentGraphExecution.prisma().find_many(
        where={"parentGraphExecutionId": parent_exec_id, "isDeleted": False}
    )

    return [GraphExecutionMeta.from_db(child) for child in children]


async def create_graph_execution(
    graph_id: str,
    graph_version: int,
    starting_nodes_input: list[tuple[str, BlockInput]],  # list[(node_id, BlockInput)]
    inputs: Mapping[str, JsonValue],
    user_id: str,  # Validated by callers (API auth layer / service-level checks)
    preset_id: Optional[str] = None,
    credential_inputs: Optional[Mapping[str, CredentialsMetaInput]] = None,
    nodes_input_masks: Optional[NodesInputMasks] = None,
    parent_graph_exec_id: Optional[str] = None,
    is_dry_run: bool = False,
    organization_id: Optional[str] = None,
    team_id: Optional[str] = None,
    expert_id: Optional[str] = None,
    trigger_source: Optional[ExecutionTrigger] = None,
    trigger_ref: Optional[str] = None,
    schedule_id: Optional[str] = None,
    webhook_id: Optional[str] = None,
    graph_exec_id: Optional[str] = None,
) -> GraphExecutionWithNodes:
    """Start a run of the graph: its row, and a queued execution of each of
    its starting nodes.

    *graph_exec_id*, minted by the caller once per run it starts, is the new
    run's id: a resend of this call, made when its answer was lost, finds the
    run its first send started and answers with it, rather than starting a
    second (`created_once`). That is looked up before the run's scope, the
    access check and the graph's checks, any of which could refuse the resend
    of a run that started. Without one, each call starts a run.

    A run naming no org starts where its workflow lives
    (`_scope_of_workflow_run`). The user's own workflow from before orgs is
    checked with no org, and its row is written to their personal org.
    """

    async def started() -> GraphExecutionWithNodes | None:
        # By id, user and graph only, with no scope and deleted runs
        # included: the id is a UUID4 the server mints for each run, so a row
        # under it is this run's. A run id a caller chose would need the
        # scope and ``isDeleted`` filters here.
        run = await AgentGraphExecution.prisma().find_first(
            where={
                "id": graph_exec_id,
                "userId": user_id,
                "agentGraphId": graph_id,
                "agentGraphVersion": graph_version,
            },
            include=GRAPH_EXECUTION_INCLUDE_WITH_NODES,
        )
        return GraphExecutionWithNodes.from_db(run) if run else None

    async def start() -> GraphExecutionWithNodes:
        run_organization_id, run_team_id = organization_id, team_id
        if run_organization_id is None:
            run_organization_id, run_team_id = await _scope_of_workflow_run(
                user_id, graph_id, graph_version
            )
        async with live_resource_access_barrier(
            user_id, run_organization_id, run_team_id, "execute"
        ) as allowed:
            if not allowed:
                raise NotAuthorizedError("Execution access was revoked")
            async with agent_graph_attachment_barrier(graph_id):
                from backend.data import graph as graph_db

                await graph_db.validate_graph_execution_permissions(
                    user_id=user_id,
                    graph_id=graph_id,
                    graph_version=graph_version,
                    is_sub_graph=parent_graph_exec_id is not None,
                    parent_graph_exec_id=parent_graph_exec_id,
                    organization_id=run_organization_id,
                    team_id_restriction=run_team_id,
                )
                return await _create_graph_execution_locked(
                    graph_id=graph_id,
                    graph_version=graph_version,
                    starting_nodes_input=starting_nodes_input,
                    inputs=inputs,
                    user_id=user_id,
                    preset_id=preset_id,
                    credential_inputs=credential_inputs,
                    nodes_input_masks=nodes_input_masks,
                    parent_graph_exec_id=parent_graph_exec_id,
                    is_dry_run=is_dry_run,
                    organization_id=run_organization_id,
                    team_id=run_team_id,
                    expert_id=expert_id,
                    trigger_source=trigger_source,
                    trigger_ref=trigger_ref,
                    schedule_id=schedule_id,
                    webhook_id=webhook_id,
                    graph_exec_id=graph_exec_id,
                )

    return await created_once(graph_exec_id, started, start)


async def _scope_of_workflow_run(
    user_id: str, graph_id: str, graph_version: int
) -> tuple[str | None, str | None]:
    """Where a run naming no org starts: where its workflow version lives,
    while the user may run it there, and otherwise in their personal org and
    its default team (`tenancy_for_new_row`), where their library holds what
    they added and the checks refuse a workflow that lives elsewhere. The
    user's own workflow from before orgs, with neither, is checked with no
    org, as before them; its run is still written to the personal org
    (`_create_graph_execution_locked`)."""
    graph = await AgentGraph.prisma().find_unique(
        where={"graphVersionId": {"id": graph_id, "version": graph_version}}
    )
    if graph is None:
        return None, None
    if graph.organizationId is None:
        if graph.userId == user_id:
            return None, None
        return await tenancy_for_new_row(user_id, None)
    if await has_live_resource_access(
        user_id, graph.organizationId, graph.teamId, "execute"
    ):
        return graph.organizationId, graph.teamId
    return await tenancy_for_new_row(user_id, None)


async def _create_graph_execution_locked(
    graph_id: str,
    graph_version: int,
    starting_nodes_input: list[tuple[str, BlockInput]],
    inputs: Mapping[str, JsonValue],
    user_id: str,
    preset_id: Optional[str] = None,
    credential_inputs: Optional[Mapping[str, CredentialsMetaInput]] = None,
    nodes_input_masks: Optional[NodesInputMasks] = None,
    parent_graph_exec_id: Optional[str] = None,
    is_dry_run: bool = False,
    organization_id: Optional[str] = None,
    team_id: Optional[str] = None,
    expert_id: Optional[str] = None,
    trigger_source: Optional[ExecutionTrigger] = None,
    trigger_ref: Optional[str] = None,
    schedule_id: Optional[str] = None,
    webhook_id: Optional[str] = None,
    graph_exec_id: Optional[str] = None,
) -> GraphExecutionWithNodes:
    """
    Create a new AgentGraphExecution record, under *graph_exec_id* when given.
    Returns:
        The id of the AgentGraphExecution and the list of ExecutionResult for each node.
    """
    check_node_input_counts(starting_nodes_input)
    if preset_id:
        preset = await AgentPreset.prisma().find_first(
            where={
                "id": preset_id,
                "userId": user_id,
                "agentGraphId": graph_id,
                "agentGraphVersion": graph_version,
                "organizationId": organization_id,
                "teamId": team_id,
                "isDeleted": False,
            }
        )
        if preset is None:
            raise ValueError(f"Preset #{preset_id} is unavailable for this execution")

    # Defense in depth: attribution must never cross users, even if a
    # caller forgets its ownership check. Only costs a query on the rare
    # expert-attributed path.
    if expert_id:
        expert = await Expert.prisma().find_first(
            where={
                "id": expert_id,
                "isArchived": False,
                # Their own, or one of a team they are in, whose run is in that
                # team.
                "OR": [
                    owner_access_where(user_id),
                    {
                        **team_expert_at_work_where(user_id),
                        "organizationId": organization_id,
                        "teamId": team_id,
                    },
                ],
            }
        )
        if expert is None:
            raise ValueError(f"Expert #{expert_id} is unavailable")

    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    result = await AgentGraphExecution.prisma().create(
        data={
            **({"id": graph_exec_id} if graph_exec_id else {}),
            "agentGraphId": graph_id,
            "agentGraphVersion": graph_version,
            "executionStatus": ExecutionStatus.INCOMPLETE,
            "inputs": SafeJson(inputs),
            "credentialInputs": (
                SafeJson(credential_inputs) if credential_inputs else Json({})
            ),
            "nodesInputMasks": (
                SafeJson(nodes_input_masks) if nodes_input_masks else Json({})
            ),
            "NodeExecutions": {
                "create": [
                    AgentNodeExecutionCreateInput(
                        agentNodeId=node_id,
                        executionStatus=ExecutionStatus.QUEUED,
                        queuedTime=datetime.now(tz=timezone.utc),
                        Input={
                            "create": [
                                {"name": name, "data": SafeJson(data)}
                                for name, data in node_input.items()
                            ]
                        },
                    )
                    for node_id, node_input in starting_nodes_input
                ]
            },
            "userId": user_id,
            "agentPresetId": preset_id,
            "parentGraphExecutionId": parent_graph_exec_id,
            **({"expertId": expert_id} if expert_id else {}),
            **({"triggerSource": trigger_source.value} if trigger_source else {}),
            **({"triggerRef": trigger_ref} if trigger_ref else {}),
            **({"scheduleId": schedule_id} if schedule_id else {}),
            **({"webhookId": webhook_id} if webhook_id else {}),
            **({"stats": Json({"is_dry_run": True})} if is_dry_run else {}),
            "organizationId": organization_id,
            **({"teamId": team_id} if team_id else {}),
        },
        include=GRAPH_EXECUTION_INCLUDE_WITH_NODES,
    )

    # Advance lastRunAt only forward (using this execution's creation time), so a
    # delayed older execution can't overwrite a newer run's timestamp.
    run_time = result.createdAt
    try:
        await LibraryAgent.prisma().update_many(
            where={
                "agentGraphId": graph_id,
                "agentGraphVersion": graph_version,
                "userId": user_id,
                "organizationId": organization_id,
                "teamId": team_id,
                "OR": [
                    {"lastRunAt": None},
                    {"lastRunAt": {"lt": run_time}},
                ],
            },
            data={"lastRunAt": run_time},
        )
    except Exception as e:
        logger.warning(
            f"Failed to update LibraryAgent lastRunAt for graph {graph_id}: {e}"
        )

    return GraphExecutionWithNodes.from_db(result)


def check_node_input_counts(
    starting_nodes_input: list[tuple[str, BlockInput]],
) -> None:
    """Refuse a run whose starting inputs would outgrow what a read brings back.

    A node's input is one row per name, and the names come from the request, the
    node's own defaults and the input masks of whatever started the run.
    """
    for node_id, node_input in starting_nodes_input:
        if len(node_input) > MAX_NODE_INPUT_OUTPUT_FETCH:
            raise InvalidInputError(
                f"Node #{node_id} takes at most {MAX_NODE_INPUT_OUTPUT_FETCH} "
                f"inputs; got {len(node_input)}"
            )


# Correlated on purpose: Prisma's `"Input": {"none": ...}` filter becomes an uncorrelated
# NOT IN over every input row with that pin name, on every graph run, and times out.
WAITING_NODE_EXEC_QUERY = """
SELECT e.id
FROM {schema_prefix}"AgentNodeExecution" e
WHERE e."agentGraphExecutionId" = $1
  AND e."agentNodeId" = $2
  AND e."executionStatus" = 'INCOMPLETE'
  AND ($4::text IS NULL OR e.id = $4::text)
  AND NOT EXISTS (
    SELECT 1
    FROM {schema_prefix}"AgentNodeExecutionInputOutput" i
    WHERE i."referencedByInputExecId" = e.id AND i.name = $3
  )
ORDER BY e."addedTime" ASC
LIMIT 1
"""


async def upsert_execution_input(
    node_id: str,
    graph_exec_id: str,
    input_name: str,
    input_data: JsonValue,
    node_exec_id: str | None = None,
) -> tuple[NodeExecutionResult, BlockInput]:
    """
    Insert AgentNodeExecutionInputOutput record for as one of AgentNodeExecution.Input.
    If there is no AgentNodeExecution that has no `input_name` as input, create new one.

    Args:
        node_id: The id of the AgentNode.
        graph_exec_id: The id of the AgentGraphExecution.
        input_name: The name of the input data.
        input_data: The input data to be inserted.
        node_exec_id: [Optional] The id of the AgentNodeExecution that has no `input_name` as input. If not provided, it will find the eligible incomplete AgentNodeExecution or create a new one.

    Returns:
        str: The id of the created or existing AgentNodeExecution.
        dict[str, Any]: Node input data; key is the input name, value is the input data.
    """
    waiting = await query_raw_with_schema(
        WAITING_NODE_EXEC_QUERY,
        graph_exec_id,
        node_id,
        input_name,
        node_exec_id or None,
    )
    existing_execution = (
        await AgentNodeExecution.prisma().find_unique(
            where={"id": waiting[0]["id"]},
            include={"Input": {"order_by": {"time": "asc"}}, "GraphExecution": True},
        )
        if waiting
        else None
    )
    json_input_data = SafeJson(input_data)

    if existing_execution:
        await AgentNodeExecutionInputOutput.prisma().create(
            data=AgentNodeExecutionInputOutputCreateInput(
                name=input_name,
                data=json_input_data,
                referencedByInputExecId=existing_execution.id,
            )
        )
        return NodeExecutionResult.from_db(existing_execution), {
            **{
                input_data.name: type_utils.convert(input_data.data, JsonValue)
                for input_data in existing_execution.Input or []
            },
            input_name: input_data,
        }

    elif not node_exec_id:
        result = await AgentNodeExecution.prisma().create(
            data=AgentNodeExecutionCreateInput(
                agentNodeId=node_id,
                agentGraphExecutionId=graph_exec_id,
                executionStatus=ExecutionStatus.INCOMPLETE,
                Input={"create": {"name": input_name, "data": json_input_data}},
            ),
            include={"GraphExecution": True},
        )
        return NodeExecutionResult.from_db(result), {input_name: input_data}

    else:
        raise ValueError(
            f"NodeExecution {node_exec_id} not found or already has input {input_name}."
        )


async def upsert_execution_output(
    node_exec_id: str,
    output_name: str,
    output_data: Any | None,
    output_id: str | None = None,
) -> None:
    """
    Insert AgentNodeExecutionInputOutput record for as one of AgentNodeExecution.Output.

    *output_id*, minted by the caller once per output, is the row's id: a
    resend of this call, made when its answer was lost, finds the output its
    first send stored and stores nothing more (`inserted_once`). Without one,
    each call stores a row.
    """

    async def stored() -> Literal[True] | None:
        row = await AgentNodeExecutionInputOutput.prisma().find_first(
            where={
                "id": output_id,
                "referencedByOutputExecId": node_exec_id,
                "name": output_name,
            }
        )
        return True if row else None

    async def store() -> Literal[True]:
        data: AgentNodeExecutionInputOutputCreateInput = {
            "name": output_name,
            "referencedByOutputExecId": node_exec_id,
        }
        if output_id is not None:
            data["id"] = output_id
        if output_data is not None:
            data["data"] = SafeJson(output_data)
        await AgentNodeExecutionInputOutput.prisma().create(data=data)
        return True

    await inserted_once(output_id, stored, store)


async def get_execution_outputs_by_node_exec_id(
    node_exec_id: str,
) -> CompletedBlockOutput:
    """
    Get all execution outputs for a specific node execution ID.

    Args:
        node_exec_id: The node execution ID to get outputs for

    Returns:
        Dictionary mapping output names to their data values
    """
    outputs = await AgentNodeExecutionInputOutput.prisma().find_many(
        where={"referencedByOutputExecId": node_exec_id}
    )

    result: CompletedBlockOutput = defaultdict(list)
    for output in outputs:
        if output.data is not None:
            result[output.name].append(type_utils.convert(output.data, JsonValue))

    return dict(result)


STARTABLE_GRAPH_EXECUTION_STATUSES = (
    ExecutionStatus.QUEUED,
    ExecutionStatus.INCOMPLETE,
)


async def update_graph_execution_start_time(
    graph_exec_id: str,
) -> GraphExecution | None:
    """Move a run that has not started to RUNNING and stamp its start time.

    The status check is part of the write, so a run that a stop already
    terminated (or that has otherwise left QUEUED/INCOMPLETE) is not put back
    to RUNNING. Returns None when nothing moved. That does not prove a stop:
    the client retries a failed call, so a start that committed and lost its
    answer is answered None by its retry, with the run RUNNING.
    """
    moved = await AgentGraphExecution.prisma().update_many(
        where={
            "id": graph_exec_id,
            "executionStatus": {
                "in": [s.value for s in STARTABLE_GRAPH_EXECUTION_STATUSES]
            },
        },
        data={
            "executionStatus": ExecutionStatus.RUNNING,
            "startedAt": datetime.now(tz=timezone.utc),
        },
    )
    if not moved:
        return None
    res = await AgentGraphExecution.prisma().find_unique(
        where={"id": graph_exec_id},
        include=graph_execution_include(
            [*get_io_block_ids(), *get_webhook_block_ids()]
        ),
    )
    return GraphExecution.from_db(res) if res else None


TERMINAL_GRAPH_EXECUTION_STATUSES = (
    ExecutionStatus.COMPLETED,
    ExecutionStatus.FAILED,
    ExecutionStatus.TERMINATED,
)


async def update_graph_execution_stats(
    graph_exec_id: str,
    status: ExecutionStatus | None = None,
    stats: GraphExecutionStats | None = None,
    cascade_running_children: bool = True,
    update_tenancy: bool = False,
    organization_id: str | None = None,
    team_id: str | None = None,
    human_in_the_loop_safe_mode: bool | None = None,
) -> GraphExecution | None:
    """Update a graph_exec's status and/or stats.

    ⚠️ No `user_id` check: DO NOT USE without check in user-facing endpoints.
    Callers are internal executor/scheduler paths (directly or via the
    DatabaseManager RPC) operating on a `graph_exec_id` they obtained from
    an ownership-checked fetch.

    When `status` transitions the row into a terminal state and
    `cascade_running_children` is True (default), all of its child node
    executions still in `RUNNING` are batch-updated to `FAILED`. This
    keeps the invariant "if parent is terminal, no child is RUNNING"
    in a single transaction-adjacent pair of writes, so callers don't
    need to remember to clean up node_execs after marking a graph
    terminal.

    Set `cascade_running_children=False` only if you have a specific
    reason to leave child rows untouched (e.g. resume flows or
    speculative writes that will be reconciled separately).

    `human_in_the_loop_safe_mode` is what the run is first queued with
    (`get_started_safe_mode`).
    """
    if not await _write_graph_execution_stats(
        graph_exec_id,
        status,
        stats,
        cascade_running_children,
        update_tenancy,
        organization_id,
        team_id,
        human_in_the_loop_safe_mode,
    ):
        return None
    graph_exec = await AgentGraphExecution.prisma().find_unique_or_raise(
        where={"id": graph_exec_id},
        include=graph_execution_include(
            [*get_io_block_ids(), *get_webhook_block_ids()]
        ),
    )
    return GraphExecution.from_db(graph_exec)


async def end_waiting_run(run: GraphExecution, error: str) -> GraphExecution | None:
    """End a run that waits for an answer, and its steps with it, or neither. Its other
    stats stay. None, with nothing written, when it doesn't wait any more.

    ⚠️ No `user_id` check: *run* must come from a read that made one."""
    stats = run.stats_to_write()
    stats.error = error
    terminated = ExecutionStatus.TERMINATED
    async with transaction() as tx:
        ended = await AgentGraphExecution.prisma(tx).update_many(
            where={"id": run.id, "executionStatus": ExecutionStatus.REVIEW},
            data={
                "executionStatus": terminated,
                "endedAt": datetime.now(tz=timezone.utc),
                "stats": SafeJson(stats.model_dump()),
            },
        )
        if not ended:
            return None
        await AgentNodeExecution.prisma(tx).update_many(
            where={
                "agentGraphExecutionId": run.id,
                "executionStatus": {"in": VALID_STATUS_TRANSITIONS[terminated]},
            },
            data=_get_update_status_data(terminated),
        )
    # As for every other run that ends (`_write_graph_execution_stats`).
    await score_completed_run(run.id)
    return await get_graph_execution(
        user_id=run.user_id, execution_id=run.id, include_node_executions=False
    )


async def update_graph_execution_status(
    graph_exec_id: str, status: ExecutionStatus
) -> bool:
    """`update_graph_execution_stats` for a caller that needs nothing back:
    whether the status was written, which it is only from a status it may
    follow. The same ⚠️ applies."""
    return await _write_graph_execution_stats(graph_exec_id, status)


async def get_started_safe_mode(user_id: str, execution_id: str) -> bool | None:
    """Whether *user_id*'s run was first queued with the human-in-the-loop safe mode
    on; None when it hasn't been, or was before runs kept it.

    Raises:
        NotFoundError: the user has no such run.
    """
    rows = await query_raw_with_schema(
        'SELECT "humanInTheLoopSafeMode" AS "on" '
        'FROM {schema_prefix}"AgentGraphExecution" WHERE "id" = $1 AND "userId" = $2',
        execution_id,
        user_id,
    )
    if not rows:
        raise NotFoundError(f"Workflow run #{execution_id} not found.")
    return rows[0]["on"]


async def _write_graph_execution_stats(
    graph_exec_id: str,
    status: ExecutionStatus | None = None,
    stats: GraphExecutionStats | None = None,
    cascade_running_children: bool = True,
    update_tenancy: bool = False,
    organization_id: str | None = None,
    team_id: str | None = None,
    human_in_the_loop_safe_mode: bool | None = None,
) -> bool:
    if not (
        status or stats or update_tenancy or human_in_the_loop_safe_mode is not None
    ):
        raise ValueError(
            f"Must provide either status or stats to update for execution {graph_exec_id}"
        )

    update_data: AgentGraphExecutionUpdateManyMutationInput = {}

    if update_tenancy:
        if not organization_id:
            raise ValueError("organization_id is required when updating tenancy")
        update_data["organizationId"] = organization_id
        update_data["teamId"] = team_id

    if human_in_the_loop_safe_mode is not None:
        update_data["humanInTheLoopSafeMode"] = human_in_the_loop_safe_mode

    if stats:
        stats_dict = stats.model_dump()
        if isinstance(stats_dict.get("error"), Exception):
            stats_dict["error"] = str(stats_dict["error"])
        update_data["stats"] = SafeJson(stats_dict)

    if status:
        update_data["executionStatus"] = status
        # Set endedAt when execution reaches a terminal status
        if status in TERMINAL_GRAPH_EXECUTION_STATUSES:
            update_data["endedAt"] = datetime.now(tz=timezone.utc)

    where_clause: AgentGraphExecutionWhereInput = {"id": graph_exec_id}

    if status:
        allowed_from = VALID_STATUS_TRANSITIONS.get(status, [])
        if status == ExecutionStatus.QUEUED:
            # Somebody stopped it, so an answer that comes in meanwhile, or the
            # check for answered runs, doesn't start it again. Its steps may be.
            allowed_from = [
                each for each in allowed_from if each != ExecutionStatus.TERMINATED
            ]
        if allowed_from:
            # Add OR clause to check if current status is one of the allowed source statuses
            where_clause["AND"] = [
                {"id": graph_exec_id},
                {"OR": [{"executionStatus": s} for s in allowed_from]},
            ]
        else:
            raise ValueError(
                f"Status {status} cannot be set via update for execution {graph_exec_id}. "
                f"This status can only be set at creation or is not a valid target status."
            )

    updated_count = await AgentGraphExecution.prisma().update_many(
        where=where_clause,
        data=update_data,
    )
    if status is not None and updated_count == 0:
        # The row exists but is not in a state this status may be reached
        # from (VALID_STATUS_TRANSITIONS), e.g. a second terminal write after
        # the run already finished. Nothing changed, so do not score it,
        # cascade its children, or hand back a row that suggests it did.
        return False

    if status in TERMINAL_GRAPH_EXECUTION_STATUSES:
        # Score the finished run for the Briefing while its stats are fresh.
        # Never raises — a scoring failure must not fail the run.
        await score_completed_run(graph_exec_id)

    if (
        cascade_running_children
        and status is not None
        and status in TERMINAL_GRAPH_EXECUTION_STATUSES
    ):
        # Sweep any child node_execs that are still RUNNING. Without this,
        # an in-flight node task whose asyncio cancel didn't propagate
        # (e.g. provider-SDK stuck in a write) would leave a ghost RUNNING
        # row long after the graph itself was finalized.
        await AgentNodeExecution.prisma().update_many(
            where={
                "agentGraphExecutionId": graph_exec_id,
                "executionStatus": ExecutionStatus.RUNNING.value,
            },
            data=_get_update_status_data(
                ExecutionStatus.FAILED,
                None,
                {"error": f"graph_execution_{status.value.lower()}"},
            ),
        )
    return True


async def update_node_execution_status_batch(
    node_exec_ids: list[str],
    status: ExecutionStatus,
    stats: dict[str, Any] | None = None,
) -> int:
    # Validate status transitions - allowed_from should never be empty for valid statuses
    allowed_from = VALID_STATUS_TRANSITIONS.get(status, [])
    if not allowed_from:
        raise ValueError(
            f"Invalid status transition: {status} has no valid source statuses"
        )

    # For batch updates, we filter to only update nodes with valid current statuses
    where_clause = cast(
        AgentNodeExecutionWhereInput,
        {
            "id": {"in": node_exec_ids},
            "executionStatus": {"in": [s.value for s in allowed_from]},
        },
    )

    return await AgentNodeExecution.prisma().update_many(
        where=where_clause,
        data=_get_update_status_data(status, None, stats),
    )


async def update_node_execution_status(
    node_exec_id: str,
    status: ExecutionStatus,
    execution_data: BlockInput | None = None,
    stats: dict[str, Any] | None = None,
) -> NodeExecutionResult:
    if status == ExecutionStatus.QUEUED and execution_data is None:
        raise ValueError("Execution data must be provided when queuing an execution.")

    # Validate status transitions - allowed_from should never be empty for valid statuses
    allowed_from = VALID_STATUS_TRANSITIONS.get(status, [])
    if not allowed_from:
        raise ValueError(
            f"Invalid status transition: {status} has no valid source statuses"
        )

    if res := await AgentNodeExecution.prisma().update(
        where=cast(
            AgentNodeExecutionWhereUniqueInput,
            {
                "id": node_exec_id,
                "executionStatus": {"in": [s.value for s in allowed_from]},
            },
        ),
        data=_get_update_status_data(status, execution_data, stats),
        include=EXECUTION_RESULT_INCLUDE,
    ):
        return NodeExecutionResult.from_db(res)

    if res := await AgentNodeExecution.prisma().find_unique(
        where={"id": node_exec_id}, include=EXECUTION_RESULT_INCLUDE
    ):
        if res.executionStatus != status:
            # VALID_STATUS_TRANSITIONS rejected the write. Say so: callers get
            # the unchanged row back and can't tell the update didn't happen.
            logger.warning(
                f"Node execution #{node_exec_id} can't go from "
                f"{res.executionStatus} to {status}; it stays {res.executionStatus}"
            )
        # A retry can find the final status already written. Only the same
        # checkpoint confirms that this input was saved with it.
        if stats and (checkpoint := stats.get("input_buffer")):
            if res.executionStatus != status or not _has_patch(
                res.stats, {"input_buffer": checkpoint}
            ):
                raise RuntimeError("The input checkpoint was not saved.")
        return NodeExecutionResult.from_db(res)

    raise ValueError(f"Execution {node_exec_id} not found.")


# How many moderation writes run at once: enough to mask a big run quickly,
# few enough to leave the database manager's connection pool to other callers.
MODERATION_WRITES_IN_FLIGHT = 10


async def mark_node_executions_moderated(
    graph_exec_id: str,
    stats_patches: dict[str, dict[str, Any]],
    from_statuses: list[ExecutionStatus],
) -> list[NodeExecutionResult]:
    """Moderation only: set node executions to FAILED and merge each entry of
    `stats_patches` (node_exec_id -> error / cleared_inputs / cleared_outputs)
    into that row's existing stats.

    ⚠️ No `user_id` check: DO NOT USE without check in user-facing endpoints.

    Output moderation fails nodes that already COMPLETED, which
    VALID_STATUS_TRANSITIONS rejects on purpose, so this skips that map and
    only writes rows of this run still in `from_statuses`. Don't use it for
    anything else.

    Returns this run's FAILED rows that carry their patch, re-read so they show
    the masked data. That includes rows an earlier delivery of the same call
    wrote, since the RPC client retries. Rows that don't carry their patch are
    logged at error level: their content stays visible.
    """
    statuses = [s.value for s in from_statuses]
    rows = await AgentNodeExecution.prisma().find_many(
        where={
            "id": {"in": list(stats_patches)},
            "agentGraphExecutionId": graph_exec_id,
            "executionStatus": {"in": statuses},
        }
    )
    now = datetime.now(tz=timezone.utc)
    for start in range(0, len(rows), MODERATION_WRITES_IN_FLIGHT):
        await asyncio.gather(
            *(
                AgentNodeExecution.prisma().update_many(
                    where={"id": row.id, "executionStatus": {"in": statuses}},
                    data={
                        "executionStatus": ExecutionStatus.FAILED,
                        "endedTime": now,
                        "stats": SafeJson(
                            _moderated_stats(row.id, row.stats, stats_patches[row.id])
                        ),
                    },
                )
                for row in rows[start : start + MODERATION_WRITES_IN_FLIGHT]
            )
        )

    failed = await AgentNodeExecution.prisma().find_many(
        where={
            "id": {"in": list(stats_patches)},
            "agentGraphExecutionId": graph_exec_id,
            "executionStatus": ExecutionStatus.FAILED,
        },
        include=EXECUTION_RESULT_INCLUDE,
        order=EXECUTION_RESULT_ORDER,
    )
    masked = [row for row in failed if _has_patch(row.stats, stats_patches[row.id])]
    if missed := set(stats_patches) - {row.id for row in masked}:
        logger.error(
            f"Graph execution #{graph_exec_id}: moderation could not clear "
            f"{len(missed)} of {len(stats_patches)} node executions "
            f"(not in {statuses}, or not in this run): {sorted(missed)}"
        )
    return [NodeExecutionResult.from_db(row) for row in masked]


def _moderated_stats(
    node_exec_id: str, existing: Any, patch: dict[str, Any]
) -> dict[str, Any]:
    """`patch` merged into a row's existing stats, or `patch` alone when the
    merge doesn't validate: `NodeExecutionResult.from_db` drops stats it can't
    validate, the moderation fields with them, which would unmask the row."""
    merged = {**(existing if isinstance(existing, dict) else {}), **patch}
    try:
        NodeExecutionStats.model_validate(merged)
    except (ValueError, ValidationError) as e:
        logger.warning(
            f"Node execution #{node_exec_id}: its stats don't validate, so "
            f"moderation replaces them with its own fields and the rest is lost: {e}"
        )
        return patch
    return merged


def _has_patch(stats: Any, patch: dict[str, Any]) -> bool:
    """Whether stored `stats` hold every field of `patch`, as stored: `SafeJson`
    strips control characters."""
    stored = stats if isinstance(stats, dict) else {}
    return all(stored.get(key) == value for key, value in sanitize_json(patch).items())


def _get_update_status_data(
    status: ExecutionStatus,
    execution_data: BlockInput | None = None,
    stats: dict[str, Any] | None = None,
) -> AgentNodeExecutionUpdateInput:
    now = datetime.now(tz=timezone.utc)
    update_data: AgentNodeExecutionUpdateInput = {"executionStatus": status}

    if status == ExecutionStatus.QUEUED:
        update_data["queuedTime"] = now
    elif status == ExecutionStatus.RUNNING:
        update_data["startedTime"] = now
    elif status in (ExecutionStatus.FAILED, ExecutionStatus.COMPLETED):
        update_data["endedTime"] = now

    # A pending input can be empty when all its fields are run overrides.
    if execution_data is not None:
        update_data["executionData"] = SafeJson(execution_data)
    if stats:
        update_data["stats"] = SafeJson(stats)

    return update_data


async def delete_graph_execution(
    graph_exec_id: str,
    user_id: str,
    soft_delete: bool = True,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    exact_scope: bool = False,
) -> None:
    where: AgentGraphExecutionWhereInput = {
        "id": graph_exec_id,
        "userId": user_id,
    }
    if exact_scope:
        where["organizationId"] = organization_id
        where["teamId"] = team_id_restriction
    elif organization_id is not None:
        where["organizationId"] = organization_id
        if team_id_restriction is not None:
            where["teamId"] = team_id_restriction
    candidate = await AgentGraphExecution.prisma().find_first(where=where)
    if candidate is None:
        raise DatabaseError(
            f"Could not delete graph execution #{graph_exec_id}: not found"
        )
    async with agent_graph_attachment_mutation_barrier(candidate.agentGraphId):
        await resolve_alert_conditions_for_source_execution(graph_exec_id)
        if soft_delete:
            deleted_count = await soft_delete_and_unshare_execution(
                execution_id=graph_exec_id,
                user_id=user_id,
                organization_id=organization_id,
                team_id=team_id_restriction,
                exact_scope=exact_scope,
            )
        else:
            deleted_count = await AgentGraphExecution.prisma().delete_many(where=where)
    if deleted_count < 1:
        raise DatabaseError(
            f"Could not delete graph execution #{graph_exec_id}: not found"
        )


async def get_node_execution(node_exec_id: str) -> NodeExecutionResult | None:
    """⚠️ No `user_id` check: DO NOT USE without check in user-facing endpoints."""
    execution = await AgentNodeExecution.prisma().find_first(
        where={"id": node_exec_id},
        include=EXECUTION_RESULT_INCLUDE,
    )
    if not execution:
        return None
    return NodeExecutionResult.from_db(execution)


def _build_node_execution_where_clause(
    graph_exec_id: str | None = None,
    node_id: str | None = None,
    block_ids: list[str] | None = None,
    statuses: list[ExecutionStatus] | None = None,
    created_time_gte: datetime | None = None,
    created_time_lte: datetime | None = None,
) -> AgentNodeExecutionWhereInput:
    """
    Build where clause for node execution queries.
    """
    where_clause: AgentNodeExecutionWhereInput = {}
    if graph_exec_id:
        where_clause["agentGraphExecutionId"] = graph_exec_id
    if node_id:
        where_clause["agentNodeId"] = node_id
    if block_ids:
        where_clause["Node"] = {"is": {"agentBlockId": {"in": block_ids}}}
    if statuses:
        where_clause["OR"] = [{"executionStatus": status} for status in statuses]

    if created_time_gte or created_time_lte:
        where_clause["addedTime"] = {
            "gte": created_time_gte or datetime.min.replace(tzinfo=timezone.utc),
            "lte": created_time_lte or datetime.max.replace(tzinfo=timezone.utc),
        }

    return where_clause


async def get_node_executions(
    graph_exec_id: str | None = None,
    node_id: str | None = None,
    block_ids: list[str] | None = None,
    statuses: list[ExecutionStatus] | None = None,
    limit: int | None = None,
    created_time_gte: datetime | None = None,
    created_time_lte: datetime | None = None,
    include_exec_data: bool = True,
    for_resume: bool = False,
) -> list[NodeExecutionResult]:
    """⚠️ No `user_id` check: DO NOT USE without check in user-facing endpoints."""
    where_clause = _build_node_execution_where_clause(
        graph_exec_id=graph_exec_id,
        node_id=node_id,
        block_ids=block_ids,
        statuses=statuses,
        created_time_gte=created_time_gte,
        created_time_lte=created_time_lte,
    )

    executions = await AgentNodeExecution.prisma().find_many(
        where=where_clause,
        include=(
            EXECUTION_RESULT_INCLUDE
            if include_exec_data
            else {"Node": True, "GraphExecution": True}
        ),
        order=EXECUTION_RESULT_ORDER,
        take=limit,
    )
    results = []
    for row in executions:
        # A worker can stop after settling a drain but before the run ends.
        # Redispatch would overwrite the boundary used by get_pending_node_inputs.
        if for_resume and row.executionStatus == ExecutionStatus.TERMINATED:
            match row.stats:
                case {"input_buffer": {"consumed": True, "outputs_complete": True}}:
                    continue
        results.append(NodeExecutionResult.from_db(row))
    return results


async def get_pending_node_inputs(
    user_id: str, graph_exec_id: str, node_id: str
) -> tuple[int, list[BlockInput]]:
    """Return the buffer position and only the inputs after its last drain.

    The checkpoint is written with the final node status. A failure before
    the block touched its buffer has no checkpoint and leaves no boundary.
    """
    rows = await query_raw_with_schema(
        """
        WITH steps AS (
            SELECT n.id,
                   CAST(n.stats->'input_buffer'->>'sequence' AS BIGINT) AS seq,
                   CAST(n.stats->'input_buffer'->>'consumed' AS BOOLEAN) AS consumed
            FROM {schema_prefix}"AgentNodeExecution" n
            JOIN {schema_prefix}"AgentGraphExecution" g ON g.id = n."agentGraphExecutionId"
            WHERE g."userId" = $1 AND g.id = $2 AND NOT g."isDeleted"
              AND n."agentNodeId" = $3
              AND (n."executionStatus" IN ('COMPLETED', 'FAILED')
                   OR (n."executionStatus" = 'TERMINATED'
                       AND CAST(n.stats->'input_buffer'->>'consumed' AS BOOLEAN)
                       AND CAST(n.stats->'input_buffer'->>'outputs_complete' AS BOOLEAN)))
              AND n.stats->'input_buffer'->>'sequence' IS NOT NULL
              AND n.stats->>'cleared_inputs' IS NULL
        )
        SELECT s.seq, s.consumed,
               CASE WHEN NOT s.consumed THEN CAST(n."executionData" AS TEXT) END AS payload
        FROM steps s JOIN {schema_prefix}"AgentNodeExecution" n ON n.id = s.id
        WHERE s.seq >= COALESCE((SELECT MAX(seq) FROM steps WHERE consumed), 0)
        ORDER BY s.seq
        """,
        user_id,
        graph_exec_id,
        node_id,
    )
    return (
        rows[-1]["seq"] if rows else 0,
        [loads(row["payload"]) for row in rows if not row["consumed"]],
    )


async def get_node_ids_by_node_exec_id(
    graph_exec_id: str, node_exec_ids: list[str]
) -> dict[str, str]:
    """⚠️ No `user_id` check: DO NOT USE without check in user-facing endpoints.

    Maps each of `node_exec_ids` that belongs to the run to its node id,
    reading only those rows and nothing joined to them.
    """
    if not node_exec_ids:
        return {}
    executions = await AgentNodeExecution.prisma().find_many(
        where={"id": {"in": node_exec_ids}, "agentGraphExecutionId": graph_exec_id},
    )
    return {execution.id: execution.agentNodeId for execution in executions}


async def get_latest_node_execution(
    node_id: str, graph_eid: str
) -> NodeExecutionResult | None:
    """⚠️ No `user_id` check: DO NOT USE without check in user-facing endpoints."""
    execution = await AgentNodeExecution.prisma().find_first(
        where={
            "agentGraphExecutionId": graph_eid,
            "agentNodeId": node_id,
            "OR": [
                {"executionStatus": ExecutionStatus.QUEUED},
                {"executionStatus": ExecutionStatus.RUNNING},
                {"executionStatus": ExecutionStatus.COMPLETED},
                {"executionStatus": ExecutionStatus.TERMINATED},
                {"executionStatus": ExecutionStatus.FAILED},
            ],
        },
        include=EXECUTION_RESULT_INCLUDE,
        order=EXECUTION_RESULT_ORDER,
    )
    if not execution:
        return None
    return NodeExecutionResult.from_db(execution)


# ----------------- Execution Infrastructure ----------------- #


class GraphExecutionEntry(BaseModel):
    model_config = {"extra": "ignore"}

    user_id: str
    graph_exec_id: str
    graph_id: str
    graph_version: int
    nodes_input_masks: Optional[NodesInputMasks] = None
    nodes_to_skip: set[str] = Field(default_factory=set)
    """Node IDs that should be skipped due to optional credentials not being configured."""
    execution_context: ExecutionContext = Field(default_factory=ExecutionContext)


class NodeExecutionEntry(BaseModel):
    model_config = {"extra": "ignore"}

    user_id: str
    graph_exec_id: str
    graph_id: str
    graph_version: int
    node_exec_id: str
    node_id: str
    block_id: str
    inputs: BlockInput
    execution_context: ExecutionContext = Field(default_factory=ExecutionContext)
    # Block-only pre-flight credits actually billed by `charge_usage`. Set by
    # the dispatcher right after the charge so reconciliation can pin its
    # baseline to the value spent on the wallet, instead of re-reading the
    # estimates JSON (which could have been hot-swapped between charge and
    # reconcile, leaving the delta computed against a different number).
    # Excluded from dumps — in-memory only, scoped to a single live execution.
    pre_flight_charge: Optional[int] = Field(default=None, exclude=True)
    # The expert spend counters `charge_usage` counted that charge in. A refund
    # from reconciliation comes off those counters only (see
    # `expert_spend.add_weekly_spend`). A re-dispatched node, rebuilt from its
    # row after a restart or a review, has none, so its refund leaves the
    # counters alone. Also exclude=True.
    pre_flight_spend: Optional[SpendReceipt] = Field(default=None, exclude=True)
    # The status before redispatch determines resume order. Only REVIEW and
    # RUNNING retain a charge (see billing.redispatch_reconcile_baseline).
    redispatched_from: Optional[ExecutionStatus] = Field(default=None, exclude=True)
    # When the node was queued and by what: ``graph_start`` for a node queued
    # before this executor picked the run up (an entry node, or one left
    # queued by an interrupted run), ``node_output`` for one queued by an
    # upstream node's output during the run. In-memory only, for the node's
    # queue wait on its Sentry transaction.
    queued_at: Optional[datetime] = Field(default=None, exclude=True)
    queued_by: Optional[Literal["graph_start", "node_output"]] = Field(
        default=None, exclude=True
    )
    # The node is queued only to fail on an input it can't use, so it isn't
    # billed. In-memory only; a restart derives it again from the inputs.
    input_error: Optional[str] = Field(default=None, exclude=True)
    # An Orchestrator's tool node only: its merged input, without the run's
    # input masks. Stored as the node is marked RUNNING, as a queued node's is
    # when it is queued, so a run that picks the node up after a restart gives
    # it, and prices, the same input. In-memory only.
    input_to_store: Optional[BlockInput] = Field(default=None, exclude=True)


class ExecutionQueue(Generic[T]):
    """
    Thread-safe queue for managing node execution within a single graph execution.

    Note: Uses queue.Queue (not multiprocessing.Queue) since all access is from
    threads within the same process. If migrating back to ProcessPoolExecutor,
    replace with multiprocessing.Manager().Queue() for cross-process safety.
    """

    def __init__(self):
        # Thread-safe queue (not multiprocessing) — see class docstring
        self.queue: queue.Queue[T] = queue.Queue()

    def add(self, execution: T) -> T:
        self.queue.put(execution)
        return execution

    def get(self) -> T:
        return self.queue.get()

    def empty(self) -> bool:
        return self.queue.empty()

    def get_or_none(self) -> T | None:
        try:
            return self.queue.get_nowait()
        except queue.Empty:
            return None


# --------------------- Event Bus --------------------- #


class ExecutionEventType(str, Enum):
    GRAPH_EXEC_UPDATE = "graph_execution_update"
    NODE_EXEC_UPDATE = "node_execution_update"
    ERROR_COMMS_UPDATE = "error_comms_update"


class GraphExecutionEvent(GraphExecution):
    event_type: Literal[ExecutionEventType.GRAPH_EXEC_UPDATE] = (
        ExecutionEventType.GRAPH_EXEC_UPDATE
    )


class NodeExecutionEvent(NodeExecutionResult):
    event_type: Literal[ExecutionEventType.NODE_EXEC_UPDATE] = (
        ExecutionEventType.NODE_EXEC_UPDATE
    )


class SharedExecutionResponse(BaseModel):
    """Public-safe response for shared executions"""

    id: str
    graph_name: str
    graph_description: Optional[str]
    status: ExecutionStatus
    created_at: datetime
    outputs: CompletedBlockOutput  # Only the final outputs, no intermediate data
    # Deliberately exclude: user_id, inputs, credentials, node details


ExecutionEvent = Annotated[
    GraphExecutionEvent | NodeExecutionEvent, Field(discriminator="event_type")
]


# Hash-tagged channels keep per-exec and per-graph keys on the same shard,
# so one SSUBSCRIBE connection can watch both.


def _graph_scope_tag(user_id: str, graph_id: str) -> str:
    return "{" + f"{user_id}/{graph_id}" + "}"


def exec_channel(user_id: str, graph_id: str, graph_exec_id: str) -> str:
    return f"{_graph_scope_tag(user_id, graph_id)}/exec/{graph_exec_id}"


def graph_all_channel(user_id: str, graph_id: str) -> str:
    return f"{_graph_scope_tag(user_id, graph_id)}/all"


class RedisExecutionEventBus(RedisEventBus[ExecutionEvent]):
    Model = ExecutionEvent  # type: ignore

    @property
    def event_bus_name(self) -> str:
        return config.execution_event_bus_name

    def publish(self, res: GraphExecution | NodeExecutionResult):
        if isinstance(res, GraphExecution):
            self._publish_graph_exec_update(res)
        else:
            self._publish_node_exec_update(res)

    def _publish_node_exec_update(self, res: NodeExecutionResult):
        event = NodeExecutionEvent.model_validate(res.model_dump())
        self._publish(event, res.user_id, res.graph_id, res.graph_exec_id)

    def _publish_graph_exec_update(self, res: GraphExecution):
        event = GraphExecutionEvent.model_validate(res.model_dump())
        self._publish(event, res.user_id, res.graph_id, res.id)

    def _publish(
        self,
        event: ExecutionEvent,
        user_id: str,
        graph_id: str,
        graph_exec_id: str,
    ):
        """Truncate oversized payloads, then publish to per-exec + per-graph channels."""
        _truncate_payloads(event)

        # Publisher fans out: per-exec and per-graph watchers.
        super().publish_event(event, exec_channel(user_id, graph_id, graph_exec_id))
        super().publish_event(event, graph_all_channel(user_id, graph_id))


def _truncate_payloads(event: ExecutionEvent) -> None:
    limit = config.max_message_size_limit // 2
    if isinstance(event, GraphExecutionEvent):
        event.inputs = truncate(event.inputs, limit)
        event.outputs = truncate(event.outputs, limit)
    elif isinstance(event, NodeExecutionEvent):
        event.input_data = truncate(event.input_data, limit)
        event.output_data = truncate(event.output_data, limit)


class AsyncRedisExecutionEventBus(AsyncRedisEventBus[ExecutionEvent]):
    Model = ExecutionEvent  # type: ignore

    @property
    def event_bus_name(self) -> str:
        return config.execution_event_bus_name

    @func_retry
    async def publish(self, res: GraphExecutionMeta | NodeExecutionResult):
        if isinstance(res, GraphExecutionMeta):
            await self._publish_graph_exec_update(res)
        else:
            await self._publish_node_exec_update(res)

    async def _publish_node_exec_update(self, res: NodeExecutionResult):
        event = NodeExecutionEvent.model_validate(res.model_dump())
        await self._publish(event, res.user_id, res.graph_id, res.graph_exec_id)

    async def _publish_graph_exec_update(self, res: GraphExecutionMeta):
        # GraphExecutionEvent requires inputs and outputs fields that GraphExecutionMeta doesn't have
        # Add default empty values for compatibility
        event_data = res.model_dump()
        event_data.setdefault("inputs", {})
        event_data.setdefault("outputs", {})
        event = GraphExecutionEvent.model_validate(event_data)
        await self._publish(event, res.user_id, res.graph_id, res.id)

    async def _publish(
        self,
        event: ExecutionEvent,
        user_id: str,
        graph_id: str,
        graph_exec_id: str,
    ):
        """Truncate oversized payloads, then publish to per-exec + per-graph channels."""
        # Cutting a large payload is CPU-bound, so it runs off the event loop.
        await asyncio.to_thread(_truncate_payloads, event)

        await super().publish_event(
            event, exec_channel(user_id, graph_id, graph_exec_id)
        )
        await super().publish_event(event, graph_all_channel(user_id, graph_id))

    async def listen(
        self, user_id: str, graph_id: str, graph_exec_id: str
    ) -> AsyncGenerator[ExecutionEvent, None]:
        """Stream events for a specific graph execution. Raises
        ``EventStreamLostError`` on loss; ``listen_with_resync`` survives one."""
        async for event in self.listen_events(
            exec_channel(user_id, graph_id, graph_exec_id)
        ):
            yield event

    async def listen_graph(
        self, user_id: str, graph_id: str
    ) -> AsyncGenerator[ExecutionEvent, None]:
        """Stream every event for every execution of ``graph_id``. Raises
        ``EventStreamLostError`` on loss; ``listen_with_resync`` survives one."""
        async for event in self.listen_events(graph_all_channel(user_id, graph_id)):
            yield event


# --------------------- KV Data Functions --------------------- #


async def get_execution_kv_data(user_id: str, key: str) -> Any | None:
    """
    Get key-value data for a user and key.

    Args:
        user_id: The id of the User.
        key: The key to retrieve data for.

    Returns:
        The data associated with the key, or None if not found.
    """
    kv_data = await AgentNodeExecutionKeyValueData.prisma().find_unique(
        where={"userId_key": {"userId": user_id, "key": key}}
    )
    return (
        type_utils.convert(kv_data.data, type[Any])
        if kv_data and kv_data.data
        else None
    )


async def set_execution_kv_data(
    user_id: str, node_exec_id: str, key: str, data: Any
) -> Any | None:
    """
    Set key-value data for a user and key.

    Args:
        user_id: The id of the User.
        node_exec_id: The id of the AgentNodeExecution.
        key: The key to store data under.
        data: The data to store.
    """
    resp = await AgentNodeExecutionKeyValueData.prisma().upsert(
        where={"userId_key": {"userId": user_id, "key": key}},
        data={
            "create": AgentNodeExecutionKeyValueDataCreateInput(
                userId=user_id,
                agentNodeExecutionId=node_exec_id,
                key=key,
                data=SafeJson(data) if data is not None else None,
            ),
            "update": {
                "agentNodeExecutionId": node_exec_id,
                "data": SafeJson(data) if data is not None else None,
            },
        },
    )
    return type_utils.convert(resp.data, type[Any]) if resp and resp.data else None


async def get_block_error_stats(
    start_time: datetime, end_time: datetime
) -> list[BlockErrorStats]:
    """Get block execution stats using efficient SQL aggregation."""

    query_template = """
    SELECT 
        n."agentBlockId" as block_id,
        COUNT(*) as total_executions,
        SUM(CASE WHEN ne."executionStatus" = 'FAILED' THEN 1 ELSE 0 END) as failed_executions
    FROM {schema_prefix}"AgentNodeExecution" ne
    JOIN {schema_prefix}"AgentNode" n ON ne."agentNodeId" = n.id
    WHERE ne."addedTime" >= $1::timestamp AND ne."addedTime" <= $2::timestamp
    GROUP BY n."agentBlockId"
    HAVING COUNT(*) >= 10
    """

    result = await query_raw_with_schema(query_template, start_time, end_time)

    # Convert to typed data structures
    return [
        BlockErrorStats(
            block_id=row["block_id"],
            total_executions=int(row["total_executions"]),
            failed_executions=int(row["failed_executions"]),
        )
        for row in result
    ]


async def update_graph_execution_share_status(
    execution_id: str,
    user_id: str,
    is_shared: bool,
    share_token: str | None,
    shared_at: datetime | None,
    shared_via: SharedVia | None = None,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    exact_scope: bool = False,
) -> None:
    """Update the sharing status of a graph execution.

    ``shared_via`` records the share provenance (USER = explicitly shared
    by the owner; CHAT_LINK = enabled as part of a chat session share)
    and drives cascade-revoke logic.  Defaults to ``USER`` when enabling
    a share without specifying, matching pre-chat-sharing behaviour.
    """
    if is_shared and shared_via is None:
        shared_via = SharedVia.USER

    where: AgentGraphExecutionWhereInput = {
        "id": execution_id,
        "userId": user_id,
    }
    if exact_scope:
        where["organizationId"] = organization_id
        where["teamId"] = team_id_restriction
    elif organization_id is not None:
        where["organizationId"] = organization_id
        if team_id_restriction is not None:
            where["teamId"] = team_id_restriction
    updated = await AgentGraphExecution.prisma().update_many(
        where=where,
        data={
            "isShared": is_shared,
            "shareToken": share_token,
            "sharedAt": shared_at,
            "sharedVia": shared_via if is_shared else None,
        },
    )
    if updated != 1:
        # The (id, userId) filter narrows the update to the owner — a
        # zero-row result means either the execution doesn't exist or
        # belongs to another user.  Surface as NotFoundError so the
        # route turns it into a uniform 404, matching the rest of the
        # share API's anti-enumeration posture.
        raise NotFoundError(f"Execution {execution_id} not found for user {user_id}")


async def get_graph_execution_by_share_token(
    share_token: str,
) -> SharedExecutionResponse | None:
    """Get a shared execution with limited public-safe data.

    Outputs are built exactly as the owner sees them (``GraphExecution.from_db``):
    moderation-cleared values, no INCOMPLETE node executions, queue-time order,
    and Output blocks whose value only lives in their ``Input`` rows.
    """
    execution = await AgentGraphExecution.prisma().find_first(
        where=live_execution_share(share_token),
        include={
            "AgentGraph": True,
            # The owner's filter and cap; the nodes are read once below.
            **graph_execution_include(
                [*get_io_block_ids(), *get_webhook_block_ids()],
                node_execution_include=EXECUTION_RESULT_INCLUDE_WITHOUT_NODE,
            ),
        },
    )

    if not execution:
        return None

    await attach_nodes_to_executions(execution.NodeExecutions or [])
    outputs = GraphExecution.from_db(execution).outputs

    return SharedExecutionResponse(
        id=execution.id,
        graph_name=(
            execution.AgentGraph.name
            if (execution.AgentGraph and execution.AgentGraph.name)
            else "Untitled Workflow"
        ),
        graph_description=(
            execution.AgentGraph.description if execution.AgentGraph else None
        ),
        status=ExecutionStatus(execution.executionStatus),
        created_at=execution.createdAt,
        outputs=outputs,
    )


async def attach_nodes_to_executions(
    executions: list[AgentNodeExecution], tx: Any | None = None
) -> None:
    """Give each execution its node, read once per node rather than per row.

    Rows that already carry their node keep it, so a caller whose include
    brought the node along is left alone.
    """
    missing = [node_exec for node_exec in executions if node_exec.Node is None]
    node_ids = list({node_exec.agentNodeId for node_exec in missing})
    if not node_ids:
        return
    nodes = {
        node.id: node
        for node in await AgentNode.prisma(tx).find_many(where={"id": {"in": node_ids}})
    }
    for node_exec in missing:
        node_exec.Node = nodes.get(node_exec.agentNodeId)


async def create_shared_execution_files(
    execution_id: str,
    share_token: str,
    user_id: str,
    outputs: CompletedBlockOutput,
) -> int:
    """Scan execution outputs for workspace files and create allowlist records.

    Only files belonging to the user's workspace are allowlisted — prevents
    cross-workspace file exposure via crafted outputs.

    Returns the number of records created.
    """
    file_ids = extract_workspace_file_ids(outputs)
    if not file_ids:
        return 0

    # Validate file IDs belong to the user's workspace
    workspace = await UserWorkspace.prisma().find_unique(where={"userId": user_id})
    if not workspace:
        return 0
    execution = await AgentGraphExecution.prisma().find_first(
        where={"id": execution_id, "userId": user_id, "isDeleted": False}
    )
    if execution is None:
        return 0

    owned_files = await UserWorkspaceFile.prisma().find_many(
        where={
            "id": {"in": list(file_ids)},
            "workspaceId": workspace.id,
            "organizationId": execution.organizationId,
            "teamId": execution.teamId,
            "scopeResolved": True,
            "isUserGlobalConfig": False,
            "isDeleted": False,
        }
    )
    owned_ids = {f.id for f in owned_files}

    created = 0
    for file_id in owned_ids:
        try:
            await SharedExecutionFile.prisma().create(
                data={
                    "executionId": execution_id,
                    "fileId": file_id,
                    "shareToken": share_token,
                }
            )
            created += 1
        except UniqueViolationError:
            logger.debug(
                f"Skipping shared file record for {file_id}: record already exists"
            )
        except ForeignKeyViolationError:
            logger.debug(
                f"Skipping shared file record for {file_id}: file does not exist"
            )
    return created


async def replace_execution_share(
    execution_id: str,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    *,
    is_shared: bool,
    share_token: str | None,
    shared_at: datetime | None,
    outputs: CompletedBlockOutput,
) -> None:
    if is_shared != (share_token is not None):
        raise ValueError("A shared execution requires a token")

    schema = get_database_schema()
    schema_prefix = f'"{schema}".' if schema != "public" else ""
    lock_query = cast(
        LiteralString,
        (
            f'SELECT "id" FROM {schema_prefix}"AgentGraphExecution" '
            'WHERE "id" = $1 AND "userId" = $2 '
            'AND "organizationId" IS NOT DISTINCT FROM $3 '
            'AND "teamId" IS NOT DISTINCT FROM $4 '
            'AND "isDeleted" = false FOR UPDATE'
        ),
    )

    async with transaction() as tx:
        locked = await tx.query_raw(
            lock_query,
            execution_id,
            user_id,
            organization_id,
            team_id,
        )
        if not locked:
            raise NotFoundError(
                f"Execution {execution_id} not found for user {user_id}"
            )

        await SharedExecutionFile.prisma(tx).delete_many(
            where={"executionId": execution_id}
        )
        updated = await AgentGraphExecution.prisma(tx).update_many(
            where={
                "id": execution_id,
                "userId": user_id,
                "organizationId": organization_id,
                "teamId": team_id,
                "isDeleted": False,
            },
            data={
                "isShared": is_shared,
                "shareToken": share_token,
                "sharedAt": shared_at,
                "sharedVia": SharedVia.USER if is_shared else None,
            },
        )
        if updated != 1:
            raise NotFoundError(
                f"Execution {execution_id} not found for user {user_id}"
            )
        if not is_shared:
            return

        file_ids = extract_workspace_file_ids(outputs)
        if not file_ids:
            return
        workspace = await UserWorkspace.prisma(tx).find_unique(
            where={"userId": user_id}
        )
        if not workspace:
            return
        owned_files = await UserWorkspaceFile.prisma(tx).find_many(
            where={
                "id": {"in": list(file_ids)},
                "workspaceId": workspace.id,
                "organizationId": organization_id,
                "teamId": team_id,
                "scopeResolved": True,
                "isUserGlobalConfig": False,
                "isDeleted": False,
            }
        )
        for file in owned_files:
            await SharedExecutionFile.prisma(tx).create(
                data={
                    "executionId": execution_id,
                    "fileId": file.id,
                    "shareToken": share_token,
                }
            )


async def delete_shared_execution_files(execution_id: str) -> int:
    """Delete all shared file records for an execution.

    Returns the number of records deleted.
    """
    result = await SharedExecutionFile.prisma().delete_many(
        where={"executionId": execution_id}
    )
    return result


@asynccontextmanager
async def shared_execution_file_access(share_token: str, file_id: str):
    """Hold the execution share row stable until download preparation completes."""
    schema = get_database_schema()
    schema_prefix = f'"{schema}".' if schema != "public" else ""
    lock_query = cast(
        LiteralString,
        f'SELECT "id" FROM {schema_prefix}"AgentGraphExecution" '
        'WHERE "shareToken" = $1 AND "isShared" = true '
        'AND "isDeleted" = false FOR SHARE',
    )
    async with transaction() as tx:
        locked = await tx.query_raw(lock_query, share_token)
        if not locked:
            yield None
            return
        execution_id = locked[0]["id"]
        record = await SharedExecutionFile.prisma(tx).find_first(
            where={
                "executionId": execution_id,
                "shareToken": share_token,
                "fileId": file_id,
                "Execution": {"is": live_execution_share(share_token)},
            }
        )
        if record is None:
            yield None
            return
        file = await UserWorkspaceFile.prisma(tx).find_first(
            where={"id": file_id, "isDeleted": False}
        )
        yield WorkspaceFileModel.from_db(file) if file is not None else None


async def get_frequently_executed_graphs(
    days_back: int = 30,
    min_executions: int = 10,
) -> list[dict]:
    """Get graphs that have been frequently executed for monitoring."""
    query_template = """
    SELECT DISTINCT 
        e."agentGraphId" as graph_id,
        e."userId" as user_id,
        COUNT(*) as execution_count
    FROM {schema_prefix}"AgentGraphExecution" e
    WHERE e."createdAt" >= $1::timestamp
        AND e."isDeleted" = false
        AND e."executionStatus" IN ('COMPLETED', 'FAILED', 'TERMINATED')
    GROUP BY e."agentGraphId", e."userId"
    HAVING COUNT(*) >= $2
    ORDER BY execution_count DESC
    """

    start_date = datetime.now(timezone.utc) - timedelta(days=days_back)
    result = await query_raw_with_schema(query_template, start_date, min_executions)

    return [
        {
            "graph_id": row["graph_id"],
            "user_id": row["user_id"],
            "execution_count": int(row["execution_count"]),
        }
        for row in result
    ]
