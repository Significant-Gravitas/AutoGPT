import asyncio
import copy
import logging
import os
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Coroutine
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import (
    AbstractContextManager,
    aclosing,
    asynccontextmanager,
    nullcontext,
)
from datetime import datetime, timedelta, timezone
from time import sleep
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Literal,
    Optional,
    TypeVar,
    cast,
)

import httpx
from pika.adapters.blocking_connection import BlockingChannel
from pika.spec import Basic, BasicProperties
from prometheus_client import Counter, Gauge, start_http_server
from redis.asyncio.lock import Lock as AsyncRedisLock
from sentry_sdk.api import capture_exception as _sentry_capture_exception
from sentry_sdk.api import flush as _sentry_flush
from sentry_sdk.api import get_current_scope as _sentry_get_current_scope
from sentry_sdk.tracing import Span

from backend.blocks import get_block, get_blocks
from backend.blocks._base import BlockSchema, InputBuffer, InputBufferFactory
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.mcp.block import MCPToolBlock
from backend.data import redis_client as redis
from backend.data.acting_for import acting_for
from backend.data.block import BlockInput, BlockOutput, BlockOutputEntry
from backend.data.db_accessors import (
    LiveResourceAccessGuard,
    LiveResourceAccessRevoked,
    experts_db,
)
from backend.data.dynamic_fields import parse_execution_output, sanitize_pin_name
from backend.data.entitlement_limits import platform_spend_refusal
from backend.data.execution import (
    STARTABLE_GRAPH_EXECUTION_STATUSES,
    TERMINAL_GRAPH_EXECUTION_STATUSES,
    ExecutionContext,
    ExecutionQueue,
    ExecutionStatus,
    GraphExecution,
    GraphExecutionEntry,
    GraphExecutionMeta,
    NodeExecutionEntry,
    NodeExecutionResult,
    NodesInputMasks,
)
from backend.data.graph import Link, Node
from backend.data.model import (
    APIKeyCredentials,
    Credentials,
    CredentialsMetaInput,
    GraphExecutionStats,
    NodeExecutionStats,
    OAuth2Credentials,
)
from backend.data.rabbitmq import (
    SyncRabbitMQ,
    declare_broadcast_queue,
    start_shared_queue_reaper,
)
from backend.data.redis_helpers import incr_with_ttl_sync
from backend.executor.cost_tracking import (
    drain_pending_cost_logs,
    log_system_credential_cost,
)
from backend.executor.run_credentials import read_run_credentials
from backend.integrations.codex.access import enforce_codex_access
from backend.integrations.credential_lease import (
    CredentialLease,
    iterate_with_credential_lease_guard,
)
from backend.integrations.credential_scope import (
    acting_only_as,
    credential_scope,
    usable_here,
)
from backend.integrations.credentials_store import (
    is_system_credential,
    provider_matches,
    retired_system_credential_message,
)
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.expert_connections import team_expert_actor
from backend.integrations.oauth.refresh_failure import CredentialsNeedReconnectError
from backend.monitoring.instrumentation import record_graph_run_completion
from backend.util import json, product_analytics, tracing
from backend.util.clients import (
    get_async_execution_event_bus,
    get_database_manager_async_client,
    get_database_manager_client,
    get_execution_event_bus,
)
from backend.util.decorator import (
    async_error_logged,
    async_time_measured,
    error_logged,
    time_measured,
)
from backend.util.exceptions import (
    BlockInputError,
    GraphNotFoundError,
    InsufficientBalanceError,
    ModerationError,
    NotFoundError,
    ScopeLocksBusyError,
    UserPaywalledError,
    get_execution_failure_reason,
)
from backend.util.file import clean_exec_files, remove_staged_copies_on_exit
from backend.util.llm.saturation import set_executor_id
from backend.util.logging import TruncatedLogger, configure_logging
from backend.util.process import AppProcess, freeze_startup_heap, set_service_name
from backend.util.retry import (
    continuous_retry,
    func_retry,
    send_rate_limited_discord_alert,
)
from backend.util.settings import Settings
from backend.util.type import ConversionError

from . import activity_events, billing, expert_posts
from .activity_status_generator import (
    INSUFFICIENT_BALANCE_GUIDANCE,
    generate_activity_status_for_execution,
)
from .auto_credentials import acquire_auto_credentials
from .automod.manager import automod_manager
from .cluster_lock import ClusterLock
from .nesting import sub_workflow_depth
from .node_tracing import (
    node_transaction,
    output_trace_headers,
    output_transaction,
    record_node_result,
)
from .simulator import (
    get_dry_run_credentials,
    prepare_dry_run,
    simulate_block,
    track_dry_run_block_cost,
)
from .utils import (
    GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
    GRAPH_EXECUTION_CANCEL_EXCHANGE,
    GRAPH_EXECUTION_DELAY_ROUTING_KEY,
    GRAPH_EXECUTION_EXCHANGE,
    GRAPH_EXECUTION_QUEUE_NAME,
    GRAPH_EXECUTION_ROUTING_KEY,
    LEGACY_GRAPH_EXECUTION_CANCEL_QUEUE_NAME,
    NODE_UNWIND_GRACE_SECONDS,
    CancelExecutionEvent,
    ExecutionOutputEntry,
    InputMismatchError,
    LogMetadata,
    NodeExecutionProgress,
    create_execution_queue_config,
    credentials_fit_field,
    validate_exec,
)

if TYPE_CHECKING:
    from backend.blocks._base import AnyBlockSchema
    from backend.data.db_manager import (
        DatabaseManagerAsyncClient,
        DatabaseManagerClient,
    )


_logger = logging.getLogger(__name__)
logger = TruncatedLogger(_logger, prefix="[GraphExecutor]")
settings = Settings()
T = TypeVar("T")


def _get_execution_credit_balance(
    db_client: "DatabaseManagerClient",
    graph_exec: GraphExecutionEntry,
) -> int:
    """Return the balance for the wallet billed by this execution."""
    organization_id = billing.billed_org_id(graph_exec.execution_context)
    if organization_id:
        return db_client.get_org_credits(org_id=organization_id)
    return db_client.get_credits(graph_exec.user_id)


def _has_live_execution_access(
    db_client: "DatabaseManagerClient", graph_exec: GraphExecutionEntry
) -> bool:
    return db_client.has_live_resource_access(
        graph_exec.user_id,
        graph_exec.execution_context.organization_id,
        graph_exec.execution_context.team_id,
        "execute",
    )


def _bind_persisted_execution_scope(
    graph_exec: GraphExecutionEntry,
    exec_meta: GraphExecutionMeta,
) -> bool:
    if (
        graph_exec.graph_exec_id != exec_meta.id
        or graph_exec.user_id != exec_meta.user_id
        or graph_exec.graph_id != exec_meta.graph_id
        or graph_exec.graph_version != exec_meta.graph_version
    ):
        return False

    graph_exec.execution_context = graph_exec.execution_context.model_copy(
        update={
            "user_id": exec_meta.user_id,
            "graph_id": exec_meta.graph_id,
            "graph_exec_id": exec_meta.id,
            "graph_version": exec_meta.graph_version,
            "organization_id": exec_meta.organization_id,
            "team_id": exec_meta.team_id,
        }
    )
    return True


async def _run_with_execution_access(
    graph_exec: GraphExecutionEntry,
    action: Callable[["DatabaseManagerAsyncClient"], Awaitable[T]],
) -> T:
    db_client = get_db_async_client()
    guard = LiveResourceAccessGuard(
        db_client,
        graph_exec.user_id,
        graph_exec.execution_context.organization_id,
        graph_exec.execution_context.team_id,
        "execute",
    )
    await guard.validate()
    return await guard.run(action(db_client))


async def _moderate_execution_inputs(
    graph_exec: GraphExecutionEntry,
) -> ModerationError | None:
    return await _run_with_execution_access(
        graph_exec,
        lambda db_client: automod_manager.moderate_graph_execution_inputs(
            db_client=db_client,
            graph_exec=graph_exec,
        ),
    )


async def _moderate_execution_outputs(
    graph_exec: GraphExecutionEntry,
) -> ModerationError | None:
    return await _run_with_execution_access(
        graph_exec,
        lambda db_client: automod_manager.moderate_graph_execution_outputs(
            db_client=db_client,
            graph_exec_id=graph_exec.graph_exec_id,
            user_id=graph_exec.user_id,
            graph_id=graph_exec.graph_id,
        ),
    )


async def _generate_execution_activity(
    graph_exec: GraphExecutionEntry,
    execution_stats: GraphExecutionStats,
    execution_status: ExecutionStatus,
):
    return await _run_with_execution_access(
        graph_exec,
        lambda db_client: generate_activity_status_for_execution(
            graph_exec_id=graph_exec.graph_exec_id,
            graph_id=graph_exec.graph_id,
            graph_version=graph_exec.graph_version,
            execution_stats=execution_stats,
            db_client=db_client,
            user_id=graph_exec.user_id,
            execution_status=execution_status,
        ),
    )


def _handle_completion_communications(
    db_client: "DatabaseManagerClient",
    graph_exec: GraphExecutionEntry,
    execution_status: ExecutionStatus,
    execution_stats: GraphExecutionStats,
    execution_meta: GraphExecutionMeta,
) -> bool:
    """The run's completion posts. A run whose user no longer has access where
    it ran posts nothing; otherwise the expert's thread post and the activity
    entry name the run's scope, so each is checked in the call that writes it
    and refused if that access ended in between (`backend.data.scoped_writes`).
    A refusal stops the rest, the analytics event included, as when access is
    gone before the first: False either way.
    """
    if not _has_live_execution_access(db_client, graph_exec):
        return False
    try:
        with _acting_for_the_run(graph_exec.user_id, graph_exec.execution_context):
            expert_posts.handle_expert_run_post(
                db_client, graph_exec, execution_status, execution_stats
            )
            activity_events.handle_run_completed(
                db_client, graph_exec, execution_meta, execution_stats
            )
    except LiveResourceAccessRevoked:
        return False
    product_analytics.handle_run_finished(graph_exec, execution_meta, execution_stats)
    return True


def _acting_for_the_run(
    user_id: str, context: ExecutionContext
) -> AbstractContextManager[None]:
    """The run's scope, sent with the writes made for it: each is checked in
    its call against *user_id*'s access there, and refused
    (`LiveResourceAccessRevoked`) once it is gone. The run's close-out writes,
    its final status, stats and refunds, are sent without it."""
    return acting_for(user_id, context.organization_id, context.team_id, "execute")


def _stored_run(
    db_client: "DatabaseManagerClient",
    graph_exec: GraphExecutionEntry,
) -> GraphExecution | None:
    """The run as it is stored now, without its node executions."""
    return db_client.get_graph_execution(
        user_id=graph_exec.user_id,
        execution_id=graph_exec.graph_exec_id,
        include_node_executions=False,
    )


def _write_the_final_state(
    db_client: "DatabaseManagerClient",
    graph_exec: GraphExecutionEntry,
    status: ExecutionStatus,
    stats: GraphExecutionStats,
) -> bool:
    """Write the run's final status and stats, and broadcast them. Returns
    whether the write was applied.

    A stop that ended the run first left it TERMINATED, which this write can't
    follow, so the write publishes nothing. The stop publishes on its own
    connection, so its TERMINATED can reach a page before this executor's
    RUNNING. The stored terminal state is then broadcast again, after RUNNING
    on this executor's own bus.
    """
    if update_graph_execution_state(
        db_client=db_client,
        graph_exec_id=graph_exec.graph_exec_id,
        status=status,
        stats=stats,
    ):
        return True
    stored = _stored_run(db_client, graph_exec)
    if stored is not None and stored.status in TERMINAL_GRAPH_EXECUTION_STATUSES:
        send_execution_update(stored)
    return False


RUN_OUTSIDE_ITS_ORG_ERROR = (
    "This run was stopped because it was queued in an organization or team "
    "you aren't a member of."
)


def _in_the_runners_org(
    db_client: "DatabaseManagerClient",
    graph_exec: GraphExecutionEntry,
) -> bool:
    """Whether the run is queued in an org (and team) its user belongs to.

    ``add_graph_execution`` makes sure of that when it creates a run, so this
    only fails for a run queued before it did, or one whose user has left the
    org or team since it was created, resumed runs included. Such a run is
    stopped rather than moved, since it may already have started there.
    Expert runs keep their own tenancy.
    """
    context = graph_exec.execution_context
    if context.expert_id or not context.organization_id:
        return True
    organization_id, team_id = db_client.resolve_member_tenancy(
        graph_exec.user_id, context.organization_id, context.team_id
    )
    return (organization_id, team_id) == (context.organization_id, context.team_id)


def _stop_outside_its_org(
    db_client: "DatabaseManagerClient",
    graph_exec: GraphExecutionEntry,
    exec_meta: GraphExecutionMeta,
    exec_stats: GraphExecutionStats,
    log_metadata: LogMetadata,
) -> None:
    """Fail a run that failed ``_in_the_runners_org`` before it runs any
    further, keeping the record of what it has already done.

    The run's FAILED write fails its running nodes too
    (``update_graph_execution_stats`` cascades). The ones still waiting are
    failed here first, so a stop cut short in between leaves the run running,
    to be picked up and stopped again. Once the run has failed, it's recorded
    in the user's activity and analytics like any other failed run."""
    log_metadata.warning(
        f"Stopped graph execution #{graph_exec.graph_exec_id}: it was queued "
        "in an org or team its user doesn't belong to."
    )
    for node_exec in db_client.get_node_executions(
        graph_exec.graph_exec_id,
        statuses=[ExecutionStatus.QUEUED, ExecutionStatus.REVIEW],
    ):
        update_node_execution_status(
            db_client=db_client,
            exec_id=node_exec.node_exec_id,
            status=ExecutionStatus.FAILED,
        )
    exec_stats.error = RUN_OUTSIDE_ITS_ORG_ERROR
    if not _write_the_final_state(
        db_client, graph_exec, ExecutionStatus.FAILED, exec_stats
    ):
        return
    exec_meta.status = ExecutionStatus.FAILED
    activity_events.handle_run_completed(db_client, graph_exec, exec_meta, exec_stats)
    product_analytics.handle_run_finished(graph_exec, exec_meta, exec_stats)


def _record_execution_failure(
    execution_stats: GraphExecutionStats,
    error: BaseException,
) -> None:
    """Record an error without erasing a trusted reason promoted by a node.

    Precedence is deliberately asymmetric between the two fields:

    ``error`` always reflects the *latest* failure, so the message a user sees
    describes what actually terminated the run.

    ``failure_reason`` is *sticky*: once a typed failure
    (:class:`InsufficientBalanceError` or :class:`UserPaywalledError`) has been
    promoted from a node via :func:`_propagate_node_failure`, a later untyped
    error cannot clear it.
    An exhausted wallet is the root cause of whatever fails next, and losing
    that reason would send the run back to LLM analysis — the exact cost this
    module exists to avoid. Only another typed classification may replace it.

    The trade-off: when a run hits a credit failure *and* a later unrelated
    typed-less terminal error, the deterministic summary attributes the run to
    the credit failure while ``error`` names the later one. That is intended;
    the credit condition is the actionable one for the user.
    """
    if failure_reason := get_execution_failure_reason(error):
        execution_stats.failure_reason = failure_reason
    execution_stats.error = str(error) or type(error).__name__


# Terminal conditions the platform already understands. Anything outside this
# set is treated as an unexpected failure and pages via Discord, so a known
# business outcome left out of it produces a spurious "Unknown Graph Execution
# Error" alert with a stack trace. A run one of these ends bills the requests
# it cuts off mid-call, as a stop does (see _cleanup_graph_execution).
KNOWN_GRAPH_EXECUTION_ERRORS = (
    InsufficientBalanceError,
    ModerationError,
    UserPaywalledError,
)

# What a node says when a change kept its scope's locks held through every try
# of its pre-flight charge (`BUSY_ANSWER_ATTEMPTS` in backend.util.service).
# The spend held up never happens, so the run can simply be started again.
LOCKS_HELD_AT_BILLING = (
    "This step didn't start because a change to this workspace was still being "
    "saved. Run the workflow again."
)

# The statuses a node skipped for missing optional credentials goes through.
# It never runs, but COMPLETED can only be reached from RUNNING
# (VALID_STATUS_TRANSITIONS); a direct QUEUED -> COMPLETED write is rejected
# and leaves the node QUEUED after its run has finished.
SKIPPED_NODE_STATUSES = (ExecutionStatus.RUNNING, ExecutionStatus.COMPLETED)

# Rows charged on their first dispatch: the charge precedes the RUNNING write,
# and a block parks itself in REVIEW mid-run. A resume or a redelivery after a
# pod died dispatches them without a second charge; gaps: #15327, Known limits.
BILLED_REDISPATCH_STATUSES = (ExecutionStatus.REVIEW, ExecutionStatus.RUNNING)

# The most nodes one node output registers at once. Each registration makes
# several database-manager calls, and a graph may wire one output into any
# number of nodes.
MAX_SINKS_REGISTERED_AT_ONCE = 8


def _propagate_node_failure(
    graph_stats: GraphExecutionStats,
    node_error: BaseException,
) -> None:
    """Promote only trusted, typed node failures to graph-level stats."""
    if get_execution_failure_reason(node_error):
        _record_execution_failure(graph_stats, node_error)


active_runs_gauge = Gauge(
    "execution_manager_active_runs", "Number of active graph runs"
)
pool_size_gauge = Gauge(
    "execution_manager_pool_size", "Maximum number of graph workers"
)
utilization_gauge = Gauge(
    "execution_manager_utilization_ratio",
    "Ratio of active graph runs to max graph workers",
)
# A run's access, read once more after its last step, that couldn't be read:
# the run ends as it would have, since each output was checked as it was
# written. Counted, and logged at error, so a lasting fault shows.
final_access_reads_failed = Counter(
    "execution_manager_final_access_reads_failed",
    "Reads of a run's access after its last step that failed, so the run "
    "ended as it would have",
)


# Thread-local storage for ExecutionProcessor instances
_tls = threading.local()


def init_worker():
    """Initialize ExecutionProcessor instance in thread-local storage"""
    _tls.processor = ExecutionProcessor()
    _tls.processor.on_graph_executor_start()


def execute_graph(
    graph_exec_entry: "GraphExecutionEntry",
    cancel_event: threading.Event,
    cluster_lock: ClusterLock,
):
    """Execute graph using thread-local ExecutionProcessor instance"""
    # Each run keeps its state on a copy of its own, sharing the thread's loops.
    processor: ExecutionProcessor = copy.copy(_tls.processor)
    try:
        return processor.on_graph_execution(
            graph_exec_entry, cancel_event, cluster_lock
        )
    finally:
        # Until this returns, the run holds this worker and its owner's share
        processor.wait_for_nodes_to_end(cluster_lock)


# How often a worker held for a stopped node that hasn't ended says so again
STOPPED_NODE_WARNING_SECONDS = 600


async def _finish_despite_cancel(work: Awaitable[T]) -> T:
    """Await ``work`` to its end even if the caller is cancelled meanwhile,
    any number of times, then re-raise the cancel. A failure of ``work``
    itself wins over the cancel, since it is the more useful error to
    surface."""
    task = asyncio.ensure_future(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        task.result()
        raise


# How long a run waits on an AutoMod check before giving up on it.
MODERATION_WAIT_SECONDS = 30.0
# How long a run that moderation stopped waits for its nodes to be failed.
MODERATION_NODE_UPDATE_SECONDS = 30.0


def _await_moderation(
    moderation: Coroutine[Any, Any, ModerationError | None],
    loop: asyncio.AbstractEventLoop,
    *,
    moderation_type: Literal["input", "output"],
    graph_exec: GraphExecutionEntry,
    log_metadata: LogMetadata,
) -> None:
    """Run an AutoMod check on *loop* and fail the run if it refuses it.

    The wait bounds the check alone. A check that outlasts it is cancelled and
    counts as AutoMod failing, so the run only goes on without it when
    ``automod_fail_open`` is set. A refused run has its nodes failed and
    masked, with a bound of their own, before the refusal is raised, so the
    time those writes take can't turn a refusal into a timeout.
    With AutoMod off there is nothing to wait for, so the check is not run.
    """
    if not automod_manager.config.enabled:
        moderation.close()
        return
    future = asyncio.run_coroutine_threadsafe(moderation, loop)
    try:
        refusal = future.result(timeout=MODERATION_WAIT_SECONDS)
    except TimeoutError:
        future.cancel()
        fail_open = automod_manager.config.fail_open
        log_metadata.warning(
            f"{moderation_type.capitalize()} moderation timed out for graph "
            f"execution {graph_exec.graph_exec_id}; "
            + ("continuing without it" if fail_open else "failing the execution")
        )
        if fail_open:
            return
        refusal = ModerationError(
            message=(
                f"Execution failed due to {moderation_type} content moderation error"
            ),
            user_id=graph_exec.user_id,
            graph_exec_id=graph_exec.graph_exec_id,
            moderation_type=moderation_type,
        )
    if refusal is None:
        return
    _fail_nodes_for_moderation(
        loop, graph_exec, moderation_type, refusal.content_id, log_metadata
    )
    raise refusal


def _fail_nodes_for_moderation(
    loop: asyncio.AbstractEventLoop,
    graph_exec: GraphExecutionEntry,
    moderation_type: Literal["input", "output"],
    content_id: str | None,
    log_metadata: LogMetadata,
) -> None:
    """Fail and mask the run's nodes as a refused check of this kind does. At
    the input check the run fails before its queue is filled, so nothing would
    ever run its nodes, and they would otherwise stay queued in a failed run; at
    the output check, the completed nodes whose outputs were refused or went
    unchecked. The run fails whether or not this finishes in time."""
    update = asyncio.run_coroutine_threadsafe(
        automod_manager.update_failed_nodes_for_moderation(
            get_db_async_client(), graph_exec.graph_exec_id, moderation_type, content_id
        ),
        loop,
    )
    try:
        update.result(timeout=MODERATION_NODE_UPDATE_SECONDS)
    except Exception as e:
        update.cancel()
        log_metadata.error(
            f"Could not fail the nodes of graph execution {graph_exec.graph_exec_id} "
            f"after its {moderation_type} moderation refused it: {e!r}"
        )


def _drop_unused_credentials(node: Node, inputs: BlockInput) -> BlockInput:
    """Remove optional credential metadata that the selected discriminator does
    not use before schema validation. Empty or stale objects would otherwise
    fail their nested credential schema before the executor can ignore them.
    Returns the values it removed."""
    dropped: BlockInput = {}
    input_schema = getattr(node.block, "input_schema", None)
    if input_schema is None:  # an unknown block; validation reports it
        return dropped
    input_model = cast(type[BlockSchema], input_schema)
    required_fields = input_model.get_required_fields()
    for field_name, field_info in input_model.get_credentials_fields_info().items():
        if not field_info.discriminator or field_name in required_fields:
            continue
        discriminator_value = inputs.get(
            field_info.discriminator,
            node.input_default.get(field_info.discriminator),
        )
        try:
            unused = not field_info.requires_credentials(discriminator_value)
        except TypeError:  # an unhashable linked value: validation reports it
            continue
        if unused:
            if field_name in inputs:
                dropped[field_name] = inputs[field_name]
            inputs[field_name] = None
    return dropped


def _validate_queued_input(
    node: Node, data: BlockInput, dry_run: bool, resolve_input: bool = True
) -> tuple[BlockInput | None, str, str | None]:
    """Validate a node's input as `execute_node` will: returns the data to
    queue, the message, and the input error the node is queued to fail with.
    Missing input returns no data, so the node keeps waiting. Credentials the
    node doesn't use are dropped only to validate: the queued data keeps them,
    since a static link passes them on to the node's other executions."""
    present = set(data)
    dropped = _drop_unused_credentials(node, data)
    added = set(data) - present
    # A linked pin that hasn't arrived yet stays absent, so the node waits.
    for name in added & {link.sink_name for link in node.input_links}:
        del data[name]
    input_error = None
    try:
        valid, msg = validate_exec(
            node,
            data,
            resolve_input=resolve_input,
            dry_run=dry_run,
            raise_on_mismatch=True,
        )
    except InputMismatchError as e:
        valid, msg, input_error = e.data, e.log_message, str(e)
    if valid is not None:
        for name in added:
            valid.pop(name, None)
        valid.update(dropped)
    return valid, msg, input_error


def _for_the_log(error: BaseException) -> str:
    """What a failed node's log line says: its error, except that an input the
    node can't use is named without the value its error quotes."""
    cause = error.__cause__
    if isinstance(cause, InputMismatchError):
        return cause.log_message
    if isinstance(cause, ConversionError):
        named = f"input `{cause.field}`" if cause.field else "an input"
        return f"{named} can't be converted"
    return str(error)


async def execute_node(
    node: Node,
    data: NodeExecutionEntry,
    execution_processor: "ExecutionProcessor",
    execution_stats: NodeExecutionStats | None = None,
    nodes_input_masks: Optional[NodesInputMasks] = None,
    nodes_to_skip: Optional[set[str]] = None,
) -> BlockOutput:
    context = data.execution_context
    actor = await team_expert_actor(
        data.user_id, context.expert_id, only=context.only_connections
    )
    with credential_scope(context.organization_id), acting_only_as(actor):
        iterator = _execute_node_authorized(
            node,
            data,
            execution_processor,
            execution_stats,
            nodes_input_masks,
            nodes_to_skip,
        )
        try:
            async for output in iterator:
                yield output
        finally:
            await iterator.aclose()


async def _execute_node_authorized(
    node: Node,
    data: NodeExecutionEntry,
    execution_processor: "ExecutionProcessor",
    execution_stats: NodeExecutionStats | None = None,
    nodes_input_masks: Optional[NodesInputMasks] = None,
    nodes_to_skip: Optional[set[str]] = None,
) -> BlockOutput:
    """
    Execute a node in the graph. This will trigger a block execution on a node,
    persist the execution result, and return the subsequent node to be executed.

    Args:
        db_client: The client to send execution updates to the server.
        creds_manager: The manager to acquire and release credentials.
        data: The execution data for executing the current node.
        execution_stats: The execution statistics to be updated.

    Returns:
        The subsequent node to be enqueued, or None if there is no subsequent node.
    """
    user_id = data.user_id
    graph_exec_id = data.graph_exec_id
    graph_id = data.graph_id
    graph_version = data.graph_version
    node_exec_id = data.node_exec_id
    node_id = data.node_id
    # A run keeps its stats on the instance, so it gets one of its own.
    node_block = node.new_block()
    execution_context = data.execution_context
    creds_manager = execution_processor.creds_manager.scoped(
        execution_context.organization_id
    )

    log_metadata = LogMetadata(
        logger=_logger,
        user_id=user_id,
        graph_eid=graph_exec_id,
        graph_id=graph_id,
        node_eid=node_exec_id,
        node_id=node_id,
        block_name=node_block.name,
    )

    if node_block.disabled:
        raise ValueError(node_block.disabled_message())

    input_model = cast(type[BlockSchema], node_block.input_schema)
    credential_fields_info = input_model.get_credentials_fields_info()
    required_credential_fields = input_model.get_required_fields()
    _drop_unused_credentials(node, data.inputs)

    # Sanity check: validate the execution input. A value the node can't use
    # is raised, not yielded, so the node ends FAILED with the input error.
    try:
        input_data, error = validate_exec(
            node,
            data.inputs,
            resolve_input=False,
            dry_run=execution_context.dry_run,
            raise_on_mismatch=True,
        )
    except InputMismatchError as e:
        log_metadata.warning(f"Failing node, input it can't use: {e.log_message}")
        raise BlockInputError(
            message=str(e), block_name=node_block.name, block_id=node_block.id
        ) from e
    if input_data is None:
        log_metadata.warning(f"Skip execution, input validation error: {error}")
        yield "error", error
        return

    # Re-shape the input data for agent block.
    # AgentExecutorBlock specially separate the node input_data & its input_default.
    if isinstance(node_block, AgentExecutorBlock):
        _input_data = AgentExecutorBlock.Input(**node.input_default)
        _input_data.inputs = input_data
        # Like user_id, the masks are the run's own: a mask saved on the node
        # would rewrite the sub-graph's inputs behind every check that reads it.
        _input_data.nodes_input_masks = nodes_input_masks
        _input_data.user_id = user_id
        input_data = _input_data.model_dump()
    elif isinstance(node_block, MCPToolBlock):
        _mcp_input = dict(node.input_default)
        # Read from the per-node masks, not input_data: tool arguments share
        # input_data's namespace and a tool may declare its own `credentials`.
        if run_credentials := ((nodes_input_masks or {}).get(node_id) or {}).get(
            "credentials"
        ):
            _mcp_input["credentials"] = run_credentials
        _mcp_data = MCPToolBlock.Input(**_mcp_input)
        # Dynamic tool fields are flattened to top-level by validate_exec
        # (via get_input_defaults). Collect them back into tool_arguments.
        tool_schema = _mcp_data.tool_input_schema
        tool_props = set(tool_schema.get("properties", {}).keys())
        merged_args = {**_mcp_data.tool_arguments}
        for key in tool_props:
            if key in input_data:
                merged_args[key] = input_data[key]
        # A link into `tool_arguments` beats a saved value, unless the tool declares
        # its own; without one, this is the saved dict the Orchestrator re-enqueues.
        if "tool_arguments" not in tool_props and any(
            sanitize_pin_name(link.sink_name) == "tool_arguments"
            for link in node.input_links
        ):
            merged_args.update(input_data.get("tool_arguments") or {})
        _mcp_data.tool_arguments = merged_args
        input_data = _mcp_data.model_dump()
    data.inputs = input_data

    # Execute the node
    input_size = len(json.dumps(input_data))

    # Create node-specific execution context to avoid race conditions
    # (multiple nodes can execute concurrently and would otherwise mutate shared state)
    execution_context = execution_context.model_copy(
        update={"node_id": node_id, "node_exec_id": node_exec_id}
    )

    # Inject extra execution arguments for the blocks via kwargs
    # Keep individual kwargs for backwards compatibility with existing blocks
    extra_exec_kwargs: dict = {
        "graph_id": graph_id,
        "graph_version": graph_version,
        "node_id": node_id,
        "graph_exec_id": graph_exec_id,
        "node_exec_id": node_exec_id,
        "user_id": user_id,
        "execution_context": execution_context,
        "execution_processor": execution_processor,
        "nodes_to_skip": nodes_to_skip or set(),
        # A named argument of Block._execute, never passed on to run(): a step
        # dispatched again from REVIEW is held to its stored review, and so is
        # one dispatched again from RUNNING, since the step is marked RUNNING
        # before the block reads that review and a crash can fall in between.
        # A review that can't be read fails the step rather than running it
        # unreviewed, even a RUNNING replay that never paused: fail closed.
        "resumed_from_review": data.redispatched_from
        in (ExecutionStatus.REVIEW, ExecutionStatus.RUNNING),
    }

    # For special blocks in dry-run, prepare_dry_run returns a (possibly
    # modified) copy of input_data so the block executes for real.  For all
    # other blocks it returns None -> use LLM simulator.
    # OrchestratorBlock uses the platform's simulation model + OpenRouter key
    # so no user credentials are needed.
    _dry_run_input: dict[str, Any] | None = None
    if execution_context.dry_run:
        _dry_run_input = prepare_dry_run(node_block, input_data)
    if _dry_run_input is not None:
        input_data = _dry_run_input

    # Check for dry-run platform credentials (OrchestratorBlock uses the
    # platform's OpenRouter key instead of user credentials).
    _dry_run_creds = get_dry_run_credentials(input_data) if _dry_run_input else None
    # The dry run simulates every other block, which never uses its credentials;
    # its pre-run check drops credential errors for the same reason.
    simulate = execution_context.dry_run and _dry_run_input is None
    # A dry run skips credits, so a block it runs for real on the platform's
    # key is bounded by the user's allowance instead.
    if _dry_run_creds is not None and (
        refusal := await platform_spend_refusal(
            user_id, execution_context.organization_id, surface="block"
        )
    ):
        log_metadata.warning(f"Dry-run block not run: {refusal}")
        yield "error", refusal
        return

    # Last-minute fetch credentials. OAuth credentials come with a system-wide lease
    # that stops them being refreshed or replaced during execution. ⚠️ This means
    # an OAuth credential can only be used by one (running) block at a time;
    # simultaneous execution of blocks using the same one is not supported.
    credential_leases: dict[str, CredentialLease] = {}
    runtime_credential_leases: dict[str, CredentialLease] = {}
    expert_allowed_credentials: set[str] | None = None

    log_metadata.debug("Executed node with input", input=json.dumps(input_data))

    try:
        # Handle regular credentials fields
        for field_name, input_type in input_model.get_credentials_fields().items():
            field_info = credential_fields_info[field_name]
            if (
                field_info.discriminator
                and field_name not in required_credential_fields
                and not field_info.requires_credentials(
                    input_data.get(
                        field_info.discriminator,
                        node.input_default.get(field_info.discriminator),
                    )
                )
            ):
                input_data[field_name] = None
                continue

            # Dry-run platform credentials bypass the credential store.
            # Keep the existing credential metadata so _execute's input_schema(**...)
            # doesn't fail on the required field.  If no metadata is present,
            # synthesize a minimal placeholder from the platform credentials.
            if _dry_run_creds is not None:
                if input_data.get(field_name) is None:
                    input_data[field_name] = {
                        "id": _dry_run_creds.id,
                        "provider": _dry_run_creds.provider,
                        "type": _dry_run_creds.type,
                        "title": _dry_run_creds.title,
                    }
                extra_exec_kwargs[field_name] = _dry_run_creds
                continue

            field_value = input_data.get(field_name)

            if not field_value or (
                isinstance(field_value, dict) and not field_value.get("id")
            ):
                # No credentials configured — nullify so JSON schema validation
                # doesn't choke on the empty default `{}`.
                input_data[field_name] = None
                continue  # Block runs without credentials

            credentials_meta = input_type(**field_value)
            field_info = credential_fields_info[field_name]
            # A simulated step never runs the block, so it never uses the key.
            if not simulate and not credentials_fit_field(credentials_meta, field_info):
                raise ValueError(
                    f"Credentials #{credentials_meta.id} in field '{field_name}' are "
                    "not of a provider and type this block takes."
                )
            if retired := retired_system_credential_message(credentials_meta.id):
                if simulate:
                    # A simulated block never uses its key.
                    input_data[field_name] = None
                    continue
                # A run created before a platform key was retired, then
                # resumed, skipped the validation that explains it.
                raise ValueError(retired)
            # An expert run uses only the credentials granted to it.
            if execution_context.expert_id is not None and not is_system_credential(
                credentials_meta.id
            ):
                if expert_allowed_credentials is None:
                    expert_allowed_credentials = usable_here(
                        await experts_db().expert_allowed_credential_ids(
                            user_id, execution_context.expert_id
                        )
                    )
                if credentials_meta.id not in expert_allowed_credentials:
                    raise ValueError(
                        f"Credentials #{credentials_meta.id} in field "
                        f"'{field_name}' have not been granted to this expert. "
                        f"Grant them on the expert's Integrations page."
                    )
            # Write normalized values back so JSON schema validation also passes
            # (model_validator may have fixed legacy formats like "ProviderName.MCP")
            input_data[field_name] = credentials_meta.model_dump(mode="json")
            # A person's run reads their own store first, then a team's or the
            # organization's connection they may use there.
            if field_info.credential_reference_only:
                credentials, read_key = await read_run_credentials(
                    lambda manager, key: _get_reference(
                        manager, key, credentials_meta.id
                    ),
                    creds_manager,
                    user_id=user_id,
                    organization_id=execution_context.organization_id,
                    credentials_id=credentials_meta.id,
                )
                if read_key != user_id:
                    input_data[field_name] = _untitled(credentials_meta)
                if not (
                    provider_matches(
                        credentials.provider,
                        credentials_meta.provider,
                    )
                    and credentials.type == credentials_meta.type
                ):
                    raise ValueError(
                        f"Credentials #{credentials_meta.id} for user "
                        f"#{user_id} not found"
                    )
                if provider_matches(credentials.provider, "codex"):
                    await enforce_codex_access(user_id)
                continue
            try:
                (credentials, lease), read_key = await read_run_credentials(
                    lambda manager, key: _get_node_credentials(
                        manager, key, credentials_meta
                    ),
                    creds_manager,
                    user_id=user_id,
                    organization_id=execution_context.organization_id,
                    credentials_id=credentials_meta.id,
                )
            except ValueError:
                # Credential was deleted or doesn't exist.
                # If the field has a default, or the step is simulated, run without.
                field = input_model.model_fields[field_name]
                if simulate or (not field.is_required() and field.default is not None):
                    log_metadata.warning(
                        f"Credentials #{credentials_meta.id} not found, "
                        "running without (field has default)"
                    )
                    input_data[field_name] = None
                    continue
                raise
            if read_key != user_id:
                # A team's or the organization's: its title stays out of the
                # run's record.
                input_data[field_name] = _untitled(credentials_meta)
            if lease is not None:
                credential_leases[field_name] = lease
            if not (
                provider_matches(
                    credentials.provider,
                    credentials_meta.provider,
                )
                and credentials.type == credentials_meta.type
            ):
                raise ValueError(
                    f"Credentials #{credentials_meta.id} for user "
                    f"#{user_id} not found"
                )
            if (
                not simulate
                and isinstance(credentials, APIKeyCredentials)
                and credentials.is_expired()
            ):
                # Outside the `except ValueError` above, so a field with a
                # default can't fall back to running without the key.
                raise credentials.expired_error(execution_context.user_timezone)
            if provider_matches(credentials.provider, "codex"):
                await enforce_codex_access(user_id)
            extra_exec_kwargs[field_name] = credentials
            if lease is not None and _uses_provider_runtime(lease):
                runtime_credential_leases[field_name] = lease

        # Handle auto-generated credentials (e.g., from GoogleDriveFileInput)
        auto_extra_kwargs, auto_leases = await acquire_auto_credentials(
            input_model=input_model,
            input_data=input_data,
            creds_manager=creds_manager,
            user_id=user_id,
            expert_id=execution_context.expert_id,
            organization_id=execution_context.organization_id,
        )
        extra_exec_kwargs.update(auto_extra_kwargs)
    except BaseException:
        await _release_credential_leases(list(credential_leases.values()), log_metadata)
        raise

    if runtime_credential_leases:
        extra_exec_kwargs["credential_leases"] = runtime_credential_leases

    output_size = 0

    # sentry tracking nonsense to get user counts for blocks because isolation scopes don't work :(
    scope = _sentry_get_current_scope()

    # save the tags
    original_user = scope._user
    original_tags = dict(scope._tags) if scope._tags else {}
    # Set user ID for error tracking
    scope.set_user({"id": user_id})

    scope.set_tag("graph_id", graph_id)
    scope.set_tag("node_id", node_id)
    scope.set_tag("block_name", node_block.name)
    scope.set_tag("block_id", node_block.id)
    for k, v in execution_context.model_dump().items():
        scope.set_tag(f"execution_context.{k}", v)

    try:
        if simulate:
            block_iter = simulate_block(
                node_block,
                input_data,
                user_id=user_id,
                org_id=execution_context.organization_id,
            )
        else:
            if restore := _buffer_factory(data):
                extra_exec_kwargs["input_buffer"] = (
                    await execution_processor.input_buffer(data, restore)
                )
            block_iter = node_block.execute(input_data, **extra_exec_kwargs)

        async for output_name, output_data in iterate_with_credential_lease_guard(
            block_iter,
            [*credential_leases.values(), *auto_leases],
        ):
            output_data = json.to_dict(output_data)
            output_size += len(json.dumps(output_data))
            log_metadata.debug("Node produced output", **{output_name: output_data})
            yield output_name, output_data
    except Exception as ex:
        # Only capture unexpected errors to Sentry, not user-caused ones.
        # Most ValueError subclasses here are expected (BlockExecutionError,
        # InsufficientBalanceError, plain ValueError for auth/disabled blocks, etc.)
        # but NotFoundError/GraphNotFoundError could indicate real platform issues.
        is_expected = isinstance(ex, ValueError) and not isinstance(
            ex, (NotFoundError, GraphNotFoundError)
        )
        if not is_expected:
            _sentry_capture_exception(error=ex, scope=scope)
            _sentry_flush()
        # Re-raise to maintain normal error flow
        raise
    finally:
        # Stats and the Sentry scope first: the node is billed on the stats, and a
        # second cancel landing in one of the awaits below would skip both.
        if execution_stats is not None:
            execution_stats += node_block.execution_stats
            execution_stats.input_size = input_size
            execution_stats.output_size = output_size
        scope._user = original_user
        scope._tags = original_tags

        # Ensure all credentials are released even if execution fails
        await _release_credential_leases(list(credential_leases.values()), log_metadata)
        await _release_credential_leases(auto_leases, log_metadata)

        if _dry_run_creds is not None:
            await track_dry_run_block_cost(
                node_block.execution_stats,
                user_id=user_id,
                model=node_block.with_retired_models_replaced(
                    input_data, node_block.execution_stats.resolved_model
                ).get("model"),
                org_id=execution_context.organization_id,
            )


async def _get_node_credentials(
    creds_manager: IntegrationCredentialsManager,
    user_id: str,
    credentials_meta: CredentialsMetaInput,
) -> tuple[Credentials, CredentialLease | None]:
    """Load a node's credentials, leased only if they can change mid-run.

    Only OAuth credentials change under a running block: a refresh replaces the
    tokens, and a provider runtime checkpoints rotated ones through the lease.
    A lease on any other kind would protect nothing, and would make every other
    node on the same credential wait for this one, up to the lock's 60 s TTL,
    including the tools an Orchestrator runs on its own API key. The caller
    checks that the stored type matches ``credentials_meta``, so an OAuth
    credential never runs unleased.
    """
    if credentials_meta.type == "oauth2":
        lease = await creds_manager.acquire_lease(user_id, credentials_meta.id)
        return lease.credentials, lease
    credentials = await creds_manager.get(user_id, credentials_meta.id)
    if credentials is None:
        raise ValueError(
            f"Credentials #{credentials_meta.id} for user #{user_id} not found"
        )
    return credentials, None


async def _get_reference(
    creds_manager: IntegrationCredentialsManager, user_id: str, credentials_id: str
) -> Credentials:
    """A runtime-managed reference's credentials, read but never leased.

    Raises:
        ValueError: *user_id*'s store has no such credentials.
    """
    credentials = await creds_manager.get(user_id, credentials_id)
    if credentials is None:
        raise ValueError(f"Credentials #{credentials_id} for user #{user_id} not found")
    return credentials


def _untitled(credentials_meta: CredentialsMetaInput) -> dict[str, object]:
    """*credentials_meta* as the run records it when the credentials belong to
    someone else, its title left out."""
    return credentials_meta.model_copy(update={"title": None}).model_dump(mode="json")


async def _release_credential_leases(
    leases: list[CredentialLease], log_metadata: LogMetadata
) -> None:
    for lease in leases:
        try:
            await lease.release()
        except Exception as error:
            log_metadata.error(f"Failed to release credentials lease: {error}")


def _uses_provider_runtime(lease: CredentialLease) -> bool:
    credentials = lease.credentials
    return (
        isinstance(credentials, OAuth2Credentials)
        and credentials.refresh_strategy == "provider_runtime"
    )


async def _enqueue_next_nodes(
    db_client: "DatabaseManagerAsyncClient",
    node: Node,
    output: BlockOutputEntry,
    user_id: str,
    graph_exec_id: str,
    graph_id: str,
    graph_version: int,
    log_metadata: LogMetadata,
    nodes_input_masks: Optional[NodesInputMasks],
    execution_context: ExecutionContext,
) -> list[NodeExecutionEntry]:
    async def add_enqueued_execution(
        node_exec_id: str,
        node_id: str,
        block_id: str,
        data: BlockInput,
        input_error: str | None = None,
    ) -> NodeExecutionEntry:
        await async_update_node_execution_status(
            db_client=db_client,
            exec_id=node_exec_id,
            status=ExecutionStatus.QUEUED,
            execution_data=data,
        )
        return NodeExecutionEntry(
            user_id=user_id,
            graph_exec_id=graph_exec_id,
            graph_id=graph_id,
            graph_version=graph_version,
            node_exec_id=node_exec_id,
            node_id=node_id,
            block_id=block_id,
            inputs=data,
            execution_context=execution_context,
            queued_at=datetime.now(timezone.utc),
            queued_by="node_output",
            input_error=input_error,
        )

    async def register_next_executions(node_link: Link) -> list[NodeExecutionEntry]:
        try:
            return await _register_next_executions(node_link)
        except Exception as e:
            log_metadata.exception(f"Failed to register next executions: {e}")
            return []

    async def _register_next_executions(node_link: Link) -> list[NodeExecutionEntry]:
        enqueued_executions = []
        next_output_name = node_link.source_name
        next_input_name = node_link.sink_name
        next_node_id = node_link.sink_id

        output_name, _ = output
        next_data = parse_execution_output(
            output, next_output_name, next_node_id, next_input_name
        )
        if (
            next_data is None
            and output_name != next_output_name
            and not (
                output[1] is None and output_name == sanitize_pin_name(next_output_name)
            )
        ):
            return enqueued_executions
        next_node = await db_client.get_node(next_node_id)

        # Multiple node can register the same next node, we need this to be atomic
        # To avoid same execution to be enqueued multiple times,
        # Or the same input to be consumed multiple times.
        async with synchronized(f"upsert_input-{next_node_id}-{graph_exec_id}"):
            # Add output data to the earliest incomplete execution, or create a new one.
            next_node_exec, next_node_input = await db_client.upsert_execution_input(
                node_id=next_node_id,
                graph_exec_id=graph_exec_id,
                input_name=next_input_name,
                input_data=next_data,
            )
            next_node_exec_id = next_node_exec.node_exec_id
            await send_async_execution_update(next_node_exec)

            # Complete missing static input pins data using the last execution input.
            static_link_names = {
                link.sink_name
                for link in next_node.input_links
                if link.is_static and link.sink_name not in next_node_input
            }
            if static_link_names and (
                latest_execution := await db_client.get_latest_node_execution(
                    next_node_id, graph_exec_id
                )
            ):
                for name in static_link_names:
                    next_node_input[name] = latest_execution.input_data.get(name)

            # Apply node input overrides
            node_input_mask = None
            if nodes_input_masks and (
                node_input_mask := nodes_input_masks.get(next_node.id)
            ):
                next_node_input.update(node_input_mask)

            # Validate the input data for the next node.
            next_node_input, validation_msg, input_error = _validate_queued_input(
                next_node, next_node_input, execution_context.dry_run
            )
            suffix = f"{next_output_name}>{next_input_name}~{next_node_exec_id}:{validation_msg}"

            # Incomplete input data, skip queueing the execution.
            if not next_node_input:
                log_metadata.info(f"Skipped queueing {suffix}")
                return enqueued_executions

            # Input is complete, enqueue the execution.
            log_metadata.info(f"Enqueued {suffix}")
            enqueued_executions.append(
                await add_enqueued_execution(
                    node_exec_id=next_node_exec_id,
                    node_id=next_node_id,
                    block_id=next_node.block_id,
                    data=next_node_input,
                    input_error=input_error,
                )
            )

            # Next execution stops here if the link is not static.
            if not node_link.is_static:
                return enqueued_executions

            # If link is static, there could be some incomplete executions waiting for it.
            # Load and complete the input missing input data, and try to re-enqueue them.
            for iexec in await db_client.get_node_executions(
                node_id=next_node_id,
                graph_exec_id=graph_exec_id,
                statuses=[ExecutionStatus.INCOMPLETE],
            ):
                idata = iexec.input_data
                ineid = iexec.node_exec_id

                static_link_names = {
                    link.sink_name
                    for link in next_node.input_links
                    if link.is_static and link.sink_name not in idata
                }
                for input_name in static_link_names:
                    idata[input_name] = next_node_input[input_name]

                # Apply node input overrides
                if node_input_mask:
                    idata.update(node_input_mask)

                idata, msg, ierror = _validate_queued_input(
                    next_node, idata, execution_context.dry_run
                )
                suffix = f"{next_output_name}>{next_input_name}~{ineid}:{msg}"
                if not idata:
                    log_metadata.info(f"Enqueueing static-link skipped: {suffix}")
                    continue
                log_metadata.info(f"Enqueueing static-link execution {suffix}")
                enqueued_executions.append(
                    await add_enqueued_execution(
                        node_exec_id=iexec.node_exec_id,
                        node_id=next_node_id,
                        block_id=next_node.block_id,
                        data=idata,
                        input_error=ierror,
                    )
                )
            return enqueued_executions

    # A link only touches its own sink: that node's lock, input rows and queued
    # status. So links into different nodes register side by side, up to
    # MAX_SINKS_REGISTERED_AT_ONCE nodes at a time, while links into one node
    # keep their order; the result keeps the links' order too.
    links = node.output_links
    registered: list[list[NodeExecutionEntry]] = [[] for _ in links]
    links_by_sink: dict[str, list[int]] = {}
    for index, link in enumerate(links):
        links_by_sink.setdefault(link.sink_id, []).append(index)
    room = asyncio.Semaphore(MAX_SINKS_REGISTERED_AT_ONCE)

    async def register_sink(indexes: list[int]) -> None:
        async with room:
            for index in indexes:
                registered[index] = await register_next_executions(links[index])

    await asyncio.gather(*(register_sink(i) for i in links_by_sink.values()))
    return [execution for executions in registered for execution in executions]


def _buffer_factory(
    entry: NodeExecutionEntry, nodes_input_masks: NodesInputMasks | None = None
) -> InputBufferFactory | None:
    definition = get_blocks().get(entry.block_id)
    if not definition:
        return None
    inputs = entry.inputs
    if nodes_input_masks and (mask := nodes_input_masks.get(entry.node_id)):
        inputs = {**inputs, **mask}
    return definition.input_buffer_factory(inputs)


def _resume_order(
    entries: list[NodeExecutionEntry], nodes_input_masks: NodesInputMasks | None = None
) -> list[NodeExecutionEntry]:
    # get_node_executions returns newest first. Reverse only the slots for
    # each buffered node, leaving every other step in its original position.
    positions: dict[str, list[int]] = defaultdict(list)
    for index, entry in enumerate(entries):
        if _buffer_factory(entry, nodes_input_masks):
            positions[entry.node_id].append(index)
    for indices in positions.values():
        # An interrupted step had already reached the head of this node's lock.
        ordered = sorted(
            (entries[i] for i in reversed(indices)),
            key=lambda step: step.redispatched_from
            not in (ExecutionStatus.RUNNING, ExecutionStatus.TERMINATED),
        )
        for index, entry in zip(indices, ordered):
            entries[index] = entry
    return entries


class ExecutionProcessor:
    """
    This class contains event handlers for the process pool executor events.

    The main events are:
        on_graph_executor_start: Initialize the process that executes the graph.
        on_graph_execution: Execution logic for a graph.
        on_node_execution: Execution logic for a node.

    The execution flow:
        1. Graph execution request is added to the queue.
        2. Graph executor loop picks the request from the queue.
        3. Graph executor loop submits the graph execution request to the executor pool.
      [on_graph_execution]
        4. Graph executor initialize the node execution queue.
        5. Graph executor adds the starting nodes to the node execution queue.
        6. Graph executor waits for all nodes to be executed.
      [on_node_execution]
        7. Node executor picks the node execution request from the queue.
        8. Node executor executes the node.
        9. Node executor enqueues the next executed nodes to the node execution queue.
    """

    # Per-graph-execution state, populated by on_graph_execution.
    nodes_input_masks: Optional[NodesInputMasks] = None

    def __init__(self):
        # The nodes of the run this processor ran last, by node id
        self.running_node_execution: dict[str, NodeExecutionProgress] = {}
        self.input_buffers: dict[tuple[str, str], InputBuffer] = {}

    async def input_buffer(
        self, entry: NodeExecutionEntry, restore: InputBufferFactory
    ) -> InputBuffer:
        key = entry.graph_exec_id, entry.node_id
        if key not in self.input_buffers:
            sequence, pending = await get_db_async_client().get_pending_node_inputs(
                entry.user_id, entry.graph_exec_id, entry.node_id
            )
            mask = (self.nodes_input_masks or {}).get(entry.node_id, {})
            self.input_buffers[key] = InputBuffer(
                sequence=sequence,
                records=[
                    record
                    for fields in pending
                    for record in restore({**fields, **mask})
                ],
            )
        buffer = self.input_buffers[key]
        if buffer.blocked:
            raise RuntimeError("Cannot continue from the previous input checkpoint.")
        return buffer

    def wait_for_nodes_to_end(self, cluster_lock: ClusterLock) -> None:
        """Wait until every node of the last run has ended, block included.

        A stop waits only NODE_UNWIND_GRACE_SECONDS for a block that ignores
        the cancel, such as one in a synchronous call, so the stop answers
        promptly. That block still runs on this worker's loop: a run handed
        this worker now would wait behind it, and the stopped run's owner
        could start another in its place, so the worker stays taken until
        the block returns.
        """
        # Read from copies: a stopped Orchestrator can still add the tool nodes
        # it runs, from the node loop's thread, while this one goes through them
        running = [
            node_id
            for node_id, progress in list(self.running_node_execution.items())
            if not progress.has_ended()
        ]
        if not running:
            return
        logger.warning(f"Holding this worker until stopped nodes {running} end")
        started = warned = time.monotonic()
        lock_kept = True
        while not all(
            progress.has_ended()
            for progress in list(self.running_node_execution.values())
        ):
            # Without the lock another worker can take the run up meanwhile
            if not cluster_lock.refresh() and lock_kept:
                lock_kept = False
                logger.warning(
                    f"Couldn't keep the run's lock while holding this worker for "
                    f"stopped nodes {running}"
                )
            sleep(1)
            # A block that never returns keeps its worker for good: keep saying so
            if time.monotonic() - warned >= STOPPED_NODE_WARNING_SECONDS:
                warned = time.monotonic()
                logger.warning(
                    f"Still holding this worker for stopped nodes {running}, "
                    f"{warned - started:.0f}s on"
                )
        logger.info(
            f"Stopped nodes {running} ended after "
            f"{time.monotonic() - started:.0f}s; the worker is free"
        )

    @async_error_logged(swallow=True)
    async def on_node_execution(
        self,
        node_exec: NodeExecutionEntry,
        node_exec_progress: NodeExecutionProgress,
        nodes_input_masks: Optional[NodesInputMasks],
        graph_stats_pair: tuple[GraphExecutionStats, threading.Lock],
        nodes_to_skip: Optional[set[str]] = None,
    ) -> NodeExecutionStats:
        """Run one node and account for it, as one Sentry ``executor.node``
        transaction named after its block."""
        block = get_block(node_exec.block_id)
        with node_transaction(node_exec, block) as span:
            # Its own task, even when a caller such as the Orchestrator runs a
            # tool node inline from a longer-lived task: a stop's cleanup waits
            # for this task (see wait_for_done), so it must end with the node.
            node_run = asyncio.ensure_future(
                self._run_node(
                    node_exec,
                    block,
                    node_exec_progress,
                    nodes_input_masks,
                    graph_stats_pair,
                    nodes_to_skip,
                    span,
                )
            )
            node_exec_progress.track_unwinding(node_exec.node_exec_id, node_run)
            return await node_run

    async def _run_node(
        self,
        node_exec: NodeExecutionEntry,
        block: "AnyBlockSchema | None",
        node_exec_progress: NodeExecutionProgress,
        nodes_input_masks: Optional[NodesInputMasks],
        graph_stats_pair: tuple[GraphExecutionStats, threading.Lock],
        nodes_to_skip: Optional[set[str]],
        span: Span,
    ) -> NodeExecutionStats:
        log_metadata = LogMetadata(
            logger=_logger,
            user_id=node_exec.user_id,
            graph_eid=node_exec.graph_exec_id,
            graph_id=node_exec.graph_id,
            node_eid=node_exec.node_exec_id,
            node_id=node_exec.node_id,
            block_name=block.name if block else "-",
        )
        db_client = get_db_async_client()
        organization_id = node_exec.execution_context.organization_id
        access_guard = LiveResourceAccessGuard(
            db_client,
            node_exec.user_id,
            organization_id,
            node_exec.execution_context.team_id,
            "execute",
        )

        async def execute_and_settle(node: Node) -> NodeExecutionStats:
            execution_stats = NodeExecutionStats()
            batch_outputs: list[ExecutionOutputEntry] | None = [] if buffered else None

            def publish_batch() -> None:
                for output in batch_outputs or ():
                    node_exec_progress.add_output(output)

            timing_info, status = await self._on_node_execution(
                node=node,
                node_exec=node_exec,
                node_exec_progress=node_exec_progress,
                stats=execution_stats,
                batch_outputs=batch_outputs,
                db_client=db_client,
                log_metadata=log_metadata,
                nodes_input_masks=nodes_input_masks,
                nodes_to_skip=nodes_to_skip,
            )
            # A later batch must never drain an input that recovery could replay.
            if execution_stats.input_buffer:
                key = node_exec.graph_exec_id, node_exec.node_id
                self.input_buffers[key].blocked = True
            if isinstance(status, BaseException):
                raise status

            execution_stats.walltime = timing_info.wall_time
            execution_stats.cputime = timing_info.cpu_time
            record_node_result(span, status, execution_stats)

            # A stop cancels this task, even after the block has finished. The
            # block's charge, its final status and the run's totals must still
            # be written, so a cancel arriving now waits for them before it is
            # re-raised. The run's cleanup waits for them too (see
            # wait_for_done): its terminal sweep would otherwise fail the node
            # first.
            settle = asyncio.ensure_future(
                self._settle_node(
                    node=node,
                    node_exec=node_exec,
                    status=status,
                    execution_stats=execution_stats,
                    graph_stats_pair=graph_stats_pair,
                    db_client=db_client,
                    log_metadata=log_metadata,
                    stopped=node_exec_progress.stop_requested,
                    publish_batch=publish_batch,
                )
            )
            node_exec_progress.track_settling(node_exec.node_exec_id, settle)
            return await _finish_despite_cancel(settle)

        # Take the FIFO lock before any database await can reorder this node.
        buffered = _buffer_factory(node_exec) is not None
        order = node_exec_progress.input_lock if buffered else nullcontext()
        async with order:
            await access_guard.validate()
            node = await db_client.get_node(node_exec.node_id)
            return await access_guard.run(execute_and_settle(node))

    async def _settle_node(
        self,
        node: Node,
        node_exec: NodeExecutionEntry,
        status: ExecutionStatus,
        execution_stats: NodeExecutionStats,
        graph_stats_pair: tuple[GraphExecutionStats, threading.Lock],
        db_client: "DatabaseManagerAsyncClient",
        log_metadata: LogMetadata,
        stopped: bool = False,
        publish_batch: Callable[[], None] | None = None,
    ) -> NodeExecutionStats:
        # Log platform cost + reconcile dynamic billing BEFORE graph/node stats
        # are aggregated and persisted — otherwise the reconciled delta never
        # lands in `graph_stats.cost` or the persisted node stats. RUN-only
        # blocks produce a zero delta; dynamic types (SECOND/ITEMS/COST_USD/
        # TOKENS) settle their post-flight charge or refund here. Dry runs
        # skip reconciliation so simulation never touches the user's wallet.
        # Reconcile on FAILED / TERMINATED too — partial work consumed real
        # provider tokens, and the pre-flight charge should be refunded down
        # to the actually-tracked usage rather than being absorbed wholesale
        # by the user. A stop request mid LLM request also bills that
        # request's estimated input tokens (see billing.bills_stop_estimate).
        if status in (
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.TERMINATED,
        ):
            await log_system_credential_cost(
                node_exec=node_exec,
                block=node.block,
                stats=execution_stats,
                db_client=db_client,
            )
            if status == ExecutionStatus.COMPLETED:
                await activity_events.log_node_integration_activity(
                    node_exec=node_exec,
                    block=node.block,
                    db_client=db_client,
                )
            # A node queued to fail on its input was never charged.
            if (
                not node_exec.execution_context.dry_run
                and node_exec.input_error is None
            ):
                reconciled_delta, _ = await billing.charge_reconciled_usage(
                    node_exec=node_exec,
                    stats=execution_stats,
                    pre_flight_charge=node_exec.pre_flight_charge,
                    bill_stop_estimate=billing.bills_stop_estimate(status, stopped),
                )
                if reconciled_delta != 0:
                    execution_stats.reconciled_cost_delta += reconciled_delta

        graph_stats, graph_stats_lock = graph_stats_pair
        with graph_stats_lock:
            graph_stats.node_count += 1 + execution_stats.extra_steps
            graph_stats.nodes_cputime += execution_stats.cputime
            graph_stats.nodes_walltime += execution_stats.walltime
            graph_stats.cost += (
                execution_stats.cost + execution_stats.reconciled_cost_delta
            )
            if isinstance(execution_stats.error, Exception):
                graph_stats.node_error_count += 1
                _propagate_node_failure(graph_stats, execution_stats.error)

        node_error = execution_stats.error
        node_stats = execution_stats.model_dump()
        if node_error and not isinstance(node_error, str):
            node_stats["error"] = str(node_error) or node_stats.__class__.__name__

        # Starting nodes may have only input pins, not executionData. Save
        # the pending input with its checkpoint, keeping run overrides separate.
        pending_input = None
        if execution_stats.input_buffer and not execution_stats.input_buffer.consumed:
            mask = (self.nodes_input_masks or {}).get(node_exec.node_id, {})
            pending_input = node_exec.input_to_store
            if pending_input is None:
                pending_input = {
                    name: value
                    for name, value in node_exec.inputs.items()
                    if name not in mask
                }
        await async_update_node_execution_status(
            db_client=db_client,
            exec_id=node_exec.node_exec_id,
            status=status,
            execution_data=pending_input,
            stats=node_stats,
        )
        if checkpoint := execution_stats.input_buffer:
            key = node_exec.graph_exec_id, node_exec.node_id
            # Until the checkpoint commits, a replacement worker can replay
            # this batch and register its downstream inputs a second time.
            if checkpoint.outputs_complete and publish_batch:
                publish_batch()
            # An interrupted input whose outputs are incomplete is replayed.
            self.input_buffers[key].blocked = (
                status == ExecutionStatus.TERMINATED and not checkpoint.outputs_complete
            )
        await async_update_graph_execution_state(
            db_client=db_client,
            graph_exec_id=node_exec.graph_exec_id,
            stats=graph_stats,
        )

        # If the node failed because a nested tool charge raised IBE,
        # send the user notification so they understand why the run stopped.
        if status == ExecutionStatus.FAILED and isinstance(
            execution_stats.error, InsufficientBalanceError
        ):
            await billing.try_send_insufficient_funds_notif(
                node_exec.user_id,
                node_exec.graph_id,
                execution_stats.error,
                log_metadata,
                organization_id=node_exec.execution_context.organization_id,
                team_id=node_exec.execution_context.team_id,
                source_graph_execution_id=node_exec.graph_exec_id,
            )

        return execution_stats

    @async_time_measured
    async def _on_node_execution(
        self,
        node: Node,
        node_exec: NodeExecutionEntry,
        node_exec_progress: NodeExecutionProgress,
        stats: NodeExecutionStats,
        db_client: "DatabaseManagerAsyncClient",
        log_metadata: LogMetadata,
        nodes_input_masks: Optional[NodesInputMasks] = None,
        nodes_to_skip: Optional[set[str]] = None,
        batch_outputs: list[ExecutionOutputEntry] | None = None,
    ) -> ExecutionStatus:
        status = ExecutionStatus.RUNNING
        outputs = 0

        async def persist_output(output_name: str, output_data: Any) -> None:
            # An interrupted batch resends its outputs in the same order.
            output_id = (
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{node_exec.node_exec_id}:{outputs}:{output_name}",
                )
                if batch_outputs is not None
                else uuid.uuid4()
            )
            # Checked in its call: refused once the run's user has no access
            # where it runs. Keyed by an id minted once per output, so a
            # resend after a lost answer stores it once.
            with _acting_for_the_run(node_exec.user_id, node_exec.execution_context):
                await db_client.upsert_execution_output(
                    node_exec_id=node_exec.node_exec_id,
                    output_name=output_name,
                    output_data=output_data,
                    output_id=str(output_id),
                )
            if exec_update := await db_client.get_node_execution(
                node_exec.node_exec_id
            ):
                await send_async_execution_update(exec_update)

            output = ExecutionOutputEntry(
                node=node,
                node_exec_id=node_exec.node_exec_id,
                data=(output_name, output_data),
                trace_headers=output_trace_headers(outputs),
            )
            if batch_outputs is not None and output_name != "error":
                batch_outputs.append(output)
            else:
                node_exec_progress.add_output(output)

        async def _drive_execution() -> None:
            nonlocal outputs
            # The local copies the block makes of its input files go when
            # it's done; the run's folder goes when the run is.
            with remove_staged_copies_on_exit():
                stream = execute_node(
                    node=node,
                    data=node_exec,
                    execution_processor=self,
                    execution_stats=stats,
                    nodes_input_masks=nodes_input_masks,
                    nodes_to_skip=nodes_to_skip,
                )
                async with aclosing(stream):
                    async for output_name, output_data in stream:
                        outputs += 1
                        try:
                            await persist_output(output_name, output_data)
                        except (ConnectionError, TimeoutError, httpx.TransportError):
                            if batch_outputs is None:
                                raise
                            # Retry with the same output ID under the node's lock.
                            await persist_output(output_name, output_data)
                if batch_outputs and stats.input_buffer:
                    stats.input_buffer.outputs_complete = True

        try:
            log_metadata.info(f"Start node execution {node_exec.node_exec_id}")
            await async_update_node_execution_status(
                db_client=db_client,
                exec_id=node_exec.node_exec_id,
                status=ExecutionStatus.RUNNING,
                execution_data=node_exec.input_to_store,
            )

            # Per-block wall-clock cap on `run`. Leaf compute blocks inherit
            # the default cap; coordination blocks (AgentExecutor, Otto)
            # opt out by overriding `execution_timeout_seconds = None`. Their
            # sub-graphs and inner LLM calls have their own bounds, so the
            # outer cap would false-positive on legitimately long runs.
            block_timeout = node.block.execution_timeout_seconds
            action = _drive_execution()
            if block_timeout is None:
                await action
            else:
                await asyncio.wait_for(action, timeout=block_timeout)

            log_metadata.info(f"Finished node execution {node_exec.node_exec_id}")
            status = ExecutionStatus.COMPLETED

        except asyncio.TimeoutError:
            block_timeout = node.block.execution_timeout_seconds
            stats.error = TimeoutError(
                f"Node execution exceeded {block_timeout}s wall-clock cap"
            )
            log_metadata.warning(
                f"Node execution {node_exec.node_exec_id} timed out after "
                f"{block_timeout}s — marking FAILED"
            )
            status = ExecutionStatus.FAILED

        except BaseException as e:
            stats.error = e

            if isinstance(e, (ValueError, CredentialsNeedReconnectError)):
                # Avoid user error being marked as an actual error. A
                # credential the provider refused for good was reported once
                # when refused; until the user reconnects it, each run fails
                # here without contacting the provider.
                log_metadata.info(
                    f"Expected failure on node execution {node_exec.node_exec_id}: {type(e).__name__} - {_for_the_log(e)}"
                )
                status = ExecutionStatus.FAILED
            elif isinstance(e, Exception):
                # If the exception is not a ValueError, it is unexpected.
                log_metadata.exception(
                    f"Unexpected failure on node execution {node_exec.node_exec_id}: {type(e).__name__} - {e}"
                )
                status = ExecutionStatus.FAILED
            else:
                # CancelledError or SystemExit
                log_metadata.warning(
                    f"Interruption error on node execution {node_exec.node_exec_id}: {type(e).__name__}"
                )
                status = ExecutionStatus.TERMINATED

        finally:
            # The block is done, so from here the node's own task (started in
            # on_node_execution) is its bookkeeping, which the run's cleanup
            # waits for in full rather than for the unwind grace.
            if task := asyncio.current_task():
                node_exec_progress.track_settling(node_exec.node_exec_id, task)
            # Once a sample starts writing, an incomplete delivery must replay
            # like a cancellation. A sampling error before any output stays FAILED.
            if (
                status == ExecutionStatus.FAILED
                and outputs
                and stats.input_buffer
                and not stats.input_buffer.outputs_complete
            ):
                status = ExecutionStatus.TERMINATED
            if status == ExecutionStatus.FAILED and stats.error is not None:
                try:
                    outputs += 1
                    await _finish_despite_cancel(
                        persist_output(
                            "error", str(stats.error) or type(stats.error).__name__
                        )
                    )
                except asyncio.CancelledError:
                    # The block has already failed: settle it, don't end here.
                    pass
            tracing.set_data("executor.node.output_count", outputs)
        return status

    @func_retry
    def on_graph_executor_start(self):
        configure_logging()
        set_service_name("GraphExecutor")
        self.tid = threading.get_ident()
        self.creds_manager = IntegrationCredentialsManager()
        self.node_execution_loop = asyncio.new_event_loop()
        self.node_evaluation_loop = asyncio.new_event_loop()
        self.node_execution_thread = threading.Thread(
            target=self.node_execution_loop.run_forever, daemon=True
        )
        self.node_evaluation_thread = threading.Thread(
            target=self.node_evaluation_loop.run_forever, daemon=True
        )
        self.node_execution_thread.start()
        self.node_evaluation_thread.start()
        logger.info(f"[GraphExecutor] {self.tid} started")

    @error_logged(swallow=False)
    def on_graph_execution(
        self,
        graph_exec: GraphExecutionEntry,
        cancel: threading.Event,
        cluster_lock: ClusterLock,
    ):
        log_metadata = LogMetadata(
            logger=_logger,
            user_id=graph_exec.user_id,
            graph_eid=graph_exec.graph_exec_id,
            graph_id=graph_exec.graph_id,
            node_id="*",
            node_eid="*",
            block_name="-",
        )
        db_client = get_db_client()

        exec_meta = db_client.get_graph_execution_meta(
            user_id=graph_exec.user_id,
            execution_id=graph_exec.graph_exec_id,
        )
        if exec_meta is None:
            log_metadata.warning(
                f"Skipped graph execution #{graph_exec.graph_exec_id}, the graph execution is not found."
            )
            return

        if not _bind_persisted_execution_scope(graph_exec, exec_meta):
            log_metadata.warning(
                "Skipped graph execution because its queued identity did not match the persisted execution."
            )
            return

        if not _has_live_execution_access(db_client, graph_exec):
            log_metadata.warning(
                "Skipped graph execution because its organization access was revoked."
            )
            update_graph_execution_state(
                db_client=db_client,
                graph_exec_id=graph_exec.graph_exec_id,
                status=ExecutionStatus.TERMINATED,
            )
            return

        if exec_meta.status in STARTABLE_GRAPH_EXECUTION_STATUSES:
            log_metadata.info(f"⚙️ Starting graph execution #{graph_exec.graph_exec_id}")
            started = db_client.update_graph_execution_start_time(
                graph_exec.graph_exec_id
            )
            if started is not None:
                send_execution_update(started)
            elif (
                stored := _stored_run(db_client, graph_exec)
            ) is not None and stored.status == ExecutionStatus.RUNNING:
                # The database client retries a call that failed, so a start
                # that committed and lost its answer comes back empty with the
                # run RUNNING. That run is this executor's to go on with, and
                # the earlier try's RUNNING update was lost with its answer.
                log_metadata.info(
                    f"Graph execution #{graph_exec.graph_exec_id} was already "
                    "started by an earlier try of its start, going on with it."
                )
                send_execution_update(stored)
            else:
                # The start only moves a run that is still queued or
                # incomplete, so the run left that state after the read above:
                # a stop wrote its status first, or the run is gone.
                log_metadata.info(
                    f"Skipped graph execution #{graph_exec.graph_exec_id}, it "
                    + (
                        "no longer exists."
                        if stored is None
                        else f"became {stored.status.value} before it started."
                    )
                )
                return
            exec_meta.status = ExecutionStatus.RUNNING
        elif exec_meta.status == ExecutionStatus.RUNNING:
            log_metadata.info(
                f"⚙️ Graph execution #{graph_exec.graph_exec_id} is already running, continuing where it left off."
            )
        elif exec_meta.status != ExecutionStatus.REVIEW:
            log_metadata.warning(
                f"Skipped graph execution {graph_exec.graph_exec_id}, the graph execution status is `{exec_meta.status}`."
            )
            return

        if exec_meta.stats is None:
            exec_stats = GraphExecutionStats(
                is_dry_run=graph_exec.execution_context.dry_run,
            )
        else:
            exec_stats = exec_meta.stats.to_db()
            exec_stats.is_dry_run = graph_exec.execution_context.dry_run

        # Analysis is terminal-only, so discard prior interpretation before continuing.
        exec_stats.error = None
        exec_stats.failure_reason = None
        exec_stats.activity_status = None
        exec_stats.correctness_score = None

        if not _in_the_runners_org(db_client, graph_exec):
            _stop_outside_its_org(
                db_client, graph_exec, exec_meta, exec_stats, log_metadata
            )
            return

        if exec_meta.status == ExecutionStatus.REVIEW:
            # Only the answer to its review resumes a run waiting for one: it
            # moves the run to QUEUED and publishes it again with the run's
            # current settings. A delivery that finds the run in REVIEW is a
            # duplicate of one that already took it there (a late original
            # after an admin requeue, a dead pod's redelivery), and the safe
            # modes it carries may be stale: resuming from it could let the
            # waiting step through without the user's answer.
            log_metadata.info(
                f"Left graph execution #{graph_exec.graph_exec_id} waiting for review."
            )
            return

        timing_info, status = self._on_graph_execution(
            graph_exec=graph_exec,
            cancel=cancel,
            log_metadata=log_metadata,
            execution_stats=exec_stats,
            cluster_lock=cluster_lock,
        )
        exec_stats.walltime += timing_info.wall_time
        exec_stats.cputime += timing_info.cpu_time

        try:
            # Failure handling
            if isinstance(status, BaseException):
                raise status
            exec_meta.status = status

            if status in [ExecutionStatus.COMPLETED, ExecutionStatus.FAILED]:
                try:
                    activity_response = asyncio.run_coroutine_threadsafe(
                        _generate_execution_activity(graph_exec, exec_stats, status),
                        self.node_execution_loop,
                    ).result(timeout=60.0)
                except LiveResourceAccessRevoked:
                    log_metadata.warning(
                        "Skipped activity generation because execution access was revoked."
                    )
                    activity_response = None
            else:
                activity_response = None
            if activity_response is not None:
                exec_stats.activity_status = activity_response["activity_status"]
                exec_stats.correctness_score = activity_response["correctness_score"]
                log_metadata.info(
                    f"Generated activity status: {activity_response['activity_status']} "
                    f"(correctness: {activity_response['correctness_score']:.2f})"
                )
            else:
                log_metadata.debug(
                    "Activity status generation disabled, not setting fields"
                )
        finally:
            try:
                # A post refused in its call comes back as False, as does a
                # run whose access is gone before the first.
                if not _handle_completion_communications(
                    db_client, graph_exec, exec_meta.status, exec_stats, exec_meta
                ):
                    log_metadata.warning(
                        "Skipped the expert run post because access was revoked."
                    )
            finally:
                _write_the_final_state(
                    db_client, graph_exec, exec_meta.status, exec_stats
                )

    async def charge_node_usage(
        self,
        node_exec: NodeExecutionEntry,
    ) -> tuple[int, int]:
        return await billing.charge_node_usage(node_exec)

    @time_measured
    def _on_graph_execution(
        self,
        graph_exec: GraphExecutionEntry,
        cancel: threading.Event,
        log_metadata: LogMetadata,
        execution_stats: GraphExecutionStats,
        cluster_lock: ClusterLock,
    ) -> ExecutionStatus:
        """
        Returns:
            dict: The execution statistics of the graph execution.
            ExecutionStatus: The final status of the graph execution.
            Exception | None: The error that occurred during the execution, if any.
        """
        execution_status: ExecutionStatus = ExecutionStatus.RUNNING
        error: Exception | None = None
        db_client = get_db_client()
        execution_stats_lock = threading.Lock()

        # State holders ----------------------------------------------------
        self.running_node_execution = defaultdict(NodeExecutionProgress)
        self.input_buffers = {}
        self.running_node_evaluation: dict[str, Future] = {}
        self.execution_stats = execution_stats
        self.execution_stats_lock = execution_stats_lock
        self.nodes_input_masks = graph_exec.nodes_input_masks
        execution_queue = ExecutionQueue[NodeExecutionEntry]()

        running_node_execution = self.running_node_execution
        running_node_evaluation = self.running_node_evaluation

        try:
            if (
                not graph_exec.execution_context.dry_run
                and settings.config.enable_credit
            ):
                credit_balance = _get_execution_credit_balance(db_client, graph_exec)
                required_balance = 1
                if credit_balance < required_balance:
                    raise InsufficientBalanceError(
                        user_id=graph_exec.user_id,
                        message=(
                            f"At least {required_balance} credit must be available to run "
                            f"this workflow. {INSUFFICIENT_BALANCE_GUIDANCE}"
                        ),
                        balance=credit_balance,
                        amount=required_balance,
                    )

            # Input moderation
            try:
                _await_moderation(
                    _moderate_execution_inputs(graph_exec),
                    self.node_evaluation_loop,
                    moderation_type="input",
                    graph_exec=graph_exec,
                    log_metadata=log_metadata,
                )
            except LiveResourceAccessRevoked:
                log_metadata.warning(
                    "Execution access revoked before input moderation."
                )
                cancel.set()

            if cancel.is_set():
                return ExecutionStatus.TERMINATED

            # ------------------------------------------------------------
            # Pre‑populate queue ---------------------------------------
            # ------------------------------------------------------------
            rebuilt_nodes: dict[str, Node] = {}
            pending: list[NodeExecutionEntry] = []
            for node_exec in db_client.get_node_executions(
                graph_exec.graph_exec_id,
                statuses=[
                    ExecutionStatus.RUNNING,
                    ExecutionStatus.QUEUED,
                    ExecutionStatus.TERMINATED,
                    ExecutionStatus.REVIEW,
                ],
                for_resume=True,
            ):
                node_entry = node_exec.to_node_execution_entry(
                    graph_exec.execution_context
                )
                # A REVIEW/RUNNING row was charged when it was first
                # dispatched, so it must not be charged again (#15272).
                # An interrupted step that needs to run again settled its
                # first charge, so the redispatch is a new charge.
                if node_exec.status != ExecutionStatus.QUEUED:
                    node_entry.redispatched_from = node_exec.status
                # The in-memory input-error marker is lost on a restart, so a
                # node queued to fail would be charged (QUEUED) or refunded a
                # charge it never paid (RUNNING); derive it again. A failed
                # lookup fails the run before anything is charged, as the
                # charge itself would.
                if (
                    node_exec.status
                    in (ExecutionStatus.QUEUED, ExecutionStatus.RUNNING)
                    and not graph_exec.execution_context.dry_run
                ):
                    if node_entry.node_id not in rebuilt_nodes:
                        rebuilt_nodes[node_entry.node_id] = db_client.get_node(
                            node_entry.node_id
                        )
                    _, _, node_entry.input_error = _validate_queued_input(
                        rebuilt_nodes[node_entry.node_id],
                        dict(node_entry.inputs),
                        dry_run=False,
                        resolve_input=False,
                    )
                node_entry.queued_at = node_exec.queue_time
                node_entry.queued_by = "graph_start"
                pending.append(node_entry)
            for node_entry in _resume_order(pending, graph_exec.nodes_input_masks):
                execution_queue.add(node_entry)
            del pending

            # ------------------------------------------------------------
            # Main dispatch / polling loop -----------------------------
            # ------------------------------------------------------------

            while not execution_queue.empty():
                if cancel.is_set():
                    break

                if not _has_live_execution_access(db_client, graph_exec):
                    log_metadata.warning(
                        "Terminating graph execution because organization access was revoked."
                    )
                    cancel.set()
                    break

                queued_node_exec = execution_queue.get()

                # Check if this node should be skipped due to optional credentials
                if queued_node_exec.node_id in graph_exec.nodes_to_skip:
                    log_metadata.info(
                        f"Skipping node execution {queued_node_exec.node_exec_id} "
                        f"for node {queued_node_exec.node_id} - optional credentials not configured"
                    )
                    # Mark the node as completed without executing
                    # No outputs will be produced, so downstream nodes won't trigger
                    for status in SKIPPED_NODE_STATUSES:
                        update_node_execution_status(
                            db_client=db_client,
                            exec_id=queued_node_exec.node_exec_id,
                            status=status,
                        )
                    continue

                log_metadata.debug(
                    f"Dispatching node execution {queued_node_exec.node_exec_id} "
                    f"for node {queued_node_exec.node_id}",
                )

                # Charge usage (may raise) — skipped for dry runs, for
                # REVIEW/RUNNING re-dispatches that were already charged, and
                # for a node queued only to fail on an input it can't use. A
                # charge names the run's scope, so the database manager checks
                # it in the call that debits, and refuses it once the run's
                # user has no access there. The node's run checks again as it
                # starts (`access_guard.validate`). Only the charge and the hold
                # raise the errors handled below: the rest of the block only
                # schedules the node, and the low-balance check catches its own.
                try:
                    if queued_node_exec.redispatched_from in BILLED_REDISPATCH_STATUSES:
                        with _acting_for_the_run(
                            queued_node_exec.user_id,
                            queued_node_exec.execution_context,
                        ):
                            queued_node_exec.pre_flight_charge = (
                                billing.redispatch_reconcile_baseline(queued_node_exec)
                            )
                    elif (
                        not graph_exec.execution_context.dry_run
                        and queued_node_exec.input_error is None
                    ):
                        execution_count = increment_execution_count(graph_exec.user_id)
                        with _acting_for_the_run(
                            queued_node_exec.user_id,
                            queued_node_exec.execution_context,
                        ):
                            (
                                cost,
                                remaining_balance,
                                block_pre_flight,
                            ) = billing.charge_usage(
                                node_exec=queued_node_exec,
                                execution_count=execution_count,
                            )
                        # Pin the reconciliation baseline to what was just
                        # billed — protects against a hot-swap of the
                        # estimates JSON between charge and reconcile.
                        queued_node_exec.pre_flight_charge = block_pre_flight
                        with execution_stats_lock:
                            execution_stats.cost += cost
                        try:
                            if (
                                billing.billed_org_id(graph_exec.execution_context)
                                is None
                            ):
                                billing.handle_low_balance(
                                    db_client=db_client,
                                    user_id=graph_exec.user_id,
                                    current_balance=remaining_balance,
                                    transaction_cost=cost,
                                )
                        except Exception as low_balance_error:
                            log_metadata.exception(
                                f"Low-balance check failed after charging node "
                                f"{queued_node_exec.node_exec_id}"
                            )
                            send_rate_limited_discord_alert(
                                "handle_low_balance",
                                low_balance_error,
                                "low_balance_check",
                                f"🚨 **Low-Balance Check Failed**\n"
                                f"User: {graph_exec.user_id}\n"
                                f"Graph ID: {graph_exec.graph_id}\n"
                                f"Execution ID: {graph_exec.graph_exec_id}\n"
                                f"Node Execution ID: {queued_node_exec.node_exec_id}\n"
                                f"Error Type: {type(low_balance_error).__name__}\n"
                                f"Error: {str(low_balance_error)[:200]}\n",
                            )

                    node_id = queued_node_exec.node_id
                    if (nodes_input_masks := graph_exec.nodes_input_masks) and (
                        node_input_mask := nodes_input_masks.get(node_id)
                    ):
                        queued_node_exec.inputs.update(node_input_mask)

                    node_execution_task = asyncio.run_coroutine_threadsafe(
                        self.on_node_execution(
                            node_exec=queued_node_exec,
                            node_exec_progress=running_node_execution[node_id],
                            nodes_input_masks=nodes_input_masks,
                            graph_stats_pair=(
                                execution_stats,
                                execution_stats_lock,
                            ),
                            nodes_to_skip=graph_exec.nodes_to_skip,
                        ),
                        self.node_execution_loop,
                    )
                    running_node_execution[node_id].add_task(
                        node_exec_id=queued_node_exec.node_exec_id,
                        task=node_execution_task,
                    )
                except LiveResourceAccessRevoked:
                    log_metadata.warning(
                        "Terminating at node billing because organization access "
                        "was revoked."
                    )
                    update_node_execution_status(
                        db_client=db_client,
                        exec_id=queued_node_exec.node_exec_id,
                        status=ExecutionStatus.TERMINATED,
                    )
                    cancel.set()
                    break
                except ScopeLocksBusyError as busy_error:
                    # A change held the scope's locks through every try of the
                    # charge. The node fails, and the run with it, as an outcome
                    # the platform knows: nothing pages, so recording the
                    # node's failure is best effort, and a write that fails
                    # here is logged rather than raised into the alerting
                    # handler.
                    log_metadata.warning(f"Failing at node billing: {busy_error}")
                    error = ScopeLocksBusyError(LOCKS_HELD_AT_BILLING)
                    try:
                        db_client.upsert_execution_output(
                            node_exec_id=queued_node_exec.node_exec_id,
                            output_name="error",
                            output_data=LOCKS_HELD_AT_BILLING,
                            output_id=str(uuid.uuid4()),
                        )
                    except Exception:
                        log_metadata.exception(
                            "Could not write the error output of a node whose "
                            "charge stayed busy"
                        )
                    try:
                        update_node_execution_status(
                            db_client=db_client,
                            exec_id=queued_node_exec.node_exec_id,
                            status=ExecutionStatus.FAILED,
                        )
                    except Exception:
                        log_metadata.exception(
                            "Could not mark FAILED a node whose charge stayed busy"
                        )
                    break
                except InsufficientBalanceError as balance_error:
                    error = balance_error
                    node_exec_id = queued_node_exec.node_exec_id
                    db_client.upsert_execution_output(
                        node_exec_id=node_exec_id,
                        output_name="error",
                        output_data=str(error),
                        output_id=str(uuid.uuid4()),
                    )
                    update_node_execution_status(
                        db_client=db_client,
                        exec_id=node_exec_id,
                        status=ExecutionStatus.FAILED,
                    )

                    billing.handle_insufficient_funds_notif(
                        db_client,
                        graph_exec.user_id,
                        graph_exec.graph_id,
                        error,
                        organization_id=graph_exec.execution_context.organization_id,
                        team_id=graph_exec.execution_context.team_id,
                        source_graph_execution_id=graph_exec.graph_exec_id,
                    )
                    break

                # Poll until queue refills or all inflight work done ----
                while execution_queue.empty() and (
                    running_node_execution or running_node_evaluation
                ):
                    if cancel.is_set():
                        break

                    # --------------------------------------------------
                    # Handle inflight evaluations ---------------------
                    # --------------------------------------------------
                    node_output_found = False
                    for node_id, inflight_exec in list(running_node_execution.items()):
                        if cancel.is_set():
                            break

                        # node evaluation future -----------------
                        if inflight_eval := running_node_evaluation.get(node_id):
                            if not inflight_eval.done():
                                continue
                            try:
                                inflight_eval.result(timeout=0)
                                running_node_evaluation.pop(node_id)
                            except Exception as e:
                                log_metadata.error(f"Node eval #{node_id} failed: {e}")

                        # node execution future ---------------------------
                        if inflight_exec.is_done():
                            running_node_execution.pop(node_id)
                            continue

                        if output := inflight_exec.pop_output():
                            node_output_found = True
                            running_node_evaluation[node_id] = (
                                asyncio.run_coroutine_threadsafe(
                                    self._process_node_output(
                                        output=output,
                                        node_id=node_id,
                                        graph_exec=graph_exec,
                                        log_metadata=log_metadata,
                                        nodes_input_masks=nodes_input_masks,
                                        execution_queue=execution_queue,
                                    ),
                                    self.node_evaluation_loop,
                                )
                            )
                    if (
                        not node_output_found
                        and execution_queue.empty()
                        and (running_node_execution or running_node_evaluation)
                    ):
                        cluster_lock.refresh()
                        sleep(0.1)

            # loop done --------------------------------------------------

            # The run's access, read once more after its last step, so a run
            # whose user lost access while its last steps ran ends TERMINATED
            # rather than COMPLETED, AutoMod on or off (with it off, nothing
            # below reads it). A run that failed, on an error or a typed
            # failure a node reported, keeps its failure. Each of its outputs
            # was checked as it was written, so this read only picks the run's
            # label: one that fails leaves the run ending as it otherwise would.
            if (
                not cancel.is_set()
                and error is None
                and execution_stats.failure_reason is None
            ):
                try:
                    kept_access = _has_live_execution_access(db_client, graph_exec)
                except Exception:
                    final_access_reads_failed.inc()
                    log_metadata.exception(
                        "Could not read the run's access after its last step, "
                        "so it ends as it would have"
                    )
                    kept_access = True
                if not kept_access:
                    log_metadata.warning(
                        "Terminating graph execution because organization access "
                        "was revoked by its last step."
                    )
                    cancel.set()

            # Output moderation
            if not cancel.is_set():
                try:
                    _await_moderation(
                        _moderate_execution_outputs(graph_exec),
                        self.node_evaluation_loop,
                        moderation_type="output",
                        graph_exec=graph_exec,
                        log_metadata=log_metadata,
                    )
                except LiveResourceAccessRevoked:
                    log_metadata.warning(
                        "Execution access revoked before output moderation."
                    )
                    cancel.set()

            # Determine final execution status based on whether there was an error or termination
            if cancel.is_set():
                execution_status = ExecutionStatus.TERMINATED
            elif error is not None or execution_stats.failure_reason is not None:
                # Any typed failure reason means the run is terminally broken,
                # not merely that a node errored. Untyped node errors stay
                # non-fatal, since a graph may deliberately wire an error
                # output onward; only classified, trusted failures promote to
                # graph stats via `_propagate_node_failure`. Before this, a
                # paywalled run reported COMPLETED with error=null while the
                # node inside carried the real denial.
                execution_status = ExecutionStatus.FAILED
            elif any(buffer.blocked for buffer in self.input_buffers.values()):
                error = RuntimeError("A step could not finish saving its batch.")
                execution_status = ExecutionStatus.FAILED
            else:
                if db_client.has_pending_reviews_for_graph_exec(
                    graph_exec.graph_exec_id
                ):
                    execution_status = ExecutionStatus.REVIEW
                else:
                    execution_status = ExecutionStatus.COMPLETED

            if error:
                _record_execution_failure(execution_stats, error)

            return execution_status

        except BaseException as e:
            error = (
                e
                if isinstance(e, Exception)
                else Exception(f"{e.__class__.__name__}: {e}")
            )
            _record_execution_failure(execution_stats, error)

            if isinstance(error, KNOWN_GRAPH_EXECUTION_ERRORS):
                return ExecutionStatus.FAILED

            execution_status = ExecutionStatus.FAILED
            log_metadata.exception(
                f"Failed graph execution {graph_exec.graph_exec_id}: {error}"
            )

            # Send rate-limited Discord alert for unknown/unexpected errors
            send_rate_limited_discord_alert(
                "graph_execution",
                error,
                "unknown_error",
                f"🚨 **Unknown Graph Execution Error**\n"
                f"User: {graph_exec.user_id}\n"
                f"Graph ID: {graph_exec.graph_id}\n"
                f"Execution ID: {graph_exec.graph_exec_id}\n"
                f"Error Type: {type(error).__name__}\n"
                f"Error: {str(error)[:200]}{'...' if len(str(error)) > 200 else ''}\n",
            )

            raise

        finally:
            self._cleanup_graph_execution(
                execution_queue=execution_queue,
                running_node_execution=running_node_execution,
                running_node_evaluation=running_node_evaluation,
                execution_status=execution_status,
                error=error,
                graph_exec_id=graph_exec.graph_exec_id,
                log_metadata=log_metadata,
                db_client=db_client,
            )

    @error_logged(swallow=True)
    def _cleanup_graph_execution(
        self,
        execution_queue: ExecutionQueue[NodeExecutionEntry],
        running_node_execution: dict[str, "NodeExecutionProgress"],
        running_node_evaluation: dict[str, Future],
        execution_status: ExecutionStatus,
        error: Exception | None,
        graph_exec_id: str,
        log_metadata: LogMetadata,
        db_client: "DatabaseManagerClient",
    ) -> None:
        """
        Clean up running node executions and evaluations when graph execution ends.
        This method is decorated with @error_logged(swallow=True) to ensure cleanup
        never fails in the finally block.
        """
        # Requests cut off mid-call are billed when the user ended the run: a stop,
        # or a known error such as an unaffordable node (billing.bills_stop_estimate).
        stop_requested = execution_status == ExecutionStatus.TERMINATED or isinstance(
            error, KNOWN_GRAPH_EXECUTION_ERRORS
        )
        for node_id, inflight_exec in running_node_execution.items():
            if inflight_exec.is_done():
                continue
            log_metadata.info(f"Stopping node execution {node_id}")
            inflight_exec.stop(stop_requested=stop_requested)

        # One unwind grace for all nodes together, so several blocks that
        # ignore the cancel can't add up past stop_graph_execution's wait.
        unwind_until = time.time() + NODE_UNWIND_GRACE_SECONDS
        for node_id, inflight_exec in running_node_execution.items():
            try:
                inflight_exec.wait_for_done(timeout=3600.0, unwind_until=unwind_until)
            except TimeoutError:
                log_metadata.exception(
                    f"Node execution #{node_id} did not stop in time, "
                    "it may be stuck or taking too long."
                )

        # Wait the remaining inflight evaluations to finish
        for node_id, inflight_eval in running_node_evaluation.items():
            try:
                inflight_eval.result(timeout=3600.0)
            except TimeoutError:
                log_metadata.exception(
                    f"Node evaluation #{node_id} did not stop in time, "
                    "it may be stuck or taking too long."
                )

        while queued_execution := execution_queue.get_or_none():
            update_node_execution_status(
                db_client=db_client,
                exec_id=queued_execution.node_exec_id,
                status=execution_status,
                stats={"error": str(error)} if error else None,
            )

        clean_exec_files(graph_exec_id)

    @async_error_logged(swallow=True)
    async def _process_node_output(
        self,
        output: ExecutionOutputEntry,
        node_id: str,
        graph_exec: GraphExecutionEntry,
        log_metadata: LogMetadata,
        nodes_input_masks: Optional[NodesInputMasks],
        execution_queue: ExecutionQueue[NodeExecutionEntry],
    ) -> None:
        """Process a node's output, update its status, and enqueue next nodes,
        as one Sentry ``executor.node.output`` transaction.

        Args:
            output: The execution output entry to process
            node_id: The ID of the node that produced the output
            graph_exec: The graph execution entry
            log_metadata: Logger metadata for consistent logging
            nodes_input_masks: Optional map of node input overrides
            execution_queue: Queue to add next executions to
        """
        with output_transaction(output, graph_exec) as span:
            db_client = get_db_async_client()

            log_metadata.debug(f"Enqueue nodes for {node_id}: {output}")

            next_executions = await _enqueue_next_nodes(
                db_client=db_client,
                node=output.node,
                output=output.data,
                user_id=graph_exec.user_id,
                graph_exec_id=graph_exec.graph_exec_id,
                graph_id=graph_exec.graph_id,
                graph_version=graph_exec.graph_version,
                log_metadata=log_metadata,
                nodes_input_masks=nodes_input_masks,
                execution_context=graph_exec.execution_context,
            )
            tracing.set_data(
                "executor.node.output.enqueued_count", len(next_executions), span=span
            )
            for next_execution in next_executions:
                execution_queue.add(next_execution)


class ExecutionManager(AppProcess):
    shutdown_poll_seconds = 5

    def __init__(self):
        super().__init__()
        self.pool_size = settings.config.num_graph_workers
        self.active_graph_runs: dict[str, tuple[Future, threading.Event]] = {}
        self.cancel_events: dict[str, threading.Event] = {}
        # Owner of each active run, for the per-user worker share.
        self._run_owners: dict[str, str] = {}
        self.executor_id = str(uuid.uuid4())

        self._executor = None
        self._stop_consuming = None

        self._cancel_thread = None
        self._cancel_client = None
        self._run_thread = None
        self._run_client = None

        self._execution_locks = {}

    @property
    def cancel_thread(self) -> threading.Thread:
        if self._cancel_thread is None:
            self._cancel_thread = threading.Thread(
                target=lambda: self._consume_execution_cancel(),
                daemon=True,
            )
        return self._cancel_thread

    @property
    def run_thread(self) -> threading.Thread:
        if self._run_thread is None:
            self._run_thread = threading.Thread(
                target=lambda: self._consume_execution_run(),
                daemon=True,
            )
        return self._run_thread

    @property
    def stop_consuming(self) -> threading.Event:
        if self._stop_consuming is None:
            self._stop_consuming = threading.Event()
        return self._stop_consuming

    @property
    def executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self.pool_size,
                initializer=init_worker,
            )
        return self._executor

    @property
    def cancel_client(self) -> SyncRabbitMQ:
        if self._cancel_client is None:
            self._cancel_client = SyncRabbitMQ(create_execution_queue_config())
        return self._cancel_client

    @property
    def run_client(self) -> SyncRabbitMQ:
        if self._run_client is None:
            self._run_client = SyncRabbitMQ(create_execution_queue_config())
        return self._run_client

    def run(self):
        logger.info(
            f"[{self.service_name}] 🆔 Pod assigned executor_id: {self.executor_id}"
        )
        logger.info(f"[{self.service_name}] ⏳ Spawn max-{self.pool_size} workers...")

        pool_size_gauge.set(self.pool_size)
        set_executor_id(self.executor_id)
        self._update_prompt_metrics()
        # Deliberate reuse of pyro_host: despite the legacy name it is the
        # bind address for every service's internal listener (see
        # backend.util.service). Metrics follow the same interface as the RPC
        # server — 0.0.0.0 under docker-compose (PYRO_HOST is set there for
        # cross-container scraping), loopback in the single-container runtime.
        start_http_server(
            settings.config.execution_manager_port,
            addr=settings.config.pyro_host,
        )

        # Load the block registry before taking runs. Otherwise the first runs
        # on a fresh pod load it inside get_block(), which takes tens of seconds
        # on a busy host, and a stop request for such a run times out meanwhile.
        load_started = time.monotonic()
        block_count = len(get_blocks())
        logger.info(
            f"[{self.service_name}] Loaded {block_count} blocks in "
            f"{time.monotonic() - load_started:.1f}s"
        )
        freeze_startup_heap()

        self.cancel_thread.start()
        self.run_thread.start()

        while True:
            sleep(1e5)

    @continuous_retry()
    def _consume_execution_cancel(self):
        if self.stop_consuming.is_set() and not self.active_graph_runs:
            logger.info(
                f"[{self.service_name}] Stop reconnecting cancel consumer since the service is cleaned up."
            )
            return

        # Check if channel is closed and force reconnection if needed
        if not self.cancel_client.is_ready:
            self.cancel_client.disconnect()
        self.cancel_client.connect()
        cancel_channel = self.cancel_client.get_channel()
        # Declared here rather than once at startup: an exclusive queue dies
        # with the connection that made it, and this method is the reconnect.
        # It is also declared before the reaper runs, because this exchange is
        # auto-delete and losing its last binding would drop the exchange.
        cancel_queue_name = declare_broadcast_queue(
            cancel_channel, GRAPH_EXECUTION_CANCEL_EXCHANGE, self.executor_id
        )
        start_shared_queue_reaper(
            cancel_channel, LEGACY_GRAPH_EXECUTION_CANCEL_QUEUE_NAME
        )
        cancel_channel.basic_consume(
            queue=cancel_queue_name,
            on_message_callback=self._handle_cancel_message,
            auto_ack=True,
        )
        logger.info(
            f"[{self.service_name}] ⏳ Starting cancel message consumer "
            f"on {cancel_queue_name}..."
        )
        cancel_channel.start_consuming()
        if not self.stop_consuming.is_set() or self.active_graph_runs:
            raise RuntimeError(
                f"[{self.service_name}] ❌ cancel message consumer is stopped: {cancel_channel}"
            )
        logger.info(
            f"[{self.service_name}] ✅ Cancel message consumer stopped gracefully"
        )

    @continuous_retry()
    def _consume_execution_run(self):
        # Long-running executions are handled by:
        # 1. Long consumer timeout (x-consumer-timeout) allows long running agent
        # 2. Enhanced connection settings (5 retries, 1s delay) for quick reconnection
        # 3. Process monitoring ensures failed executors release messages back to queue
        if self.stop_consuming.is_set():
            logger.info(
                f"[{self.service_name}] Stop reconnecting execution consumer since the service is cleaned up."
            )
            return

        # Check if channel is closed and force reconnection if needed
        if not self.run_client.is_ready:
            self.run_client.disconnect()
        self.run_client.connect()
        run_channel = self.run_client.get_channel()
        run_channel.basic_qos(prefetch_count=self.pool_size)

        # Configure consumer for long-running graph executions
        # auto_ack=False: Don't acknowledge messages until execution completes (prevents data loss)
        run_channel.basic_consume(
            queue=GRAPH_EXECUTION_QUEUE_NAME,
            on_message_callback=self._handle_run_message,
            auto_ack=False,
            consumer_tag="graph_execution_consumer",
        )
        run_channel.confirm_delivery()
        logger.info(f"[{self.service_name}] ⏳ Starting to consume run messages...")
        run_channel.start_consuming()
        if not self.stop_consuming.is_set():
            raise RuntimeError(
                f"[{self.service_name}] ❌ run message consumer is stopped: {run_channel}"
            )
        logger.info(f"[{self.service_name}] ✅ Run message consumer stopped gracefully")

    @error_logged(swallow=True)
    def _handle_cancel_message(
        self,
        _channel: BlockingChannel,
        _method: Basic.Deliver,
        _properties: BasicProperties,
        body: bytes,
    ):
        """
        Called whenever we receive a CANCEL message from the queue.
        (With auto_ack=True, message is considered 'acked' automatically.)
        """
        request = CancelExecutionEvent.model_validate_json(body)
        graph_exec_id = request.graph_exec_id
        if not graph_exec_id:
            logger.warning(
                f"[{self.service_name}] Cancel message missing 'graph_exec_id'"
            )
            return
        cancel_event = self.cancel_events.get(graph_exec_id)
        if cancel_event is None:
            logger.debug(
                f"[{self.service_name}] Cancel received for {graph_exec_id} but not active."
            )
            return

        logger.info(f"[{self.service_name}] Received cancel for {graph_exec_id}")
        if not cancel_event.is_set():
            cancel_event.set()
        else:
            logger.debug(
                f"[{self.service_name}] Cancel already set for {graph_exec_id}"
            )

    def _handle_run_message(
        self,
        _channel: BlockingChannel,
        method: Basic.Deliver,
        _properties: BasicProperties,
        body: bytes,
    ):
        delivery_tag = method.delivery_tag

        @func_retry
        def _ack_message(reject: bool, requeue: bool, delay: bool = False):
            """
            Acknowledge or reject the message based on execution status.

            Args:
                reject: Whether to reject the message
                requeue: Whether to requeue the message
                delay: Whether to hold the requeued message in the delay queue
            """

            # Connection can be lost, so always get a fresh channel
            channel = self.run_client.get_channel()

            def _republish(routing_key: str, expiration: str | None):
                try:
                    # First republish, so the delivery can be dropped
                    self.run_client.publish_message(
                        routing_key=routing_key,
                        message=body.decode(),  # publish_message expects string, not bytes
                        exchange=GRAPH_EXECUTION_EXCHANGE,
                        properties=BasicProperties(
                            delivery_mode=2, expiration=expiration
                        ),
                    )
                    # Then reject without requeue (message already republished)
                    channel.basic_nack(delivery_tag, requeue=False)
                    logger.info(f"Message requeued via {routing_key}")
                except Exception as e:
                    logger.error(
                        f"[{self.service_name}] Failed to requeue message "
                        f"via {routing_key}: {e}"
                    )
                    # Fall back to traditional requeue on failure
                    channel.basic_nack(delivery_tag, requeue=True)

            if reject and requeue and delay:
                # Via the delay queue, which holds the message for this long
                # and then dead-letters it back onto the run queue.
                ttl_ms = str(settings.config.graph_run_requeue_delay_seconds * 1000)
                channel.connection.add_callback_threadsafe(
                    lambda: _republish(GRAPH_EXECUTION_DELAY_ROUTING_KEY, ttl_ms)
                )
            elif reject and requeue and settings.config.requeue_by_republishing:
                # Send rejected message to back of queue using republishing
                channel.connection.add_callback_threadsafe(
                    lambda: _republish(GRAPH_EXECUTION_ROUTING_KEY, None)
                )
            elif reject:
                # Traditional requeue (goes to front) or no requeue
                channel.connection.add_callback_threadsafe(
                    lambda: channel.basic_nack(delivery_tag, requeue=requeue)
                )
            else:
                channel.connection.add_callback_threadsafe(
                    lambda: channel.basic_ack(delivery_tag)
                )

        # Check if we're shutting down - reject new messages but keep connection alive
        if self.stop_consuming.is_set():
            logger.info(
                f"[{self.service_name}] Rejecting new execution during shutdown"
            )
            _ack_message(reject=True, requeue=True)
            return

        # Check if we can accept more runs
        self._cleanup_completed_runs()
        if len(self.active_graph_runs) >= self.pool_size:
            _ack_message(reject=True, requeue=True)
            return

        try:
            graph_exec_entry = GraphExecutionEntry.model_validate_json(body)
        except Exception as e:
            logger.error(
                f"[{self.service_name}] Could not parse run message: {e}, body={body}"
            )
            _ack_message(reject=True, requeue=False)
            return

        graph_exec_id = graph_exec_entry.graph_exec_id
        user_id = graph_exec_entry.user_id
        graph_id = graph_exec_entry.graph_id
        root_exec_id = graph_exec_entry.execution_context.root_execution_id
        parent_exec_id = graph_exec_entry.execution_context.parent_execution_id

        logger.info(
            f"[{self.service_name}] Received RUN for graph_exec_id={graph_exec_id}, user_id={user_id}, executor_id={self.executor_id}"
            + (f", root={root_exec_id}" if root_exec_id else "")
            + (f", parent={parent_exec_id}" if parent_exec_id else "")
        )

        # None for a sub-workflow run that carries no chain, which only a run
        # queued before runs carried one can be: its depth is unknown, so it
        # is left out of the share
        depth = sub_workflow_depth(graph_exec_entry)
        if depth is not None and not self._has_worker_share_for(user_id, depth):
            logger.info(
                f"[{self.service_name}] User {user_id} holds its share of workers; "
                f"requeueing {graph_exec_id}"
            )
            _ack_message(reject=True, requeue=True, delay=True)
            return

        # Check if root execution is already terminated (prevents orphaned child executions)
        if root_exec_id and root_exec_id != graph_exec_id:
            parent_exec = get_db_client().get_graph_execution_meta(
                execution_id=root_exec_id,
                user_id=user_id,
            )
            if parent_exec and parent_exec.status == ExecutionStatus.TERMINATED:
                logger.info(
                    f"[{self.service_name}] Skipping execution {graph_exec_id} - parent {root_exec_id} is TERMINATED"
                )
                # Mark this child as terminated since parent was stopped
                get_db_client().update_graph_execution_stats(
                    graph_exec_id=graph_exec_id,
                    status=ExecutionStatus.TERMINATED,
                )
                _ack_message(reject=False, requeue=False)
                return

        # Check user rate limit before processing
        try:
            # Only check executions from the last 24 hours for performance
            current_running_count = get_db_client().get_graph_executions_count(
                user_id=user_id,
                graph_id=graph_id,
                statuses=[ExecutionStatus.RUNNING],
                created_time_gte=datetime.now(timezone.utc) - timedelta(hours=24),
            )

            if (
                current_running_count
                >= settings.config.max_concurrent_graph_executions_per_user
            ):
                logger.warning(
                    f"[{self.service_name}] Rate limit exceeded for user {user_id} on graph {graph_id}: "
                    f"{current_running_count}/{settings.config.max_concurrent_graph_executions_per_user} running executions"
                )
                _ack_message(reject=True, requeue=True, delay=True)
                return

        except Exception as e:
            logger.error(
                f"[{self.service_name}] Failed to check rate limit for user {user_id}: {e}, proceeding with execution"
            )
            # If rate limit check fails, proceed to avoid blocking executions

        # Check for local duplicate execution first
        if graph_exec_id in self.active_graph_runs:
            logger.warning(
                f"[{self.service_name}] Graph {graph_exec_id} already running locally; rejecting duplicate."
            )
            # Kept, not dropped: it may be the resume of a run still finishing
            # its pass here. Through the delay queue, so a duplicate (an admin
            # requeue of a run that wasn't lost) doesn't lap the queue for as
            # long as the run lasts.
            _ack_message(reject=True, requeue=True, delay=True)
            return

        # Try to acquire cluster-wide execution lock
        cluster_lock = ClusterLock(
            redis=redis.get_redis(),
            key=f"exec_lock:{graph_exec_id}",
            owner_id=self.executor_id,
            timeout=settings.config.cluster_lock_timeout,
        )
        current_owner = cluster_lock.try_acquire()
        if current_owner != self.executor_id:
            # Either someone else has it or Redis is unavailable
            if current_owner is not None:
                logger.warning(
                    f"[{self.service_name}] Graph {graph_exec_id} already running on pod {current_owner}, current executor_id={self.executor_id}"
                )
                _ack_message(reject=True, requeue=False)
            else:
                logger.warning(
                    f"[{self.service_name}] Could not acquire lock for {graph_exec_id} - Redis unavailable"
                )
                _ack_message(reject=True, requeue=True)
            return

        # Wrap entire block after successful lock acquisition
        try:
            self._execution_locks[graph_exec_id] = cluster_lock

            logger.info(
                f"[{self.service_name}] Successfully acquired cluster lock for {graph_exec_id}, executor_id={self.executor_id}"
            )

            cancel_event = threading.Event()
            self.cancel_events[graph_exec_id] = cancel_event
            # The run is registered, with a stand-in for its worker's future,
            # before the worker exists, so a cancel the other consumer takes
            # from here on reaches it. A stop's second cancel follows its own
            # status write, so by then either the run is registered or the
            # conditional start will skip it.
            self.active_graph_runs[graph_exec_id] = (Future(), cancel_event)
            future = self.executor.submit(
                execute_graph, graph_exec_entry, cancel_event, cluster_lock
            )
            self.active_graph_runs[graph_exec_id] = (future, cancel_event)
            if depth is not None:
                self._run_owners[graph_exec_id] = user_id
        except Exception as e:
            logger.warning(
                f"[{self.service_name}] Failed to setup execution for {graph_exec_id}: {type(e).__name__}: {e}"
            )
            self.active_graph_runs.pop(graph_exec_id, None)
            # Release cluster lock before requeue
            cluster_lock.release()
            if graph_exec_id in self._execution_locks:
                del self._execution_locks[graph_exec_id]
            self.cancel_events.pop(graph_exec_id, None)
            _ack_message(reject=True, requeue=True)
            return
        self._update_prompt_metrics()

        def _on_run_done(f: Future):
            logger.info(f"[{self.service_name}] Run completed for {graph_exec_id}")
            try:
                if exec_error := f.exception():
                    logger.error(
                        f"[{self.service_name}] Execution for {graph_exec_id} failed: {type(exec_error)} {exec_error}"
                    )
                    _ack_message(reject=True, requeue=True)
                else:
                    _ack_message(reject=False, requeue=False)
            except BaseException as e:
                logger.exception(
                    f"[{self.service_name}] Error in run completion callback: {e}"
                )
            finally:
                # Release the cluster-wide execution lock
                if graph_exec_id in self._execution_locks:
                    logger.info(
                        f"[{self.service_name}] Releasing cluster lock for {graph_exec_id}, executor_id={self.executor_id}"
                    )
                    self._execution_locks[graph_exec_id].release()
                    del self._execution_locks[graph_exec_id]
                self._cleanup_completed_runs()

        future.add_done_callback(_on_run_done)

    def _cleanup_completed_runs(self) -> list[str]:
        """Remove completed futures from active_graph_runs and update metrics"""
        completed_runs = []
        # Runs' done-callbacks call this from worker threads, so walk a copy.
        for graph_exec_id, (future, _) in list(self.active_graph_runs.items()):
            if future.done():
                completed_runs.append(graph_exec_id)

        for geid in completed_runs:
            logger.info(f"[{self.service_name}] ✅ Cleaned up completed run {geid}")
            self.active_graph_runs.pop(geid, None)
            self.cancel_events.pop(geid, None)
            self._run_owners.pop(geid, None)

        self._update_prompt_metrics()
        return completed_runs

    def _has_worker_share_for(self, user_id: str, depth: int) -> bool:
        """Whether *user_id* may start another run on this executor, one
        nested *depth* levels of sub-workflows below its top-level run.

        Runs at every depth count, and each level may hold one more worker
        than the level above it. A run waiting on a sub-workflow keeps its
        worker, so the run admitted last can always start its next level:
        however the user's runs nest, they never wait on each other for
        good, and they hold at most the share plus MAX_SUB_WORKFLOW_DEPTH.
        """
        # Kept below the pool, so one account's top-level runs can never hold
        # every worker.
        share = max(
            1, min(settings.config.max_graph_workers_per_user, self.pool_size - 1)
        )
        # Counted on a snapshot: a run's done-callback can drop an owner mid-count.
        held = list(self._run_owners.values()).count(user_id)
        return held < share + depth

    def _update_prompt_metrics(self):
        active_count = len(self.active_graph_runs)
        active_runs_gauge.set(active_count)
        if self.stop_consuming.is_set():
            utilization_gauge.set(1.0)
        else:
            utilization_gauge.set(active_count / self.pool_size)

    def _stop_message_consumers(
        self, thread: threading.Thread, client: SyncRabbitMQ, prefix: str
    ):
        try:
            channel = client.get_channel()
            channel.connection.add_callback_threadsafe(lambda: channel.stop_consuming())

            thread.join(timeout=300)
            if thread.is_alive():
                logger.warning(
                    f"{prefix} ⚠️ Run thread did not finish in time, forcing disconnect"
                )

            client.disconnect()
            logger.info(f"{prefix} ✅ Run client disconnected")
        except Exception as e:
            logger.warning(f"{prefix} ⚠️ Error disconnecting run client: {type(e)} {e}")

    def cleanup(self):
        """Override cleanup to implement graceful shutdown with active execution waiting."""
        prefix = f"[{self.service_name}][on_graph_executor_stop {os.getpid()}]"
        logger.info(f"{prefix} 🧹 Starting graceful shutdown...")

        # Signal the consumer thread to stop (thread-safe)
        try:
            self.stop_consuming.set()
            run_channel = self.run_client.get_channel()
            run_channel.connection.add_callback_threadsafe(
                lambda: run_channel.stop_consuming()
            )
            logger.info(f"{prefix} ✅ Exec consumer has been signaled to stop")
        except Exception as e:
            logger.warning(
                f"{prefix} ⚠️ Error signaling consumer to stop: {type(e)} {e}"
            )

        # Wait for active executions to complete. Runs finish under this loop and
        # their done-callbacks pop them from the map, so every walk is over a copy.
        try:
            if self.active_graph_runs:
                logger.info(
                    f"{prefix} ⏳ Waiting for {len(self.active_graph_runs)} active executions to complete..."
                )

                max_wait = GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS
                wait_interval = self.shutdown_poll_seconds
                waited = 0

                while waited < max_wait:
                    self._cleanup_completed_runs()
                    if not self.active_graph_runs:
                        logger.info(f"{prefix} ✅ All active executions completed")
                        break
                    else:
                        ids = [k.split("-")[0] for k in list(self.active_graph_runs)]
                        logger.info(
                            f"{prefix} ⏳ Still waiting for {len(ids)} executions: {ids}"
                        )

                        for graph_exec_id in list(self.active_graph_runs):
                            if lock := self._execution_locks.get(graph_exec_id):
                                lock.refresh()

                    sleep(wait_interval)
                    waited += wait_interval

                if self.active_graph_runs:
                    logger.warning(
                        f"{prefix} ⚠️ {len(self.active_graph_runs)} executions still running after {max_wait}s"
                    )
                else:
                    logger.info(f"{prefix} ✅ All executions completed gracefully")
        except Exception:
            # The steps below release this pod's locks and messages; skipping them
            # leaves the runs held by a pod that is about to exit.
            logger.exception(f"{prefix} ⚠️ Stopped waiting for active executions")

        # Shutdown the executor
        try:
            self.executor.shutdown(cancel_futures=True, wait=False)
            logger.info(f"{prefix} ✅ Executor shutdown completed")
        except Exception as e:
            logger.warning(f"{prefix} ⚠️ Error during executor shutdown: {type(e)} {e}")

        # Release remaining execution locks
        try:
            for lock in list(self._execution_locks.values()):
                lock.release()
            self._execution_locks.clear()
            logger.info(f"{prefix} ✅ Released execution locks")
        except Exception as e:
            logger.warning(f"{prefix} ⚠️ Failed to release all locks: {e}")

        # Disconnect the run execution consumer
        self._stop_message_consumers(
            self.run_thread,
            self.run_client,
            prefix + " [run-consumer]",
        )
        self._stop_message_consumers(
            self.cancel_thread,
            self.cancel_client,
            prefix + " [cancel-consumer]",
        )

        # Drain any in-flight cost log tasks before exit so we don't silently
        # drop INSERT operations during deployments.
        loop = getattr(self, "node_execution_loop", None)
        if loop is not None and loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(
                    drain_pending_cost_logs(), loop
                ).result(timeout=10)
                logger.info(f"{prefix} ✅ Cost log tasks drained")
            except Exception as e:
                logger.warning(f"{prefix} ⚠️ Failed to drain cost log tasks: {e}")

        logger.info(f"{prefix} ✅ Finished GraphExec cleanup")

        super().cleanup()


# ------- UTILITIES ------- #


def get_db_client() -> "DatabaseManagerClient":
    return get_database_manager_client()


def get_db_async_client() -> "DatabaseManagerAsyncClient":
    return get_database_manager_async_client()


@func_retry
async def send_async_execution_update(
    entry: GraphExecution | NodeExecutionResult | None,
) -> None:
    if entry is None:
        return
    await get_async_execution_event_bus().publish(entry)


@func_retry
def send_execution_update(entry: GraphExecution | NodeExecutionResult | None):
    if entry is None:
        return
    return get_execution_event_bus().publish(entry)


async def async_update_node_execution_status(
    db_client: "DatabaseManagerAsyncClient",
    exec_id: str,
    status: ExecutionStatus,
    execution_data: BlockInput | None = None,
    stats: dict[str, Any] | None = None,
) -> NodeExecutionResult:
    """Sets status and fetches+broadcasts the latest state of the node execution"""
    exec_update = await db_client.update_node_execution_status(
        exec_id, status, execution_data, stats
    )
    await send_async_execution_update(exec_update)
    return exec_update


def update_node_execution_status(
    db_client: "DatabaseManagerClient",
    exec_id: str,
    status: ExecutionStatus,
    execution_data: BlockInput | None = None,
    stats: dict[str, Any] | None = None,
) -> NodeExecutionResult:
    """Sets status and fetches+broadcasts the latest state of the node execution"""
    exec_update = db_client.update_node_execution_status(
        exec_id, status, execution_data, stats
    )
    send_execution_update(exec_update)
    return exec_update


_TERMINAL_RUN_STATUSES = frozenset(
    {ExecutionStatus.COMPLETED, ExecutionStatus.FAILED, ExecutionStatus.TERMINATED}
)


def _record_terminal_status(status: "ExecutionStatus | None") -> None:
    """Feed the run-outcome counter exactly once, at the terminal transition."""
    if status is not None and status in _TERMINAL_RUN_STATUSES:
        record_graph_run_completion(status.value)


async def async_update_graph_execution_state(
    db_client: "DatabaseManagerAsyncClient",
    graph_exec_id: str,
    status: ExecutionStatus | None = None,
    stats: GraphExecutionStats | None = None,
) -> GraphExecution | None:
    """Sets status and fetches+broadcasts the latest state of the graph execution"""
    graph_update = await db_client.update_graph_execution_stats(
        graph_exec_id, status, stats
    )
    if graph_update:
        _record_terminal_status(status)
        await send_async_execution_update(graph_update)
    else:
        logger.error(f"Failed to update graph execution stats for {graph_exec_id}")
    return graph_update


def update_graph_execution_state(
    db_client: "DatabaseManagerClient",
    graph_exec_id: str,
    status: ExecutionStatus | None = None,
    stats: GraphExecutionStats | None = None,
) -> GraphExecution | None:
    """Sets status and fetches+broadcasts the latest state of the graph execution"""
    graph_update = db_client.update_graph_execution_stats(graph_exec_id, status, stats)
    if graph_update:
        _record_terminal_status(status)
        send_execution_update(graph_update)
    else:
        logger.error(f"Failed to update graph execution stats for {graph_exec_id}")
    return graph_update


@asynccontextmanager
async def synchronized(key: str, timeout: int = settings.config.cluster_lock_timeout):
    r = await redis.get_redis_async()
    lock: AsyncRedisLock = r.lock(f"lock:{key}", timeout=timeout)
    try:
        await lock.acquire()
        yield
    finally:
        if await lock.locked() and await lock.owned():
            try:
                await lock.release()
            except Exception as e:
                logger.warning(f"Failed to release lock for key {key}: {e}")


def increment_execution_count(user_id: str) -> int:
    """
    Increment the execution count for a given user,
    this will be used to charge the user for the execution cost.

    Uses :func:`incr_with_ttl_sync` so INCR and EXPIRE run atomically via
    MULTI/EXEC — previously this was a bare INCR followed by a separate
    EXPIRE which could orphan the counter (no TTL) if the process died
    between the two commands.
    """
    r = redis.get_redis()
    k = f"uec:{user_id}"  # User Execution Count global key
    return incr_with_ttl_sync(r, k, settings.config.execution_counter_expiration_time)
