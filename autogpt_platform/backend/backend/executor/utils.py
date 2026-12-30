import asyncio
import logging
import math
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import Future
from typing import (
    Any,
    Callable,
    Iterator,
    Literal,
    Mapping,
    Optional,
    TypeVar,
    cast,
    get_args,
)

from prisma.enums import ReviewStatus
from pydantic import BaseModel, Field, JsonValue, ValidationError

from backend.api.features.experts import scheduling as experts_scheduling
from backend.api.features.library import db as library_db
from backend.api.features.orgs.db import resolve_member_tenancy
from backend.blocks import get_block
from backend.blocks._base import Block, BlockCostType, BlockSchema, BlockType
from backend.blocks._platform_credentials import (
    is_platform_credential,
    platform_credentials_refused_message,
)
from backend.copilot.rate_limit import UserPaywalledError
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data import human_review as human_review_db
from backend.data import onboarding as onboarding_db
from backend.data import user as user_db
from backend.data import workspace as workspace_db

# Import dynamic field utilities from centralized location
from backend.data.block import BlockInput, BlockOutputEntry
from backend.data.block_cost_config import BLOCK_COSTS, compute_token_credits
from backend.data.block_preflight_estimates import get_preflight_estimate
from backend.data.credit import UsageTransactionMetadata, get_user_credit_model
from backend.data.db import prisma
from backend.data.db_accessors import credit_db
from backend.data.db_accessors import experts_db as get_experts_db
from backend.data.db_accessors import spend_approval_db, team_expert_chats_db
from backend.data.dynamic_fields import apply_input_defaults, merge_execution_input
from backend.data.entitlement import require_entitlement
from backend.data.execution import (
    ExecutionContext,
    ExecutionStatus,
    ExecutionTrigger,
    GraphExecutionMeta,
    GraphExecutionStats,
    GraphExecutionWithNodes,
    NodesInputMasks,
    check_node_input_counts,
)
from backend.data.graph import GraphModel, GraphSettings, Node, picked_files
from backend.data.model import (
    PLATFORM_FUNDED_COST_KEY,
    APIKeyCredentials,
    CredentialsFieldInfo,
    CredentialsMetaInput,
    GraphInput,
    NodeExecutionStats,
    is_platform_funded_managed,
    is_refused_sdk_default,
    sdk_default_refused_message,
)
from backend.data.org_credit import spend_org_credits
from backend.data.rabbitmq import (
    AsyncRabbitMQ,
    Exchange,
    ExchangeType,
    Queue,
    RabbitMQConfig,
)
from backend.data.user import is_user_refused
from backend.executor.input_depth import (
    validate_graph_input_depth,
    validate_starting_node_input_depth,
)
from backend.executor.nesting import nested_context, resumed_chain
from backend.executor.run_credentials import RunCredentials
from backend.executor.run_started import report_started_run
from backend.integrations.credential_scope import (
    TeamExpertActor,
    acting_as,
    acting_team_expert,
    usable_here,
)
from backend.integrations.credentials_store import (
    CredentialsSnapshot,
    IntegrationCredentialsStore,
    is_system_credential,
    provider_matches,
    retired_system_credential_message,
)
from backend.integrations.expert_connections import (
    connections_of_chat,
    team_expert_actor,
    turn_connections,
)
from backend.monitoring.instrumentation import record_graph_execution
from backend.util import product_analytics
from backend.util.clients import (
    get_async_execution_event_bus,
    get_async_execution_queue,
    get_database_manager_async_client,
    get_integration_credentials_store,
)
from backend.util.concurrency import gather_bounded
from backend.util.exceptions import (
    ExpertNotFoundError,
    ExpertPrivateTenancyNotFoundError,
    ExpertRunPausedError,
    GraphNotAccessibleError,
    GraphNotFoundError,
    GraphNotInLibraryError,
    GraphValidationError,
    InsufficientBalanceError,
    InvalidInputError,
    NotAuthorizedError,
    NotFoundError,
    UserBannedError,
)
from backend.util.json import dumps as json_dumps
from backend.util.logging import TruncatedLogger, is_structured_logging_enabled
from backend.util.settings import Config
from backend.util.type import ConversionError, coerce_inputs_to_schema
from backend.util.url_redaction import mask_credential

config = Config()
logger = TruncatedLogger(logging.getLogger(__name__), prefix="[GraphExecutorUtil]")

RUN_OUTSIDE_ORG_REFUSAL = (
    "You aren't a member of the organization or team this workflow would run "
    "in, so it wasn't started."
)
# The most a run may store and hand to its blocks, counting every copy.
MAX_RUN_INPUT_BYTES = 8 * 1024 * 1024
# A credentials title is only a label; this is what a node gets of it.
MAX_CREDENTIALS_TITLE_LENGTH = 256
# How many of a run's child runs one stop stops at a time, and the most each waits
# on a running child; that child's own parent stops it again once it is cancelled.
CHILD_STOP_CONCURRENCY = 4
CHILD_STOP_WAIT_SECONDS = 1.0
# How long a batch of cancels may take to send; a stop sends its run's cancel again.
CANCELS_TIMEOUT_SECONDS = 5.0
# How often a wait for a run to end reads its status.
STATUS_POLL_SECONDS = 0.1

# ============ Resource Helpers ============ #


class LogMetadata(TruncatedLogger):
    def __init__(
        self,
        logger: logging.Logger,
        user_id: str,
        graph_eid: str,
        graph_id: str,
        node_eid: str,
        node_id: str,
        block_name: str,
        max_length: int = 1000,
    ):
        metadata = {
            "component": "ExecutionManager",
            "user_id": user_id,
            "graph_eid": graph_eid,
            "graph_id": graph_id,
            "node_eid": node_eid,
            "node_id": node_id,
            "block_name": block_name,
        }
        prefix = (
            "[ExecutionManager]"
            if is_structured_logging_enabled()
            else f"[ExecutionManager|uid:{user_id}|gid:{graph_id}|nid:{node_id}]|geid:{graph_eid}|neid:{node_eid}|{block_name}]"  # noqa
        )
        super().__init__(
            logger,
            max_length=max_length,
            prefix=prefix,
            metadata=metadata,
        )


# ============ Execution Cost Helpers ============ #


def execution_usage_cost(execution_count: int) -> tuple[int, int]:
    """
    Calculate the cost of executing a graph based on the current number of node executions.

    Args:
        execution_count: Number of node executions

    Returns:
        Tuple of cost amount and the number of execution count that is included in the cost.
    """
    return (
        (
            config.execution_cost_per_threshold
            if execution_count % config.execution_cost_count_threshold == 0
            else 0
        ),
        config.execution_cost_count_threshold,
    )


def block_usage_cost(
    block: Block,
    input_data: BlockInput,
    data_size: float = 0,
    run_time: float = 0,
    stats: NodeExecutionStats | None = None,
    use_preflight_estimate: bool = True,
    pre_flight_resolved_model: str | None = None,
) -> tuple[int, BlockInput]:
    """Calculate the credit charge for a block invocation.

    Two calling contexts:
      - Pre-flight (no stats): charge the fixed floor / historical-average
        estimate. SECOND/ITEMS/COST_USD types fall back to 0 only when no
        estimate is registered for the block in `block_preflight_estimates.json`.
      - Post-flight (stats populated): dynamic types consume the captured
        stats to compute the actual charge.

    Which model is priced (`_with_schema_defaults`): a run that has started
    is priced on the model it recorded when it started, never on today's
    date. A caller after a run passes the run's ``stats``, whose
    ``resolved_model`` is that record; only the pre-flight price of a run
    that has started (settlement's baseline when none was pinned) passes the
    record as ``pre_flight_resolved_model`` instead. A caller passing neither
    prices the model a run starting now would run: right before a run, wrong
    after one. ``block_usage_cost_test`` names the callers that may.

    For SECOND/ITEMS/TOKENS cost entries, ``cost_amount`` is interpreted as
    "credits per ``cost_divisor`` units" — e.g. ``cost_amount=1,
    cost_divisor=10`` under SECOND means "1 credit per 10 seconds".

    ``use_preflight_estimate`` (default True) enables the historical-average
    pre-flight charge for SECOND/ITEMS/COST_USD types. Callers that have NO
    post-flight reconciliation step (e.g. the direct block-execute API
    endpoints, which bypass the executor manager) MUST pass False — otherwise
    the estimate becomes the final charge and users are over- or undercharged
    relative to their actual run cost. The executor pre-flight path keeps the
    default since reconciliation always follows there.
    """
    block_costs = BLOCK_COSTS.get(type(block))
    if not block_costs:
        return 0, {}

    input_data = _with_schema_defaults(
        block,
        input_data,
        pre_flight_resolved_model or (stats.resolved_model if stats else None),
    )
    is_preflight = stats is None and run_time == 0 and use_preflight_estimate

    for block_cost in block_costs:
        if not _is_cost_filter_match(block_cost.cost_filter, input_data):
            continue

        if block_cost.cost_type == BlockCostType.RUN:
            return block_cost.cost_amount, block_cost.cost_filter

        if block_cost.cost_type == BlockCostType.BYTE:
            return (
                int(data_size * block_cost.cost_amount),
                block_cost.cost_filter,
            )

        if block_cost.cost_type == BlockCostType.SECOND:
            if is_preflight:
                return get_preflight_estimate(block.id), block_cost.cost_filter
            # Ceil so partial divisor-units still bill — avoids 0-credit leaks
            # on sub-divisor runs (e.g. 1s on a `1cr / 3s` block).
            seconds = _coerce_seconds(run_time, stats)
            credits = (
                math.ceil(seconds / block_cost.cost_divisor) * block_cost.cost_amount
                if seconds > 0
                else 0
            )
            return credits, block_cost.cost_filter

        if block_cost.cost_type == BlockCostType.ITEMS:
            if is_preflight:
                return get_preflight_estimate(block.id), block_cost.cost_filter
            # Ceil so partial buckets still bill — avoids 0-credit leaks on
            # single-item returns under a >1 divisor (e.g. Apollo 1cr/2-items).
            items = _coerce_items(stats)
            credits = (
                math.ceil(items / block_cost.cost_divisor) * block_cost.cost_amount
                if items > 0
                else 0
            )
            return credits, block_cost.cost_filter

        if block_cost.cost_type == BlockCostType.COST_USD:
            if is_preflight:
                return get_preflight_estimate(block.id), block_cost.cost_filter
            usd = _coerce_usd(stats)
            return (
                max(0, math.ceil(usd * block_cost.cost_amount)),
                block_cost.cost_filter,
            )

        if block_cost.cost_type == BlockCostType.TOKENS:
            return (
                compute_token_credits(input_data, stats),
                block_cost.cost_filter,
            )

    return 0, {}


async def charge_for_direct_block_execution(
    user_id: str,
    block: Block,
    input_data: BlockInput,
    *,
    source: Literal["internal", "external"],
    execution_context: ExecutionContext,
) -> None:
    """Pre-flight charge for a direct block-execute API call.

    A block run directly is charged in the request that admits it, before it
    runs, so that request decides its ledger, once: *execution_context* is
    built from the organization and team the request was admitted in, and
    the block then runs under that same context. The charge goes to that
    organization's wallet (`spend_org_credits`, which bills a personal
    organization's owner and refuses anyone else's spend there), as a queued
    run's blocks go to the ledger pinned when it was admitted
    (`billing.billed_org_id`). A context with no organization charges the
    caller's own wallet.

    Shared by both ``POST /api/blocks/{id}/execute`` (internal UI) and
    ``POST /api/v1/blocks/{id}/execute`` (external API key) so the two
    routes stay in lock-step on cost calculation, transaction metadata,
    and 402 mapping. ``source`` is recorded in the credit-history
    ``reason`` so transactions remain attributable to the originating
    surface.

    Dynamic-cost blocks (TOKENS / COST_USD / SECOND / ITEMS) are NOT charged
    on this code path — they return 0 from ``block_usage_cost`` because we
    pass ``use_preflight_estimate=False``. The estimate path is only safe
    when post-flight reconciliation follows (executor/manager.py); the
    direct block-execute API endpoints bypass the manager and have no
    reconciliation step, so charging the estimate would lock in an
    incorrect amount with no chance to settle the delta.
    """
    cost, cost_filter = block_usage_cost(
        block, input_data, use_preflight_estimate=False
    )
    if cost <= 0:
        return
    metadata = UsageTransactionMetadata(
        block_id=block.id,
        block=block.name,
        input=cost_filter,
        reason=f"Direct {source} block execution of {block.name}",
    )
    if organization_id := execution_context.organization_id:
        await spend_org_credits(
            org_id=organization_id,
            user_id=user_id,
            amount=cost,
            team_id=execution_context.team_id,
            metadata=metadata.model_dump(),
        )
        return
    credit_model = await get_user_credit_model(user_id)
    await credit_model.spend_credits(user_id=user_id, cost=cost, metadata=metadata)


def _coerce_seconds(run_time: float, stats: NodeExecutionStats | None) -> float:
    if run_time > 0:
        return run_time
    if stats and stats.walltime > 0:
        return stats.walltime
    return 0.0


def _coerce_items(stats: NodeExecutionStats | None) -> int:
    if not stats or stats.provider_cost is None:
        return 0
    # provider_cost is a raw item count only when explicitly typed 'items';
    # a None type likely means USD (resolve_tracking defaults), so reject it
    # here to avoid misreading a fractional dollar amount as an item count.
    if stats.provider_cost_type != "items":
        return 0
    return max(0, int(stats.provider_cost))


def _coerce_usd(stats: NodeExecutionStats | None) -> float:
    if not stats or stats.provider_cost is None:
        return 0.0
    # provider_cost is billable only when tagged as cost_usd — otherwise it
    # encodes a non-dollar quantity (e.g. items) that would wildly over-bill.
    if stats.provider_cost_type and stats.provider_cost_type != "cost_usd":
        return 0.0
    return max(0.0, float(stats.provider_cost))


def _with_schema_defaults(
    block: Block, input_data: BlockInput, resolved_model: str | None
) -> BlockInput:
    """The input `Block._execute` runs on: `None` values dropped, values coerced
    to the schema's types as `validate_exec` does (an Orchestrator tool call's
    arguments are priced before it), what the schema fills from the other inputs
    (`fill_omitted_input`), then its defaults, and each LLM model as the block
    runs it (`Block.with_retired_models_replaced`). Cost filters are matched
    against this, with each credentials input marked by whether the platform
    pays for its key.

    ``resolved_model`` is the model a run recorded when it started
    (`NodeExecutionStats.resolved_model`), and a run that has started is
    priced on it: a node still running at 00:00 UTC on its model's shutdown
    date ran the model itself, and settles at that model's rates. Given None,
    before a run starts, the model a run starting now runs: a switched-off
    model's fallback from its shutdown date."""
    defaults = {
        name: field.get_default(call_default_factory=True)
        for name, field in block.input_schema.model_fields.items()
        if not field.is_required()
    }
    provided = {k: v for k, v in input_data.items() if v is not None}
    try:
        coerce_inputs_to_schema(provided, block.input_schema)
    except ConversionError:
        pass  # the others are coerced; the run refuses the one that can't be
    provided = block.input_schema.fill_omitted_input(provided)
    merged = block.with_retired_models_replaced(
        {**defaults, **provided}, resolved_model
    )
    for field_name in block.input_schema.get_credentials_fields():
        if isinstance(credentials := merged.get(field_name), dict):
            merged[field_name] = {
                **credentials,
                PLATFORM_FUNDED_COST_KEY: is_platform_funded_managed(
                    str(credentials.get("id") or "")
                ),
            }
    return merged


def _is_cost_filter_match(cost_filter: BlockInput, input_data: BlockInput) -> bool:
    """
    Filter rules:
      - If cost_filter is an object, then check if cost_filter is the subset of input_data
      - Otherwise, check if cost_filter is equal to input_data.
      - Undefined, null, and empty string are considered as equal.
    """
    if not isinstance(cost_filter, dict) or not isinstance(input_data, dict):
        return cost_filter == input_data

    return all(
        (not input_data.get(k) and not v)
        or (input_data.get(k) and _is_cost_filter_match(v, input_data[k]))
        for k, v in cost_filter.items()
    )


# ============ Execution Input Helpers ============ #

# Dynamic field utilities are now imported from backend.data.dynamic_fields


def _clear_unset_optional_credentials(
    schema: type[BlockSchema], data: BlockInput
) -> BlockInput:
    """Set optional credentials fields that carry no credential id to None."""
    required_fields = schema.get_required_fields()
    cleared = {
        field_name: None
        for field_name in schema.get_credentials_fields()
        if field_name not in required_fields
        and isinstance(value := data.get(field_name), dict)
        and not value.get("id")
    }
    return {**data, **cleared} if cleared else data


class InputMismatchError(ValueError):
    """A value the node can't use; unlike missing input, waiting won't fix it.
    ``data`` is the resolved input the node is queued with to fail."""

    def __init__(self, message: str, data: BlockInput, log_message: str | None = None):
        super().__init__(message)
        self.data = data
        # The message quotes the value; a log line shouldn't.
        self.log_message = log_message or message


def validate_exec(
    node: Node,
    data: BlockInput,
    resolve_input: bool = True,
    dry_run: bool = False,
    raise_on_mismatch: bool = False,
    trigger_setup: bool = False,
) -> tuple[BlockInput | None, str]:
    """
    Validate the input data for a node execution.

    Args:
        node: The node to execute.
        data: The input data for the node execution.
        resolve_input: Whether to resolve dynamic pins into dict/list/object.
        dry_run: When True, credential fields are allowed to be missing — they
            will be substituted with a sentinel so the node can be queued and
            later executed via simulate_block.
        raise_on_mismatch: When True, a value that can't be converted or
            doesn't match the schema raises ``InputMismatchError``, so the
            caller can tell it apart from missing input.
        trigger_setup: Validate a trigger before its first event: absent
            credential fields and a webhook block's ``payload`` are left out of
            the missing-input and schema checks; everything else is validated as
            for a real run.

    Returns:
        A tuple of the validated data and the block name.
        If the data is invalid, the first element will be None, and the second element
        will be an error message.
        If the data is valid, the first element will be the resolved input data, and
        the second element will be the block name.
    """
    node_block = get_block(node.block_id)
    if not node_block:
        return None, f"Block for {node.block_id} not found."
    schema = node_block.input_schema

    # Input data (without default values) should contain all required fields.
    error_prefix = f"Input data missing or mismatch for `{node_block.name}`:"
    if missing_links := schema.get_missing_links(data, node.input_links):
        return None, f"{error_prefix} unpopulated links {missing_links}"

    # For dry runs, supply sentinel values for any missing credential fields so
    # the node can be queued — simulate_block never calls the real API anyway.
    # The queued input keeps the None, so when the node runs a None here is a
    # placeholder too, unless its pin is linked: that None was really sent.
    placeholders: set[str] = set()
    if dry_run:
        linked_pins = {link.sink_name for link in node.input_links}
        for field_name in schema.get_credentials_fields():
            if data.get(field_name) is None and field_name not in linked_pins:
                data = {**data, field_name: None}
                placeholders.add(field_name)

    # A linked value must follow every default so it overrides it at any depth.
    input_default = schema.get_input_defaults(node.input_default)
    data = apply_input_defaults(data, input_default)
    if resolve_input:
        data = merge_execution_input(data)

    # An optional credentials field holding an id-less object (e.g. `{}`) means
    # "not configured". Treat it like an unset field so it doesn't fail the
    # nested credentials schema below; required fields stay strict. An MCP
    # tool's arguments stand in for the block's inputs here, and a tool may
    # declare its own `credentials`, so those are left as they are.
    if node_block.block_type != BlockType.MCP_TOOL:
        data = _clear_unset_optional_credentials(schema, data)

    # Coerce first: some blocks' missing-input checks read the converted values.
    # A value that can't be converted is reported after that check, so a node
    # still missing input keeps waiting.
    conversion_error: ConversionError | None = None
    try:
        coerce_inputs_to_schema(data, schema)
    except ConversionError as e:
        conversion_error = e

    unchecked_fields: set[str] = set()
    if trigger_setup:
        unchecked_fields = {
            f for f in schema.get_credentials_fields() if data.get(f) is None
        }
        if node_block.block_type in (BlockType.WEBHOOK, BlockType.WEBHOOK_MANUAL):
            unchecked_fields.add("payload")

    # Input data post-merge should contain all required fields from the schema.
    if missing_input := schema.get_missing_input(data) - unchecked_fields:
        if dry_run:
            # In dry-run mode all missing inputs are tolerated — simulate_block()
            # generates synthetic outputs without needing real input values.
            pass
        else:
            return None, f"{error_prefix} missing input {missing_input}"

    # A required input that arrived as None is skipped, as before, not failed:
    # None is sometimes sent on purpose. A dry run's credential placeholders
    # didn't arrive, so they don't count.
    asked_to_raise = raise_on_mismatch
    raise_on_mismatch = raise_on_mismatch and not any(
        data.get(name, "") is None
        for name in schema.get_required_fields()
        if name not in placeholders
    )

    # A value that can't be converted fails dry runs too, so the builder learns
    # the wiring is wrong.
    if conversion_error:
        error_message = f"{error_prefix} {conversion_error}"
        log_message = f"{error_prefix} `{conversion_error.field}` can't be converted"
        if raise_on_mismatch:
            raise InputMismatchError(error_message, data, log_message)
        logger.warning(log_message)
        # The executor, which asks for a raise, logs the message it gets here.
        return None, log_message if asked_to_raise else error_message

    # Last validation: Validate the input values against the schema.
    # Skip for dry runs — simulate_block doesn't use real inputs, and sentinel
    # credential values (None) would fail JSON-schema type/required checks.
    if not dry_run:
        if error := schema.get_mismatch_error(data, exclude_fields=unchecked_fields):
            error_message = f"{error_prefix} {error}"
            if raise_on_mismatch:
                raise InputMismatchError(error_message, data)
            logger.warning(error_message)
            return None, error_message

    return data, node_block.name


# ---------------------------------------------------------------------------
# Credential validation error message templates.
#
# These constants are the single source of truth for the error messages
# emitted by ``_validate_node_input_credentials``.  Both the raise sites
# below and the public matcher ``is_credential_validation_error_message``
# reference them, so adding a new credential error means adding a
# constant here — the matcher and tests stay in sync automatically.
#
# If you add a new credential error string, also add its constant to
# ``_CREDENTIAL_ERROR_MARKERS`` below so the copilot's credential-race
# fallback continues to recognise it.
# ---------------------------------------------------------------------------
CRED_ERR_REQUIRED = "These credentials are required"
CRED_ERR_INVALID_PREFIX = "Invalid credentials:"
CRED_ERR_INVALID_TYPE_MISMATCH = "Invalid credentials: type/provider mismatch"
CRED_ERR_NOT_AVAILABLE_PREFIX = "Credentials not available:"
CRED_ERR_UNKNOWN_PREFIX = "Unknown credentials #"

# Markers used by ``is_credential_validation_error_message`` to classify a
# message. Each entry is (match_mode, lowercased_marker) — "exact" means
# the full message must equal the marker, "prefix" means it must start
# with the marker.
_MatchMode = Literal["exact", "prefix"]
_CREDENTIAL_ERROR_MARKERS: tuple[tuple[_MatchMode, str], ...] = (
    ("exact", CRED_ERR_REQUIRED.lower()),
    # NOTE: CRED_ERR_INVALID_TYPE_MISMATCH is intentionally omitted here —
    # the "prefix" entry for CRED_ERR_INVALID_PREFIX already covers it (since
    # CRED_ERR_INVALID_TYPE_MISMATCH starts with "Invalid credentials:").
    ("prefix", CRED_ERR_INVALID_PREFIX.lower()),
    ("prefix", CRED_ERR_NOT_AVAILABLE_PREFIX.lower()),
    ("prefix", CRED_ERR_UNKNOWN_PREFIX.lower()),
)


def is_credential_validation_error_message(message: str) -> bool:
    """Return True if *message* came from the credential gate in
    :func:`_validate_node_input_credentials`.

    Kept as a public module-level helper so other layers (e.g. the
    copilot tool that rebuilds the inline credentials setup card on a
    credential race) can distinguish credential failures from other
    graph validation errors without redefining the string list.

    Drift prevention: raise sites and this matcher both reference the
    ``CRED_ERR_*`` constants defined above, and
    ``test_credential_error_markers_cover_all_raise_sites`` exercises
    every branch of ``_validate_node_input_credentials`` to assert the
    emitted messages are recognised.
    """
    lower = message.lower()
    for mode, marker in _CREDENTIAL_ERROR_MARKERS:
        if mode == "exact" and lower == marker:
            return True
        if mode == "prefix" and lower.startswith(marker):
            return True
    return False


async def _validate_node_input_credentials(
    graph: GraphModel,
    user_id: str,
    nodes_input_masks: Optional[NodesInputMasks] = None,
    user_credentials: CredentialsSnapshot | None = None,
) -> tuple[dict[str, dict[str, str]], set[str]]:
    """
    Checks all credentials for all nodes of the graph and returns structured errors
    and a set of nodes that should be skipped due to optional missing credentials.
    *user_credentials* is the snapshot to read them from, which a caller passes
    to learn afterwards whether the store could be read at all.

    Returns:
        tuple[
            dict[node_id, dict[field_name, error_message]]: Credential validation errors per node,
            set[node_id]: Nodes that should be skipped (optional credentials not configured)
        ]
    """
    credential_errors: dict[str, dict[str, str]] = defaultdict(dict)
    nodes_to_skip: set[str] = set()
    linked_inputs = _linked_inputs(graph)
    if user_credentials is None:
        user_credentials = _credentials_snapshot(user_id)
    # Read only once an expired key needs dating in the user's own zone.
    user_timezone: str | None = None

    for node in graph.nodes:
        block = node.block

        # Find any fields of type CredentialsMetaInput
        credentials_fields = block.input_schema.get_credentials_fields()
        auto_credentials_fields = block.input_schema.get_auto_credentials_fields()
        if not credentials_fields and not auto_credentials_fields:
            continue

        # Track if any credential field is missing for this node
        has_missing_credentials = False

        # Local helper: mark the node as skippable when a per-field branch
        # decides the field is optional-and-missing. We add to
        # `nodes_to_skip` here rather than relying on the post-loop
        # guard — that guard only fires when the NODE-level
        # ``is_creds_optional`` is True. For auto-credential fields the
        # optionality can be field-level (``_is_optional_picker``), so
        # deferring would let the node silently pass validation and then
        # crash in ``_acquire_auto_credentials`` at runtime. See Cursor
        # thread PRRT_kwDOJKSTjM58r_37. Defined once per node (not per
        # field) to avoid redefining the closure each inner-loop
        # iteration — see Cursor thread PRRT_kwDOJKSTjM58sEDe.
        def _mark_optional_skip() -> None:
            nonlocal has_missing_credentials
            has_missing_credentials = True
            nodes_to_skip.add(node.id)

        # A credential field is optional if the node metadata says so, or if
        # the block schema declares a default for the field.
        required_fields = block.input_schema.get_required_fields()
        is_creds_optional = node.credentials_optional
        credentials_fields_info = block.input_schema.get_credentials_fields_info()

        for field_name, credentials_meta_type in credentials_fields.items():
            field_info = credentials_fields_info[field_name]
            reference_only = field_info.credential_reference_only
            field_is_optional = is_creds_optional or field_name not in required_fields
            if field_info.discriminator and field_name not in required_fields:
                discriminator_value = node.input_default.get(field_info.discriminator)
                if (
                    nodes_input_masks
                    and (node_input_mask := nodes_input_masks.get(node.id))
                    and field_info.discriminator in node_input_mask
                ):
                    discriminator_value = node_input_mask[field_info.discriminator]
                if not field_info.requires_credentials(discriminator_value):
                    continue
            try:
                field_value = None
                if (
                    nodes_input_masks
                    and (node_input_mask := nodes_input_masks.get(node.id))
                    and field_name in node_input_mask
                ):
                    field_value = node_input_mask[field_name]
                elif field_name in node.input_default:
                    # For optional credentials, don't use input_default - treat as missing
                    # This prevents stale credential IDs from failing validation
                    if field_is_optional:
                        field_value = None
                    else:
                        field_value = node.input_default[field_name]

                # Check if credentials are missing (None, empty, or not present)
                if field_value is None or (
                    isinstance(field_value, dict) and not field_value.get("id")
                ):
                    if reference_only:
                        continue
                    has_missing_credentials = True
                    # If credential field is optional, skip instead of error
                    if field_is_optional:
                        continue  # Don't add error, will be marked for skip after loop
                    else:
                        credential_errors[node.id][field_name] = CRED_ERR_REQUIRED
                        continue

                credentials_meta = credentials_meta_type.model_validate(field_value)

            except ValidationError as e:
                # Validation error means credentials were provided but invalid
                # This should always be an error, even if optional
                credential_errors[node.id][
                    field_name
                ] = f"{CRED_ERR_INVALID_PREFIX} {e}"
                continue

            if not credentials_fit_field(
                credentials_meta, credentials_fields_info[field_name]
            ):
                credential_errors[node.id][field_name] = CRED_ERR_INVALID_TYPE_MISMATCH
                continue

            if is_refused_sdk_default(credentials_meta.id):
                credential_errors[node.id][field_name] = (
                    f"{CRED_ERR_NOT_AVAILABLE_PREFIX} "
                    f"{sdk_default_refused_message(credentials_meta.id)}"
                )
                continue

            if retired := retired_system_credential_message(credentials_meta.id):
                credential_errors[node.id][
                    field_name
                ] = f"{CRED_ERR_NOT_AVAILABLE_PREFIX} {retired}"
                continue

            if is_platform_credential(
                credentials_meta.id
            ) and block.refuses_platform_credentials_for(
                {**node.input_default, **(nodes_input_masks or {}).get(node.id, {})}
            ):
                credential_errors[node.id][field_name] = (
                    f"{CRED_ERR_NOT_AVAILABLE_PREFIX} "
                    f"{platform_credentials_refused_message(credentials_meta.provider)}"
                )
                continue

            try:
                # Fetch the corresponding Credentials and perform sanity checks.
                credentials = await user_credentials.get(credentials_meta.id)
            except Exception as e:
                # Handle any errors fetching credentials
                # If credentials were explicitly configured but unavailable, it's an error
                credential_errors[node.id][
                    field_name
                ] = f"{CRED_ERR_NOT_AVAILABLE_PREFIX} {e}"
                continue

            if not credentials:
                credential_errors[node.id][
                    field_name
                ] = f"{CRED_ERR_UNKNOWN_PREFIX}{credentials_meta.id}"
                continue

            if (
                credentials.provider != credentials_meta.provider
                or credentials.type != credentials_meta.type
            ):
                logger.warning(
                    f"Invalid credentials #{credentials.id} for node #{node.id}: "
                    "type/provider mismatch: "
                    f"{credentials_meta.type}<>{credentials.type};"
                    f"{credentials_meta.provider}<>{credentials.provider}"
                )
                credential_errors[node.id][field_name] = CRED_ERR_INVALID_TYPE_MISMATCH
                continue

            if isinstance(credentials, APIKeyCredentials) and credentials.is_expired():
                if user_timezone is None:
                    user_timezone = await _user_timezone(user_id)
                expired = credentials.expired_error(user_timezone)
                credential_errors[node.id][
                    field_name
                ] = f"{CRED_ERR_NOT_AVAILABLE_PREFIX} {expired}"
                continue

        # Validate auto-credentials (GoogleDriveFileField-based)
        # These have _credentials_id embedded in the file field data
        if auto_credentials_fields:
            for _kwarg_name, info in auto_credentials_fields.items():
                field_name = info["field_name"]
                if (node.id, field_name) in linked_inputs:
                    # An upstream block supplies the file at run time, so the
                    # stored value (possibly a leftover None) isn't what runs.
                    continue
                field_is_optional = is_creds_optional or _is_optional_picker(
                    block.input_schema, field_name
                )
                if nodes_input_masks and node.id in nodes_input_masks:
                    field_value = nodes_input_masks[node.id].get(
                        field_name, node.input_default.get(field_name)
                    )
                else:
                    field_value = node.input_default.get(field_name)

                if field_value is None:
                    # Sentry HIGH: an explicitly-None value (e.g. cleared by
                    # `stripped_for_export` on fork, or nulled by a mask) means
                    # credentials were there and are now gone. Treat as
                    # missing so optional fields hit `nodes_to_skip` and
                    # required fields surface a clean re-auth message —
                    # don't silently fall through to `_acquire_auto_credentials`
                    # which would then crash with ValueError at runtime.
                    # NOTE: this branch only fires when the key is
                    # explicitly `None`. If the field is absent from
                    # `input_default` altogether (chained from upstream
                    # via `input_links`), `.get()` also returns None — but
                    # that path is handled at execute time by
                    # `_acquire_auto_credentials` skipping fields not in
                    # `input_data`. To keep this validator from over-reaching
                    # in that case, callers set the field explicitly to
                    # `None` only for the cleared-fork scenario.
                    field_is_explicitly_none = field_name in node.input_default or (
                        nodes_input_masks
                        and node.id in nodes_input_masks
                        and field_name in nodes_input_masks[node.id]
                    )
                    if not field_is_explicitly_none:
                        continue
                    if field_is_optional:
                        _mark_optional_skip()
                        continue
                    has_missing_credentials = True
                    credential_errors[node.id][field_name] = (
                        f"{CRED_ERR_NOT_AVAILABLE_PREFIX} no file selected "
                        "for this field. Please select a file via the "
                        "picker to authenticate."
                    )
                    continue

                if field_value and isinstance(field_value, dict):
                    if "_credentials_id" not in field_value:
                        # Key removed (e.g., on fork) — needs re-auth. Use the
                        # CRED_ERR_NOT_AVAILABLE_PREFIX marker so the copilot
                        # credential-race fallback recognises this as a
                        # credentials gate failure.
                        if field_is_optional:
                            _mark_optional_skip()
                            continue
                        has_missing_credentials = True
                        credential_errors[node.id][field_name] = (
                            f"{CRED_ERR_NOT_AVAILABLE_PREFIX} authentication "
                            "missing for the selected file. Please re-select "
                            "the file to authenticate with your own account."
                        )
                        continue
                    cred_id = field_value.get("_credentials_id")
                    if cred_id is None:
                        # Explicitly None means the value is being chained in
                        # at execution time from an upstream block — skip.
                        continue
                    if not isinstance(cred_id, str) or not cred_id.strip():
                        # Non-string or empty string is a corrupted state —
                        # treat it like a missing credential so the user
                        # re-authenticates rather than silently running with
                        # no creds.
                        if field_is_optional:
                            _mark_optional_skip()
                            continue
                        has_missing_credentials = True
                        credential_errors[node.id][field_name] = (
                            f"{CRED_ERR_NOT_AVAILABLE_PREFIX} credential id "
                            "on the selected file is empty or invalid. "
                            "Please re-select the file."
                        )
                        continue
                    try:
                        creds = await user_credentials.get(cred_id)
                    except Exception as e:
                        # The store, or the call to it, couldn't be read: a
                        # failed lookup, not a missing file, so even an
                        # optional field keeps its node, and the run is
                        # refused for a retry, as a credentials field is.
                        has_missing_credentials = True
                        credential_errors[node.id][
                            field_name
                        ] = f"{CRED_ERR_NOT_AVAILABLE_PREFIX} {e}"
                        continue
                    if not creds:
                        if field_is_optional:
                            _mark_optional_skip()
                            continue
                        has_missing_credentials = True
                        credential_errors[node.id][field_name] = (
                            f"{CRED_ERR_NOT_AVAILABLE_PREFIX} the selected file "
                            "was picked with an account you can't use (it was "
                            "removed, or it belongs to someone else). Please "
                            "select the file again with an account you can use."
                        )
                        continue
                    expected_provider = info.get("config", {}).get("provider")
                    if expected_provider and not provider_matches(
                        creds.provider, expected_provider
                    ):
                        credential_errors[node.id][
                            field_name
                        ] = CRED_ERR_INVALID_TYPE_MISMATCH
                        continue
                    expected_type = info.get("config", {}).get("type")
                    if expected_type and creds.type != expected_type:
                        credential_errors[node.id][
                            field_name
                        ] = CRED_ERR_INVALID_TYPE_MISMATCH

        # If node has optional credentials and any are missing, skip the
        # node so the executor doesn't try to execute it with None creds.
        # The per-field loops above deliberately didn't record an error for
        # the optional case — the "will be marked for skip after loop"
        # contract lives here.
        # Not an MCP Tool step: its credential is its server's, which often
        # needs none, and a saved step may still carry `credentials_optional`,
        # so skipping would stop such a step from ever running. It runs
        # without one, and says so when its server wants one.
        if (
            has_missing_credentials
            and is_creds_optional
            and node.id not in credential_errors
            and block.block_type != BlockType.MCP_TOOL
        ):
            logger.info(
                f"Node #{node.id}: optional credentials not configured, skipping"
            )
            nodes_to_skip.add(node.id)

    return credential_errors, nodes_to_skip


def _credentials_snapshot(user_id: str) -> CredentialsSnapshot:
    """One user's credentials, loaded once however many lookups need them."""
    return CredentialsSnapshot(lambda: _connections_store().get_all_creds(user_id))


def _run_credentials(user_id: str, organization_id: str | None) -> RunCredentials:
    """The run's starter's own credentials in *organization_id*, where the run
    is, and the team's and the organization's they may use there; for a team's
    expert, those it was granted. Named here, as a schedule or a webhook starts a
    run outside any request that would."""
    store = _connections_store().scoped(organization_id)
    return RunCredentials(
        lambda: store.get_all_creds(user_id),
        user_id,
        organization_id,
    )


def _connections_store() -> IntegrationCredentialsStore:
    """The run's starter's own store, or a team's expert's."""
    if acting_team_expert() is not None:
        return turn_connections().store
    return get_integration_credentials_store()


def credentials_fit_field(
    credentials_meta: CredentialsMetaInput, field_info: CredentialsFieldInfo
) -> bool:
    """Whether a step's credentials are of a provider and type its field takes.

    An SDK provider's field is an untyped ``CredentialsMetaInput``, so only its
    field info, not the annotation, holds it to its provider and type.
    """
    return (
        any(provider_matches(credentials_meta.provider, p) for p in field_info.provider)
        and credentials_meta.type in field_info.supported_types
    )


async def _user_timezone(user_id: str) -> str:
    """The user's time zone setting, for dating a message they read."""
    users = user_db if prisma.is_connected() else get_database_manager_async_client()
    try:
        return (await users.get_user_by_id(user_id)).timezone
    except ValueError:  # no such user
        return "UTC"


def _is_optional_picker(input_schema: type[BlockSchema], field_name: str) -> bool:
    """Whether a block can run with nothing picked in this picker input.

    Picker fields (e.g. `GoogleDriveFileField`) always default to None, so the
    schema's required fields can't answer this; the annotation does. An
    `Optional[GoogleDriveFile]` input may stay empty and its node is skipped.
    A plain `GoogleDriveFile` input needs a file, so leaving it empty (as a
    fork or copy does) is an error the user can act on, not a silent skip.
    """
    field = input_schema.model_fields.get(field_name)
    return field is not None and type(None) in get_args(field.annotation)


def _linked_inputs(graph: GraphModel) -> set[tuple[str, str]]:
    """The (node id, input name) pairs a link supplies as a whole input, built
    once per validation so each lookup is constant time. A link into one
    attribute of an input (e.g. `spreadsheet_@_id`) can't bring the
    `_credentials_id`, so it doesn't count as the whole input."""
    return {(link.sink_id, link.sink_name) for link in graph.links}


def make_node_credentials_input_map(
    graph: GraphModel,
    graph_credentials_input: Mapping[str, CredentialsMetaInput],
) -> NodesInputMasks:
    """
    Maps credentials for an execution to the correct nodes.

    Params:
        graph: The graph to be executed.
        graph_credentials_input: A (graph_input_name, credentials_meta) map.

    Returns:
        dict[node_id, dict[field_name, CredentialsMetaRaw]]: Node credentials input map.
    """
    result: dict[str, dict[str, JsonValue]] = {}

    # Only map regular credentials (not auto_credentials, which are resolved
    # at execution time from _credentials_id in file field data)
    graph_cred_inputs = graph.regular_credentials_inputs

    for graph_input_name, (_, compatible_node_fields, _) in graph_cred_inputs.items():
        # Best-effort map: skip missing items
        if graph_input_name not in graph_credentials_input:
            continue

        credentials = _node_credentials_input(graph_credentials_input[graph_input_name])
        # Use passed-in credentials for all compatible node input fields
        for node_id, node_field_name in compatible_node_fields:
            if node_id not in result:
                result[node_id] = {}
            result[node_id][node_field_name] = dict(credentials)

    return result


def _node_credentials_input(credentials: CredentialsMetaInput) -> dict[str, JsonValue]:
    node_input = credentials.model_dump(exclude_none=True)
    if title := node_input.get("title"):
        node_input["title"] = title[:MAX_CREDENTIALS_TITLE_LENGTH]
    return node_input


async def validate_graph_with_credentials(
    graph: GraphModel,
    user_id: str,
    nodes_input_masks: Optional[NodesInputMasks] = None,
    user_credentials: CredentialsSnapshot | None = None,
) -> tuple[Mapping[str, Mapping[str, str]], set[str]]:
    """
    Validate graph including credentials and return structured errors per node,
    along with a set of nodes that should be skipped due to optional missing credentials.

    Returns:
        tuple[
            dict[node_id, dict[field_name, error_message]]: Validation errors per node,
            set[node_id]: Nodes that should be skipped (optional credentials not configured)
        ]
    """
    # Get input validation errors
    node_input_errors = GraphModel.validate_graph_get_errors(
        graph, for_run=True, nodes_input_masks=nodes_input_masks
    )

    # Get credential input/availability/validation errors and nodes to skip
    (
        node_credential_input_errors,
        nodes_to_skip,
    ) = await _validate_node_input_credentials(
        graph,
        user_id,
        nodes_input_masks,
        user_credentials=user_credentials,
    )

    # Merge credential errors with structural errors
    for node_id, field_errors in node_credential_input_errors.items():
        if node_id not in node_input_errors:
            node_input_errors[node_id] = {}
        node_input_errors[node_id].update(field_errors)

    return node_input_errors, nodes_to_skip


async def _files_out_of_reach(
    graph: GraphModel,
    graph_inputs: GraphInput,
    nodes_input_masks: NodesInputMasks,
    user_credentials: CredentialsSnapshot,
) -> dict[str, dict[str, str]]:
    """For each step and input whose stored value this run would take, and that is a file
    picked with a sign-in the run can't use: why it isn't used. Whoever starts the run
    isn't shown that file (`picked_files`), so neither may the run record it."""
    linked = _linked_inputs(graph)
    refused: dict[str, dict[str, str]] = defaultdict(dict)
    for node in graph.nodes:
        is_given = (
            node.block.block_type == BlockType.INPUT
            and node.input_default.get("name") in graph_inputs
        )
        for (*way, name), file in picked_files(node).items():
            sign_in = file["_credentials_id"]
            if (
                is_given
                or name in nodes_input_masks.get(node.id, {})
                or (node.id, name) in linked
                # Masks saved in a step aren't used by a run (`execute_node`).
                or "nodes_input_masks" in way
                or not (isinstance(sign_in, str) and sign_in)
            ):
                continue
            try:
                if await user_credentials.get(sign_in):
                    continue
                error = (
                    "the file saved here was picked with an account you can't use. "
                    "Please pick a file of your own."
                )
            except Exception:
                error = (
                    "whether you can use the file saved here can't be checked right "
                    "now. Try again in a moment, or pick a file of your own."
                )
            refused[node.id][name] = f"{CRED_ERR_NOT_AVAILABLE_PREFIX} {error}"
    return refused


def _left_out(out_of_reach: Mapping[str, Mapping[str, str]]) -> NodesInputMasks:
    """The masks that keep those stored files out of a run that goes on without them: a
    dry run, or one that skips the step."""
    return {node_id: dict.fromkeys(names) for node_id, names in out_of_reach.items()}


async def _construct_starting_node_execution_input(
    graph: GraphModel,
    user_id: str,
    graph_inputs: GraphInput,
    nodes_input_masks: Optional[NodesInputMasks] = None,
    dry_run: bool = False,
    trigger_setup: bool = False,
    organization_id: Optional[str] = None,
    user_credentials: CredentialsSnapshot | None = None,
    out_of_reach: Mapping[str, Mapping[str, str]] = {},
) -> tuple[list[tuple[str, BlockInput]], set[str]]:
    """
    Validates and prepares the input data for executing a graph.
    *organization_id* is the run's: the team's and organization's connections
    the user may use there validate as theirs do.
    This function checks the graph for starting nodes, validates the input data
    against the schema, and resolves dynamic input pins into a single list,
    dictionary, or object.

    Args:
        graph (GraphModel): The graph model to execute.
        user_id (str): The ID of the user executing the graph.
        data (GraphInput): The input data for the graph execution.
        node_credentials_map: `dict[node_id, dict[input_name, CredentialsMetaInput]]`
        dry_run: When True, skip credential validation errors (simulation needs no real creds).
        trigger_setup: Skip credential errors and a webhook block's payload checks,
            validating every other input as for a real run.
        out_of_reach: What `_files_out_of_reach` found, looked up in *user_credentials*.

    Returns:
        tuple[
            list[tuple[str, BlockInput]]: A list of tuples, each containing the node ID
                and the corresponding input data for that node.
            set[str]: Node IDs that should be skipped (optional credentials not configured)
        ]
    """
    # Use new validation function that includes credentials
    user_credentials = user_credentials or _run_credentials(user_id, organization_id)
    validation_errors, nodes_to_skip = await validate_graph_with_credentials(
        graph,
        user_id,
        nodes_input_masks,
        user_credentials=user_credentials,
    )
    checks_its_own = {
        node.id
        for node in graph.nodes
        if node.block.input_schema.get_auto_credentials_fields()
    }
    validation_errors = {
        **validation_errors,
        **{
            node_id: {**errors, **validation_errors.get(node_id, {})}
            for node_id, errors in out_of_reach.items()
            if node_id not in checks_its_own
        },
    }
    nodes_input_masks = _merge_nodes_input_masks(
        nodes_input_masks or {}, _left_out(out_of_reach)
    )
    # Dry runs simulate every block, and trigger setup runs before credentials are
    # picked: strip credential-only errors so the graph can proceed.
    if (dry_run or trigger_setup) and validation_errors:
        validation_errors = {
            node_id: {
                field: msg
                for field, msg in errors.items()
                if not is_credential_validation_error_message(msg)
            }
            for node_id, errors in validation_errors.items()
        }
        # Remove nodes that have no remaining errors
        validation_errors = {
            node_id: errors for node_id, errors in validation_errors.items() if errors
        }
    n_error_nodes = len(validation_errors)
    n_errors = sum(len(errors) for errors in validation_errors.values())
    if validation_errors:
        # Read off the snapshot, not the messages: one that couldn't be read
        # leaves "Credentials not available" errors that look like a key's.
        raise GraphValidationError(
            f"Workflow validation failed: {n_errors} issues on {n_error_nodes} nodes",
            node_errors=validation_errors,
            credentials_lookup_failed=user_credentials.failed,
        )

    nodes_input = []
    for node in graph.starting_nodes:
        input_data: BlockInput = {}
        block = node.block

        # Note block should never be executed.
        if block.block_type == BlockType.NOTE:
            continue

        # Extract request input data, and assign it to the input pin.
        if block.block_type == BlockType.INPUT:
            input_name = cast(str | None, node.input_default.get("name"))
            if input_name and input_name in graph_inputs:
                input_data = {"value": graph_inputs[input_name]}

        # Apply node input overrides
        if nodes_input_masks and (node_input_mask := nodes_input_masks.get(node.id)):
            input_data.update(node_input_mask)

        # Webhook-triggered agents cannot be executed directly without payload data.
        # Legitimate webhook triggers provide payload via nodes_input_masks above.
        if (
            block.block_type
            in (
                BlockType.WEBHOOK,
                BlockType.WEBHOOK_MANUAL,
            )
            and "payload" not in input_data
        ):
            raise ValueError(
                "This workflow is triggered by an external event (webhook) "
                "and cannot be executed directly. "
                "Please use the appropriate trigger to run this workflow."
            )

        checked, error = validate_exec(
            node,
            input_data,
            dry_run=dry_run,
            trigger_setup=trigger_setup,
        )
        if checked is None:
            raise ValueError(error)
        nodes_input.append((node.id, checked))

    if not nodes_input:
        raise ValueError(
            "No starting point found for this workflow. Add an input block, or a block with no incoming links."
        )

    return nodes_input, nodes_to_skip


async def validate_and_construct_node_execution_input(
    graph_id: str,
    user_id: str,
    graph_inputs: GraphInput,
    graph_version: Optional[int] = None,
    graph_credentials_inputs: Optional[Mapping[str, CredentialsMetaInput]] = None,
    nodes_input_masks: Optional[NodesInputMasks] = None,
    parent_graph_exec_id: str | None = None,
    dry_run: bool = False,
    organization_id: Optional[str] = None,
    team_id_restriction: Optional[str] = None,
    trigger_setup: bool = False,
) -> tuple[GraphModel, list[tuple[str, BlockInput]], NodesInputMasks, set[str]]:
    """
    Public wrapper that handles graph fetching, credential mapping, and validation+construction.
    This centralizes the logic used by both scheduler validation and actual execution.

    Args:
        graph_id: The ID of the graph to validate/construct.
        user_id: The ID of the user.
        graph_inputs: The input data for the graph execution.
        graph_version: The version of the graph to use.
        graph_credentials_inputs: Credentials inputs to use.
        nodes_input_masks: Node inputs to use.
        parent_graph_exec_id: For a sub-graph, the run whose node starts it.

    Returns:
        GraphModel: Full graph object for the given `graph_id`.
        list[tuple[node_id, BlockInput]]: Starting node IDs with corresponding inputs.
        dict[str, BlockInput]: Node input masks including all passed-in credentials.
        set[str]: Node IDs that should be skipped (optional credentials not configured).

    Raises:
        NotFoundError: If the graph is not found.
        GraphValidationError: If the graph has validation issues.
        ValueError: If there are other validation errors.
    """
    validate_graph_input_depth(graph_inputs, nodes_input_masks or {})

    if prisma.is_connected():
        gdb = graph_db
    else:
        gdb = get_database_manager_async_client()

    graph: GraphModel | None = await gdb.get_graph(
        graph_id=graph_id,
        user_id=user_id,
        version=graph_version,
        include_subgraphs=True,
        # Execution/access permission is checked by validate_graph_execution_permissions
        skip_access_check=True,
    )
    if not graph:
        raise GraphNotFoundError(f"Workflow #{graph_id} not found.")

    # Validate that the user has permission to execute this graph
    # This checks both library membership and execution permissions,
    # raising specific exceptions for appropriate error handling.
    await gdb.validate_graph_execution_permissions(
        user_id=user_id,
        graph_id=graph.id,
        graph_version=graph.version,
        is_sub_graph=parent_graph_exec_id is not None,
        parent_graph_exec_id=parent_graph_exec_id,
        organization_id=organization_id,
        team_id_restriction=team_id_restriction,
    )

    nodes_input_masks = _merge_nodes_input_masks(
        (
            make_node_credentials_input_map(graph, graph_credentials_inputs)
            if graph_credentials_inputs
            else {}
        ),
        nodes_input_masks or {},
    )
    _check_run_input_size(
        graph, graph_inputs, nodes_input_masks, graph_credentials_inputs or {}
    )

    user_credentials = _run_credentials(user_id, organization_id)
    out_of_reach = await _files_out_of_reach(
        graph, graph_inputs, nodes_input_masks, user_credentials
    )
    (
        starting_nodes_input,
        nodes_to_skip,
    ) = await _construct_starting_node_execution_input(
        graph=graph,
        user_id=user_id,
        graph_inputs=graph_inputs,
        nodes_input_masks=nodes_input_masks,
        dry_run=dry_run,
        trigger_setup=trigger_setup,
        organization_id=organization_id,
        user_credentials=user_credentials,
        out_of_reach=out_of_reach,
    )
    # Every later step reads the masks too.
    nodes_input_masks = _merge_nodes_input_masks(
        nodes_input_masks, _left_out(out_of_reach)
    )
    validate_starting_node_input_depth(starting_nodes_input)
    # Also enforced by create_graph_execution; here a schedule or a request is
    # refused before anything is written.
    check_node_input_counts(starting_nodes_input)

    return graph, starting_nodes_input, nodes_input_masks, nodes_to_skip


def _check_run_input_size(
    graph: GraphModel,
    graph_inputs: GraphInput,
    nodes_input_masks: NodesInputMasks,
    graph_credentials_inputs: Mapping[str, CredentialsMetaInput],
) -> None:
    """Refuses a run that would store and hand its blocks more than
    `MAX_RUN_INPUT_BYTES`, before any of it is built. Counting stops as soon as
    the total is over."""
    total = 0
    for size in _run_input_sizes(
        graph, graph_inputs, nodes_input_masks, graph_credentials_inputs
    ):
        total += size
        if total > MAX_RUN_INPUT_BYTES:
            raise InvalidInputError(
                "The inputs for this run are too large: together, as handed to "
                f"each block, they must stay under {MAX_RUN_INPUT_BYTES // 2**20} MB."
            )


def _run_input_sizes(
    graph: GraphModel,
    graph_inputs: GraphInput,
    nodes_input_masks: NodesInputMasks,
    graph_credentials_inputs: Mapping[str, CredentialsMetaInput],
) -> Iterator[int]:
    """The size of the graph inputs, node input overrides and credentials as
    stored on the run, keys included, then of each starting node's copy of a
    graph input value and of its own input overrides, which
    `_construct_starting_node_execution_input` puts in that node's input.
    Each value is measured only once."""
    input_sizes: dict[str, int] = {}
    mask_sizes: dict[str, int] = {}

    def graph_input_size(input_name: str, value: Any) -> int:
        input_sizes[input_name] = _json_size(value, input_name)
        return input_sizes[input_name]

    def node_input_mask_size(node_id: str, node_input_mask: Any) -> int:
        mask_sizes[node_id] = _json_size(node_input_mask)
        return mask_sizes[node_id]

    yield from _json_mapping_sizes(graph_inputs, graph_input_size)
    yield from _json_mapping_sizes(nodes_input_masks, node_input_mask_size)
    yield from _json_mapping_sizes(
        graph_credentials_inputs,
        lambda _, credentials: _json_size(
            credentials.model_dump(mode="json", exclude_none=True)
        ),
    )
    for node in graph.starting_nodes:
        if node.block.block_type == BlockType.NOTE:
            continue
        input_name = cast(str | None, node.input_default.get("name"))
        if (
            node.block.block_type == BlockType.INPUT
            and input_name
            and input_name in input_sizes
        ):
            yield input_sizes[input_name]
        if node.id in mask_sizes:
            yield mask_sizes[node.id]


_V = TypeVar("_V")


def _json_mapping_sizes(
    mapping: Mapping[str, _V], value_size: Callable[[str, _V], int]
) -> Iterator[int]:
    """The size of `mapping` as compact JSON, in parts: its braces, then each
    entry with its key, colon and comma."""
    yield 2
    for i, (key, value) in enumerate(mapping.items()):
        yield (1 if i else 0) + _json_size(key) + 1 + value_size(key, value)


def _json_size(value: Any, input_name: str | None = None) -> int:
    try:
        return len(json_dumps(value).encode("utf-8"))
    except (TypeError, OverflowError) as e:
        if input_name is None:
            # Overrides and credentials are partly built here, so this could be
            # a fault of ours. The error names a type or a limit, not the value.
            logger.warning(f"Could not measure part of a run's input: {e}")
        named = (
            "One of the inputs for this run"
            if input_name is None
            else f"Input {input_name[:100]!r}"
        )
        refusal = f"{named} holds a value that cannot be stored."
        # What orjson says of each; it may refuse a value for another reason.
        if "surrogates not allowed" in str(e):
            refusal += " Its text has a broken character; remove it and try again."
        elif "64-bit" in str(e):
            refusal += f" Whole numbers must be between {-(2**63)} and {2**64 - 1}."
        raise InvalidInputError(refusal) from e


def _nulls_of(masks: NodesInputMasks) -> NodesInputMasks:
    nulls = {
        node_id: {name: None for name, value in mask.items() if value is None}
        for node_id, mask in masks.items()
    }
    return {node_id: mask for node_id, mask in nulls.items() if mask}


def _merge_nodes_input_masks(
    overrides_map_1: NodesInputMasks,
    overrides_map_2: NodesInputMasks,
) -> NodesInputMasks:
    """Perform a per-node merge of input overrides"""
    result = dict(overrides_map_1).copy()
    for node_id, overrides2 in overrides_map_2.items():
        if node_id in result:
            result[node_id] = {**result[node_id], **overrides2}
        else:
            result[node_id] = overrides2
    return result


# ============ Execution Queue Helpers ============ #

GRAPH_EXECUTION_EXCHANGE = Exchange(
    name="graph_execution",
    type=ExchangeType.DIRECT,
    durable=True,
    auto_delete=False,
)
# ``_v2`` suffix marks the classic→quorum rollover; old-image consumers
# drain the unsuffixed queue. Orphans cleaned up in a follow-up PR.
GRAPH_EXECUTION_QUEUE_NAME = "graph_execution_queue_v2"
GRAPH_EXECUTION_ROUTING_KEY = "graph_execution.run"

# Nothing consumes this queue; a message parked here dead-letters onto the run
# queue once the expiration the publisher gave it runs out.
GRAPH_EXECUTION_DELAY_QUEUE_NAME = "graph_execution_delay_v1"
GRAPH_EXECUTION_DELAY_ROUTING_KEY = "graph_execution.delayed"
# Ceiling of `graph_run_requeue_delay_seconds`, so a message published without
# an expiration cannot sit in a queue with no consumer for good.
GRAPH_EXECUTION_DELAY_MAX_MS = 60 * 60 * 1000

GRAPH_EXECUTION_CANCEL_EXCHANGE = Exchange(
    name="graph_execution_cancel",
    type=ExchangeType.FANOUT,
    durable=True,
    auto_delete=True,
)
# Pre-2026-09 topology: one durable queue bound to the fanout, consumed by every
# ExecutionManager pod, so RabbitMQ round-robined each cancel to a single
# arbitrary pod. Old-image pods keep draining it through a rollout; each new pod
# deletes it once none is left, so no operator step is needed on any install.
LEGACY_GRAPH_EXECUTION_CANCEL_QUEUE_NAME = "graph_execution_cancel_queue_v2"

# Graceful shutdown timeout constants
# Agent executions can run for up to 1 day, so we need a graceful shutdown period
# that allows long-running executions to complete naturally
GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 24 * 60 * 60  # 1 day to complete active executions


def create_execution_queue_config() -> RabbitMQConfig:
    """
    Define two exchanges and queues:
    - 'graph_execution' (DIRECT) for run tasks.
    - 'graph_execution_cancel' (FANOUT) for cancel requests.
    """
    run_queue = Queue(
        name=GRAPH_EXECUTION_QUEUE_NAME,
        exchange=GRAPH_EXECUTION_EXCHANGE,
        routing_key=GRAPH_EXECUTION_ROUTING_KEY,
        durable=True,
        auto_delete=False,
        arguments={
            # Quorum (not classic mirrored) for leader election + stronger
            # replication across RabbitMQ 4.x cluster nodes.
            "x-queue-type": "quorum",
            # x-consumer-timeout (24h)
            # Problem: Default 30-minute consumer timeout kills long-running graph executions
            # Original error: "Consumer acknowledgement timed out after 1800000 ms (30 minutes)"
            # Solution: Disable consumer timeout entirely - let graphs run indefinitely
            # Safety: Heartbeat mechanism now handles dead consumer detection instead
            # Use case: Graph executions that take hours to complete (AI model training, etc.)
            "x-consumer-timeout": GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS * 1000,
        },
    )
    delay_queue = Queue(
        name=GRAPH_EXECUTION_DELAY_QUEUE_NAME,
        exchange=GRAPH_EXECUTION_EXCHANGE,
        routing_key=GRAPH_EXECUTION_DELAY_ROUTING_KEY,
        durable=True,
        auto_delete=False,
        arguments={
            "x-queue-type": "quorum",
            "x-dead-letter-exchange": GRAPH_EXECUTION_EXCHANGE.name,
            "x-dead-letter-routing-key": GRAPH_EXECUTION_ROUTING_KEY,
            # A quorum queue may drop a message dead-lettered at-most-once,
            # its default; at-least-once requires reject-publish overflow.
            "x-dead-letter-strategy": "at-least-once",
            "x-overflow": "reject-publish",
            "x-message-ttl": GRAPH_EXECUTION_DELAY_MAX_MS,
        },
    )
    # No cancel queue here: it is per-pod, exclusive to the consuming connection,
    # and declared by the consumer itself through ``declare_broadcast_queue``.
    # A queue in this config is declared by every holder, publishers included,
    # which is how one queue came to serve the whole fleet.
    return RabbitMQConfig(
        vhost=Config().rabbitmq_vhost,
        exchanges=[GRAPH_EXECUTION_EXCHANGE, GRAPH_EXECUTION_CANCEL_EXCHANGE],
        queues=[run_queue, delay_queue],
    )


class CancelExecutionEvent(BaseModel):
    graph_exec_id: str


async def _get_unfinished_child_execution_ids(parent_exec_id: str) -> list[str]:
    if prisma.is_connected():
        edb = execution_db
    else:
        edb = get_database_manager_async_client()

    return await edb.get_unfinished_child_graph_execution_ids(parent_exec_id)


async def stop_graph_execution(
    user_id: str,
    graph_exec_id: str,
    wait_timeout: float = 15.0,
    cascade: bool = True,
):
    """
    Stop a graph execution and optionally all its child executions.

    Mechanism:
    1. Read the execution as its user sees it: one they can't see is
       `NotFoundError`, and gets no cancel. Then send its cancel. It needs
       nothing but the execution's ID, so nothing about its children can hold
       it up or keep it from going out.
    2. If cascade=True, recursively stop the child executions that haven't
       finished (`_stop_unfinished_children`).
    3. Graph executor's cancel handler thread detects the event, terminates workers,
       reinitializes worker pool, and returns. A node it stops that runs a child
       execution stops that child too (`AgentExecutorBlock._stop`).
    4. Update execution statuses in DB and set `error` outputs to `"TERMINATED"`.

    A run that no executor has started (QUEUED, INCOMPLETE or REVIEW) is
    terminated here instead, and the cancel is sent again once that is written.

    Args:
        user_id: User ID who owns the execution
        graph_exec_id: Graph execution ID to stop
        wait_timeout: Maximum time to wait for execution to stop (seconds)
        cascade: If True, recursively stop all child executions
    """
    db = execution_db if prisma.is_connected() else get_database_manager_async_client()
    graph_exec = await db.get_graph_execution_meta(
        execution_id=graph_exec_id, user_id=user_id
    )
    if not graph_exec:
        raise NotFoundError(f"Graph execution #{graph_exec_id} not found.")
    queue_client = await get_async_execution_queue()

    await _publish_cancel(queue_client, graph_exec_id)

    if cascade:
        await _stop_unfinished_children(user_id, graph_exec_id, wait_timeout)

    if not wait_timeout:
        return

    start_time = time.time()
    while time.time() - start_time < wait_timeout:
        # The status alone; the row is read whole only for the closing event.
        status = await db.get_graph_execution_status(
            user_id=user_id, execution_id=graph_exec_id
        )

        if status is None:
            raise NotFoundError(f"Workflow run #{graph_exec_id} not found.")

        if status in [
            ExecutionStatus.TERMINATED,
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
        ]:
            # If graph execution is terminated/completed/failed, cancellation is complete
            await _publish_run_update(user_id, graph_exec_id, status)
            return

        if status in [
            ExecutionStatus.QUEUED,
            ExecutionStatus.INCOMPLETE,
            ExecutionStatus.REVIEW,
        ]:
            # If the graph is queued/incomplete/paused for review, terminate immediately
            # No need to wait for executor since it's not actively running

            # If graph is in REVIEW status, clean up pending reviews before terminating
            if status == ExecutionStatus.REVIEW:
                # Use human_review_db if Prisma connected, else database manager
                review_db = (
                    human_review_db
                    if prisma.is_connected()
                    else get_database_manager_async_client()
                )
                # Mark all pending reviews as rejected/cancelled
                cancelled_count = await review_db.cancel_pending_reviews_for_execution(
                    graph_exec_id, user_id
                )
                logger.info(
                    f"Cancelled {cancelled_count} pending review(s) for stopped execution {graph_exec_id}"
                )

            if not await db.update_graph_execution_status(
                graph_exec_id=graph_exec_id, status=ExecutionStatus.TERMINATED
            ):
                # Refused once the run has ended; the next read says how it ended.
                continue
            # An executor that started the run between the read above and this
            # write may have taken the first cancel before it registered the
            # run, and dropped it. It registers a run before handing it to a
            # worker, so this cancel reaches any worker that started first;
            # one that starts after this write finds the run stopped (#17182).
            # Sent before the event, so a failure to publish that can't keep
            # it from going out.
            try:
                await _publish_cancel(queue_client, graph_exec_id)
            except Exception:
                # The run is TERMINATED either way and the first cancel went
                # out, so a broker failure here doesn't fail the stop or keep
                # its event from going out.
                logger.warning(
                    f"Could not send the second cancel for run #{graph_exec_id}",
                    exc_info=True,
                )
            await _publish_run_update(
                user_id, graph_exec_id, ExecutionStatus.TERMINATED
            )
            return

        if status == ExecutionStatus.RUNNING:
            await asyncio.sleep(STATUS_POLL_SECONDS)

    raise TimeoutError(
        f"Workflow run #{graph_exec_id} will need to take longer than {wait_timeout} seconds to stop. "
        f"You can check the status of the execution in the UI or try again later."
    )


async def _stop_unfinished_children(
    user_id: str, graph_exec_id: str, wait_timeout: float
) -> None:
    """Stop the run's child runs that haven't finished, running ones first, a
    few at a time; a child that fails to stop doesn't fail the run's stop.
    The run's own cancel has gone out by now, so a failure to find its
    children is reported rather than raised: once the run's executor has the
    cancel, it stops the children its running nodes started
    (`AgentExecutorBlock._stop`)."""
    try:
        child_ids = await _get_unfinished_child_execution_ids(graph_exec_id)
    except Exception:
        logger.warning(
            f"Could not look up the unfinished child runs of run #{graph_exec_id} "
            "to stop them; its own cancel has gone out",
            exc_info=True,
        )
        return
    logger.info(
        f"Stopping {len(child_ids)} unfinished child executions of execution "
        f"{graph_exec_id}"
    )
    await gather_bounded(
        (
            stop_graph_execution(
                user_id=user_id,
                graph_exec_id=child_id,
                wait_timeout=min(wait_timeout, CHILD_STOP_WAIT_SECONDS),
                cascade=True,  # Recursively cascade to grandchildren
            )
            for child_id in child_ids
        ),
        CHILD_STOP_CONCURRENCY,
        return_exceptions=True,  # Don't fail parent stop if child stop fails
    )


async def send_graph_execution_cancels(graph_exec_ids: list[str]) -> bool:
    """Tell the executors running these runs to stop them, all at once and without
    waiting for them to end; whether every cancel was sent. Never raises: a cancel
    that fails, or is still unsent after `CANCELS_TIMEOUT_SECONDS`, is logged. The
    caller passes only runs it has checked belong to the user it acts for."""
    if not graph_exec_ids:
        return True
    try:
        async with asyncio.timeout(CANCELS_TIMEOUT_SECONDS):
            queue_client = await get_async_execution_queue()
            sent = await asyncio.gather(
                *(_send_cancel(queue_client, run_id) for run_id in graph_exec_ids)
            )
    except Exception:
        # Whether a run's stop sends its cancel again is its caller's to say:
        # some runs here get no stop.
        logger.warning(
            f"Could not send all {len(graph_exec_ids)} cancels", exc_info=True
        )
        return False
    return all(sent)


async def _send_cancel(queue_client: AsyncRabbitMQ, graph_exec_id: str) -> bool:
    try:
        await _publish_cancel(queue_client, graph_exec_id)
    except Exception:
        logger.warning(f"Could not send run #{graph_exec_id} its cancel", exc_info=True)
        return False
    return True


async def _publish_cancel(queue_client: AsyncRabbitMQ, graph_exec_id: str) -> None:
    await queue_client.publish_message(
        routing_key="",
        message=CancelExecutionEvent(graph_exec_id=graph_exec_id).model_dump_json(),
        exchange=GRAPH_EXECUTION_CANCEL_EXCHANGE,
    )


async def _publish_run_update(
    user_id: str, graph_exec_id: str, status: ExecutionStatus
) -> None:
    # The one full read of a stop, for the event the UI and waiting blocks act on.
    # Deleted runs included: the owner can delete one while the stop waits.
    db = execution_db if prisma.is_connected() else get_database_manager_async_client()
    try:
        graph_exec = await db.get_graph_execution_meta(
            execution_id=graph_exec_id, user_id=user_id, include_deleted=True
        )
    except Exception:
        # The run has ended either way, so a failed read loses only its event.
        logger.warning(
            f"Could not read run #{graph_exec_id} for its closing event", exc_info=True
        )
        return
    if graph_exec:
        # The status the stop confirmed: a resume can queue the run again before this.
        graph_exec.status = status
        await get_async_execution_event_bus().publish(graph_exec)


async def _enforce_expert_run_budget(
    user_id: str, expert_id: str, *, short_windows: bool = True
) -> None:
    gate = (
        experts_scheduling.enforce_expert_run_budget
        if prisma.is_connected()
        else get_database_manager_async_client().enforce_expert_run_budget
    )
    await gate(user_id, expert_id, short_windows=short_windows)


async def _resolve_expert_execution_tenancy(
    user_id: str, expert_id: str
) -> tuple[str, str | None]:
    actor = acting_team_expert()
    if actor is not None and actor.expert_id == expert_id:
        return actor.organization_id, actor.team_id
    return await get_experts_db().resolve_private_expert_tenancy(user_id, expert_id)


async def _resolve_persisted_execution_root(
    execution_store: Any,
    user_id: str,
    graph_exec: GraphExecutionMeta,
) -> str:
    """Walk persisted parents to the root, rejecting gaps and cycles."""
    current = graph_exec
    visited: set[str] = set()
    while True:
        if current.id in visited:
            raise ValueError(f"Cycle detected in execution hierarchy at #{current.id}")
        visited.add(current.id)
        if current.parent_execution_id is None:
            return current.id
        parent = await execution_store.get_graph_execution(
            user_id=user_id,
            execution_id=current.parent_execution_id,
            include_node_executions=False,
        )
        if parent is None:
            raise ValueError(
                f"Execution #{current.id} references missing parent "
                f"#{current.parent_execution_id}"
            )
        current = parent


async def _refuse_unless_runner_belongs(
    user_id: str, organization_id: str, team_id: str | None
) -> None:
    """Refuse a run in an org (and team) its user isn't an active member of.

    ``resolve_member_tenancy`` answers with the pair it was given when the
    user belongs to it, and with the user's own default otherwise; a run must
    not move there quietly, so any other answer refuses it.
    """
    if await _resolve_runner_tenancy(user_id, organization_id, team_id) != (
        organization_id,
        team_id,
    ):
        raise NotAuthorizedError(RUN_OUTSIDE_ORG_REFUSAL)


async def _resolve_runner_tenancy(
    user_id: str, organization_id: str | None, team_id: str | None
) -> tuple[str | None, str | None]:
    """``resolve_member_tenancy`` for a run's org/team, called directly in the
    API server and through the DB manager in the scheduler and executor."""
    if prisma.is_connected():
        return await resolve_member_tenancy(user_id, organization_id, team_id)
    return await get_database_manager_async_client().resolve_member_tenancy(
        user_id, organization_id, team_id
    )


async def _require_run_entitlement(
    user_id: str, organization_id: str | None, bypass_paywall: bool
) -> None:
    """The entitlement check for the org the run lands in. ``bypass_paywall``
    marks admin recovery, which is exempt."""
    if not bypass_paywall:
        await require_entitlement(user_id, organization_id, action="run workflows")


async def _enforce_expert_credential_scope(
    user_id: str,
    expert_id: str,
    graph_credentials_inputs: Optional[Mapping[str, CredentialsMetaInput]],
) -> None:
    """Reject a run that would use credentials this expert was not granted.

    The gate lives here rather than at each caller because every expert-attributed
    run funnels through ``add_graph_execution`` — schedules, webhook triggers and
    copilot tool runs alike. Enforcing at creation also means a revoke takes effect
    on the next run instead of only on newly created schedules.

    The platform's own keys (system LLM keys, and the shared key of a provider
    such as Firecrawl) carry no grant and are always allowed; filtering them
    would stop every expert from running an LLM block or a platform-keyed one.
    """
    if not graph_credentials_inputs:
        return
    allowed = usable_here(
        await get_experts_db().expert_allowed_credential_ids(user_id, expert_id)
    )
    denied = sorted(
        {
            meta.id
            for meta in graph_credentials_inputs.values()
            if not is_system_credential(meta.id)
            # A retired platform key can't be granted; validation says what to
            # use instead.
            and not retired_system_credential_message(meta.id)
            and meta.id not in allowed
        }
    )
    if denied:
        raise ValueError(
            f"Expert #{expert_id} has not been given access to credentials "
            f"{', '.join(denied)}. Grant them on the expert's page to let it "
            f"run this workflow."
        )


class ExecutionNotRequeuedError(Exception):
    """An admin requeue did not publish the execution to the queue, because
    it left QUEUED (picked up, finished, stopped) in the meantime."""


async def add_graph_execution(
    graph_id: str,
    user_id: str,
    inputs: Optional[GraphInput] = None,
    preset_id: Optional[str] = None,
    graph_version: Optional[int] = None,
    graph_credentials_inputs: Optional[Mapping[str, CredentialsMetaInput]] = None,
    nodes_input_masks: Optional[NodesInputMasks] = None,
    execution_context: Optional[ExecutionContext] = None,
    graph_exec_id: Optional[str] = None,
    dry_run: bool = False,
    organization_id: Optional[str] = None,
    team_id: Optional[str] = None,
    *,
    expert_id: Optional[str] = None,
    schedule_id: Optional[str] = None,
    webhook_id: Optional[str] = None,
    bypass_paywall: bool = False,
    trigger: ExecutionTrigger = ExecutionTrigger.MANUAL,
    trigger_ref: Optional[str] = None,
    admin_requeue: bool = False,
) -> GraphExecutionWithNodes:
    """Add a graph execution to the queue, recording the outcome.

    Thin wrapper over :func:`_add_graph_execution` so that every caller of
    this shared path, not only the legacy v1 route, feeds
    ``autogpt_graph_executions_total``. A paywall rejection is a policy gate,
    not an execute outcome, and is not counted; nor is an admin requeue of a
    run that has already left QUEUED.
    """
    try:
        # Settled before anything asks who acts: a resumed or nested run names
        # its expert in its row or its context, not in this call.
        expert_id = await _expert_of_run(
            user_id, expert_id, execution_context, graph_exec_id
        )
        # As a team's expert, the run is checked against what it was granted.
        with acting_as(await _team_expert_of_run(user_id, expert_id)):
            result = await _add_graph_execution(
                graph_id=graph_id,
                user_id=user_id,
                inputs=inputs,
                preset_id=preset_id,
                graph_version=graph_version,
                graph_credentials_inputs=graph_credentials_inputs,
                nodes_input_masks=nodes_input_masks,
                execution_context=execution_context,
                graph_exec_id=graph_exec_id,
                dry_run=dry_run,
                organization_id=organization_id,
                team_id=team_id,
                expert_id=expert_id,
                schedule_id=schedule_id,
                webhook_id=webhook_id,
                bypass_paywall=bypass_paywall,
                trigger=trigger,
                trigger_ref=trigger_ref,
                admin_requeue=admin_requeue,
            )
    except GraphValidationError:
        record_graph_execution(
            graph_id=graph_id, status="validation_error", user_id=user_id
        )
        raise
    except (UserPaywalledError, UserBannedError, ExecutionNotRequeuedError):
        raise
    except Exception:
        record_graph_execution(graph_id=graph_id, status="error", user_id=user_id)
        raise
    record_graph_execution(graph_id=graph_id, status="success", user_id=user_id)
    return result


async def _expert_of_run(
    user_id: str,
    expert_id: str | None,
    execution_context: ExecutionContext | None,
    graph_exec_id: str | None,
) -> str | None:
    """The expert the run is for, wherever it is named. That they agree is
    checked where the run is added."""
    expert_id = expert_id or (execution_context and execution_context.expert_id)
    if expert_id or graph_exec_id is None:
        return expert_id
    edb = execution_db if prisma.is_connected() else get_database_manager_async_client()
    stored = await edb.get_graph_execution_meta(
        user_id=user_id, execution_id=graph_exec_id
    )
    return stored.expert_id if stored else None


async def _team_expert_of_run(
    user_id: str, expert_id: str | None
) -> TeamExpertActor | None:
    """The team's expert the run is for, if one is.

    Raises:
        ExpertNotFoundError: *user_id* may not work with it, or a team's expert
            is starting a run for somebody else: without its name on it, the run
            would be the person's own. An admin's requeue is refused as well: a
            member who left has no more work with the expert.
    """
    acting = acting_team_expert()
    if acting is not None and acting.expert_id != expert_id:
        raise ExpertNotFoundError(acting.expert_id)
    return await team_expert_actor(user_id, expert_id)


def _files_chat(
    execution_context: ExecutionContext | None,
    trigger: str | None,
    trigger_ref: str | None,
) -> str | None:
    """The chat whose files a team's expert may use in the run: the one it was
    started from, or, for a nested run, the one the run around it was."""
    if acting_team_expert() is None:
        return None
    if trigger == ExecutionTrigger.COPILOT:
        return trigger_ref
    return execution_context.files_session_id if execution_context else None


def _only_connections() -> list[str] | None:
    """Which connections a new run may use: those of the work that starts it."""
    acting = acting_team_expert()
    only = acting.only_connections if acting else None
    return None if only is None else sorted(only)


async def _only_connections_again(
    started: GraphExecutionMeta | None,
) -> list[str] | None:
    """The same for a run that goes on, which nobody's work starts: what it began with is
    asked, *started*, or None if that is gone, and then it may use none."""
    acting = acting_team_expert()
    if acting is None:
        return None
    if started is None:
        return []
    if started.trigger_source != ExecutionTrigger.COPILOT:
        return None  # A member's, from elsewhere: a routine's run is a chat.
    return await connections_of_chat(started.trigger_ref or "", acting.expert_id)


async def _add_graph_execution(
    graph_id: str,
    user_id: str,
    inputs: Optional[GraphInput] = None,
    preset_id: Optional[str] = None,
    graph_version: Optional[int] = None,
    graph_credentials_inputs: Optional[Mapping[str, CredentialsMetaInput]] = None,
    nodes_input_masks: Optional[NodesInputMasks] = None,
    execution_context: Optional[ExecutionContext] = None,
    graph_exec_id: Optional[str] = None,
    dry_run: bool = False,
    organization_id: Optional[str] = None,
    team_id: Optional[str] = None,
    *,
    expert_id: Optional[str] = None,
    schedule_id: Optional[str] = None,
    webhook_id: Optional[str] = None,
    bypass_paywall: bool = False,
    trigger: ExecutionTrigger = ExecutionTrigger.MANUAL,
    trigger_ref: Optional[str] = None,
    admin_requeue: bool = False,
) -> GraphExecutionWithNodes:
    """
    Adds a graph execution to the queue and returns the execution entry.

    Supports two modes:
    1. CREATE mode (graph_exec_id=None): Validates, creates new DB entry, and queues
    2. REQUEUE mode (graph_exec_id provided): Fetches existing execution and re-queues it

    Args:
        graph_id: The ID of the graph to execute.
        user_id: The ID of the user executing the graph.
        inputs: The input data for the graph execution.
        preset_id: The ID of the preset to use.
        graph_version: The version of the graph to execute.
        graph_credentials_inputs: Credentials inputs to use in the execution.
            Keys should map to the keys generated by `GraphModel.aggregate_credentials_inputs`.
        nodes_input_masks: Node inputs to use in the execution.
        expert_id: Expert attribution — set when the run was started by/for a
            hired expert (schedule or trigger). Expert-attributed executions
            are validated here. The owner's own expert runs where it works; one
            a team owns runs in that team, for the member who started the run.
        parent_graph_exec_id: The ID of the parent graph execution (for nested executions).
        graph_exec_id: If provided, resume this existing execution instead of creating a new one.
        bypass_paywall: Skip the entitlement check. Set ONLY for admin
            recovery paths (requeueing stuck executions on behalf of a user
            who may be on NO_TIER) — never for user-initiated runs.
        trigger: How the run was started. Persisted on the execution row and
            used to decide which activation event (if any) to emit. Ignored
            in REQUEUE mode, where the original row is authoritative.
        trigger_ref: Identifier of what started the run for that trigger
            (schedule id, webhook id, chat session id, API key id, UI surface).
        admin_requeue: Admin recovery of a run stuck in QUEUED. A row that is
            still QUEUED is published again as it is (QUEUED -> QUEUED is not
            a valid status transition, so the usual compare-and-set would
            always skip the publish). A row that has left QUEUED is left
            alone: raises ``ExecutionNotRequeuedError`` instead of resuming it.
    Returns:
        GraphExecutionWithNodes: The execution entry.
    Raises:
        ValueError: If the graph is not found or if there are validation errors.
        NotFoundError: If graph_exec_id is provided but execution is not found.
        UserPaywalledError: If the entitlement check refuses the user in the
            org the run lands in (``backend.data.entitlement``: their own plan
            in a personal org, the org's plan in a team org), **unless**
            ``bypass_paywall=True``. Raised here so every entry point — HTTP
            routes, scheduled cron, webhook triggers, external API, internal
            copilot tools — gets the same gate without each having to remember
            a route-level dependency.
        NotAuthorizedError: If the run's org (or team) is one the user isn't
            an active member of. The run is refused, never moved to the
            user's own org.
        Exception: Tier-lookup errors propagate as-is. The HTTP routes that
            call into ``add_graph_execution`` already wrap with
            ``enforce_payment_paywall`` upstream (which maps lookup failure
            to 503), so by the time we get here those callers have a fresh
            check. Background callers (scheduled jobs, webhook handlers,
            copilot tool runs) catch the exception in their own retry
            framework — failing now is preferable to silently giving a
            paywalled user a free run during an outage.
    """
    if schedule_id and webhook_id:
        raise ValueError(
            "A run is started by a schedule or a webhook, not both: "
            f"schedule #{schedule_id}, webhook #{mask_credential(webhook_id)}"
        )

    if admin_requeue and not graph_exec_id:
        raise ValueError("admin_requeue needs the graph_exec_id to republish")
    if await is_user_refused(user_id):
        raise UserBannedError(
            "This account is banned or closed, so its workflows can't run."
        )

    is_new_execution = graph_exec_id is None
    files_session_id = _files_chat(execution_context, trigger, trigger_ref)
    nesting: list[GraphExecutionMeta | None] = []
    started: GraphExecutionMeta | None = None
    started_safe_mode: bool | None = None
    context_expert_id = execution_context.expert_id if execution_context else None
    if expert_id is not None and context_expert_id not in (None, expert_id):
        raise ValueError(
            f"Expert #{expert_id} does not match execution context expert "
            f"#{context_expert_id}"
        )
    if expert_id is None:
        expert_id = context_expert_id

    if prisma.is_connected():
        edb = execution_db
        ldb = library_db
        udb = user_db
        gdb = graph_db
        odb = onboarding_db
        wdb = workspace_db
    else:
        edb = ldb = udb = gdb = odb = wdb = get_database_manager_async_client()

    parent_exec_id = (
        execution_context.parent_execution_id if execution_context else None
    )
    root_exec_id = execution_context.root_execution_id if execution_context else None

    # Get or create the graph execution
    if graph_exec_id:
        # Resume existing execution
        graph_exec = await edb.get_graph_execution(
            user_id=user_id,
            execution_id=graph_exec_id,
            include_node_executions=True,
        )

        if not graph_exec:
            raise NotFoundError(f"Workflow run #{graph_exec_id} not found.")

        # Admin recovery only republishes a row that is still QUEUED. The
        # admin selected it as QUEUED, but by now it may have been picked up,
        # stopped, or parked for review; the generic resume below would move a
        # TERMINATED or REVIEW row back to QUEUED and run it again.
        if admin_requeue and graph_exec.status != ExecutionStatus.QUEUED:
            raise ExecutionNotRequeuedError(
                f"Execution #{graph_exec.id} was not requeued: it is "
                f"{graph_exec.status}, not QUEUED"
            )
        if admin_requeue:
            # Nothing passes the dry-run flag back in on a requeue; it lives
            # on the row. Without it a stuck dry run would run for real.
            dry_run = graph_exec.is_dry_run

        nesting = await nesting_runs(graph_exec, user_id, edb)
        started = nesting[-1] if nesting else graph_exec
        if started is not None:
            files_session_id = _files_chat(
                None, started.trigger_source, started.trigger_ref
            )
        # Whether it asked when it started. A read that fails stops the resume: a
        # run never goes on without asking because of an error.
        started_safe_mode = await edb.get_started_safe_mode(user_id, graph_exec.id)

        if graph_id != graph_exec.graph_id:
            raise ValueError(
                f"Graph #{graph_id} does not match persisted execution "
                f"#{graph_exec.id} graph #{graph_exec.graph_id}"
            )
        if graph_version is not None and graph_version != graph_exec.graph_version:
            raise ValueError(
                f"Graph version {graph_version} does not match persisted execution "
                f"#{graph_exec.id} version {graph_exec.graph_version}"
            )
        graph_id = graph_exec.graph_id
        graph_version = graph_exec.graph_version
        parent_exec_id = graph_exec.parent_execution_id
        root_exec_id = await _resolve_persisted_execution_root(edb, user_id, graph_exec)

        # The persisted row is authoritative on resume. A caller cannot turn
        # an Otto run into an expert run or swap one expert for another.
        if expert_id is not None and expert_id != graph_exec.expert_id:
            raise ValueError(
                f"Expert scope does not match graph execution #{graph_exec.id}"
            )
        expert_id = graph_exec.expert_id

        if expert_id is None:
            if organization_id is not None and (
                organization_id != graph_exec.organization_id
            ):
                raise ValueError(
                    f"Organization scope does not match graph execution #{graph_exec.id}"
                )
            if team_id is not None and team_id != graph_exec.team_id:
                raise ValueError(
                    f"Team scope does not match graph execution #{graph_exec.id}"
                )
            organization_id = graph_exec.organization_id
            team_id = graph_exec.team_id

        # A resumed expert execution respects the pause and the weekly budget
        # too; bypass_paywall marks admin recovery, which stays exempt. A spent
        # daily or 5-hour limit, and for a team's expert the approval threshold,
        # stop only new runs, so they don't hold up this one: a run that has
        # started may finish after its answer.
        if expert_id:
            if acting_team_expert() is not None:
                # Switched off while the run waited. One that runs may finish.
                await experts_scheduling.refuse_while_team_experts_are_off(
                    user_id, expert_id
                )
            try:
                organization_id, team_id = await _resolve_expert_execution_tenancy(
                    user_id, expert_id
                )
                graph_exec.organization_id = organization_id
                graph_exec.team_id = team_id
            except (ExpertNotFoundError, ExpertPrivateTenancyNotFoundError):
                # Admin recovery must be able to requeue a stuck run even
                # after its expert was archived/deleted mid-flight — fall
                # back to the execution's persisted tenancy instead of
                # 404ing. User-initiated requeues keep the strict check.
                # The locals must be set explicitly: the expert branch of the
                # ExecutionContext builder below trusts them verbatim.
                if not bypass_paywall:
                    raise
                organization_id = graph_exec.organization_id
                team_id = graph_exec.team_id
            await _require_run_entitlement(user_id, organization_id, bypass_paywall)
            if not bypass_paywall:
                await _enforce_expert_run_budget(
                    user_id, expert_id, short_windows=False
                )
            if graph_exec.status == ExecutionStatus.REVIEW:
                decision = await _parked_spend_decision(
                    user_id, expert_id, graph_exec.id
                )
                if decision == ReviewStatus.WAITING:
                    return graph_exec
                if decision == ReviewStatus.REJECTED:
                    await edb.update_node_execution_status_batch(
                        [ne.node_exec_id for ne in graph_exec.node_executions],
                        ExecutionStatus.TERMINATED,
                    )
                    await edb.update_graph_execution_stats(
                        graph_exec_id=graph_exec.id,
                        status=ExecutionStatus.TERMINATED,
                        stats=GraphExecutionStats(
                            error="Additional spending declined by the user"
                        ),
                    )
                    graph_exec.status = ExecutionStatus.TERMINATED
                    return graph_exec
        else:
            # Any other run resumes in the org and team it's stored in,
            # whatever the caller passes. One whose runner has left them since
            # isn't moved, as it has already run there: the executor stops it
            # when it picks it up.
            organization_id, team_id = graph_exec.organization_id, graph_exec.team_id
            await _require_run_entitlement(user_id, organization_id, bypass_paywall)

        # The row stores the caller's raw masks and the run-time credential
        # inputs separately; rebuild the credential masks the same way the
        # create path compiles them, or nodes that get their credentials from
        # the run dialog fail validation and are silently skipped (#15266).
        compiled_nodes_input_masks = graph_exec.nodes_input_masks or {}
        if graph_exec.credential_inputs:
            resumed_graph = await gdb.get_graph(
                graph_id=graph_exec.graph_id,
                version=graph_exec.graph_version,
                user_id=user_id,
                include_subgraphs=True,
                skip_access_check=True,
            )
            if resumed_graph:
                # Same precedence as create: explicit masks override credentials.
                compiled_nodes_input_masks = _merge_nodes_input_masks(
                    make_node_credentials_input_map(
                        resumed_graph, graph_exec.credential_inputs
                    ),
                    compiled_nodes_input_masks,
                )
        # For resumed executions, nodes_to_skip was already determined at creation time
        # TODO: Consider storing nodes_to_skip in DB if we need to preserve it across resumes
        nodes_to_skip: set[str] = set()

        logger.info(f"Resuming graph execution #{graph_exec.id} for graph #{graph_id}")
    else:
        parent_exec_id = (
            execution_context.parent_execution_id if execution_context else None
        )
        # Admin requeues are exempt.
        spends = not (
            dry_run
            or (execution_context and execution_context.dry_run)
            or bypass_paywall
        )
        if execution_context and parent_exec_id is not None:
            # Refused before anything is written: a workflow already running
            # in this chain would start itself again without end.
            execution_context = nested_context(execution_context, graph_id)

        if expert_id:
            organization_id, team_id = await _resolve_expert_execution_tenancy(
                user_id, expert_id
            )
            await _require_run_entitlement(user_id, organization_id, bypass_paywall)
            await _enforce_expert_run_budget(user_id, expert_id)
            await _enforce_expert_credential_scope(
                user_id, expert_id, graph_credentials_inputs
            )
            # Nested runs too: other members' work may have passed the threshold
            # since the run around this one started.
            if acting_team_expert() is not None:
                if parent_exec_id is None:
                    graph_version = await _version_given(
                        user_id, expert_id, graph_id, graph_version
                    )
                if spends:
                    await _refuse_unapproved_spend(user_id, expert_id)

        if not organization_id and team_id is None:
            if parent_exec_id is not None:
                parent = await edb.get_graph_execution(
                    user_id=user_id,
                    execution_id=parent_exec_id,
                    include_node_executions=False,
                )
                if parent is not None and parent.organization_id:
                    organization_id, team_id = (
                        parent.organization_id,
                        parent.team_id,
                    )
            elif preset_id is not None:
                preset = await ldb.get_preset(user_id, preset_id)
                if (
                    preset is not None
                    and preset.graph_id == graph_id
                    and (graph_version is None or preset.graph_version == graph_version)
                    and preset.organization_id is not None
                ):
                    organization_id, team_id = (
                        preset.organization_id,
                        preset.team_id,
                    )
            if not organization_id:
                resolved_scope = await ldb.resolve_unique_library_agent_scope(
                    user_id,
                    graph_id,
                    graph_version,
                )
                if resolved_scope is None:
                    raise GraphNotInLibraryError(
                        f"Graph #{graph_id} has no unique execution tenant"
                    )
                organization_id, team_id = resolved_scope

        parent_exec_id = (
            execution_context.parent_execution_id if execution_context else None
        )
        if organization_id and not expert_id:
            # The org/team comes from whatever started the run: a request's
            # verified context, a parent run, a preset, a trigger or a
            # schedule. As for a request, the user must belong to it. A run
            # is refused rather than moved to the user's own org, so a
            # requested shared write never lands somewhere else. Checked
            # before the graph is validated.
            await _refuse_unless_runner_belongs(user_id, organization_id, team_id)
        if not expert_id:
            await _require_run_entitlement(user_id, organization_id, bypass_paywall)

        # When execution_context is provided (e.g. from AgentExecutorBlock),
        # inherit dry_run so child-graph validation skips credential checks.
        if execution_context and execution_context.dry_run:
            dry_run = True

        # Create new execution
        (
            graph,
            starting_nodes_input,
            compiled_nodes_input_masks,
            nodes_to_skip,
        ) = await validate_and_construct_node_execution_input(
            graph_id=graph_id,
            user_id=user_id,
            graph_inputs=inputs or {},
            graph_version=graph_version,
            graph_credentials_inputs=graph_credentials_inputs,
            nodes_input_masks=nodes_input_masks,
            parent_graph_exec_id=parent_exec_id,
            dry_run=dry_run,
            organization_id=organization_id,
            team_id_restriction=team_id,
        )

        if parent_exec_id is not None:
            parent = await edb.get_graph_execution(
                user_id=user_id,
                execution_id=parent_exec_id,
                include_node_executions=False,
            )
            if parent is None:
                raise ValueError(
                    f"New execution references missing parent #{parent_exec_id}"
                )
            root_exec_id = await _resolve_persisted_execution_root(edb, user_id, parent)

        graph_exec = await edb.create_graph_execution(
            user_id=user_id,
            graph_id=graph_id,
            graph_version=graph.version,
            inputs=inputs or {},
            credential_inputs=graph_credentials_inputs,
            # With what was left out, which a run that is resumed leaves out again.
            nodes_input_masks=_merge_nodes_input_masks(
                nodes_input_masks or {}, _nulls_of(compiled_nodes_input_masks)
            )
            or nodes_input_masks,
            starting_nodes_input=starting_nodes_input,
            preset_id=preset_id,
            parent_graph_exec_id=parent_exec_id,
            is_dry_run=dry_run,
            organization_id=organization_id,
            team_id=team_id,
            expert_id=expert_id,
            trigger_source=trigger,
            trigger_ref=trigger_ref,
            schedule_id=schedule_id,
            webhook_id=webhook_id,
            # The run's id, minted once: a resend after a lost answer finds
            # the run this call started instead of starting a second.
            graph_exec_id=str(uuid.uuid4()),
        )

        if parent_exec_id is None:
            root_exec_id = graph_exec.id

        logger.info(
            f"Created graph execution #{graph_exec.id} for graph "
            f"#{graph_id} with {len(starting_nodes_input)} starting nodes"
        )

        # Spend approval (SECRT-2599): once the expert has reached her
        # threshold the run is held, unpublished, until the user approves it.
        # Nested runs were gated with their parent, and one a team owns was
        # refused before the run was made.
        if (
            expert_id
            and spends
            and parent_exec_id is None
            and acting_team_expert() is None
        ):
            if needed := await _spend_approval_required(user_id, expert_id):
                await _park_for_spend_approval(
                    user_id=user_id,
                    graph_exec_id=graph_exec.id,
                    graph_id=graph_id,
                    graph_version=graph_exec.graph_version,
                    needed=needed,
                    organization_id=organization_id,
                    team_id=team_id,
                )
                graph_exec.status = ExecutionStatus.REVIEW
                # Parked, it still starts once approved, so a retry key keeps it.
                await report_started_run(graph_exec.id)
                return graph_exec

    # Generate execution context if it's not provided
    if execution_context is None:
        # The workspace may be created, so it waits until both reads succeed.
        user, settings = await asyncio.gather(
            udb.get_user_by_id(user_id),
            _run_settings(gdb, user_id, graph_exec),
        )
        workspace = await wdb.get_or_create_workspace(user_id)

        execution_context = ExecutionContext(
            # Execution identity
            user_id=user_id,
            graph_id=graph_id,
            graph_exec_id=graph_exec.id,
            graph_version=graph_exec.graph_version,
            # Safety settings
            human_in_the_loop_safe_mode=settings.human_in_the_loop_safe_mode,
            dry_run=dry_run,
            # User settings
            user_timezone=user.timezone,
            # Execution hierarchy
            root_execution_id=root_exec_id,
            parent_execution_id=parent_exec_id,
            # File-storage workspace (UserWorkspace) — enables
            # workspace:// file resolution in blocks. Distinct from the
            # org/team tenancy ``team_id`` field on ExecutionContext.
            workspace_id=workspace.id,
            # Org/team tenancy — the runtime context is what billing and
            # nested sub-graph runs read. On the create path the explicit
            # params are authoritative; on resume/requeue (params unset)
            # recover them from the persisted execution row so the run
            # doesn't silently fall back to user-only scope.
            organization_id=(
                organization_id
                if expert_id
                else organization_id or graph_exec.organization_id
            ),
            team_id=team_id if expert_id else team_id or graph_exec.team_id,
            # Same recovery rule as org/team: explicit param on create,
            # persisted row on resume/requeue.
            expert_id=expert_id or graph_exec.expert_id,
        )
    elif expert_id:
        # Expert tenancy is authoritative even for caller-supplied contexts.
        # This prevents a stale or forged org/team from steering expert work
        # into a shared organization.
        execution_context = execution_context.model_copy(
            update={
                "user_id": user_id,
                "graph_id": graph_id,
                "graph_exec_id": graph_exec.id,
                "graph_version": graph_exec.graph_version,
                "root_execution_id": root_exec_id,
                "organization_id": organization_id,
                "team_id": team_id,
                "expert_id": expert_id,
                "parent_execution_id": parent_exec_id,
            }
        )
    else:
        # A caller-supplied context (e.g. review-resume, sub-graph via
        # AgentExecutorBlock, admin-requeue) is reused, with org/team backfilled.
        context_updates: dict[str, Any] = {
            "user_id": user_id,
            "graph_id": graph_id,
            "graph_exec_id": graph_exec.id,
            "graph_version": graph_exec.graph_version,
            "root_execution_id": root_exec_id,
            "parent_execution_id": parent_exec_id,
        }
        if not is_new_execution:
            # A resumed run's context gets the org/team the run is stored with,
            # in place of any the caller's names; review resume builds one
            # with neither, before they're known.
            context_updates["organization_id"] = organization_id
            context_updates["team_id"] = team_id
        elif execution_context.organization_id is None and graph_exec.organization_id:
            # A caller-supplied context (e.g. a sub-graph's, whose parent run
            # is untenanted) may have no org/team. Backfill from the persisted
            # row so billing and sub-graph runs aren't tenant-blind.
            context_updates["organization_id"] = graph_exec.organization_id
            context_updates["team_id"] = graph_exec.team_id
        execution_context = execution_context.model_copy(update=context_updates)

    # Identity always comes from the persisted row. A caller-supplied context
    # (review-resume builds one with only safety/user settings) would
    # otherwise reach the executor with graph_exec_id=None, which skips a
    # resumed step's stored review and breaks file blocks (#15300).
    execution_context = execution_context.model_copy(
        update={
            "user_id": graph_exec.user_id,
            "graph_id": graph_exec.graph_id,
            "graph_exec_id": graph_exec.id,
            "graph_version": graph_exec.graph_version,
            "root_execution_id": execution_context.root_execution_id or graph_exec.id,
            "files_session_id": files_session_id,
            "only_connections": (
                _only_connections()
                if is_new_execution
                else await _only_connections_again(started)
            ),
        }
    )

    if not is_new_execution and acting_team_expert() is not None:
        # Whoever resumes the run read the member's own settings. The workflows
        # inside a workflow start as it does, so that one says for them here too,
        # and one that is gone asks.
        settings = (
            await _run_settings(gdb, user_id, started) if started else GraphSettings()
        )
        execution_context = execution_context.model_copy(
            update={"human_in_the_loop_safe_mode": settings.human_in_the_loop_safe_mode}
        )

    if started_safe_mode:
        # After that: a run that asked when it started goes on asking.
        execution_context = execution_context.model_copy(
            update={"human_in_the_loop_safe_mode": True}
        )

    if nesting:
        if acting_team_expert() is None:
            execution_context = await _keep_nesting_safe_modes(
                execution_context, nesting, user_id, gdb
            )
        # A resumed sub-graph run keeps its place in its chain, by which the
        # executor admits it and refuses a run of a workflow already in it.
        execution_context = execution_context.model_copy(
            update={
                "ancestor_graph_ids": resumed_chain(
                    [run.graph_id if run else None for run in nesting]
                )
            }
        )

    try:
        # The ledger is decided here, once per run; a caller's value never stands.
        bills_own_wallet = await _bills_own_wallet(
            graph_exec.user_id, execution_context.organization_id
        )
        execution_context = execution_context.model_copy(
            update={"bills_own_wallet": bills_own_wallet}
        )
        graph_exec_entry = graph_exec.to_graph_execution_entry(
            compiled_nodes_input_masks=compiled_nodes_input_masks,
            nodes_to_skip=nodes_to_skip,
            execution_context=execution_context,
        )
        logger.info(f"Queueing execution {graph_exec.id}")

        # A stuck run persisted without tenancy (nullable organizationId)
        # must still be recoverable: update_graph_execution_stats raises
        # when update_tenancy=True with no organization_id, which would
        # fail the whole requeue — the exact case the admin fallback serves.
        persist_tenancy = expert_id is not None and organization_id is not None
        # Kept from the first time it is queued.
        safe_mode_to_keep = (
            execution_context.human_in_the_loop_safe_mode
            if started_safe_mode is None
            else None
        )
        if admin_requeue:
            # QUEUED is not a valid source for the QUEUED compare-and-set the
            # other branch makes, so admin recovery publishes directly
            # (#15282). If the original message was not lost after all, the
            # executor takes the run's cluster lock and re-reads its status
            # under it, so only one delivery runs it.
            # Read again right before writing and publishing: the run may have
            # been picked up since the first read, and a requeue counted then
            # would only publish a duplicate.
            current = await edb.get_graph_execution_meta(
                user_id=user_id, execution_id=graph_exec.id
            )
            if not current or current.status != ExecutionStatus.QUEUED:
                raise ExecutionNotRequeuedError(
                    f"Execution #{graph_exec.id} was not requeued: it is "
                    f"{current.status if current else 'gone'}, not QUEUED"
                )
            if persist_tenancy or safe_mode_to_keep is not None:
                await edb.update_graph_execution_stats(
                    graph_exec_id=graph_exec.id,
                    update_tenancy=persist_tenancy,
                    organization_id=organization_id if persist_tenancy else None,
                    team_id=team_id if persist_tenancy else None,
                    human_in_the_loop_safe_mode=safe_mode_to_keep,
                )
        else:
            # Update execution status to QUEUED BEFORE publishing to prevent race condition
            # where two concurrent requests could both publish the same execution
            updated_exec = await edb.update_graph_execution_stats(
                graph_exec_id=graph_exec.id,
                status=ExecutionStatus.QUEUED,
                update_tenancy=persist_tenancy,
                organization_id=organization_id if persist_tenancy else None,
                team_id=team_id if persist_tenancy else None,
                human_in_the_loop_safe_mode=safe_mode_to_keep,
            )

            # Verify the status update succeeded (prevents duplicate queueing in race conditions)
            # If another request already updated the status, this execution will not be QUEUED
            if not updated_exec or updated_exec.status != ExecutionStatus.QUEUED:
                logger.warning(
                    f"Skipping queue publish for execution {graph_exec.id} - "
                    f"status update failed or execution already queued by another request"
                )
                return graph_exec

        graph_exec.status = ExecutionStatus.QUEUED

        # Publish to execution queue for executor to pick up
        # This happens AFTER status update to ensure only one request publishes
        exec_queue = await get_async_execution_queue()
        await exec_queue.publish_message(
            routing_key=GRAPH_EXECUTION_ROUTING_KEY,
            message=graph_exec_entry.model_dump_json(),
            exchange=GRAPH_EXECUTION_EXCHANGE,
        )
        logger.info(f"Published execution {graph_exec.id} to RabbitMQ queue")
    except ExecutionNotRequeuedError:
        raise
    except BaseException as e:
        err = str(e) or type(e).__name__
        if not graph_exec:
            logger.error(f"Unable to execute graph #{graph_id} failed: {err}")
            raise

        logger.error(
            f"Unable to publish graph #{graph_id} exec #{graph_exec.id}: {err}"
        )
        if admin_requeue:
            # Leave the stuck run QUEUED so the admin can retry; failing it
            # would put it out of reach of the requeue tools.
            raise
        await edb.update_node_execution_status_batch(
            [node_exec.node_exec_id for node_exec in graph_exec.node_executions],
            ExecutionStatus.FAILED,
        )
        await edb.update_graph_execution_stats(
            graph_exec_id=graph_exec.id,
            status=ExecutionStatus.FAILED,
            stats=GraphExecutionStats(error=err),
        )
        raise

    # On the queue, the run will happen: report it before the next await, so a
    # call cancelled from here on still leaves its retry key pointing at it.
    await report_started_run(graph_exec.id)

    try:
        await get_async_execution_event_bus().publish(graph_exec)
        logger.info(f"Published update for execution #{graph_exec.id} to event bus")
    except Exception as e:
        logger.error(
            f"Failed to publish execution event for graph exec #{graph_exec.id}: {e}"
        )

    # An admin requeue publishes a run that was already counted when it was
    # first queued. (A run parked for spend approval at creation is counted
    # when it resumes, so this is not gated on is_new_execution.)
    if not admin_requeue:
        try:
            await odb.increment_onboarding_runs(user_id)
            logger.info(
                f"Incremented user #{user_id} onboarding runs for exec #{graph_exec.id}"
            )
        except Exception as e:
            logger.error(
                f"Failed to increment onboarding runs for user #{user_id}: {e}"
            )

    if is_new_execution:
        product_analytics.track_agent_run_started(
            user_id=user_id,
            graph_id=graph_id,
            graph_exec_id=graph_exec.id,
            trigger=trigger,
            trigger_ref=trigger_ref,
            expert_id=expert_id,
            preset_id=preset_id,
            is_dry_run=dry_run,
        )

    return graph_exec


async def nesting_runs(
    graph_exec: GraphExecutionMeta, user_id: str, edb
) -> list[GraphExecutionMeta | None]:
    """The runs a sub-graph run is nested in, nearest first, ending in None
    when a parent run no longer exists. Empty for a run nothing nested."""
    runs: list[GraphExecutionMeta | None] = []
    while (
        graph_exec.trigger_source == ExecutionTrigger.SUBGRAPH
        and graph_exec.trigger_ref
    ):
        parent = await edb.get_graph_execution_meta(
            user_id=user_id, execution_id=graph_exec.trigger_ref
        )
        runs.append(parent)
        if parent is None:
            break
        graph_exec = parent
    return runs


async def _run_settings(gdb, user_id: str, run: GraphExecutionMeta) -> GraphSettings:
    """The settings the run's workflow has where the run is: for a team's expert,
    those whoever manages the team's experts gave it, never the member's own."""
    if (actor := acting_team_expert()) is not None:
        return await gdb.get_team_expert_graph_settings(
            expert_id=actor.expert_id,
            graph_id=run.graph_id,
            graph_version=run.graph_version,
        )
    return await gdb.get_graph_settings(
        user_id=user_id,
        graph_id=run.graph_id,
        graph_version=run.graph_version,
        organization_id=run.organization_id,
        team_id=run.team_id,
    )


async def _keep_nesting_safe_modes(
    execution_context: ExecutionContext,
    nesting: list[GraphExecutionMeta | None],
    user_id: str,
    gdb,
) -> ExecutionContext:
    """A sub-graph run starts under the safe mode of the run that nested it, so a
    resumed one also asks when the setting is on now for a run it is nested in, read
    where that run is. When a parent run is gone, the mode stays on."""
    hitl = execution_context.human_in_the_loop_safe_mode
    for parent in nesting:
        if hitl:
            break
        if parent is None:
            hitl = True
            break
        settings = await _run_settings(gdb, user_id, parent)
        hitl = hitl or settings.human_in_the_loop_safe_mode
    return execution_context.model_copy(update={"human_in_the_loop_safe_mode": hitl})


async def _version_given(
    user_id: str, expert_id: str, graph_id: str, graph_version: int | None
) -> int:
    """The version of the workflow a team's expert starts. It starts only what its
    team gave it, whoever asks: the member it works for may run other versions, as
    themselves. The workflows inside a workflow come with it.

    Raises:
        GraphNotAccessibleError: the team didn't give it this workflow, or not in
            *graph_version*.
    """
    given = await team_expert_chats_db().versions_given_to_team_expert(
        user_id, expert_id, graph_id
    )
    if not given:
        raise GraphNotAccessibleError(
            f"Workflow #{graph_id} is not one of those the expert's team gave it"
        )
    if graph_version is None:
        return given[-1]
    if graph_version not in given:
        raise GraphNotAccessibleError(
            f"Version {graph_version} of workflow #{graph_id} is not the one the "
            "expert's team gave it"
        )
    return graph_version


async def _refuse_unapproved_spend(user_id: str, expert_id: str) -> None:
    """A team's expert past its approval threshold starts nothing: whoever
    manages the team's experts approves it for every member, so no member's run
    waits for an answer they can't give."""
    if needed := await _spend_approval_required(user_id, expert_id):
        raise ExpertRunPausedError(needed.refusal, expert_id)


async def _spend_approval_required(user_id: str, expert_id: str):
    return await spend_approval_db().spend_approval_required(user_id, expert_id)


async def _bills_own_wallet(user_id: str, organization_id: str | None) -> bool:
    """Whether the run's org is the user's own personal org, which bills their wallet.

    Raises ``InsufficientBalanceError`` for another user's personal org.
    """
    if not organization_id:
        return False
    owner = await credit_db().get_personal_org_owner(organization_id)
    if owner is not None and owner != user_id:
        raise InsufficientBalanceError(
            "A personal organization pays only for its owner's usage",
            user_id=user_id,
            balance=0,
            amount=0,
        )
    return owner is not None


async def _park_for_spend_approval(**kwargs) -> None:
    await spend_approval_db().park_execution_for_spend_approval(**kwargs)


async def _parked_spend_decision(
    user_id: str, expert_id: str, graph_exec_id: str
) -> ReviewStatus | None:
    return await spend_approval_db().parked_spend_decision(
        user_id, expert_id, graph_exec_id
    )


# ============ Execution Output Helpers ============ #


class ExecutionOutputEntry(BaseModel):
    node: Node
    node_exec_id: str
    data: BlockOutputEntry
    # The producing node's Sentry trace, which the output's routing continues,
    # and when the output was produced (monotonic), for the routing's wait.
    trace_headers: dict[str, str] = Field(default_factory=dict, exclude=True)
    produced_at: float = Field(default_factory=time.monotonic, exclude=True)


# How long a stopped run's cleanup waits for nodes whose block is still running
# after the cancel. The cleanup gives all its nodes this one grace together, so
# blocks that ignore the cancel can't hold a stop past stop_graph_execution's
# 15 s wait.
NODE_UNWIND_GRACE_SECONDS = 5.0


class NodeExecutionProgress:
    def __init__(self):
        self.output: dict[str, list[ExecutionOutputEntry]] = defaultdict(list)
        self.tasks: dict[str, Future] = {}
        self._lock = threading.Lock()
        # A stop marks a node's future done at once, before its task has
        # unwound to the bookkeeping for its block, so wait_for_done watches
        # the task itself and then the bookkeeping. See wait_for_done.
        self._unwinding: dict[asyncio.Future, str] = {}
        self._settling: dict[asyncio.Future, str] = {}
        # Set when the run's user ended it (a stop request or a known error),
        # rather than the platform failing, and that cancels these nodes.
        self.stop_requested = False

    def add_task(self, node_exec_id: str, task: Future):
        self.tasks[node_exec_id] = task

    def track_unwinding(self, node_exec_id: str, task: asyncio.Future) -> None:
        self._track(self._unwinding, node_exec_id, task)

    def track_settling(self, node_exec_id: str, settle: asyncio.Future) -> None:
        self._track(self._settling, node_exec_id, settle)

    def _track(
        self,
        pending: dict[asyncio.Future, str],
        node_exec_id: str,
        work: asyncio.Future,
    ) -> None:
        with self._lock:
            pending[work] = node_exec_id
        work.add_done_callback(lambda done: self._untrack(pending, done))

    def _untrack(
        self, pending: dict[asyncio.Future, str], work: asyncio.Future
    ) -> None:
        with self._lock:
            pending.pop(work, None)

    def add_output(self, output: ExecutionOutputEntry):
        with self._lock:
            self.output[output.node_exec_id].append(output)

    def pop_output(self) -> ExecutionOutputEntry | None:
        exec_id = self._next_exec()
        if not exec_id:
            return None

        if self._pop_done_task(exec_id):
            return self.pop_output()

        with self._lock:
            if next_output := self.output[exec_id]:
                return next_output.pop(0)

        return None

    def has_ended(self) -> bool:
        """Whether every task of this node's executions has ended, its block
        and its bookkeeping alike. Unlike is_done, a stop doesn't make it so:
        a block that ignores the cancel runs on until it returns."""
        with self._lock:
            return not self._unwinding and not self._settling

    def is_done(self, wait_time: float = 0.0) -> bool:
        exec_id = self._next_exec()
        if not exec_id:
            return True

        if self._pop_done_task(exec_id):
            return self.is_done(wait_time)

        if wait_time <= 0:
            return False

        try:
            self.tasks[exec_id].result(wait_time)
        except TimeoutError:
            pass
        except Exception as e:
            logger.error(
                f"Task for exec ID {exec_id} failed with error: {e.__class__.__name__} {str(e)}"
            )
            pass
        return self.is_done(0)

    def stop(self, stop_requested: bool = False) -> list[str]:
        """
        Stops all tasks and clears the output.
        This is useful for cleaning up when the execution is cancelled or terminated.
        ``stop_requested`` says the run's user ended it: a stop request, or a
        known error such as a node the balance can't pay for.
        Returns a list of execution IDs that were stopped.
        """
        self.stop_requested = stop_requested
        cancelled_ids = []
        for task_id, task in self.tasks.items():
            if task.done():
                continue
            task.cancel()
            cancelled_ids.append(task_id)
        return cancelled_ids

    def wait_for_done(self, timeout: float = 5.0, unwind_until: float | None = None):
        """
        Wait for all cancelled tasks to complete cancellation.

        A node's bookkeeping, which begins once its block has finished, is
        waited for in full: the run's terminal write would otherwise fail
        the node before its own status lands. A node whose block is still
        running is waited for up to NODE_UNWIND_GRACE_SECONDS, since a block
        may ignore the cancel.

        Args:
            timeout: Maximum time to wait for cancellation in seconds
            unwind_until: When to stop waiting for a node whose block is still
                running (a time.time() value); by default
                NODE_UNWIND_GRACE_SECONDS from now
        """
        start_time = time.time()
        if unwind_until is None:
            unwind_until = start_time + NODE_UNWIND_GRACE_SECONDS

        while time.time() - start_time < timeout:
            while self.pop_output():
                pass

            unwound = not self._unwinding or time.time() >= unwind_until
            if self.is_done() and unwound and not self._settling:
                return

            time.sleep(0.1)  # Small delay to avoid busy waiting

        with self._lock:
            settling = sorted(self._settling.values())
        raise TimeoutError(
            "Timeout waiting for cancellation of tasks: "
            f"{list(self.tasks.keys()) + settling}"
        )

    def _pop_done_task(self, exec_id: str) -> bool:
        task = self.tasks.get(exec_id)
        if not task:
            return True

        if not task.done():
            return False

        with self._lock:
            if self.output[exec_id]:
                return False

        self.tasks.pop(exec_id)
        return True

    def _next_exec(self) -> str | None:
        if not self.tasks:
            return None
        return next(iter(self.tasks.keys()))
