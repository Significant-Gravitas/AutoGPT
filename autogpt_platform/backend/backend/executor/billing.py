import asyncio
import logging
import math
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from prisma.enums import AlertCause

from backend.blocks import get_block
from backend.blocks._base import Block
from backend.data import redis_client as redis
from backend.data.credit import UsageTransactionMetadata
from backend.data.execution import ExecutionContext, ExecutionStatus, NodeExecutionEntry
from backend.data.expert_spend import add_weekly_spend, add_weekly_spend_sync
from backend.data.model import NodeExecutionStats
from backend.notifications.alert_causes import LowBalanceCause, ZeroBalanceCause
from backend.util.clients import (
    get_database_manager_async_client,
    get_database_manager_client,
    get_notification_manager_client,
)
from backend.util.exceptions import InsufficientBalanceError
from backend.util.logging import TruncatedLogger
from backend.util.metrics import DiscordChannel
from backend.util.settings import Settings
from backend.util.type import coerce_inputs_to_schema

from .utils import LogMetadata, block_usage_cost, execution_usage_cost

if TYPE_CHECKING:
    from backend.data.db_manager import DatabaseManagerClient

_logger = logging.getLogger(__name__)
logger = TruncatedLogger(_logger, prefix="[Billing]")
settings = Settings()

# Redis key prefix for tracking insufficient funds Discord notifications.
# We only send one notification per user per agent until they top up credits.
INSUFFICIENT_FUNDS_NOTIFIED_PREFIX = "insufficient_funds_discord_notified"
# TTL for the notification flag (30 days) - acts as a fallback cleanup
INSUFFICIENT_FUNDS_NOTIFIED_TTL_SECONDS = 30 * 24 * 60 * 60


def get_db_client() -> "DatabaseManagerClient":
    return get_database_manager_client()


async def clear_insufficient_funds_notifications(user_id: str) -> int:
    """
    Clear all insufficient funds notification flags for a user.

    This should be called when a user tops up their credits, allowing
    Discord notifications to be sent again if they run out of funds.

    Args:
        user_id: The user ID to clear notifications for.

    Returns:
        The number of keys that were deleted.
    """
    try:
        redis_client = await redis.get_redis_async()
        pattern = f"{INSUFFICIENT_FUNDS_NOTIFIED_PREFIX}:{user_id}:*"
        keys = [key async for key in redis_client.scan_iter(match=pattern)]
        # Keys here span multiple graph IDs and therefore multiple cluster
        # slots — a bulk DELETE would raise CROSSSLOT, so delete per key.
        deleted = 0
        for key in keys:
            deleted += await redis_client.delete(key)
        return deleted
    except Exception as e:
        logger.warning(
            f"Failed to clear insufficient funds notification flags for user "
            f"{user_id}: {e}"
        )
        return 0


def _block_has_paid_cost_entry(block: Block, input_data: "dict[str, Any]") -> bool:
    """Whether any non-free BLOCK_COSTS entry matches this input — even if
    pre-flight is 0.

    Used to guard dynamic-cost blocks (SECOND/ITEMS/COST_USD) whose
    pre-flight cost is 0 but whose post-flight reconciliation will debit
    a real amount. A user with non-positive balance must not be allowed
    to start such a block. Free entries (e.g. Ollama models, Jev's BYOK
    price) never debit, so they don't count.
    """
    from backend.data.block_cost_config import BLOCK_COSTS

    from .utils import _is_cost_filter_match, _with_schema_defaults

    block_costs = BLOCK_COSTS.get(type(block))
    if not block_costs:
        return False
    input_data = _with_schema_defaults(block, input_data, resolved_model=None)
    return any(
        not bc.is_free and _is_cost_filter_match(bc.cost_filter, input_data)
        for bc in block_costs
    )


def resolve_block_cost(
    node_exec: NodeExecutionEntry,
) -> tuple["Block | None", int, dict[str, Any]]:
    """Look up the block and compute its pre-flight usage cost for an exec.

    Shared by ``charge_usage`` and ``charge_reconciled_usage`` so the
    ``(get_block, block_usage_cost)`` lookup lives in exactly one place.
    Returns ``(block, cost, matching_filter)``. ``block`` is ``None`` if
    the block id can't be resolved — callers should treat that as
    "nothing to charge".
    """
    block = get_block(node_exec.block_id)
    if not block:
        logger.error(f"Block {node_exec.block_id} not found.")
        return None, 0, {}
    cost, matching_filter = block_usage_cost(block=block, input_data=node_exec.inputs)
    return block, cost, matching_filter


def charge_usage(
    node_exec: NodeExecutionEntry,
    execution_count: int,
) -> tuple[int, int, int]:
    """Pre-flight charge for a node execution.

    Returns ``(total_cost, remaining_balance, block_pre_flight_cost)``.
    ``block_pre_flight_cost`` is the block-only portion (excludes the
    every-N-blocks ``execution_usage_cost``) so reconciliation can settle
    its delta against the exact value charged here, not a re-fetched one
    that may have drifted if the estimates JSON was hot-swapped between
    the two calls.
    """
    total_cost = 0
    remaining_balance = 0
    block_pre_flight = 0
    db_client = get_db_client()
    block, cost, matching_filter = resolve_block_cost(node_exec)
    if not block:
        return total_cost, 0, block_pre_flight
    # A usage-priced block is billed after it runs, so what it may cost is held first.
    cost = max(cost, usage_hold(block, node_exec.inputs))

    org_id = billed_org_id(node_exec.execution_context)
    if cost > 0:
        block_metadata = UsageTransactionMetadata(
            graph_exec_id=node_exec.graph_exec_id,
            graph_id=node_exec.graph_id,
            node_exec_id=node_exec.node_exec_id,
            node_id=node_exec.node_id,
            block_id=node_exec.block_id,
            block=block.name,
            input=matching_filter,
            reason=f"Ran block {node_exec.block_id} {block.name}",
        )
        if org_id:
            remaining_balance = db_client.spend_org_credits(
                org_id=org_id,
                user_id=node_exec.user_id,
                cost=cost,
                metadata=block_metadata,
                team_id=node_exec.execution_context.team_id,
            )
        else:
            remaining_balance = db_client.spend_credits(
                user_id=node_exec.user_id,
                cost=cost,
                metadata=block_metadata,
            )
        total_cost += cost
        block_pre_flight = cost

    # execution_count=0 is used by charge_node_usage for nested tool calls
    # which must not be pushed into higher execution-count tiers.
    # execution_usage_cost(0) would trigger a charge because 0 % threshold == 0,
    # so skip it entirely when execution_count is 0.
    cost, usage_count = (
        execution_usage_cost(execution_count) if execution_count > 0 else (0, 0)
    )
    if cost > 0:
        exec_metadata = UsageTransactionMetadata(
            graph_exec_id=node_exec.graph_exec_id,
            graph_id=node_exec.graph_id,
            input={
                "execution_count": usage_count,
                "charge": "Execution Cost",
            },
            reason=f"Execution Cost for {usage_count} blocks of ex_id:{node_exec.graph_exec_id} g_id:{node_exec.graph_id}",
        )
        if org_id:
            remaining_balance = db_client.spend_org_credits(
                org_id=org_id,
                user_id=node_exec.user_id,
                cost=cost,
                metadata=exec_metadata,
                team_id=node_exec.execution_context.team_id,
            )
        else:
            remaining_balance = db_client.spend_credits(
                user_id=node_exec.user_id,
                cost=cost,
                metadata=exec_metadata,
            )
        total_cost += cost

    if total_cost > 0 and node_exec.execution_context.expert_id:
        # Reconciliation takes a refund off the counters this names only.
        node_exec.pre_flight_spend = add_weekly_spend_sync(
            node_exec.execution_context.expert_id, total_cost
        )

    return total_cost, remaining_balance, block_pre_flight


# Held for a usage-priced block whose inputs don't bound its cost and whose
# cost entry names no `max_cost`: $0.10, the most of the measured pre-flight means.
DEFAULT_USAGE_HOLD = 10
_USAGE_PRICED = frozenset({"second", "items", "cost_usd"})


def usage_hold(block: Block, input_data: "dict[str, Any]") -> int:
    """Credits to hold before a usage-priced block (SECOND, ITEMS, COST_USD)
    runs: the price of the most usage its inputs allow (``Block.max_usage``),
    else its cost entry's ``max_cost``, else ``DEFAULT_USAGE_HOLD``. 0 for any
    other block. Reconciliation settles the hold against the real cost."""
    from backend.data.block_cost_config import BLOCK_COSTS

    from .utils import _is_cost_filter_match, _with_schema_defaults

    input_data = _with_schema_defaults(block, input_data, resolved_model=None)
    entry = next(
        (
            bc
            for bc in BLOCK_COSTS.get(type(block), [])
            if _is_cost_filter_match(bc.cost_filter, input_data)
        ),
        None,
    )
    if entry is None or entry.is_free or entry.cost_type.value not in _USAGE_PRICED:
        return 0
    # A tool call is held on the model's raw arguments: price what validate_exec will run.
    run_input = dict(input_data)
    try:
        coerce_inputs_to_schema(run_input, block.input_schema)
        most = block.max_usage(run_input)
    except (TypeError, ValueError):
        most = None
    if most is not None:
        bound, _ = block_usage_cost(block=block, input_data=run_input, stats=most)
        if bound > 0:
            return bound
    return entry.max_cost if entry.max_cost is not None else DEFAULT_USAGE_HOLD


def billed_org_id(context: ExecutionContext) -> str | None:
    """The org whose balance pays for the run, or None for its user's own wallet.

    Read from the pin set when the run was queued.
    """
    return None if context.bills_own_wallet else context.organization_id


def redispatch_reconcile_baseline(node_exec: NodeExecutionEntry) -> int | None:
    """What a re-dispatched node has billed, for its reconciliation to settle
    against. Its first dispatch was charged and this one is not (#15272).

    - REVIEW: the run that parked the block returned without doing anything,
      and ``on_node_execution`` reconciled it as a COMPLETED run with empty
      stats. That settled the charge down to the block's price for empty
      stats: the run price for per-run blocks, 0 for usage-priced ones. (A
      SECOND-priced park would have settled to 1 credit, since a sub-second
      run bills one unit; no block that can pause is SECOND-priced.) A
      usage-priced block's hold (``usage_hold``) is taken again here, as at
      its first dispatch; that price plus the hold is returned, so the resumed
      run settles to one run's cost. Raises ``InsufficientBalanceError`` when
      the balance can't cover the hold.
    - RUNNING: the pod died before reconciling, so the pre-flight charge
      still stands. ``None`` lets reconciliation derive it again for the model
      the rerun records. A charge that held a usage-priced block's cost is
      derived here instead, hold included, and equals that charge unless the
      price changed in between.
    """
    block = get_block(node_exec.block_id)
    if not block:
        return None
    hold = usage_hold(block, node_exec.inputs)
    if node_exec.redispatched_from != ExecutionStatus.REVIEW:
        if not hold:
            return None
        pre_flight, _ = block_usage_cost(block=block, input_data=node_exec.inputs)
        return max(pre_flight, hold)
    settled, _ = block_usage_cost(
        block=block, input_data=node_exec.inputs, stats=NodeExecutionStats()
    )
    if hold > 0:
        metadata = UsageTransactionMetadata(
            graph_exec_id=node_exec.graph_exec_id,
            graph_id=node_exec.graph_id,
            node_exec_id=node_exec.node_exec_id,
            node_id=node_exec.node_id,
            block_id=node_exec.block_id,
            block=block.name,
            reason=f"Resumed block {node_exec.block_id} {block.name}",
        )
        if org_id := billed_org_id(node_exec.execution_context):
            get_db_client().spend_org_credits(
                org_id=org_id,
                user_id=node_exec.user_id,
                cost=hold,
                metadata=metadata,
                team_id=node_exec.execution_context.team_id,
            )
        else:
            get_db_client().spend_credits(
                user_id=node_exec.user_id, cost=hold, metadata=metadata
            )
    return settled + hold


def bills_stop_estimate(status: ExecutionStatus, stopped: bool) -> bool:
    """Whether a node's settlement adds the estimated input tokens of LLM
    requests it cut off mid-call (``abandoned_input_token_count``) to the
    usage the provider reported: when its user ended the run (``stopped``),
    by a stop request or a known error such as a node the balance can't pay
    for, and with it the node. This is the one case billed on an estimate;
    every other settlement bills the reported usage alone.
    """
    return stopped and status == ExecutionStatus.TERMINATED


def _with_stop_estimate(
    block: Block,
    input_data: "dict[str, Any]",
    stats: NodeExecutionStats,
    post_flight: int,
    pre_flight: int,
) -> int:
    """``post_flight`` plus the stop estimate (see ``bills_stop_estimate``),
    priced at the model's input rate. Token-priced (TOKENS) and
    provider-cost-priced (COST_USD) LLM entries bill it; a model with no
    input rate keeps at least its pre-flight charge."""
    from backend.blocks._base import BlockCostType
    from backend.data.block_cost_config import (
        _USD_PER_1M_DIVISOR,
        BLOCK_COSTS,
        TOKEN_COST,
        _lookup_llm_model,
    )

    from .utils import _is_cost_filter_match, _with_schema_defaults

    tokens = stats.abandoned_input_token_count
    if tokens <= 0:
        return post_flight
    input_data = _with_schema_defaults(block, input_data, stats.resolved_model)
    block_cost = next(
        (
            bc
            for bc in BLOCK_COSTS.get(type(block)) or []
            if _is_cost_filter_match(bc.cost_filter, input_data)
        ),
        None,
    )
    if block_cost is None or block_cost.cost_type not in (
        BlockCostType.TOKENS,
        BlockCostType.COST_USD,
    ):
        return post_flight
    model = _lookup_llm_model(input_data.get("model"))
    rate = TOKEN_COST.get(model) if model else None
    if rate is None:
        return max(post_flight, pre_flight)
    if block_cost.cost_type == BlockCostType.TOKENS:
        return post_flight + math.ceil(tokens * rate.input / 1_000_000)
    # COST_USD bills cost_amount credits per USD; TOKEN_COST rates are
    # credits per 1M tokens at _USD_PER_1M_DIVISOR credits per USD.
    return post_flight + math.ceil(
        tokens * rate.input * block_cost.cost_amount / (_USD_PER_1M_DIVISOR * 1_000_000)
    )


async def charge_reconciled_usage(
    node_exec: NodeExecutionEntry,
    stats: NodeExecutionStats,
    pre_flight_charge: int | None = None,
    bill_stop_estimate: bool = False,
) -> tuple[int, int]:
    """Charge the dynamic portion of a block's cost from its execution stats.

    Computes post-flight cost from the execution stats and settles the delta
    against the pre-flight estimate. Positive delta → charge the user (allowed
    to push the balance negative — see below); negative delta → refund the
    overcharge (happens when a TOKENS block's flat MODEL_COST floor exceeds
    the real token-metered cost). Zero delta is a no-op — common for RUN-only
    blocks and any balanced estimate.

    Negative-balance handling: positive deltas are recorded with
    ``fail_insufficient_credits=False`` so a wallet that can't cover the
    shortfall ends up in debt rather than producing a `billing_leak`. The
    block already ran and the provider was already paid in real $$ — failing
    the spend would just hide the cost. The debt is naturally cleared on the
    next top-up (auto or manual), since top-ups simply add to the balance.

    Called once per node execution AFTER the block has finished running and
    stats (walltime, tokens, provider_cost) are populated. Swallows any
    unexpected exception so reconciliation never poisons the success path.

    ``pre_flight_charge`` lets the caller pin the baseline to the exact
    amount that was actually billed in `charge_usage`, instead of re-reading
    the historical-average JSON. Without this, a hot-swap of
    ``block_preflight_estimates.json`` between charge and reconciliation
    would shift the baseline and skew the delta.

    ``bill_stop_estimate`` (see ``bills_stop_estimate``) adds the estimated
    input tokens of LLM requests its user's ending of the run cut off mid-call.

    The node is priced on the model it recorded when it started
    (``stats.resolved_model``), so one still running at 00:00 UTC on its
    model's shutdown date settles at the rates of the model it ran.
    """
    try:
        db_client = get_database_manager_async_client()
        block = get_block(node_exec.block_id)
        if not block:
            return 0, 0

        if pre_flight_charge is None:
            pre_flight, _ = block_usage_cost(
                block=block,
                input_data=node_exec.inputs,
                pre_flight_resolved_model=stats.resolved_model,
            )
        else:
            pre_flight = pre_flight_charge
        post_flight, matching_filter = block_usage_cost(
            block=block, input_data=node_exec.inputs, stats=stats
        )
        if bill_stop_estimate:
            post_flight = _with_stop_estimate(
                block, node_exec.inputs, stats, post_flight, pre_flight
            )
        delta = post_flight - pre_flight
        if delta == 0:
            return 0, 0

        # spend_credits with a negative cost posts a USAGE transaction whose
        # amount is positive (i.e. credits back to the wallet). We reuse the
        # USAGE type so the refund is attributable to the same graph
        # execution in credit history.
        #
        # `fail_insufficient_credits=False` is passed for every reconciliation
        # spend. For positive deltas this bypasses the balance guard so the
        # spend always lands — the wallet may go negative; that's the point,
        # we'd rather record real debt than leak the cost. For negative deltas
        # (refunds) the flag is moot: `amount = -cost > 0`, so the SQL guard's
        # `$2 >= 0` short-circuit holds regardless.
        reconcile_metadata = UsageTransactionMetadata(
            graph_exec_id=node_exec.graph_exec_id,
            graph_id=node_exec.graph_id,
            node_exec_id=node_exec.node_exec_id,
            node_id=node_exec.node_id,
            block_id=node_exec.block_id,
            block=block.name,
            input={**matching_filter, "reconciled_delta": delta},
            reason=(
                f"Post-flight reconciliation for {block.name}: "
                f"actual={post_flight} credits, pre-flight={pre_flight}"
            ),
        )
        org_id = billed_org_id(node_exec.execution_context)
        if org_id:
            remaining_balance = await db_client.spend_org_credits(
                org_id=org_id,
                user_id=node_exec.user_id,
                cost=delta,
                metadata=reconcile_metadata,
                team_id=node_exec.execution_context.team_id,
                fail_insufficient_credits=False,
            )
        else:
            remaining_balance = await db_client.spend_credits(
                user_id=node_exec.user_id,
                cost=delta,
                metadata=reconcile_metadata,
                fail_insufficient_credits=False,
            )
        # Refunds can't push the balance below the threshold — skip.
        # Only fire user-level low-balance handling when the spend landed on
        # the USER ledger: no org context, or a personal org (which bills
        # the owner's wallet). Real-org deductions come from OrgBalance, so
        # the user's personal auto-top-up must not trigger for those.
        # The delta has landed, so a failed check is logged here instead of
        # dropping the delta via the handler below.
        if delta > 0:
            try:
                user_ledger = not org_id or (
                    await db_client.get_personal_org_owner(org_id) is not None
                )
                if user_ledger:
                    # handle_low_balance is sync + does a blocking RPC;
                    # dispatch to thread so we don't block the event loop.
                    # Rare path (threshold crossings only).
                    await asyncio.to_thread(
                        handle_low_balance,
                        get_db_client(),
                        node_exec.user_id,
                        remaining_balance,
                        delta,
                    )
            except Exception:
                logger.exception(
                    f"Low-balance check failed after reconciling node "
                    f"{node_exec.node_exec_id}"
                )
        # Keep the expert's weekly meter honest for dynamic-cost blocks:
        # positive deltas add spend, refunds subtract from the counters that
        # counted the pre-flight charge (none for a re-dispatched node).
        if node_exec.execution_context.expert_id:
            await add_weekly_spend(
                node_exec.execution_context.expert_id,
                delta,
                refund_of=node_exec.pre_flight_spend,
            )
        return delta, remaining_balance
    except Exception:
        logger.exception(
            f"charge_reconciled_usage failed unexpectedly for block "
            f"{node_exec.block_id}"
        )
        return 0, 0


async def charge_node_usage(node_exec: NodeExecutionEntry) -> tuple[int, int]:
    """Charge a single node execution to the user.

    Public async wrapper around charge_usage for blocks (e.g. the
    OrchestratorBlock) that spawn nested node executions outside the main
    queue and therefore need to charge them explicitly.

    Also handles low-balance notification so callers don't need to touch
    private functions directly.

    Note: this **does not** increment the global execution counter
    (``increment_execution_count``). Nested tool executions are sub-steps
    of a single block run from the user's perspective and should not push
    them into higher per-execution cost tiers.

    Pins ``node_exec.pre_flight_charge`` to the block cost actually spent,
    so the post-flight reconciliation settles against what the wallet paid
    (as the main queue does), not against a re-derived catalogue estimate.
    """

    def _run():
        total_cost, remaining, block_pre_flight = charge_usage(node_exec, 0)
        node_exec.pre_flight_charge = block_pre_flight
        if total_cost > 0:
            try:
                handle_low_balance(
                    get_db_client(), node_exec.user_id, remaining, total_cost
                )
            except Exception:
                # The spend has landed: a failed alert must not report it as a
                # failed charge, or the caller drops it from the run's cost.
                logger.exception(
                    f"Low-balance check failed after charging node "
                    f"{node_exec.node_exec_id}"
                )
        return total_cost, remaining

    return await asyncio.to_thread(_run)


async def try_send_insufficient_funds_notif(
    user_id: str,
    graph_id: str,
    error: InsufficientBalanceError,
    log_metadata: LogMetadata,
) -> None:
    """Send an insufficient-funds notification, swallowing failures."""
    try:
        await asyncio.to_thread(
            handle_insufficient_funds_notif,
            get_db_client(),
            user_id,
            graph_id,
            error,
        )
    except Exception as notif_error:  # pragma: no cover
        log_metadata.warning(
            f"Failed to send insufficient funds notification: {notif_error}"
        )


def _zero_balance_redis_key(user_id: str, graph_id: str) -> str:
    return f"{INSUFFICIENT_FUNDS_NOTIFIED_PREFIX}:{user_id}:{graph_id}"


def _build_zero_balance_alert_payload(
    user_id: str,
    graph_id: str,
    agent_name: str,
    e: InsufficientBalanceError,
) -> tuple[dict[str, Any], str]:
    shortfall = abs(e.amount) - e.balance
    base_url = settings.config.frontend_base_url or settings.config.platform_base_url
    cause_data = ZeroBalanceCause(
        cta_path="/settings/billing",
        agent=agent_name,
        shortfall_display=f"${shortfall / 100:,.2f}",
    ).model_dump(mode="json")
    alert_message = (
        f"❌ **Insufficient Funds Alert**\n"
        f"User: `{user_id}`\n"
        f"Agent: {agent_name}\n"
        f"Current balance: ${e.balance / 100:.2f}\n"
        f"Attempted cost: ${abs(e.amount) / 100:.2f}\n"
        f"Shortfall: ${abs(shortfall) / 100:.2f}\n"
        f"[View User Details]({base_url}/admin/spending?search={quote(user_id, safe='')})"
    )
    return cause_data, alert_message


def _send_insufficient_funds_discord_alert(alert_message: str) -> None:
    try:
        get_notification_manager_client().discord_system_alert(
            alert_message, DiscordChannel.PRODUCT
        )
    except Exception as alert_error:
        logger.error(f"Failed to send insufficient funds Discord alert: {alert_error}")


def handle_insufficient_funds_notif(
    db_client: "DatabaseManagerClient",
    user_id: str,
    graph_id: str,
    e: InsufficientBalanceError,
) -> None:
    # Check if we've already sent a notification for this user+agent combo.
    # We only send one notification per user per agent until they top up credits.
    redis_key = _zero_balance_redis_key(user_id, graph_id)
    try:
        redis_client = redis.get_redis()
        # SET NX returns True only if the key was newly set (didn't exist)
        is_new_notification = redis_client.set(
            redis_key,
            "1",
            nx=True,
            ex=INSUFFICIENT_FUNDS_NOTIFIED_TTL_SECONDS,
        )
        if not is_new_notification:
            # Already notified for this user+agent, skip all notifications
            logger.debug(
                f"Skipping duplicate insufficient funds notification for "
                f"user={user_id}, graph={graph_id}"
            )
            return
    except Exception as redis_error:
        # If Redis fails, log and continue to send the notification
        # (better to occasionally duplicate than to never notify)
        logger.warning(
            f"Failed to check/set insufficient funds notification flag in Redis: "
            f"{redis_error}"
        )

    metadata = db_client.get_graph_metadata(graph_id)
    agent_name = metadata.name if metadata else "Unknown Agent"
    cause_data, alert_message = _build_zero_balance_alert_payload(
        user_id=user_id,
        graph_id=graph_id,
        agent_name=agent_name,
        e=e,
    )

    # Raise the alert condition rather than sending: the alert engine owns
    # debouncing, coalescing and the daily cap, and folds anything it can't
    # send into the next Briefing.
    db_client.raise_alert_condition(
        user_id=user_id,
        cause=AlertCause.ZERO_BALANCE,
        cause_key=f"zero_balance:{graph_id}",
        data=cause_data,
    )
    _send_insufficient_funds_discord_alert(alert_message)


async def try_send_insufficient_funds_notif_async(
    db_client: Any,
    user_id: str,
    graph_id: str,
    e: InsufficientBalanceError,
) -> None:
    """Async counterpart to ``handle_insufficient_funds_notif`` for scheduler skips."""
    redis_key = _zero_balance_redis_key(user_id, graph_id)
    claimed_redis_client: Any = None
    try:
        redis_client = await redis.get_redis_async()
        is_new_notification = await redis_client.set(
            redis_key,
            "1",
            nx=True,
            ex=INSUFFICIENT_FUNDS_NOTIFIED_TTL_SECONDS,
        )
        if not is_new_notification:
            logger.debug(
                f"Skipping duplicate insufficient funds notification for "
                f"user={user_id}, graph={graph_id}"
            )
            return
        claimed_redis_client = redis_client
    except Exception as redis_error:
        logger.warning(
            f"Failed to check/set insufficient funds notification flag in Redis: "
            f"{redis_error}"
        )

    try:
        metadata = await db_client.get_graph_metadata(graph_id)
        agent_name = metadata.name if metadata else "Unknown Agent"
        cause_data, alert_message = _build_zero_balance_alert_payload(
            user_id=user_id,
            graph_id=graph_id,
            agent_name=agent_name,
            e=e,
        )
        await db_client.raise_alert_condition(
            user_id=user_id,
            cause=AlertCause.ZERO_BALANCE,
            cause_key=f"zero_balance:{graph_id}",
            data=cause_data,
        )
    except Exception as notif_error:
        if claimed_redis_client is not None:
            try:
                await claimed_redis_client.delete(redis_key)
            except Exception as release_error:
                logger.warning(
                    f"Failed to release insufficient funds notification flag in Redis: "
                    f"{release_error}"
                )
        logger.warning(
            f"Failed to raise zero-balance alert condition for "
            f"user={user_id}, graph={graph_id}: {notif_error}"
        )
        return

    await asyncio.to_thread(_send_insufficient_funds_discord_alert, alert_message)


def handle_low_balance(
    db_client: "DatabaseManagerClient",
    user_id: str,
    current_balance: int,
    transaction_cost: int,
) -> None:
    """Check and handle low balance scenarios after a transaction"""
    LOW_BALANCE_THRESHOLD = settings.config.low_balance_threshold

    balance_before = current_balance + transaction_cost

    if (
        current_balance < LOW_BALANCE_THRESHOLD
        and balance_before >= LOW_BALANCE_THRESHOLD
    ):
        base_url = (
            settings.config.frontend_base_url or settings.config.platform_base_url
        )
        db_client.raise_alert_condition(
            user_id=user_id,
            cause=AlertCause.LOW_BALANCE,
            cause_key="low_balance",
            data=_low_balance_cause(
                current_balance, transaction_cost, db_client, user_id
            ).model_dump(mode="json"),
        )

        try:
            alert_message = (
                f"⚠️ **Low Balance Alert**\n"
                f"User: `{user_id}`\n"
                f"Balance dropped below ${LOW_BALANCE_THRESHOLD / 100:.2f}\n"
                f"Current balance: ${current_balance / 100:.2f}\n"
                f"Transaction cost: ${transaction_cost / 100:.2f}\n"
                f"[View User Details]({base_url}/admin/spending?search={quote(user_id, safe='')})"
            )
            get_notification_manager_client().discord_system_alert(
                alert_message, DiscordChannel.PRODUCT
            )
        except Exception as e:
            logger.warning(f"Failed to send low balance Discord alert: {e}")


def _low_balance_cause(
    current_balance: int,
    transaction_cost: int,
    db_client: "DatabaseManagerClient",
    user_id: str,
) -> LowBalanceCause:
    """Forecast the runway from what the account actually spends.

    The rate used to be the cost of the single transaction that crossed the
    threshold, which is not a rate at all: a one-cent charge against a
    five-credit balance forecast a run-out date over a year away, inside an
    email whose entire point is that the balance is nearly gone. Both the date
    and the "per day" figure reached the customer.

    With too little history to average, the forecast slots are left unset and
    the alert says the balance is low without naming a date.
    """
    daily_rate = db_client.get_recent_daily_spend(user_id)
    balance_display = f"${current_balance / 100:,.2f}"
    scheduled_agents = db_client.count_scheduled_agents(user_id)

    if daily_rate <= 0:
        return LowBalanceCause(
            cta_path="/settings/billing",
            balance_display=balance_display,
            scheduled_agents=scheduled_agents,
        )

    days_left = max(int(current_balance / daily_rate), 0)
    runs_out = datetime.now(tz=timezone.utc) + timedelta(days=days_left)
    return LowBalanceCause(
        cta_path="/settings/billing",
        days_left=days_left,
        daily_rate_display=f"${daily_rate / 100:,.2f}",
        balance_display=balance_display,
        runs_out_label=f"{runs_out.day} {runs_out.strftime('%b')}",
        scheduled_agents=scheduled_agents,
    )
