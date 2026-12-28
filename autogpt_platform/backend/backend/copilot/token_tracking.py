"""Shared usage persistence and rate-limit recording.

Both the baseline (OpenRouter) and SDK (Anthropic) service layers need to:
  1. Append a ``Usage`` record to the session.
  2. Log the turn's token counts and cost.
  3. Record the real generation cost in Redis for rate-limiting.
  4. Write a PlatformCostLog entry for admin cost tracking.

This module extracts that common logic so both paths stay in sync.
"""

import asyncio
import logging
import math
import re
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from openai.types.completion_usage import PromptTokensDetails

from backend.copilot.credit_billing import credit_billed_turn, record_credit_billed_cost
from backend.copilot.org_cost_context import team_cost_context
from backend.copilot.trial_cost_context import (
    get_trial_cost_context,
    restore_cost_context,
)
from backend.data.db_accessors import platform_cost_db
from backend.data.expert_spend import add_weekly_spend
from backend.data.platform_cost import PlatformCostEntry, usd_to_microdollars
from backend.integrations.credential_scope import acting_team_expert

from .context import get_current_envelope
from .model import ChatSession, Usage
from .rate_limit import record_cost_usage
from .tree import MICRODOLLARS_PER_CREDIT, charge_turn

logger = logging.getLogger(__name__)


def _extract_cache_creation_tokens(ptd: PromptTokensDetails) -> int:
    """Return cache-write token count from a ``PromptTokensDetails`` object.

    Two provider-specific field names exist:
    - OpenRouter streams ``cache_write_tokens`` (typed attr on newer SDK,
      ``model_extra`` on older SDK).
    - Direct Anthropic API uses ``cache_creation_input_tokens`` in
      ``model_extra`` (never a typed attr on the OpenAI SDK).
    """
    typed_val = getattr(ptd, "cache_write_tokens", None)
    if typed_val:
        return int(typed_val)
    extras = ptd.model_extra or {}
    return int(
        extras.get("cache_write_tokens")
        or extras.get("cache_creation_input_tokens")
        or 0
    )


# Hold strong references to in-flight cost log tasks to prevent GC.
_pending_log_tasks: set[asyncio.Task[None]] = set()
# Guards all reads and writes to _pending_log_tasks. Done callbacks (discard)
# fire from the event loop thread; drain_pending_cost_logs iterates the set
# from any caller — the lock prevents RuntimeError from concurrent modification.
_pending_log_tasks_lock = threading.Lock()
# Per-loop semaphores: asyncio.Semaphore is not thread-safe and must not be
# shared across event loops running in different threads.
_log_semaphores: dict[asyncio.AbstractEventLoop, asyncio.Semaphore] = {}


def _get_log_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _log_semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(50)
        _log_semaphores[loop] = sem
    return sem


def _schedule_cost_log(entry: PlatformCostEntry) -> None:
    """Schedule a fire-and-forget cost log via DatabaseManagerAsyncClient RPC."""

    async def _safe_log() -> None:
        async with _get_log_semaphore():
            try:
                await platform_cost_db().log_platform_cost(entry)
            except Exception:
                logger.exception(
                    "Failed to log platform cost for user=%s provider=%s block=%s",
                    entry.user_id,
                    entry.provider,
                    entry.block_name,
                )

    task = asyncio.create_task(_safe_log())
    with _pending_log_tasks_lock:
        _pending_log_tasks.add(task)

    def _remove(t: asyncio.Task[None]) -> None:
        with _pending_log_tasks_lock:
            _pending_log_tasks.discard(t)

    task.add_done_callback(_remove)


async def drain_pending_cost_logs(timeout: float = 5.0) -> None:
    """Await the cost log tasks in flight on the running loop, up to *timeout*.

    Call it during graceful shutdown, so pending INSERTs land before the
    process exits. Tasks still running at the timeout are abandoned; their
    failures are logged by ``_safe_log``.
    """
    # asyncio.wait() requires all tasks to belong to the running event loop,
    # and the set is shared by every loop in the process.
    current_loop = asyncio.get_running_loop()
    with _pending_log_tasks_lock:
        pending = [t for t in _pending_log_tasks if t.get_loop() is current_loop]
    if not pending:
        return
    logger.info("Draining %d copilot cost log task(s)", len(pending))
    _, still_pending = await asyncio.wait(pending, timeout=timeout)
    if still_pending:
        logger.warning(
            "%d copilot cost log task(s) did not complete within %.1fs",
            len(still_pending),
            timeout,
        )


# Identifiers used by PlatformCostLog for copilot turns (not tied to a real
# block/credential in the block_cost_config or credentials_store tables).
COPILOT_BLOCK_ID = "copilot"
COPILOT_CREDENTIAL_ID = "copilot_system"


def _copilot_block_name(log_prefix: str) -> str:
    """Extract stable block_name from ``"[SDK][session][T1]"`` -> ``"copilot:SDK"``."""
    match = re.search(r"\[([A-Za-z][A-Za-z0-9_]*)\]", log_prefix)
    if match:
        return f"{COPILOT_BLOCK_ID}:{match.group(1)}"
    tag = log_prefix.strip(" []")
    return f"{COPILOT_BLOCK_ID}:{tag}" if tag else COPILOT_BLOCK_ID


async def persist_and_record_usage(
    *,
    session: ChatSession | None,
    user_id: str | None,
    prompt_tokens: int,
    completion_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
    log_prefix: str = "",
    cost_usd: float | str | None = None,
    model: str | None = None,
    provider: str = "open_router",
    block_name_override: str | None = None,
    extra_metadata: dict | None = None,
    graph_exec_id_override: str | None = None,
    chat_session_id_override: str | None = None,
    credential_id_override: str | None = None,
    skip_daily: bool = False,
    execution_path: str = "sync",
    expert_id: str | None = None,
    org_id: str | None = None,
    charge_plan: bool = True,
) -> int:
    """Persist token usage to session and record generation cost for rate limiting.

    Rate-limit counters are charged in microdollars against the provider's
    reported cost (``cost_usd``), so cache discounts and cross-model pricing
    differences are already reflected. When cost is unknown the turn is
    logged but the rate-limit counter is left alone — the caller logs an
    error at the point the absence is detected.

    Args:
        session: The chat session to append usage to (may be None on error).
        user_id: User ID for rate-limit counters (skipped if None).
        prompt_tokens: Uncached input tokens.
        completion_tokens: Output tokens.
        cache_read_tokens: Tokens served from prompt cache (Anthropic only).
        cache_creation_tokens: Tokens written to prompt cache (Anthropic only).
        log_prefix: Prefix for log messages (e.g. "[SDK]", "[Baseline]").
        cost_usd: Real generation cost for the turn (float from SDK or parsed
            from OpenRouter usage.cost). ``None`` means the provider did not
            report a cost and rate limiting is skipped for this turn.
        model: Model identifier for cost log attribution.
        provider: Cost provider name (e.g. "anthropic", "open_router").
        expert_id: The expert the spend is attributed to on the cost log
            row (``PlatformCostLog.expertId``); ``None`` for the account's own.
        org_id: The organization the cost was spent in, when there is no
            chat session to read it from. Only work with no usage attribution
            of its own reads it (or the session's).
        charge_plan: ``False`` for spend the platform pays for, such as the
            onboarding voice interview: the cost log row is still written,
            and the user's plan windows, credit balance and turn tree are
            left alone.

    Returns:
        The computed total_tokens (prompt + completion; cache excluded).
    """
    prompt_tokens = max(0, prompt_tokens)
    completion_tokens = max(0, completion_tokens)
    cache_read_tokens = max(0, cache_read_tokens)
    cache_creation_tokens = max(0, cache_creation_tokens)

    no_tokens = (
        prompt_tokens <= 0
        and completion_tokens <= 0
        and cache_read_tokens <= 0
        and cache_creation_tokens <= 0
    )
    if no_tokens and cost_usd is None:
        return 0

    # total_tokens = prompt + completion. Cache tokens are tracked
    # separately and excluded from total so both baseline and SDK
    # paths share the same semantics.
    total_tokens = prompt_tokens + completion_tokens

    if session is not None:
        session.usage.append(
            Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_creation_tokens=cache_creation_tokens,
            )
        )

    if cache_read_tokens or cache_creation_tokens:
        logger.info(
            f"{log_prefix} Turn usage: uncached={prompt_tokens}, cache_read={cache_read_tokens},"
            f" cache_create={cache_creation_tokens}, output={completion_tokens},"
            f" total={total_tokens}, cost_usd={cost_usd}"
        )
    else:
        logger.info(
            f"{log_prefix} Turn usage: prompt={prompt_tokens}, completion={completion_tokens},"
            f" total={total_tokens}, cost_usd={cost_usd}"
        )

    cost_float: float | None = None
    if cost_usd is not None:
        try:
            val = float(cost_usd)
        except (ValueError, TypeError):
            logger.error(
                "%s cost_usd is not numeric: %r — rate limit skipped",
                log_prefix,
                cost_usd,
            )
        else:
            if not math.isfinite(val):
                logger.error(
                    "%s cost_usd is non-finite: %r — rate limit skipped",
                    log_prefix,
                    val,
                )
            elif val < 0:
                logger.warning(
                    "%s cost_usd %s is negative — skipping rate-limit + cost log",
                    log_prefix,
                    val,
                )
            else:
                cost_float = val

    cost_microdollars = usd_to_microdollars(cost_float)

    # With no expert named, the chat's own expert is charged.
    if expert_id is None and session is not None:
        expert_id = session.expert_id

    if (
        charge_plan
        and expert_id
        and not _for_a_teams_expert(session)
        and cost_microdollars is not None
        and cost_microdollars > 0
    ):
        # The expert's spend counters track what its work costs, not what the
        # user's plan allows, except a team's expert's: its limits are in the
        # organization's credits, and thinking costs none of those, only its
        # member's usage there. They are fed whether the global limits are
        # on, off (-1) or the install has no credits at all. add_weekly_spend
        # never raises.
        await add_weekly_spend(expert_id, cost_microdollars / MICRODOLLARS_PER_CREDIT)

    if charge_plan and cost_microdollars is not None and cost_microdollars > 0:
        # A turn billed to credits is charged to the credit balance as its cost
        # lands, and spends nothing from the plan's daily and weekly windows.
        if user_id and not await record_credit_billed_cost(user_id, cost_microdollars):
            # record_cost_usage() owns its fail-open handling for Redis/network
            # errors. Don't wrap with a broad except here — unexpected accounting
            # bugs should surface instead of being silently logged as warnings.
            async with _counted_in_org(
                user_id, org_id or (session.organization_id if session else None)
            ):
                await record_cost_usage(
                    user_id=user_id,
                    cost_microdollars=cost_microdollars,
                    skip_daily=skip_daily,
                )
        # Same charge, second ledger: the tree this turn belongs to. A tree is
        # identified by its root turn, not by a user, so this must not sit
        # behind the user_id guard — an anonymous turn still spends its tree's
        # budget.
        envelope = get_current_envelope()
        if envelope is not None:
            await charge_turn(envelope, cost_microdollars)

    # Log to PlatformCostLog for admin cost dashboard.
    # Include entries whose only tokens are cache tokens, which total_tokens
    # leaves out (e.g. a fully-cached response), with or without a cost:
    # tokens the provider billed stay in the ledger even when nobody could
    # price them.
    if user_id and (not no_tokens or cost_float is not None):
        # A dream pass logs under its own id as graph_exec_id; only a chat's
        # usage names the chat.
        chat_session_id = chat_session_id_override or (
            session.session_id if session and graph_exec_id_override is None else None
        )

        if cost_float is not None:
            tracking_type = "cost_usd"
            tracking_amount = cost_float
        else:
            tracking_type = "tokens"
            tracking_amount = total_tokens

        metadata: dict = {
            "tracking_type": tracking_type,
            "tracking_amount": tracking_amount,
            "cache_read_tokens": cache_read_tokens,
            "cache_creation_tokens": cache_creation_tokens,
            "source": "copilot",
            # Default to ``sync`` so every row gets a non-null tag —
            # the admin cost-logs Path column previously rendered
            # "—" for chat rows because nobody set this. Dream and any
            # future batch/flex caller overrides via ``execution_path``
            # arg (which lands in the base) or ``extra_metadata`` (which
            # overrides the base — dream uses this path historically).
            "execution_path": execution_path,
        }
        if extra_metadata:
            # Caller-supplied keys override base keys (dream pass uses this
            # to mark source="dream_pass"); base keys it doesn't touch stay.
            metadata.update(extra_metadata)

        trial_context = get_trial_cost_context(user_id)
        if trial_context is not None:
            metadata["subscription_trial_id"] = trial_context.trial_id
            metadata["usage_generation"] = trial_context.generation
        if credit_billed_turn(user_id) is not None:
            metadata["billing_mode"] = "credits"

        _schedule_cost_log(
            PlatformCostEntry(
                user_id=user_id,
                graph_exec_id=graph_exec_id_override,
                chat_session_id=chat_session_id,
                block_id=COPILOT_BLOCK_ID,
                block_name=(
                    block_name_override
                    if block_name_override is not None
                    else _copilot_block_name(log_prefix)
                ),
                provider=provider,
                credential_id=credential_id_override or COPILOT_CREDENTIAL_ID,
                cost_microdollars=cost_microdollars,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                cache_read_tokens=cache_read_tokens or None,
                cache_creation_tokens=cache_creation_tokens or None,
                model=model,
                tracking_type=tracking_type,
                tracking_amount=tracking_amount,
                metadata=metadata,
                expert_id=expert_id,
            )
        )

    return total_tokens


def _for_a_teams_expert(session: ChatSession | None) -> bool:
    return acting_team_expert() is not None or (
        session is not None and session.metadata.team_expert
    )


@asynccontextmanager
async def _counted_in_org(user_id: str, org_id: str | None) -> AsyncIterator[None]:
    """Usage with no attribution of its own (an MCP tool call, a dry run's
    block) counts in the organization it was spent in: in a team
    organization, the user's own counters there and not their personal trial.
    Work that carries an attribution (a turn, a held call, a background job)
    keeps the one it started under."""
    team = None
    if org_id is not None and get_trial_cost_context(user_id) is None:
        team = await team_cost_context(user_id, org_id)
    if team is None:
        yield
        return
    with restore_cost_context(user_id, team):
        yield
