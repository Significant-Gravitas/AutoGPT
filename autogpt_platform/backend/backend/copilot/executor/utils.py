"""RabbitMQ topology for the CoPilot executor.

- 'copilot_execution' (DIRECT) for chat generation tasks, one shared queue so
  the fleet shares the work.
- 'copilot_cancel' (FANOUT) for cancellation requests, one queue per pod so
  every pod sees every cancel and the one holding the session acts on it.
"""

import logging
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from backend.copilot.active_turns import (
    ConcurrentTurnLimitError,
    SessionNotIdle,
    TurnSlot,
    acquire_turn_slot,
    get_delegated_turn_limit,
    get_inflight_turn_limit,
    inflight_turn_limit_message,
)
from backend.copilot.ai_spans import current_span_id
from backend.copilot.config import CopilotLlmAuthProvider, CopilotLLMModel
from backend.copilot.context import get_current_envelope
from backend.copilot.credential_selection import CredentialPins
from backend.copilot.llm_attribution import turn_trace_id
from backend.copilot.org_cost_context import capture_org_cost_context
from backend.copilot.permissions import CopilotPermissions
from backend.copilot.tree import (
    SpawnRequest,
    TreeRefusal,
    TurnEnvelope,
    admit_turn,
    derive_child_envelope,
    narrowed_by,
    readmit_turn,
    release_turn,
    root_envelope,
)
from backend.copilot.trial_cost_context import TrialCostContext
from backend.data.db_accessors import chat_db
from backend.data.rabbitmq import Exchange, ExchangeType, Queue, RabbitMQConfig
from backend.data.tenancy import live_resource_access_barrier
from backend.util import tracing
from backend.util.exceptions import NotAuthorizedError
from backend.util.logging import TruncatedLogger, is_structured_logging_enabled
from backend.util.settings import Config

if TYPE_CHECKING:
    from pika.adapters.blocking_connection import BlockingChannel

logger = logging.getLogger(__name__)


# ============ Logging Helper ============ #


class CoPilotLogMetadata(TruncatedLogger):
    """Structured logging helper for CoPilot executor.

    In cloud environments (structured logging enabled), uses a simple prefix
    and passes metadata via json_fields. In local environments, uses a detailed
    prefix with all metadata key-value pairs for easier debugging.

    Args:
        logger: The underlying logger instance
        max_length: Maximum log message length before truncation
        **kwargs: Metadata key-value pairs (e.g., session_id="xyz", turn_id="abc")
            These are added to json_fields in cloud mode, or to the prefix in local mode.
    """

    def __init__(
        self,
        logger: logging.Logger,
        max_length: int = 1000,
        **kwargs: str | None,
    ):
        # Filter out None values
        metadata = {k: v for k, v in kwargs.items() if v is not None}
        metadata["component"] = "CoPilotExecutor"

        if is_structured_logging_enabled():
            prefix = "[CoPilotExecutor]"
        else:
            # Build prefix from metadata key-value pairs
            meta_parts = "|".join(
                f"{k}:{v}" for k, v in metadata.items() if k != "component"
            )
            prefix = (
                f"[CoPilotExecutor|{meta_parts}]" if meta_parts else "[CoPilotExecutor]"
            )

        super().__init__(
            logger,
            max_length=max_length,
            prefix=prefix,
            metadata=metadata,
        )


# ============ Exchange and Queue Configuration ============ #

COPILOT_EXECUTION_EXCHANGE = Exchange(
    name="copilot_execution",
    type=ExchangeType.DIRECT,
    durable=True,
    auto_delete=False,
)
# ``_v2`` suffix marks the classic→quorum rollover; old-image consumers
# drain the unsuffixed queue. Orphans cleaned up in a follow-up PR.
COPILOT_EXECUTION_QUEUE_NAME = "copilot_execution_queue_v2"
COPILOT_EXECUTION_ROUTING_KEY = "copilot.run"

COPILOT_CANCEL_EXCHANGE = Exchange(
    name="copilot_cancel",
    type=ExchangeType.FANOUT,
    durable=True,
    auto_delete=False,
)
# Pre-2026-09 topology: one durable queue bound to the fanout and consumed by
# every pod, so RabbitMQ round-robined each cancel to a single arbitrary pod.
# Old-image pods keep draining it through a rollout; the reaper below deletes it
# once none is left, so no operator step is needed on any install.
LEGACY_COPILOT_CANCEL_QUEUE_NAME = "copilot_cancel_queue_v2"
COPILOT_CANCEL_QUEUE_PREFIX = "copilot_cancel.pod"

# Only waits for the last old-image pod to drain, which is a rollout-scale
# event; costs one passive declare per pod per interval.
LEGACY_CANCEL_QUEUE_REAP_INTERVAL_SECONDS = 5 * 60


def get_session_lock_key(session_id: str) -> str:
    """Redis key for the per-session cluster lock held by the executing pod."""
    return f"copilot:session:{session_id}:lock"


# Outlasts any wait on it: a Stop's hold ends within seconds.
SESSION_RELEASED_TTL_SECONDS = 60


def get_session_released_key(session_id: str) -> str:
    """Redis key naming the last turn an executor let go of for this chat. The
    lock key is no such signal: completing a turn deletes it while the pod
    still holds the chat, and a later turn sent to that pod is dropped."""
    return f"copilot:session:{session_id}:released"


# CoPilot operations can include extended thinking and agent generation
# which may take several hours to complete. Matches the pod's
# terminationGracePeriodSeconds in the helm chart so a rolling deploy can let
# the longest legitimate turn finish. Also bounds the stale-session auto-
# complete watchdog in stream_registry (consumer_timeout + 5min buffer).
COPILOT_CONSUMER_TIMEOUT_SECONDS = 6 * 60 * 60  # 6 hours

# Graceful shutdown timeout - must match COPILOT_CONSUMER_TIMEOUT_SECONDS so
# cleanup can let the longest legitimate turn complete before the pod is
# SIGKILL'd by kubelet.
GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = COPILOT_CONSUMER_TIMEOUT_SECONDS


def create_copilot_queue_config() -> RabbitMQConfig:
    """Declare both exchanges and the shared run queue.

    The cancel queue is deliberately absent; see the comment below.
    """
    run_queue = Queue(
        name=COPILOT_EXECUTION_QUEUE_NAME,
        exchange=COPILOT_EXECUTION_EXCHANGE,
        routing_key=COPILOT_EXECUTION_ROUTING_KEY,
        durable=True,
        auto_delete=False,
        arguments={
            # Quorum (not classic mirrored) for leader election + stronger
            # replication across RabbitMQ 4.x cluster nodes.
            "x-queue-type": "quorum",
            # Consumer timeout matches the pod graceful-shutdown window so a
            # rolling deploy never forces redelivery of a turn that the pod
            # is still legitimately finishing.
            #
            # Deploy note: RabbitMQ (verified on 4.1.4) does NOT strictly
            # compare ``x-consumer-timeout`` on queue redeclaration, so this
            # value can change between deploys without triggering
            # PRECONDITION_FAILED. To update the *effective* timeout on an
            # already-running queue before the new code deploys (so pods
            # mid-shutdown don't have their consumer cancelled at the old
            # limit), apply a policy:
            #
            #     rabbitmqctl set_policy copilot-consumer-timeout \
            #       "^copilot_execution_queue_v2$" \
            #       '{"consumer-timeout": 21600000}' \
            #       --apply-to queues
            #
            # The policy takes effect immediately. Once the policy is set
            # to match the code's value the policy is redundant for new
            # pods and can be removed after a stable deploy if desired —
            # but it's harmless to leave in place.
            "x-consumer-timeout": COPILOT_CONSUMER_TIMEOUT_SECONDS * 1000,
        },
    )
    # No cancel queue here: it is per-pod, exclusive to the consuming
    # connection, and declared by the consumer itself in
    # ``declare_pod_cancel_queue``. Declaring it in the shared config would
    # bind one queue for the whole fleet again, and every other holder of this
    # config (the API, which only publishes) would own a queue nobody drains.
    return RabbitMQConfig(
        vhost=Config().rabbitmq_vhost,
        exchanges=[COPILOT_EXECUTION_EXCHANGE, COPILOT_CANCEL_EXCHANGE],
        queues=[run_queue],
    )


def declare_pod_cancel_queue(channel: "BlockingChannel", executor_id: str) -> str:
    """Give this pod its own queue on the cancel fanout and return its name.

    A fanout reaches every pod only when every pod owns a queue: consumers on
    one shared queue get round-robined, so a cancel lands on one arbitrary pod
    and the pod actually running that session never hears it. Exclusive and
    auto-delete, so the queue dies with the connection that declared it.
    """
    queue_name = f"{COPILOT_CANCEL_QUEUE_PREFIX}.{executor_id}.{uuid4().hex[:8]}"
    channel.queue_declare(
        queue=queue_name, durable=False, exclusive=True, auto_delete=True
    )
    channel.queue_bind(
        queue=queue_name, exchange=COPILOT_CANCEL_EXCHANGE.name, routing_key=""
    )
    return queue_name


def start_legacy_cancel_queue_reaper(channel: "BlockingChannel") -> None:
    """Delete the retired fleet-wide cancel queue once no pod is draining it.

    Runs now and every few minutes after, on the consumer's own connection:
    a pika ``BlockingConnection`` is not thread-safe, and ``call_later`` fires
    from inside ``start_consuming``. An old-image pod that reconnects declares
    that queue again, so the pass repeats for as long as this consumer lives.
    """
    reap_legacy_cancel_queue(channel)
    try:
        channel.connection.call_later(
            LEGACY_CANCEL_QUEUE_REAP_INTERVAL_SECONDS,
            lambda: start_legacy_cancel_queue_reaper(channel),
        )
    except Exception as e:
        logger.debug(f"Legacy cancel queue reaper not re-armed: {e}")


def reap_legacy_cancel_queue(channel: "BlockingChannel") -> bool:
    """Delete the legacy cancel queue if it exists and nothing consumes it.

    The consumer count is the rollout gate: while an old-image pod still drains
    that queue, deleting it would take its cancels away. Runs on a scratch
    channel because a 404 from the passive declare closes the channel it
    arrives on, and the caller's is carrying the consumer.
    """
    try:
        scratch = channel.connection.channel()
    except Exception:
        logger.warning("Could not open a channel to reap the legacy cancel queue")
        return False
    try:
        queue = scratch.queue_declare(
            queue=LEGACY_COPILOT_CANCEL_QUEUE_NAME, passive=True
        ).method
        if queue.consumer_count:
            return False
        # Check-then-act, because RabbitMQ refuses `if_unused` on a quorum queue:
        # a pod that re-consumes in the gap re-declares it when it reconnects.
        scratch.queue_delete(queue=LEGACY_COPILOT_CANCEL_QUEUE_NAME)
        logger.info(f"Deleted retired queue {LEGACY_COPILOT_CANCEL_QUEUE_NAME}")
        return True
    except Exception as e:
        logger.debug(f"{LEGACY_COPILOT_CANCEL_QUEUE_NAME} not reaped: {e}")
        return False
    finally:
        if scratch.is_open:
            scratch.close()


# ============ Message Models ============ #


class ScheduledTurnOrigin(BaseModel):
    """The schedule that fired a turn. Its presence on an entry is what lets
    the executor alert when the turn fails, since nobody is watching it."""

    schedule_id: str | None = None
    routine_id: str | None = None
    cron: str | None = None
    # A scheduled chat its owner set up, or a chat's own turn resumed or
    # sent at its budget reset. Both alert; only a scheduled chat has a
    # failure streak to count toward.
    purpose: Literal["followup", "resume", "send"] = "followup"


class CoPilotExecutionEntry(BaseModel):
    """Task payload for CoPilot AI generation.

    This model represents a chat generation task to be processed by the executor.
    """

    session_id: str
    """Chat session ID (also used for dedup/locking)"""

    turn_id: str = ""
    """Per-turn UUID for Redis stream isolation"""

    user_id: str | None
    """User ID (may be None for anonymous users)"""

    message: str
    """User's message to process"""

    is_user_message: bool = True
    """Whether the message is from the user (vs system/assistant)"""

    context: dict[str, str] | None = None
    """Optional context for the message (e.g., {url: str, content: str})"""

    file_ids: list[str] | None = None
    """Workspace file IDs attached to the user's message"""

    message_metadata: dict[str, Any] | None = None
    """Persisted on the user message row (e.g. ``from_session_id`` /
    ``from_expert_id`` provenance for a delegated or handed-off task) so the
    thread can render where the message came from."""

    organization_id: str | None = None
    """Active organization for tenant-scoped execution"""

    team_id: str | None = None
    """Active workspace for tenant-scoped execution"""

    model: CopilotLLMModel | None = None
    """Per-request model tier: 'standard' or 'advanced'. None = server default."""

    llm_auth_provider: CopilotLlmAuthProvider = "platform"
    """Session-selected model authentication and execution route."""

    llm_credential_id: str | None = None
    """Opaque user-owned credential identifier for a Codex route."""

    permissions: CopilotPermissions | None = None
    """Capability filter inherited from a parent run (e.g. ``run_sub_session``
    forwards its parent's permissions so the sub can't escalate). ``None``
    means the worker applies no filter."""

    envelope: TurnEnvelope | None = None
    """The turn's tree envelope (depth, tool ceiling, taint, deadline), derived
    at dispatch from the spawning turn's. ``None`` only for entries queued
    before the field existed."""

    unattended: bool = False
    """The scheduler fired this turn, so nobody is watching it even if its chat
    is the user's own. Tools then never hand a question back to the user
    (SECRT-2804); see ``set_turn_unattended``."""

    impersonated: bool = False
    """An admin impersonating the user sent the message that started this
    turn. Marks the turn's LLM analytics rather than dropping them; see
    ``llm_attribution.set_turn_impersonated``."""

    credential_pins: CredentialPins = Field(default_factory=dict)
    """``{provider: pin}``: the accounts the schedule that fired this turn was
    set up to run on. They win over the chat's own picks, and a pinned account
    that is gone fails the step rather than falling back to another one; see
    ``set_turn_credential_pins``. Empty for every other turn."""

    request_arrival_at: float = 0.0
    """Unix-epoch seconds (server clock) when the originating HTTP
    ``/stream`` request arrived.  The executor's turn-start drain uses
    this to decide whether each pending message was typed BEFORE or AFTER
    the turn's ``current`` message, and orders the combined user bubble
    chronologically.  Defaults to ``0.0`` for backward compatibility with
    queue messages written before this field existed (they sort as "all
    pending before current" — the pre-fix behaviour)."""

    cost_context: TrialCostContext | None = None

    scheduled: ScheduledTurnOrigin | None = None
    """Set when the scheduler fired this turn. ``None`` for every other
    caller, and for entries queued before the field existed."""

    tool_name: str | None = None
    """What started the turn, as registered with the stream registry
    (``"autopilot_block"`` for the AutoPilot block, whose turns may run on the
    credit balance once the plan's allowance is used up). ``None`` for entries
    queued before the field existed."""
    trace_headers: dict[str, str] = Field(default_factory=dict)
    """``sentry-trace``/``baggage`` of the transaction that dispatched the turn,
    which the turn's own transaction continues. Empty when the dispatcher was
    not traced or is not the turn's cause, e.g. a promotion from the queue."""

    enqueued_at: float = 0.0
    """Unix-epoch seconds when the turn was published, for its queue wait."""


class CancelCoPilotEvent(BaseModel):
    """Event to cancel a CoPilot operation."""

    session_id: str
    """Session ID to cancel"""
    turn_id: str | None = None
    """Only this turn; a stop that names none takes whichever the session runs."""


# ============ Queue Publishing Helpers ============ #


class TurnPublishUnconfirmed(Exception):
    """Publishing a turn raised, so the broker may hold it or not.

    A publish can fail after the broker took the message (a lost confirm),
    so unlike any failure before it, this one does not prove the turn was
    never sent. A caller deciding whether to send a task again must treat it
    as possibly running. The original error is the ``__cause__``.
    """


async def enqueue_copilot_turn(
    session_id: str,
    user_id: str | None,
    message: str,
    turn_id: str,
    is_user_message: bool = True,
    context: dict[str, str] | None = None,
    file_ids: list[str] | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    model: CopilotLLMModel | None = None,
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
    llm_credential_id: str | None = None,
    permissions: CopilotPermissions | None = None,
    request_arrival_at: float = 0.0,
    message_metadata: dict[str, Any] | None = None,
    *,
    envelope: TurnEnvelope,
    unattended: bool = False,
    impersonated: bool = False,
    credential_pins: CredentialPins | None = None,
    scheduled: ScheduledTurnOrigin | None = None,
    tool_name: str | None = None,
    trace_headers: Mapping[str, str] | None = None,
) -> None:
    """Enqueue a CoPilot task for processing by the executor service.

    ``envelope`` is required and keyword-only on purpose. Every turn belongs to
    a tree, and a turn that arrives without one is unenforced end to end: the
    ``BaseTool.execute`` check no-ops and its first spawn is minted as a fresh
    root. Making the parameter mandatory means a new entry point has to decide
    which tree its turn belongs to rather than silently opting out.
    ``CoPilotExecutionEntry.envelope`` stays optional so a message enqueued by
    an older worker still decodes.

    The turn continues the Sentry trace in ``trace_headers``, by default that
    of the transaction this is called in.

    Args:
        session_id: Chat session ID (also used for dedup/locking)
        user_id: User ID (may be None for anonymous users)
        message: User's message to process
        turn_id: Per-turn UUID for Redis stream isolation
        is_user_message: Whether the message is from the user (vs system/assistant)
        context: Optional context for the message (e.g., {url: str, content: str})
        file_ids: Optional workspace file IDs attached to the user's message
        model: Per-request model tier ('standard' or 'advanced'). None = server default.
        permissions: Capability filter inherited from a parent run (sub-Otto).
            None = no filter.
    """
    from backend.util.clients import get_async_copilot_queue

    entry = CoPilotExecutionEntry(
        session_id=session_id,
        turn_id=turn_id,
        user_id=user_id,
        message=message,
        is_user_message=is_user_message,
        context=context,
        file_ids=file_ids,
        organization_id=organization_id,
        team_id=team_id,
        model=model,
        llm_auth_provider=llm_auth_provider,
        llm_credential_id=llm_credential_id,
        permissions=permissions,
        request_arrival_at=request_arrival_at,
        message_metadata=message_metadata,
        envelope=envelope,
        unattended=unattended,
        impersonated=impersonated,
        credential_pins=credential_pins or {},
        scheduled=scheduled,
        trace_headers=(
            dict(trace_headers)
            if trace_headers is not None
            else tracing.trace_propagation_headers()
        ),
        enqueued_at=time.time(),
        cost_context=await capture_org_cost_context(user_id, organization_id),
        tool_name=tool_name,
    )

    queue_client = await get_async_copilot_queue()
    try:
        await queue_client.publish_message(
            routing_key=COPILOT_EXECUTION_ROUTING_KEY,
            message=entry.model_dump_json(),
            exchange=COPILOT_EXECUTION_EXCHANGE,
        )
    except Exception as e:
        raise TurnPublishUnconfirmed(
            f"The turn's publish raised; it may or may not be queued: {e}"
        ) from e


async def schedule_turn(
    *,
    session_id: str,
    user_id: str | None,
    turn_id: str,
    message: str,
    tool_call_id: str = "chat_stream",
    tool_name: str = "chat",
    is_user_message: bool = True,
    context: dict[str, str] | None = None,
    file_ids: list[str] | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    model: CopilotLLMModel | None = None,
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
    llm_credential_id: str | None = None,
    permissions: CopilotPermissions | None = None,
    request_arrival_at: float = 0.0,
    spawn: SpawnRequest | None = None,
    message_metadata: dict[str, Any] | None = None,
    unattended: bool = False,
    credential_pins: CredentialPins | None = None,
    scheduled: ScheduledTurnOrigin | None = None,
    delegated: bool = False,
    impersonated: bool = False,
) -> None:
    """End-to-end "start a copilot turn": reserve a per-user concurrency
    slot, register the session in the stream registry, then publish the
    work to the executor queue.

    Convenience wrapper for callers that don't need to interleave any
    work between slot acquisition and dispatch (no message persistence,
    no duplicate-detection, etc.). Used by ``run_sub_session`` and
    ``AutoPilotBlock`` via ``session_waiter.run_copilot_turn_via_queue``.

    The HTTP chat route uses :func:`acquire_turn_slot` + :func:`dispatch_turn`
    directly because it must save the user message *inside* the slot
    context (so a 429 cannot leave a ghost message in chat history) and
    skip dispatch entirely when the message is a duplicate.

    Atomicity guarantees:

    * If another turn already owns the session, :class:`SessionNotIdle`
      is raised without changing its durable turn ID or Redis stream.
    * If the user is at the configured concurrent-turn cap,
      :class:`ConcurrentTurnLimitError` is raised before any side-effects
      (no stream registry write, no queue publish). Caller maps to HTTP 429.
    * If ``create_session`` or ``publish_message`` raises, the slot is
      auto-released by the :func:`acquire_turn_slot` context manager —
      a RabbitMQ blip cannot leak a slot until the stale-cutoff sweep.
    * On success the slot is *kept*: ownership transfers to
      ``mark_session_completed``, which releases it when the turn ends.

    Capacity is the *inflight* cap (default 15) rather than the running
    cap (default 5): non-HTTP callers (``AutoPilotBlock``, scheduled
    turns) have no FIFO queue fallback, so applying the soft running cap
    here would regress concurrency below the prior SECRT-2335 hotfix
    behaviour. A ``delegated`` turn (one another session started) is
    admitted only below the running cap minus one instead, so it never
    takes the slot the user's own next message needs.

    The user's queued turns from the chat HTTP route DO count against
    the inflight cap — pre-check ``running + queued`` here so a user
    with 5 running + 10 queued can't slip a 16th task through this
    path; ``acquire_turn_slot`` only sees the running pool.
    """
    from backend.copilot.turn_queue import count_inflight_turns

    if user_id:
        inflight_cap = get_inflight_turn_limit()
        inflight = await count_inflight_turns(user_id)
        if inflight >= inflight_cap:
            raise ConcurrentTurnLimitError(
                inflight_turn_limit_message(inflight_cap),
                cap=inflight_cap,
                used=inflight,
            )

    capacity = get_delegated_turn_limit() if delegated else get_inflight_turn_limit()
    async with acquire_turn_slot(user_id, session_id, capacity=capacity) as slot:
        if user_id and not slot.admitted:
            raise SessionNotIdle(session_id)
        await dispatch_turn(
            slot,
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            message=message,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            is_user_message=is_user_message,
            context=context,
            file_ids=file_ids,
            organization_id=organization_id,
            team_id=team_id,
            model=model,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
            permissions=permissions,
            request_arrival_at=request_arrival_at,
            spawn=spawn,
            message_metadata=message_metadata,
            unattended=unattended,
            credential_pins=credential_pins,
            scheduled=scheduled,
            impersonated=impersonated,
        )


async def schedule_turn_if_live(
    *,
    session_id: str,
    user_id: str,
    turn_id: str,
    message: str,
    tool_call_id: str,
    tool_name: str,
    is_user_message: bool,
    organization_id: str | None,
    team_id: str | None,
    llm_auth_provider: CopilotLlmAuthProvider,
    llm_credential_id: str | None,
    unattended: bool = False,
    credential_pins: CredentialPins | None = None,
    permissions: CopilotPermissions | None = None,
    scheduled: ScheduledTurnOrigin | None = None,
) -> bool:
    async with live_resource_access_barrier(
        user_id, organization_id, team_id, "execute"
    ) as allowed:
        if not allowed:
            return False
        await schedule_turn(
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            message=message,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            is_user_message=is_user_message,
            organization_id=organization_id,
            team_id=team_id,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
            unattended=unattended,
            credential_pins=credential_pins,
            permissions=permissions,
            scheduled=scheduled,
        )
        return True


async def dispatch_turn(
    slot: TurnSlot,
    *,
    session_id: str,
    user_id: str | None,
    turn_id: str,
    message: str,
    tool_call_id: str = "chat_stream",
    tool_name: str = "chat",
    is_user_message: bool = True,
    context: dict[str, str] | None = None,
    file_ids: list[str] | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    model: CopilotLLMModel | None = None,
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
    llm_credential_id: str | None = None,
    permissions: CopilotPermissions | None = None,
    request_arrival_at: float = 0.0,
    spawn: SpawnRequest | None = None,
    message_metadata: dict[str, Any] | None = None,
    unattended: bool = False,
    credential_pins: CredentialPins | None = None,
    scheduled: ScheduledTurnOrigin | None = None,
    root: bool = False,
    envelope: TurnEnvelope | None = None,
    impersonated: bool = False,
) -> None:
    """Within an already-held turn slot, register the session in the
    stream registry, publish the work to the executor queue, and
    transfer slot ownership to ``mark_session_completed``.

    This is the one chokepoint every turn passes — HTTP chat, scheduler,
    ``AutoPilotBlock``, and the three spawn tools — so it is where the
    turn's tree envelope is derived and admitted. A spawned turn that the
    tree refuses raises :class:`TreeRefusal` before any side effect.

    Caller is responsible for acquiring ``slot`` via
    :func:`acquire_turn_slot`. This function is the post-acquire dispatch
    glue — extracted so the HTTP chat route (which needs to save the
    user message between acquire and dispatch) can share the same
    create-session + enqueue + keep sequence as :func:`schedule_turn`'s
    callers without inlining it.

    Failure semantics: if ``create_session`` or the queue publish raises,
    ``slot.keep()`` is never reached, so the context manager that owns
    ``slot`` releases it on exit — no leak.

    ``root`` mints a root whatever turn's context the caller runs in: the
    queue's slot-free hook runs inside the turn that just ended. An
    ``envelope`` was admitted before (an approval wake carries the one its
    call was held under): it is re-checked instead, narrowed by today's
    ``permissions``, and its node is not released if dispatch fails.

    The same rule decides the turn's Sentry trace: it continues the caller's
    only when it derives its envelope from the caller's context, because a
    root or a re-admitted turn was caused by something other than the code
    dispatching it.
    """
    # Local import: stream_registry imports executor.utils (the
    # COPILOT_CONSUMER_TIMEOUT_SECONDS constant) → top-level circular.
    from backend.copilot import stream_registry

    if user_id and not slot.admitted:
        raise SessionNotIdle(session_id)
    admitted_here = envelope is None
    trace_headers = None if admitted_here and not root else {}
    if envelope is None:
        envelope = await _admitted_turn_envelope(
            turn_id,
            session_id,
            user_id,
            permissions,
            spawn,
            root=root,
            org_id=organization_id,
        )
    else:
        await readmit_turn(envelope, user_id=user_id, org_id=organization_id)
        envelope = narrowed_by(envelope, permissions)

    # Everything after the admit above runs inside the try: the tree's node
    # counter is already incremented, so an exception from ``create_session``
    # (a Redis blip) would otherwise leak a node for the key's whole TTL, and
    # a handful of those exhaust a tree that never ran anything.
    #
    # Once ``create_session`` has written Redis meta, EVERY exit path
    # from this point on must either (a) commit the turn (``slot.keep()``
    # + RabbitMQ message enqueued) or (b) tear the Redis meta down — or
    # a future read will see ``status='running'`` with no consumer.
    # ``finally`` catches CancelledError as well (which ``except
    # Exception`` would miss); the ``committed`` flag distinguishes the
    # happy path from any failure / cancellation.
    committed = False
    registration_started = False
    try:
        # Inside the try on purpose: the admit above already incremented the
        # tree's node count, so anything that can raise between there and the
        # finally must be covered by ``release_turn``.
        permissions = _narrow_permissions(permissions, envelope)
        # The chat's turn record and stream are its slot holder's, which is the
        # creator even when someone else in a multiplayer chat sent this turn.
        slot_user_id = slot.user_id or user_id
        if slot_user_id and not await chat_db().record_chat_session_turn(
            session_id, slot_user_id, turn_id
        ):
            # Stop already released this slot; rollback must not release its successor.
            slot.keep()
            raise RuntimeError("The turn is no longer running.")
        registration_started = True
        await stream_registry.create_session(
            session_id=session_id,
            user_id=slot_user_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            turn_id=turn_id,
            actor_user_id=user_id if user_id != slot_user_id else None,
        )
        await enqueue_copilot_turn(
            session_id=session_id,
            user_id=user_id,
            message=message,
            turn_id=turn_id,
            is_user_message=is_user_message,
            context=context,
            file_ids=file_ids,
            organization_id=organization_id,
            team_id=team_id,
            model=model,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
            permissions=permissions,
            request_arrival_at=request_arrival_at,
            message_metadata=message_metadata,
            envelope=envelope,
            unattended=unattended,
            impersonated=impersonated,
            credential_pins=credential_pins,
            scheduled=scheduled,
            tool_name=tool_name,
            trace_headers=trace_headers,
        )
        slot.keep()
        committed = True
    finally:
        if not committed:
            if admitted_here:
                try:
                    await release_turn(envelope)
                except BaseException:
                    # Same rule as the meta cleanup below: never mask the
                    # original error, and never skip the rest of the cleanup.
                    logger.exception(
                        f"dispatch_turn: tree release failed for session={session_id}"
                    )
            try:
                if registration_started:
                    await stream_registry.delete_session_meta(
                        session_id, turn_id=turn_id
                    )
            except BaseException:
                # Already in a failure path — log + swallow so the
                # original exception/cancellation isn't masked.
                logger.exception(
                    "dispatch_turn: redis meta cleanup failed for session=%s",
                    session_id,
                )


async def queue_spawned_turn(
    *,
    session_id: str,
    user_id: str,
    message: str,
    tool_call_id: str,
    tool_name: str,
    organization_id: str | None,
    team_id: str | None,
    llm_auth_provider: CopilotLlmAuthProvider,
    llm_credential_id: str | None,
    permissions: CopilotPermissions | None,
    spawn: SpawnRequest | None,
    message_metadata: dict[str, Any] | None,
    impersonated: bool = False,
) -> None:
    """Queue a turn another session started, to begin when a slot frees.

    Its envelope is derived and admitted now, inside the spawning turn it comes
    from; promotion re-checks it rather than deriving it from whichever turn
    frees the slot. Raises :class:`ConcurrentTurnLimitError` at the inflight
    cap, :class:`TreeRefusal` when the tree refuses it and
    :class:`SessionNotIdle` when the session already has a turn.
    """
    from backend.copilot.turn_queue import count_inflight_turns, enqueue_turn

    inflight_cap = get_inflight_turn_limit()
    inflight = await count_inflight_turns(user_id)
    if inflight >= inflight_cap:
        raise ConcurrentTurnLimitError(
            inflight_turn_limit_message(inflight_cap), cap=inflight_cap, used=inflight
        )
    envelope = await _admitted_turn_envelope(
        str(uuid4()), session_id, user_id, permissions, spawn
    )
    try:
        await enqueue_turn(
            user_id=user_id,
            session_id=session_id,
            message=message,
            message_metadata=message_metadata,
            organization_id=organization_id,
            team_id=team_id,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
            permissions=(
                permissions.model_dump(exclude_none=True) if permissions else None
            ),
            envelope=envelope,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            only_if_idle=True,
            impersonated=impersonated,
        )
    except BaseException:
        await release_turn(envelope)
        raise


async def _admitted_turn_envelope(
    turn_id: str,
    session_id: str,
    user_id: str | None,
    permissions: CopilotPermissions | None,
    spawn: SpawnRequest | None,
    *,
    root: bool = False,
    org_id: str | None = None,
) -> TurnEnvelope:
    """Derive this turn's envelope from the running turn's (a child) or mint
    a root, then admit it against the tree ledger, whose ceiling is the tier
    the user works under in *org_id*.

    The spawner's envelope comes from the executor contextvar, so a caller
    outside any turn — the HTTP route, the scheduler, a graph block — is a
    root by construction rather than by declaration.
    """
    spawner = None if root else get_current_envelope()
    if spawn is not None and spawner is None:
        # A caller that passed a SpawnRequest is by construction a spawn tool
        # running inside a turn, so a missing spawner envelope means the
        # context was lost — a pre-deploy queue entry, or a refactor that
        # dropped it. Minting a root there would hand the child FULL
        # authority, which is the opposite of what the caller asked for, so
        # refuse instead. This also makes the stream_heartbeat task boundary
        # belt-and-braces rather than load-bearing.
        raise TreeRefusal(
            "This task's context was lost, so its limits cannot be carried "
            "over. Start it again from the top."
        )
    if spawner is None:
        envelope = root_envelope(turn_id, session_id=session_id)
    else:
        # Same rule as the Sentry trace: a child derived from the caller's
        # context joins the caller's PostHog trace, under its running tool.
        envelope = derive_child_envelope(
            spawner, spawn or SpawnRequest(), spawner_permissions=permissions
        ).model_copy(
            update={
                "ai_trace_id": turn_trace_id(),
                "ai_parent_span_id": current_span_id(),
            }
        )
    await admit_turn(envelope, user_id=user_id, org_id=org_id)
    return envelope


def _narrow_permissions(
    permissions: CopilotPermissions | None, envelope: TurnEnvelope
) -> CopilotPermissions | None:
    """The envelope's tool set as the turn's whitelist, keeping any block and
    provider filter the caller passed. Hides the tools from the model; the refusal
    itself lives in ``BaseTool.execute``."""
    narrowed = envelope.as_permissions()
    if narrowed is None:
        return permissions
    if permissions is None:
        return narrowed
    providers, providers_exclude = permissions.flattened_providers()
    # The caller's ``_parent`` is dropped on purpose: the envelope bounds the
    # tools, and the block and provider ceilings are written out below.
    #
    # ``tools_exclude`` is carried, never hardcoded: an empty envelope encodes
    # deny-all as a blacklist of every tool, and forcing ``False`` here would
    # reread that as a whitelist of every tool — the exact inversion the
    # encoding exists to prevent.
    return CopilotPermissions(
        tools=narrowed.tools,
        tools_exclude=narrowed.tools_exclude,
        blocks=permissions.blocks,
        blocks_exclude=permissions.blocks_exclude,
        block_ceilings=permissions.block_ceilings,
        # The effective ceiling, parents included: this instance crosses the
        # queue, where ``_parent`` does not.
        providers=providers,
        providers_exclude=providers_exclude,
    )


async def schedule_chat_turn(
    *,
    session_id: str,
    user_id: str,
    message: str,
    message_id: str | None = None,
    message_metadata: dict[str, Any] | None = None,
    message_already_persisted: bool = False,
    require_fresh_slot: bool = False,
    dedupe_content: bool = True,
    is_user_message: bool = True,
    expert_id: str | None = None,
    session_origin: str | None = None,
    session_source_platform: str | None = None,
    session_surface: str | None = None,
    context: dict[str, str] | None = None,
    voice: bool = False,
    file_ids: list[str] | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    model: CopilotLLMModel | None = None,
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
    llm_credential_id: str | None = None,
    permissions: CopilotPermissions | None = None,
    request_arrival_at: float = 0.0,
    impersonated: bool = False,
    slot_user_id: str | None = None,
) -> str | None:
    """``slot_user_id`` is the chat's creator when someone else in a
    multiplayer chat sends: the chat's running slot is theirs, while the
    turn runs as ``user_id``."""
    async with live_resource_access_barrier(
        user_id, organization_id, team_id, "execute"
    ) as allowed:
        if not allowed:
            raise NotAuthorizedError("Resource scope is inactive")
        return await _schedule_chat_turn_locked(
            session_id=session_id,
            user_id=user_id,
            slot_user_id=slot_user_id,
            message=message,
            message_id=message_id,
            message_metadata=message_metadata,
            message_already_persisted=message_already_persisted,
            require_fresh_slot=require_fresh_slot,
            dedupe_content=dedupe_content,
            is_user_message=is_user_message,
            expert_id=expert_id,
            session_origin=session_origin,
            session_source_platform=session_source_platform,
            session_surface=session_surface,
            context=context,
            voice=voice,
            file_ids=file_ids,
            organization_id=organization_id,
            team_id=team_id,
            model=model,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
            permissions=permissions,
            request_arrival_at=request_arrival_at,
            impersonated=impersonated,
        )


async def _schedule_chat_turn_locked(
    *,
    session_id: str,
    user_id: str,
    slot_user_id: str | None = None,
    message: str,
    message_id: str | None = None,
    message_metadata: dict[str, Any] | None = None,
    message_already_persisted: bool = False,
    require_fresh_slot: bool = False,
    dedupe_content: bool = True,
    is_user_message: bool = True,
    expert_id: str | None = None,
    session_origin: str | None = None,
    session_source_platform: str | None = None,
    session_surface: str | None = None,
    context: dict[str, str] | None = None,
    voice: bool = False,
    file_ids: list[str] | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    model: CopilotLLMModel | None = None,
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
    llm_credential_id: str | None = None,
    permissions: CopilotPermissions | None = None,
    request_arrival_at: float = 0.0,
    impersonated: bool = False,
) -> str | None:
    """HTTP-chat-flavoured :func:`schedule_turn`: acquires the user's
    concurrency slot, persists the user message *inside* the slot, then
    dispatches the turn — atomically, in that order.

    Returns the new ``turn_id`` on a fresh dispatch, or ``None`` if the
    inbound message was a duplicate of one already saved (caller should
    subscribe to the existing in-flight turn's stream instead of opening
    a new one). ``message_already_persisted`` re-dispatches an orphaned
    kickoff row only when this caller atomically admits the idle session.
    ``require_fresh_slot`` applies the same rule to a new message: when
    another turn already holds the session, return ``None`` before anything
    is saved. ``dedupe_content`` is passed to :func:`append_and_save_message`.
    A new HTTP send that loses the slot raises :class:`SessionNotIdle` before
    persistence, allowing the caller to refuse it without accepting its client ID.

    Raises :class:`backend.copilot.active_turns.ConcurrentTurnLimitError`
    when the user is at the configured cap. Caller maps that to HTTP 429.

    Acquire-before-persist is intentional: a 429 must not leave a ghost
    user-message in chat history with no answer ever scheduled. The
    re-acquire path of :func:`acquire_turn_slot` keeps same-session
    network retries safe — the existing slot's score is bumped, no new
    slot is admitted, and exiting without :meth:`TurnSlot.keep` does not
    release the slot held by the original turn.
    """
    # Deferred so the executor module stays a leaf for the queue dataclasses
    # (only the chat HTTP path persists user messages this way).
    from backend.copilot.model import ChatMessage, append_and_save_message
    from backend.copilot.prompting import VOICE_TURN_PREFIX
    from backend.copilot.service import strip_server_injected_tags
    from backend.copilot.tracking import track_user_message

    # Prefix before persistence, not after: the services dedup the incoming
    # message against the row saved here, and a prefix applied later fails
    # that match and saves the turn a second time. Display strips it again.
    raw_message_length = len(message)
    if message and voice and is_user_message and not message_already_persisted:
        # Sanitise here, not in the engines: they strip inbound tags at their
        # own entry points, which is after this function has already saved the
        # row. A forged </voice_turn> would close the server's block, and the
        # display stripper would take the user's own text with it.
        message = VOICE_TURN_PREFIX + strip_server_injected_tags(message)

    async with acquire_turn_slot(slot_user_id or user_id, session_id) as slot:
        if (message_already_persisted or require_fresh_slot) and not slot.admitted:
            return None
        if user_id and not slot.admitted:
            # Legacy sends may ride the turn holding the same text. A distinct
            # client message ID must stay retryable even when its text matches.
            if (
                dedupe_content
                and message
                and not message_already_persisted
                and await _repeats_trailing_message(
                    session_id, message, is_user_message
                )
            ):
                return None
            raise SessionNotIdle(session_id)
        is_duplicate = False
        if message and not message_already_persisted:
            chat_message = ChatMessage(
                id=message_id,
                role="user" if is_user_message else "assistant",
                content=message,
                metadata=message_metadata,
                author_user_id=(user_id or None) if is_user_message else None,
            )
            is_duplicate = (
                await append_and_save_message(
                    session_id,
                    chat_message,
                    dedupe_content=dedupe_content or not slot.admitted,
                )
            ) is None
            if not is_duplicate and is_user_message:
                track_user_message(
                    user_id=user_id,
                    session_id=session_id,
                    message_length=raw_message_length,
                    expert_id=expert_id,
                    origin=session_origin,
                    source_platform=session_source_platform,
                    surface=session_surface,
                )

        if is_duplicate:
            return None

        turn_id = str(uuid4())
        await dispatch_turn(
            slot,
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            message=message,
            is_user_message=is_user_message,
            context=context,
            file_ids=file_ids,
            organization_id=organization_id,
            team_id=team_id,
            model=model,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
            permissions=permissions,
            request_arrival_at=request_arrival_at,
            # The row's metadata rides with the turn, so the engine knows a
            # row it finds stored, such as a hidden kickoff, for what it is.
            message_metadata=message_metadata,
            impersonated=impersonated,
        )
        return turn_id


async def _repeats_trailing_message(
    session_id: str, message: str, is_user_message: bool
) -> bool:
    """Whether ``message`` is the text the chat's current turn already holds.

    Read under the lock the save takes, so a double send that lost the slot
    race sees the row the winning send wrote rather than a stale cache.
    """
    from backend.copilot.model import (
        _get_session_from_db,
        _get_session_lock,
        get_chat_session,
        is_message_duplicate,
    )

    async with _get_session_lock(session_id) as locked:
        session = (
            await get_chat_session(session_id)
            if locked
            else await _get_session_from_db(session_id)
        )
    return session is not None and is_message_duplicate(
        session.messages, "user" if is_user_message else "assistant", message
    )


async def enqueue_cancel_task(session_id: str, turn_id: str | None = None) -> None:
    """Publish a cancel request for a running CoPilot session.

    Sends a ``CancelCoPilotEvent`` to the FANOUT exchange so all executor
    pods receive the cancellation signal. ``turn_id`` binds the stop to that
    turn: a scheduler stopping expired work must not catch the newer turn a
    user started in the same chat meanwhile.
    """
    from backend.util.clients import get_async_copilot_queue

    event = CancelCoPilotEvent(session_id=session_id, turn_id=turn_id)
    queue_client = await get_async_copilot_queue()
    await queue_client.publish_message(
        routing_key="",  # FANOUT ignores routing key
        message=event.model_dump_json(),
        exchange=COPILOT_CANCEL_EXCHANGE,
    )
