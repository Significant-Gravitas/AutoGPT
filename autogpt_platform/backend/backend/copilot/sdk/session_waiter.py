"""Cross-process helpers: dispatch + await a copilot session turn.

The sub-Otto tools (``run_sub_session``, ``get_sub_session_result``)
and ``AutoPilotBlock`` all delegate a copilot turn to the
``copilot_executor`` queue and then wait on the shared
``stream_registry`` for the terminal event. This module is the
centralised primitive so every caller agrees on the dispatch shape,
the event aggregation, and the cleanup contract.

:func:`wait_for_session_result` accumulates stream events into an
:class:`EventAccumulator` so callers get back ``response_text`` /
``tool_calls`` / token usage in memory without an extra DB round-trip.

:func:`run_copilot_turn_via_queue` is the one-shot "create session meta
→ enqueue → wait for result" sequence every caller uses.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC
from typing import TYPE_CHECKING, Any, Literal

from backend.copilot import stream_registry
from backend.copilot.active_turns import ConcurrentTurnLimitError, SessionNotIdle
from backend.copilot.config import CopilotLlmAuthProvider
from backend.copilot.constants import AUTOPILOT_BLOCK_TOOL_NAME
from backend.copilot.executor.utils import (
    TurnPublishUnconfirmed,
    queue_spawned_turn,
    schedule_turn,
)
from backend.copilot.limit_tracking import BlockedSurface, track_turn_cap
from backend.copilot.llm_attribution import is_turn_impersonated
from backend.copilot.markers import closing_text, this_turn
from backend.copilot.model import (
    CHAT_STATUS_QUEUED,
    ChatSession,
    _get_session_lock,
    get_chat_session,
)
from backend.copilot.pending_message_helpers import (
    is_turn_in_flight,
    queue_user_message,
)
from backend.copilot.pending_messages import PENDING_BUFFER_FULL_REFUSAL
from backend.copilot.response_model import StreamError, StreamFinish
from backend.copilot.result_waiters import awaiting_result
from backend.copilot.tree import SpawnRequest, TreeRefusal
from backend.copilot.turn_pause import TurnPause, pause_of
from backend.copilot.turn_queue import queued_turn_refusal
from backend.data.db_accessors import chat_db, credit_db
from backend.data.redis_helpers import RedisListCapacityExceeded

from .stream_accumulator import EventAccumulator, ToolCallEntry, process_event

if TYPE_CHECKING:
    from backend.copilot.permissions import CopilotPermissions

logger = logging.getLogger(__name__)


SessionOutcome = Literal[
    "completed",
    "failed",
    "running",
    "queued",
    # Waiting for one of the user's task slots; it starts on its own.
    "queued_for_slot",
    "rejected_concurrent_turn_cap",
    "refused",
]

# How often a waiter checks whether a queued turn has started.
_QUEUE_POLL_SECONDS = 1.0
_ALREADY_WAITING = (
    "That session already has a task waiting to start, so this task cannot be "
    "handed to it right now. Wait for it, or start a fresh one."
)


class TurnNotDispatched(Exception):
    """The turn provably never reached the executor queue.

    Raised for a failure before the publish (the session lookup, the status
    checks, the slot or tree admission, the stream registry write), each of
    which leaves nothing for a worker to pick up, and for a wait for a task
    slot that raised with nothing stored (``_nothing_queued``). Only this lets
    a caller remove the thread it opened or send the task again; a publish
    that raised is :class:`TurnPublishUnconfirmed` instead, and any other
    error from this module leaves the turn's state unknown. The original
    error is the ``__cause__``.
    """


@dataclass
class SessionResult:
    """Aggregated result from a copilot session turn observed via
    ``stream_registry``.

    When ``queued`` is set, :func:`run_copilot_turn_via_queue` detected an
    in-flight turn on the target session and pushed the message onto the
    pending buffer instead of starting a new turn.  ``response_text`` is
    empty and the aggregate counts are zero in that case; the executor
    running the earlier turn drains the buffer on its next round.
    """

    response_text: str = ""
    tool_calls: list[ToolCallEntry] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    queued: bool = False
    pending_buffer_length: int = 0
    # Why the turn never started, when the outcome is ``refused``. Written
    # for the model: it names the bound that was hit.
    refusal: str = ""
    # Set when the turn ended as a pause. A turn the executor refused at
    # pickup for want of allowance (``started=False``) comes back as
    # ``refused``, with a ``refusal`` naming the limit: nothing ran.
    pause: TurnPause | None = None


async def wait_for_session_result(
    *,
    session_id: str,
    user_id: str | None,
    timeout: float,
) -> tuple[SessionOutcome, SessionResult]:
    """Drain the session's stream events and aggregate them into a result.

    Returns whatever has been observed at the cap (``running`` + partial
    result) or at the terminal event (``completed`` / ``failed`` + full
    result). Cleans up the subscriber listener on every exit path so
    long-running polls don't leak listeners (sentry r3105348640).
    """
    # Before subscribing, so a turn ending in between still sees the waiter.
    async with awaiting_result(session_id, timeout):
        queue = await stream_registry.subscribe_to_session(
            session_id=session_id,
            user_id=user_id,
            include_suppressed_errors=True,
        )
        result = SessionResult()
        if queue is None:
            # Session meta not in Redis yet, or the caller doesn't own it.
            # ``subscribe_to_session`` already retried with backoff before
            # returning None.
            return "running", result

        acc = EventAccumulator()
        outcome: SessionOutcome = "running"
        try:
            loop = asyncio.get_event_loop()
            deadline = loop.time() + max(timeout, 0)
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                _, event = await asyncio.wait_for(queue.get(), timeout=remaining)
                process_event(event, acc)
                if isinstance(event, StreamFinish):
                    outcome = "completed"
                    break
                if isinstance(event, StreamError):
                    outcome = "failed"
                    break
        except asyncio.TimeoutError:
            pass
        finally:
            await stream_registry.unsubscribe_from_session(
                session_id=session_id,
                subscriber_queue=queue,
            )
        settled_by_status = False
        if outcome == "running":
            outcome, settled_by_status = await _outcome_at_deadline(
                session_id, queue, acc
            )

        result.response_text = "".join(acc.response_parts)
        result.tool_calls = list(acc.tool_calls)
        result.prompt_tokens = acc.prompt_tokens
        result.completion_tokens = acc.completion_tokens
        result.total_tokens = acc.total_tokens
        pause = acc.pause
        if settled_by_status and outcome == "completed" and user_id:
            # Its last events missed the listener; the stored reply is whole.
            sub = await get_chat_session(session_id, user_id)
            turn = this_turn(sub) if sub is not None else []
            result.response_text = closing_text(turn) or result.response_text
            pause = pause or next(filter(None, map(pause_of, turn)), None)
        result.pause = pause
        if (
            outcome == "completed"
            and pause is not None
            and not pause.started
            and not result.response_text
            and not result.tool_calls
        ):
            # Only the executor's not-started pause: the turn never ran, and
            # reported as done the caller would take the empty answer for the
            # task's result. A turn that ran and then couldn't continue into
            # queued messages ends with the same pause after its own output,
            # and did complete.
            outcome = "refused"
            result.refusal = _budget_refusal(pause)
        return outcome, result


async def _outcome_at_deadline(
    session_id: str,
    queue: asyncio.Queue[stream_registry.StreamEntry],
    acc: EventAccumulator,
) -> tuple[SessionOutcome, bool]:
    """A turn ends in the registry before its finish reaches this listener,
    and the end reports to the delegator only when nobody waits, so a wait
    that ran out reads what has arrived and the turn's status. The flag says
    only the status settled it, with the turn's last events unseen."""
    while not queue.empty():
        _, event = queue.get_nowait()
        process_event(event, acc)
        if isinstance(event, StreamFinish):
            return "completed", False
        if isinstance(event, StreamError):
            return "failed", False
    status = await stream_registry.get_session_status(session_id)
    if status == "completed":
        return "completed", True
    if status == "failed":
        return "failed", True
    return "running", False


def stored_turn_result(sub: ChatSession) -> SessionResult | None:
    """Rebuild the aggregated result from the sub's persisted last turn,
    when the last message is a terminal assistant message.

    Lets ``get_sub_session_result`` short-circuit the subscribe+wait
    when the agent polls well after the sub actually finished (a common
    case when the user pauses and later asks "what's the result?").
    Returns ``None`` if the last message isn't terminal.
    """
    if not sub.messages:
        return None
    last = sub.messages[-1]
    if last.role != "assistant":
        return None
    if not last.content and not last.tool_calls:
        return None
    result = SessionResult()
    result.response_text = last.content or ""
    result.tool_calls = tool_call_entries(last.tool_calls or [])
    return result


def tool_call_entries(
    raw_calls: list[dict[str, Any]],
    outputs: Mapping[str | None, str | None] | None = None,
) -> list[ToolCallEntry]:
    """Persisted tool calls are OpenAI-shape dicts; translate to
    ``ToolCallEntry`` so the downstream ``response_from_outcome`` can
    ``.model_dump()`` them uniformly with the live-drain path. *outputs* are those
    of the tool rows, by call id: a file is named by the output of its write."""
    outputs = outputs or {}
    entries: list[ToolCallEntry] = []
    for tc in raw_calls:
        fn = tc.get("function") or {}
        entries.append(
            ToolCallEntry(
                tool_call_id=tc.get("id", ""),
                tool_name=fn.get("name") or tc.get("name") or "",
                input=fn.get("arguments") or tc.get("arguments") or tc.get("input"),
                output=tc.get("output") or outputs.get(tc.get("id")),
                success=tc.get("success"),
            )
        )
    return entries


def _budget_refusal(pause: TurnPause) -> str:
    """What the caller's model is told about a turn refused for budget."""
    if pause.resets_at is None:
        return f"{pause.summary} The account's budget doesn't reset on its own."
    resets_at = pause.resets_at.astimezone(UTC)
    return (
        f"{pause.summary} The account's budget resets "
        f"{resets_at:%Y-%m-%d %H:%M} UTC."
    )


async def run_copilot_turn_via_queue(
    *,
    session_id: str,
    user_id: str,
    message: str,
    timeout: float,
    permissions: "CopilotPermissions | None" = None,
    tool_call_id: str,
    tool_name: str,
    spawn: SpawnRequest | None = None,
    allow_queue: bool = True,
    message_metadata: dict[str, Any] | None = None,
) -> tuple[SessionOutcome, SessionResult]:
    """Dispatch a copilot turn onto the queue and wait for its result.

    ``spawn`` is what the caller asks for the child's tree envelope; the
    chokepoint clamps it. ``allow_queue=False`` refuses the in-flight
    fallback below: a spawn tool must never append its prompt into a turn
    that is already running under a different envelope.

    That is a deliberate behaviour change, not just a new flag. Continuing a
    delegation to a teammate who is still working (``delegate_to_expert`` with
    ``delegated_session_id``) used to queue into their running turn; it now
    returns ``refused`` with a message telling the caller to wait or start
    fresh. ``AutoPilotBlock`` passes no ``spawn``, but it does pass
    ``allow_queue=False`` for the same reason, and raises on ``refused``.

    The canonical invocation path shared by ``run_sub_session`` (the
    copilot tool), ``AutoPilotBlock`` (the graph block), and any future
    caller that needs to run a copilot turn without occupying its own
    worker with the SDK stream:

    1. Create a ``stream_registry`` session meta record for the turn.
    2. Enqueue a ``CoPilotExecutionEntry`` on the copilot_execution
       exchange. Any idle copilot_executor worker claims it.
    3. Subscribe to the session's Redis stream and drain events until
       ``StreamFinish`` / ``StreamError`` or the cap fires.

    ``tool_call_id`` / ``tool_name`` disambiguate who originated the
    turn in observability / replay (e.g. ``"sub:<parent>"`` for a
    sub-session, ``"autopilot_block"`` for an AutoPilotBlock run).

    Self-defensive queue-fallback: if the target session already has a
    turn running (another ``run_sub_session`` / Otto block / UI
    chat), don't race it on the cluster lock.  Push the message onto the
    pending buffer so the existing turn drains it at its next round
    boundary, then:

    * ``timeout == 0`` — return immediately with
      ``("queued", SessionResult(queued=True, ...))``.  Callers that
      explicitly opted into fire-and-forget (``run_sub_session`` with
      ``wait_for_result=0``) use this to bail without waiting.
    * ``timeout > 0`` — **subscribe to the in-flight turn's stream and
      return its aggregated result** (exactly the same shape as a
      normally-dispatched turn, but with ``result.queued=True`` so
      callers can tell we rode on someone else's turn).  Semantically
      identical to "I asked the session to do something and here is
      what happened next"; no separate deferred-state branch needed in
      ``run_sub_session`` / ``AutoPilotBlock``.
    """
    try:
        session = await get_chat_session(session_id, user_id)
        already_waiting = not allow_queue and (
            await chat_db().get_chat_session_status(session_id) == CHAT_STATUS_QUEUED
        )
        in_flight = not already_waiting and await is_turn_in_flight(session_id)
    except Exception as e:
        raise TurnNotDispatched(f"The checks before the dispatch failed: {e}") from e
    if session is None:
        raise TurnNotDispatched("copilot_session_not_found")

    if already_waiting:
        return "refused", SessionResult(refusal=_ALREADY_WAITING)
    # Same per-user concurrent-turn cap as the HTTP chat route via the
    # shared ``schedule_turn`` helper — without this a graph spawning N
    # AutoPilotBlocks or a tool-loop firing run_sub_session could fan
    # out unbounded copilot turns past the user's cap.
    turn_id = str(uuid.uuid4())
    delegated = session.metadata.delegated_by_session_id is not None
    try:
        if in_flight:
            raise SessionNotIdle(session_id)
        # Checked here; the turn checks again when it starts.
        if not await credit_db().has_live_resource_access(
            user_id, session.organization_id, session.team_id, "execute"
        ):
            raise RuntimeError("workspace_access_revoked")
        await schedule_turn(
            session_id=session_id,
            user_id=user_id,
            turn_id=turn_id,
            message=message,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            organization_id=session.organization_id,
            team_id=session.team_id,
            llm_auth_provider=session.metadata.llm_auth_provider,
            llm_credential_id=session.metadata.llm_credential_id,
            permissions=permissions,
            spawn=spawn,
            message_metadata=message_metadata,
            delegated=delegated,
            # A child of an impersonated turn is the admin's work too.
            impersonated=is_turn_impersonated(),
        )
    except SessionNotIdle:
        if not allow_queue:
            return "refused", SessionResult(
                refusal=(
                    "That session already has a turn in flight, so this task "
                    "cannot be handed to it right now. Wait for it to finish, "
                    "or start a fresh one."
                )
            )
        logger.info(
            "[queue] session=%s has a turn in flight; queueing message "
            "(tool=%s) into pending buffer instead of starting a new turn",
            session_id[:12],
            tool_name,
        )
        try:
            state = await queue_user_message(
                session_id=session_id,
                user_id=user_id,
                organization_id=session.organization_id,
                team_id=session.team_id,
                message=message,
                metadata=message_metadata,
            )
        except RedisListCapacityExceeded:
            return "refused", SessionResult(refusal=PENDING_BUFFER_FULL_REFUSAL)
        if timeout <= 0:
            # Fire-and-forget: caller explicitly asked not to wait.
            return "queued", SessionResult(
                queued=True, pending_buffer_length=state.buffer_length
            )
        # Ride the in-flight turn: subscribe to its stream and return the
        # same aggregated result shape as a fresh dispatch.  The model
        # drains the pending buffer between tool rounds (baseline) or at
        # the next tool boundary via the PostToolUse hook (SDK), so the
        # response we observe will reflect our queued follow-up (or be
        # the terminal result if the in-flight turn finishes before the
        # buffer drains — in that case ``result.queued=True`` is still
        # the correct signal for the caller).
        outcome, observed = await wait_for_session_result(
            session_id=session_id,
            user_id=user_id,
            timeout=timeout,
        )
        observed.queued = True
        observed.pending_buffer_length = state.buffer_length
        return outcome, observed
    except TreeRefusal as refused:
        return "refused", SessionResult(refusal=refused.message)
    except TurnPublishUnconfirmed:
        raise
    except ConcurrentTurnLimitError as exc:
        if delegated:
            return await _queue_for_slot(
                session_id=session_id,
                user_id=user_id,
                message=message,
                timeout=timeout,
                permissions=permissions,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                spawn=spawn,
                message_metadata=message_metadata,
                organization_id=session.organization_id,
                team_id=session.team_id,
                llm_auth_provider=session.metadata.llm_auth_provider,
                llm_credential_id=session.metadata.llm_credential_id,
                running_cap=exc,
            )
        track_turn_cap(user_id, exc, surface=_cap_surface(tool_name), outcome="refused")
        # Sub-Otto / run_sub_session caller is at the cap (this is
        # the graph-block / tool path, not the HTTP route). Use a
        # distinct ``rejected_concurrent_turn_cap`` outcome so callers
        # render an actionable "wait for an in-flight turn to finish"
        # error instead of a generic "see transcript" pointer (the
        # session was never created, so the transcript is empty).
        logger.warning(
            "[queue] session=%s user=%s rejected by concurrent-turn cap (tool=%s)",
            session_id[:12],
            user_id[:8] if user_id else "?",
            tool_name,
        )
        return "rejected_concurrent_turn_cap", SessionResult()
    except Exception as e:
        raise TurnNotDispatched(f"The turn could not be dispatched: {e}") from e
    if timeout <= 0:
        # The turn is queued and the caller waits for nothing. Subscribing
        # anyway could only fail, and a failure here, after the dispatch,
        # would read as "not started" to a caller that then runs the same
        # task a second time.
        return "running", SessionResult()
    return await wait_for_session_result(
        session_id=session_id,
        user_id=user_id,
        timeout=timeout,
    )


async def _nothing_queued(session_id: str) -> bool:
    """Whether a queue attempt that raised left nothing that can run. Unlike
    the broker, the queue is these rows: a turn waits only as the session's
    pending message with the session ``queued``, so a thread with no message
    that is not queued holds nothing. A thread with history can't be read
    this way, and a read that fails proves nothing."""
    try:
        db = chat_db()
        return (
            await db.get_chat_session_status(session_id) != CHAT_STATUS_QUEUED
            and await db.get_next_sequence(session_id) == 0
        )
    except Exception:
        logger.warning("Could not check a failed queue attempt", exc_info=True)
        return False


def _cap_surface(tool_name: str) -> BlockedSurface:
    """The AutoPilot block's turn, or a subtask a turn started."""
    return "block" if tool_name == AUTOPILOT_BLOCK_TOOL_NAME else "background"


async def wait_for_queued_session(
    *, session_id: str, user_id: str, timeout: float
) -> tuple[SessionOutcome, SessionResult]:
    """Wait for a queued turn to start, then for its result, all within
    ``timeout``. A turn closed at promotion, or cancelled before it started,
    comes back ``refused`` with the note that closed it."""
    deadline = time.monotonic() + timeout
    while await chat_db().get_chat_session_status(session_id) == CHAT_STATUS_QUEUED:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "queued_for_slot", SessionResult(queued=True)
        await asyncio.sleep(min(_QUEUE_POLL_SECONDS, remaining))
    # A cancel or a refusal writes its note under this lock with the flip seen.
    async with _get_session_lock(session_id):
        session = await get_chat_session(session_id, user_id)
    refusal = queued_turn_refusal(session) if session else None
    if refusal is not None:
        return "refused", SessionResult(refusal=refusal)
    return await wait_for_session_result(
        session_id=session_id,
        user_id=user_id,
        timeout=max(deadline - time.monotonic(), 0),
    )


async def _queue_for_slot(
    *,
    session_id: str,
    user_id: str,
    message: str,
    timeout: float,
    permissions: "CopilotPermissions | None",
    tool_call_id: str,
    tool_name: str,
    spawn: SpawnRequest | None,
    message_metadata: dict[str, Any] | None,
    organization_id: str | None,
    team_id: str | None,
    llm_auth_provider: CopilotLlmAuthProvider,
    llm_credential_id: str | None,
    running_cap: ConcurrentTurnLimitError,
) -> tuple[SessionOutcome, SessionResult]:
    """A spawn the reserve refused waits in the queue instead, up to the
    inflight cap; past it the spawn is refused as before. ``running_cap`` is
    the refusal that sent it here."""
    try:
        await queue_spawned_turn(
            session_id=session_id,
            user_id=user_id,
            message=message,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            organization_id=organization_id,
            team_id=team_id,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
            permissions=permissions,
            spawn=spawn,
            message_metadata=message_metadata,
            impersonated=is_turn_impersonated(),
        )
    except TreeRefusal as refused:
        return "refused", SessionResult(refusal=refused.message)
    except SessionNotIdle:
        return "refused", SessionResult(refusal=_ALREADY_WAITING)
    except ConcurrentTurnLimitError as exc:
        track_turn_cap(user_id, exc, surface=_cap_surface(tool_name), outcome="refused")
        logger.warning(
            f"[queue] session={session_id[:12]} user={user_id[:8]} rejected at the "
            f"inflight cap (tool={tool_name})"
        )
        return "rejected_concurrent_turn_cap", SessionResult()
    except Exception as e:
        if await _nothing_queued(session_id):
            raise TurnNotDispatched(f"The turn could not be queued: {e}") from e
        raise
    track_turn_cap(
        user_id, running_cap, surface=_cap_surface(tool_name), outcome="queued"
    )
    if timeout <= 0:
        # Stored, so it runs when a slot frees; as after a dispatch, a read
        # with nothing to wait for could only fail and read as "not queued".
        return "queued_for_slot", SessionResult(queued=True)
    return await wait_for_queued_session(
        session_id=session_id, user_id=user_id, timeout=timeout
    )
