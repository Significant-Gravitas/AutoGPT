"""Shared helpers for draining and injecting pending messages.

Used by both the baseline and SDK copilot paths to avoid duplicating
the try/except drain, format, insert, and persist patterns.

Also provides the call-rate-limit check for the queue endpoint so
routes.py stays free of Redis/Lua details.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException
from pydantic import BaseModel
from redis.exceptions import RedisClusterException, RedisError

from backend.copilot.executor.utils import get_session_released_key
from backend.copilot.limit_tracking import LimitReading, track_chat_blocked
from backend.copilot.model import (
    CHAT_STATUS_QUEUED,
    CHAT_STATUS_RUNNING,
    ChatMessage,
    upsert_chat_session,
)
from backend.copilot.pending_message_reconciliation import reconcile_pending_rows
from backend.copilot.pending_message_recovery import restore_pending_messages
from backend.copilot.pending_messages import (
    MAX_PENDING_MESSAGES,
    PendingMessage,
    PendingMessageContext,
    accept_client_message,
    claim_client_message,
    drain_pending_messages,
    drain_pending_or_close,
    finish_despite_cancellation,
    peek_pending_count,
    pending_message_text,
    push_pending_message,
    push_pending_message_if_session_running,
    release_client_message,
    reopen_follow_ups,
    take_pending_and_hold,
)
from backend.copilot.response_model import (
    StreamPendingDrained,
    StreamPendingDrainedMessage,
)
from backend.copilot.service import EmptyUserMessage, normalise_user_message
from backend.copilot.stream_registry import STOP_HOLD_FIELD, ActiveSession
from backend.copilot.stream_registry import get_session as get_active_session_meta
from backend.copilot.stream_registry import get_session_meta_key
from backend.data.db_accessors import (
    LiveResourceAccessRevoked,
    chat_db,
    credit_db,
    require_exact_chat_session_scope,
)
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import (
    RedisHashNotTheSenders,
    RedisListCapacityExceeded,
    as_str,
    incr_with_ttl,
    redis_time,
)
from backend.data.workspace import (
    build_files_block,
    resolve_attachable_workspace_files,
    resolve_workspace_files,
)
from backend.data.workspace_folder import resolve_attachable_workspace_folders
from backend.data.workspace_scope import WorkspaceAccessDeniedError

if TYPE_CHECKING:
    from prisma.models import UserWorkspaceFile

    from backend.copilot.model import ChatSession
    from backend.copilot.transcript_builder import TranscriptBuilder

logger = logging.getLogger(__name__)

# Call-frequency cap for the pending-message endpoint.  The token-budget
# check guards against overspend but not rapid-fire pushes from a client
# with a large budget.
# Documented in docs/platform/rate-limits.md: update it with any change here.
PENDING_CALL_LIMIT = 30
PENDING_CALL_WINDOW_SECONDS = 60
_PENDING_CALL_KEY_PREFIX = "copilot:pending:calls:"


class StreamRegistryUnavailable(Exception):
    """The active-session lookup in Redis failed — the route should fail
    closed with HTTP 503 instead of bubbling the raw Redis error as 500.

    Mirrors :class:`backend.copilot.rate_limit.RateLimitUnavailable` so the
    chat-route pre-flight chain (``is_turn_in_flight`` → ``check_rate_limit``)
    maps any Redis brown-out to the same polished 503 + ``Retry-After``
    response, regardless of which step tripped first.
    """


class SomeoneElsesTurnError(HTTPException):
    """In a multiplayer chat a message joins only its own sender's running
    turn: each turn runs as the person who sent it."""

    def __init__(self) -> None:
        super().__init__(
            status_code=409,
            detail="Otto is still answering someone else in this chat. "
            "Send this again once that reply finishes.",
        )


async def is_turn_in_flight(session_id: str) -> bool:
    """Return ``True`` when a copilot turn is actively running OR
    waiting in the cross-session queue for *session_id*.

    Used by the HTTP pending-message endpoint and the autopilot block so a
    second message arriving while an earlier turn is still executing (or
    waiting in queue) gets buffered via ``queue_pending_for_http``
    instead of racing the in-flight turn on the cluster lock.

    Two sources are consulted:

    * Redis stream registry (``status='running'``) — catches actively
      streaming turns.
    * ``ChatSession.chatStatus`` — catches both ``"running"`` and
      ``"queued"`` so a session whose turn hasn't been claimed by the
      dispatcher yet is still treated as in flight.

    Raises :class:`StreamRegistryUnavailable` when the underlying Redis
    lookup fails. The HTTP layer must catch this and map it to 503 — letting
    the raw Redis error bubble would surface as an unhandled 500 with
    internal cluster details in the body.
    """
    try:
        active = await get_active_session_meta(session_id)
    except (RedisError, RedisClusterException, ConnectionError, OSError) as exc:
        # RedisClusterException covers SlotNotCoveredError raised during a
        # GKE rolling restart (it does NOT inherit from RedisError, only
        # from Exception). Same fail-closed posture as ``check_rate_limit``.
        logger.warning(
            "is_turn_in_flight: stream registry unavailable for session=%s: %s",
            session_id,
            exc,
        )
        raise StreamRegistryUnavailable() from exc
    if active is not None and active.status == "running":
        return True
    # Fall through to ChatSession.chatStatus: catches the queued case the
    # Redis registry doesn't know about (dispatcher hasn't claimed yet).
    # If the DB is unavailable we can't tell whether the session is
    # queued or running — fail-closed the same way the Redis branch
    # above does so the HTTP layer maps the unknown state to 503 with a
    # Retry-After header instead of a raw 500.
    try:
        chat_status = await chat_db().get_chat_session_status(session_id)
    except Exception as exc:
        logger.warning(
            "is_turn_in_flight: chat_status lookup failed for session=%s: %s",
            session_id,
            exc,
        )
        raise StreamRegistryUnavailable() from exc
    return chat_status in (CHAT_STATUS_QUEUED, CHAT_STATUS_RUNNING)


# Outlasts the cancel route's 5 s confirmation window, after which it completes
# the stopped turn itself; the hold of a cancel that failed lapses with it.
STOP_HOLD_SECONDS = 10.0
_STOPPED_TURN_POLL_SECONDS = 0.1
_STOPPED_TURN_MAX_POLL_SECONDS = 0.5
_NEXT_TURN_WAIT_SECONDS = 5.0


async def stop_follow_ups(session_id: str) -> list[PendingMessage]:
    """Discard the session's follow-ups and close its running turn to new ones
    for ``STOP_HOLD_SECONDS``, in one step. Returns what was discarded."""
    return await take_pending_and_hold(
        session_id,
        session_meta_key=get_session_meta_key(session_id),
        hold_field=STOP_HOLD_FIELD,
        hold_seconds=STOP_HOLD_SECONDS,
    )


async def running_turn_id(session_id: str) -> str | None:
    """The turn running in the session, if any. Raises
    :class:`StreamRegistryUnavailable` when Redis can't answer."""
    active = await _read_active_meta(session_id)
    return active.turn_id if active and active.status == "running" else None


async def wait_for_stopped_turn(session_id: str) -> bool:
    """Wait while a turn the user stopped still holds the session.

    A message sent meanwhile starts the next turn once the stopped one has
    left the stream registry, the session's ``chatStatus`` and its executor,
    which drops a turn sent to a chat it still holds. The wait ends there, or
    when the Stop's hold lapses: the cancel failed and the turn runs on, or no
    executor reports letting go (one that died, or predates the marker).
    Returns whether a stopped turn held the session. Raises
    :class:`StreamRegistryUnavailable` when Redis or the database can't answer.
    """
    held = False
    # Bounded here too, whatever deadline the meta carries.
    deadline = time.monotonic() + STOP_HOLD_SECONDS
    interval = _STOPPED_TURN_POLL_SECONDS
    while True:
        active = await _read_active_meta(session_id)
        if (
            active is None
            or not await _is_held(session_id, active)
            or time.monotonic() >= deadline
        ):
            return held
        # The database is asked only once the executor has let go.
        if (
            active.status != "running"
            and await _executor_released(session_id, active.turn_id)
            and await _chat_status(session_id) != CHAT_STATUS_RUNNING
        ):
            return True
        held = True
        await asyncio.sleep(interval)
        interval = min(interval * 2, _STOPPED_TURN_MAX_POLL_SECONDS)


async def wait_for_next_turn(session_id: str) -> bool:
    """Wait for the turn another send just started to take follow-ups.

    That send holds the turn slot before it writes its stream meta, so a send
    that lost the slot to it finds no turn to follow for a moment. Returns
    whether a running turn took the session within ``_NEXT_TURN_WAIT_SECONDS``.
    Raises :class:`StreamRegistryUnavailable` when Redis can't answer.
    """
    deadline = time.monotonic() + _NEXT_TURN_WAIT_SECONDS
    while True:
        active = await _read_active_meta(session_id)
        if (
            active is not None
            and active.status == "running"
            and not await _is_held(session_id, active)
        ):
            return True
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(_STOPPED_TURN_POLL_SECONDS)


async def _read_active_meta(session_id: str) -> ActiveSession | None:
    try:
        return await get_active_session_meta(session_id)
    except _REDIS_ERRORS as exc:
        raise StreamRegistryUnavailable() from exc


async def _is_held(session_id: str, active: ActiveSession) -> bool:
    if not active.stop_held_until:
        return False
    try:
        redis = await get_redis_async()
        now = await redis_time(redis, get_session_meta_key(session_id))
    except _REDIS_ERRORS as exc:
        raise StreamRegistryUnavailable() from exc
    return active.stop_held_until > now


async def _executor_released(session_id: str, turn_id: str) -> bool:
    try:
        redis = await get_redis_async()
        released = await redis.get(get_session_released_key(session_id))
    except _REDIS_ERRORS as exc:
        raise StreamRegistryUnavailable() from exc
    return as_str(released) == turn_id


async def _chat_status(session_id: str) -> str | None:
    try:
        return await chat_db().get_chat_session_status(session_id)
    except Exception as exc:
        raise StreamRegistryUnavailable() from exc


# RedisClusterException (a slot moving in a rolling restart) is no RedisError.
_REDIS_ERRORS = (RedisError, RedisClusterException, ConnectionError, OSError)


class QueuePendingMessageResponse(BaseModel):
    """Response returned when a message is queued because the session already
    has a turn in flight.

    - ``buffer_length``: how many messages are now in the session's
      pending buffer (after this push)
    - ``max_buffer_length``: the per-session cap (server-side constant)
    - ``turn_in_flight``: ``True`` if a copilot turn was running when
      we checked — purely informational for UX feedback.
    """

    buffer_length: int
    max_buffer_length: int
    turn_in_flight: bool


async def queue_user_message(
    *,
    session_id: str,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    message: str,
    context: PendingMessageContext | None = None,
    file_ids: list[str] | None = None,
    require_turn_in_flight: bool = False,
    metadata: dict[str, Any] | None = None,
    message_id: str | None = None,
    own_turn_only: bool = False,
    hold_for_turn: str | None = None,
) -> QueuePendingMessageResponse:
    """Push *message* into the per-session pending buffer.

    The shared primitive for "a message arrived while a turn is in flight" —
    called from the HTTP pending-message path and the autopilot block.
    Call-frequency rate limiting is the caller's responsibility (HTTP path
    enforces it; internal block callers skip it).

    ``metadata`` lands on the user row the message is persisted as. It is
    for internal senders only (a session messaging another session); the
    HTTP path never passes it.

    ``own_turn_only`` and ``hold_for_turn`` go with ``require_turn_in_flight``:
    see :func:`push_pending_message_if_session_running`.

    The text gets the same input normalisation as a message that starts a
    turn: server-only blocks are stripped here, because a queued message
    reaches the model through the drain, after the engines' own entry
    sanitising has run. A message with nothing left once normalised raises
    :class:`~backend.copilot.service.EmptyUserMessage` and queues nothing.
    """
    message = normalise_user_message(message)
    # Checked here: the message goes to Redis, and the drain writes its row
    # acting for the user, which the database manager checks in its call
    # where the drain writes through it, as Otto's executor does.
    if not await credit_db().has_live_resource_access(
        user_id, organization_id, team_id, "execute"
    ):
        raise LiveResourceAccessRevoked("workspace_access_revoked")
    # Its sender may be anyone in a multiplayer chat; the chat route
    # only queues a message onto its own sender's running turn.
    await require_exact_chat_session_scope(
        session_id, user_id, organization_id, team_id, participants=True
    )

    resolved_file_ids: list[str] = []
    if file_ids:
        resolved = await resolve_workspace_files(
            user_id,
            file_ids,
            organization_id,
            team_id,
        )
        resolved_file_ids = [file.id for file in resolved]

    pending = PendingMessage(
        content=message,
        file_ids=resolved_file_ids,
        context=context,
        metadata=metadata or None,
    )
    if message_id is not None:
        pending.id = message_id
    if require_turn_in_flight:
        new_len = await push_pending_message_if_session_running(
            session_id,
            pending,
            session_meta_key=get_session_meta_key(session_id),
            hold_field=STOP_HOLD_FIELD,
            deduplicate=message_id is not None,
            hold_seconds=STOP_HOLD_SECONDS,
            hold_for_turn=hold_for_turn,
            sender_id=user_id if own_turn_only else None,
        )
        return QueuePendingMessageResponse(
            buffer_length=new_len or 0,
            max_buffer_length=MAX_PENDING_MESSAGES,
            turn_in_flight=new_len is not None,
        )

    new_len = await push_pending_message(session_id, pending)
    return QueuePendingMessageResponse(
        buffer_length=new_len,
        max_buffer_length=MAX_PENDING_MESSAGES,
        turn_in_flight=await is_turn_in_flight(session_id),
    )


async def resolve_attachments_for_http(
    user_id: str,
    file_ids: list[str],
    *,
    session_id: str,
    expert_id: str | None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> list["UserWorkspaceFile"]:
    """Resolve attachment IDs for an HTTP request, mapping an expert-scope
    violation to a 400 so the stream and pending routes answer alike."""
    try:
        return await resolve_attachable_workspace_files(
            user_id,
            file_ids,
            session_id=session_id,
            expert_id=expert_id,
            organization_id=organization_id,
            team_id=team_id,
        )
    except WorkspaceAccessDeniedError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def queue_pending_for_http(
    *,
    session_id: str,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    message: str,
    context: dict[str, str] | None,
    file_ids: list[str] | None,
    folder_ids: list[str] | None,
    expert_id: str | None,
    client_message_id: str | None = None,
    on_queued: Callable[[], Awaitable[None]] | None = None,
    hold_for_turn: str | None = None,
) -> QueuePendingMessageResponse:
    """HTTP-facing wrapper around :func:`queue_user_message`.

    Owns the HTTP-only concerns for the pending-message route:

    1. Per-user call-rate cap (429 on overflow).
    2. File-ID sanitisation against the user's own workspace and, for an
       expert session, the expert's file scope (400 on a foreign file).
    3. ``{url, content}`` dict → ``PendingMessageContext`` coercion.
    4. Push via ``queue_user_message``.

    Attached folders are appended to the message text here rather than carried
    as a field: a pending message is rendered from ``content`` when the turn
    drains it, and entries written by older workers are still in Redis.

    ``client_message_id`` is the send's scoped idempotency key.  A send
    whose key was already accepted is answered without pushing again (see
    :func:`already_accepted_response`), and a push that does not land gives
    the key back so a genuine retry can.  A copy that arrives while another
    is still being pushed waits for its outcome, and gets a 503 if that
    outlasts the wait.

    ``on_queued`` runs once the message is in the queue, whatever the answer
    then is: the rate cap's 429 keeps the message, and so does a request
    cancelled after its push landed.

    Raises :class:`HTTPException` with status 429 if the rate cap is hit,
    400 if an expert session attaches a file outside its scope, or 422 if the
    message is empty once normalised; otherwise returns the
    ``QueuePendingMessageResponse`` the handler can serialise 1:1.
    """
    sanitized_file_ids: list[str] | None = None
    if file_ids:
        files = await resolve_attachments_for_http(
            user_id,
            file_ids,
            session_id=session_id,
            expert_id=expert_id,
            organization_id=organization_id,
            team_id=team_id,
        )
        sanitized_file_ids = [wf.id for wf in files] or None
    if folder_ids:
        folders = await resolve_attachable_workspace_folders(
            user_id,
            folder_ids,
            expert_id=expert_id,
            organization_id=organization_id,
            team_id=team_id,
        )
        message += build_files_block([], folders)
    # Refused before any claim or push, so a refused message changes nothing.
    try:
        message = normalise_user_message(message)
    except EmptyUserMessage as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # ``PendingMessageContext`` uses the default ``extra='ignore'`` so
    # unknown keys in the loose HTTP-level ``context`` dict are silently
    # dropped rather than raising ``ValidationError`` + 500ing (sentry
    # r3105553772).  The strict mode would only help protect against
    # typos, but the upstream ``StreamChatRequest.context: dict[str, str]``
    # is already schemaless, so the strict mode adds no real safety.
    queue_context = PendingMessageContext.model_validate(context) if context else None

    # Push first via the Lua CAS gate.  Bumping the per-user call-rate
    # counter BEFORE the push would charge a budget tick on every TOCTOU
    # loss against turn completion (status flips running→completed between
    # the FE's is_turn_in_flight check and our gate), which both this
    # endpoint and the POST /stream queue-fall-through can hit.  Pushing
    # first lets the gate own the no-op short-circuit.
    claim_owner = uuid.uuid4().hex
    if hold_for_turn is not None:
        # Closing the turn's queue counts as a call, made before it, so a
        # client past the limit can't.
        await _charge_pending_call(user_id)
    if client_message_id is not None:
        claim = await claim_client_message(session_id, client_message_id, claim_owner)
        if claim == "accepted":
            logger.info(
                "pending_messages: skipped retransmit of an accepted message "
                "for session=%s",
                session_id,
            )
            return await already_accepted_response(session_id)
        if claim == "reserved":
            raise client_message_in_progress_error()

    push = asyncio.ensure_future(
        queue_user_message(
            session_id=session_id,
            user_id=user_id,
            organization_id=organization_id,
            team_id=team_id,
            message=message,
            context=queue_context,
            file_ids=sanitized_file_ids,
            require_turn_in_flight=True,
            message_id=client_message_id,
            own_turn_only=True,
            hold_for_turn=hold_for_turn,
        )
    )
    try:
        response = await asyncio.shield(push)
    except asyncio.CancelledError:
        # The append may already have landed (the push still awaits its
        # SPUBLISH), so settle the claim by what the push did, not by the
        # cancellation: releasing it would let a retry queue a second copy.
        if client_message_id is not None:
            await finish_despite_cancellation(
                asyncio.ensure_future(
                    _settle_claim_of_cancelled_push(
                        push, session_id, client_message_id, claim_owner, on_queued
                    )
                )
            )
        raise
    except LiveResourceAccessRevoked as exc:
        if client_message_id is not None:
            await release_client_message(session_id, client_message_id, claim_owner)
        raise HTTPException(status_code=404, detail="Session not found") from exc
    except RedisHashNotTheSenders as exc:
        if client_message_id is not None:
            await release_client_message(session_id, client_message_id, claim_owner)
        raise SomeoneElsesTurnError() from exc
    except RedisListCapacityExceeded as exc:
        if client_message_id is not None:
            await release_client_message(session_id, client_message_id, claim_owner)
        raise HTTPException(
            status_code=429,
            detail="Pending message buffer is full. Retry after messages are delivered.",
            headers={"Retry-After": "5", "X-Error-Code": "pending_buffer_full"},
        ) from exc
    except BaseException:
        if client_message_id is not None:
            await release_client_message(session_id, client_message_id, claim_owner)
        raise
    if not response.turn_in_flight:
        if client_message_id is not None:
            await release_client_message(session_id, client_message_id, claim_owner)
        raise HTTPException(
            status_code=409,
            detail="Session has no active turn. Start a new turn with POST /stream.",
        )
    if client_message_id is not None:
        await accept_client_message(
            session_id, client_message_id, claim_owner, pending=True
        )
    if on_queued is not None:
        await on_queued()

    # Push landed — now charge the rate counter.  If this tick crosses the
    # limit we still keep the queued message (next drain will pick it up)
    # but report 429 so the client backs off further pushes.
    if hold_for_turn is None:
        await _charge_pending_call(user_id)

    return response


async def _charge_pending_call(user_id: str) -> None:
    call_count = await check_pending_call_rate(user_id)
    if call_count > PENDING_CALL_LIMIT:
        track_chat_blocked(
            user_id,
            limit="rate",
            outcome="refused",
            surface="chat",
            reading=LimitReading(used=call_count, cap=PENDING_CALL_LIMIT),
        )
        raise HTTPException(
            status_code=429,
            detail=(
                f"Too many queued message requests this minute: limit is "
                f"{PENDING_CALL_LIMIT} per {PENDING_CALL_WINDOW_SECONDS}s "
                "across all sessions"
            ),
        )


async def _settle_claim_of_cancelled_push(
    push: "asyncio.Future[QueuePendingMessageResponse]",
    session_id: str,
    client_message_id: str,
    owner: str,
    on_queued: Callable[[], Awaitable[None]] | None = None,
) -> None:
    try:
        response = await push
    except Exception:
        await release_client_message(session_id, client_message_id, owner)
        return
    if response.turn_in_flight:
        await accept_client_message(session_id, client_message_id, owner, pending=True)
        if on_queued is not None:
            await on_queued()
    else:
        await release_client_message(session_id, client_message_id, owner)


def client_message_in_progress_error() -> HTTPException:
    """For a copy that arrived while the first copy was still being scheduled
    and outlasted the wait for its outcome.  It is neither accepted nor
    refused yet, so the client is told to retry, as for a degraded registry.
    """
    return HTTPException(
        status_code=503,
        detail="Your message is still being sent, retry shortly",
        headers={"Retry-After": "5"},
    )


async def already_accepted_response(session_id: str) -> QueuePendingMessageResponse:
    """Answer a retransmit of a send the server already accepted.

    ``turn_in_flight`` is ``True`` whatever the turn is doing now: it tells the
    client its message was taken, and ``False`` would make it fall back to
    ``POST /stream`` and send the message all over again.
    """
    try:
        buffer_length = await peek_pending_count(session_id)
    except Exception as e:
        # The count is informational. A Redis blip must not turn an accepted
        # send into an error, which the client would answer by resending it.
        logger.warning(
            "pending_messages: buffer length lookup failed for session=%s: %s",
            session_id,
            e,
        )
        buffer_length = 0
    return QueuePendingMessageResponse(
        buffer_length=buffer_length,
        max_buffer_length=MAX_PENDING_MESSAGES,
        turn_in_flight=True,
    )


async def check_pending_call_rate(user_id: str) -> int:
    """Increment and return the per-user push counter for the current window.

    The counter is **user-global**: it counts pushes across ALL sessions
    belonging to the user, not per-session.  This prevents a client from
    bypassing the cap by spreading rapid pushes across many sessions.

    Returns the new call count.  Raises nothing — callers compare the
    return value against ``PENDING_CALL_LIMIT`` and decide what to do.
    Fails open (returns 0) if Redis is unavailable so the endpoint stays
    usable during Redis hiccups.
    """
    try:
        redis = await get_redis_async()
        key = f"{_PENDING_CALL_KEY_PREFIX}{user_id}"
        return await incr_with_ttl(redis, key, PENDING_CALL_WINDOW_SECONDS)
    except Exception:
        logger.warning(
            "pending_message_helpers: call-rate check failed for user=%s, failing open",
            user_id,
        )
        return 0


async def drain_pending_safe(
    session_id: str,
    log_prefix: str = "",
    *,
    drain_backlog: bool = False,
    open_for_turn: str | None = None,
    close_for_turn: str | None = None,
) -> list[PendingMessage]:
    """Drain the pending buffer and return the full ``PendingMessage`` objects.

    Preserves already-popped messages if a later Redis call fails.
    ``drain_backlog`` snapshots the initial length, so new producers cannot
    extend a turn-start drain. With it, ``open_for_turn`` makes this that
    turn's first look: it first reopens a buffer an earlier attempt of the
    same turn closed (see :func:`reopen_follow_ups`). ``close_for_turn`` is
    the turn's last look before it ends: finding nothing, it closes the
    buffer to the turn (see :func:`drain_pending_or_close`). A last look is
    not a backlog drain, so asking for both is refused rather than one
    silently winning. Callers that only need the rendered string
    (turn-start injection, auto-continue combined prompt) wrap this with
    :func:`pending_texts_from` — we return the structured objects so the
    re-queue rollback path can preserve ``file_ids`` / ``context`` that
    would otherwise be stripped by a text-only conversion.
    """
    if drain_backlog and close_for_turn:
        raise ValueError("A backlog drain is a turn's first look, not its last")
    if open_for_turn:
        await reopen_follow_ups(
            session_id,
            session_meta_key=get_session_meta_key(session_id),
            turn_id=open_for_turn,
        )
    messages: list[PendingMessage] = []
    try:
        if close_for_turn:
            return await drain_pending_or_close(
                session_id,
                session_meta_key=get_session_meta_key(session_id),
                turn_id=close_for_turn,
            )
        if not drain_backlog:
            return await drain_pending_messages(session_id)
        count = await peek_pending_count(session_id)
        for offset in range(0, count, MAX_PENDING_MESSAGES):
            messages.extend(
                await drain_pending_messages(
                    session_id, limit=min(MAX_PENDING_MESSAGES, count - offset)
                )
            )
    except Exception:
        logger.warning(
            "%s drain_pending_messages failed, skipping",
            log_prefix or "pending_messages",
            exc_info=True,
        )
    return messages


def pending_texts_from(pending: list[PendingMessage]) -> list[str]:
    """Render a list of ``PendingMessage`` objects into plain text strings.

    Shared helper for the two callers that need the rendered form:
    turn-start injection (bundles the pending block into the user prompt)
    and the auto-continue combined-message path.
    """
    return [pending_message_text(pm) for pm in pending]


def combine_pending_with_current(
    pending: list[PendingMessage],
    current_message: str | None,
    *,
    request_arrival_at: float,
) -> str:
    """Order pending messages around *current_message* by typing time.

    Pending messages whose ``enqueued_at`` is strictly greater than
    ``request_arrival_at`` were typed AFTER the user hit enter to start
    the current turn (the "race" path: queued into the pending buffer
    while ``/stream`` was still processing on the server).  They belong
    chronologically AFTER the current message.

    Pending messages whose ``enqueued_at`` is less than or equal to
    ``request_arrival_at`` were typed BEFORE the current turn — usually
    from a prior in-flight window that auto-continue didn't consume.
    They belong BEFORE the current message.

    Stable-sort within each bucket preserves enqueue order for messages
    typed in the same phase.  Legacy ``PendingMessage`` objects with no
    ``enqueued_at`` (written by older workers, defaulted to 0.0) sort as
    "before everything" — the pre-fix behaviour, which is a safe default
    for the rare queue entries that outlived a deploy.
    """
    before: list[PendingMessage] = []
    after: list[PendingMessage] = []
    for pm in pending:
        if request_arrival_at > 0 and pm.enqueued_at > request_arrival_at:
            after.append(pm)
        else:
            before.append(pm)
    parts = pending_texts_from(before)
    if current_message and current_message.strip():
        parts.append(current_message)
    parts.extend(pending_texts_from(after))
    return "\n\n".join(parts)


def insert_pending_before_last(session: "ChatSession", texts: list[str]) -> None:
    """Insert pending messages into *session* just before the last message.

    Pending messages were queued during the previous turn, so they belong
    chronologically before the current user message that was already
    appended via ``maybe_append_user_message``.  Inserting at ``len-1``
    preserves that order: [...history, pending_1, pending_2, current_msg].

    The caller must have already appended the current user message before
    calling this function.  If ``session.messages`` is unexpectedly empty,
    a warning is logged and the messages are appended at index 0 so they
    are not silently lost.
    """
    if not texts:
        return
    if not session.messages:
        logger.warning(
            "insert_pending_before_last: session.messages is empty — "
            "current user message was not appended before drain; "
            "inserting pending messages at index 0"
        )
    insert_idx = max(0, len(session.messages) - 1)
    for i, content in enumerate(texts):
        session.messages.insert(
            insert_idx + i, ChatMessage(role="user", content=content)
        )


async def persist_session_safe(
    session: "ChatSession", log_prefix: str = ""
) -> "ChatSession":
    """Persist *session* to the DB, returning the (possibly updated) session.

    Swallows transient DB errors so a failing persist doesn't discard
    messages already popped from Redis — the turn continues from memory.
    """
    try:
        return await upsert_chat_session(session)
    except Exception as err:
        logger.warning(
            "%s Failed to persist pending messages: %s",
            log_prefix or "pending_messages",
            err,
        )
        return session


async def persist_pending_as_user_rows(
    session: "ChatSession",
    transcript_builder: "TranscriptBuilder | None",
    pending: list[PendingMessage],
    *,
    log_prefix: str,
    content_of: Callable[[PendingMessage], str] = lambda pm: pm.content,
    on_rollback: Callable[[int], None] | None = None,
) -> bool:
    """Append ``pending`` as user rows to *session* (and optionally
    *transcript_builder*), persist, and roll back + re-queue if the
    persist silently failed.

    Used by both **mid-turn** drain (MCP tool boundaries; pass a real
    ``transcript_builder`` so the entries become additional user turns
    in the conversation flow) and **turn-start** drain (pass ``None``;
    the transcript already gets one entry for the whole turn at
    turn-end via ``append_user(combined_current_message)`` — appending
    each pending here as well would triple-count them in the next
    turn's ``--resume`` context).

    Differs across baseline/SDK paths only in (a) how the displayed
    string is derived from a ``PendingMessage`` and (b) what extra
    per-path state (e.g. ``openai_messages``) needs trimming on
    rollback.  Those variance points are exposed as ``content_of`` and
    ``on_rollback``.

    Flow:
      1. Snapshot transcript (if any) + record the session.messages length.
      2. Append one user row per pending message; mirror to the
         transcript only when *transcript_builder* is provided.
      3. ``persist_session_safe`` — swallowed errors mean no sequences get
         back-filled, which we use as the failure signal.
      4. If any newly-appended row has ``sequence is None`` → rollback:
         delete the appended rows, restore the transcript snapshot (if
         any), call ``on_rollback(anchor)`` for the caller's own state,
         then restore the drained batch ahead of newer arrivals without
         applying the admission cap to already accepted messages.

    Returns ``True`` when the rows were persisted with sequences, ``False``
    when the rollback path fired.  Callers can use this to decide whether
    to log success or continue a retry loop.
    """
    if not pending:
        return True

    session_anchor = len(session.messages)
    transcript_snapshot = (
        transcript_builder.snapshot() if transcript_builder is not None else None
    )

    try:
        rows = await reconcile_pending_rows(session, pending, content_of)
        existing = {
            message.id: i for i, message in enumerate(session.messages) if message.id
        }
        pending_by_id: dict[str, PendingMessage] = {}
        for message in pending:
            pending_by_id.setdefault(message.id, message)
        for row in rows:
            if row.id in existing:
                if row.sequence is not None:
                    session.messages[existing[row.id]] = row
                continue
            session.messages.append(row)
            if transcript_builder is not None:
                source = pending_by_id.get(row.id or "")
                image = source.model_image if source is not None else None
                content = row.content or ""
                transcript_builder.append_user(
                    content=(
                        [{"type": "text", "text": content}, image.anthropic()]
                        if image is not None
                        else content
                    )
                )

        # ``persist_session_safe`` may return a ``model_copy`` of *session* (e.g.
        # when ``upsert_chat_session`` patches a concurrently-updated title).
        # Do NOT reassign the caller's reference — the caller already pushed the
        # rows into its own ``session.messages`` above, and rollback below MUST
        # delete from that same list.  Inspect the returned object only to learn
        # whether sequences were back-filled; if so, copy them onto the caller's
        # objects so the session stays internally consistent for downstream
        # ``append_and_save_message`` calls.
        persisted = await persist_session_safe(session, log_prefix)
        persisted_tail = persisted.messages[session_anchor:]
        if len(persisted_tail) == len(session.messages) - session_anchor and all(
            m.sequence is not None for m in persisted_tail
        ):
            for caller_msg, persisted_msg in zip(
                session.messages[session_anchor:], persisted_tail
            ):
                caller_msg.sequence = persisted_msg.sequence
        pending_ids = {message.id for message in pending}
        if any(m.sequence is None for m in session.messages if m.id in pending_ids):
            logger.warning(
                "%s Mid-turn follow-up persist did not back-fill sequences; "
                "rolling back %d row(s) and re-queueing into the primary buffer",
                log_prefix,
                len(pending),
            )
            del session.messages[session_anchor:]
            if transcript_builder is not None and transcript_snapshot is not None:
                transcript_builder.restore(transcript_snapshot)
            if on_rollback is not None:
                on_rollback(session_anchor)
            try:
                await restore_pending_messages(session.session_id, pending)
            except Exception:
                logger.exception(
                    "%s Failed to re-queue mid-turn follow-up on rollback", log_prefix
                )
            return False

        logger.info(
            "%s Persisted %d mid-turn follow-up user row(s)",
            log_prefix,
            len(pending),
        )
        return True
    except BaseException:
        del session.messages[session_anchor:]
        if transcript_builder is not None and transcript_snapshot is not None:
            transcript_builder.restore(transcript_snapshot)
        try:
            await finish_despite_cancellation(
                asyncio.ensure_future(
                    restore_pending_messages(session.session_id, pending)
                )
            )
        except Exception:
            logger.exception(
                f"{log_prefix} Failed to recover interrupted pending persistence"
            )
        if on_rollback is not None:
            on_rollback(session_anchor)
        raise


async def persist_unfolded_rows(
    session: "ChatSession | None",
    pending: list[PendingMessage],
    *,
    log_prefix: str,
) -> None:
    """Save rows a turn took but ended before folding in, such as results of
    approved calls whose approvals it spent. Empties *pending*, so only the
    first of several exits saves, and never raises over the turn's own error."""
    if not pending or session is None:
        return
    saving = list(pending)
    pending.clear()
    try:
        if any(message.model_image is not None for message in saving):
            # No model transcript exists yet to retain the pixels. Requeue the
            # whole batch so the next turn receives its images and order intact.
            await restore_pending_messages(session.session_id, saving)
            return
        await persist_pending_as_user_rows(session, None, saving, log_prefix=log_prefix)
    except Exception:
        logger.warning(
            f"{log_prefix} Could not save {len(saving)} unfolded row(s)",
            exc_info=True,
        )


def drained_rows_entry(
    pending: list[PendingMessage],
    content_of: Callable[[PendingMessage], str] = lambda pm: pm.content,
) -> StreamPendingDrained:
    """The stream entry for the user rows ``persist_pending_as_user_rows``
    landed: one message per row, with the row's own content and metadata."""
    return StreamPendingDrained(
        drainedCount=len(pending),
        messages=[
            StreamPendingDrainedMessage(
                id=pm.id, content=content_of(pm), metadata=pm.metadata or None
            )
            for pm in pending
        ],
    )
