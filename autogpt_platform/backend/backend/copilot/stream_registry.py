"""Stream registry for managing reconnectable SSE streams.

This module provides a registry for tracking active streaming sessions and their
messages. It uses Redis for all state management (no in-memory state), making
pods stateless and horizontally scalable.

Architecture:
- Redis Stream: Persists all messages for replay and real-time delivery
- Redis Hash: Session metadata (status, session_id, etc.)

Subscribers:
1. Replay missed messages from Redis Stream (XREAD)
2. Listen for live updates via blocking XREAD
3. No in-memory state required on the subscribing pod
"""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, Coroutine, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

import orjson
from pydantic import BaseModel, ValidationError
from redis.exceptions import RedisError, ResponseError

from backend.api.model import CopilotCompletionPayload, CopilotRefreshPayload
from backend.copilot import after_turn
from backend.copilot.active_turns import release_turn_slot
from backend.copilot.stream_terminal import (
    TurnTerminal,
    recover_terminal_error,
    terminal_key,
)
from backend.copilot.turn_queue import dispatch_next_for_user
from backend.data.db_accessors import chat_db
from backend.data.notification_bus import (
    AsyncRedisNotificationEventBus,
    NotificationEvent,
)
from backend.data.redis_client import AsyncRedisClient, get_redis_async
from backend.data.redis_helpers import (
    as_str,
    hash_compare_and_delete,
    hash_compare_and_set,
)
from backend.util import tracing

from .config import ChatConfig
from .constants import CANCELLED_MESSAGE, STREAM_LOCK_PREFIX
from .dream_events import StreamDreamOperations
from .executor.utils import COPILOT_CONSUMER_TIMEOUT_SECONDS, get_session_lock_key
from .response_model import (
    ResponseType,
    StreamBaseResponse,
    StreamCheckpoint,
    StreamCompactionProgress,
    StreamError,
    StreamFinish,
    StreamFinishStep,
    StreamFollowUpQueued,
    StreamHeartbeat,
    StreamModeChanged,
    StreamPendingDrained,
    StreamProviderFailure,
    StreamReasoningDelta,
    StreamReasoningEnd,
    StreamReasoningStart,
    StreamRecoveredError,
    StreamStart,
    StreamStartStep,
    StreamStatus,
    StreamTextDelta,
    StreamTextEnd,
    StreamTextStart,
    StreamToolDisplayAvailable,
    StreamToolInputAvailable,
    StreamToolInputStart,
    StreamToolOutputAvailable,
    StreamTurnPaused,
    StreamUsage,
)

logger = logging.getLogger(__name__)

# Session meta field: "1" once the turn ended because the person stopped it.
CANCELLED_FIELD = "cancelled"
# Set on a running turn's meta by the user's Stop to a unix time: until then the
# pending-message gate refuses its follow-ups, so a message sent after Stop
# starts the next turn.
STOP_HOLD_FIELD = "stop_held_until"
# A turn that ends sooner than this after it started is never trimmed: a reader
# that subscribes as the turn starts (the send's own response, a bot, a parent
# waiting on a subtask) can get there after a quick turn has already ended.
WHOLE_STREAM_SECONDS = 60
config = ChatConfig()
_notification_bus = AsyncRedisNotificationEventBus()

StreamEntries = list[tuple[str, list[tuple[str, dict[str, str]]]]]
StreamEntry = tuple[str | None, StreamBaseResponse]
"""A chunk and its SSE id ``<turn_id>:<entry_id>``; None for one the registry
made up (a heartbeat, or the end of a stream that stopped without a finish)."""


def _as_text(value: bytes | str | None) -> str:
    return as_str(value) or ""


def _stream_entries(
    messages: Mapping[Any, Any] | Iterable[Any] | None,
) -> StreamEntries:
    """Normalise an XREAD result to ``[(stream, [(id, {field: value})])]``.

    RESP2 answers with a list of ``(stream, entries)`` pairs and RESP3 with a
    ``{stream: entries}`` mapping; the client here decodes responses, but the
    library types still allow ``bytes`` and ``None``, so every id, field and
    value is coerced to ``str`` once, up front.
    """
    if not messages:
        return []
    pairs = messages.items() if isinstance(messages, Mapping) else messages
    entries: StreamEntries = []
    for stream, raw_entries in pairs:
        decoded: list[tuple[str, dict[str, str]]] = []
        for msg_id, fields in raw_entries or ():
            decoded.append(
                (
                    _as_text(msg_id),
                    {_as_text(k): _as_text(v) for k, v in (fields or {}).items()},
                )
            )
        entries.append((_as_text(stream), decoded))
    return entries


# Track background tasks for this pod (just the asyncio.Task reference, not subscribers)
_local_sessions: dict[str, asyncio.Task] = {}

# Track listener tasks per subscriber queue for cleanup
# Maps queue id() to (session_id, asyncio.Task) for proper cleanup on unsubscribe
_listener_sessions: dict[int, tuple[str, asyncio.Task]] = {}

# Timeout for putting chunks into subscriber queues (seconds)
# If the queue is full and doesn't drain within this time, send an overflow error
QUEUE_PUT_TIMEOUT = 5.0


class TurnCheckpoint(BaseModel):
    """Where a turn's last ``data-checkpoint`` sits in its stream."""

    entry_id: str
    rows: int
    sequence: int


class TurnStreamGone(Exception):
    """The turn's stream expired, or the turn is not this user's session's."""


class TurnStreamTrimmed(Exception):
    """Entries after the cursor were trimmed away; resume from ``checkpoint``."""

    def __init__(self, checkpoint: TurnCheckpoint | None):
        super().__init__("entries after the cursor were trimmed")
        self.checkpoint = checkpoint


@dataclass
class ActiveSession:
    """Represents an active streaming session (metadata only, no in-memory queues)."""

    session_id: str
    user_id: str | None
    tool_call_id: str
    tool_name: str
    turn_id: str = ""
    blocking: bool = False  # If True, HTTP request is waiting for completion
    status: Literal["running", "completed", "failed"] = "running"
    stop_held_until: float = 0.0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    # The person pressed Stop; a stopped turn still reads as "failed".
    cancelled: bool = False
    checkpoint: TurnCheckpoint | None = None
    # Who sent the turn's message, when that isn't ``user_id``: in a
    # multiplayer chat the turn runs as its sender while ``user_id`` stays
    # the creator whose running slot it holds.
    actor_user_id: str | None = None

    @property
    def sender_id(self) -> str | None:
        return self.actor_user_id or self.user_id


def _get_session_meta_key(session_id: str) -> str:
    """Get Redis key for session metadata (keyed by session_id).

    Hash-tag braces colocate this key with ``pending_messages._buffer_key``
    on the same Redis Cluster slot — the gated-rpush Lua script touches both
    keys atomically and would CROSSSLOT-fail if they hashed to different
    shards.
    """
    return f"{config.session_meta_prefix}{{{session_id}}}"


def get_session_meta_key(session_id: str) -> str:
    """Get Redis key for session metadata (keyed by session_id)."""
    return _get_session_meta_key(session_id)


def _get_turn_stream_key(turn_id: str) -> str:
    """Get Redis key for turn message stream (keyed by turn_id for per-turn isolation)."""
    return f"{config.turn_stream_prefix}{turn_id}"


def get_turn_terminal_key(session_id: str, turn_id: str) -> str:
    """Redis key of the record ``mark_session_completed`` writes as it ends a turn."""
    return terminal_key(_get_session_meta_key(session_id), turn_id)


def _get_turn_meta_key(turn_id: str) -> str:
    """The turn's own hash: its ``session_id`` and last ``checkpoint``.

    Per turn rather than in the session meta, which the next turn overwrites
    while this turn's stream is still readable.
    """
    return f"{config.turn_stream_prefix}{turn_id}:meta"


def _parse_session_meta(meta: dict[Any, Any], session_id: str = "") -> ActiveSession:
    """Parse a raw Redis hash into a typed ActiveSession.

    Centralises the ``meta.get(...)`` boilerplate so callers don't repeat it.
    ``session_id`` is used as a fallback for ``turn_id`` when the meta hash
    pre-dates the turn_id field (backward compat for in-flight sessions).
    """
    created_at = datetime.now(timezone.utc)
    created_at_raw = meta.get("created_at")
    if created_at_raw:
        try:
            created_at = datetime.fromisoformat(str(created_at_raw))
        except (ValueError, TypeError):
            pass

    return ActiveSession(
        session_id=meta.get("session_id", "") or session_id,
        user_id=meta.get("user_id", "") or None,
        tool_call_id=meta.get("tool_call_id", ""),
        tool_name=meta.get("tool_name", ""),
        turn_id=meta.get("turn_id", "") or session_id,
        blocking=meta.get("blocking") == "1",
        status=meta.get("status", "running"),  # type: ignore[arg-type]
        stop_held_until=float(meta.get(STOP_HOLD_FIELD) or 0),
        actor_user_id=meta.get("actor_user_id", "") or None,
        created_at=created_at,
        cancelled=meta.get(CANCELLED_FIELD) == "1",
    )


async def create_session(
    session_id: str,
    user_id: str | None,
    tool_call_id: str,
    tool_name: str,
    turn_id: str = "",
    blocking: bool = False,
    actor_user_id: str | None = None,
) -> ActiveSession:
    """Create a new streaming session in Redis (keyed by session_id).

    Args:
        session_id: Chat session ID (used as session identifier)
        user_id: User ID (may be None for anonymous)
        tool_call_id: Tool call ID from the LLM
        tool_name: Name of the tool being executed
        turn_id: Unique per-turn UUID for stream isolation
        blocking: If True, HTTP request is waiting for completion

    Returns:
        The created ActiveSession instance (metadata only)
    """
    start_time = time.perf_counter()

    # Build log metadata for structured logging
    log_meta = {
        "component": "StreamRegistry",
        "session_id": session_id,
    }
    if user_id:
        log_meta["user_id"] = user_id

    logger.info(
        f"[TIMING] create_session STARTED, session={session_id}, user={user_id}, turn_id={turn_id}",
        extra={"json_fields": log_meta},
    )

    # Create session
    session = ActiveSession(
        session_id=session_id,
        user_id=user_id,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        turn_id=turn_id,
        blocking=blocking,
        actor_user_id=actor_user_id,
    )

    # Store metadata in Redis
    redis_start = time.perf_counter()
    redis = await get_redis_async()
    redis_time = (time.perf_counter() - redis_start) * 1000
    logger.info(
        f"[TIMING] get_redis_async took {redis_time:.1f}ms",
        extra={"json_fields": {**log_meta, "duration_ms": redis_time}},
    )

    meta_key = _get_session_meta_key(session_id)
    # No need to delete old stream — each turn_id is a fresh UUID

    hset_start = time.perf_counter()
    await redis.hset(  # type: ignore[misc]
        meta_key,
        mapping={
            "session_id": session_id,
            "user_id": user_id or "",
            "actor_user_id": actor_user_id or "",
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "turn_id": turn_id,
            "blocking": "1" if blocking else "0",
            "status": session.status,
            STOP_HOLD_FIELD: "",
            "error_message": "",
            "error_code": "",
            CANCELLED_FIELD: "",
            "created_at": session.created_at.isoformat(),
        },
    )
    hset_time = (time.perf_counter() - hset_start) * 1000
    logger.info(
        f"[TIMING] redis.hset took {hset_time:.1f}ms",
        extra={"json_fields": {**log_meta, "duration_ms": hset_time}},
    )

    await redis.expire(meta_key, config.stream_ttl)
    if turn_id:
        await _write_turn_meta(redis, turn_id, "session_id", session_id)

    total_time = (time.perf_counter() - start_time) * 1000
    logger.info(
        f"[TIMING] create_session COMPLETED in {total_time:.1f}ms; session={session_id}",
        extra={"json_fields": {**log_meta, "total_time_ms": total_time}},
    )

    return session


_meta_ttl_refresh_at: dict[str, float] = {}
"""Tracks the last time the session meta key TTL was refreshed.

Used by `publish_chunk` to avoid refreshing on every single chunk
(expensive). Refreshes at most once every 60 seconds per session.
"""

_META_TTL_REFRESH_INTERVAL = 60  # seconds


async def delete_session_meta(session_id: str, *, turn_id: str) -> None:
    """Delete a session's Redis meta entry — used by the dispatcher's
    rollback path when ``create_session`` succeeded but the subsequent
    RabbitMQ enqueue failed.  Without this, the session sits with
    ``status='running'`` in Redis until TTL and ``is_turn_in_flight``
    keeps reporting True even though no executor will pick the turn up.
    The turn-ID fence preserves a successor that registered during rollback.

    Best-effort: a Redis error here only delays the cleanup to TTL
    expiry, which is the same window we had before this helper existed.
    """
    try:
        redis = await get_redis_async()
        await hash_compare_and_delete(
            redis, _get_session_meta_key(session_id), "turn_id", expected=turn_id
        )
    except RedisError as exc:
        logger.warning(
            "delete_session_meta: redis cleanup failed for session=%s: %s",
            session_id,
            exc,
        )


async def publish_chunk(
    turn_id: str,
    chunk: StreamBaseResponse,
    *,
    session_id: str | None = None,
) -> str:
    """Publish a chunk to Redis Stream.

    All delivery is via Redis Streams - no in-memory state.

    A turn publishes every chunk it streams, so these Redis calls are kept
    off the turn's Sentry transaction, which would otherwise outgrow the
    SDK's span limit.

    Args:
        turn_id: Turn ID (per-turn UUID) identifying the stream
        chunk: The stream response chunk to publish
        session_id: Chat session ID — when provided, the session meta key
            TTL is refreshed periodically to prevent expiration during
            long-running turns (see SECRT-2178).

    Returns:
        The Redis Stream message ID
    """
    with tracing.suppress_child_spans():
        return await _publish_chunk(turn_id, chunk, session_id=session_id)


async def _publish_chunk(
    turn_id: str,
    chunk: StreamBaseResponse,
    *,
    session_id: str | None,
) -> str:
    start_time = time.perf_counter()
    chunk_type = type(chunk).__name__
    chunk_json = chunk.model_dump_json()
    message_id = "0-0"

    # Build log metadata
    log_meta = {
        "component": "StreamRegistry",
        "turn_id": turn_id,
        "chunk_type": chunk_type,
    }

    try:
        redis = await get_redis_async()
        stream_key = _get_turn_stream_key(turn_id)

        # Never trimmed while the turn runs: a resume must find whole blocks.
        # ``mark_session_completed`` trims it to the last checkpoint.
        xadd_start = time.perf_counter()
        raw_id = await redis.xadd(stream_key, {"data": chunk_json})
        xadd_time = (time.perf_counter() - xadd_start) * 1000
        message_id = raw_id if isinstance(raw_id, str) else raw_id.decode()
        if isinstance(chunk, StreamCheckpoint):
            record = TurnCheckpoint(
                entry_id=message_id, rows=chunk.rows, sequence=chunk.sequence
            )
            await _write_turn_meta(
                redis, turn_id, "checkpoint", record.model_dump_json()
            )

        # Set TTL on stream to match session metadata TTL
        await redis.expire(stream_key, config.stream_ttl)

        # Periodically refresh session-related TTLs so they don't expire
        # during long-running turns. Without this, turns exceeding stream_ttl
        # (default 1h) lose their "running" status and stream data, making
        # the session invisible to the resume endpoint (empty on page reload).
        # Both meta key AND stream key are refreshed: the stream key's expire
        # above only fires when publish_chunk is called, but during long
        # sub-agent gaps (task_progress events don't produce chunks), neither
        # key gets refreshed.
        if session_id:
            now = time.perf_counter()
            last_refresh = _meta_ttl_refresh_at.get(session_id, 0)
            if now - last_refresh >= _META_TTL_REFRESH_INTERVAL:
                meta_key = _get_session_meta_key(session_id)
                await redis.expire(meta_key, config.stream_ttl)
                await redis.expire(stream_key, config.stream_ttl)
                await redis.expire(_get_turn_meta_key(turn_id), config.stream_ttl)
                _meta_ttl_refresh_at[session_id] = now

        total_time = (time.perf_counter() - start_time) * 1000
        # Only log timing for significant chunks or slow operations
        if (
            chunk_type
            in (
                "StreamStart",
                "StreamFinish",
                "StreamTextStart",
                "StreamTextEnd",
                "StreamToolInputAvailable",
                "StreamToolOutputAvailable",
            )
            or total_time > 50
        ):
            logger.info(
                f"[TIMING] publish_chunk {chunk_type} in {total_time:.1f}ms (xadd={xadd_time:.1f}ms)",
                extra={
                    "json_fields": {
                        **log_meta,
                        "total_time_ms": total_time,
                        "xadd_time_ms": xadd_time,
                        "message_id": message_id,
                    }
                },
            )
    except Exception as e:
        elapsed = (time.perf_counter() - start_time) * 1000
        logger.error(
            f"[TIMING] Failed to publish chunk {chunk_type} after {elapsed:.1f}ms: {e}",
            extra={"json_fields": {**log_meta, "elapsed_ms": elapsed, "error": str(e)}},
            exc_info=True,
        )

    return message_id


async def _write_turn_meta(redis: Any, turn_id: str, field: str, value: str) -> None:
    key = _get_turn_meta_key(turn_id)
    await redis.hset(key, field, value)
    await redis.expire(key, config.stream_ttl)


async def stream_and_publish(
    session_id: str,
    turn_id: str,
    stream: AsyncGenerator[StreamBaseResponse, None],
) -> AsyncGenerator[StreamBaseResponse, None]:
    """Wrap an async stream iterator with registry publishing.

    Publishes each chunk to the stream registry for frontend SSE consumption,
    skipping ``StreamFinish`` and ``StreamError`` (which are published by
    :func:`mark_session_completed`).

    This is a pass-through: every event from *stream* is yielded unchanged so
    the caller can still consume and aggregate them.  The caller is responsible
    for calling :func:`create_session` before and :func:`mark_session_completed`
    after iterating.

    Args:
        session_id: Chat session ID (for logging only).
        turn_id: Turn UUID that identifies the Redis stream to publish to.
            If empty, publishing is silently skipped (graceful degradation).
        stream: The underlying async iterator of stream events.

    Yields:
        Every event from *stream*, unchanged.
    """
    publish_failed_once = False

    # async-for does not close an iterator on GeneratorExit; forward close
    # to ``stream`` explicitly so its own cleanup (stream lock, persist)
    # runs deterministically instead of waiting for GC.
    try:
        async for event in stream:
            if turn_id and not isinstance(event, (StreamFinish, StreamError)):
                try:
                    await publish_chunk(turn_id, event, session_id=session_id)
                except (RedisError, ConnectionError, OSError):
                    # Full stack trace on the first failure; terser lines
                    # for the rest so subsequent failures don't flood logs
                    # while still being visible at WARNING.
                    if not publish_failed_once:
                        publish_failed_once = True
                        logger.warning(
                            "[stream_and_publish] Failed to publish chunk %s for %s",
                            type(event).__name__,
                            session_id[:12],
                            exc_info=True,
                        )
                    else:
                        logger.warning(
                            "[stream_and_publish] Failed to publish chunk %s for %s",
                            type(event).__name__,
                            session_id[:12],
                        )
            yield event
    finally:
        await stream.aclose()


async def subscribe_to_session(
    session_id: str,
    user_id: str | None,
    last_message_id: str = "0-0",
    *,
    include_suppressed_errors: bool = False,
    shared: bool = False,
) -> asyncio.Queue[StreamEntry] | None:
    """Subscribe to the session's current turn, replaying every stored entry
    after ``last_message_id`` and then following the live ones.

    Returns None if the session is not found or the user does not own it. A
    turn that is no longer running ends with a made-up ``StreamFinish`` unless
    its stored tail holds the real one. Internal outcome waiters can opt into
    suppressed failures; public subscribers keep explicit Stop quiet.
    """
    start_time = time.perf_counter()
    log_meta = {"component": "StreamRegistry", "session_id": session_id}
    if user_id:
        log_meta["user_id"] = user_id

    redis = await get_redis_async()
    meta = await _read_meta_with_retry(redis, session_id, log_meta)
    if not meta or not _owned_by(meta, user_id, log_meta, shared):
        return None

    session = _parse_session_meta(meta, session_id)
    queue: asyncio.Queue[StreamEntry] = asyncio.Queue()
    last_id, finished, error_delivered = await _replay(
        redis,
        session.turn_id,
        last_message_id,
        queue,
        session_id=session_id,
        include_suppressed_errors=include_suppressed_errors,
    )
    if session.status == "running" and not finished:
        _start_listener(
            session_id,
            queue,
            last_id,
            log_meta,
            session.turn_id,
            error_delivered=error_delivered,
            include_suppressed_errors=include_suppressed_errors,
        )
    elif not finished:
        if not error_delivered and (
            error := await _recover_terminal_error(
                redis,
                session_id,
                session.turn_id,
                last_message_id,
                include_suppressed_errors=include_suppressed_errors,
            )
        ):
            queue.put_nowait((None, error))
        queue.put_nowait((None, StreamFinish()))

    total_time = (time.perf_counter() - start_time) * 1000
    logger.info(
        f"[TIMING] subscribe_to_session COMPLETED in {total_time:.1f}ms; "
        f"session={session_id}, status={session.status}, "
        f"n_messages_replayed={queue.qsize()}, last_id={last_id}",
        extra={"json_fields": {**log_meta, "total_time_ms": total_time}},
    )
    return queue


async def subscribe_to_turn(
    session_id: str,
    user_id: str | None,
    turn_id: str,
    after: str,
    *,
    shared: bool = False,
) -> asyncio.Queue[StreamEntry]:
    """Every stored entry of ``turn_id`` after the cursor ``after``, then its
    live ones while it runs.

    Missing terminal errors are recovered without a cursor, before the finish.
    A missing finish is replaced by ``(None, StreamFinish())``, an end marker.
    Raises ``TurnStreamGone`` or ``TurnStreamTrimmed``.
    """
    log_meta = {"component": "StreamRegistry", "session_id": session_id}
    redis: Any = await get_redis_async()
    meta = await redis.hgetall(_get_session_meta_key(session_id))
    if not meta or not _owned_by(meta, user_id, log_meta, shared):
        raise TurnStreamGone()
    active = _parse_session_meta(meta, session_id)
    if active.turn_id != turn_id:
        turn_meta = await redis.hgetall(_get_turn_meta_key(turn_id))
        if turn_meta.get("session_id") != session_id:
            raise TurnStreamGone()
    running = active.turn_id == turn_id and active.status == "running"

    try:
        info = await redis.xinfo_stream(_get_turn_stream_key(turn_id))
    except ResponseError:
        if not running:
            raise TurnStreamGone()
        info = None
    # Only whole prefixes are ever trimmed, so the gap is everything before
    # the first entry; that entry is the checkpoint the trim kept.
    if info and info["entries-added"] > info["length"] and info["first-entry"]:
        first_id, first_fields = info["first-entry"]
        if _stream_id(after) < _stream_id(first_id):
            raise TurnStreamTrimmed(_as_checkpoint(first_id, first_fields))

    queue: asyncio.Queue[StreamEntry] = asyncio.Queue()
    last_id, finished, error_delivered = await _replay(
        redis, turn_id, after, queue, session_id=session_id
    )
    if not finished:
        # Also for a turn already marked done: its finish lands just after.
        _start_listener(
            session_id,
            queue,
            last_id,
            log_meta,
            turn_id,
            error_delivered=error_delivered,
        )
    return queue


def sse_frame(entry: StreamEntry) -> str:
    """The SSE frame for a queued entry, with its id on the data line.

    A comment frame (heartbeat, usage) gets no id: SSE parsers drop the id of
    a frame that carries no data.
    """
    frame_id, chunk = entry
    sse = chunk.to_sse()
    if frame_id is None or not sse.startswith("data:"):
        return sse
    return f"id: {frame_id}\n{sse}"


async def _read_meta_with_retry(
    redis: Any, session_id: str, log_meta: dict[str, Any]
) -> dict[Any, Any]:
    # A duplicate request can subscribe before the original request's
    # create_session hset lands; 3 × 100 ms covers that window.
    meta_key = _get_session_meta_key(session_id)
    meta: dict[Any, Any] = await redis.hgetall(meta_key)
    for attempt in range(3):
        if meta:
            return meta
        logger.warning(
            f"[TIMING] Session not found (attempt {attempt + 1}/3), retrying after 100ms",
            extra={"json_fields": {**log_meta, "attempt": attempt + 1}},
        )
        await asyncio.sleep(0.1)
        meta = await redis.hgetall(meta_key)
    if not meta:
        logger.info(
            "[TIMING] Session still not found in Redis after 3 retries",
            extra={
                "json_fields": {**log_meta, "reason": "session_not_found_after_retry"}
            },
        )
    return meta


def _owned_by(
    meta: dict[Any, Any],
    user_id: str | None,
    log_meta: dict[str, Any],
    shared: bool = False,
) -> bool:
    """Whether *user_id* may follow the session's turn. ``shared`` is the
    caller's word that it already checked this person is in the multiplayer
    chat, whose turns run as whichever of its people sent them."""
    if shared:
        return True
    owner = meta.get("user_id", "") or None
    if owner and owner != user_id:
        logger.warning(
            f"[TIMING] Access denied: user {user_id} tried to access session owned by {owner}",
            extra={"json_fields": {**log_meta, "reason": "access_denied"}},
        )
        return False
    return True


async def _replay(
    redis: Any,
    turn_id: str,
    after: str,
    queue: asyncio.Queue[StreamEntry],
    *,
    session_id: str = "",
    include_suppressed_errors: bool = False,
) -> tuple[str, bool, bool]:
    """Queue every stored entry after ``after``, in batches of
    ``stream_replay_count``; returns the last id and whether the turn's
    finish and error were among them."""
    stream_key = _get_turn_stream_key(turn_id)
    last_id, finished, error_delivered = after, False, False
    while True:
        batch = [
            entry
            for _, entries in _stream_entries(
                await redis.xread(
                    {stream_key: last_id}, count=config.stream_replay_count
                )
            )
            for entry in entries
        ]
        for entry_id, fields in batch:
            last_id = entry_id
            chunk = _chunk_from_fields(fields)
            if chunk is not None:
                if (
                    session_id
                    and isinstance(chunk, StreamFinish)
                    and not error_delivered
                ) and (
                    error := await _recover_terminal_error(
                        redis,
                        session_id,
                        turn_id,
                        after,
                        include_suppressed_errors=include_suppressed_errors,
                    )
                ):
                    queue.put_nowait((None, error))
                    error_delivered = True
                queue.put_nowait((f"{turn_id}:{entry_id}", chunk))
                error_delivered |= isinstance(chunk, StreamError)
                finished = finished or isinstance(chunk, StreamFinish)
        if len(batch) < config.stream_replay_count:
            return last_id, finished, error_delivered


def _start_listener(
    session_id: str,
    queue: asyncio.Queue[StreamEntry],
    last_id: str,
    log_meta: dict[str, Any],
    turn_id: str,
    *,
    error_delivered: bool = False,
    include_suppressed_errors: bool = False,
) -> None:
    listener_task = asyncio.create_task(
        _without_child_spans(
            _stream_listener(
                session_id,
                queue,
                last_id,
                log_meta,
                turn_id,
                error_delivered=error_delivered,
                include_suppressed_errors=include_suppressed_errors,
            )
        )
    )
    _listener_sessions[id(queue)] = (session_id, listener_task)


async def _without_child_spans(listener: Coroutine[Any, Any, None]) -> None:
    """Run a listener off its subscriber's Sentry transaction. It polls Redis
    for as long as the turn streams, which would outgrow the SDK's span limit
    on the ``/stream`` request relaying a long turn."""
    with tracing.suppress_child_spans():
        await listener


def _chunk_from_fields(fields: dict[str, str]) -> StreamBaseResponse | None:
    if "data" not in fields:
        return None
    try:
        return _reconstruct_chunk(orjson.loads(fields["data"]))
    except orjson.JSONDecodeError as e:
        logger.warning(f"Failed to decode stream entry: {e}")
        return None


def _as_checkpoint(entry_id: str, fields: dict[str, str]) -> TurnCheckpoint | None:
    chunk = _chunk_from_fields(fields)
    if not isinstance(chunk, StreamCheckpoint):
        return None
    return TurnCheckpoint(entry_id=entry_id, rows=chunk.rows, sequence=chunk.sequence)


def _stream_id(entry_id: str) -> tuple[int, int]:
    ms, _, seq = entry_id.partition("-")
    return int(ms), int(seq or 0)


async def _recover_terminal_error(
    redis: AsyncRedisClient,
    session_id: str,
    turn_id: str,
    after: str,
    *,
    include_suppressed_errors: bool = False,
) -> StreamRecoveredError | None:
    return await recover_terminal_error(
        redis,
        _get_session_meta_key(session_id),
        _get_turn_stream_key(turn_id),
        turn_id,
        after,
        replay_count=config.stream_replay_count,
        parse_chunk=_chunk_from_fields,
        include_suppressed_errors=include_suppressed_errors,
    )


async def _stream_listener(
    session_id: str,
    subscriber_queue: asyncio.Queue[StreamEntry],
    last_replayed_id: str,
    log_meta: dict | None = None,
    turn_id: str = "",
    *,
    error_delivered: bool = False,
    include_suppressed_errors: bool = False,
) -> None:
    """Listen to Redis Stream for new messages using blocking XREAD.

    This approach avoids the duplicate message issue that can occur with pub/sub
    when messages are published during the gap between replay and subscription.

    Args:
        session_id: Session ID to listen for
        subscriber_queue: Queue to deliver messages to
        last_replayed_id: Last message ID from replay (continue from here)
        log_meta: Structured logging metadata
        turn_id: Per-turn UUID for stream key resolution
    """
    start_time = time.perf_counter()

    # Use provided log_meta or build minimal one
    if log_meta is None:
        log_meta = {"component": "StreamRegistry", "session_id": session_id}

    logger.info(
        f"[TIMING] _stream_listener STARTED, session={session_id}, last_id={last_replayed_id}",
        extra={"json_fields": {**log_meta, "last_replayed_id": last_replayed_id}},
    )

    queue_id = id(subscriber_queue)
    # Track the last successfully delivered message ID for recovery hints
    last_delivered_id = last_replayed_id
    messages_delivered = 0
    first_message_time = None
    xread_count = 0

    try:
        redis: Any = await get_redis_async()
        stream_key = _get_turn_stream_key(turn_id)
        current_id = last_replayed_id

        while True:
            # Block for up to 5 seconds waiting for new messages
            # This allows periodic checking if session is still running
            # Short timeout prevents frontend timeout (12s) while waiting for heartbeats (15s)
            xread_start = time.perf_counter()
            xread_count += 1
            entries = _stream_entries(
                await redis.xread({stream_key: current_id}, block=5000, count=100)
            )
            xread_time = (time.perf_counter() - xread_start) * 1000

            if entries:
                msg_count = sum(len(msgs) for _, msgs in entries)
                logger.info(
                    f"[TIMING] xread #{xread_count} returned {msg_count} messages in {xread_time:.1f}ms",
                    extra={
                        "json_fields": {
                            **log_meta,
                            "xread_count": xread_count,
                            "n_messages": msg_count,
                            "duration_ms": xread_time,
                        }
                    },
                )
            elif xread_time > 1000:
                # Only log timeouts (30s blocking)
                logger.info(
                    f"[TIMING] xread #{xread_count} timeout after {xread_time:.1f}ms",
                    extra={
                        "json_fields": {
                            **log_meta,
                            "xread_count": xread_count,
                            "duration_ms": xread_time,
                            "reason": "timeout",
                        }
                    },
                )

            if not entries:
                # Timeout - stop once the meta is gone (TTL), not running, or
                # names a later turn.
                status, meta_turn_id = await redis.hmget(
                    _get_session_meta_key(session_id), ["status", "turn_id"]
                )
                status, meta_turn_id = _as_text(status), _as_text(meta_turn_id)
                if status != "running" or (meta_turn_id and meta_turn_id != turn_id):
                    try:
                        if not error_delivered and (
                            error := await _recover_terminal_error(
                                redis,
                                session_id,
                                turn_id,
                                last_replayed_id,
                                include_suppressed_errors=include_suppressed_errors,
                            )
                        ):
                            await asyncio.wait_for(
                                subscriber_queue.put((None, error)),
                                timeout=QUEUE_PUT_TIMEOUT,
                            )
                        await asyncio.wait_for(
                            subscriber_queue.put((None, StreamFinish())),
                            timeout=QUEUE_PUT_TIMEOUT,
                        )
                    except asyncio.TimeoutError:
                        logger.warning(
                            f"Timeout delivering finish event for session {session_id}"
                        )
                    break
                # Session still running - send heartbeat to keep connection alive
                # This prevents frontend timeout (12s) during long-running operations
                try:
                    await asyncio.wait_for(
                        subscriber_queue.put((None, StreamHeartbeat())),
                        timeout=QUEUE_PUT_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        f"Timeout delivering heartbeat for session {session_id}"
                    )
                continue

            for _stream_name, stream_messages in entries:
                for msg_id, msg_data in stream_messages:
                    current_id = msg_id

                    try:
                        chunk = _chunk_from_fields(msg_data)
                        if chunk:
                            try:
                                if (
                                    isinstance(chunk, StreamFinish)
                                    and not error_delivered
                                ) and (
                                    error := await _recover_terminal_error(
                                        redis,
                                        session_id,
                                        turn_id,
                                        last_replayed_id,
                                        include_suppressed_errors=include_suppressed_errors,
                                    )
                                ):
                                    await asyncio.wait_for(
                                        subscriber_queue.put((None, error)),
                                        timeout=QUEUE_PUT_TIMEOUT,
                                    )
                                    error_delivered = True
                                await asyncio.wait_for(
                                    subscriber_queue.put(
                                        (f"{turn_id}:{msg_id}", chunk)
                                    ),
                                    timeout=QUEUE_PUT_TIMEOUT,
                                )
                                # Update last delivered ID on successful delivery
                                last_delivered_id = current_id
                                error_delivered |= isinstance(chunk, StreamError)
                                messages_delivered += 1
                                if first_message_time is None:
                                    first_message_time = time.perf_counter()
                                    elapsed = (first_message_time - start_time) * 1000
                                    logger.info(
                                        f"[TIMING] FIRST live message at {elapsed:.1f}ms, type={type(chunk).__name__}",
                                        extra={
                                            "json_fields": {
                                                **log_meta,
                                                "elapsed_ms": elapsed,
                                                "chunk_type": type(chunk).__name__,
                                            }
                                        },
                                    )
                            except asyncio.TimeoutError:
                                logger.warning(
                                    f"[TIMING] Subscriber queue full, delivery timed out after {QUEUE_PUT_TIMEOUT}s",
                                    extra={
                                        "json_fields": {
                                            **log_meta,
                                            "timeout_s": QUEUE_PUT_TIMEOUT,
                                            "reason": "queue_full",
                                        }
                                    },
                                )
                                # Send overflow error with recovery info
                                try:
                                    overflow_error = StreamError(
                                        errorText="Message delivery timeout - some messages may have been missed",
                                        code="QUEUE_OVERFLOW",
                                        details={
                                            "last_delivered_id": last_delivered_id,
                                            "recovery_hint": f"Reconnect with last_message_id={last_delivered_id}",
                                        },
                                    )
                                    subscriber_queue.put_nowait((None, overflow_error))
                                except asyncio.QueueFull:
                                    # Queue is completely stuck, nothing more we can do
                                    logger.error(
                                        f"Cannot deliver overflow error for session {session_id}, "
                                        "queue completely blocked"
                                    )

                            # Stop listening on finish
                            if isinstance(chunk, StreamFinish):
                                total_time = (time.perf_counter() - start_time) * 1000
                                logger.info(
                                    f"[TIMING] StreamFinish received in {total_time / 1000:.1f}s; delivered={messages_delivered}",
                                    extra={
                                        "json_fields": {
                                            **log_meta,
                                            "total_time_ms": total_time,
                                            "messages_delivered": messages_delivered,
                                        }
                                    },
                                )
                                return
                    except Exception as e:
                        logger.warning(
                            f"Error processing stream message: {e}",
                            extra={"json_fields": {**log_meta, "error": str(e)}},
                        )

    except asyncio.CancelledError:
        elapsed = (time.perf_counter() - start_time) * 1000
        logger.info(
            f"[TIMING] _stream_listener CANCELLED after {elapsed:.1f}ms, delivered={messages_delivered}",
            extra={
                "json_fields": {
                    **log_meta,
                    "elapsed_ms": elapsed,
                    "messages_delivered": messages_delivered,
                    "reason": "cancelled",
                }
            },
        )
        raise  # Re-raise to propagate cancellation
    except Exception as e:
        elapsed = (time.perf_counter() - start_time) * 1000
        logger.error(
            f"[TIMING] _stream_listener ERROR after {elapsed:.1f}ms: {e}",
            extra={"json_fields": {**log_meta, "elapsed_ms": elapsed, "error": str(e)}},
        )
        # On error, send finish to unblock subscriber
        try:
            await asyncio.wait_for(
                subscriber_queue.put((None, StreamFinish())),
                timeout=QUEUE_PUT_TIMEOUT,
            )
        except (asyncio.TimeoutError, asyncio.QueueFull):
            logger.warning(
                "Could not deliver finish event after error",
                extra={"json_fields": log_meta},
            )
    finally:
        # Clean up listener session mapping on exit
        total_time = (time.perf_counter() - start_time) * 1000
        logger.info(
            f"[TIMING] _stream_listener FINISHED in {total_time / 1000:.1f}s; session={session_id}, "
            f"delivered={messages_delivered}, xread_count={xread_count}",
            extra={
                "json_fields": {
                    **log_meta,
                    "total_time_ms": total_time,
                    "messages_delivered": messages_delivered,
                    "xread_count": xread_count,
                }
            },
        )
        _listener_sessions.pop(queue_id, None)


async def mark_session_completed(
    session_id: str,
    error_message: str | None = None,
    *,
    error_code: str | None = None,
    skip_error_publish: bool = False,
    turn_id: str = "",
    turn_origin: str | None = None,
    turn_saved: bool = False,
) -> bool:
    """Mark a session as completed, then publish StreamFinish.

    This is the SINGLE place that publishes StreamFinish to the turn stream.
    Services must NOT yield StreamFinish themselves — the processor intercepts
    it and calls this function instead, ensuring status is set before
    StreamFinish reaches the frontend.

    Uses atomic compare-and-swap via Lua script to prevent race conditions.
    Idempotent — calling multiple times is safe (returns False on no-op).

    Args:
        session_id: Session ID to mark as completed
        error_message: If provided, marks as "failed" and publishes a
            StreamError before StreamFinish. Otherwise marks as "completed".
        error_code: The machine-readable code of that error. Republished
            with it so the client can tell, say, a usage limit from a crash
            without matching on the message text.
        skip_error_publish: If True, still marks the session as "failed" but
            does NOT publish a StreamError event. Use this for a user-initiated
            cancel, which the frontend would otherwise render as "the assistant
            encountered an error", and when the error has already been
            published to the stream (e.g. via stream_and_publish).
        turn_id: The finishing turn. When given, a session whose meta already
            belongs to a later turn is left alone.
        turn_saved: The final database write completed before this notice.
        turn_origin: What started the turn, passed on with the completion
            notification so a phone push can skip turns nobody sent.

    Returns:
        True if session was newly marked completed, False if already completed/failed
    """
    status: Literal["completed", "failed"] = "failed" if error_message else "completed"
    redis = await get_redis_async()
    meta_key = _get_session_meta_key(session_id)

    # Resolve turn_id for publishing to the correct stream
    meta: dict[Any, Any] = await redis.hgetall(meta_key)  # type: ignore[misc]
    guard = ("turn_id", turn_id) if turn_id else None
    if not turn_id:
        turn_id = _parse_session_meta(meta, session_id).turn_id if meta else session_id

    # Atomic compare-and-swap: only update if status is "running". A turn's end
    # can wake the next one, so its late safety-net call must not close that.
    terminal_error = error_message if error_message and not skip_error_publish else ""
    terminal = TurnTerminal(
        turn_id=turn_id,
        status=status,
        error_message=terminal_error,
        error_code=error_code if terminal_error and error_code else "",
    )
    swapped = await hash_compare_and_set(
        redis,
        meta_key,
        "status",
        expected="running",
        new=status,
        guard=guard,
        updates={
            "error_message": terminal.error_message,
            "error_code": terminal.error_code,
            # A stop publishes no error, so the cause is kept on its own.
            CANCELLED_FIELD: "1" if error_message == CANCELLED_MESSAGE else "",
        },
        record=(
            get_turn_terminal_key(session_id, turn_id),
            terminal.model_dump_json(),
            config.stream_ttl,
        ),
    )

    # Clean up the in-memory TTL refresh tracker to prevent unbounded growth.
    _meta_ttl_refresh_at.pop(session_id, None)

    if not swapped:
        logger.debug(f"Session {session_id} already completed/failed, skipping")
        return False

    # Force-release the executor's cluster lock so the next enqueued turn can
    # acquire it immediately. The lock holder's on_run_done will also release
    # (idempotent delete); doing it here unblocks cases where the task hangs
    # past the cancel timeout or a pod crash leaves the lock orphaned.
    try:
        await redis.delete(get_session_lock_key(session_id))
    except RedisError as e:
        logger.warning(f"Failed to release cluster lock for session {session_id}: {e}")

    # Force-release the SDK-stream lock too. The SDK turn's finally block
    # normally releases it, but on cancel/force-complete the next user turn
    # can race ahead before that runs and hit stream_already_active. The
    # delete is idempotent with the SDK's own release.
    try:
        await redis.delete(f"{STREAM_LOCK_PREFIX}{session_id}")
    except RedisError as e:
        logger.warning(f"Failed to release stream lock for session {session_id}: {e}")

    # Release the per-user concurrent-turn slot now that this turn is no
    # longer in flight, and only after its locks: a turn admitted before then
    # meets this one's cluster lock on another pod, which drops it unrun.
    # ``meta`` may be an empty dict if the session's Redis key expired
    # between the ``hgetall`` above and the CAS that just succeeded — read
    # ``user_id`` directly so we don't skip the release on an
    # empty-but-not-None payload. ``user_id`` is empty for anonymous
    # sessions; ``release_turn_slot`` is a no-op then.
    user_id = meta.get("user_id") or ""
    if user_id:
        await release_turn_slot(user_id, session_id)

    # Promote the user's oldest queued turn (if any) AFTER the executor
    # cluster lock and SDK stream lock are cleared — otherwise the
    # promoted turn races against the just-finished turn's stale locks
    # and stalls until TTL. Best-effort: dispatcher errors are logged
    # inside turn_queue; we never let a queue hiccup break the
    # completion path.
    if user_id:
        try:
            await dispatch_next_for_user(user_id)
        except Exception as exc:
            logger.warning(
                "queue dispatch after session=%s completion failed: %s",
                session_id,
                exc,
            )

    # A card answered while this turn ran has nobody to start its turn but us,
    # an error included; only the user's own Stop leaves it for their next turn.
    # Not before this turn has left its executor, which would drop it unrun.
    if user_id and error_message != CANCELLED_MESSAGE:
        # Deferred: the gate reaches back here through pending_messages.
        from backend.copilot.gate.held import wake as wake_for_held_calls

        await after_turn.run_after_turn(
            turn_id, lambda: wake_for_held_calls(user_id, session_id)
        )

    if error_message and not skip_error_publish:
        try:
            await publish_chunk(
                turn_id, StreamError(errorText=error_message, code=error_code)
            )
        except Exception as e:
            logger.warning(
                f"Failed to publish error event for session {session_id}: {e}"
            )

    # Compute wall-clock duration from session created_at.  Only persist when
    # the session completed successfully and created_at was actually present
    # in Redis meta (not a fallback).
    duration_ms: int | None = None
    if meta and not error_message:
        created_at_raw = meta.get("created_at")
        if created_at_raw:
            try:
                created_at = datetime.fromisoformat(str(created_at_raw))
                if created_at.tzinfo is None:
                    created_at = created_at.replace(tzinfo=timezone.utc)
                elapsed = datetime.now(timezone.utc) - created_at
                duration_ms = max(0, int(elapsed.total_seconds() * 1000))
            except (ValueError, TypeError):
                logger.warning(
                    "Failed to compute session duration for %s (created_at=%r)",
                    session_id,
                    created_at_raw,
                )

    # Persist duration on the last assistant message
    if duration_ms is not None:
        try:
            await chat_db().set_turn_duration(session_id, duration_ms)
        except Exception as e:
            logger.warning(f"Failed to save turn duration for {session_id}: {e}")

    # Publish StreamFinish AFTER status is set to "completed"/"failed".
    # This is the SINGLE place that publishes StreamFinish — services and
    # the processor must NOT publish it themselves.
    try:
        await publish_chunk(
            turn_id,
            StreamFinish(),
        )
    except Exception as e:
        logger.error(
            f"Failed to publish StreamFinish for session {session_id}: {e}. "
            "The _stream_listener will detect completion via status polling."
        )
    await _trim_to_last_checkpoint(
        redis, turn_id, _parse_session_meta(meta, session_id).created_at
    )

    # Clean up local session reference if exists
    _local_sessions.pop(session_id, None)

    # Publish copilot completion notification via WebSocket
    if meta:
        parsed = _parse_session_meta(meta, session_id)
        if parsed.user_id:
            try:
                await _notification_bus.publish(
                    NotificationEvent(
                        user_id=parsed.user_id,
                        payload=CopilotCompletionPayload(
                            type="copilot_completion",
                            event="session_completed",
                            session_id=session_id,
                            turn_id=turn_id or None,
                            status=status,
                            cancelled=error_message == CANCELLED_MESSAGE,
                            turn_saved=turn_saved,
                            turn_origin=turn_origin,
                        ),
                    )
                )
            except Exception as e:
                logger.warning(
                    f"Failed to publish copilot completion notification "
                    f"for session {session_id}: {e}"
                )

    return True


async def notify_stopped_turn_saved(session_id: str, turn_id: str) -> bool:
    """Wake readers after a Stop that closed the turn before its last save.

    Returns whether the refresh went out. It does not while the turn is still
    marked running, so the caller asks again once completion has written it.
    """
    # The notification is a read hint, so a duplicate is harmless. Recheck
    # ownership on every attempt in case the next turn has already started.
    for attempt in range(3):
        try:
            session = await get_session(session_id)
            if (
                not session
                or not session.user_id
                or session.turn_id != turn_id
                or session.status != "failed"
            ):
                return False

            # WebSocket only. Completion already released the locks, dispatched the
            # queue and notified the owner. Another push would duplicate that work.
            await _notification_bus.publish_event(
                NotificationEvent(
                    user_id=session.user_id,
                    payload=CopilotRefreshPayload(
                        type="copilot_refresh",
                        event="stopped_turn_saved",
                        session_id=session_id,
                        turn_id=turn_id,
                    ),
                ),
                session.user_id,
                raise_on_error=True,
            )
            return True
        except (RedisError, OSError):
            if attempt == 2:
                raise
            await asyncio.sleep(0.2 * (2**attempt))
    return False


async def _trim_to_last_checkpoint(
    redis: Any, turn_id: str, started_at: datetime
) -> None:
    """Drop a finished turn's entries before its last checkpoint.

    The tail from a checkpoint is self-contained, so a late resume either
    finds its cursor or gets that checkpoint to seed from. A turn that just
    started keeps them all (``WHOLE_STREAM_SECONDS``) until the stream expires.
    """
    age = datetime.now(timezone.utc) - started_at
    try:
        await redis.expire(_get_turn_meta_key(turn_id), config.stream_ttl)
        if age.total_seconds() < WHOLE_STREAM_SECONDS:
            return
        checkpoint = await _read_checkpoint(redis, turn_id)
        if checkpoint is not None:
            await redis.xtrim(
                _get_turn_stream_key(turn_id),
                minid=checkpoint.entry_id,
                approximate=False,
            )
    except RedisError as e:
        logger.warning(f"Failed to trim the stream of turn {turn_id}: {e}")


async def _read_checkpoint(redis: Any, turn_id: str) -> TurnCheckpoint | None:
    raw = await redis.hget(_get_turn_meta_key(turn_id), "checkpoint")
    if not raw:
        return None
    try:
        return TurnCheckpoint.model_validate_json(raw)
    except ValidationError:
        logger.warning(f"Unreadable checkpoint for turn {turn_id}: {raw!r}")
        return None


async def get_session(session_id: str) -> ActiveSession | None:
    """Get a session by its ID from Redis.

    Args:
        session_id: Session ID to look up

    Returns:
        ActiveSession if found, None otherwise
    """
    redis = await get_redis_async()
    meta_key = _get_session_meta_key(session_id)
    meta: dict[Any, Any] = await redis.hgetall(meta_key)  # type: ignore[misc]

    if not meta:
        return None

    return _parse_session_meta(meta, session_id)


async def get_active_session(
    session_id: str,
    user_id: str | None = None,
    *,
    shared: bool = False,
) -> tuple[ActiveSession | None, str]:
    """Get the active (running) session, if any.

    Direct O(1) lookup by session_id.

    Args:
        session_id: Session ID to look up
        user_id: User ID for ownership validation (optional)

    Returns:
        Tuple of (ActiveSession if found and running, last_message_id from Redis Stream)
    """

    redis = await get_redis_async()
    meta_key = _get_session_meta_key(session_id)
    meta: dict[Any, Any] = await redis.hgetall(meta_key)  # type: ignore[misc]

    if not meta:
        return None, "0-0"

    session_status = meta.get("status", "")
    session_user_id = meta.get("user_id", "") or None

    if session_status != "running":
        return None, "0-0"

    # Validate ownership - if session has an owner, requester must match
    if not shared and session_user_id and user_id != session_user_id:
        return None, "0-0"

    # Check if session is stale (running beyond tool timeout + buffer).
    # Auto-complete it to prevent infinite polling loops.
    # A turn can legitimately run up to COPILOT_CONSUMER_TIMEOUT_SECONDS, so we
    # add a 5-minute buffer to avoid false positives during legitimate operations.
    created_at_str = meta.get("created_at")
    if created_at_str:
        try:
            created_at = datetime.fromisoformat(created_at_str)
            age_seconds = (datetime.now(timezone.utc) - created_at).total_seconds()
            stale_threshold = COPILOT_CONSUMER_TIMEOUT_SECONDS + 300  # + 5min buffer
            if age_seconds > stale_threshold:
                logger.warning(
                    f"[STALE_SESSION] Auto-completing stale session {session_id[:8]}... "
                    f"(running for {age_seconds:.0f}s, threshold: {stale_threshold}s)"
                )
                await mark_session_completed(
                    session_id,
                    error_message=f"Session timed out after {age_seconds:.0f}s",
                    turn_id=_parse_session_meta(meta, session_id).turn_id,
                )
                return None, "0-0"
        except (ValueError, TypeError) as e:
            logger.warning(f"Failed to parse created_at: {e}")

    session = _parse_session_meta(meta, session_id)
    session.checkpoint = await _read_checkpoint(redis, session.turn_id)
    logger.info(
        f"[SESSION_LOOKUP] Found running session {session_id[:8]}..., turn_id={session.turn_id[:8]}"
    )

    # Get the last message ID from Redis Stream (keyed by turn_id)
    stream_key = _get_turn_stream_key(session.turn_id)
    last_id = "0-0"
    try:
        newest = await redis.xrevrange(stream_key, count=1)
        if newest:
            last_id = _as_text(newest[0][0]) or last_id
    except Exception as e:
        logger.warning(f"Failed to get last message ID: {e}")

    return session, last_id


# Every stream part the registry can rebuild on replay.
#
# Turns run in the executor and reach the browser by replay, so a part
# missing from this map is emitted, published, and then silently dropped --
# visible only as an "Unknown chunk type" warning. Add new parts here.
CHUNK_TYPE_TO_CLASS: dict[str, type[StreamBaseResponse]] = {
    ResponseType.START.value: StreamStart,
    ResponseType.FINISH.value: StreamFinish,
    ResponseType.START_STEP.value: StreamStartStep,
    ResponseType.FINISH_STEP.value: StreamFinishStep,
    ResponseType.TEXT_START.value: StreamTextStart,
    ResponseType.TEXT_DELTA.value: StreamTextDelta,
    ResponseType.TEXT_END.value: StreamTextEnd,
    ResponseType.REASONING_START.value: StreamReasoningStart,
    ResponseType.REASONING_DELTA.value: StreamReasoningDelta,
    ResponseType.REASONING_END.value: StreamReasoningEnd,
    ResponseType.TOOL_INPUT_START.value: StreamToolInputStart,
    ResponseType.TOOL_INPUT_AVAILABLE.value: StreamToolInputAvailable,
    ResponseType.TOOL_OUTPUT_AVAILABLE.value: StreamToolOutputAvailable,
    ResponseType.TOOL_DISPLAY_AVAILABLE.value: StreamToolDisplayAvailable,
    ResponseType.ERROR.value: StreamError,
    ResponseType.USAGE.value: StreamUsage,
    ResponseType.HEARTBEAT.value: StreamHeartbeat,
    ResponseType.STATUS.value: StreamStatus,
    ResponseType.DREAM_OPERATIONS.value: StreamDreamOperations,
    ResponseType.PENDING_DRAINED.value: StreamPendingDrained,
    ResponseType.FOLLOW_UP_QUEUED.value: StreamFollowUpQueued,
    ResponseType.MODE_CHANGED.value: StreamModeChanged,
    ResponseType.PROVIDER_FAILURE.value: StreamProviderFailure,
    ResponseType.TURN_PAUSED.value: StreamTurnPaused,
    ResponseType.COMPACTION.value: StreamCompactionProgress,
    ResponseType.CHECKPOINT.value: StreamCheckpoint,
}


def _reconstruct_chunk(chunk_data: dict) -> StreamBaseResponse | None:
    """Reconstruct a StreamBaseResponse from JSON data.

    Args:
        chunk_data: Parsed JSON data from Redis

    Returns:
        Reconstructed response object, or None if unknown type
    """
    chunk_type = chunk_data.get("type", "")
    chunk_class = CHUNK_TYPE_TO_CLASS.get(chunk_type)

    if chunk_class is None:
        logger.warning(f"Unknown chunk type: {chunk_type}")
        return None

    try:
        return chunk_class(**chunk_data)
    except Exception as e:
        logger.warning(f"Failed to reconstruct chunk of type {chunk_type}: {e}")
        return None


async def set_session_asyncio_task(session_id: str, asyncio_task: asyncio.Task) -> None:
    """Track the asyncio.Task for a session (local reference only).

    This is just for cleanup purposes - the session state is in Redis.

    Args:
        session_id: Session ID
        asyncio_task: The asyncio Task to track
    """
    _local_sessions[session_id] = asyncio_task


async def unsubscribe_from_session(
    session_id: str,
    subscriber_queue: asyncio.Queue[StreamEntry],
) -> None:
    """Clean up when a subscriber disconnects.

    Cancels the XREAD-based listener task associated with this subscriber queue
    to prevent resource leaks.

    Args:
        session_id: Session ID
        subscriber_queue: The subscriber's queue used to look up the listener task
    """
    queue_id = id(subscriber_queue)
    listener_entry = _listener_sessions.pop(queue_id, None)

    if listener_entry is None:
        logger.debug(
            f"No listener task found for session {session_id} queue {queue_id} "
            "(may have already completed)"
        )
        return

    stored_session_id, listener_task = listener_entry

    if stored_session_id != session_id:
        logger.warning(
            f"Session ID mismatch in unsubscribe: expected {session_id}, "
            f"found {stored_session_id}"
        )

    if listener_task.done():
        logger.debug(f"Listener task for session {session_id} already completed")
        return

    # Cancel the listener task
    listener_task.cancel()

    try:
        # Wait for the task to be cancelled with a timeout
        await asyncio.wait_for(listener_task, timeout=5.0)
    except asyncio.CancelledError:
        # Expected - the task was successfully cancelled
        pass
    except asyncio.TimeoutError:
        logger.warning(
            f"Timeout waiting for listener task cancellation for session {session_id}"
        )
    except Exception as e:
        logger.error(
            f"Error during listener task cancellation for session {session_id}: {e}"
        )

    logger.debug(f"Successfully unsubscribed from session {session_id}")


async def disconnect_all_listeners(session_id: str) -> int:
    """Cancel every active listener task for *session_id*.

    Called when the frontend switches away from a session and wants the
    backend to release resources immediately rather than waiting for the
    XREAD timeout.

    Scope / limitations (best-effort optimisation, not a correctness primitive):
    - Pod-local: ``_listener_sessions`` is in-memory. If the DELETE request
      lands on a different worker than the one serving the SSE, no listener
      is cancelled here — the SSE worker still releases on its XREAD timeout.
    - Session-scoped (not subscriber-scoped): cancels every active listener
      for the session on this pod. In the rare case a single user opens two
      SSE connections to the same session on the same pod (e.g. two tabs),
      both would be torn down. Cross-pod, subscriber-scoped cancellation
      would require a Redis pub/sub fan-out with per-listener tokens; that
      is not implemented here because the XREAD timeout already bounds the
      worst case.

    Returns the number of listener tasks that were cancelled.
    """
    to_cancel: list[tuple[int, asyncio.Task]] = [
        (qid, task)
        for qid, (sid, task) in list(_listener_sessions.items())
        if sid == session_id and not task.done()
    ]

    for qid, task in to_cancel:
        _listener_sessions.pop(qid, None)
        task.cancel()

    cancelled = 0
    for _qid, task in to_cancel:
        try:
            await asyncio.wait_for(task, timeout=5.0)
        except asyncio.CancelledError:
            cancelled += 1
        except asyncio.TimeoutError:
            pass
        except Exception as e:
            logger.error(f"Error cancelling listener for session {session_id}: {e}")

    if cancelled:
        logger.info(f"Disconnected {cancelled} listener(s) for session {session_id}")
    return cancelled
