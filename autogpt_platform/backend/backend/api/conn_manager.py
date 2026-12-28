import asyncio
import json
import logging
import sys
from collections import Counter
from functools import partial
from time import monotonic
from typing import Awaitable, Callable, Dict, Optional, Set

from autogpt_libs.auth.permissions import TeamAction
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict
from starlette.websockets import WebSocketState

from backend.api.model import WSMessage, WSMethod
from backend.api.org_rollout import require_personal_scope_without_collaboration
from backend.api.ws_outbox import ENTRY_OVERHEAD_BYTES, WSBacklog, WSOutbox
from backend.data import db
from backend.data import redis_client as redis
from backend.data import tenancy
from backend.data.db_accessors import execution_db, orgs_db
from backend.data.event_bus import _assert_no_wildcard
from backend.data.execution import (
    ExecutionEventType,
    GraphExecutionMeta,
    exec_channel,
    graph_all_channel,
)
from backend.data.notification_bus import NotificationEvent
from backend.data.sharded_pubsub import EventStreamLostError, ShardedSubscription
from backend.util.clients import get_database_manager_async_client
from backend.util.settings import Settings

logger = logging.getLogger(__name__)
_settings = Settings()


def _is_ws_close_race(exc: BaseException, websocket: WebSocket) -> bool:
    """A SPUBLISH→WS send racing with WS close — benign, drop quietly."""
    if isinstance(exc, WebSocketDisconnect):
        return True
    if (
        getattr(websocket, "application_state", None) == WebSocketState.DISCONNECTED
        or getattr(websocket, "client_state", None) == WebSocketState.DISCONNECTED
    ):
        return True
    if isinstance(exc, RuntimeError) and "close message has been sent" in str(exc):
        return True
    return False


async def accept_once(websocket: WebSocket) -> None:
    """Accept the socket, unless reading its sign-in message already has."""
    # getattr: test doubles of WebSocket may not define the state.
    if getattr(websocket, "application_state", None) != WebSocketState.CONNECTED:
        await websocket.accept()


_EVENT_TYPE_TO_METHOD_MAP: dict[ExecutionEventType, WSMethod] = {
    ExecutionEventType.GRAPH_EXEC_UPDATE: WSMethod.GRAPH_EXECUTION_EVENT,
    ExecutionEventType.NODE_EXEC_UPDATE: WSMethod.NODE_EXECUTION_EVENT,
}


def event_bus_channel(channel_key: str) -> str:
    """Prefix a channel key with the execution event bus name."""
    return f"{_settings.config.execution_event_bus_name}/{channel_key}"


def _notification_bus_channel(user_id: str) -> str:
    """Return the full sharded channel name for a user's notifications."""
    return f"{_settings.config.notification_event_bus_name}/{user_id}"


MessageHandler = Callable[[Optional[bytes | str]], Awaitable[None]]
LostHandler = Callable[[], Awaitable[None]]

# Execution subscriptions one socket may hold. The notification channel each
# socket gets on connect is not counted.
MAX_SUBSCRIPTIONS_PER_SOCKET = 1000
# Sockets one user may hold open on this server process.
MAX_SOCKETS_PER_USER = 32
# Shard streams (Redis connections) this process may hold per shard, over all
# its sockets; while a shard is at it, new sockets are refused.
MAX_STREAMS_PER_SHARD = 300
# Streams one user may open on a shard while it has room; beyond this share a
# user may not take the shard's last quarter, so heavy users can't fill it.
STREAMS_PER_USER_SHARE = 8
# SSUBSCRIBE on an open shard stream has no socket timeout, and Redis's
# confirmation can lag; give up after this so the handler answers and the
# router reads the socket again. Opening the stream is bounded by
# ShardedSubscription.open itself.
_SUBSCRIBE_TIMEOUT_S = 15.0
# Taking back an SSUBSCRIBE whose confirmation timed out is only a write.
_TAKE_BACK_TIMEOUT_S = 2.0

# How long one check that a socket may still see a scope holds, and what it
# read of whether a run is in the scope: a membership or role taken away ends
# the stream within this long, without database reads for every event.
SCOPE_CHECK_HOLDS_S = 5.0
# The most runs one subscription remembers: those past their hold go first,
# then the one read longest ago.
_RUNS_REMEMBERED = 64

WS_CLOSE_EVENT_STREAM_LOST = 1011
WS_CLOSE_TRY_AGAIN_LATER = 1013

Shard = tuple[str, int]


class _ExecutionSubscriptionScope(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    organization_id: str | None
    team_id: str | None
    graph_id: str
    execution_id: str | None
    # VIEW_EXECUTIONS or VIEW_AGENTS; both are the "view" resource access.
    team_action: TeamAction


# The websocket server connects no Prisma client (it is given no database URL),
# so every read below goes through the DatabaseManager, as `execution_db()` does.


def _tenancy_db():
    if db.is_connected():
        return tenancy
    return get_database_manager_async_client()


async def get_graph_execution_exact_scope(
    user_id: str,
    execution_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> GraphExecutionMeta | None:
    """The user's execution, only if it is in exactly this org and team."""
    execution = await execution_db().get_graph_execution_meta(
        user_id=user_id, execution_id=execution_id
    )
    if (
        execution is None
        or execution.organization_id != organization_id
        or execution.team_id != team_id
    ):
        return None
    return execution


async def _user_default_team(user_id: str) -> tuple[str | None, str | None]:
    return await orgs_db().get_user_default_team(user_id)


class _StreamCapacityError(ValueError):
    """A shard had no room left for this user's stream."""


class ConnectionManager:
    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        # channel_key → sockets subscribed (public channel keys, not raw Redis channels)
        self.subscriptions: Dict[str, Set[WebSocket]] = {}
        # websocket → {channel_key: full Redis channel}
        self._ws_subs: dict[WebSocket, dict[str, str]] = {}
        # websocket → {full Redis channel: {channel_key: the scope it streams}};
        # one graph's channel carries every org/team scope it was subscribed in
        self._ws_scopes: dict[
            WebSocket, dict[str, dict[str, _ExecutionSubscriptionScope]]
        ] = {}
        # websocket → {channel_key: when its scope last proved live}
        self._scope_checked_at: dict[WebSocket, dict[str, float]] = {}
        # websocket → {channel_key: {run id: (in the scope, when read)}}
        self._runs_in_scope: dict[
            WebSocket, dict[str, dict[str, tuple[bool, float]]]
        ] = {}
        # websocket → its notification channel
        self._ws_notifications: dict[WebSocket, str] = {}
        # websocket → {shard: the one connection it subscribes over there}
        self._ws_streams: dict[WebSocket, dict[Shard, _ShardStream]] = {}
        # websocket → its events on their way to the client, from every shard
        self._outboxes: dict[WebSocket, WSOutbox] = {}
        # what every socket's outbox holds together
        self._backlog = WSBacklog()
        # user_id → that user's sockets on this process
        self._user_sockets: dict[str, set[WebSocket]] = {}
        # shard → shard streams open to it from this process
        self._streams_per_shard: Counter[Shard] = Counter()
        # (user_id, shard) → that user's streams open to it
        self._user_streams: Counter[tuple[str, Shard]] = Counter()

    async def connect_socket(self, websocket: WebSocket, *, user_id: str) -> bool:
        """Accept the socket, or close it and return False: with 1013 when the
        user holds ``MAX_SOCKETS_PER_USER`` here or a shard has no room left
        for the user's streams, and with 1011 when the notification stream
        can't be opened."""
        held = len(self._user_sockets.get(user_id, ()))
        if held >= MAX_SOCKETS_PER_USER or self._a_shard_is_full(user_id):
            await self._refuse(websocket, user_id)
            return False
        self._user_sockets.setdefault(user_id, set()).add(websocket)
        try:
            await accept_once(websocket)
        except BaseException:
            self._release_user_socket(user_id, websocket)
            raise
        self.active_connections.add(websocket)
        self._ws_subs.setdefault(websocket, {})
        # Don't hand back a socket that will never receive a notification.
        try:
            await self._start_notification_subscription(websocket, user_id=user_id)
        except _StreamCapacityError:
            # Capacity moved between admission and here.
            await self._turn_away(
                websocket, user_id, WS_CLOSE_TRY_AGAIN_LATER, "Try again later"
            )
            return False
        except Exception:
            # Redis is unreachable, or the stream was lost before Redis
            # confirmed it: closing tells the client to reconnect and
            # resubscribe.
            logger.warning(
                f"Closing WebSocket for user #{user_id}: its notification "
                "stream could not be opened",
                exc_info=True,
            )
            await self._turn_away(
                websocket,
                user_id,
                WS_CLOSE_EVENT_STREAM_LOST,
                "Event stream interrupted",
            )
            return False
        return True

    async def _turn_away(
        self, websocket: WebSocket, user_id: str, code: int, reason: str
    ) -> None:
        try:
            await websocket.close(code=code, reason=reason)
        finally:
            await self.disconnect_socket(websocket, user_id=user_id)

    async def disconnect_socket(self, websocket: WebSocket, *, user_id: str):
        """Stop the socket's streams and drop everything held for it. A
        caller cancelled meanwhile (the server shutting down) is still
        cancelled, once all of that is done."""
        self.active_connections.discard(websocket)
        self._release_user_socket(user_id, websocket)
        # Stop the shard streams before dropping bookkeeping to avoid leaks.
        try:
            await self._stop_streams(user_id, self._ws_streams.pop(websocket, {}))
        finally:
            self._forget_channels(websocket)
            # Even when a stop is cancelled, so the socket's backlog stops
            # counting against the process.
            outbox = self._outboxes.pop(websocket, None)
            if outbox is not None:
                await outbox.stop()

    async def _stop_streams(
        self, user_id: str, streams: dict[Shard, "_ShardStream"]
    ) -> None:
        """Stop each stream and free its slot, past a stop that fails or
        raises a cancel, then raise the first cancel: a stream left running
        would read Redis for a socket that is gone, and hold its slot on the
        shard. A stop cancelled while it closes the connection waits for the
        close to end first (``ShardedSubscription.aclose``)."""
        cancelled: asyncio.CancelledError | None = None
        for shard, stream in list(streams.items()):
            try:
                await stream.stop()
            except asyncio.CancelledError as e:
                if cancelled is None:
                    cancelled = e
            except Exception:
                logger.exception("Failed to stop a disconnected socket's stream")
            finally:
                # Freed even if its close outlasted a cancel's wait: the
                # stream is out of the bookkeeping, and the close goes on.
                self._release_stream(user_id, streams, shard, stream)
        if cancelled is not None:
            raise cancelled

    def _forget_channels(self, websocket: WebSocket) -> None:
        self._ws_notifications.pop(websocket, None)
        self._ws_scopes.pop(websocket, None)
        self._scope_checked_at.pop(websocket, None)
        self._runs_in_scope.pop(websocket, None)
        for channel_key in self._ws_subs.pop(websocket, {}):
            subscribers = self.subscriptions.get(channel_key)
            if subscribers is None:
                continue
            subscribers.discard(websocket)
            if not subscribers:
                self.subscriptions.pop(channel_key, None)

    async def subscribe_graph_exec(
        self, *, user_id: str, graph_exec_id: str, websocket: WebSocket
    ) -> str:
        # Hash-tagged channel needs graph_id; resolve once per subscribe.
        meta = await execution_db().get_graph_execution_meta(
            user_id=user_id, execution_id=graph_exec_id
        )
        if meta is None:
            raise ValueError(
                f"graph_exec #{graph_exec_id} not found for user #{user_id}"
            )
        channel_key = graph_exec_channel_key(user_id, graph_exec_id=graph_exec_id)
        full_channel = event_bus_channel(
            exec_channel(user_id, meta.graph_id, graph_exec_id)
        )
        scope = _ExecutionSubscriptionScope(
            user_id=user_id,
            organization_id=meta.organization_id,
            team_id=meta.team_id,
            graph_id=meta.graph_id,
            execution_id=graph_exec_id,
            team_action=TeamAction.VIEW_EXECUTIONS,
        )
        if not await self._execution_scope_is_live(scope):
            raise ValueError("Access denied")
        if scope.organization_id is not None or scope.team_id is not None:
            await require_personal_scope_without_collaboration(
                user_id,
                scope.organization_id,
                scope.team_id,
                default_team=_user_default_team,
            )
        await self._open_subscription(
            user_id, websocket, channel_key, full_channel, scope
        )
        return channel_key

    async def subscribe_graph_execs(
        self,
        *,
        user_id: str,
        graph_id: str,
        organization_id: str | None,
        team_id: str | None,
        websocket: WebSocket,
    ) -> str:
        scope = _ExecutionSubscriptionScope(
            user_id=user_id,
            organization_id=organization_id,
            team_id=team_id,
            graph_id=graph_id,
            execution_id=None,
            team_action=TeamAction.VIEW_AGENTS,
        )
        channel_key = _graph_execs_channel_key(
            user_id,
            graph_id=graph_id,
            organization_id=organization_id,
            team_id=team_id,
        )
        full_channel = event_bus_channel(graph_all_channel(user_id, graph_id))
        if not await self._execution_scope_is_live(scope):
            raise ValueError("Access denied")
        # A subscription naming no scope matches no execution: every run has
        # an organization, and the exact-scope filter needs it to match. (The
        # web app from before organizations is given its personal default
        # team before it gets here, `backend.api.ws_api.handle_subscribe`.)
        if organization_id is not None or team_id is not None:
            await require_personal_scope_without_collaboration(
                user_id, organization_id, team_id, default_team=_user_default_team
            )
        await self._open_subscription(
            user_id, websocket, channel_key, full_channel, scope
        )
        return channel_key

    async def unsubscribe_graph_exec(
        self, *, user_id: str, graph_exec_id: str, websocket: WebSocket
    ) -> str | None:
        channel_key = graph_exec_channel_key(user_id, graph_exec_id=graph_exec_id)
        return await self._close_subscription(user_id, websocket, channel_key)

    async def unsubscribe_graph_execs(
        self,
        *,
        user_id: str,
        graph_id: str,
        organization_id: str | None,
        team_id: str | None,
        websocket: WebSocket,
    ) -> str | None:
        channel_key = _graph_execs_channel_key(
            user_id,
            graph_id=graph_id,
            organization_id=organization_id,
            team_id=team_id,
        )
        return await self._close_subscription(user_id, websocket, channel_key)

    async def _open_subscription(
        self,
        user_id: str,
        websocket: WebSocket,
        channel_key: str,
        full_channel: str,
        scope: _ExecutionSubscriptionScope,
    ) -> None:
        per_ws = self._ws_subs.setdefault(websocket, {})
        if channel_key not in per_ws:
            if len(per_ws) >= MAX_SUBSCRIPTIONS_PER_SOCKET:
                raise ValueError(
                    f"Subscription limit reached ({MAX_SUBSCRIPTIONS_PER_SOCKET} "
                    "per connection)"
                )
            # A graph's channel already followed in another org/team scope
            # keeps its one SSUBSCRIBE; its handler serves every scope.
            if not self._ws_scopes.get(websocket, {}).get(full_channel):

                async def on_message(data: Optional[bytes | str]) -> None:
                    await self._forward_scoped_exec_event(websocket, full_channel, data)

                await self._subscribe(user_id, websocket, full_channel, on_message)
            scopes = self._ws_scopes.setdefault(websocket, {})
            scopes.setdefault(full_channel, {})[channel_key] = scope
            per_ws[channel_key] = full_channel
        self.subscriptions.setdefault(channel_key, set()).add(websocket)

    async def _forward_scoped_exec_event(
        self,
        websocket: WebSocket,
        full_channel: str,
        data: Optional[bytes | str],
    ) -> None:
        scopes = self._ws_scopes.get(websocket, {}).get(full_channel, {})
        checked = self._scope_checked_at.setdefault(websocket, {})
        for channel_key, scope in list(scopes.items()):
            # Checked at its first event and again once that check is
            # SCOPE_CHECK_HOLDS_S old, so a revoked membership or role ends
            # the stream at its first event after that.
            last = checked.get(channel_key)
            if last is None or monotonic() - last >= SCOPE_CHECK_HOLDS_S:
                if not await self._execution_scope_is_live(scope):
                    await self._close_revoked_execution_websocket(websocket)
                    return
                checked[channel_key] = monotonic()
            await self._forward_exec_event(
                websocket,
                channel_key,
                data,
                required_scope=scope,
            )

    async def _close_revoked_execution_websocket(self, websocket: WebSocket) -> None:
        """Close the whole socket, not just the subscription whose scope was
        revoked: a revoked membership or role usually ends several of one
        person's subscriptions at once. The web app treats close code 4003 as
        an authentication close and doesn't retry by itself
        (``isAuthenticationClose`` in the frontend's websocket-logging.ts): the
        socket opens again at the tab's next subscription, whose connect
        handlers subscribe again to what the tab shows, and each subscription
        is checked anew then, so only the revoked ones are refused. Until
        then the tab gets no live updates."""
        try:
            await websocket.close(
                code=4003,
                reason="Execution subscription access was revoked",
            )
        except Exception as error:
            if not _is_ws_close_race(error, websocket):
                logger.warning(
                    "Failed to close revoked execution subscription",
                    exc_info=True,
                )

    async def _execution_scope_is_live(
        self,
        scope: _ExecutionSubscriptionScope,
    ) -> bool:
        """Whether the subscriber may still see what this scope streams: a live
        membership and role in its org and team, and, for one execution, that
        execution still in exactly that scope."""
        if (
            scope.organization_id is not None
            and not await _tenancy_db().has_live_resource_access(
                scope.user_id, scope.organization_id, scope.team_id, "view"
            )
        ):
            return False
        if scope.execution_id is None:
            return True
        execution = await get_graph_execution_exact_scope(
            scope.user_id,
            scope.execution_id,
            scope.organization_id,
            scope.team_id,
        )
        return execution is not None and execution.graph_id == scope.graph_id

    async def _close_subscription(
        self, user_id: str, websocket: WebSocket, channel_key: str
    ) -> str | None:
        subscribers = self.subscriptions.get(channel_key)
        if subscribers is None:
            return None
        subscribers.discard(websocket)
        if not subscribers:
            self.subscriptions.pop(channel_key, None)
        full_channel = self._ws_subs.get(websocket, {}).pop(channel_key, None)
        self._scope_checked_at.get(websocket, {}).pop(channel_key, None)
        self._runs_in_scope.get(websocket, {}).pop(channel_key, None)
        if full_channel is None:
            return channel_key
        scopes = self._ws_scopes.get(websocket, {})
        channel_scopes = scopes.get(full_channel, {})
        channel_scopes.pop(channel_key, None)
        if not channel_scopes:
            scopes.pop(full_channel, None)
            await self._unsubscribe(user_id, websocket, full_channel)
        return channel_key

    async def _subscribe(
        self,
        user_id: str,
        websocket: WebSocket,
        full_channel: str,
        handler: MessageHandler,
    ) -> None:
        """SSUBSCRIBE on the socket's stream for the channel's shard, opening
        that stream if this is the socket's first channel there."""
        outbox = self._outbox_for(user_id, websocket)
        if not outbox.is_open:
            # Retired for falling behind: a stream would read for nothing.
            raise EventStreamLostError(f"{full_channel}: the socket is closing")
        shard = redis.resolve_shard_for_channel(full_channel)
        streams = self._ws_streams.setdefault(websocket, {})
        stream = streams.get(shard)
        if stream is None:
            if not self._has_room(user_id, shard):
                raise _StreamCapacityError("Server busy, try again later")

            async def on_lost() -> None:
                await self._close_for_lost_stream(websocket)

            stream = streams[shard] = _ShardStream(on_lost, outbox)
            self._streams_per_shard[shard] += 1
            self._user_streams[(user_id, shard)] += 1
        try:
            await stream.add(full_channel, handler)
        except BaseException:
            # Freed even if a cancel left its close running, which goes on in
            # its own task: kept, the next subscribe here would reuse it.
            if not stream.handlers:
                self._release_stream(user_id, streams, shard, stream)
            raise

    async def _unsubscribe(
        self, user_id: str, websocket: WebSocket, full_channel: str
    ) -> None:
        streams = self._ws_streams.get(websocket, {})
        for shard, stream in list(streams.items()):
            if full_channel not in stream.handlers:
                continue
            try:
                await stream.remove(full_channel)
            finally:
                # Also when stopping it raised the caller's cancel, but only
                # once it is closed: a close still running keeps the stream,
                # and its slot, for the socket's disconnect to wait out. That
                # leftover is only for disconnect_socket: only the socket's
                # teardown cancels an unsubscribe, so no subscribe follows.
                if not stream.handlers and stream.holds_no_connection:
                    self._release_stream(user_id, streams, shard, stream)
            return

    def _outbox_for(self, user_id: str, websocket: WebSocket) -> WSOutbox:
        """The socket's outbox, made on first use; disconnect_socket drops it."""
        outbox = self._outboxes.get(websocket)
        if outbox is None:

            async def on_overflow(why: str) -> None:
                await self._close_for_slow_client(websocket, user_id, why)

            outbox = self._outboxes[websocket] = WSOutbox(on_overflow, self._backlog)
        return outbox

    async def _close_for_lost_stream(self, websocket: WebSocket) -> None:
        """Close a socket whose events stopped arriving, so the client
        reconnects, resubscribes and refetches what it missed."""
        logger.warning("Closing WebSocket after its event stream was lost")
        await self._close_to_resync(websocket, "Event stream interrupted")

    async def _close_for_slow_client(
        self, websocket: WebSocket, user_id: str, why: str
    ) -> None:
        """Close a socket whose client fell too far behind: the events it
        would get next are dropped, so it resyncs as after a lost stream. Its
        outbox shut before this ran, which retires the socket: ``_subscribe``
        refuses it new streams from then on."""
        logger.warning(
            f"Closing WebSocket for user #{user_id}: its client fell too far "
            f"behind ({why})"
        )
        try:
            # Nothing they read would reach the client now, and the close may
            # never get through a transport the client has stopped reading. A
            # copy: the socket's own messages can still drop streams meanwhile.
            streams = self._ws_streams.get(websocket, {})
            for shard, stream in list(streams.items()):
                try:
                    await stream.stop()
                # Not BaseException: only disconnect_socket cancels this, and
                # it stops the streams a cancel leaves here itself.
                except Exception:
                    logger.warning(
                        "Failed to stop a slow client's stream", exc_info=True
                    )
                else:
                    # A close still in progress keeps its slot for disconnect.
                    if stream.holds_no_connection:
                        self._release_stream(user_id, streams, shard, stream)
        finally:
            await self._close_to_resync(websocket, "Client fell behind")

    async def _close_to_resync(self, websocket: WebSocket, reason: str) -> None:
        try:
            await websocket.close(code=WS_CLOSE_EVENT_STREAM_LOST, reason=reason)
        except Exception as e:
            if not _is_ws_close_race(e, websocket):
                logger.warning("Failed to close WebSocket", exc_info=True)

    async def _refuse(self, websocket: WebSocket, user_id: str) -> None:
        # Accepted first, so the client gets 1013 rather than a failed handshake.
        logger.warning(f"Refusing WebSocket for user #{user_id}: server busy")
        try:
            await accept_once(websocket)
            await websocket.close(
                code=WS_CLOSE_TRY_AGAIN_LATER, reason="Try again later"
            )
        except Exception as e:
            if not _is_ws_close_race(e, websocket):
                logger.warning("Failed to refuse WebSocket", exc_info=True)

    def _a_shard_is_full(self, user_id: str) -> bool:
        return any(not self._has_room(user_id, s) for s in self._streams_per_shard)

    def _has_room(self, user_id: str, shard: Shard) -> bool:
        held = self._streams_per_shard[shard]
        if self._user_streams[(user_id, shard)] < STREAMS_PER_USER_SHARE:
            return held < MAX_STREAMS_PER_SHARD
        return held < MAX_STREAMS_PER_SHARD - MAX_STREAMS_PER_SHARD // 4

    def _release_stream(
        self,
        user_id: str,
        streams: dict[Shard, "_ShardStream"],
        shard: Shard,
        stream: "_ShardStream",
    ) -> None:
        # Overflow, unsubscribe and disconnect can await the same stop.
        # Only the caller removing this exact stream returns its slot.
        if streams.get(shard) is not stream:
            return
        del streams[shard]
        self._streams_per_shard[shard] -= 1
        if self._streams_per_shard[shard] <= 0:
            del self._streams_per_shard[shard]
        self._user_streams[(user_id, shard)] -= 1
        if self._user_streams[(user_id, shard)] <= 0:
            del self._user_streams[(user_id, shard)]

    def _release_user_socket(self, user_id: str, websocket: WebSocket) -> None:
        sockets = self._user_sockets.get(user_id)
        if sockets is None:
            return
        sockets.discard(websocket)
        if not sockets:
            self._user_sockets.pop(user_id, None)

    async def _forward_exec_event(
        self,
        websocket: WebSocket,
        channel_key: str,
        raw_payload: Optional[bytes | str],
        required_scope: _ExecutionSubscriptionScope | None = None,
    ) -> None:
        if raw_payload is None:
            return
        # Unwrap the `_EventPayloadWrapper` envelope, then re-wrap as a WS message.
        try:
            wrapper = (
                raw_payload.decode()
                if isinstance(raw_payload, (bytes, bytearray))
                else raw_payload
            )
        except Exception:
            logger.warning(
                "Failed to decode pubsub payload on %s", channel_key, exc_info=True
            )
            return

        try:
            parsed = json.loads(wrapper)
            event_data = parsed.get("payload")
            if not isinstance(event_data, dict):
                return
            event_type = event_data.get("event_type")
            method = _EVENT_TYPE_TO_METHOD_MAP.get(ExecutionEventType(event_type))
            if method is None:
                return
            if required_scope is not None:
                execution_id = (
                    event_data.get("id")
                    if method == WSMethod.GRAPH_EXECUTION_EVENT
                    else event_data.get("graph_exec_id")
                )
                if not isinstance(execution_id, str):
                    return
                if not await self._run_in_scope(
                    websocket, channel_key, required_scope, execution_id
                ):
                    return
            message = WSMessage(
                method=method,
                channel=channel_key,
                data=event_data,
            ).model_dump_json()
            await websocket.send_text(message)
        except Exception as e:
            if _is_ws_close_race(e, websocket):
                logger.debug("Dropped exec event on closed WS for %s", channel_key)
                return
            logger.exception("Failed to forward exec event on %s", channel_key)

    async def _run_in_scope(
        self,
        websocket: WebSocket,
        channel_key: str,
        scope: _ExecutionSubscriptionScope,
        execution_id: str,
    ) -> bool:
        """Whether run *execution_id* is in *scope*: read at its first event
        and held for SCOPE_CHECK_HOLDS_S, as one run sends many events."""
        runs = self._runs_in_scope.setdefault(websocket, {}).setdefault(channel_key, {})
        held = runs.get(execution_id)
        if held is not None and monotonic() - held[1] < SCOPE_CHECK_HOLDS_S:
            return held[0]
        execution = await get_graph_execution_exact_scope(
            scope.user_id, execution_id, scope.organization_id, scope.team_id
        )
        in_scope = (
            execution is not None
            and execution.graph_id == scope.graph_id
            and (scope.execution_id is None or execution.id == scope.execution_id)
        )
        # A run read again gives up its own place first, so its fresh answer
        # never pushes out another run: not even when a second read of it,
        # under way at once, finds the first one's answer already there.
        runs.pop(execution_id, None)
        if len(runs) >= _RUNS_REMEMBERED:
            now = monotonic()
            for stale in [
                run for run, (_, at) in runs.items() if now - at >= SCOPE_CHECK_HOLDS_S
            ]:
                runs.pop(stale)
        # Still full of runs within their hold: the one read longest ago goes
        # (the dict keeps them in the order they were read), so a subscription
        # never remembers more than the cap.
        while len(runs) >= _RUNS_REMEMBERED:
            runs.pop(next(iter(runs)))
        runs[execution_id] = (in_scope, monotonic())
        return in_scope

    async def _start_notification_subscription(
        self, websocket: WebSocket, *, user_id: str
    ) -> None:
        full_channel = _notification_bus_channel(user_id)

        async def on_message(data: Optional[bytes | str]) -> None:
            await self._forward_notification(websocket, user_id, data)

        await self._subscribe(user_id, websocket, full_channel, on_message)
        self._ws_notifications[websocket] = full_channel

    async def _forward_notification(
        self,
        websocket: WebSocket,
        user_id: str,
        raw_payload: Optional[bytes | str],
    ) -> None:
        if raw_payload is None:
            return
        try:
            wrapper_json = (
                raw_payload.decode()
                if isinstance(raw_payload, (bytes, bytearray))
                else raw_payload
            )
            parsed = json.loads(wrapper_json)
            inner = parsed.get("payload") if isinstance(parsed, dict) else None
            if not isinstance(inner, dict):
                return
            event = NotificationEvent.model_validate(inner)
        except Exception:
            logger.warning(
                "Failed to parse notification payload for user=%s",
                user_id,
                exc_info=True,
            )
            return
        # Defense in depth against cross-user payloads.
        if event.user_id != user_id:
            return
        message = WSMessage(
            method=WSMethod.NOTIFICATION,
            data=event.payload.model_dump(),
        ).model_dump_json()
        try:
            await websocket.send_text(message)
        except Exception as e:
            if _is_ws_close_race(e, websocket):
                logger.debug("Dropped notification on closed WS for user=%s", user_id)
                return
            logger.warning(
                "Failed to deliver notification to WS for user=%s",
                user_id,
                exc_info=True,
            )


class _ShardStream:
    """One socket's SSUBSCRIBEs on one Redis shard, all over one connection.
    Its events go through the socket's outbox, so a client that reads slowly
    never holds up reading Redis."""

    def __init__(self, on_lost: LostHandler, outbox: WSOutbox) -> None:
        # full channel → handler
        self.handlers: dict[str, MessageHandler] = {}
        self._on_lost = on_lost
        self._outbox = outbox
        self._subscription: ShardedSubscription | None = None
        self._task: asyncio.Task | None = None
        # SUNSUBSCRIBEs sent per channel whose confirmation is still on its way
        self._unsubscribing: Counter[str] = Counter()
        # SSUBSCRIBEs sent on the open stream, until Redis confirms them. One
        # per channel: ws_api handles a socket's messages one at a time, and
        # add() refuses a second subscribe of a channel still in here.
        self._subscribing: dict[str, asyncio.Future[None]] = {}
        # Once the pump ends, nothing reads Redis's confirmations any more.
        self._pump_ended = False
        self._stopping = False

    async def add(self, channel: str, handler: MessageHandler) -> None:
        _assert_no_wildcard(channel)
        if self._stopping:
            # Retired with its socket closing; reopened, it would read for a
            # client that is gone.
            raise EventStreamLostError(f"{channel}: the stream has stopped")
        if channel in self._subscribing:
            raise RuntimeError(f"{channel} is already being subscribed")
        # In place before the SSUBSCRIBE: the pump reads a message queued
        # right behind Redis's confirmation without pausing for this.
        self.handlers[channel] = handler
        try:
            subscription = await self._open_or_subscribe(channel)
            if self._stopping or not self._outbox.is_open:
                # Stopped while this opened its connection, so that stop
                # closed nothing, or about to be, the socket having been
                # retired meanwhile: closed below, as no pump will read it.
                raise EventStreamLostError(f"{channel}: the stream has stopped")
        except BaseException:
            self.handlers.pop(channel, None)
            if not self.handlers:
                await self._close_quietly()
            raise
        if self._task is None:
            self._task = asyncio.create_task(self._pump(subscription))

    async def _open_or_subscribe(self, channel: str) -> ShardedSubscription:
        if self._subscription is None:
            # open() bounds itself, then refreshes the slot map on a timeout;
            # a bound of ours would cancel it first.
            self._subscription = await ShardedSubscription.open(channel)
        else:
            await self._subscribe_confirmed(self._subscription, channel)
        return self._subscription

    async def _subscribe_confirmed(
        self, subscription: ShardedSubscription, channel: str
    ) -> None:
        """SSUBSCRIBE and return once Redis confirms it, as ``open`` does for
        the first channel. The socket answers the subscribe after this, and a
        client re-reads its state then: an event Redis handled before the
        SSUBSCRIBE would never arrive. The pump reads the confirmation."""
        if self._pump_ended:
            # The socket is already closing for the lost stream.
            raise EventStreamLostError(f"{channel}: the stream has ended")
        confirmed = asyncio.get_running_loop().create_future()
        self._subscribing[channel] = confirmed
        try:
            # SSUBSCRIBE has no socket timeout of its own.
            async with _subscribe_deadline():
                await subscription.add(channel)
                await confirmed
        except TimeoutError:
            await self._take_back(subscription, channel)
            raise
        finally:
            if self._subscribing.get(channel) is confirmed:
                del self._subscribing[channel]
            # The pump may have failed it before the write failed too.
            if confirmed.done() and not confirmed.cancelled():
                confirmed.exception()

    async def _take_back(self, subscription: ShardedSubscription, channel: str) -> None:
        """SUNSUBSCRIBE a channel whose confirmation timed out: Redis may have
        applied the SSUBSCRIBE anyway, and would then keep sending it with no
        handler to take it until the stream closes. If even that write fails,
        retire the stream, so the socket closes and the client resubscribes."""
        if self._pump_ended:
            # The socket is already closing for the lost stream.
            return
        self._unsubscribing[channel] += 1
        try:
            async with asyncio.timeout(_TAKE_BACK_TIMEOUT_S):
                await subscription.remove(channel)
        except Exception:
            # Any failure: no confirmation is coming, and a stale count would
            # hide the channel's events and a real drop.
            self._unsubscribed(channel)
            logger.warning(f"Could not take back {channel}", exc_info=True)
            if not self._pump_ended:
                await self.stop()
                await self._on_lost()

    async def remove(self, channel: str) -> None:
        if self.handlers.pop(channel, None) is None:
            return
        if not self.handlers:
            await self.stop()
            return
        if self._subscription is None:
            return
        self._unsubscribing[channel] += 1
        try:
            await self._subscription.remove(channel)
        except Exception:
            # No confirmation is coming; a stale count would hide a real drop.
            self._unsubscribed(channel)
            logger.warning(f"SUNSUBSCRIBE failed for {channel}", exc_info=True)

    def _unsubscribed(self, channel: str) -> None:
        """One SUNSUBSCRIBE of the channel is answered, or won't be."""
        self._unsubscribing[channel] -= 1
        if self._unsubscribing[channel] <= 0:
            del self._unsubscribing[channel]

    async def stop(self) -> None:
        """End the pump and close the connection. A caller that is being
        cancelled, as at shutdown, is still cancelled once both are done."""
        self._stopping = True
        try:
            if self._task is not None:
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    # The pump ending on the cancel above, unless the caller
                    # is being cancelled too: that cancel is the caller's.
                    caller = asyncio.current_task()
                    if caller is not None and caller.cancelling():
                        raise
                except Exception:
                    pass
        finally:
            self._task = None
            # Closing the connection drops every SSUBSCRIBE it carried.
            await self._close_quietly()

    @property
    def holds_no_connection(self) -> bool:
        """None opened, or the last one's close has ended. Unlike
        ``ShardedSubscription.closed``, also true of a stream never opened."""
        return self._subscription is None

    async def _close_quietly(self) -> None:
        subscription = self._subscription
        if subscription is None:
            return
        try:
            await subscription.aclose()
        finally:
            # Kept until the close has ended, which a cancel's wait can stop
            # short of: a later stop() then waits for the same close.
            if subscription.closed and self._subscription is subscription:
                self._subscription = None

    async def _pump(self, subscription: ShardedSubscription) -> None:
        try:
            await self._forward(subscription)
        except asyncio.CancelledError:
            raise
        except EventStreamLostError as e:
            logger.warning(f"Pubsub stream lost: {e}")
        except Exception:
            logger.exception("Pubsub pump crashed")
        finally:
            # No confirmation can come once the stream is gone.
            self._pump_ended = True
            for confirmed in self._subscribing.values():
                if not confirmed.done():
                    confirmed.set_exception(
                        EventStreamLostError("the stream ended before Redis confirmed")
                    )
        if not self._stopping:
            await self._on_lost()

    async def _forward(self, subscription: ShardedSubscription) -> None:
        async for message in subscription.messages():
            msg_type = message["type"]
            channel = message["channel"]
            if msg_type == "sunsubscribe":
                if self._unsubscribing[channel] > 0:
                    self._unsubscribed(channel)
                    continue
                # Not ours: the slot moved and Redis dropped the subscription.
                return
            if msg_type == "ssubscribe":
                # Redis answers in order, so while a SUNSUBSCRIBE of the
                # channel is unanswered this confirms an SSUBSCRIBE sent
                # before it, which nothing waits on any more.
                confirmed = self._subscribing.get(channel)
                if (
                    self._unsubscribing[channel] == 0
                    and confirmed is not None
                    and not confirmed.done()
                ):
                    confirmed.set_result(None)
                continue
            if msg_type != "smessage":
                continue
            # Published before an unanswered SUNSUBSCRIBE: it belongs to the
            # subscription being dropped, not to one made since.
            if self._unsubscribing[channel] > 0:
                continue
            handler = self.handlers.get(channel) if channel else None
            if handler is None:
                continue
            # Never awaited here: a send waiting on a slow client would hold
            # up the next read, a subscribe's confirmation included.
            data = message.get("data")
            self._outbox.put(
                partial(self._deliver, channel, handler, data),
                sys.getsizeof(data) + ENTRY_OVERHEAD_BYTES,
            )

    async def _deliver(
        self, channel: str, handler: MessageHandler, data: Optional[bytes | str]
    ) -> None:
        # Unsubscribed, or subscribed again, while it waited: it belongs to a
        # subscription the client has let go of.
        if self.handlers.get(channel) is not handler:
            return
        try:
            await handler(data)
        except Exception:
            logger.exception(f"Websocket message-handler failed for {channel}")


def _subscribe_deadline() -> asyncio.Timeout:
    """The bound on Redis confirming one SSUBSCRIBE, from now: a function of
    its own so a test can expire it at the point it chooses."""
    return asyncio.timeout(_SUBSCRIBE_TIMEOUT_S)


def graph_exec_channel_key(user_id: str, *, graph_exec_id: str) -> str:
    return f"{user_id}|graph_exec#{graph_exec_id}"


def _graph_execs_channel_key(
    user_id: str,
    *,
    graph_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> str:
    organization_key = organization_id or "__personal__"
    team_key = team_id or "__org_home__"
    return (
        f"{user_id}|org#{organization_key}|team#{team_key}|graph#{graph_id}|executions"
    )
