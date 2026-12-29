"""Redis-backed transport between executor workers and Local PC WebSockets."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

from backend.data.redis_client import get_redis_async
from backend.util.dropped_cancel import raise_a_dropped_cancel

from .local_pc_relay_backlog import (
    acknowledge_stream_entry,
    append_stream_envelope,
    delete_stream_entry,
)
from .local_pc_relay_presence import (
    clear_presence,
    owner_presences,
    read_presence,
    refresh_presence,
    register_presence,
)
from .local_pc_relay_protocol import (
    MAX_REAUTH_BYTES,
    MAX_WAITING_REAUTHS,
    REAUTH,
    REAUTH_CHECK_SECONDS,
    SHIM_RESPONSE_TYPES,
    TOKEN_RECHECK,
    ReauthHandler,
    ReauthRejected,
    RelayConnectionReplaced,
    RelayPresence,
    RelayWebSocket,
    decode_stream_entries,
    stream_key,
    validate_envelope,
)
from .local_pc_relay_routing import RelayResponseRouter
from .local_pc_relay_transport import POLL_BLOCK_MS, RedisRelayTransport

logger = logging.getLogger(__name__)

_HEARTBEAT_SECONDS = 10.0


class RedisShimRelay:
    def __init__(self, redis_client: Any | None = None) -> None:
        self._redis_client = redis_client

    async def redis(self) -> Any:
        return self._redis_client or await get_redis_async()

    async def get_presence(self, session_id: str) -> RelayPresence | None:
        return await read_presence(await self.redis(), session_id)

    async def wait_for_presence(
        self, session_id: str, *, timeout: float
    ) -> RelayPresence:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            presence = await self.get_presence(session_id)
            if presence is not None:
                return presence
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError(
                    f"[LocalPC] Shim for session {session_id[:12]} did not connect "
                    f"within {timeout}s"
                )
            await asyncio.sleep(min(0.1, remaining))

    async def open_transport(self, presence: RelayPresence) -> RedisRelayTransport:
        return RedisRelayTransport(self, presence)

    async def is_current(self, presence: RelayPresence) -> bool:
        current = await self.get_presence(presence.session_id)
        return current is not None and current.connection_id == presence.connection_id

    async def _register_presence(
        self,
        session_id: str,
        *,
        hello: dict[str, Any],
        user_id: str,
        client_id: str,
        connection_id: str | None = None,
    ) -> tuple[RelayPresence, RelayPresence | None]:
        return await register_presence(
            await self.redis(),
            session_id,
            hello=hello,
            user_id=user_id,
            client_id=client_id,
            connection_id=connection_id,
        )

    async def _refresh_presence(self, presence: RelayPresence) -> bool:
        return await refresh_presence(await self.redis(), presence)

    async def _clear_presence(self, presence: RelayPresence) -> None:
        await clear_presence(await self.redis(), presence)

    async def _publish_control(self, presence: RelayPresence, *, reason: str) -> None:
        await self._publish_control_message(
            presence, "SESSION_REVOKED", {"reason": reason}
        )

    async def _publish_control_message(
        self, presence: RelayPresence, message_type: str, payload: dict[str, Any]
    ) -> None:
        redis = await self.redis()
        key = stream_key(presence.session_id, presence.connection_id, "control")
        envelope = json.dumps(
            {
                "type": message_type,
                "id": str(uuid.uuid4()),
                "ts": time.time(),
                "payload": payload,
            }
        )
        await append_stream_envelope(redis, key, envelope, maxlen=10)

    async def serve_websocket(
        self,
        session_id: str,
        websocket: RelayWebSocket,
        *,
        hello: dict[str, Any],
        user_id: str,
        client_id: str,
        connection_id: str | None = None,
        on_token_recheck: Callable[[], None] | None = None,
        on_reauth: ReauthHandler | None = None,
    ) -> None:
        presence, previous = await self._register_presence(
            session_id,
            hello=hello,
            user_id=user_id,
            client_id=client_id,
            connection_id=connection_id,
        )
        if previous is not None and previous.connection_id != presence.connection_id:
            await self._publish_control(previous, reason="another_shim_connected")

        redis = await self.redis()
        send_lock = asyncio.Lock()
        response_router = RelayResponseRouter(
            redis,
            session_id=session_id,
            connection_id=presence.connection_id,
        )

        async def send_to_shim(raw: str) -> None:
            async with send_lock:
                await websocket.send_text(raw)

        async def pump_requests() -> None:
            key = stream_key(session_id, presence.connection_id, "requests")
            cursor = "0-0"
            while True:
                raise_a_dropped_cancel()
                if not await self.is_current(presence):
                    raise RelayConnectionReplaced
                result = await redis.xread(
                    streams={key: cursor}, block=POLL_BLOCK_MS, count=100
                )
                for message_id, fields in decode_stream_entries(result):
                    cursor = message_id
                    try:
                        await forward_request(fields)
                    finally:
                        await acknowledge_stream_entry(redis, key, message_id, fields)

        async def forward_request(fields: dict[str, str]) -> None:
            envelope = fields.get("envelope")
            if envelope is None:
                return
            # Before each send, not only each read: one read returns a batch,
            # and a replacement mid-batch must not get the rest of it.
            if not await self.is_current(presence):
                raise RelayConnectionReplaced
            message = await response_router.accept_request(
                envelope, fields.get("reply_id")
            )
            if message is None:
                return
            try:
                await send_to_shim(envelope)
            except Exception:
                # The socket failed, so the connection ends with it.
                response_router.remove_request(message["id"])
                raise

        # REAUTH frames the reader handed over, for pump_reauths to check one
        # at a time: a check takes up to REAUTH_CHECK_SECONDS, and responses
        # held behind it could reach their workers after those stopped waiting.
        reauths: asyncio.Queue[tuple[str, str | None]] = asyncio.Queue(
            MAX_WAITING_REAUTHS
        )

        async def answer_reauth(
            message_id: str, token: str | None
        ) -> ReauthRejected | None:
            """Answer a REAUTH with ACK, or with ERROR and return the refusal.

            It is answered here and goes no further: it is no response to a
            request, and its token is a secret that must not be routed,
            stored or logged."""
            try:
                if on_reauth is None or token is None:
                    raise ReauthRejected("Re-authentication is not supported here.")
                # Not wait_for, which on 3.11 can drop the cancel of the
                # connection's cleanup as the check finishes.
                async with asyncio.timeout(REAUTH_CHECK_SECONDS):
                    expires_at = await on_reauth(token)
            except ReauthRejected as rejected:
                refusal = rejected
            except Exception:
                # A check that failed or ran out of time says nothing about
                # the token, so the companion sends it again shortly.
                logger.warning(
                    "[LocalPC] Could not check a re-authentication token",
                    exc_info=True,
                )
                refusal = ReauthRejected(
                    "The platform could not check the new token; try again shortly.",
                    retryable=True,
                )
            else:
                await send_to_shim(_reauth_ack(message_id, expires_at))
                return None
            await send_to_shim(_reauth_error(message_id, refusal))
            return refusal

        async def pump_reauths() -> None:
            # One at a time: each check may swap the token the connection is
            # held to.
            this = asyncio.current_task()
            while True:
                # A cancel lost inside a check (anyio's connect drops one)
                # would leave this waiting on the queue, and cleanup on it.
                if this is not None and this.cancelling():
                    raise asyncio.CancelledError()
                refusal = await answer_reauth(*await reauths.get())
                if refusal is not None and refusal.close_code is not None:
                    # Held to what a new connection would be, this one may
                    # not go on: closed the way such a connection is refused.
                    await websocket.close(code=refusal.close_code, reason=str(refusal))
                    return

        async def pump_responses() -> None:
            async for raw in websocket.iter_text():
                reauth = _reauth_request(raw)
                if reauth is None:
                    message = validate_envelope(raw, SHIM_RESPONSE_TYPES)
                    await response_router.route(raw, message)
                    continue
                try:
                    reauths.put_nowait(reauth)
                except asyncio.QueueFull:
                    # More than the companion ever has out: not looked at.
                    busy = ReauthRejected(
                        "The platform is still checking an earlier token; "
                        "try again shortly.",
                        retryable=True,
                    )
                    await send_to_shim(_reauth_error(reauth[0], busy))

        async def pump_control() -> None:
            key = stream_key(session_id, presence.connection_id, "control")
            cursor = "0-0"
            while True:
                raise_a_dropped_cancel()
                result = await redis.xread(
                    streams={key: cursor}, block=POLL_BLOCK_MS, count=10
                )
                for message_id, fields in decode_stream_entries(result):
                    cursor = message_id
                    envelope = fields.get("envelope")
                    if envelope is None:
                        await delete_stream_entry(redis, key, message_id)
                        continue
                    try:
                        message = json.loads(envelope)
                        if message.get("type") == TOKEN_RECHECK:
                            if on_token_recheck is not None:
                                on_token_recheck()
                            continue
                        await send_to_shim(envelope)
                    finally:
                        await delete_stream_entry(redis, key, message_id)
                    reason = str((message.get("payload") or {}).get("reason") or "")
                    close_code = 4427 if reason == "another_shim_connected" else 4428
                    await websocket.close(code=close_code, reason=reason)
                    return

        async def heartbeat() -> None:
            while True:
                raise_a_dropped_cancel()
                await asyncio.sleep(_HEARTBEAT_SECONDS)
                if not await self._refresh_presence(presence):
                    raise RelayConnectionReplaced

        tasks = {
            asyncio.create_task(pump_requests()),
            asyncio.create_task(pump_responses()),
            asyncio.create_task(pump_reauths()),
            asyncio.create_task(pump_control()),
            asyncio.create_task(heartbeat()),
        }
        try:
            done, pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                task.result()
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        except RelayConnectionReplaced:
            envelope = json.dumps(
                {
                    "type": "SESSION_REVOKED",
                    "id": str(uuid.uuid4()),
                    "ts": time.time(),
                    "payload": {"reason": "another_shim_connected"},
                }
            )
            try:
                await send_to_shim(envelope)
                await websocket.close(
                    code=4427, reason="Another shim connected for this session"
                )
            except Exception:
                pass
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._clear_presence(presence)

    async def revoke_owner(
        self, user_id: str, client_id: str | None, *, reason: str
    ) -> int:
        redis = await self.redis()
        notified = 0
        async for presence in owner_presences(redis, user_id, client_id):
            await self._publish_control(presence, reason=reason)
            notified += 1
        return notified

    async def request_token_recheck(self, user_id: str, client_id: str) -> int:
        """Have each of the owner's connections recheck its own token now.

        Revoking one token must close only the connections that use it: each
        computer signs in on its own, so the owner's other computers stay
        connected. Returns how many connections were asked."""
        redis = await self.redis()
        asked = 0
        async for presence in owner_presences(redis, user_id, client_id):
            await self._publish_control_message(presence, TOKEN_RECHECK, {})
            asked += 1
        return asked


_relay: RedisShimRelay | None = None


def get_local_pc_relay() -> RedisShimRelay:
    global _relay
    if _relay is None:
        _relay = RedisShimRelay()
    return _relay


def _reauth_request(raw: str) -> tuple[str, str | None] | None:
    """The id and token of a REAUTH frame, or None for any other frame. The
    token is None when the frame carries none that could be one."""
    if len(raw) > MAX_REAUTH_BYTES or f'"{REAUTH}"' not in raw:
        return None
    try:
        message = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(message, dict) or message.get("type") != REAUTH:
        return None
    message_id = message.get("id")
    if not isinstance(message_id, str) or not message_id:
        raise ValueError("Local executor envelope must have a non-empty string id")
    payload = message.get("payload")
    token = payload.get("access_token") if isinstance(payload, dict) else None
    return message_id, token if isinstance(token, str) and token else None


def _reauth_ack(message_id: str, expires_at: int) -> str:
    """The ACK taking a REAUTH's token, with when that token runs out."""
    return json.dumps(
        {
            "type": "ACK",
            "id": message_id,
            "ts": time.time(),
            "payload": {"ok": True, "access_token_expires_at": expires_at},
        }
    )


def _reauth_error(message_id: str, refusal: ReauthRejected) -> str:
    """The ERROR answering a REAUTH that was refused. ``INTERNAL_ERROR`` when
    the token could not be checked, so the companion sends it again shortly;
    ``AUTH_FAILED`` otherwise. Fatal when the connection is closed next; if
    not, it stays up on its old token until that expires."""
    return json.dumps(
        {
            "type": "ERROR",
            "id": message_id,
            "ts": time.time(),
            "payload": {
                "code": "INTERNAL_ERROR" if refusal.retryable else "AUTH_FAILED",
                "message": str(refusal),
                "fatal": refusal.close_code is not None,
            },
        }
    )
