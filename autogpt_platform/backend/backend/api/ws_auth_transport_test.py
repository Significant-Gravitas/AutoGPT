import asyncio
import json
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
import uvicorn
from autogpt_libs.auth.closed_accounts import ACCOUNT_CLOSED_DETAIL
from autogpt_libs.auth.dependencies import ACCOUNT_BANNED_DETAIL
from fastapi import HTTPException, WebSocket
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosedError

from backend.api import conn_manager, ws_api
from backend.api.conn_manager import ConnectionManager

# Only a step that never comes keeps a wait going this long.
_HANG_SECONDS = 10.0


@pytest_asyncio.fixture
async def websocket_server(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[str, ConnectionManager]]:
    manager = ConnectionManager()
    # A runner that stalls must not run out the sign-in wait; the test of that
    # wait sets its own.
    monkeypatch.setattr(ws_api, "AUTH_MESSAGE_TIMEOUT_S", _HANG_SECONDS)
    monkeypatch.setattr(ws_api, "is_user_banned", AsyncMock(return_value=False))
    _stub_account_closed(monkeypatch, closed=False)
    monkeypatch.setattr(manager, "_start_notification_subscription", AsyncMock())
    monkeypatch.setattr(ws_api, "_connection_manager", manager)
    server = uvicorn.Server(
        uvicorn.Config(
            ws_api.app,
            host="127.0.0.1",
            port=0,
            lifespan="off",
            ws="websockets-sansio",
            log_config=None,
        )
    )
    serving = asyncio.create_task(server.serve())

    async def wait_until_ready() -> None:
        while not server.started:
            if serving.done():
                await serving
                pytest.fail("Uvicorn exited before readiness")
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(wait_until_ready(), timeout=10)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"ws://127.0.0.1:{port}/ws", manager
    finally:
        server.should_exit = True
        await asyncio.wait_for(serving, timeout=5)


def _auth_frame() -> str:
    return json.dumps({"method": "authenticate", "data": {"token": "wire-test"}})


async def test_a_socket_that_never_signs_in_is_closed_for_a_retry(
    websocket_server: tuple[str, ConnectionManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url, manager = websocket_server
    monkeypatch.setattr(ws_api, "AUTH_MESSAGE_TIMEOUT_S", 0.2)
    async with connect(url, open_timeout=_HANG_SECONDS, close_timeout=1) as websocket:
        with pytest.raises(ConnectionClosedError) as closed:
            await asyncio.wait_for(websocket.recv(), timeout=_HANG_SECONDS)
        assert closed.value.rcvd is not None
        assert closed.value.rcvd.code == 1013
    assert not manager.active_connections


def _stub_account_closed(monkeypatch: pytest.MonkeyPatch, *, closed: bool) -> None:
    accounts = Mock(is_account_closed=AsyncMock(return_value=closed))
    monkeypatch.setattr(ws_api, "user_db", Mock(return_value=accounts))


@pytest.mark.parametrize(
    "failure,code,reason",
    [
        ("unavailable", 1013, "Authentication service unavailable"),
        ("revoked", 4003, "Session expired or revoked"),
        ("banned", 4004, "Banned"),
        ("closed", 4003, ACCOUNT_CLOSED_DETAIL),
        ("invalid-token", 4003, "Invalid token"),
        ("missing-sub", 4002, "Invalid token"),
        ("missing-token", 4001, "Missing authentication token"),
        ("binary-frame", 4001, "Missing authentication token"),
    ],
)
async def test_auth_failure_reaches_the_client_as_a_close_frame(
    websocket_server: tuple[str, ConnectionManager],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    code: int,
    reason: str,
) -> None:
    url, manager = websocket_server
    parse = AsyncMock(return_value={} if failure == "missing-sub" else {"sub": "user"})
    if failure == "invalid-token":
        parse.side_effect = ValueError("invalid")
    validate = AsyncMock()
    if failure in {"unavailable", "revoked"}:
        validate.side_effect = HTTPException(503 if failure == "unavailable" else 401)
    elif failure == "banned":
        validate.side_effect = HTTPException(403, detail=ACCOUNT_BANNED_DETAIL)
    elif failure == "closed":
        _stub_account_closed(monkeypatch, closed=True)
    monkeypatch.setattr(ws_api, "parse_jwt_token_async", parse)
    monkeypatch.setattr(ws_api, "require_active_auth_session", validate)
    track_connection = Mock()
    monkeypatch.setattr(ws_api, "update_websocket_connections", track_connection)

    async with connect(url, open_timeout=_HANG_SECONDS, close_timeout=1) as websocket:
        if failure == "missing-token":
            await websocket.send(json.dumps({"method": "heartbeat", "data": "ping"}))
        elif failure == "binary-frame":
            await websocket.send(_auth_frame().encode())
        else:
            await websocket.send(_auth_frame())
        with pytest.raises(ConnectionClosedError) as closed:
            await asyncio.wait_for(websocket.recv(), timeout=_HANG_SECONDS)
        assert closed.value.rcvd is not None
        assert closed.value.rcvd.code == code
        assert closed.value.rcvd.reason == reason

    assert not manager.active_connections
    assert not manager._ws_subs
    assert not manager._ws_notifications
    track_connection.assert_not_called()


@pytest.mark.parametrize("disconnect_on", ["accept", "close"])
async def test_disconnected_auth_failure_does_not_register_socket(
    monkeypatch: pytest.MonkeyPatch, disconnect_on: str
) -> None:
    send = AsyncMock(
        side_effect=(
            [BrokenPipeError()]
            if disconnect_on == "accept"
            else [None, BrokenPipeError()]
        )
    )
    websocket = WebSocket(
        {"type": "websocket", "query_string": b""},
        receive=AsyncMock(
            side_effect=[
                {"type": "websocket.connect"},
                {"type": "websocket.receive", "text": "not a sign-in"},
            ]
        ),
        send=send,
    )
    manager = ConnectionManager()
    connect_socket = AsyncMock()
    monkeypatch.setattr(manager, "connect_socket", connect_socket)
    track_connection = Mock()
    monkeypatch.setattr(ws_api, "update_websocket_connections", track_connection)

    await ws_api.websocket_router(websocket, manager)

    assert send.await_count == (1 if disconnect_on == "accept" else 2)
    connect_socket.assert_not_awaited()
    assert not manager.active_connections
    assert not manager._ws_subs
    assert not manager._ws_notifications
    track_connection.assert_not_called()


@pytest.mark.parametrize("fail_on", ["accept", "close"])
@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
async def test_auth_failure_propagates_unrelated_errors(
    fail_on: str, error_type: type[BaseException]
) -> None:
    failure = error_type("send failed")
    websocket = WebSocket(
        {"type": "websocket"},
        receive=AsyncMock(return_value={"type": "websocket.connect"}),
        send=AsyncMock(
            side_effect=[failure] if fail_on == "accept" else [None, failure]
        ),
    )

    with pytest.raises(error_type, match="send failed"):
        await ws_api._close_authentication_failure(
            websocket, code=4001, reason="Missing authentication token"
        )


@pytest.mark.parametrize("token_in", ["first-message", "url"])
async def test_valid_socket_is_accepted_once_and_serves_heartbeats(
    websocket_server: tuple[str, ConnectionManager],
    monkeypatch: pytest.MonkeyPatch,
    token_in: str,
) -> None:
    """The token comes in the first message; a frontend from before that
    change still sends it in the URL."""
    url, manager = websocket_server
    parse = AsyncMock(return_value={"sub": "user"})
    monkeypatch.setattr(ws_api, "parse_jwt_token_async", parse)
    monkeypatch.setattr(ws_api, "require_active_auth_session", AsyncMock())
    target = url if token_in == "first-message" else f"{url}?token=wire-test"
    async with connect(target, open_timeout=_HANG_SECONDS) as websocket:
        if token_in == "first-message":
            await websocket.send(_auth_frame())
        await websocket.send(json.dumps({"method": "heartbeat"}))
        frame = await asyncio.wait_for(websocket.recv(), timeout=_HANG_SECONDS)
        response = json.loads(frame)
        assert response == {"method": "heartbeat", "data": "pong", "success": True}
        assert len(manager.active_connections) == 1
        parse.assert_awaited_once_with("wire-test")

    async def wait_until_disconnected() -> None:
        while manager.active_connections:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait_until_disconnected(), timeout=_HANG_SECONDS)


async def test_a_full_server_refuses_a_first_message_sign_in_with_1013(
    websocket_server: tuple[str, ConnectionManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The socket is already accepted when it signs in, so the refusal only
    closes it."""
    url, manager = websocket_server
    monkeypatch.setattr(conn_manager, "MAX_SOCKETS_PER_USER", 1)
    monkeypatch.setattr(
        ws_api, "parse_jwt_token_async", AsyncMock(return_value={"sub": "user"})
    )
    monkeypatch.setattr(ws_api, "require_active_auth_session", AsyncMock())
    async with connect(url, open_timeout=_HANG_SECONDS) as first:
        await first.send(_auth_frame())
        await first.send(json.dumps({"method": "heartbeat", "data": "ping"}))
        await asyncio.wait_for(first.recv(), timeout=_HANG_SECONDS)
        async with connect(url, open_timeout=_HANG_SECONDS, close_timeout=1) as second:
            await second.send(_auth_frame())
            with pytest.raises(ConnectionClosedError) as closed:
                await asyncio.wait_for(second.recv(), timeout=_HANG_SECONDS)
            assert closed.value.rcvd is not None
            assert closed.value.rcvd.code == 1013
        assert len(manager.active_connections) == 1
