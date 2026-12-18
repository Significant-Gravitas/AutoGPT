import asyncio
import contextlib
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.api.features.local_executor import websocket as ws_module
from backend.copilot.tools.local_pc_relay import RedisShimRelay
from backend.copilot.tools.local_pc_relay_protocol import ReauthRejected
from backend.copilot.tools.local_pc_relay_test_support import FakeRedis, FakeWebSocket
from backend.copilot.tools.local_pc_shim import ShimConnectionManager


def _websocket() -> MagicMock:
    websocket = MagicMock()
    websocket.headers = {"authorization": "Bearer agpt_xt_token"}
    websocket.close = AsyncMock()
    return websocket


@pytest.fixture(autouse=True)
def _quick_rechecks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ws_module, "_TOKEN_RECHECK_SECONDS", 0.01)


@pytest.mark.asyncio
async def test_a_revoked_token_closes_the_connection_before_it_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The revocation push can miss a connection (Redis down, another
    worker); rechecking the token still ends it, without waiting an hour."""
    introspect = AsyncMock(return_value=SimpleNamespace(active=False))
    monkeypatch.setattr(ws_module, "introspect_token", introspect)
    websocket = _websocket()

    await ws_module._close_when_access_ends(websocket, int(time.time()) + 3600)

    websocket.close.assert_awaited_once_with(code=4428, reason="Token revoked")
    assert introspect.await_args.args[0] == "agpt_xt_token"


@pytest.mark.asyncio
async def test_turning_local_pc_off_closes_a_connection_already_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rollout flag was read only at the handshake, so a socket opened
    before it turned off kept serving the turn that held it."""
    monkeypatch.setattr(
        ws_module,
        "introspect_token",
        AsyncMock(return_value=SimpleNamespace(active=True)),
    )
    turned_off = AsyncMock(return_value=True)
    monkeypatch.setattr(ws_module, "local_executor_turned_off", turned_off)
    websocket = _websocket()

    await ws_module._close_when_access_ends(
        websocket, int(time.time()) + 3600, user_id="user-1"
    )

    websocket.close.assert_awaited_once_with(
        code=4403, reason="Local PC executor is not enabled"
    )
    turned_off.assert_awaited_with("user-1")


@pytest.mark.asyncio
async def test_an_expired_token_still_closes_as_expired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    introspect = AsyncMock()
    monkeypatch.setattr(ws_module, "introspect_token", introspect)
    websocket = _websocket()

    await ws_module._close_when_access_ends(websocket, int(time.time()) - 1)

    websocket.close.assert_awaited_once_with(code=4401, reason="Access token expired")
    introspect.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_token_that_expires_during_a_recheck_closes_as_expired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lookup answers "not active" for an expired token as for a revoked
    one. 4428 would end the companion's connection for good, when all it
    has to do is renew the token, as it does every hour."""
    clock = SimpleNamespace(now=1_000.0)
    monkeypatch.setattr(ws_module, "wall_clock", lambda: clock.now)
    expires_at = 1_060

    def runs_out_meanwhile(*_args: object, **_kwargs: object) -> SimpleNamespace:
        clock.now = expires_at + 0.5
        return SimpleNamespace(active=False)

    introspect = AsyncMock(side_effect=runs_out_meanwhile)
    monkeypatch.setattr(ws_module, "introspect_token", introspect)
    websocket = _websocket()

    await ws_module._close_when_access_ends(websocket, expires_at)

    introspect.assert_awaited_once()
    websocket.close.assert_awaited_once_with(code=4401, reason="Access token expired")


@pytest.mark.asyncio
async def test_a_failed_recheck_keeps_the_connection_until_a_later_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lookup that fails says nothing about the token, so it must not close
    a live connection; the next check that sees the revocation does."""
    introspect = AsyncMock(
        side_effect=[
            RuntimeError("database unavailable"),
            SimpleNamespace(active=True),
            SimpleNamespace(active=False),
        ]
    )
    monkeypatch.setattr(ws_module, "introspect_token", introspect)
    websocket = _websocket()

    await ws_module._close_when_access_ends(websocket, int(time.time()) + 3600)

    assert introspect.await_count == 3
    websocket.close.assert_awaited_once_with(code=4428, reason="Token revoked")


@pytest.mark.asyncio
async def test_a_recheck_request_checks_the_token_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A revocation push asks for a check now, not at the next periodic one."""
    monkeypatch.setattr(ws_module, "_TOKEN_RECHECK_SECONDS", 3600)
    introspect = AsyncMock(return_value=SimpleNamespace(active=False))
    monkeypatch.setattr(ws_module, "introspect_token", introspect)
    websocket = _websocket()
    recheck = asyncio.Event()
    watcher = asyncio.create_task(
        ws_module._close_when_access_ends(websocket, int(time.time()) + 7200, recheck)
    )
    await asyncio.sleep(0)

    recheck.set()
    await asyncio.wait_for(watcher, 5)

    websocket.close.assert_awaited_once_with(code=4428, reason="Token revoked")


@pytest.mark.asyncio
async def test_a_recheck_keeps_a_connection_whose_token_is_still_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ws_module, "_TOKEN_RECHECK_SECONDS", 3600)
    checked = asyncio.Event()

    async def introspect(*_args: object, **_kwargs: object) -> SimpleNamespace:
        checked.set()
        return SimpleNamespace(active=True)

    monkeypatch.setattr(ws_module, "introspect_token", introspect)
    websocket = _websocket()
    recheck = asyncio.Event()
    watcher = asyncio.create_task(
        ws_module._close_when_access_ends(websocket, int(time.time()) + 7200, recheck)
    )
    try:
        recheck.set()
        await asyncio.wait_for(checked.wait(), 5)
        await asyncio.sleep(0)

        assert not watcher.done()
        websocket.close.assert_not_awaited()
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher


class _SignedInWebSocket(FakeWebSocket):
    """A companion connection authenticated with its own access token."""

    def __init__(self, token: str) -> None:
        super().__init__()
        self.headers = {"authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_revoking_one_computers_token_leaves_the_others_connected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each computer signs in on its own. Revoking one computer's token closes
    that computer's connection with 4428, and the user's other computer, whose
    token is still active, stays connected."""
    monkeypatch.setattr(ws_module, "_TOKEN_RECHECK_SECONDS", 3600)
    revoked = {"token-a"}
    introspected: set[str] = set()
    other_checked = asyncio.Event()

    async def introspect(token: str, **_kwargs: object) -> SimpleNamespace:
        introspected.add(token)
        if token == "token-b":
            other_checked.set()
        return SimpleNamespace(active=token not in revoked)

    monkeypatch.setattr(ws_module, "introspect_token", introspect)
    relay = RedisShimRelay(FakeRedis())
    manager = ShimConnectionManager(relay=relay)
    computers: dict[str, tuple[_SignedInWebSocket, asyncio.Task, asyncio.Task]] = {}
    for name in ("a", "b"):
        websocket = _SignedInWebSocket(f"token-{name}")
        recheck = asyncio.Event()
        serve = asyncio.create_task(
            relay.serve_websocket(
                f"session-{name}",
                websocket,
                hello={"machine_id": f"machine-{name}"},
                user_id="user-1",
                client_id="autogpt-local-executor",
                on_token_recheck=recheck.set,
            )
        )
        watch = asyncio.create_task(
            ws_module._close_when_access_ends(
                websocket, int(time.time()) + 7200, recheck
            )
        )
        computers[name] = (websocket, serve, watch)
        await relay.wait_for_presence(f"session-{name}", timeout=1)

    revoked_ws, revoked_serve, revoked_watch = computers["a"]
    other_ws, other_serve, other_watch = computers["b"]
    try:
        assert await manager.push_token_revocation("user-1", "autogpt-local-executor")

        await asyncio.wait_for(revoked_watch, 5)
        await asyncio.wait_for(revoked_serve, 5)
        assert revoked_ws.close_code == 4428

        await asyncio.wait_for(other_checked.wait(), 5)
        await asyncio.sleep(0.05)
        assert introspected == {"token-a", "token-b"}
        assert not other_ws.closed.is_set()
        assert not other_serve.done() and not other_watch.done()
        # The relay handles the recheck itself; no companion receives it.
        assert revoked_ws.outbound.empty() and other_ws.outbound.empty()
    finally:
        other_watch.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await other_watch
        await other_ws.close()
        await asyncio.wait_for(other_serve, 5)


def _token_info(**overrides: object) -> SimpleNamespace:
    info = {
        "active": True,
        "token_type": "access_token",
        "user_id": "user-1",
        "client_id": "autogpt-local-executor",
        "scopes": ["CONNECT_LOCAL_EXECUTOR"],
        "exp": int(time.time()) + 3600,
    }
    return SimpleNamespace(**{**info, **overrides})


def _watch() -> ws_module.AccessWatch:
    return ws_module.AccessWatch(
        user_id="user-1",
        client_id="autogpt-local-executor",
        expires_at=int(time.time()) + 60,
        token="old-token",
    )


@pytest.mark.asyncio
async def test_reauth_moves_the_watch_to_the_new_token_and_expiry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fresh = _token_info()
    monkeypatch.setattr(ws_module, "introspect_token", AsyncMock(return_value=fresh))
    watch = _watch()

    assert await watch.accept_reauth("new-token") == fresh.exp

    assert (watch.token, watch.expires_at) == ("new-token", fresh.exp)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override",
    [
        {"active": False},
        {"token_type": "refresh_token"},
        {"exp": None},
        {"exp": 1},
        {"user_id": "user-2"},
        {"client_id": "another-app"},
        {"scopes": ["READ_ONLY"]},
    ],
)
async def test_reauth_refuses_a_token_that_is_not_this_connections_to_take(
    monkeypatch: pytest.MonkeyPatch, override: dict[str, object]
) -> None:
    monkeypatch.setattr(
        ws_module, "introspect_token", AsyncMock(return_value=_token_info(**override))
    )
    watch = _watch()
    before = (watch.token, watch.expires_at)

    with pytest.raises(ReauthRejected):
        await watch.accept_reauth("new-token")

    assert (watch.token, watch.expires_at) == before


@pytest.mark.asyncio
async def test_reauth_that_cannot_check_the_token_is_refused_to_retry_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ws_module,
        "introspect_token",
        AsyncMock(side_effect=RuntimeError("database unavailable")),
    )
    watch = _watch()

    with pytest.raises(ReauthRejected, match="try again"):
        await watch.accept_reauth("new-token")

    assert watch.token == "old-token"


@pytest.mark.asyncio
async def test_a_reauth_in_time_stops_the_connection_closing_at_the_old_expiry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The close at the first token's expiry was the hourly drop."""
    clock = SimpleNamespace(now=1_000.0)
    monkeypatch.setattr(ws_module, "wall_clock", lambda: clock.now)
    introspected: list[str] = []

    async def introspect(token: str, **_kwargs: object) -> SimpleNamespace:
        introspected.append(token)
        if token == "new-token":
            clock.now += 0  # unchanged: the lookup does not move time
        return _token_info(exp=int(clock.now) + 3600)

    monkeypatch.setattr(ws_module, "introspect_token", introspect)
    watch = ws_module.AccessWatch(
        user_id="user-1",
        client_id="autogpt-local-executor",
        expires_at=1_030,
        token="old-token",
    )
    websocket = _websocket()
    recheck = asyncio.Event()
    watcher = asyncio.create_task(
        ws_module._close_when_access_ends(websocket, watch, recheck)
    )
    try:
        await watch.accept_reauth("new-token")  # the companion renewed in time
        clock.now = 1_031.0  # past the first token's expiry
        recheck.set()
        await asyncio.sleep(0.1)

        assert not watcher.done()
        websocket.close.assert_not_awaited()
        # The check that ran went by the new token, not the handshake's.
        assert introspected[-1] == "new-token"
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher


@pytest.mark.asyncio
async def test_without_a_reauth_the_connection_still_closes_at_the_old_expiry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A companion that cannot re-authenticate keeps today's behaviour."""
    clock = SimpleNamespace(now=1_000.0)
    monkeypatch.setattr(ws_module, "wall_clock", lambda: clock.now)
    monkeypatch.setattr(
        ws_module, "introspect_token", AsyncMock(return_value=_token_info())
    )
    watch = ws_module.AccessWatch(
        user_id="user-1", client_id="c", expires_at=1_030, token="old-token"
    )
    websocket = _websocket()
    recheck = asyncio.Event()
    watcher = asyncio.create_task(
        ws_module._close_when_access_ends(websocket, watch, recheck)
    )
    clock.now = 1_031.0
    recheck.set()
    await asyncio.wait_for(watcher, 5)

    websocket.close.assert_awaited_once_with(code=4401, reason="Access token expired")


@pytest.mark.asyncio
async def test_the_relay_answers_a_reauth_and_routes_nothing_else_of_it() -> None:
    relay = RedisShimRelay(FakeRedis())
    websocket = FakeWebSocket()
    seen: list[str] = []

    async def on_reauth(token: str) -> int:
        seen.append(token)
        return 1_234

    serve = asyncio.create_task(
        relay.serve_websocket(
            "session-1",
            websocket,
            hello={"machine_id": "machine"},
            user_id="user-1",
            client_id="autogpt-local-executor",
            on_reauth=on_reauth,
        )
    )
    try:
        await relay.wait_for_presence("session-1", timeout=1)
        await websocket.inbound.put(
            json.dumps(
                {
                    "type": "REAUTH",
                    "id": "r-1",
                    "ts": 0.0,
                    "payload": {"access_token": "secret-token"},
                }
            )
        )
        reply = json.loads(await asyncio.wait_for(websocket.outbound.get(), 5))

        assert seen == ["secret-token"]
        assert reply["type"] == "ACK" and reply["id"] == "r-1"
        assert reply["payload"] == {"ok": True, "access_token_expires_at": 1_234}
        assert not serve.done()  # a response frame with no request would end it
    finally:
        await websocket.close()
        await asyncio.wait_for(serve, 5)


@pytest.mark.asyncio
async def test_the_relay_refuses_a_reauth_nobody_handles() -> None:
    relay = RedisShimRelay(FakeRedis())
    websocket = FakeWebSocket()
    serve = asyncio.create_task(
        relay.serve_websocket(
            "session-1",
            websocket,
            hello={"machine_id": "machine"},
            user_id="user-1",
            client_id="autogpt-local-executor",
        )
    )
    try:
        await relay.wait_for_presence("session-1", timeout=1)
        await websocket.inbound.put(
            json.dumps(
                {
                    "type": "REAUTH",
                    "id": "r-1",
                    "ts": 0.0,
                    "payload": {"access_token": "t"},
                }
            )
        )
        reply = json.loads(await asyncio.wait_for(websocket.outbound.get(), 5))

        assert reply["type"] == "ERROR" and reply["payload"]["code"] == "AUTH_FAILED"
        assert not serve.done()
    finally:
        await websocket.close()
        await asyncio.wait_for(serve, 5)
