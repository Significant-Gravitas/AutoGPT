import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.api.features.local_executor import websocket as ws_module
from backend.copilot.tools import local_pc_relay as relay_module
from backend.copilot.tools.local_pc_relay import RedisShimRelay
from backend.copilot.tools.local_pc_relay_protocol import (
    ReauthHandler,
    ReauthRejected,
    status_stream_key,
)
from backend.copilot.tools.local_pc_relay_test_support import FakeRedis, FakeWebSocket
from backend.copilot.tools.local_pc_shim import ShimConnectionManager


def _websocket() -> MagicMock:
    websocket = MagicMock()
    websocket.close = AsyncMock()
    return websocket


def _watch(
    expires_at: float,
    token: str = "agpt_xt_token",
    *,
    session_id: str | None = None,
) -> ws_module.AccessWatch:
    """The watch of a connection opened with *token*, which runs out at
    *expires_at*."""
    return ws_module.AccessWatch(
        user_id="user-1",
        client_id="autogpt-local-executor",
        expires_at=int(expires_at),
        token=token,
        session_id=session_id,
    )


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

    await ws_module._close_when_access_ends(websocket, _watch(time.time() + 3600))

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
        websocket, _watch(time.time() + 3600), user_id="user-1"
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

    await ws_module._close_when_access_ends(websocket, _watch(time.time() - 1))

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

    await ws_module._close_when_access_ends(websocket, _watch(expires_at))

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

    await ws_module._close_when_access_ends(websocket, _watch(time.time() + 3600))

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
        ws_module._close_when_access_ends(
            websocket, _watch(time.time() + 7200), recheck
        )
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
        ws_module._close_when_access_ends(
            websocket, _watch(time.time() + 7200), recheck
        )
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
    computers: dict[str, tuple[FakeWebSocket, asyncio.Task, asyncio.Task]] = {}
    for name in ("a", "b"):
        websocket = FakeWebSocket()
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
                websocket, _watch(time.time() + 7200, f"token-{name}"), recheck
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


@pytest.fixture
def _local_pc_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rollout switch, on for the owner, as a REAUTH checks it."""
    monkeypatch.setattr(ws_module, "local_executor_flag", AsyncMock(return_value=True))


@pytest.mark.asyncio
async def test_reauth_moves_the_watch_to_the_new_token_and_expiry(
    monkeypatch: pytest.MonkeyPatch, _local_pc_on: None
) -> None:
    fresh = _token_info()
    monkeypatch.setattr(ws_module, "introspect_token", AsyncMock(return_value=fresh))
    watch = _watch(time.time() + 60, "old-token")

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
    monkeypatch: pytest.MonkeyPatch, _local_pc_on: None, override: dict[str, object]
) -> None:
    """Refused, and the connection goes on with its old token until that
    runs out: nothing about the connection itself has changed."""
    monkeypatch.setattr(
        ws_module, "introspect_token", AsyncMock(return_value=_token_info(**override))
    )
    watch = _watch(time.time() + 60, "old-token")
    before = (watch.token, watch.expires_at)

    with pytest.raises(ReauthRejected) as refused:
        await watch.accept_reauth("new-token")

    assert refused.value.close_code is None and not refused.value.retryable
    assert (watch.token, watch.expires_at) == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("what_changed", "local_pc_on", "chat_bound_to"),
    [
        ("Local PC turned off for the owner", False, "local"),
        ("the chat moved to the cloud", True, "cloud"),
        ("the chat is gone", True, None),
    ],
)
async def test_a_reauth_for_a_connection_that_may_no_longer_be_held_ends_it(
    monkeypatch: pytest.MonkeyPatch,
    what_changed: str,
    local_pc_on: bool,
    chat_bound_to: str | None,
) -> None:
    """The handshake refuses a new connection for these, and a renewal is a
    new connection's sign-in on the open one. Without the check a connection
    renewed every hour outlived the switch that turned it off."""
    monkeypatch.setattr(
        ws_module, "introspect_token", AsyncMock(return_value=_token_info())
    )
    monkeypatch.setattr(
        ws_module, "local_executor_flag", AsyncMock(return_value=local_pc_on)
    )
    chat = (
        None
        if chat_bound_to is None
        else SimpleNamespace(
            metadata=SimpleNamespace(
                execution_target=SimpleNamespace(kind=chat_bound_to)
            )
        )
    )
    monkeypatch.setattr(
        ws_module, "get_chat_session_metadata", AsyncMock(return_value=chat)
    )
    watch = _watch(time.time() + 60, "old-token", session_id="session-1")
    before = (watch.token, watch.expires_at)

    with pytest.raises(ReauthRejected) as refused:
        await watch.accept_reauth("new-token")

    assert refused.value.close_code == 4403, what_changed
    assert (watch.token, watch.expires_at) == before


def _checks_take_until(
    monkeypatch: pytest.MonkeyPatch, clock: SimpleNamespace, until: float
) -> None:
    """A REAUTH's rollout check, which answers on, by when *until* has come."""

    async def slow_check(_user_id: str) -> bool:
        clock.now = until
        return True

    monkeypatch.setattr(ws_module, "local_executor_flag", slow_check)


@pytest.mark.asyncio
async def test_a_new_token_that_runs_out_while_it_is_checked_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its expiry was checked when it was looked up, before the session and
    rollout checks, which take time. Taken after them, a token that had run
    out meanwhile became the connection's, as one already expired."""
    clock = SimpleNamespace(now=1_000.0)
    monkeypatch.setattr(ws_module, "wall_clock", lambda: clock.now)
    monkeypatch.setattr(
        ws_module, "introspect_token", AsyncMock(return_value=_token_info(exp=1_005))
    )
    _checks_take_until(monkeypatch, clock, 1_006.0)
    watch = _watch(1_000 + 3600, "old-token")
    before = (watch.token, watch.expires_at)

    with pytest.raises(ReauthRejected) as refused:
        await watch.accept_reauth("new-token")

    assert refused.value.close_code is None and not refused.value.retryable
    assert (watch.token, watch.expires_at) == before


@pytest.mark.asyncio
async def test_a_reauth_does_not_revive_a_connection_whose_token_ran_out_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The connection's own token ran out while the new one was checked.
    Taken then, the new token moved the expiry the watch was to close the
    connection at, so a connection whose token had run out went on. It is
    refused, and the watch closes the connection as expired; the companion
    reconnects with the token it has."""
    clock = SimpleNamespace(now=1_000.0)
    monkeypatch.setattr(ws_module, "wall_clock", lambda: clock.now)
    monkeypatch.setattr(
        ws_module,
        "introspect_token",
        AsyncMock(return_value=_token_info(exp=1_000 + 3600)),
    )
    _checks_take_until(monkeypatch, clock, 1_011.0)
    watch = _watch(1_010, "old-token")
    websocket = _websocket()

    with pytest.raises(ReauthRejected) as refused:
        await watch.accept_reauth("new-token")
    await ws_module._close_when_access_ends(websocket, watch)

    assert refused.value.close_code is None and not refused.value.retryable
    assert (watch.token, watch.expires_at) == ("old-token", 1_010)
    websocket.close.assert_awaited_once_with(code=4401, reason="Access token expired")


@pytest.mark.asyncio
async def test_a_reauth_in_time_stops_the_connection_closing_at_the_old_expiry(
    monkeypatch: pytest.MonkeyPatch, _local_pc_on: None
) -> None:
    """The close at the first token's expiry was the hourly drop."""
    clock = SimpleNamespace(now=1_000.0)
    monkeypatch.setattr(ws_module, "wall_clock", lambda: clock.now)
    monkeypatch.setattr(ws_module, "_TOKEN_RECHECK_SECONDS", 3600)
    introspected: list[str] = []
    rechecked = asyncio.Event()

    async def introspect(token: str, **_kwargs: object) -> SimpleNamespace:
        introspected.append(token)
        if len(introspected) == 2:
            rechecked.set()
        return _token_info(exp=int(clock.now) + 3600)

    monkeypatch.setattr(ws_module, "introspect_token", introspect)
    watch = _watch(1_030, "old-token")
    websocket = _websocket()
    recheck = asyncio.Event()
    watcher = asyncio.create_task(
        ws_module._close_when_access_ends(websocket, watch, recheck)
    )
    try:
        await watch.accept_reauth("new-token")  # the companion renewed in time
        clock.now = 1_031.0  # past the first token's expiry
        recheck.set()
        await asyncio.wait_for(rechecked.wait(), 5)
        await asyncio.sleep(0)

        assert not watcher.done()
        websocket.close.assert_not_awaited()
        # The renewal's own check, then the watch's: both of the new token.
        assert introspected == ["new-token", "new-token"]
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher


@pytest.mark.asyncio
async def test_a_lookup_a_reauth_overtook_does_not_close_the_renewed_connection(
    monkeypatch: pytest.MonkeyPatch, _local_pc_on: None
) -> None:
    """The old token's lookup answered after a REAUTH had swapped in the new
    one. Taken for the connection's, a "not active" closed the renewed
    connection with 4428, which ends the companion's sign-in."""
    monkeypatch.setattr(ws_module, "_TOKEN_RECHECK_SECONDS", 3600)
    old_lookup_started = asyncio.Event()
    old_lookup_answers = asyncio.Event()
    new_token_rechecked = asyncio.Event()
    introspected: list[str] = []

    async def introspect(token: str, **_kwargs: object) -> SimpleNamespace:
        introspected.append(token)
        if token == "old-token":
            old_lookup_started.set()
            await old_lookup_answers.wait()
            return SimpleNamespace(active=False)
        if introspected.count("new-token") == 2:
            new_token_rechecked.set()
        return _token_info()

    monkeypatch.setattr(ws_module, "introspect_token", introspect)
    watch = _watch(time.time() + 3600, "old-token")
    websocket = _websocket()
    recheck = asyncio.Event()
    watcher = asyncio.create_task(
        ws_module._close_when_access_ends(websocket, watch, recheck)
    )
    try:
        recheck.set()
        await asyncio.wait_for(old_lookup_started.wait(), 5)
        await watch.accept_reauth("new-token")
        old_lookup_answers.set()
        recheck.set()
        await asyncio.wait_for(new_token_rechecked.wait(), 5)
        await asyncio.sleep(0)

        assert not watcher.done()
        websocket.close.assert_not_awaited()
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
    watch = _watch(1_030, "old-token")
    websocket = _websocket()
    recheck = asyncio.Event()
    watcher = asyncio.create_task(
        ws_module._close_when_access_ends(websocket, watch, recheck)
    )
    clock.now = 1_031.0
    recheck.set()
    await asyncio.wait_for(watcher, 5)

    websocket.close.assert_awaited_once_with(code=4401, reason="Access token expired")


def _reauth_frame(message_id: str, token: str) -> str:
    return json.dumps(
        {
            "type": "REAUTH",
            "id": message_id,
            "ts": 0.0,
            "payload": {"access_token": token},
        }
    )


@contextlib.asynccontextmanager
async def _relay_serving(
    on_reauth: ReauthHandler | None = None,
    relay: RedisShimRelay | None = None,
) -> AsyncIterator[tuple[FakeWebSocket, asyncio.Task[None]]]:
    """A companion's connection served by the relay, and its serving task."""
    relay = relay or RedisShimRelay(FakeRedis())
    websocket = FakeWebSocket()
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
        await relay.wait_for_presence("session-1", timeout=5)
        yield websocket, serve
    finally:
        if not serve.done():
            await websocket.close()
        await asyncio.wait_for(serve, 5)


async def _answer(websocket: FakeWebSocket) -> dict:
    return json.loads(await asyncio.wait_for(websocket.outbound.get(), 5))


@pytest.mark.asyncio
async def test_the_relay_answers_a_reauth_and_routes_nothing_else_of_it() -> None:
    seen: list[str] = []

    async def on_reauth(token: str) -> int:
        seen.append(token)
        return 1_234

    async with _relay_serving(on_reauth) as (websocket, serve):
        await websocket.inbound.put(_reauth_frame("r-1", "secret-token"))
        reply = await _answer(websocket)

        assert seen == ["secret-token"]
        assert reply["type"] == "ACK" and reply["id"] == "r-1"
        assert reply["payload"] == {"ok": True, "access_token_expires_at": 1_234}
        assert not serve.done()  # a response frame with no request would end it


@pytest.mark.asyncio
async def test_the_relay_answers_a_reauth_with_the_longest_token_sent() -> None:
    """The companion sends a token of up to 8 KiB. A REAUTH frame was looked
    at only up to that size, so its envelope pushed such a token past it, and
    the frame ended the connection as a response to no request."""

    async def on_reauth(token: str) -> int:
        return 1_234

    async with _relay_serving(on_reauth) as (websocket, serve):
        await websocket.inbound.put(_reauth_frame("r-1", "t" * 8 * 1024))
        reply = await _answer(websocket)

        assert reply["type"] == "ACK" and reply["id"] == "r-1"
        assert not serve.done()


@pytest.mark.asyncio
async def test_the_relay_refuses_a_reauth_nobody_handles() -> None:
    async with _relay_serving() as (websocket, serve):
        await websocket.inbound.put(_reauth_frame("r-1", "t"))
        reply = await _answer(websocket)

        assert reply["type"] == "ERROR" and reply["payload"]["code"] == "AUTH_FAILED"
        assert reply["payload"]["fatal"] is False
        assert not serve.done()


@pytest.mark.asyncio
async def test_the_relay_ends_a_connection_a_reauth_finds_may_not_go_on() -> None:
    async def on_reauth(token: str) -> int:
        raise ReauthRejected("Local PC executor is not enabled", close_code=4403)

    async with _relay_serving(on_reauth) as (websocket, serve):
        await websocket.inbound.put(_reauth_frame("r-1", "t"))
        reply = await _answer(websocket)
        await asyncio.wait_for(serve, 5)

        assert reply["type"] == "ERROR" and reply["id"] == "r-1"
        assert reply["payload"]["code"] == "AUTH_FAILED"
        assert reply["payload"]["fatal"] is True
        assert websocket.close_code == 4403


@pytest.mark.asyncio
@pytest.mark.parametrize("check", ["fails", "never_finishes"])
async def test_a_reauth_whose_check_cannot_be_made_is_refused_to_be_sent_again(
    monkeypatch: pytest.MonkeyPatch, check: str
) -> None:
    """A database that fails for a moment says nothing about the token; nor
    may a slow one hold the connection's replies. The companion sends the
    token again shortly, and the connection goes on."""
    monkeypatch.setattr(relay_module, "REAUTH_CHECK_SECONDS", 0.05)

    async def on_reauth(token: str) -> int:
        if check == "fails":
            raise RuntimeError("database unavailable")
        await asyncio.Event().wait()
        return 0

    async with _relay_serving(on_reauth) as (websocket, serve):
        await websocket.inbound.put(_reauth_frame("r-1", "t"))
        reply = await _answer(websocket)

        assert reply["type"] == "ERROR" and reply["id"] == "r-1"
        assert reply["payload"]["code"] == "INTERNAL_ERROR"
        assert reply["payload"]["fatal"] is False
        assert "try again" in reply["payload"]["message"]
        assert not serve.done()


def _envelope(message_type: str, message_id: str, payload: dict) -> str:
    return json.dumps(
        {"type": message_type, "id": message_id, "ts": 0.0, "payload": payload}
    )


async def _stored(redis: FakeRedis, key: str) -> None:
    """Until the relay has stored a frame under *key*."""
    async with asyncio.timeout(5):
        while not redis.streams.get(key):
            await asyncio.sleep(0.005)


@pytest.fixture
def _checks_without_a_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A REAUTH's check holds for as long as its test says: its own time
    limit would end it, and a check ending would free the reader."""
    monkeypatch.setattr(relay_module, "REAUTH_CHECK_SECONDS", 3600)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_checks_without_a_limit")
async def test_a_response_reaches_its_worker_while_a_reauth_is_checked() -> None:
    """The connection's one reader awaited each REAUTH's check, up to
    REAUTH_CHECK_SECONDS, and the responses that came meanwhile waited behind
    it: a write's ACK could reach its worker after the worker had given up on
    it, and a write that was done was reported as unconfirmed."""
    checking = asyncio.Event()
    release = asyncio.Event()

    async def on_reauth(token: str) -> int:
        checking.set()
        await release.wait()
        return 1_234

    relay = RedisShimRelay(FakeRedis())
    async with _relay_serving(on_reauth, relay) as (websocket, serve):
        presence = await relay.get_presence("session-1")
        assert presence is not None
        worker = await relay.open_transport(presence)
        await worker.send_text(
            _envelope("FILE_WRITE", "write-1", {"path": "notes.txt", "content": "x"})
        )
        sent = json.loads(await asyncio.wait_for(websocket.outbound.get(), 5))
        assert sent["id"] == "write-1"

        await websocket.inbound.put(_reauth_frame("r-1", "t"))
        await asyncio.wait_for(checking.wait(), 5)
        await websocket.inbound.put(_envelope("ACK", "write-1", {"ok": True}))
        try:
            # The check goes on until the release below.
            async with contextlib.aclosing(worker.iter_text()) as responses:
                response = json.loads(await asyncio.wait_for(anext(responses), 5))
        finally:
            release.set()

        assert response["type"] == "ACK" and response["id"] == "write-1"
        reply = await _answer(websocket)
        assert reply["type"] == "ACK" and reply["id"] == "r-1"
        assert not serve.done()


@pytest.mark.asyncio
async def test_a_response_that_names_reauth_still_reaches_its_worker() -> None:
    """The reader parses a frame as a REAUTH only once it finds the type's
    name in it, quotes and all, as it is in a file whose contents are just
    that word. Such a response is still the answer to a request: it goes to
    the worker that asked for it, and nothing in it is checked as a token."""
    checked: list[str] = []

    async def on_reauth(token: str) -> int:
        checked.append(token)
        return 1_234

    relay = RedisShimRelay(FakeRedis())
    async with _relay_serving(on_reauth, relay) as (websocket, serve):
        presence = await relay.get_presence("session-1")
        assert presence is not None
        worker = await relay.open_transport(presence)
        await worker.send_text(_envelope("FILE_READ", "read-1", {"path": "notes.txt"}))
        sent = json.loads(await asyncio.wait_for(websocket.outbound.get(), 5))
        assert sent["id"] == "read-1"

        contents = _envelope("FILE_CONTENTS", "read-1", {"content": "REAUTH"})
        # It passes the reader's first look, as a REAUTH frame does.
        assert '"REAUTH"' in contents
        await websocket.inbound.put(contents)
        async with contextlib.aclosing(worker.iter_text()) as responses:
            response = await asyncio.wait_for(anext(responses), 5)

        assert response == contents
        assert checked == []
        assert websocket.outbound.empty()
        assert not serve.done()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_checks_without_a_limit")
async def test_reauths_are_checked_one_at_a_time() -> None:
    """Each check may swap the token the connection is held to, so a REAUTH
    that comes while another is checked waits for it."""
    started: list[str] = []
    checking = asyncio.Event()
    release = asyncio.Event()

    async def on_reauth(token: str) -> int:
        started.append(token)
        checking.set()
        await release.wait()
        return 1_234

    redis = FakeRedis()
    relay = RedisShimRelay(redis)
    async with _relay_serving(on_reauth, relay) as (websocket, serve):
        presence = await relay.get_presence("session-1")
        assert presence is not None
        await websocket.inbound.put(_reauth_frame("r-1", "first"))
        await websocket.inbound.put(_reauth_frame("r-2", "second"))
        # Read after both: once it is stored, both have been handed over.
        await websocket.inbound.put(_envelope("STATUS", "status-1", {}))
        await _stored(redis, status_stream_key("session-1", presence.connection_id))
        await asyncio.wait_for(checking.wait(), 5)

        assert started == ["first"]
        release.set()
        replies = [await _answer(websocket) for _ in range(2)]
        assert [(reply["type"], reply["id"]) for reply in replies] == [
            ("ACK", "r-1"),
            ("ACK", "r-2"),
        ]
        assert started == ["first", "second"]
        assert not serve.done()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_checks_without_a_limit")
async def test_a_reauth_past_those_that_may_wait_is_refused_at_once() -> None:
    """The companion has one REAUTH out at a time; one past the few that may
    wait while another is checked is told to try again, without being looked
    at, and the connection goes on."""
    waiting = relay_module.MAX_WAITING_REAUTHS
    checking = asyncio.Event()
    release = asyncio.Event()

    async def on_reauth(token: str) -> int:
        checking.set()
        await release.wait()
        return 1_234

    async with _relay_serving(on_reauth) as (websocket, serve):
        await websocket.inbound.put(_reauth_frame("r-0", "t"))
        await asyncio.wait_for(checking.wait(), 5)
        for n in range(1, waiting + 2):
            await websocket.inbound.put(_reauth_frame(f"r-{n}", "t"))

        refused = await _answer(websocket)
        assert refused["type"] == "ERROR" and refused["id"] == f"r-{waiting + 1}"
        assert refused["payload"]["code"] == "INTERNAL_ERROR"
        assert refused["payload"]["fatal"] is False
        assert "try again" in refused["payload"]["message"]

        release.set()
        replies = [await _answer(websocket) for _ in range(waiting + 1)]
        assert [(reply["type"], reply["id"]) for reply in replies] == [
            ("ACK", f"r-{n}") for n in range(waiting + 1)
        ]
        assert not serve.done()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_checks_without_a_limit")
@pytest.mark.parametrize("check", ["takes the cancel", "loses the cancel"])
async def test_a_reauth_checked_when_the_connection_ends_is_cancelled(
    check: str,
) -> None:
    """The connection's end cancels a check under way, as it does the
    connection's other work, and is not held up by it. A check can lose that
    cancel (anyio's connect drops one) and finish as if none came; the
    connection still ends."""
    checking = asyncio.Event()
    cancelled = asyncio.Event()

    async def on_reauth(token: str) -> int:
        checking.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            if check == "takes the cancel":
                raise
        return 1_234

    async with _relay_serving(on_reauth) as (websocket, serve):
        await websocket.inbound.put(_reauth_frame("r-1", "t"))
        await asyncio.wait_for(checking.wait(), 5)
        await websocket.close()

        await asyncio.wait_for(serve, 5)
        assert cancelled.is_set()
