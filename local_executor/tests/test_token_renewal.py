"""Renewing the access token on the open connection (REAUTH).

The platform ends a connection the moment its access token runs out, which
dropped a shim and the chats on it every hour. A shim that advertises
`token_refresh` is told when its token runs out, and sends the next one on the
open connection before then.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

import autogpt_local_executor.daemon as daemon_module
from autogpt_local_executor.audit import AuditWriter
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import DaemonAuthenticationError, ShimDaemon
from autogpt_local_executor.protocol import (
    AckMessage,
    AckPayload,
    HelloAckMessage,
    HelloAckPayload,
    MessageType,
    dump_message,
    make_error,
    make_reauth,
    now_ts,
    parse_message,
)


def _daemon(tmp_path: Path, *, session_id: str | None = "session-1") -> ShimDaemon:
    """A chat's session, or with no session_id the machine's own connection."""
    config = ShimConfig(
        session_id=session_id,
        machine_id="machine-1",
        allowed_root=tmp_path,
        audit_log_path=tmp_path / "audit.log",
    )
    daemon = ShimDaemon(config, token_store=object(), audit=MagicMock(spec=AuditWriter))
    daemon._running = True
    daemon._connection_token = "old-token"
    return daemon


class _Socket:
    """Records what the shim sends, and answers a REAUTH the way the platform
    would, as `answer` says, after leaving the first `unanswered` alone."""

    def __init__(self, daemon: ShimDaemon, answer: Any, *, unanswered: int = 0) -> None:
        self.daemon = daemon
        self.answer = answer
        self.unanswered = unanswered
        self.frames: list[dict[str, Any]] = []
        self.reauths: list[dict[str, Any]] = []
        self._answers: list[asyncio.Task[None]] = []

    async def send(self, raw: str) -> None:
        frame = json.loads(raw)
        self.frames.append(frame)
        if frame["type"] != MessageType.REAUTH:
            return
        self.reauths.append(frame)
        if self.answer is not None and len(self.reauths) > self.unanswered:
            self._answers.append(asyncio.ensure_future(self._reply(frame["id"])))

    async def _reply(self, message_id: str) -> None:
        reply = self.answer(message_id)
        await self.daemon._on_frame(self, dump_message(reply))


def _ack(expires_at: int):
    def answer(message_id: str) -> AckMessage:
        return AckMessage(
            id=message_id,
            ts=now_ts(),
            payload=AckPayload(ok=True, access_token_expires_at=expires_at),
        )

    return answer


def _refusal(message_id: str):
    return make_error(message_id, "AUTH_FAILED", "The access token is not valid.")


def _could_not_check(message_id: str):
    return make_error(
        message_id,
        "INTERNAL_ERROR",
        "The platform could not check the new token; try again shortly.",
    )


def _tokens(daemon: ShimDaemon, monkeypatch: pytest.MonkeyPatch, *results: Any) -> list[dict]:
    """What the daemon's token lookups give, in turn: a string is a token, an
    exception is raised. Each call's arguments are returned."""
    calls: list[dict] = []
    queue = list(results)

    async def get_token(*, refresh_on_fail: bool, rejected_token: str | None = None):
        calls.append({"refresh_on_fail": refresh_on_fail, "rejected_token": rejected_token})
        result = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(daemon, "_get_access_token", get_token)
    return calls


@pytest.fixture(autouse=True)
def _quick_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the wait between tries. An answer's wait stays as it is: an answer
    # that comes doesn't wait it out, and a short one ran out on a slow runner.
    monkeypatch.setattr(daemon_module, "REAUTH_RETRY_SECONDS", 0.01)


async def test_a_renewal_sends_the_refreshed_token_and_returns_its_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = _daemon(tmp_path)
    ws = _Socket(daemon, _ack(int(time.time()) + 3600))
    daemon._ws = ws
    calls = _tokens(daemon, monkeypatch, "new-token")

    expires_at = int(time.time()) + 200
    renewed = await daemon._renew_access_token(ws, expires_at)

    assert renewed is not None and renewed > expires_at
    assert [frame["payload"] for frame in ws.reauths] == [{"access_token": "new-token"}]
    # It asks for a refresh of the token this connection was made with, so a
    # token another session of this computer already refreshed is used as it is.
    assert calls == [{"refresh_on_fail": True, "rejected_token": "old-token"}]
    assert daemon._connection_token == "new-token"
    assert daemon._reauth_waiters == {}


async def test_a_refusal_ends_the_renewal_without_raising_and_keeps_the_old_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    daemon = _daemon(tmp_path)
    ws = _Socket(daemon, _refusal)
    daemon._ws = ws
    _tokens(daemon, monkeypatch, "new-token")

    with caplog.at_level("WARNING"):
        renewed = await daemon._renew_access_token(ws, int(time.time()) + 200)

    assert renewed is None
    # A token the platform refused is refused again: it isn't sent twice.
    assert len(ws.reauths) == 1
    assert daemon._connection_token == "old-token"
    assert "did not take the renewed access token" in caplog.text
    # The token is a secret: it is not written to the log.
    assert "new-token" not in caplog.text


async def test_a_token_the_platform_could_not_check_is_sent_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lookup that failed on the platform (its database out of reach for a
    moment) used to end the renewal, so the connection closed at the old
    token's end as before."""
    daemon = _daemon(tmp_path)
    expires_at = int(time.time()) + 3600
    answers = iter([_could_not_check, _ack(expires_at)])
    ws = _Socket(daemon, lambda message_id: next(answers)(message_id))
    daemon._ws = ws
    _tokens(daemon, monkeypatch, "new-token")

    renewed = await daemon._renew_access_token(ws, int(time.time()) + 200)

    assert renewed == expires_at
    assert [frame["payload"]["access_token"] for frame in ws.reauths] == ["new-token"] * 2
    assert daemon._connection_token == "new-token"


async def test_no_answer_in_time_is_sent_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(daemon_module, "REAUTH_ANSWER_SECONDS", 0.05)
    daemon = _daemon(tmp_path)
    expires_at = int(time.time()) + 3600
    ws = _Socket(daemon, _ack(expires_at), unanswered=1)
    daemon._ws = ws
    _tokens(daemon, monkeypatch, "new-token")

    renewed = await daemon._renew_access_token(ws, int(time.time()) + 200)

    assert renewed == expires_at
    # At least twice: the first wait ran out, and each wait after it is short
    # enough to run out on a slow runner too, which is sent again in turn.
    assert len(ws.reauths) >= 2
    assert daemon._connection_token == "new-token"


async def test_a_platform_that_never_could_check_is_asked_until_the_old_token_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past the old token's end the platform has closed the connection, and
    the reconnect brings a new token."""
    daemon = _daemon(tmp_path)
    ws = _Socket(daemon, _could_not_check)
    daemon._ws = ws
    _tokens(daemon, monkeypatch, "new-token")

    renewed = await asyncio.wait_for(
        daemon._renew_access_token(ws, int(time.time()) + 2), timeout=10
    )

    assert renewed is None
    assert ws.reauths


# The daemon's own times, read before any test shortens them.
ANSWER_SECONDS = daemon_module.REAUTH_ANSWER_SECONDS
RETRY_SECONDS = daemon_module.REAUTH_RETRY_SECONDS


def _the_daemons_clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The daemon's clock, the test's own: it moves when the daemon sleeps,
    by as long as it sleeps, and when the test moves it."""
    clock = SimpleNamespace(now=1_000_000.0)
    real_sleep = asyncio.sleep

    async def sleep(seconds: float) -> None:
        clock.now += max(0.0, seconds)
        await real_sleep(0)

    monkeypatch.setattr(
        daemon_module,
        "time",
        SimpleNamespace(time=lambda: clock.now, strftime=time.strftime, localtime=time.localtime),
    )
    monkeypatch.setattr(daemon_module.asyncio, "sleep", sleep)
    return clock


class _PlatformOnTheClock(_Socket):
    """`_Socket` on the daemon's clock: it notes when each REAUTH came, and
    one it leaves unanswered moves the clock on by the time the daemon waits
    for an answer, which runs out in a moment of real time."""

    def __init__(self, daemon: ShimDaemon, answer: Any, clock: SimpleNamespace) -> None:
        super().__init__(daemon, answer)
        self.clock = clock
        self.sent_at: list[float] = []

    async def send(self, raw: str) -> None:
        if json.loads(raw)["type"] == MessageType.REAUTH:
            self.sent_at.append(self.clock.now)
            if self.answer is None:
                self.clock.now += ANSWER_SECONDS
        await super().send(raw)


@pytest.mark.parametrize("platform", ["answers nothing", "cannot check the token"])
async def test_a_renewal_is_tried_once_a_retry_interval_until_the_old_token_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    """Tries are REAUTH_RETRY_SECONDS apart, from when each began. A try the
    platform never answered had already waited REAUTH_ANSWER_SECONDS for it,
    and the whole interval after that put such tries twice as far apart:
    half as many before the old token ran out, and the last one could be
    lost. One the platform answers at once still waits out the interval."""
    clock = _the_daemons_clock(monkeypatch)
    monkeypatch.setattr(daemon_module, "REAUTH_RETRY_SECONDS", RETRY_SECONDS)
    monkeypatch.setattr(daemon_module, "REAUTH_ANSWER_SECONDS", 0.01)
    daemon = _daemon(tmp_path)
    answer = None if platform == "answers nothing" else _could_not_check
    ws = _PlatformOnTheClock(daemon, answer, clock)
    daemon._ws = ws
    _tokens(daemon, monkeypatch, "new-token")
    start = clock.now

    renewed = await asyncio.wait_for(
        daemon._renew_access_token(ws, int(start + 4 * RETRY_SECONDS)), timeout=10
    )

    assert renewed is None
    assert [at - start for at in ws.sent_at] == [n * RETRY_SECONDS for n in range(4)]


async def test_an_answer_that_comes_after_the_wait_goes_nowhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Still the answer to that REAUTH. Taken for a request on the machine's
    connection, it was answered with an ERROR under its id, a response the
    platform had no request for, and that ended the platform's side."""
    monkeypatch.setattr(daemon_module, "REAUTH_ANSWER_SECONDS", 0.05)
    daemon = _daemon(tmp_path, session_id=None)
    ws = _Socket(daemon, None)
    daemon._ws = ws

    assert await daemon._send_reauth(ws, "new-token") is None
    late = _ack(int(time.time()) + 3600)(ws.reauths[0]["id"])
    await daemon._on_frame(ws, dump_message(late))
    await asyncio.sleep(0)

    assert [frame["type"] for frame in ws.frames] == [MessageType.REAUTH]
    assert daemon._pending_requests == 0
    assert not daemon._dispatch_tasks
    assert daemon._reauth_waiters == {}


async def test_a_token_that_cannot_be_had_yet_is_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = _daemon(tmp_path)
    ws = _Socket(daemon, _ack(int(time.time()) + 3600))
    daemon._ws = ws
    calls = _tokens(daemon, monkeypatch, RuntimeError("keychain locked"), "new-token")

    assert await daemon._renew_access_token(ws, int(time.time()) + 200) is not None
    assert len(calls) == 2
    assert [frame["payload"]["access_token"] for frame in ws.reauths] == ["new-token"]


async def test_a_refused_sign_in_leaves_it_to_the_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = _daemon(tmp_path)
    ws = _Socket(daemon, _ack(int(time.time()) + 3600))
    daemon._ws = ws
    _tokens(daemon, monkeypatch, DaemonAuthenticationError("sign in again"))

    assert await daemon._renew_access_token(ws, int(time.time()) + 200) is None
    assert ws.reauths == []


async def test_it_stops_trying_once_the_old_token_has_run_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = _daemon(tmp_path)
    ws = _Socket(daemon, _ack(int(time.time()) + 3600))
    daemon._ws = ws
    calls = _tokens(daemon, monkeypatch, RuntimeError("endpoint unreachable"))

    assert await daemon._renew_access_token(ws, int(time.time()) - 1) is None
    assert calls == []


async def test_the_task_renews_before_the_token_ends_and_again_for_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = _daemon(tmp_path)
    ws = _Socket(daemon, _ack(int(time.time()) + 3600))
    daemon._ws = ws
    _tokens(daemon, monkeypatch, "new-token")
    waits: list[float] = []
    real_sleep = asyncio.sleep

    async def sleep(seconds: float) -> None:
        waits.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(daemon_module.asyncio, "sleep", sleep)
    expires_at = int(time.time()) + 1000
    task = asyncio.ensure_future(daemon._token_renewal(ws, expires_at))
    deadline = time.monotonic() + 5
    while len(ws.reauths) < 2:
        assert time.monotonic() < deadline, "the second renewal never came"
        await real_sleep(0.005)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    # The first wait is until the lead before the token's end, spread so that
    # shims signed in together don't refresh together; the next is an hour on.
    lead, spread = daemon_module.REAUTH_LEAD_SECONDS, daemon_module.REAUTH_SPREAD_SECONDS
    assert 1000 - lead - spread - 5 <= waits[0] <= 1000 - lead + 5
    assert waits[1] > 3000


async def test_the_task_ends_when_a_renewal_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = _daemon(tmp_path)
    ws = _Socket(daemon, _refusal)
    daemon._ws = ws
    _tokens(daemon, monkeypatch, "new-token")
    monkeypatch.setattr(daemon_module, "REAUTH_LEAD_SECONDS", 10_000.0)

    await asyncio.wait_for(daemon._token_renewal(ws, int(time.time()) + 100), timeout=5)
    assert len(ws.reauths) == 1


@pytest.mark.parametrize(
    ("lifetime", "every"),
    [(120, 60.0), (45, RETRY_SECONDS)],
    ids=["at half of what is left", "never sooner than the retry interval"],
)
async def test_short_lived_tokens_are_renewed_with_a_pause_between(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lifetime: int, every: float
) -> None:
    """Each renewal began REAUTH_LEAD_SECONDS before the token's end, which
    for a token that lasts no longer than that (or on a clock that runs
    ahead) is at once: a platform that hands out 2-minute tokens was sent
    REAUTH after REAUTH, each a refresh of the sign-in and a check on the
    platform, with no pause until the connection ended. The first renewal
    keeps its time; each after it waits."""
    real_sleep = asyncio.sleep
    clock = _the_daemons_clock(monkeypatch)
    monkeypatch.setattr(daemon_module, "REAUTH_RETRY_SECONDS", RETRY_SECONDS)
    daemon = _daemon(tmp_path)
    ws = _PlatformOnTheClock(
        daemon, lambda message_id: _ack(int(clock.now) + lifetime)(message_id), clock
    )
    daemon._ws = ws
    _tokens(daemon, monkeypatch, "new-token")
    start = clock.now
    window = 20 * 60
    # Renewals with no pause never move the daemon's clock, so their count is
    # capped too: past the cap the test fails rather than hangs.
    cap = 100
    renewal = asyncio.ensure_future(daemon._token_renewal(ws, int(start) + lifetime - 5))
    try:
        # Past the window, not at its end: the clock gets there only once
        # the renewal due at the end has been sent.
        while not renewal.done() and clock.now <= start + window and len(ws.reauths) < cap:
            await real_sleep(0)
    finally:
        renewal.cancel()
        await asyncio.gather(renewal, return_exceptions=True)

    assert len(ws.reauths) < cap, "renewed again and again with no pause"
    sent = [at - start for at in ws.sent_at if at <= start + window]
    assert sent == [n * every for n in range(int(window // every) + 1)]


@pytest.mark.parametrize("acked", ["the same end", "a sooner end"])
async def test_a_renewal_that_ends_no_later_is_the_last_on_the_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, acked: str
) -> None:
    """A new token that runs out no later than the one it replaced bought no
    time, and renewing it again would ask the same of the platform until that
    end came. The platform closes the connection then (4401), and the
    reconnect brings a refreshed token, as before REAUTH."""
    clock = _the_daemons_clock(monkeypatch)
    monkeypatch.setattr(daemon_module, "REAUTH_RETRY_SECONDS", RETRY_SECONDS)
    daemon = _daemon(tmp_path)
    expires_at = int(clock.now) + 3600
    # Sooner, but still after the renewal is sent (300 to 360 s before the end).
    renewed = expires_at if acked == "the same end" else expires_at - 60
    ws = _PlatformOnTheClock(daemon, _ack(renewed), clock)
    daemon._ws = ws
    _tokens(daemon, monkeypatch, "new-token")

    with caplog.at_level("WARNING"):
        await asyncio.wait_for(daemon._token_renewal(ws, expires_at), timeout=10)

    assert len(ws.reauths) == 1
    assert daemon._access_expires_at == renewed
    assert "not renewed again on this connection" in caplog.text


async def test_an_answer_for_no_renewal_is_not_taken_for_one(tmp_path: Path) -> None:
    daemon = _daemon(tmp_path)
    ws = _Socket(daemon, None)
    daemon._ws = ws
    waiter: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
    daemon._reauth_waiters["waiting"] = waiter

    await daemon._on_frame(ws, dump_message(_ack(1)("another-id")))

    assert not waiter.done()


def _handshake_socket(daemon: ShimDaemon, **payload: Any):
    ws = MagicMock()
    sent: list[str] = []

    async def send(raw: str) -> None:
        sent.append(raw)

    async def recv() -> str:
        hello = json.loads(sent[0])
        return dump_message(
            HelloAckMessage(
                id=hello["id"],
                ts=now_ts(),
                payload=HelloAckPayload(
                    session_id="session-1", connection_id="connection-1", **payload
                ),
            )
        )

    ws.send = send
    ws.recv = recv
    return ws, sent


async def test_hello_offers_token_refresh_and_the_expiry_is_kept(tmp_path: Path) -> None:
    daemon = _daemon(tmp_path)
    expires_at = int(time.time()) + 3600
    ws, sent = _handshake_socket(
        daemon,
        granted_capabilities=["files", "token_refresh"],
        access_token_expires_at=expires_at,
    )

    await daemon._handshake(ws)

    assert "token_refresh" in json.loads(sent[0])["payload"]["capabilities"]
    assert daemon._access_expires_at == expires_at


async def test_an_expiry_the_platform_did_not_grant_renewal_for_is_ignored(
    tmp_path: Path,
) -> None:
    daemon = _daemon(tmp_path)
    ws, _ = _handshake_socket(
        daemon,
        granted_capabilities=["files"],
        access_token_expires_at=int(time.time()) + 3600,
    )

    await daemon._handshake(ws)

    assert daemon._access_expires_at is None


async def test_a_platform_that_sends_no_expiry_starts_no_renewal(tmp_path: Path) -> None:
    daemon = _daemon(tmp_path)
    ws, _ = _handshake_socket(daemon, granted_capabilities=["files", "token_refresh"])

    await daemon._handshake(ws)

    assert daemon._access_expires_at is None


class _ConnectionOnTheClock(_PlatformOnTheClock):
    """A whole connection for `_run_session`, on the daemon's clock: HELLO
    is answered with a HELLO_ACK that grants `granted` and says the token
    runs out at `expires_at`, no REAUTH is answered, and nothing else comes
    until the platform ends the connection (`end`)."""

    def __init__(
        self,
        daemon: ShimDaemon,
        clock: SimpleNamespace,
        *,
        granted: list[str],
        expires_at: int,
    ) -> None:
        super().__init__(daemon, None, clock)
        self.granted = granted
        self.expires_at = expires_at
        # The session is up and reads what the platform sends; a REAUTH came.
        self.reading = asyncio.Event()
        self.reauthed = asyncio.Event()
        self._ended = asyncio.Event()

    async def send(self, raw: str) -> None:
        await super().send(raw)
        if self.reauths:
            self.reauthed.set()

    async def recv(self) -> str:
        return dump_message(
            HelloAckMessage(
                id=self.frames[0]["id"],
                ts=now_ts(),
                payload=HelloAckPayload(
                    session_id="session-1",
                    connection_id="connection-1",
                    granted_capabilities=self.granted,
                    access_token_expires_at=self.expires_at,
                ),
            )
        )

    def __aiter__(self) -> _ConnectionOnTheClock:
        return self

    async def __anext__(self) -> str:
        self.reading.set()
        await self._ended.wait()
        raise StopAsyncIteration

    def end(self) -> None:
        self._ended.set()


async def test_a_session_granted_token_refresh_renews_in_time_and_stops_with_the_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A HELLO_ACK that grants `token_refresh` starts the renewal, which
    sends REAUTH before the token runs out: without it, the platform ends
    the connection at the token's end, every hour. The connection's end
    stops the renewal and lets go of the REAUTH it still waits on."""
    clock = _the_daemons_clock(monkeypatch)
    daemon = _daemon(tmp_path)
    _tokens(daemon, monkeypatch, "new-token")
    expires_at = int(clock.now) + 3600
    ws = _ConnectionOnTheClock(
        daemon, clock, granted=["files", "token_refresh"], expires_at=expires_at
    )
    session = asyncio.ensure_future(daemon._run_session(ws))
    try:
        await asyncio.wait_for(ws.reauthed.wait(), timeout=10)
        renewal = daemon._token_renewal_task
        # Unanswered, so the renewal is still waiting for the answer.
        assert renewal is not None and not renewal.done()
        assert list(daemon._reauth_waiters) == [ws.reauths[0]["id"]]
    finally:
        ws.end()
        await asyncio.wait_for(session, timeout=10)

    # Before the token's end, and no sooner than the lead and the spread
    # before it: the renewal goes by the HELLO_ACK's expiry.
    lead, spread = daemon_module.REAUTH_LEAD_SECONDS, daemon_module.REAUTH_SPREAD_SECONDS
    assert expires_at - lead - spread <= ws.sent_at[0] < expires_at
    assert [frame["payload"] for frame in ws.reauths] == [{"access_token": "new-token"}]
    assert renewal.cancelled()
    assert daemon._reauth_waiters == {}
    assert daemon._token_renewal_task is None


async def test_a_session_not_granted_token_refresh_sends_no_reauth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A platform that did not take up `token_refresh` answers no REAUTH, so
    none is sent however long the token lasts: the platform ends the
    connection at the token's end, and the reconnect brings a refreshed
    token. The expiry is sent all the same here: the grant alone decides."""
    real_sleep = asyncio.sleep
    clock = _the_daemons_clock(monkeypatch)
    daemon = _daemon(tmp_path)
    _tokens(daemon, monkeypatch, "new-token")
    expires_at = int(clock.now) + 3600
    ws = _ConnectionOnTheClock(daemon, clock, granted=["files"], expires_at=expires_at)
    session = asyncio.ensure_future(daemon._run_session(ws))
    try:
        await asyncio.wait_for(ws.reading.wait(), timeout=10)
        # The token's whole life goes by on the daemon's clock, a step at a
        # time, each with a turn of the event loop.
        while clock.now <= expires_at:
            clock.now += 60
            await real_sleep(0)
        assert daemon._token_renewal_task is None
    finally:
        ws.end()
        await asyncio.wait_for(session, timeout=10)

    assert ws.reauths == []


def test_reauth_frames_round_trip_without_the_token_in_their_repr() -> None:
    frame = make_reauth("secret-token")
    parsed = parse_message(dump_message(frame))

    assert parsed.type == MessageType.REAUTH
    assert parsed.payload.access_token == "secret-token"
    assert "secret-token" not in repr(parsed)


def test_an_ack_carries_the_new_expiry() -> None:
    parsed = parse_message(
        json.dumps(
            {
                "type": "ACK",
                "id": "1",
                "ts": 1.0,
                "payload": {"ok": True, "access_token_expires_at": 1_900_000_000},
            }
        )
    )

    assert parsed.payload.access_token_expires_at == 1_900_000_000
