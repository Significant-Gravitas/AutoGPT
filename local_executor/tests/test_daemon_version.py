"""Tests for the daemon's wire-protocol version negotiation (#35).

These tests mock the WebSocket end-to-end — no live network. They focus on
the handshake-level behavior: HELLO carries `protocol_version`, the
daemon respects the platform's HELLO_ACK negotiation, and a major
mismatch triggers WS close code 4426 plus a `_disable_reconnect` flag
that suppresses the auto-reconnect loop.
"""

from __future__ import annotations

import asyncio
import json
import logging
import traceback
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor.audit import AuditWriter
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import (
    WS_CLOSE_PROTOCOL_VERSION_MISMATCH,
    DaemonAuthenticationError,
    ShimDaemon,
)
from autogpt_local_executor.protocol import (
    VERSION,
    ErrorCode,
    ErrorMessage,
    ExecuteCommandMessage,
    ExecuteCommandPayload,
    FileStatMessage,
    FileStatPayload,
    HelloAckMessage,
    HelloAckPayload,
    ProtocolVersionMismatch,
    dump_message,
    new_id,
    now_ts,
)


class _FakeWebSocket:
    """Minimal WS double — collects sent frames, replays a script of inbound
    raw strings, and records close() calls.

    The script is consumed in order. `recv()` after the script is exhausted
    raises asyncio.CancelledError so the daemon's inbound loop exits cleanly.
    """

    def __init__(self, inbound: list[str]) -> None:
        self._inbound = list(inbound)
        self.sent: list[str] = []
        self.close_calls: list[dict[str, Any]] = []
        self._closed = False

    async def send(self, raw: str) -> None:
        if self._closed:
            raise RuntimeError("send after close")
        self.sent.append(raw)

    async def recv(self) -> str:
        if not self._inbound:
            # Simulate "no more frames" by parking forever; tests assert
            # behavior before this point.
            await asyncio.sleep(3600)
            raise AssertionError("recv() should not block this long in tests")
        raw = self._inbound.pop(0)
        payload = json.loads(raw)
        if payload.get("type") == "HELLO_ACK" and payload.get("id") == "__HELLO_ID__":
            payload["id"] = json.loads(self.sent[0])["id"]
            return json.dumps(payload)
        return raw

    async def close(self, *, code: int = 1000, reason: str = "") -> None:
        self.close_calls.append({"code": code, "reason": reason})
        self._closed = True


@pytest.fixture()
def shim_config(tmp_path: Path) -> ShimConfig:
    return ShimConfig(
        allowed_root=tmp_path / "workspace",
        audit_log_path=tmp_path / "audit.log",
        session_id="test-session",
        machine_id="test-machine",
    )


@pytest.fixture()
def daemon(shim_config: ShimConfig) -> ShimDaemon:
    audit = AuditWriter(path=shim_config.audit_log_path, audit_key=b"a" * 32)
    return ShimDaemon(shim_config, token_store=object(), audit=audit)


def _make_hello_ack(protocol_version: str = VERSION, **overrides: Any) -> str:
    payload = HelloAckPayload(
        session_id=overrides.pop("session_id", "test-session"),
        granted_capabilities=overrides.pop("granted_capabilities", ["files"]),
        max_file_size_bytes=overrides.pop("max_file_size_bytes", 1024),
        command_timeout_seconds=overrides.pop("command_timeout_seconds", 30),
        max_concurrent=overrides.pop("max_concurrent", 4),
        protocol_version=protocol_version,
    )
    return dump_message(HelloAckMessage(id="__HELLO_ID__", ts=now_ts(), payload=payload))


async def test_hello_includes_protocol_version(daemon: ShimDaemon) -> None:
    """The HELLO frame the daemon sends advertises VERSION as protocol_version."""
    ws = _FakeWebSocket(inbound=[_make_hello_ack()])
    await daemon._handshake(ws)
    assert len(ws.sent) == 1
    hello = json.loads(ws.sent[0])
    assert hello["type"] == "HELLO"
    assert hello["payload"]["protocol_version"] == VERSION
    # Envelope-level version too.
    assert hello["version"] == VERSION


async def test_hello_never_advertises_recording_preview(
    daemon: ShimDaemon, shim_config: ShimConfig
) -> None:
    shim_config.enable_recording = True

    hello = await daemon._build_hello()

    assert "recording" not in hello.payload.capabilities
    assert hello.payload.recording_channels == []
    assert hello.payload.recording_routes == []


async def test_handshake_negotiates_minor_floor(daemon: ShimDaemon) -> None:
    """Platform advertises a higher minor; shim wins the floor."""
    ws = _FakeWebSocket(inbound=[_make_hello_ack(protocol_version="2.9")])
    await daemon._handshake(ws)
    # Effective version is min(shim_minor, platform_minor) on shared major.
    shim_major = int(VERSION.split(".")[0])
    shim_minor = int(VERSION.split(".")[1])
    expected = f"{shim_major}.{min(shim_minor, 9)}"
    assert daemon._negotiated_version == expected


async def test_handshake_negotiates_when_shim_higher_minor(
    daemon: ShimDaemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Platform reports an older minor; negotiation floors to platform's.
    With both on 2.0, a handshake that took the shim's own minor would pass
    as well, so the shim speaks 2.1 here."""
    import autogpt_local_executor.daemon as daemon_module

    monkeypatch.setattr(daemon_module, "PROTOCOL_VERSION", "2.1")
    ws = _FakeWebSocket(inbound=[_make_hello_ack(protocol_version="2.0")])
    await daemon._handshake(ws)

    assert daemon._negotiated_version == "2.0"


async def test_handshake_uses_lower_server_limits_without_raising_local_ceilings(
    daemon: ShimDaemon,
) -> None:
    daemon.config.max_concurrent = 3
    daemon.config.command_timeout_seconds = 20
    daemon.config.max_file_size_bytes = 2000
    daemon._local_max_concurrent = 3
    daemon._local_command_timeout_seconds = 20
    daemon._local_max_file_size_bytes = 2000
    ws = _FakeWebSocket(
        inbound=[
            _make_hello_ack(
                max_concurrent=100,
                command_timeout_seconds=300,
                max_file_size_bytes=100_000,
            )
        ]
    )

    await daemon._handshake(ws)

    assert daemon.config.max_concurrent == 3
    assert daemon.config.command_timeout_seconds == 20
    assert daemon.config.max_file_size_bytes == 2000

    ws = _FakeWebSocket(
        inbound=[
            _make_hello_ack(
                max_concurrent=2,
                command_timeout_seconds=10,
                max_file_size_bytes=1000,
            )
        ]
    )
    await daemon._handshake(ws)
    assert daemon.config.max_concurrent == 2
    assert daemon.config.command_timeout_seconds == 10
    assert daemon.config.max_file_size_bytes == 1000


async def test_handshake_rejects_mismatched_correlation_id(daemon: ShimDaemon) -> None:
    raw = json.loads(_make_hello_ack())
    raw["id"] = "wrong-id"
    ws = _FakeWebSocket(inbound=[json.dumps(raw)])

    with pytest.raises(RuntimeError, match="id does not match"):
        await daemon._handshake(ws)

    assert ws.close_calls[-1]["code"] == 4400


async def test_handshake_rejects_mismatched_session(daemon: ShimDaemon) -> None:
    ws = _FakeWebSocket(inbound=[_make_hello_ack(session_id="another-session")])

    with pytest.raises(DaemonAuthenticationError, match="session"):
        await daemon._handshake(ws)

    assert ws.close_calls[-1]["code"] == 4403


class _CloseFails(_FakeWebSocket):
    async def close(self, *, code: int = 1000, reason: str = "") -> None:
        await super().close(code=code, reason=reason)
        raise OSError("the connection was reset")


async def test_a_close_that_fails_keeps_why_the_handshake_failed(daemon: ShimDaemon) -> None:
    """The close's error replaced the session mismatch, so run() took it for
    a dropped connection and reconnected instead of stopping."""
    ws = _CloseFails(inbound=[_make_hello_ack(session_id="another-session")])

    with pytest.raises(DaemonAuthenticationError, match="session"):
        await daemon._handshake(ws)

    assert ws.close_calls[-1]["code"] == 4403


@pytest.mark.parametrize(
    ("turned_off", "capability"),
    [("enable_shell", "shell"), ("enable_computer_use", "computer_use")],
)
async def test_handshake_rejects_unadvertised_capability(
    daemon: ShimDaemon, shim_config: ShimConfig, turned_off: str, capability: str
) -> None:
    """Commands and computer use are on unless a person turned one off.
    What they turned off is not advertised, and the platform can't turn it
    back on by granting it."""
    setattr(shim_config, turned_off, False)
    ws = _FakeWebSocket(inbound=[_make_hello_ack(granted_capabilities=["files", capability])])

    with pytest.raises(RuntimeError, match="did not advertise"):
        await daemon._handshake(ws)

    assert ws.close_calls[-1]["code"] == 4400


async def test_platform_grant_is_enforced_at_dispatch(
    daemon: ShimDaemon, shim_config: ShimConfig
) -> None:
    shim_config.enable_shell = True
    ws = _FakeWebSocket(inbound=[_make_hello_ack(granted_capabilities=["files"])])
    await daemon._handshake(ws)
    request = ExecuteCommandMessage(
        id=new_id(),
        ts=now_ts(),
        payload=ExecuteCommandPayload(argv=["echo"]),
    )

    response = await daemon._handle(request)

    assert isinstance(response, ErrorMessage)
    assert response.payload.code == ErrorCode.CAPABILITY_NOT_GRANTED


async def test_platform_can_withhold_advertised_file_capability(
    daemon: ShimDaemon, shim_config: ShimConfig
) -> None:
    ws = _FakeWebSocket(inbound=[_make_hello_ack(granted_capabilities=[])])
    await daemon._handshake(ws)
    request = FileStatMessage(
        id=new_id(),
        ts=now_ts(),
        payload=FileStatPayload(path=str(shim_config.allowed_root / "file.txt")),
    )

    response = await daemon._handle(request)

    assert isinstance(response, ErrorMessage)
    assert response.payload.code == ErrorCode.CAPABILITY_NOT_GRANTED


async def test_handshake_major_mismatch_closes_with_4426(daemon: ShimDaemon) -> None:
    """A platform announcing a different major triggers close-code 4426
    with a structured JSON reason and raises ProtocolVersionMismatch."""
    ws = _FakeWebSocket(inbound=[_make_hello_ack(protocol_version="1.1")])
    with pytest.raises(ProtocolVersionMismatch) as exc_info:
        await daemon._handshake(ws)
    err = exc_info.value
    assert err.shim_max == VERSION
    assert err.platform_max == "1.1"
    # ws.close() called with the structured close reason.
    assert ws.close_calls, "expected ws.close() to be invoked"
    call = ws.close_calls[-1]
    assert call["code"] == WS_CLOSE_PROTOCOL_VERSION_MISMATCH == 4426
    reason = json.loads(call["reason"])
    assert reason["error"] == "PROTOCOL_VERSION_MISMATCH"
    assert reason["shim_max"] == VERSION
    assert reason["platform_max"] == "1.1"
    # The hint stays in the log: with it the reason is 230 bytes, and a close
    # frame refuses anything over 123 (RFC 6455 §5.5), so nothing was sent.
    assert "hint" not in reason
    _assert_sendable_close(4426, call["reason"])


async def test_a_long_platform_version_still_leaves_a_sendable_4426(daemon: ShimDaemon) -> None:
    ws = _FakeWebSocket(inbound=[_make_hello_ack(protocol_version="3." + "0" * 200)])
    with pytest.raises(ProtocolVersionMismatch):
        await daemon._handshake(ws)

    call = ws.close_calls[-1]
    assert call["code"] == 4426
    assert json.loads(call["reason"]) == {"error": "PROTOCOL_VERSION_MISMATCH"}
    _assert_sendable_close(4426, call["reason"])


def _assert_sendable_close(code: int, reason: str) -> None:
    from websockets.frames import Close, Frame, Opcode

    Frame(Opcode.CLOSE, Close(code, reason).serialize()).check()


async def test_run_disables_reconnect_on_version_mismatch(
    daemon: ShimDaemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run() catches ProtocolVersionMismatch, sets _disable_reconnect, and
    exits without scheduling a retry. This prevents hot-reconnect storms."""
    call_count = {"n": 0}

    async def fake_session() -> None:
        call_count["n"] += 1
        raise ProtocolVersionMismatch(
            shim_max=VERSION,
            platform_max="2.0",
            hint="upgrade",
        )

    # Bypass preflight + audit emits.
    monkeypatch.setattr(daemon, "_preflight_or_raise", _coro_noop)
    monkeypatch.setattr(daemon, "_audit_shim_start", _coro_noop)
    monkeypatch.setattr(daemon, "_audit_shim_stop", _coro_arg_noop)
    monkeypatch.setattr(daemon, "_session", fake_session)

    await asyncio.wait_for(daemon.run(), timeout=2.0)

    assert call_count["n"] == 1, "should not retry after version mismatch"
    assert daemon._disable_reconnect is True


async def _coro_noop() -> None:
    return None


async def _coro_arg_noop(*_args: Any, **_kwargs: Any) -> None:
    return None


# ── A frame that fails to parse ────────────────────────────────────────────

# What a computer tool call would have typed: the audit log keeps only its
# length. pydantic cuts a long value short in the middle, keeping its end.
_TYPED = "hunter2-typed-password"
_TYPED_END = _TYPED[-14:]
# The leading digits of a number too large for a double.
_DIGITS = "31415926535897932384626433832795"


def _call_frame(payload: dict[str, Any], kind: str = "COMPUTER_TOOL_CALL") -> str:
    return json.dumps(
        {"type": kind, "id": "call-1", "ts": 1.0, "version": VERSION, "payload": payload}
    )


@pytest.mark.parametrize(
    ("raw", "where", "held"),
    [
        (
            _call_frame({"tool": "type_text", "arguments": [_TYPED]}),
            "COMPUTER_TOOL_CALL.payload.arguments: dict_type",
            _TYPED_END,
        ),
        (
            _call_frame({"arguments": {"text": _TYPED}}),
            "COMPUTER_TOOL_CALL.payload.tool: missing",
            _TYPED_END,
        ),
        (
            _call_frame({"tool": "type_text", "arguments": {"text": _TYPED}}, "COMPUTER_TOOL_CAL"),
            "frame: union_tag_invalid",
            _TYPED_END,
        ),
        (
            '{"type": "PING", "id": "p", "ts": ' + _DIGITS + "0" * 400 + ', "payload": {}}',
            "frame holds a number too large for a double",
            _DIGITS[:8],
        ),
        (b'{"type": "PING", "id": "\xff"}', "frame is not UTF-8", "0xff"),
        (
            _call_frame({"tool": "type_text", "arguments": {}, _TYPED: 1}),
            "COMPUTER_TOOL_CALL.payload.*: extra_forbidden",
            _TYPED_END,
        ),
        (
            json.dumps(
                {"type": "PING", "id": "p", "ts": 1.0, "version": VERSION, "payload": {}, _TYPED: 1}
            ),
            "PING.*: extra_forbidden",
            _TYPED_END,
        ),
        (
            _call_frame({"command": "ls", "env": {_TYPED: 1}}, "EXECUTE_COMMAND"),
            "EXECUTE_COMMAND.payload.env.*: string_type",
            _TYPED_END,
        ),
    ],
    ids=[
        "arguments-not-an-object",
        "no-tool",
        "unknown-type",
        "huge-number",
        "not-utf8",
        "extra-field",
        "extra-envelope-field",
        "map-key",
    ],
)
async def test_a_frame_that_fails_to_parse_is_logged_without_what_it_held(
    daemon: ShimDaemon,
    caplog: pytest.LogCaptureFixture,
    raw: str | bytes,
    where: str,
    held: str,
) -> None:
    """pydantic's text quotes each value it refused, and for a missing field
    or an unknown type the whole object around it, so a malformed computer
    tool call put the text it was to type into the log, past the audit
    log's redaction. The log says where the frame failed and how instead."""
    with caplog.at_level(logging.DEBUG):
        await daemon._on_frame(_FakeWebSocket([]), raw)

    assert held not in caplog.text
    assert where in caplog.text


async def test_a_refused_frame_cannot_add_a_line_to_the_log(
    daemon: ShimDaemon, caplog: pytest.LogCaptureFixture
) -> None:
    """pydantic's location for a field the frame shouldn't have is the
    field's name, which the frame chooses, and the log line carried it: a
    newline in it began a line of the frame's own."""
    forged = "\n2026-11-14 06:00:00 WARNING autogpt_local_executor.daemon: forged"
    raw = _call_frame({"tool": "type_text", "arguments": {}, forged: 1})

    with caplog.at_level(logging.DEBUG):
        await daemon._on_frame(_FakeWebSocket([]), raw)

    (logged,) = (r.getMessage() for r in caplog.records if "parse" in r.getMessage())
    assert "\n" not in logged
    assert "forged" not in caplog.text


@pytest.mark.parametrize(
    ("payload", "where"),
    [
        (
            {"session_id": "test-session", "granted_capabilities": _TYPED},
            "HELLO_ACK.payload.granted_capabilities: list_type",
        ),
        (
            {"session_id": "test-session", "granted_capabilities": [], _TYPED: 1},
            "HELLO_ACK.payload.*: extra_forbidden",
        ),
    ],
    ids=["a-value", "a-field-name"],
)
async def test_a_malformed_hello_ack_is_reported_without_what_it_held(
    daemon: ShimDaemon, payload: dict[str, Any], where: str
) -> None:
    """A session's handshake passed pydantic's error on, and the reconnect
    loop logs it: the values of the HELLO_ACK, or of a frame sent in its
    place, went into the log, and then the name of a field it shouldn't
    have, which its location holds."""
    ack = {"type": "HELLO_ACK", "id": "__HELLO_ID__", "ts": now_ts(), "payload": payload}
    ws = _FakeWebSocket(inbound=[json.dumps(ack)])

    with pytest.raises(ValueError) as raised:
        await daemon._handshake(ws)

    told = "".join(traceback.format_exception(raised.value))
    assert _TYPED_END not in told
    assert where in told
