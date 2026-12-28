import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from luxor_ai import CommandResult

from backend.blocks.luxor import _config, code_execution
from backend.blocks.luxor._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, luxor
from backend.blocks.luxor.code_execution import LuxorRunCodeBlock
from backend.sdk import BlockCostType, SecretStr


class FakeStream:
    def __init__(self, *chunks: bytes):
        self.chunks = chunks
        self.cancelled = False
        self.sync: asyncio.Barrier | None = None

    async def __aiter__(self):
        if self.sync:
            await self.sync.wait()
        for chunk in self.chunks:
            yield chunk

    async def cancel(self):
        self.cancelled = True


class FakeProcess:
    def __init__(self, result: CommandResult):
        self.result = result
        self.stdout = FakeStream(result.stdout)
        self.stderr = FakeStream(result.stderr)
        self.stdin_closed = False
        self.killed = False

    async def close_stdin(self):
        self.stdin_closed = True

    async def wait(self, timeout=None):
        return CommandResult(
            argv=self.result.argv,
            exit_code=self.result.exit_code,
            duration_ms=self.result.duration_ms,
            signal=self.result.signal,
            reason=self.result.reason,
            timed_out=self.result.timed_out,
        )

    async def kill(self):
        self.killed = True


class FakeSandbox:
    def __init__(self, result: CommandResult | None = None):
        self.id = "sandbox-123"
        self.state = "CREATING"
        self.process = FakeProcess(
            result
            or CommandResult(argv=[], exit_code=0, stdout=b"hello", duration_ms=125)
        )
        self.close_calls = 0
        self.wait_error: Exception | None = None
        self.shell_error: Exception | None = None
        self.close_error: BaseException | None = None
        self.argv: tuple[str, ...] = ()
        self.shell_kwargs: dict = {}
        self.shell_started = asyncio.Event()
        self.shell_release: asyncio.Event | None = None
        self.close_started = asyncio.Event()
        self.close_release: asyncio.Event | None = None

    async def wait_ready(self, timeout: int):
        if self.wait_error:
            raise self.wait_error
        self.state = "RUNNING"

    async def start(self, *argv: str, **kwargs):
        self.argv = argv
        self.shell_kwargs = kwargs
        self.shell_started.set()
        if self.shell_release:
            await self.shell_release.wait()
        if self.shell_error:
            raise self.shell_error
        return self.process

    async def close_if_open(self):
        self.close_calls += 1
        self.close_started.set()
        if self.close_release:
            await self.close_release.wait()
        self.state = "TERMINATED"
        if self.close_error:
            raise self.close_error


class FakeClient:
    def __init__(self, sandbox: FakeSandbox):
        self.sandbox = sandbox
        self.create_kwargs: dict = {}
        self.closed = False
        self.close_error: BaseException | None = None

    async def create(self, **kwargs):
        self.create_kwargs = kwargs
        return self.sandbox

    async def close(self):
        self.closed = True
        if self.close_error:
            raise self.close_error


def _input(**overrides) -> LuxorRunCodeBlock.Input:
    return LuxorRunCodeBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT,
        command="printf hello",
        **overrides,
    )


async def _outputs(block: LuxorRunCodeBlock, input_data=None):
    return [
        item
        async for item in block.run(
            input_data or _input(), credentials=TEST_CREDENTIALS
        )
    ]


@pytest.mark.parametrize(
    "primary,legacy,expected",
    [
        ("key", "legacy", "LUXOR_API_KEY"),
        ("", "legacy", "TENKI_API_KEY"),
        ("", "", "LUXOR_API_KEY"),
    ],
)
def test_provider_key_precedence(monkeypatch, primary, legacy, expected):
    monkeypatch.setenv("LUXOR_API_KEY", primary)
    monkeypatch.setenv("TENKI_API_KEY", legacy)
    assert _config._api_key_env_var() == expected


def test_luxor_provider_supports_api_keys():
    assert luxor.name == "luxor"
    assert luxor.supported_auth_types == {"api_key"}


def test_luxor_provider_bills_per_walltime():
    assert len(luxor.base_costs) == 1
    cost = luxor.base_costs[0]
    assert cost.cost_amount == 1
    assert cost.cost_type == BlockCostType.SECOND
    assert cost.cost_divisor == 10


def test_client_uses_api_key(monkeypatch):
    async_client = Mock()
    monkeypatch.setattr(_config, "AsyncClient", async_client)

    client = _config.create_client(TEST_CREDENTIALS)

    assert client is async_client.return_value
    async_client.assert_called_once_with(auth_token="mock-luxor-api-key", timeout=30)


def test_blank_key_rejected_before_client_creation(monkeypatch):
    async_client = Mock()
    monkeypatch.setattr(_config, "AsyncClient", async_client)
    blank = TEST_CREDENTIALS.model_copy(update={"api_key": SecretStr("  ")})
    with pytest.raises(ValueError, match="Luxor API key"):
        _config.create_client(blank)
    async_client.assert_not_called()


async def test_create_failure_closes_client(monkeypatch):
    client = AsyncMock()
    client.create.side_effect = RuntimeError("cannot start")
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)

    outputs = await _outputs(LuxorRunCodeBlock())

    assert outputs == [("error", "Luxor sandbox execution failed: cannot start")]
    client.close.assert_awaited_once()


async def test_success_uses_ephemeral_lifecycle(monkeypatch):
    sandbox = FakeSandbox()
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)
    monkeypatch.setattr(
        code_execution, "time", Mock(monotonic=Mock(side_effect=[10.0, 11.5]))
    )

    outputs = await _outputs(LuxorRunCodeBlock())

    assert outputs == [
        ("stdout", "hello"),
        ("stderr", ""),
        ("exit_code", 0),
        ("duration_seconds", 0.125),
        ("startup_time_seconds", 1.5),
        ("sandbox_id", "sandbox-123"),
    ]
    assert client.create_kwargs["wait"] is False
    assert client.create_kwargs["allow_inbound"] is False
    assert client.create_kwargs["disable_storage_defaults"] is True
    assert client.create_kwargs["disable_tailnet"] is True
    assert client.create_kwargs["max_duration"] == 360
    assert sandbox.argv == ("bash", "-lc", "printf hello")
    assert sandbox.process.stdin_closed
    assert sandbox.shell_kwargs == {
        "cwd": None,
        "env": {},
        "timeout": 120,
        "stream_only": True,
    }
    assert sandbox.close_calls == 1
    assert client.closed


async def test_shell_forwards_execution_options(monkeypatch):
    sandbox = FakeSandbox()
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)

    await _outputs(
        LuxorRunCodeBlock(),
        _input(
            working_directory="/workspace",
            environment={"MODE": "test"},
            timeout_seconds=42,
        ),
    )

    assert client.create_kwargs["max_duration"] == 282
    assert sandbox.shell_kwargs == {
        "cwd": "/workspace",
        "env": {"MODE": "test"},
        "timeout": 42,
        "stream_only": True,
    }


async def test_streams_share_one_byte_limit(monkeypatch):
    sandbox = FakeSandbox()
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)
    monkeypatch.setattr(code_execution, "MAX_SANDBOX_OUTPUT_SIZE", 5)
    process = sandbox.process
    process.stdout = FakeStream(b"ab", b"c")
    process.stderr = FakeStream(b"xyz")

    [(pin, message)] = await _outputs(LuxorRunCodeBlock())

    assert pin == "error" and "output exceeds" in message
    assert process.killed and process.stdout.cancelled and process.stderr.cancelled
    assert sandbox.close_calls == 1 and client.closed


async def test_drains_concurrently_and_decodes_split_utf8_at_limit(monkeypatch):
    sandbox = FakeSandbox()
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)
    monkeypatch.setattr(code_execution, "MAX_SANDBOX_OUTPUT_SIZE", 5)
    process = sandbox.process
    process.stdout = FakeStream(b"\xe2", b"\x82\xac")
    process.stderr = FakeStream(b"o\xff")
    process.stdout.sync = process.stderr.sync = asyncio.Barrier(2)

    async with asyncio.timeout(30):
        outputs = await _outputs(LuxorRunCodeBlock())

    assert outputs[:2] == [("stdout", "€"), ("stderr", "o�")]
    assert not process.killed


async def test_local_deadline_stops_stalled_stream(monkeypatch):
    sandbox = FakeSandbox()
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)
    monkeypatch.setattr(code_execution, "COMMAND_GRACE_SECONDS", -1)
    sandbox.process.stdout.sync = asyncio.Barrier(2)

    async with asyncio.timeout(30):
        outputs = await _outputs(LuxorRunCodeBlock(), _input(timeout_seconds=1))

    assert outputs == [("error", "Timed out waiting for Luxor command output")]
    assert sandbox.process.killed and sandbox.process.stdout.cancelled
    assert sandbox.close_calls == 1 and client.closed


async def test_command_failure_returns_outputs_and_closes(monkeypatch):
    sandbox = FakeSandbox(
        CommandResult(
            argv=[],
            exit_code=17,
            stdout=b"partial output",
            stderr=b"broken dependency",
            duration_ms=125,
        )
    )
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)
    monkeypatch.setattr(
        code_execution, "time", Mock(monotonic=Mock(side_effect=[10.0, 11.0]))
    )

    outputs = await _outputs(LuxorRunCodeBlock())

    assert outputs == [
        ("stdout", "partial output"),
        ("stderr", "broken dependency"),
        ("exit_code", 17),
        ("duration_seconds", 0.125),
        ("startup_time_seconds", 1.0),
        ("sandbox_id", "sandbox-123"),
    ]
    assert sandbox.close_calls == 1
    assert client.closed


@pytest.mark.parametrize("exit_code", [-1, 0])
async def test_timed_out_command_reports_error_and_closes(monkeypatch, exit_code):
    sandbox = FakeSandbox(
        CommandResult(
            argv=[],
            exit_code=exit_code,
            stdout=b"start\n",
            signal="terminated",
            reason="timeout",
            timed_out=True,
        )
    )
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)

    outputs = await _outputs(LuxorRunCodeBlock(), _input(timeout_seconds=5))

    assert outputs == [
        (
            "error",
            "Command timed out after 5 seconds\nstdout before the timeout:\nstart\n",
        )
    ]
    assert sandbox.close_calls == 1
    assert client.closed


async def test_timeout_error_keeps_only_the_output_tail(monkeypatch):
    sandbox = FakeSandbox(
        CommandResult(
            argv=[],
            exit_code=-1,
            stdout=b"",
            stderr=b"x" * 5000 + b"last line",
            signal="terminated",
            reason="timeout",
            timed_out=True,
        )
    )
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)

    [(pin, message)] = await _outputs(LuxorRunCodeBlock(), _input(timeout_seconds=5))

    assert pin == "error"
    assert message.startswith(
        "Command timed out after 5 seconds\nstderr before the timeout:\n"
    )
    assert "stdout" not in message
    assert message.endswith("last line")
    assert len(message) < 2200


async def test_command_that_cannot_start_reports_reason(monkeypatch):
    reason = "cwd /missing: stat /missing: no such file or directory"
    sandbox = FakeSandbox(
        CommandResult(argv=[], exit_code=-1, stdout=b"", reason=reason)
    )
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)

    outputs = await _outputs(LuxorRunCodeBlock(), _input(working_directory="/missing"))

    assert outputs == [("error", f"Command could not start: {reason}")]
    assert sandbox.close_calls == 1
    assert client.closed


async def test_signaled_command_returns_outputs(monkeypatch):
    sandbox = FakeSandbox(
        CommandResult(
            argv=[], exit_code=-1, stdout=b"x\n", signal="killed", reason="signaled"
        )
    )
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)

    outputs = await _outputs(LuxorRunCodeBlock())

    assert outputs[0:3] == [("stdout", "x\n"), ("stderr", ""), ("exit_code", -1)]


async def test_missing_command_duration_returns_zero(monkeypatch):
    sandbox = FakeSandbox(CommandResult(argv=[], exit_code=0, duration_ms=None))
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)

    outputs = await _outputs(LuxorRunCodeBlock())

    assert ("duration_seconds", 0) in outputs


@pytest.mark.parametrize(
    "error",
    [TimeoutError("startup timed out"), RuntimeError("terminal state: TERMINATED")],
)
async def test_readiness_failure_closes(monkeypatch, error):
    sandbox = FakeSandbox()
    sandbox.wait_error = error
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)

    outputs = await _outputs(LuxorRunCodeBlock())

    assert outputs == [("error", f"Luxor sandbox execution failed: {error}")]
    assert sandbox.close_calls == 1
    assert client.closed


@pytest.mark.parametrize(
    "error", [RuntimeError("transport failed"), TimeoutError("command timed out")]
)
async def test_remote_command_exception_closes(monkeypatch, error):
    sandbox = FakeSandbox()
    sandbox.shell_error = error
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)

    outputs = await _outputs(LuxorRunCodeBlock())

    assert outputs == [("error", f"Luxor sandbox execution failed: {error}")]
    assert sandbox.close_calls == 1
    assert client.closed


async def test_cleanup_failure_does_not_mask_result(monkeypatch):
    sandbox = FakeSandbox()
    sandbox.close_error = RuntimeError("sandbox teardown transport failed")
    client = FakeClient(sandbox)
    client.close_error = RuntimeError("client teardown failed")
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)

    outputs = await _outputs(LuxorRunCodeBlock())

    assert outputs[0:3] == [("stdout", "hello"), ("stderr", ""), ("exit_code", 0)]
    assert sandbox.close_calls == 1
    assert client.closed


async def test_cleanup_failure_does_not_mask_command_exception(monkeypatch):
    sandbox = FakeSandbox()
    sandbox.shell_error = RuntimeError("transport failed")
    sandbox.close_error = RuntimeError("sandbox teardown transport failed")
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)

    outputs = await _outputs(LuxorRunCodeBlock())

    assert outputs == [("error", "Luxor sandbox execution failed: transport failed")]
    assert sandbox.close_calls == 1
    assert client.closed


@pytest.mark.parametrize("cancel_resource", ["sandbox", "client"])
async def test_resource_cleanup_cancellation_propagates(cancel_resource):
    sandbox = FakeSandbox()
    client = FakeClient(sandbox)
    if cancel_resource == "sandbox":
        sandbox.close_error = asyncio.CancelledError()
    else:
        client.close_error = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await LuxorRunCodeBlock._cleanup(client, sandbox)

    assert sandbox.close_calls == 1
    assert client.closed


async def test_cleanup_timeout_closes_client(monkeypatch, caplog):
    sandbox = FakeSandbox()
    sandbox.close_release = asyncio.Event()
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "CLEANUP_TIMEOUT_SECONDS", 0)

    await LuxorRunCodeBlock._cleanup(client, sandbox)

    assert client.closed
    assert "Failed to close Luxor sandbox sandbox-123" in caplog.text


async def test_cancellation_waits_for_cleanup_before_propagating():
    sandbox = FakeSandbox()
    sandbox.close_release = asyncio.Event()
    client = FakeClient(sandbox)

    task = asyncio.create_task(LuxorRunCodeBlock._cleanup(client, sandbox))
    await asyncio.wait_for(sandbox.close_started.wait(), timeout=30)
    task.cancel()
    await asyncio.sleep(0)

    assert not task.done()
    sandbox.close_release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sandbox.close_calls == 1
    assert client.closed


async def test_cancellation_closes(monkeypatch):
    sandbox = FakeSandbox()
    sandbox.shell_release = asyncio.Event()
    client = FakeClient(sandbox)
    monkeypatch.setattr(code_execution, "create_client", lambda credentials: client)
    block = LuxorRunCodeBlock()

    task = asyncio.create_task(block.execute_in_sandbox(_input(), TEST_CREDENTIALS))
    await asyncio.wait_for(sandbox.shell_started.wait(), timeout=30)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert sandbox.close_calls == 1
    assert client.closed
