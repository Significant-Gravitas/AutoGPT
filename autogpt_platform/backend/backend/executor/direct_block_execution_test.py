"""Direct block runs happen in a child of the run parent, which cancels one still
running at its deadline and kills it if it outlasts the cancel."""

import asyncio
import errno
import gc
import gzip
import json
import logging
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Awaitable

import pytest
from posthog import Posthog

from backend.blocks._base import Block
from backend.blocks.anysearch._api import AnySearchAuth
from backend.blocks.anysearch.search import AnySearchBlock
from backend.blocks.autopilot import AutoPilotBlock, AutoPilotTransport
from backend.blocks.google.sheets import GoogleSheetsReadBlock
from backend.blocks.http import SendAuthenticatedWebRequestBlock
from backend.blocks.llm import AITextGeneratorBlock, LLMModel
from backend.blocks.time_blocks import GetCurrentDateBlock
from backend.data.execution import ExecutionContext
from backend.executor import direct_block_execution, direct_block_run_parent
from backend.executor.direct_block_execution import (
    DirectBlockExecutionBusyError,
    DirectBlockExecutionLimitError,
    DirectBlockExecutionTimeoutError,
    DirectBlockNeedsCredentialsError,
    check_direct_block_credentials,
    claim_direct_block_execution_slot,
    run_block_in_child,
    start_run_parent,
    stop_run_parent,
)
from backend.util import posthog_client
from backend.util.exceptions import BlockExecutionError, BlockUnknownError
from backend.util.posthog_events import PostHogEvent

_POSTHOG_SESSION = "01890c1e-7a3b-7c4d-8e5f-0123456789ab"
_EVENT = next(iter(PostHogEvent))


class _Block:
    """Has Block's default deadline, as a real block without its own does."""

    @property
    def direct_run_timeout_seconds(self) -> float:
        return Block.direct_run_timeout_seconds


class _ReportsItsProcess(_Block):
    id = name = "reports-its-process"

    async def execute(self, input_data, *, execution_context, **kwargs):
        yield "pid", os.getpid()
        yield "user", execution_context.user_id
        yield "input", input_data


class _Computes(_Block):
    """Writes a beat every 20 ms and takes no cancel, so it runs until it is killed."""

    id = name = "computes"

    async def execute(self, input_data, **kwargs):
        while True:
            with open(input_data["beats"], "a") as beats:
                beats.write(".")
            time.sleep(0.02)
        yield "never", None


class _Fails(_Block):
    id = name = "fails"

    async def execute(self, input_data, **kwargs):
        raise {"value": ValueError, "runtime": RuntimeError}[input_data["error"]](
            "it went wrong"
        )
        yield "never", None


class _Allocates(_Block):
    id = name = "allocates"

    async def execute(self, input_data, **kwargs):
        yield "size", len(bytearray(input_data["bytes"]))


class _FillsMemory(_Block):
    """Holds small objects until its memory limit refuses one, so the limit leaves
    it next to nothing to answer with."""

    id = name = "fills-memory"

    async def execute(self, input_data, **kwargs):
        held = None
        while True:
            held = (held, bytearray(64))
        yield "never", None


class _Outputs(_Block):
    id = name = "outputs"

    async def execute(self, input_data, **kwargs):
        yield "text", "x" * input_data["characters"]


class _OutputsInPieces(_Block):
    """Yields 64 KB at a time, writing a mark before each piece and on closing."""

    id = name = "outputs-in-pieces"

    async def execute(self, input_data, **kwargs):
        try:
            for _ in range(64):
                _mark(input_data["written"], ".")
                yield "text", "x" * 2**16
        finally:
            _mark(input_data["written"], "closed")


class _StartsAHelper(_Block):
    """Starts a helper in a session of its own and ends it when cancelled, as the
    video blocks do with their renders."""

    id = name = "starts-a-helper"

    async def execute(self, input_data, **kwargs):
        helper = await asyncio.create_subprocess_exec(
            "sleep", "60", start_new_session=True
        )
        Path(input_data["pid_file"]).write_text(str(helper.pid))
        try:
            await helper.wait()
        finally:
            os.killpg(helper.pid, signal.SIGKILL)
        yield "never", None


class _ListsItems(_Block):
    """Many small values: slow to decode for their size, so the server's copy of the
    answer is a small part of what a decode costs."""

    id = name = "lists-items"

    async def execute(self, input_data, **kwargs):
        yield "items", [0] * input_data["items"]


class _CapturesAnEvent(_Block):
    id = name = "captures-an-event"

    async def execute(self, input_data, **kwargs):
        posthog_client.capture("user-a", _EVENT)
        yield "captured", True


class _ReportsItsAttribution(_Block):
    id = name = "reports-its-attribution"

    async def execute(self, input_data, **kwargs):
        yield "attribution", posthog_client.current_attribution()


class _ReportsItsOOMScore(_Block):
    id = name = "reports-its-oom-score"

    async def execute(self, input_data, **kwargs):
        with open("/proc/self/oom_score_adj") as score:
            yield "oom_score_adj", int(score.read())


_BLOCKS = {
    block.id: block
    for block in (
        _ReportsItsProcess,
        _Computes,
        _Fails,
        _Allocates,
        _FillsMemory,
        _Outputs,
        _OutputsInPieces,
        _StartsAHelper,
        _ReportsItsOOMScore,
        _ReportsItsAttribution,
        _ListsItems,
        _CapturesAnEvent,
    )
}


@pytest.fixture
def run_parent(monkeypatch: pytest.MonkeyPatch):
    yield from _run_parent(monkeypatch)


@pytest.fixture
def run_parent_with_alarms_at_the_deadline(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(direct_block_run_parent, "_ALARM_GRACE_SECONDS", 0)
    yield from _run_parent(monkeypatch)


@pytest.fixture
def run_parent_with_late_alarms(monkeypatch: pytest.MonkeyPatch):
    # Later than any kill wait here, so only the run parent's kill ends a run in time.
    monkeypatch.setattr(direct_block_run_parent, "_ALARM_GRACE_SECONDS", 60)
    yield from _run_parent(monkeypatch)


@pytest.fixture
def run_parent_with_room_for_large_answers(monkeypatch: pytest.MonkeyPatch):
    yield from _run_parent(monkeypatch, 512 * 2**20, 32 * 2**20)


@pytest.fixture
def run_parent_with_posthog(monkeypatch: pytest.MonkeyPatch):
    """A run parent whose runs send PostHog events to a server of the test's own,
    and the request bodies that server receives."""
    received: list[bytes] = []
    server = HTTPServer(("127.0.0.1", 0), _recorder(received))
    host = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(posthog_client, "_client", None)
    monkeypatch.setattr(posthog_client, "_initialized", False)
    monkeypatch.setattr(
        posthog_client, "new_posthog_client", lambda: Posthog("phc_test", host=host)
    )
    runs = _run_parent(monkeypatch)
    next(runs)
    # Served from a thread started after the fork, which the run parent must not copy.
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield received
    server.shutdown()
    server.server_close()
    next(runs, None)


@pytest.fixture
def run_parent_whose_first_fork_fails(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(direct_block_run_parent, "os", _ForksAfterOneFailure())
    yield from _run_parent(monkeypatch)


@pytest.fixture
def run_parent_whose_runs_flush_slowly(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(direct_block_run_parent, "sentry_sdk", _FlushesSlowly())
    yield from _run_parent(monkeypatch)


def _run_parent(
    monkeypatch: pytest.MonkeyPatch,
    memory_limit: int = 64 * 2**20,
    max_output_size: int = 2**20,
):
    # Set before the fork: the run parent and its children see the process as it is now.
    monkeypatch.setattr(direct_block_run_parent, "get_blocks", lambda: _BLOCKS)
    monkeypatch.setattr(
        direct_block_run_parent, "DIRECT_BLOCK_EXECUTION_MEMORY_LIMIT", memory_limit
    )
    monkeypatch.setattr(
        direct_block_run_parent,
        "DIRECT_BLOCK_EXECUTION_MAX_OUTPUT_SIZE",
        max_output_size,
    )
    start_run_parent()
    yield direct_block_execution._run_parent
    stop_run_parent()
    gc.unfreeze()


def _context() -> ExecutionContext:
    return ExecutionContext(user_id="user-a", user_timezone="UTC")


@pytest.mark.asyncio
async def test_a_run_happens_in_a_process_of_its_own(run_parent):
    outputs = await _outputs_of(
        _ReportsItsProcess(), {"n": 1}, execution_context=_context()
    )

    (pid,) = outputs["pid"]
    assert pid not in (os.getpid(), run_parent.pid)
    assert outputs["user"] == ["user-a"]
    assert outputs["input"] == [{"n": 1}]


@pytest.mark.asyncio
async def test_the_run_parent_outlives_a_run_it_has_reaped(run_parent):
    await run_block_in_child(_ReportsItsProcess(), {}, execution_context=_context())
    # Its loop wakes each second while it lists a run, so by now it has reaped this one.
    await asyncio.sleep(2.5)

    assert run_parent.running()


@pytest.mark.skipif(sys.platform != "linux", reason="reads the run's /proc entry")
@pytest.mark.asyncio
async def test_a_run_returns_only_once_its_process_has_exited(
    run_parent_whose_runs_flush_slowly, monkeypatch: pytest.MonkeyPatch
):
    # The caller frees the run's slot when this returns, so the process must be gone.
    monkeypatch.setattr(
        direct_block_execution, "DIRECT_BLOCK_EXECUTION_KILL_WAIT_SECONDS", 10
    )

    outputs = await _outputs_of(_ReportsItsProcess(), {}, execution_context=_context())

    (pid,) = outputs["pid"]
    assert await _exits(pid, within=1)


@pytest.mark.asyncio
async def test_a_run_is_attributed_to_the_request_that_started_it(run_parent):
    impersonated = posthog_client.set_impersonated(True)
    session = posthog_client.set_session_id(_POSTHOG_SESSION)
    try:
        outputs = await _outputs_of(_ReportsItsAttribution(), {})
    finally:
        posthog_client.reset_session_id(session)
        posthog_client.reset_impersonated(impersonated)

    assert outputs["attribution"] == [[True, _POSTHOG_SESSION]]


@pytest.mark.asyncio
async def test_a_large_answer_reaches_the_caller_without_stalling_its_loop(
    run_parent_with_room_for_large_answers,
):
    stalls = []
    for _ in range(3):  # One quiet run is enough; a paused runner rarely pauses thrice.
        answer, stall = await _longest_stall_during(
            run_block_in_child(_ListsItems(), {"items": 6_000_000})
        )
        stalls.append(stall)
    started = time.monotonic()
    json.loads(answer)
    decoding = time.monotonic() - started

    assert min(stalls) < decoding / 10


@pytest.mark.asyncio
async def test_a_run_sends_the_posthog_events_it_captured_before_it_exits(
    run_parent_with_posthog,
):
    await run_block_in_child(_CapturesAnEvent(), {})

    assert any(_EVENT.value.encode() in body for body in run_parent_with_posthog)


@pytest.mark.asyncio
async def test_a_run_that_cannot_be_forked_fails_and_the_next_one_runs(
    run_parent_whose_first_fork_fails,
):
    with pytest.raises(RuntimeError, match="ended unexpectedly"):
        await run_block_in_child(_ReportsItsProcess(), {}, execution_context=_context())

    outputs = await _outputs_of(
        _ReportsItsProcess(), {"n": 2}, execution_context=_context()
    )

    assert outputs["input"] == [{"n": 2}]


@pytest.mark.asyncio
async def test_a_block_computing_past_its_budget_is_killed(
    run_parent_with_late_alarms, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # Long enough for the child to start on a slow runner.
    monkeypatch.setattr(Block, "direct_run_timeout_seconds", 2)
    # Ten times the cancel's grace, and short of the child's own alarm.
    monkeypatch.setattr(
        direct_block_execution, "DIRECT_BLOCK_EXECUTION_KILL_WAIT_SECONDS", 20
    )
    monkeypatch.setattr(
        direct_block_execution, "DIRECT_BLOCK_EXECUTION_MAX_RUNS_PER_USER", 1
    )
    beats = tmp_path / "beats"

    with claim_direct_block_execution_slot("user-a"):
        run = asyncio.create_task(
            run_block_in_child(_Computes(), {"beats": str(beats)})
        )
        await _started(beats, run)
        with pytest.raises(DirectBlockExecutionTimeoutError, match="2 seconds"):
            await asyncio.wait_for(run, 60)

    stopped_at = beats.stat().st_size
    await asyncio.sleep(0.5)
    assert beats.stat().st_size == stopped_at
    claim_direct_block_execution_slot("user-a").release()


@pytest.mark.skipif(sys.platform != "linux", reason="reads the helper's /proc entry")
@pytest.mark.asyncio
async def test_a_run_past_its_deadline_ends_the_helpers_it_started(
    run_parent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(Block, "direct_run_timeout_seconds", 2)
    pid_file = tmp_path / "helper.pid"
    run = asyncio.create_task(
        run_block_in_child(_StartsAHelper(), {"pid_file": str(pid_file)})
    )
    await _started(pid_file, run)

    helper = int(pid_file.read_text())
    try:
        with pytest.raises(DirectBlockExecutionTimeoutError):
            await asyncio.wait_for(run, 60)
        assert await _exits(helper, within=10)
    finally:
        if _running(helper):
            os.kill(helper, signal.SIGKILL)


@pytest.mark.asyncio
async def test_a_run_outliving_its_run_parent_ends_at_its_own_alarm(
    run_parent_with_alarms_at_the_deadline,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    monkeypatch.setattr(Block, "direct_run_timeout_seconds", 2)
    monkeypatch.setattr(
        direct_block_execution, "DIRECT_BLOCK_EXECUTION_KILL_WAIT_SECONDS", 3
    )
    beats = tmp_path / "beats"
    run = asyncio.create_task(run_block_in_child(_Computes(), {"beats": str(beats)}))
    await _started(beats, run)

    os.kill(run_parent_with_alarms_at_the_deadline.pid, signal.SIGKILL)

    with pytest.raises(DirectBlockExecutionTimeoutError):
        await asyncio.wait_for(run, 10)
    stopped_at = beats.stat().st_size
    await asyncio.sleep(0.5)
    assert beats.stat().st_size == stopped_at


@pytest.mark.skipif(sys.platform != "linux", reason="oom_score_adj is Linux-only")
@pytest.mark.asyncio
async def test_under_memory_pressure_the_kernel_kills_a_run_first(run_parent):
    outputs = await _outputs_of(_ReportsItsOOMScore(), {})

    assert outputs["oom_score_adj"] == [1000]


@pytest.mark.asyncio
async def test_stopping_the_run_parent_kills_its_runs(run_parent, tmp_path: Path):
    beats = tmp_path / "beats"
    run = asyncio.create_task(run_block_in_child(_Computes(), {"beats": str(beats)}))
    await _started(beats, run)

    stop_run_parent()

    with pytest.raises(RuntimeError, match="ended unexpectedly"):
        await asyncio.wait_for(run, 10)
    stopped_at = beats.stat().st_size
    await asyncio.sleep(0.5)
    assert beats.stat().st_size == stopped_at


@pytest.mark.parametrize(
    "error, raised", [("value", BlockExecutionError), ("runtime", BlockUnknownError)]
)
@pytest.mark.asyncio
async def test_a_block_error_comes_back_as_the_error_the_routes_map(
    run_parent, error: str, raised: type[Exception]
):
    with pytest.raises(raised, match="it went wrong") as caught:
        await run_block_in_child(_Fails(), {"error": error})

    assert caught.value.block_id == "fails"


@pytest.mark.skipif(sys.platform != "linux", reason="the memory limit is Linux-only")
@pytest.mark.asyncio
async def test_a_run_past_its_memory_limit_is_refused(run_parent):
    with pytest.raises(BlockExecutionError, match="more than 64 MB of memory"):
        await run_block_in_child(_Allocates(), {"bytes": 256 * 2**20})

    assert await _outputs_of(_Allocates(), {"bytes": 2**20}) == {"size": [2**20]}


@pytest.mark.skipif(sys.platform != "linux", reason="the memory limit is Linux-only")
@pytest.mark.asyncio
async def test_a_run_that_fills_its_memory_limit_is_refused(run_parent):
    with pytest.raises(BlockExecutionError, match="more than 64 MB of memory"):
        await run_block_in_child(_FillsMemory(), {})


@pytest.mark.asyncio
async def test_output_past_the_limit_is_refused(run_parent):
    with pytest.raises(BlockExecutionError, match="larger than 1 MB"):
        await run_block_in_child(_Outputs(), {"characters": 2 * 2**20})


@pytest.mark.asyncio
async def test_a_run_is_stopped_once_its_output_passes_the_limit(
    run_parent, tmp_path: Path
):
    written = tmp_path / "written"

    with pytest.raises(BlockExecutionError, match="larger than 1 MB"):
        await run_block_in_child(_OutputsInPieces(), {"written": str(written)})

    # Each piece is 65,538 bytes of JSON, so the 16th passes 1 MB and is the last.
    assert written.read_text() == "." * 16 + "closed"


@pytest.mark.parametrize(
    "execute_kwargs",
    [
        {"user_id": "user-a", "execution_context": _context()},
        {"execution_context": ExecutionContext(user_id="user-a")},
    ],
    ids=["both routes' keyword", "the external route's context alone"],
)
@pytest.mark.asyncio
async def test_the_output_limit_reports_every_hit(
    monkeypatch: pytest.MonkeyPatch, caplog, execute_kwargs: dict
):
    """A run the limit stops leaves a record an alert can select, naming who hit
    which limit and by how much, whichever route named the caller. In process: a
    forked run logs in its own."""
    monkeypatch.setattr(
        direct_block_run_parent, "DIRECT_BLOCK_EXECUTION_MAX_OUTPUT_SIZE", 2**10
    )

    async def outputs():
        yield "out", "x" * 2**11

    with caplog.at_level(logging.ERROR):
        with pytest.raises(ValueError, match="larger than 0 MB"):
            await direct_block_run_parent._collect(
                outputs(), direct_block_run_parent._user_of(execute_kwargs)
            )

    (record,) = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert record.getMessage() == "A direct block run passed its output limit"
    fields = record.__dict__["json_fields"]
    assert fields["user_id"] == "user-a"
    assert fields["limit"] == "direct_block_execution_max_output_size"
    assert fields["limit_bytes"] == 2**10
    assert fields["measured_bytes"] > 2**10
    assert "x" * 64 not in caplog.text


def test_runs_are_refused_once_the_run_parent_has_exited(run_parent):
    claim_direct_block_execution_slot("user-a").release()

    os.kill(run_parent.pid, signal.SIGKILL)
    while run_parent.running():
        time.sleep(0.01)

    with pytest.raises(DirectBlockExecutionBusyError):
        claim_direct_block_execution_slot("user-a")


def test_runs_are_refused_without_a_run_parent():
    with pytest.raises(DirectBlockExecutionBusyError):
        claim_direct_block_execution_slot("user-a")


def test_a_user_gets_a_limited_number_of_runs(run_parent):
    limit = direct_block_execution.DIRECT_BLOCK_EXECUTION_MAX_RUNS_PER_USER
    slots = [claim_direct_block_execution_slot("user-a") for _ in range(limit)]
    try:
        with pytest.raises(DirectBlockExecutionLimitError, match=f"{limit} blocks"):
            claim_direct_block_execution_slot("user-a")
        claim_direct_block_execution_slot("user-b").release()
        slots.pop().release()
        slots.append(claim_direct_block_execution_slot("user-a"))
    finally:
        for slot in slots:
            slot.release()
    assert "user-a" not in direct_block_execution._runs_per_user


def test_the_server_runs_a_limited_number_of_runs(
    run_parent, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(direct_block_execution, "DIRECT_BLOCK_EXECUTION_MAX_RUNS", 2)
    slots = [claim_direct_block_execution_slot(user) for user in ("user-a", "user-b")]
    try:
        with pytest.raises(DirectBlockExecutionBusyError):
            claim_direct_block_execution_slot("user-c")
    finally:
        for slot in slots:
            slot.release()
    claim_direct_block_execution_slot("user-c").release()


async def _outputs_of(block: _Block, input_data: dict, **kwargs) -> dict:
    return json.loads(await run_block_in_child(block, input_data, **kwargs))


async def _longest_stall_during(work: Awaitable[bytes]) -> tuple[bytes, float]:
    """What *work* returns, and the longest the loop went without running a task
    while it ran."""
    longest, last = 0.0, time.monotonic()

    async def beat() -> None:
        nonlocal longest, last
        while True:
            await asyncio.sleep(0.001)
            now = time.monotonic()
            longest, last = max(longest, now - last), now

    beating = asyncio.create_task(beat())
    try:
        result = await work
    finally:
        beating.cancel()
        await asyncio.gather(beating, return_exceptions=True)
    # A stall that ends the work ends before the beat can measure it.
    return result, max(longest, time.monotonic() - last)


def _recorder(received: list[bytes]) -> type[BaseHTTPRequestHandler]:
    class _Records(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            received.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: object) -> None:
            pass

    return _Records


def _running(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False


async def _exits(pid: int, within: float) -> bool:
    # Its socket closes as the kernel ends the process, a moment before it is a zombie.
    give_up = time.monotonic() + within
    while _running(pid):
        if time.monotonic() > give_up:
            return False
        await asyncio.sleep(0.01)
    return True


class _FlushesSlowly:
    """Sentry as a run's process sees it with events still to send: the flush keeps
    the process alive 4 seconds after it has answered."""

    def flush(self, timeout: float) -> None:
        time.sleep(4)


class _ForksAfterOneFailure:
    """The run parent's ``os``, whose first fork fails as it does when the machine
    is out of processes."""

    def __init__(self) -> None:
        self.failed = False

    def __getattr__(self, name: str):
        return getattr(os, name)

    def fork(self) -> int:
        if not self.failed:
            self.failed = True
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        return os.fork()


async def _started(written: Path, run: asyncio.Task) -> None:
    """Wait until the block has written to *written*, failing if the run ends
    first or the block never starts."""
    try:
        async with asyncio.timeout(30):
            while not written.exists() or not written.stat().st_size:
                if run.done():
                    run.result()
                    raise AssertionError("The run ended before its block started")
                await asyncio.sleep(0.02)
    except BaseException:
        await _stopped(run)
        raise


async def _stopped(run: asyncio.Task) -> None:
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)


@pytest.mark.parametrize(
    "block_cls,input_data",
    [
        pytest.param(GetCurrentDateBlock, {}, id="no-credentials"),
        pytest.param(
            AITextGeneratorBlock,
            {"prompt": "hi", "model": LLMModel.OLLAMA_LLAMA3_3.value},
            id="credential-free-model",
        ),
        pytest.param(AnySearchBlock, {"query": "q"}, id="anonymous-by-default"),
        pytest.param(AutoPilotBlock, {"prompt": "hi"}, id="platform-credits"),
        pytest.param(
            AutoPilotBlock,
            {
                "prompt": "hi",
                "transport": AutoPilotTransport.CODEX_APP_SERVER.value,
                "codex_credentials": {
                    "id": "cred-1",
                    "provider": "codex",
                    "type": "oauth2",
                },
            },
            id="credential-read-from-input",
        ),
    ],
)
def test_a_block_that_runs_without_a_credential_passes(block_cls, input_data):
    check_direct_block_credentials(block_cls(), input_data)


@pytest.mark.parametrize(
    "block_cls,input_data",
    [
        pytest.param(AITextGeneratorBlock, {"prompt": "hi"}, id="default-model"),
        pytest.param(
            AITextGeneratorBlock,
            {"prompt": "hi", "model": ["not", "hashable"]},
            id="unhashable-selection",
        ),
        pytest.param(
            AnySearchBlock,
            {"query": "q", "auth": AnySearchAuth.API_KEY.value},
            id="keyed-selection",
        ),
        pytest.param(
            SendAuthenticatedWebRequestBlock,
            {"url": "https://example.com"},
            id="required-field",
        ),
        pytest.param(
            GoogleSheetsReadBlock,
            {"spreadsheet": {"id": "s1"}, "range": "A1"},
            id="picker-field",
        ),
        pytest.param(GoogleSheetsReadBlock, {"range": "A1"}, id="picker-omitted"),
    ],
)
def test_a_block_that_needs_a_credential_is_refused(block_cls, input_data):
    block = block_cls()
    with pytest.raises(DirectBlockNeedsCredentialsError, match=block.id):
        check_direct_block_credentials(block, input_data)


def _mark(path: str, text: str) -> None:
    with open(path, "a") as file:
        file.write(text)
