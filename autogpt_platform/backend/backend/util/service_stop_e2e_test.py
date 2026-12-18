"""A service told to stop, end to end: a real service process sent SIGTERM
while it has calls in flight. From that moment its health check fails, so it
leaves rotation, and it takes no new calls; it answers the calls it has for
up to 45 s (`RPC_GRACEFUL_SHUTDOWN_SECONDS`), then cuts them; and it counts
the calls still in flight as it was told to stop. Its counts are read from
the metrics it writes as it ends.

The test and the service move in step through files in a folder they share:
a held call says it has arrived and waits for the test to let it go, so
nothing here races a timer, and each wait has a far longer cap only to stop
a test that hangs."""

import asyncio
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from prometheus_client import REGISTRY, generate_latest

from backend.util import process as process_module
from backend.util.service import (
    AppService,
    AppServiceClient,
    HTTPServerError,
    endpoint_to_async,
    expose,
    get_service_client,
)
from backend.util.service_e2e_test_support import (
    HANG_SECONDS,
    metric,
    ready,
    sample,
    serve_metrics,
    until,
)

PORT = 18983
# How long a held call waits for the test to let it go: past any bound the
# server keeps, so only a hung test meets it.
_HELD_SECONDS = 600.0
# Ten times the drain's 45 s bound: only a server that never cuts its calls
# reaches it.
_CUT_BY_SECONDS = 450.0
# How long a parent here waits past the drain before it kills the service
# (`STOP_TIMEOUT_SECONDS`, 30 s in production): ten times the drain, so the
# service's own shutdown never races it on a slow runner. That a parent waits
# out the drain at all is `process_test`'s.
_PARENT_WAIT_SECONDS = 450


class _StoppingService(AppService):
    """A service a test tells to stop, which steps with the test through
    files in *steps*: a call or a health check held there says it has
    arrived (``<name>.arrived``), and that the service was told to stop
    (``<name>.told``), then waits for ``<name>.go``. As it ends, it writes
    its metrics to ``metrics`` there, for the test to read once its process
    is gone."""

    def __init__(self, steps: str) -> None:
        super().__init__()
        self.steps = Path(steps)

    @classmethod
    def get_port(cls) -> int:
        return PORT

    def run(self) -> None:
        serve_metrics()
        super().run()

    def cleanup(self) -> None:
        (self.steps / "metrics").write_bytes(generate_latest(REGISTRY))
        super().cleanup()

    def _step(self, name: str) -> bool:
        """One look at the step *name*: note that the service was told to
        stop, once it was; whether the test let *name* go."""
        if self._shutting_down:
            (self.steps / f"{name}.told").touch()
        return (self.steps / f"{name}.go").exists()

    @expose
    async def held(self, name: str) -> str:
        """Arrive, then answer once the test lets *name* go."""
        (self.steps / f"{name}.arrived").touch()
        give_up_at = time.monotonic() + _HELD_SECONDS
        while not self._step(name) and time.monotonic() < give_up_at:
            await asyncio.sleep(0.02)
        return "let go"

    @expose
    async def freeze(self, name: str) -> str:
        """Arrive, then hold this process's event loop, as a blocking call
        does, until the test lets *name* go. The signal that tells the
        service to stop is handled on another thread meanwhile."""
        (self.steps / f"{name}.arrived").touch()
        give_up_at = time.monotonic() + _HELD_SECONDS
        while not self._step(name) and time.monotonic() < give_up_at:
            time.sleep(0.02)
        return "thawed"

    async def health_check(self) -> str:
        """Held, while the test holds it (``health.hold``), as a check that
        asks something slow, such as the database manager's query."""
        if (self.steps / "health.hold").exists():
            await self.held("health")
        return await super().health_check()


class _StoppingServiceClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return _StoppingService

    held = endpoint_to_async(_StoppingService.held)
    freeze = endpoint_to_async(_StoppingService.freeze)


@pytest.fixture
async def stopping_service(tmp_path: Path) -> AsyncIterator[_StoppingService]:
    service = _StoppingService(str(tmp_path))
    service.start(background=True)
    try:
        await ready(PORT)
        yield service
    finally:
        service.stop()


def _told_to_stop(service: _StoppingService) -> None:
    """SIGTERM *service*, as a deploy does."""
    process = service.process
    assert process is not None
    process.terminate()


def _created(*markers: Path):
    """A check that every one of *markers* exists, for `until`."""

    async def check() -> bool:
        return all(marker.exists() for marker in markers)

    return check


async def _ended(service: _StoppingService) -> int | None:
    """Wait for *service*'s process to end; its exit code."""
    process = service.process
    assert process is not None
    await asyncio.to_thread(process.join, HANG_SECONDS)
    return process.exitcode


def _counted_at_the_stop(steps: Path) -> float | str:
    """The calls the service counted in flight as it was told to stop, from
    the metrics it wrote as it ended: none if it was killed first."""
    metrics = steps / "metrics"
    if not metrics.exists():
        return "no metrics: killed before it ended"
    return sample(
        metrics.read_text(),
        "autogpt_rpc_calls_in_flight_at_shutdown_total",
        service="_StoppingService",
    )


_Connection = tuple[asyncio.StreamReader, asyncio.StreamWriter]


def _ask_health(connection: _Connection) -> None:
    """Send a health check on *connection*, an open HTTP/1.1 keep-alive
    connection."""
    connection[1].write(
        f"GET /health_check HTTP/1.1\r\nHost: localhost:{PORT}\r\n\r\n".encode()
    )


def _sent(connection: _Connection):
    """A check, for `until`, that what was written on *connection* has left
    the test's side: none of it waits in the transport's buffer."""

    async def check() -> bool:
        return connection[1].transport.get_write_buffer_size() == 0

    return check


async def _health_answer(connection: _Connection) -> int | str:
    """The answer to the health check sent on *connection*: its status, or
    "no answer" if the server closed the connection instead."""
    reader = connection[0]
    status_line = await reader.readline()
    if not status_line:
        return "no answer"
    length = 0
    while (line := await reader.readline()) not in (b"\r\n", b""):
        name, _, value = line.decode().partition(":")
        if name.strip().lower() == "content-length":
            length = int(value)
    await reader.readexactly(length)
    return int(status_line.split()[1])


async def test_a_service_told_to_stop_fails_its_health_check_from_that_moment(
    stopping_service: _StoppingService, tmp_path: Path
):
    """The service is told to stop while a call holds its event loop, and its
    health check is sent then, on a connection already open: answered once
    the loop runs again, it fails, so the service leaves rotation however
    soon it is asked. The call it had is answered, and was counted as in
    flight when the service was told to stop."""
    client = get_service_client(_StoppingServiceClient)
    async with asyncio.timeout(HANG_SECONDS):
        probe = await asyncio.open_connection("localhost", PORT)
    frozen = None
    try:
        _ask_health(probe)
        async with asyncio.timeout(HANG_SECONDS):
            before = await _health_answer(probe)
        frozen = asyncio.create_task(client.freeze("loop"))
        await until(_created(tmp_path / "loop.arrived"), "the call holding the loop")
        _told_to_stop(stopping_service)
        await until(_created(tmp_path / "loop.told"), "the service told to stop")
        # Sent while the loop is held: the server reads it once it runs again.
        _ask_health(probe)
        await until(_sent(probe), "the health check sent")
        (tmp_path / "loop.go").touch()
        async with asyncio.timeout(HANG_SECONDS):
            answers = await asyncio.gather(_health_answer(probe), frozen)
    finally:
        if frozen is not None:
            frozen.cancel()
            await asyncio.gather(frozen, return_exceptions=True)
        probe[1].close()
        await cast(Any, client).aclose()

    assert {
        "health before": before,
        "health once told to stop": "passed" if answers[0] == 200 else "failed",
        "the call it had": answers[1],
        "exit code": await _ended(stopping_service),
        "calls in flight when told to stop": _counted_at_the_stop(tmp_path),
    } == {
        "health before": 200,
        "health once told to stop": "failed",
        "the call it had": "thawed",
        "exit code": 0,
        "calls in flight when told to stop": 1,
    }


async def test_a_health_check_under_way_as_the_service_is_told_to_stop_fails(
    stopping_service: _StoppingService, tmp_path: Path
):
    """A health check that is still asking, as the database manager's waits
    on its query, when the service is told to stop: its own check then
    passes, and the answer fails all the same, since by then the service is
    leaving rotation."""
    (tmp_path / "health.hold").touch()
    async with httpx.AsyncClient(timeout=HANG_SECONDS) as probe:
        health = asyncio.create_task(probe.get(f"http://localhost:{PORT}/health_check"))
        try:
            await until(_created(tmp_path / "health.arrived"), "the check under way")
            _told_to_stop(stopping_service)
            await until(_created(tmp_path / "health.told"), "the service told to stop")
            (tmp_path / "health.go").touch()
            async with asyncio.timeout(HANG_SECONDS):
                answer = await health
        finally:
            health.cancel()
            await asyncio.gather(health, return_exceptions=True)

    assert {
        "the check under way": answer.status_code,
        "exit code": await _ended(stopping_service),
    } == {"the check under way": 503, "exit code": 0}


async def test_a_service_told_to_stop_answers_its_calls_for_45_s_then_cuts_them(
    stopping_service: _StoppingService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Told to stop by the process that started it (`AppProcess.stop`), as
    the unified app stops its services, with two calls in flight: the
    service takes no new call (a new connection is refused, never answered
    healthy), answers the call that ends within the drain, and cuts the one
    that doesn't once 45 s have passed, as the pod's grace period requires.
    The process then ends of itself, not killed by its parent, which waits
    `_PARENT_WAIT_SECONDS` past the drain here. Both calls were counted as in
    flight before and when it was told to stop."""
    monkeypatch.setattr(process_module, "STOP_TIMEOUT_SECONDS", _PARENT_WAIT_SECONDS)
    client = get_service_client(_StoppingServiceClient)
    quick = asyncio.create_task(client.held("quick"))
    long = asyncio.create_task(client.held("long"))
    process = stopping_service.process
    assert process is not None
    stopping: asyncio.Task[None] | None = None
    health: list[str] = []

    async def refused() -> bool:
        async with httpx.AsyncClient(timeout=5) as fresh:
            try:
                answer = await fresh.get(f"http://localhost:{PORT}/health_check")
            except httpx.ConnectError:
                return True
            except httpx.TransportError:
                health.append("dropped")
                return False
        health.append("passed" if answer.status_code == 200 else "failed")
        return False

    try:
        await until(
            _created(tmp_path / "quick.arrived", tmp_path / "long.arrived"),
            "both calls at the service",
        )
        in_flight = await metric(
            PORT, "autogpt_rpc_calls_in_flight", service="_StoppingService"
        )
        told = time.monotonic()
        stopping = asyncio.create_task(asyncio.to_thread(stopping_service.stop))
        await until(_created(tmp_path / "long.told"), "the service told to stop")
        await until(refused, "a new connection refused")
        (tmp_path / "quick.go").touch()
        async with asyncio.timeout(HANG_SECONDS):
            answered = await quick
        try:
            async with asyncio.timeout(_CUT_BY_SECONDS):
                cut = await long
        except (httpx.TransportError, HTTPServerError) as error:
            # Cut: answered 500 by the server, or its connection closed.
            cut = type(error).__name__
        cut_after = time.monotonic() - told
        async with asyncio.timeout(_CUT_BY_SECONDS):
            await stopping
    finally:
        for call in (quick, long):
            call.cancel()
        await asyncio.gather(quick, long, return_exceptions=True)
        if stopping is not None:
            # A test that failed doesn't wait out the parent's long wait; a
            # process that already ended is left as it is.
            process.kill()
            await asyncio.gather(stopping, return_exceptions=True)
        await cast(Any, client).aclose()

    assert {
        "calls in flight before the stop": in_flight,
        "answered healthy once told to stop": "passed" in health,
        "the call that ends in time": answered,
        "the call that doesn't": "cut" if cut != "let go" else "answered",
        "cut within the drain's bound": 40 <= cut_after < _CUT_BY_SECONDS,
        "exit code": process.exitcode,
        "calls in flight when told to stop": _counted_at_the_stop(tmp_path),
    } == {
        "calls in flight before the stop": 2,
        "answered healthy once told to stop": False,
        "the call that ends in time": "let go",
        "the call that doesn't": "cut",
        "cut within the drain's bound": True,
        "exit code": 0,
        "calls in flight when told to stop": 2,
    }
