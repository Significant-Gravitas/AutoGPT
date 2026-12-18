"""A service told to stop, end to end: a real service process sent SIGTERM
while it has calls in flight. From that moment its health check fails, so it
leaves rotation, and it takes no new calls; it answers the calls it has for
up to 45 s (`RPC_GRACEFUL_SHUTDOWN_SECONDS`), then cuts them; and it counts
the calls still in flight as it was told to stop. Its counts are read from
the metrics it writes as it ends."""

import asyncio
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from prometheus_client import REGISTRY, generate_latest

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
# How long a call held past the drain's bound would run on: far beyond any
# bound the server could keep.
_HELD_PAST_THE_DRAIN_SECONDS = 600.0
# A cap that only a server that never cuts its calls reaches, four times the
# drain's 45 s bound.
_CUT_BY_SECONDS = 200.0


class _StoppingService(AppService):
    """A service a test tells to stop. As it ends, it writes its metrics to
    *dump*, for the test to read once its process is gone."""

    def __init__(self, dump: str) -> None:
        super().__init__()
        self.dump = dump

    @classmethod
    def get_port(cls) -> int:
        return PORT

    def run(self) -> None:
        serve_metrics()
        super().run()

    def cleanup(self) -> None:
        Path(self.dump).write_bytes(generate_latest(REGISTRY))
        super().cleanup()

    @expose
    async def held(self, seconds: float, marker: str) -> str:
        """Create *marker*, then answer in *seconds*."""
        Path(marker).touch()
        await asyncio.sleep(seconds)
        return "answered"

    @expose
    async def freeze(self, seconds: float, marker: str) -> str:
        """Create *marker*, then hold this process's event loop for
        *seconds*."""
        Path(marker).touch()
        time.sleep(seconds)
        return "thawed"


class _StoppingServiceClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return _StoppingService

    held = endpoint_to_async(_StoppingService.held)
    freeze = endpoint_to_async(_StoppingService.freeze)


@pytest.fixture
async def stopping_service(tmp_path: Path) -> AsyncIterator[_StoppingService]:
    service = _StoppingService(str(tmp_path / "metrics"))
    service.start(background=True)
    try:
        await ready(PORT)
        yield service
    finally:
        service.stop()


def _told_to_stop(service: _StoppingService) -> float:
    """SIGTERM *service*, as a deploy does; when it was sent
    (`time.monotonic`)."""
    process = service.process
    assert process is not None
    told = time.monotonic()
    process.terminate()
    return told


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


def _counted_at_the_stop(service: _StoppingService) -> float:
    return sample(
        Path(service.dump).read_text(),
        "autogpt_rpc_calls_in_flight_at_shutdown_total",
        service="_StoppingService",
    )


async def test_a_service_told_to_stop_fails_its_health_check_from_that_moment(
    stopping_service: _StoppingService, tmp_path: Path
):
    """The service is told to stop while a call holds its event loop, and its
    health check is sent then, on a connection already open: answered once
    the loop runs again, it fails, so the service leaves rotation however
    soon it is asked. The call it had is answered, and was counted as in
    flight when the service was told to stop."""
    marker = tmp_path / "frozen"
    client = get_service_client(_StoppingServiceClient)
    frozen = None
    try:
        async with httpx.AsyncClient(
            base_url=f"http://localhost:{PORT}",
            timeout=HANG_SECONDS,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
        ) as probe:
            before = (await probe.get("/health_check")).status_code
            frozen = asyncio.create_task(client.freeze(5.0, str(marker)))
            await until(_created(marker), "the call holding the service's loop")
            _told_to_stop(stopping_service)
            try:
                after = (await probe.get("/health_check")).status_code
            except httpx.TransportError:
                # The connection closed as the server stopped: no answer,
                # which fails a health check too.
                after = "no answer"
            async with asyncio.timeout(HANG_SECONDS):
                thawed = await frozen
    finally:
        if frozen is not None:
            frozen.cancel()
            await asyncio.gather(frozen, return_exceptions=True)
        await cast(Any, client).aclose()

    assert {
        "health before": before,
        "health once told to stop": "passed" if after == 200 else "failed",
        "the call it had": thawed,
        "exit code": await _ended(stopping_service),
        "calls in flight when told to stop": _counted_at_the_stop(stopping_service),
    } == {
        "health before": 200,
        "health once told to stop": "failed",
        "the call it had": "thawed",
        "exit code": 0,
        "calls in flight when told to stop": 1,
    }


async def test_a_service_told_to_stop_answers_its_calls_for_45_s_then_cuts_them(
    stopping_service: _StoppingService, tmp_path: Path
):
    """Told to stop with two calls in flight, the service takes no new call
    (a new connection is refused, never answered healthy), answers the call
    that ends within the drain, and cuts the one that doesn't once 45 s have
    passed, as the pod's grace period requires: the process then ends. Both
    calls were counted as in flight before and when it was told to stop."""
    client = get_service_client(_StoppingServiceClient)
    quick_marker, long_marker = tmp_path / "quick", tmp_path / "long"
    quick = asyncio.create_task(client.held(5.0, str(quick_marker)))
    long = asyncio.create_task(
        client.held(_HELD_PAST_THE_DRAIN_SECONDS, str(long_marker))
    )
    health: list[str] = []

    async def refused() -> bool:
        async with httpx.AsyncClient(timeout=5) as fresh:
            try:
                answer = await fresh.get(f"http://localhost:{PORT}/health_check")
            except httpx.ConnectError:
                health.append("refused")
                return True
            except httpx.TransportError:
                health.append("dropped")
                return False
        health.append("passed" if answer.status_code == 200 else "failed")
        return False

    try:
        await until(_created(quick_marker, long_marker), "both calls at the service")
        in_flight = await metric(
            PORT, "autogpt_rpc_calls_in_flight", service="_StoppingService"
        )
        told = _told_to_stop(stopping_service)
        await until(refused, "a new connection refused")
        async with asyncio.timeout(HANG_SECONDS):
            answered = await quick
        try:
            async with asyncio.timeout(_CUT_BY_SECONDS):
                cut = await long
        except (httpx.TransportError, HTTPServerError) as error:
            # Cut: answered 500 by the server, or its connection closed.
            cut = type(error).__name__
        cut_after = time.monotonic() - told
        exit_code = await _ended(stopping_service)
    finally:
        for call in (quick, long):
            call.cancel()
        await asyncio.gather(quick, long, return_exceptions=True)
        await cast(Any, client).aclose()

    assert {
        "calls in flight before the stop": in_flight,
        "answered healthy once told to stop": "passed" in health,
        "a new connection refused": health[-1],
        "the call that ends in time": answered,
        "the call that doesn't": "cut" if cut != "answered" else "answered",
        "cut within the drain's bound": 40 <= cut_after < _CUT_BY_SECONDS,
        "exit code": exit_code,
        "calls in flight when told to stop": _counted_at_the_stop(stopping_service),
    } == {
        "calls in flight before the stop": 2,
        "answered healthy once told to stop": False,
        "a new connection refused": "refused",
        "the call that ends in time": "answered",
        "the call that doesn't": "cut",
        "cut within the drain's bound": True,
        "exit code": 0,
        "calls in flight when told to stop": 2,
    }
