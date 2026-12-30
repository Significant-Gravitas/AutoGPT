"""What the service-call end-to-end tests share: service processes that serve
their own Prometheus metrics, reading a count from a server's ``/metrics`` or
from the test's own registry, waiting on a condition, and a link between a
client and a service that loses calls on purpose (`FaultyLink`)."""

import asyncio
import contextlib
import logging
import os
import re
from collections.abc import Awaitable, Callable

import httpx
from prometheus_client import REGISTRY
from prometheus_client.parser import text_string_to_metric_families

from backend.monitoring.instrumentation import METRICS_ENV_VAR

# A service process starts cold on a CI runner in about ten seconds; only a
# start that hangs waits this long.
START_SECONDS = 120.0
# A cap on a wait a test expects to end, there only to stop a hung test.
HANG_SECONDS = 60.0

# Every way a client attempt can end, as `autogpt_rpc_client_attempts_total`
# counts it.
OUTCOMES = (
    "answered",
    "lost",
    "unavailable",
    "server_error",
    "client_error",
    "bad_answer",
    "cancelled",
    "failed",
)


def serve_metrics() -> None:
    """This process serves its Prometheus metrics at ``/metrics``, as a
    deployed service does (`ENABLE_METRICS`). A test service calls it first
    in ``run``, before its app is built."""
    os.environ[METRICS_ENV_VAR] = "true"


async def ready(port: int) -> None:
    """Return once the service on *port* answers its health check."""
    async with httpx.AsyncClient(timeout=5) as client:

        async def answers() -> bool:
            with contextlib.suppress(httpx.TransportError):
                health = await client.get(f"http://localhost:{port}/health_check")
                return health.status_code == 200
            return False

        await until(answers, f"the service on port {port} up", START_SECONDS)


async def until(
    check: Callable[[], Awaitable[bool]], what: str, seconds: float = HANG_SECONDS
) -> None:
    """Return once *check* passes, asking it again and again; fail, naming
    *what*, if it hasn't within *seconds*."""
    try:
        async with asyncio.timeout(seconds):
            while not await check():
                await asyncio.sleep(0.05)
    except TimeoutError:
        raise AssertionError(f"Not within {seconds:g} s: {what}") from None


async def metric(port: int, name: str, **labels: str) -> float:
    """The sample *name* with exactly *labels*, as the service on *port*
    serves it at ``/metrics``, from its own registry: 0 when it has none."""
    async with httpx.AsyncClient(timeout=10) as client:
        served = await client.get(f"http://localhost:{port}/metrics")
    served.raise_for_status()
    return sample(served.text, name, **labels)


def sample(exposition: str, name: str, **labels: str) -> float:
    """The sample *name* with exactly *labels* in *exposition*, metrics as
    Prometheus reads them: 0 when there is none."""
    for family in text_string_to_metric_families(exposition):
        for found in family.samples:
            if found.name == name and found.labels == labels:
                return found.value
    return 0.0


def gave_up_reports(records: list[logging.LogRecord]) -> list[dict[str, str]]:
    """The calls *records* report as given up, each as its parts and level:
    ``{"call": "Service.method", "limit": "deadline", "attempts": "14", ...}``."""
    reports: list[dict[str, str]] = []
    for record in records:
        found = re.fullmatch(
            r"(?P<call>\S+) gave up at its (?P<limit>deadline|busy limit) after "
            r"(?P<attempts>\d+) attempts in (?P<seconds>\d+) s: (?P<error>.*)",
            record.getMessage(),
            re.DOTALL,
        )
        if found is not None:
            reports.append({**found.groupdict(), "level": record.levelname})
    return reports


def attempts(service: str, method: str) -> dict[tuple[str, str], float]:
    """This process's client attempts of *method* on *service*, by first or
    retry and by how each ended (`autogpt_rpc_client_attempts_total`)."""
    return {
        (attempt, outcome): REGISTRY.get_sample_value(
            "autogpt_rpc_client_attempts_total",
            {
                "service": service,
                "method": method,
                "attempt": attempt,
                "outcome": outcome,
            },
        )
        or 0.0
        for attempt in ("first", "retry")
        for outcome in OUTCOMES
    }


def counted_since(
    before: dict[tuple[str, str], float], after: dict[tuple[str, str], float]
) -> dict[str, float]:
    """The attempts counted between *before* and *after*, as
    ``{"first lost": 1, ...}``, each kind that grew and nothing else."""
    return {
        f"{attempt} {outcome}": after[attempt, outcome] - before[attempt, outcome]
        for attempt, outcome in after
        if after[attempt, outcome] != before[attempt, outcome]
    }


class FaultyLink:
    """A TCP link to the service on *upstream*, listening on *port* once
    opened, that loses calls as told. Each connection it accepts takes the
    next of *faults*, and once they run out carries its calls both ways:

    - ``CUT`` closes the connection once the request has come, before the
      service sees it: the call never arrived.
    - ``DROP_ANSWER`` sends the request on, waits for the service to answer
      it, and closes the connection without passing the answer back: the
      call ran, and its answer was lost.

    Until it is opened, a call to *port* is refused."""

    CUT = "cut"
    DROP_ANSWER = "drop the answer"

    def __init__(self, port: int, upstream: int, faults: list[str]) -> None:
        self.port = port
        self.upstream = upstream
        self.faults = list(faults)
        self._server: asyncio.Server | None = None
        self._links: set[asyncio.Task[None]] = set()

    async def open(self) -> None:
        self._server = await asyncio.start_server(self._accept, "127.0.0.1", self.port)

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
        for link in self._links:
            link.cancel()
        await asyncio.gather(*self._links, return_exceptions=True)
        if self._server is not None:
            await self._server.wait_closed()

    async def _accept(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        link = asyncio.current_task()
        assert link is not None
        self._links.add(link)
        fault = self.faults.pop(0) if self.faults else None
        try:
            await self._carry(reader, writer, fault)
        finally:
            self._links.discard(link)
            writer.close()

    async def _carry(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        fault: str | None,
    ) -> None:
        request = await _http_request(reader)
        if fault == self.CUT:
            return
        upstream_reader, upstream_writer = await asyncio.open_connection(
            "127.0.0.1", self.upstream
        )
        try:
            upstream_writer.write(request)
            await upstream_writer.drain()
            if fault == self.DROP_ANSWER:
                await upstream_reader.read(1)
                return
            await asyncio.gather(
                _pump(upstream_reader, writer), _pump(reader, upstream_writer)
            )
        finally:
            upstream_writer.close()


async def _http_request(reader: asyncio.StreamReader) -> bytes:
    """One HTTP/1.1 request, its head and its body, as it came."""
    head = await reader.readuntil(b"\r\n\r\n")
    length = 0
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            length = int(value.strip())
    return head + await reader.readexactly(length)


async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Pass what *reader* gets on to *writer*, until either end closes."""
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except ConnectionError:
        pass
    finally:
        writer.close()
