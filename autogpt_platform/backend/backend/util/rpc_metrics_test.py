"""What the RPC layer counts (`backend.util.rpc_metrics`), measured before any
of it changes how a call behaves: a client's attempts and the number each
carries, and a server's calls sent again, in flight, answered busy, and how
late its event loop runs."""

import asyncio
import signal
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from prometheus_client import REGISTRY

from backend.data import db_errors
from backend.data.db import TRANSACTION_TIMEOUT
from backend.util import retry as retry_module
from backend.util import service as service_module
from backend.util.exceptions import ScopeLocksBusyError
from backend.util.rpc_metrics import (
    ATTEMPT_OUTCOMES,
    CALL_ATTEMPT_HEADER,
    answering_attempt,
    report_calls_in_flight_at_shutdown,
    watch_loop_lag,
)
from backend.util.service import (
    AppService,
    AppServiceClient,
    endpoint_to_async,
    expose,
    get_service_client,
)
from backend.util.service_auth import internal_auth_headers


class _MeteredService(AppService):
    """Never started: its app is called in-process, and its client is
    answered by a stand-in transport."""

    def __init__(self) -> None:
        super().__init__()
        self.holding = asyncio.Event()
        self.let_go = asyncio.Event()

    @classmethod
    def get_port(cls) -> int:
        return 18995

    @expose
    def ping(self) -> int:
        return 1

    @expose
    async def hold(self) -> int:
        self.holding.set()
        await self.let_go.wait()
        return 2

    @expose
    def busy(self) -> int:
        error = ScopeLocksBusyError("A lock this call needs stayed held for 10s")
        error.lock = "org"
        raise error

    @expose
    async def attempt(self) -> int:
        return answering_attempt.get()


class _MeteredServiceClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return _MeteredService

    ping = endpoint_to_async(_MeteredService.ping)


class _SyncMeteredServiceClient(AppServiceClient):
    """The metered service's client as a synchronous caller has it."""

    @classmethod
    def get_service_type(cls):
        return _MeteredService

    ping = _MeteredService.ping


class _RoutedMeteredServiceClient(_MeteredServiceClient):
    """Sends every call to one replica, as the database manager's client
    sends a call about a lease to the replica its id names."""

    @classmethod
    def route(cls, method_name: str, params: dict[str, Any]) -> str | None:
        return "replica-1:18995"


def _sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def _attempts(attempt: str, outcome: str) -> float:
    return _sample(
        "autogpt_rpc_client_attempts_total",
        service="_MeteredService",
        method="ping",
        attempt=attempt,
        outcome=outcome,
    )


@pytest.fixture
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """A retry's wait made at once, so a test retries without waiting."""

    async def at_once(_seconds: float) -> None:
        return None

    monkeypatch.setattr(retry_module, "_interruptible_async_sleep", at_once)


@asynccontextmanager
async def _client_answered_by(
    answer: Callable[[httpx.Request], httpx.Response],
    *,
    request_retry: bool = True,
    routed: bool = False,
) -> AsyncIterator[Any]:
    """The metered service's client, its calls answered by *answer* in
    process; with *routed*, a client that routes every call to a replica.
    Closed as the test ends, with the client it was given."""
    client = get_service_client(
        _RoutedMeteredServiceClient if routed else _MeteredServiceClient,
        request_retry=request_retry,
    )
    inner = cast(Any, client)
    loop = asyncio.get_running_loop()
    inner._async_clients[(loop, service_module._ROUTED) if routed else loop] = (
        httpx.AsyncClient(
            transport=httpx.MockTransport(answer), base_url=inner.base_url
        )
    )
    try:
        yield client
    finally:
        await inner.aclose()


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_backoff")
async def test_one_injected_failure_counts_one_retry():
    """The first attempt's connection is refused, and the retry is answered:
    one first attempt counted as lost, one retry as answered, each sending
    its number."""
    sent: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers[CALL_ATTEMPT_HEADER])
        if len(sent) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json=1)

    lost, answered = _attempts("first", "lost"), _attempts("retry", "answered")
    retries_before = sum(_attempts("retry", outcome) for outcome in ATTEMPT_OUTCOMES)

    async with _client_answered_by(answer) as client:
        assert await client.ping() == 1

    retries = sum(_attempts("retry", outcome) for outcome in ATTEMPT_OUTCOMES)
    assert {
        "numbers sent": sent,
        "first, lost": _attempts("first", "lost") - lost,
        "retry, answered": _attempts("retry", "answered") - answered,
        "retries": retries - retries_before,
    } == {
        "numbers sent": ["1", "2"],
        "first, lost": 1,
        "retry, answered": 1,
        "retries": 1,
    }


def test_a_sync_clients_attempts_are_counted_and_numbered(
    monkeypatch: pytest.MonkeyPatch,
):
    """A synchronous client's attempts are counted and numbered as an async
    one's are: its first attempt's connection is refused and its retry is
    answered, each sending its number."""
    monkeypatch.setattr(retry_module, "_interruptible_sleep", lambda _seconds: None)
    sent: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request.headers[CALL_ATTEMPT_HEADER])
        if len(sent) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json=1)

    lost, answered = _attempts("first", "lost"), _attempts("retry", "answered")
    client = get_service_client(_SyncMeteredServiceClient, request_retry=True)
    inner = cast(Any, client)
    inner._sync_clients[_MeteredService.__name__] = httpx.Client(
        transport=httpx.MockTransport(answer), base_url=inner.base_url
    )
    try:
        assert client.ping() == 1
    finally:
        inner.close()

    assert {
        "numbers sent": sent,
        "first, lost": _attempts("first", "lost") - lost,
        "retry, answered": _attempts("retry", "answered") - answered,
    } == {"numbers sent": ["1", "2"], "first, lost": 1, "retry, answered": 1}


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_backoff")
async def test_a_routed_calls_attempts_are_counted_and_numbered_per_call():
    """A routed call, such as one about a lease, is counted and numbered as
    any call is: its first attempt finds the replica refusing connections and
    its retry is answered, each sending its number, and the next call starts
    again from one."""
    sent: list[tuple[str, str]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append((request.url.host, request.headers[CALL_ATTEMPT_HEADER]))
        if len(sent) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json=1)

    lost, answered = _attempts("first", "lost"), _attempts("retry", "answered")

    async with _client_answered_by(answer, routed=True) as client:
        assert await client.ping() == 1
        assert await client.ping() == 1

    assert {
        "sent": sent,
        "first, lost": _attempts("first", "lost") - lost,
        "retry, answered": _attempts("retry", "answered") - answered,
    } == {
        "sent": [("replica-1", "1"), ("replica-1", "2"), ("replica-1", "1")],
        "first, lost": 1,
        "retry, answered": 1,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        (503, "unavailable"),
        (500, "server_error"),
        (400, "client_error"),
        (200, "bad_answer"),
    ],
)
async def test_an_error_answer_is_counted_by_its_status(status: int, outcome: str):
    """A call that isn't retried, answered with an error, or with a 200 it
    can't read (no body): counted once, by the kind of answer it got."""
    before = _attempts("first", outcome)

    async with _client_answered_by(
        lambda _request: httpx.Response(status), request_retry=False
    ) as client:
        with pytest.raises(Exception):
            await client.ping()

    assert _attempts("first", outcome) - before == 1


@asynccontextmanager
async def _served(service: _MeteredService) -> AsyncIterator[httpx.AsyncClient]:
    """The service's own app, called in-process with the internal key."""
    app = service.build_fastapi_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://metered",
        headers=internal_auth_headers(),
    ) as client:
        yield client


@pytest.mark.asyncio
async def test_a_server_counts_a_call_sent_again():
    service = _MeteredService()
    before = _sample(
        "autogpt_rpc_replayed_calls_total", service=service.service_name, method="ping"
    )

    async with _served(service) as client:
        first = await client.post("/ping", json={}, headers={CALL_ATTEMPT_HEADER: "1"})
        again = await client.post("/ping", json={}, headers={CALL_ATTEMPT_HEADER: "2"})

    assert (first.status_code, again.status_code) == (200, 200)
    assert (
        _sample(
            "autogpt_rpc_replayed_calls_total",
            service=service.service_name,
            method="ping",
        )
        - before
        == 1
    )


@pytest.mark.asyncio
async def test_a_call_to_a_path_the_service_lacks_is_counted_as_unknown():
    """A path that is none of the service's methods is counted under
    "unknown", so a caller can't add a series per path it makes up."""
    service = _MeteredService()

    def replayed(method: str) -> float:
        return _sample(
            "autogpt_rpc_replayed_calls_total",
            service=service.service_name,
            method=method,
        )

    before = replayed("unknown")

    async with _served(service) as client:
        answer = await client.post(
            "/made_up_path", json={}, headers={CALL_ATTEMPT_HEADER: "2"}
        )

    assert (answer.status_code, replayed("unknown") - before) == (404, 1)
    assert replayed("made_up_path") == 0


@pytest.mark.asyncio
async def test_a_call_without_the_internal_key_is_refused_before_its_attempt_counts():
    """The internal key is checked before anything reads a call's attempt:
    a call without it that names a resend is refused, and nothing counts it
    as one."""
    service = _MeteredService()
    before = _sample(
        "autogpt_rpc_replayed_calls_total", service=service.service_name, method="ping"
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=service.build_fastapi_app()),
        base_url="http://metered",
    ) as client:
        refused = await client.post(
            "/ping", json={}, headers={CALL_ATTEMPT_HEADER: "2"}
        )

    assert (
        refused.status_code,
        _sample(
            "autogpt_rpc_replayed_calls_total",
            service=service.service_name,
            method="ping",
        )
        - before,
    ) == (401, 0)


@pytest.mark.asyncio
async def test_a_server_answers_each_call_as_the_attempt_it_names():
    """The handler answers as the attempt its call named, which a keyed
    write reads to tell its own resend (`backend.data.keyed_writes`); a call
    that names none is a first send. The number lasts only for its call."""
    async with _served(_MeteredService()) as client:
        first = await client.post(
            "/attempt", json={}, headers={CALL_ATTEMPT_HEADER: "1"}
        )
        again = await client.post(
            "/attempt", json={}, headers={CALL_ATTEMPT_HEADER: "3"}
        )
        unnamed = await client.post("/attempt", json={})

    assert [first.json(), again.json(), unnamed.json()] == [1, 3, 1]
    assert answering_attempt.get() == 1


@pytest.mark.asyncio
async def test_the_calls_in_flight_are_counted_when_the_server_is_told_to_stop():
    """A call is being handled when the server is told to stop: it is in
    flight, and counted as such; once it ends, nothing is."""
    service = _MeteredService()
    name = service.service_name
    before = _sample("autogpt_rpc_calls_in_flight_at_shutdown_total", service=name)

    async with _served(service) as client:
        call = asyncio.create_task(client.post("/hold", json={}))
        try:
            async with asyncio.timeout(10):
                await service.holding.wait()
            in_flight = list(service._calls_in_flight)
            gauge = _sample("autogpt_rpc_calls_in_flight", service=name)
            report_calls_in_flight_at_shutdown(name, service._calls_in_flight)
            service.let_go.set()
            async with asyncio.timeout(10):
                answered = await call
        finally:
            service.let_go.set()
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)

    assert {
        "in flight": in_flight,
        "gauge": gauge,
        "counted at the stop": _sample(
            "autogpt_rpc_calls_in_flight_at_shutdown_total", service=name
        )
        - before,
        "answered": answered.status_code,
        "left in flight": service._calls_in_flight,
        "gauge after": _sample("autogpt_rpc_calls_in_flight", service=name),
    } == {
        "in flight": ["hold"],
        "gauge": 1,
        "counted at the stop": 1,
        "answered": 200,
        "left in flight": [],
        "gauge after": 0,
    }


@pytest.mark.asyncio
async def test_a_server_told_to_stop_fails_its_health_check(
    monkeypatch: pytest.MonkeyPatch,
):
    """Told to stop, the server's health check fails at once, so it leaves
    rotation while it finishes the calls it has."""
    monkeypatch.setattr(
        service_module, "report_calls_in_flight_at_shutdown", lambda *_args: None
    )
    monkeypatch.setattr(service_module, "stop_retry_loops", lambda: None)
    service = _MeteredService()
    service.http_server = MagicMock()

    async with _served(service) as client:
        before = await client.get("/health_check")
        service._self_terminate(signal.SIGTERM, None)
        after = await client.get("/health_check")
        after_async = await client.get("/health_check_async")

    assert [before.status_code, after.status_code, after_async.status_code] == [
        200,
        503,
        503,
    ]


def test_the_server_drains_its_calls_for_a_bounded_time(
    monkeypatch: pytest.MonkeyPatch,
):
    """Told to stop, the server answers the calls it has for at most the
    drain's bound, which outlasts a checked write's transaction."""
    configs: list[dict[str, Any]] = []

    def config(*_args: Any, **kwargs: Any) -> MagicMock:
        configs.append(kwargs)
        return MagicMock()

    monkeypatch.setattr(service_module.uvicorn, "Config", config)
    monkeypatch.setattr(service_module.uvicorn, "Server", MagicMock())
    service = _MeteredService()
    monkeypatch.setattr(service, "run_and_wait", lambda _serving: None)
    monkeypatch.setattr(service, "cleanup", lambda: None)
    service.fastapi_app = MagicMock()

    service._AppService__start_fastapi()  # type: ignore[attr-defined]

    assert [c["timeout_graceful_shutdown"] for c in configs] == [
        service_module.RPC_GRACEFUL_SHUTDOWN_SECONDS
    ]
    assert (
        service_module.RPC_GRACEFUL_SHUTDOWN_SECONDS
        > TRANSACTION_TIMEOUT.total_seconds()
    )


def test_sigterm_reports_the_calls_still_in_flight(monkeypatch: pytest.MonkeyPatch):
    """Told to stop, the server counts the calls it is still handling as it
    stops taking new ones."""
    reported = MagicMock()
    monkeypatch.setattr(service_module, "report_calls_in_flight_at_shutdown", reported)
    monkeypatch.setattr(service_module, "stop_retry_loops", lambda: None)
    service = _MeteredService()
    service._calls_in_flight = ["hold"]
    service.http_server = MagicMock()

    service._self_terminate(signal.SIGTERM, None)

    reported.assert_called_once_with(service.service_name, ["hold"])
    service.http_server.handle_exit.assert_called_once()


@pytest.mark.asyncio
async def test_a_busy_answer_is_counted_by_the_lock_that_was_busy():
    service = _MeteredService()
    before = _sample(
        "autogpt_rpc_busy_answers_total",
        service=service.service_name,
        method="busy",
        lock="org",
    )

    async with _served(service) as client:
        answer = await client.post("/busy", json={})

    assert answer.status_code == 503
    assert (
        _sample(
            "autogpt_rpc_busy_answers_total",
            service=service.service_name,
            method="busy",
            lock="org",
        )
        - before
        == 1
    )


def test_a_pool_timeout_is_counted_where_the_engine_answers():
    """The query engine answers that the query waited out the connection
    pool: counted, and raised as before."""
    engine = object.__new__(db_errors._QueryEngine)
    pool_timeout = {
        "errors": [
            {
                "user_facing_error": {
                    "error_code": "P2024",
                    "message": "Timed out fetching a new connection from the "
                    "connection pool.",
                    "meta": {},
                }
            }
        ]
    }
    before = _sample("autogpt_db_pool_timeouts_total")

    with pytest.raises(Exception):
        engine._process_response_data(data=pool_timeout, response=MagicMock())

    assert _sample("autogpt_db_pool_timeouts_total") - before == 1


class _Stop(Exception):
    """Ends the loop-lag watch after the timers a test wants."""


@pytest.mark.asyncio
async def test_the_loop_lag_is_how_late_a_due_timer_ran():
    """Each one-second timer runs a quarter of a second late: two readings
    of 0.25 s are observed."""
    now = {"t": 100.0}
    timers = 0

    async def late(seconds: float) -> None:
        nonlocal timers
        timers += 1
        if timers > 2:
            raise _Stop
        now["t"] += seconds + 0.25

    count = _sample("autogpt_event_loop_lag_seconds_count", service="lagging")
    total = _sample("autogpt_event_loop_lag_seconds_sum", service="lagging")

    with pytest.raises(_Stop):
        await watch_loop_lag("lagging", 1.0, clock=lambda: now["t"], sleep=late)

    assert {
        "readings": _sample("autogpt_event_loop_lag_seconds_count", service="lagging")
        - count,
        "late by": round(
            _sample("autogpt_event_loop_lag_seconds_sum", service="lagging") - total,
            6,
        ),
    } == {"readings": 2, "late by": 0.5}


@pytest.mark.asyncio
async def test_the_loop_lag_is_watched_while_the_server_serves(
    monkeypatch: pytest.MonkeyPatch,
):
    """The watch starts once the service has started, and is stopped, and
    waited for, as it stops."""
    watching, stopped = asyncio.Event(), asyncio.Event()

    async def watch(_service: str) -> None:
        watching.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    @asynccontextmanager
    async def no_startup(_self: Any, _app: Any) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(service_module, "watch_loop_lag", watch)
    monkeypatch.setattr(AppService, "lifespan", no_startup)
    monkeypatch.setattr(service_module, "freeze_startup_heap", lambda: None)
    service = _MeteredService()

    async with service._serving_lifespan(AsyncMock()):
        async with asyncio.timeout(10):
            await watching.wait()
        was_stopped = stopped.is_set()

    assert (was_stopped, stopped.is_set()) == (False, True)
