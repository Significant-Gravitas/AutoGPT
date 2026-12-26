"""A service call, end to end: a real service process, the real client over
HTTP, each failure caused for real, and each count read from a real registry,
the test's own for the client and the service's ``/metrics`` for the server.

The rule (`backend.util.service`): a retrying client sends a call again only
when it got no answer (refused, cut off on the way, its answer lost or not in
time), when the service lacks the call's route, or when the service answered
503 "ask again" (``X-Ask-Again``) for a condition that passes: a lost
database connection, a pool with no connection free, Redis or a webhook's
setup lock out of reach, an expert whose hire couldn't reattach its triggers.
Only the header says so: the same condition answered without it, as a server
on the release before the header answered it, is the call's answer. Anything
else a method raises is the call's answer too, sent once. A call is sent
again for at most five minutes from its first attempt, and at most three
times in all while the pool stays busy. The client counts every attempt by
how it ended, and the service every call it was sent again."""

import asyncio
import contextlib
import inspect
import logging
import re
import time
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, TypeVar, cast
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from prisma.errors import DataError, UniqueViolationError
from starlette.responses import PlainTextResponse

from backend.data import db_errors
from backend.util import exceptions as shared_errors
from backend.util import retry as retry_module
from backend.util import service as service_module
from backend.util.service import (
    AppService,
    AppServiceClient,
    HTTPClientError,
    HTTPServerError,
    UnhealthyServiceError,
    endpoint_to_async,
    endpoint_to_sync,
    expose,
    get_service_client,
)
from backend.util.service_auth import internal_auth_headers
from backend.util.service_e2e_test_support import (
    HANG_SECONDS,
    FaultyLink,
    attempts,
    counted_since,
    gave_up_reports,
    metric,
    ready,
    serve_metrics,
    until,
)

PORT = 18981
LINK_PORT = 18982
PREVIOUS_RELEASE_PORT = 18984
ASK_AGAIN = "X-Ask-Again"
C = TypeVar("C", bound=AppServiceClient)

# The conditions that pass, which a service answers "ask again": anything else
# a method raises is the call's answer.
_ASKED_AGAIN = {
    "DatabaseConnectionError",
    "DatabasePoolBusyError",
    "ScopeLocksBusyError",
    "RedisError",
    "WebhookSetupUnavailableError",
    "ExpertHireUnavailableError",
}


class _RefusedHere(Exception):
    """An error of the test's own, which client and service have both loaded."""


# Every error the sweep has a method raise, by name: each class in
# `backend.util.exceptions`, the database's, Prisma's, a failed health
# check's, the client's own, some of Python's, and one of the test's. The busy
# pool's is looked up rather than imported, so that on a release without it
# these tests still run, and fail by what they assert.
_CASES: dict[str, type[BaseException] | None] = {
    **{
        name: cls
        for name, cls in inspect.getmembers(shared_errors, inspect.isclass)
        if issubclass(cls, BaseException) and cls.__module__ == shared_errors.__name__
    },
    "DatabaseConnectionError": db_errors.DatabaseConnectionError,
    "DatabasePoolBusyError": getattr(db_errors, "DatabasePoolBusyError", None),
    "DataError": DataError,
    "UniqueViolationError": UniqueViolationError,
    "UnhealthyServiceError": UnhealthyServiceError,
    "HTTPServerError": HTTPServerError,
    "HTTPClientError": HTTPClientError,
    **{
        cls.__name__: cls
        for cls in (
            ValueError,
            RuntimeError,
            TimeoutError,
            ConnectionError,
            KeyError,
            PermissionError,
            NotImplementedError,
        )
    },
    "_RefusedHere": _RefusedHere,
}
# The query engine's code for each database error a sweep raises.
_ENGINE_CODES = {
    "DatabaseConnectionError": "P1017",
    "DatabasePoolBusyError": "P2024",
    "UniqueViolationError": "P2002",
}
# The errors that take more than a message.
_MADE_WITH: dict[str, Callable[[str], BaseException]] = {
    "ExpertLimitExceededError": lambda _: shared_errors.ExpertLimitExceededError(3),
    "RaisedExpertLifetimeLimitExceededError": (
        lambda _: shared_errors.RaisedExpertLifetimeLimitExceededError(3)
    ),
    "InsufficientBalanceError": (
        lambda message: shared_errors.InsufficientBalanceError(
            message, "user-1", 0, 100
        )
    ),
    "ModerationError": (
        lambda message: shared_errors.ModerationError(message, "user-1", "run-1")
    ),
    "GraphValidationError": (
        lambda message: shared_errors.GraphValidationError(
            message, {"node-1": {"field": "bad"}}
        )
    ),
    "ExpertRunPausedError": (
        lambda message: shared_errors.ExpertRunPausedError(message, "expert-1")
    ),
    "TeamExpertsOffError": (
        lambda message: shared_errors.TeamExpertsOffError(message, "expert-1")
    ),
    "UnhealthyServiceError": lambda message: UnhealthyServiceError(message, log=False),
    "HTTPServerError": lambda message: HTTPServerError(500, message),
    "HTTPClientError": lambda message: HTTPClientError(400, message),
}


def _error(case: str, message: str) -> BaseException:
    """The error *case* names (`_CASES`), made with *message*."""
    cls = _CASES[case]
    if cls is None:
        return LookupError(f"No {case} in this release")
    made_with = _MADE_WITH.get(case)
    if made_with is not None:
        return made_with(message)
    if issubclass(cls, DataError):
        return cls(
            {
                "user_facing_error": {
                    "error_code": _ENGINE_CODES.get(case),
                    "message": message,
                }
            }
        )
    if issubclass(cls, shared_errors.BlockError):
        return cls(message, "a-block", "block-1")
    return cls(message)


class _CallsService(AppService):
    """A service whose methods fail as a test asks, run as a process of its
    own, which counts each time a call reaches it."""

    def __init__(self) -> None:
        super().__init__()
        self.arrived: Counter[str] = Counter()
        self.held: dict[str, asyncio.Event] = {}

    @classmethod
    def get_port(cls) -> int:
        return PORT

    def run(self) -> None:
        serve_metrics()
        super().run()

    @expose
    async def answer_after(
        self, token: str, failures: int, case: str, message: str = "refused"
    ) -> str:
        """Raise the error *case* names the first *failures* times a call
        with *token* arrives, then answer."""
        self.arrived[token] += 1
        if self.arrived[token] <= failures:
            raise _error(case, message)
        return "answered"

    @expose
    async def answer_after_too(
        self, token: str, failures: int, case: str, message: str = "refused"
    ) -> str:
        """`answer_after`, as a method of another name."""
        return await self.answer_after(token, failures, case, message)

    @expose
    async def hold_first(self, token: str) -> str:
        """Hold the first call with *token* until `let_go`; answer every
        later one at once."""
        self.arrived[token] += 1
        if self.arrived[token] == 1:
            await self.held.setdefault(token, asyncio.Event()).wait()
        return "answered"

    @expose
    async def let_go(self, token: str) -> None:
        self.held.setdefault(token, asyncio.Event()).set()

    @expose
    async def arrivals(self, token: str) -> int:
        return self.arrived[token]

    @expose
    async def unreadable(self, token: str) -> PlainTextResponse:
        """A 200 whose body isn't the JSON a call is answered with."""
        self.arrived[token] += 1
        return PlainTextResponse("not json")

    @expose
    async def freeze(self, seconds: float) -> str:
        """Hold this process's event loop for *seconds*, as a blocking call
        or a long garbage collection does."""
        time.sleep(seconds)
        return "thawed"


class _CallsServiceClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return _CallsService

    answer_after = endpoint_to_async(_CallsService.answer_after)
    answer_after_too = endpoint_to_async(_CallsService.answer_after_too)
    hold_first = endpoint_to_async(_CallsService.hold_first)
    let_go = endpoint_to_async(_CallsService.let_go)
    arrivals = endpoint_to_async(_CallsService.arrivals)
    unreadable = endpoint_to_async(_CallsService.unreadable)
    freeze = endpoint_to_async(_CallsService.freeze)


class _SyncCallsServiceClient(AppServiceClient):
    """The calls service as a synchronous caller has it."""

    @classmethod
    def get_service_type(cls):
        return _CallsService

    answer_after = endpoint_to_sync(_CallsService.answer_after)
    answer_after_too = endpoint_to_sync(_CallsService.answer_after_too)


class _LinkedCallsService(_CallsService):
    """The calls service as a client reaches it through a `FaultyLink`."""

    @classmethod
    def get_port(cls) -> int:
        return LINK_PORT


class _LinkedCallsServiceClient(_CallsServiceClient):
    @classmethod
    def get_service_type(cls):
        return _LinkedCallsService


class _NextReleaseCallsService(_CallsService):
    """The calls service as a later release has it: with a method the
    running one lacks."""

    @expose
    async def added_later(self) -> str:
        return "added"


class _NextReleaseCallsServiceClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return _NextReleaseCallsService

    added_later = endpoint_to_async(_NextReleaseCallsService.added_later)


class _PreviousReleaseCallsService(_CallsService):
    """The calls service as a server on the release before ``X-Ask-Again``
    answers, run as a process of its own. That release answered a condition
    that passes as it answered any error, without the header: a lost database
    connection 503, from the one handler it had for one, and the rest 500,
    its catch-all. It had no busy pool error; one here, a kind of lost
    connection, gets that 503."""

    # Only the class's own exposed methods are served.
    answer_after = _CallsService.answer_after
    arrivals = _CallsService.arrivals

    @classmethod
    def get_port(cls) -> int:
        return PREVIOUS_RELEASE_PORT

    @classmethod
    def _register_exception_handlers(cls, app: FastAPI) -> None:
        app.add_exception_handler(
            db_errors.DatabaseConnectionError, cls._handle_internal_http_error(503)
        )
        app.add_exception_handler(Exception, cls._handle_internal_http_error(500))


class _PreviousReleaseCallsServiceClient(_CallsServiceClient):
    @classmethod
    def get_service_type(cls):
        return _PreviousReleaseCallsService


class _SyncPreviousReleaseCallsServiceClient(_SyncCallsServiceClient):
    @classmethod
    def get_service_type(cls):
        return _PreviousReleaseCallsService


@pytest.fixture(scope="module")
async def calls_service() -> AsyncIterator[None]:
    service = _CallsService()
    service.start(background=True)
    try:
        await ready(PORT)
        yield
    finally:
        service.stop()


@pytest.fixture(scope="module")
async def previous_release_service() -> AsyncIterator[None]:
    service = _PreviousReleaseCallsService()
    service.start(background=True)
    try:
        await ready(PREVIOUS_RELEASE_PORT)
        yield
    finally:
        service.stop()


class _FakeClock:
    """A retrying client's clock and waits, where a wait only moves the
    clock on: by as long as it asked, or, for a wait a test makes end late,
    to the time it set (`ends_at`, by the wait's number from one), as a
    process paused while it waited wakes past its time."""

    def __init__(self) -> None:
        self.now = 0.0
        self.waits = 0
        self.ends_at: dict[int, float] = {}

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.waits += 1
        self.now = max(self.now + seconds, self.ends_at.get(self.waits, 0.0))

    async def async_sleep(self, seconds: float) -> None:
        self.sleep(seconds)


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    """A retrying client that waits no real time between its attempts: what
    a test reads of time is how far those waits moved this clock."""
    clock = _FakeClock()
    monkeypatch.setattr(service_module, "monotonic", clock.monotonic)
    monkeypatch.setattr(retry_module, "_interruptible_sleep", clock.sleep)
    monkeypatch.setattr(retry_module, "_interruptible_async_sleep", clock.async_sleep)
    return clock


@pytest.fixture
def alerts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The critical alerts calls that gave up send, each one's message, with
    the alerts' rate limit fresh for the test."""
    sent: list[str] = []
    monkeypatch.setattr(retry_module, "_alert_rate_limiter", {})
    monkeypatch.setattr(
        service_module, "_send_critical_alert", sent.append, raising=False
    )
    return sent


@contextlib.asynccontextmanager
async def _client(client_type: type[C], **options: Any) -> AsyncIterator[C]:
    """A real client of *client_type*'s service, closed as the test ends."""
    client = get_service_client(client_type, **options)
    try:
        yield client
    finally:
        await cast(Any, client).aclose()


async def _sent(call: Awaitable[Any]) -> Any:
    """What a call came to: its answer, or the error raised to its caller."""
    async with asyncio.timeout(HANG_SECONDS):
        try:
            return await call
        except Exception as error:
            return error


def _came_to(result: Any) -> str:
    if isinstance(result, BaseException):
        return f"raised {type(result).__name__}"
    return str(result)


async def _raw(
    method: str,
    *,
    port: int = PORT,
    key: bool = True,
    attempt: int | None = None,
    **body: Any,
) -> httpx.Response:
    """One call to the service on *port*, sent as it is: with the internal key
    unless *key* is false, and naming the attempt it is when *attempt* is
    given."""
    headers = {**internal_auth_headers()} if key else {}
    if attempt is not None:
        headers["X-Call-Attempt"] = str(attempt)
    async with httpx.AsyncClient(
        base_url=f"http://localhost:{port}", timeout=HANG_SECONDS
    ) as raw:
        return await raw.post(f"/{method}", json=body, headers=headers)


async def _sends(token: str, port: int = PORT) -> int:
    """How many times calls with *token* reached the service on *port*."""
    return (await _raw("arrivals", port=port, token=token)).json()


async def _sent_again(method: str) -> float:
    """The calls of *method* the service counted as sent again."""
    return await metric(
        PORT,
        "autogpt_rpc_replayed_calls_total",
        service="_CallsService",
        method=method,
    )


def _ended_by(status: int) -> str:
    """How the client counts an attempt answered with *status*, an error:
    "unavailable" for a 503, "server_error" for any other 5xx, and
    "client_error" for a 4xx."""
    if status == 503:
        return "unavailable"
    return "server_error" if status >= 500 else "client_error"


def _caller(calling: str) -> type[AppServiceClient]:
    """The client a caller has: one whose calls are coroutines ("async"),
    or one whose calls block, made from a thread of their own ("sync")."""
    return _SyncCallsServiceClient if calling == "sync" else _CallsServiceClient


async def _call(client: Any, method: str, calling: str, *args: Any) -> Any:
    """What *client*'s *method* came to (`_sent`), sent as the *calling*
    caller sends it (`_caller`)."""
    send = getattr(client, method)
    if calling == "sync":
        return await _sent(asyncio.to_thread(send, *args))
    return await _sent(send(*args))


@pytest.mark.parametrize("calling", ["async", "sync"])
@pytest.mark.parametrize("case", sorted(_CASES))
async def test_a_methods_error_is_its_answer_and_a_passing_condition_is_asked_again(
    calls_service: None, fake_clock: _FakeClock, case: str, calling: str
):
    """A method raises *case* for its first two sends, then answers. A
    condition that passes is answered 503 "ask again", and the call is sent
    again until it is answered, on its third send; anything else is the
    call's answer, raised to the caller from its one send. The client counts
    each attempt by how it ended, and the service each send after the
    first. Every class in ``backend.util.exceptions`` is swept, so one added
    later is covered the day it is added."""
    _error(case, "made here")  # one that can't be made fails here, by name
    probe = await _raw("answer_after", token=uuid4().hex, failures=1, case=case)
    token = uuid4().hex
    counted = attempts("_CallsService", "answer_after")
    sent_again = await _sent_again("answer_after")

    client_type = _SyncCallsServiceClient if calling == "sync" else _CallsServiceClient
    async with _client(client_type, request_retry=True) as client:
        send = cast(Any, client).answer_after
        if calling == "sync":
            result = await _sent(asyncio.to_thread(send, token, 2, case))
        else:
            result = await _sent(send(token, 2, case))

    asked_again = case in _ASKED_AGAIN
    assert {
        "an error answer": probe.status_code >= 400,
        "ask again": probe.headers.get(ASK_AGAIN),
        "came to": "answered" if result == "answered" else "raised",
        "sends": await _sends(token),
        "client counted": counted_since(
            counted, attempts("_CallsService", "answer_after")
        ),
        "service counted sent again": await _sent_again("answer_after") - sent_again,
    } == {
        "an error answer": True,
        "ask again": "1" if asked_again else None,
        "came to": "answered" if asked_again else "raised",
        "sends": 3 if asked_again else 1,
        "client counted": (
            {"first unavailable": 1, "retry unavailable": 1, "retry answered": 1}
            if asked_again
            else {f"first {_ended_by(probe.status_code)}": 1}
        ),
        "service counted sent again": 2 if asked_again else 0,
    }


# The client a caller has for each release's server, by how it calls
# (`_caller`): this release's, which marks a condition that passes "ask
# again", and the one before's, which didn't.
_CALLERS: dict[tuple[str, str], type[AppServiceClient]] = {
    ("this release", "async"): _CallsServiceClient,
    ("this release", "sync"): _SyncCallsServiceClient,
    ("the release before", "async"): _PreviousReleaseCallsServiceClient,
    ("the release before", "sync"): _SyncPreviousReleaseCallsServiceClient,
}
# The status a server on the release before answered a condition that passes
# with (`_PreviousReleaseCallsService`): 503 for a lost database connection,
# and its catch-all 500 for the rest.
_UNMARKED_STATUS = {"DatabaseConnectionError": 503, "DatabasePoolBusyError": 503}


@pytest.mark.parametrize("calling", ["async", "sync"])
@pytest.mark.parametrize("release", ["this release", "the release before"])
@pytest.mark.parametrize("case", sorted(_ASKED_AGAIN))
async def test_the_ask_again_header_alone_sends_a_call_again(
    calls_service: None,
    previous_release_service: None,
    fake_clock: _FakeClock,
    case: str,
    release: str,
    calling: str,
):
    """A method raises *case*, a condition that passes, for its first two
    sends, then answers. This release's server answers it 503 "ask again",
    and the call is sent again until it is answered, on its third send. A
    server on the release before answered the same condition without the
    header: that answer is final, 503 or 500, whatever its error, so the
    call is sent once and its caller gets the error. A busy pool's is no
    different: busy answers are counted by their class, but only the header
    sends one again."""
    marked = release == "this release"
    port = PORT if marked else PREVIOUS_RELEASE_PORT
    service = "_CallsService" if marked else "_PreviousReleaseCallsService"
    probe = await _raw(
        "answer_after", port=port, token=uuid4().hex, failures=1, case=case
    )
    token = uuid4().hex
    counted = attempts(service, "answer_after")

    async with _client(_CALLERS[release, calling], request_retry=True) as client:
        result = await _call(client, "answer_after", calling, token, 2, case)

    status = 503 if marked else _UNMARKED_STATUS.get(case, 500)
    assert {
        "answered": probe.status_code,
        "ask again": probe.headers.get(ASK_AGAIN),
        "came to": _came_to(result),
        "sends": await _sends(token, port),
        "client counted": counted_since(counted, attempts(service, "answer_after")),
    } == {
        "answered": status,
        "ask again": "1" if marked else None,
        "came to": "answered" if marked else f"raised {case}",
        "sends": 3 if marked else 1,
        "client counted": (
            {"first unavailable": 1, "retry unavailable": 1, "retry answered": 1}
            if marked
            else {f"first {_ended_by(status)}": 1}
        ),
    }


# How a call can get no answer, and how many of its sends reach the service:
# refused, or cut on the way, it never arrived, and only its resend does; its
# answer dropped, or not in time, the service ran it, and runs its resend.
_NO_ANSWER = {"refused": 1, "cut on the way": 1, "answer dropped": 2, "timed out": 2}


@pytest.mark.parametrize("lost", list(_NO_ANSWER))
async def test_a_call_that_got_no_answer_is_sent_again_until_it_is_answered(
    calls_service: None, lost: str
):
    """A call that never reached the service, or whose answer never came
    back, has no answer yet: it is sent again, and answered, even when the
    service ran it already. The client counts its first attempt lost and the
    one that was answered a retry; the service counts the send after the
    first."""
    token = uuid4().hex
    method = "hold_first" if lost == "timed out" else "answer_after"
    service = "_CallsService" if lost == "timed out" else "_LinkedCallsService"
    counted = attempts(service, method)
    sent_again = await _sent_again(method)

    if lost == "timed out":
        try:
            async with _client(
                _CallsServiceClient, request_retry=True, call_timeout=10
            ) as client:
                result = await _sent(client.hold_first(token))
        finally:
            await _raw("let_go", token=token)
    else:
        result = await _sent_through_a_faulty_link(lost, token, counted)

    tally = counted_since(counted, attempts(service, method))
    if lost == "refused":
        # The link opens once the first refusal is counted; a send that a
        # stalled runner makes before it is refused as well.
        tally.pop("retry lost", None)
    assert {
        "came to": _came_to(result),
        "sends": await _sends(token),
        "client counted": tally,
        "service counted sent again": await _sent_again(method) - sent_again,
    } == {
        "came to": "answered",
        "sends": _NO_ANSWER[lost],
        "client counted": {"first lost": 1, "retry answered": 1},
        "service counted sent again": 1,
    }


async def _sent_through_a_faulty_link(
    lost: str, token: str, counted: dict[tuple[str, str], float]
) -> Any:
    """Send `answer_after` through a `FaultyLink` that loses its first
    attempt as *lost* says: refused while the link is shut, or cut on the
    way, or with its answer dropped."""
    faults = {
        "cut on the way": [FaultyLink.CUT],
        "answer dropped": [FaultyLink.DROP_ANSWER],
    }
    link = FaultyLink(LINK_PORT, PORT, faults.get(lost, []))

    async def refused() -> bool:
        now = attempts("_LinkedCallsService", "answer_after")
        return now["first", "lost"] > counted["first", "lost"]

    if lost != "refused":
        await link.open()
    try:
        async with _client(_LinkedCallsServiceClient, request_retry=True) as client:
            call = asyncio.create_task(
                _sent(client.answer_after(token, 0, "RuntimeError"))
            )
            try:
                if lost == "refused":
                    await until(refused, "the first attempt refused")
                    await link.open()
                return await call
            finally:
                call.cancel()
                await asyncio.gather(call, return_exceptions=True)
    finally:
        await link.close()


@pytest.mark.parametrize("calling", ["async", "sync"])
async def test_a_condition_that_doesnt_pass_is_asked_again_until_the_calls_deadline(
    calls_service: None,
    calling: str,
    fake_clock: _FakeClock,
    alerts: list[str],
    caplog: pytest.LogCaptureFixture,
):
    """A condition that never passes is asked again until five minutes after
    the call's first attempt, however many attempts fit in them, and the call
    then raises it. Each call that gives up so is logged as an error with its
    service, method, attempts and time taken; its service and method are
    alerted once within the alerts' rate limit, so three calls to two methods
    make three errors and two alerts, each showing only the error's first
    100 characters."""
    message = "the cache is out of reach " * 10
    calls: list[tuple[str, str, int, bool]] = []
    async with _client(_caller(calling), request_retry=True) as client:
        with caplog.at_level(logging.ERROR, logger=service_module.logger.name):
            for method in ("answer_after", "answer_after", "answer_after_too"):
                token = uuid4().hex
                started = fake_clock.now
                result = await _call(
                    client, method, calling, token, 10**6, "RedisError", message
                )
                sends = await _sends(token)
                calls.append(
                    (
                        _came_to(result),
                        method,
                        sends,
                        240 <= fake_clock.now - started < 300,
                    )
                )

    reports = gave_up_reports(caplog.records)
    assert {
        "calls": [
            (came_to, method, sends >= 10, within)
            for came_to, method, sends, within in calls
        ],
        "reports": [
            (r["call"], r["limit"], int(r["attempts"]), r["level"], r["error"])
            for r in reports
        ],
        "alerts": [alert.splitlines()[0] for alert in alerts],
        "alerts show": {
            f"Last error: RedisError: {message[:100]}\n" in alert
            and message[:101] not in alert
            for alert in alerts
        },
    } == {
        "calls": [
            ("raised RedisError", "answer_after", True, True),
            ("raised RedisError", "answer_after", True, True),
            ("raised RedisError", "answer_after_too", True, True),
        ],
        "reports": [
            (
                f"_CallsService.{method}",
                "deadline",
                sends,
                "ERROR",
                f"RedisError: {message}",
            )
            for _, method, sends, _ in calls
        ],
        "alerts": [
            "🚨 CRITICAL: Service call gave up: _CallsService.answer_after",
            "🚨 CRITICAL: Service call gave up: _CallsService.answer_after_too",
        ],
        "alerts show": {True},
    }


@pytest.mark.parametrize("calling", ["async", "sync"])
async def test_how_long_a_call_is_asked_again_is_a_setting(
    calls_service: None,
    calling: str,
    fake_clock: _FakeClock,
    alerts: list[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    """A stack sets how long a call is asked again
    (``rpc_call_deadline_seconds``), as one without some service does so that
    a call to it fails fast. Set to 30 s, a condition that never passes is
    asked five times, the last before 30 s have passed, and the call then
    gives up at its deadline."""
    monkeypatch.setattr(service_module.config, "rpc_call_deadline_seconds", 30)
    token = uuid4().hex
    async with _client(_caller(calling), request_retry=True) as client:
        with caplog.at_level(logging.ERROR, logger=service_module.logger.name):
            started = fake_clock.now
            result = await _call(
                client, "answer_after", calling, token, 10**6, "RedisError"
            )
            took = fake_clock.now - started

    assert {
        "came to": _came_to(result),
        "sends": await _sends(token),
        "within the deadline": took < 30,
        "reports": [
            (r["call"], r["limit"], r["attempts"])
            for r in gave_up_reports(caplog.records)
        ],
        "alerts": len(alerts),
    } == {
        "came to": "raised RedisError",
        "sends": 5,
        "within the deadline": True,
        "reports": [("_CallsService.answer_after", "deadline", "5")],
        "alerts": 1,
    }


@pytest.mark.parametrize("calling", ["async", "sync"])
async def test_a_pool_that_stays_busy_is_asked_three_times_then_answered_busy(
    calls_service: None,
    calling: str,
    fake_clock: _FakeClock,
    alerts: list[str],
    caplog: pytest.LogCaptureFixture,
):
    """Each send that finds the pool busy held the service for the pool's
    whole wait, so a busy pool is asked three times in all, then the call
    raises its busy answer: logged as a warning, since a few busy answers are
    contention that passes, and not alerted. Each retry's warning names the
    service and the method."""
    token = uuid4().hex
    async with _client(_caller(calling), request_retry=True) as client:
        with (
            caplog.at_level(logging.WARNING, logger=service_module.logger.name),
            caplog.at_level(logging.WARNING, logger=retry_module.logger.name),
        ):
            result = await _call(
                client, "answer_after", calling, token, 10**6, "DatabasePoolBusyError"
            )

    assert {
        "came to": _came_to(result),
        "sends": await _sends(token),
        "reports": [
            (r["call"], r["limit"], r["attempts"], r["level"])
            for r in gave_up_reports(caplog.records)
        ],
        "retries": _retries_logged(caplog.records),
        "alerts": alerts,
    } == {
        "came to": "raised DatabasePoolBusyError",
        "sends": 3,
        "reports": [("_CallsService.answer_after", "busy limit", "3", "WARNING")],
        "retries": [
            ("Service communication _CallsService", "1", "answer_after"),
            ("Service communication _CallsService", "2", "answer_after"),
        ],
        "alerts": [],
    }


def _retries_logged(records: list[logging.LogRecord]) -> list[tuple[str, ...]]:
    """The retries *records* log a warning for, each as what it was in, its
    attempt and the call it names."""
    found = (
        re.match(r"(.*?): Retry attempt (\d+) for '([^']*)'", r.getMessage())
        for r in records
    )
    return [retry.groups() for retry in found if retry is not None]


@pytest.mark.parametrize("calling", ["async", "sync"])
async def test_a_third_busy_answer_as_the_deadline_comes_is_the_busy_limit(
    calls_service: None,
    calling: str,
    fake_clock: _FakeClock,
    alerts: list[str],
    caplog: pytest.LogCaptureFixture,
):
    """A pool that stays busy until the call's deadline: its third busy
    answer comes as the deadline would end the call too, and still counts.
    The call stops at its busy limit, a warning and no alert, as any call a
    busy pool turned away three times."""
    # The second wait ends a second short of the deadline: the third send
    # goes, and the wait after it would cross the deadline.
    fake_clock.ends_at = {2: service_module.config.rpc_call_deadline_seconds - 1}
    token = uuid4().hex
    async with _client(_caller(calling), request_retry=True) as client:
        with caplog.at_level(logging.WARNING, logger=service_module.logger.name):
            result = await _call(
                client, "answer_after", calling, token, 10**6, "DatabasePoolBusyError"
            )

    assert {
        "came to": _came_to(result),
        "sends": await _sends(token),
        "reports": [
            (r["call"], r["limit"], r["attempts"], r["level"])
            for r in gave_up_reports(caplog.records)
        ],
        "alerts": alerts,
    } == {
        "came to": "raised DatabasePoolBusyError",
        "sends": 3,
        "reports": [("_CallsService.answer_after", "busy limit", "3", "WARNING")],
        "alerts": [],
    }


@pytest.mark.parametrize("calling", ["async", "sync"])
async def test_a_wait_that_ends_past_the_deadline_sends_nothing_more(
    calls_service: None,
    calling: str,
    fake_clock: _FakeClock,
    alerts: list[str],
    caplog: pytest.LogCaptureFixture,
):
    """A wait before a retry can end later than it asked, as a process
    paused while it waited wakes late. One that ends past the call's
    deadline sends nothing more: the call raises the error its last attempt
    ended in, and is reported, and alerted, as given up at its deadline."""
    fake_clock.ends_at = {2: service_module.config.rpc_call_deadline_seconds + 1}
    token = uuid4().hex
    async with _client(_caller(calling), request_retry=True) as client:
        with caplog.at_level(logging.ERROR, logger=service_module.logger.name):
            result = await _call(
                client, "answer_after", calling, token, 10**6, "RedisError"
            )

    assert {
        "came to": _came_to(result),
        "sends": await _sends(token),
        "reports": [
            (r["call"], r["limit"], r["attempts"], r["level"])
            for r in gave_up_reports(caplog.records)
        ],
        "alerts": [alert.splitlines()[0] for alert in alerts],
    } == {
        "came to": "raised RedisError",
        "sends": 2,
        "reports": [("_CallsService.answer_after", "deadline", "2", "ERROR")],
        "alerts": ["🚨 CRITICAL: Service call gave up: _CallsService.answer_after"],
    }


@pytest.mark.parametrize("ending", ["bad_answer", "cancelled", "failed"])
async def test_an_attempt_that_got_no_error_answer_is_counted_by_how_it_ended(
    calls_service: None, ending: str
):
    """An attempt can also end with a 200 the client can't read, cancelled
    by its caller, or failed before anything was sent: each is counted so,
    and none is sent again."""
    token = uuid4().hex
    method = {"bad_answer": "unreadable", "cancelled": "hold_first"}.get(
        ending, "answer_after"
    )
    counted = attempts("_CallsService", method)

    async with _client(_CallsServiceClient, request_retry=True) as client:
        if ending == "bad_answer":
            await _sent(client.unreadable(token))
        elif ending == "cancelled":
            held = asyncio.create_task(client.hold_first(token))

            async def arrived() -> bool:
                return await _sends(token) == 1

            await until(arrived, "the held call at the service")
            held.cancel()
            await asyncio.gather(held, return_exceptions=True)
            await _raw("let_go", token=token)
        else:
            # Its arguments can't be sent: it fails before it leaves.
            await _sent(client.answer_after(cast(str, object()), 0, "RuntimeError"))

    assert counted_since(counted, attempts("_CallsService", method)) == {
        f"first {ending}": 1
    }
    assert await _sends(token) == (0 if ending == "failed" else 1)


async def test_a_call_to_a_method_the_service_lacks_is_counted_under_unknown(
    calls_service: None, fake_clock: _FakeClock
):
    """A call to a method a later release adds, made to a service on the
    release before (mid-rollout), is sent again until its deadline, waiting
    for the new one. The service counts each send after the first under
    "unknown", so its method label holds its own methods alone."""
    unknown = await _sent_again("unknown")
    counted = attempts("_NextReleaseCallsService", "added_later")
    async with _client(_NextReleaseCallsServiceClient, request_retry=True) as client:
        result = await _sent(client.added_later())

    tally = counted_since(counted, attempts("_NextReleaseCallsService", "added_later"))
    resent = tally.get("retry client_error", 0)
    assert {
        "came to": _came_to(result),
        "client counted": tally,
        "service counted under unknown": await _sent_again("unknown") - unknown,
        "service counted under its name": await _sent_again("added_later"),
    } == {
        "came to": "raised MissingRouteError",
        "client counted": {"first client_error": 1, "retry client_error": resent},
        "service counted under unknown": resent,
        "service counted under its name": 0,
    }
    assert resent >= 10


async def test_a_call_sent_again_is_counted_only_once_its_internal_key_is_checked(
    calls_service: None,
):
    """The service reads a call's attempt only after its internal key: a
    call without the key that names itself sent again is refused, and not
    counted; one with the key is counted."""
    sent_again = await _sent_again("arrivals")
    token = uuid4().hex

    refused = await _raw("arrivals", key=False, attempt=2, token=token)
    counted_without = await _sent_again("arrivals") - sent_again
    answered = await _raw("arrivals", attempt=2, token=token)

    assert {
        "without the key": (refused.status_code, counted_without),
        "with it": (answered.status_code, await _sent_again("arrivals") - sent_again),
    } == {"without the key": (401, 0), "with it": (200, 1)}


async def test_the_loop_lag_is_how_late_the_service_ran_its_timers(
    calls_service: None,
):
    """The service watches how late its event loop runs a timer that is due:
    with its loop held for three seconds, a timer runs over a second late."""

    async def late_by_over_a_second() -> float:
        labels = {"service": "_CallsService"}
        timers = await metric(PORT, "autogpt_event_loop_lag_seconds_count", **labels)
        in_time = await metric(
            PORT, "autogpt_event_loop_lag_seconds_bucket", le="1.0", **labels
        )
        return timers - in_time

    before = await late_by_over_a_second()
    async with _client(_CallsServiceClient) as client:
        assert await client.freeze(3.0) == "thawed"

    async def seen() -> bool:
        return await late_by_over_a_second() > before

    await until(seen, "a timer over a second late")


def test_the_sweep_raises_every_class_a_service_answers_ask_again():
    """A class a service answers "ask again" for, added outside
    ``backend.util.exceptions``, is one the sweep must raise too, and the
    spec's list here must name it: else the sweep would pass without it."""
    asked_again = {cls.__name__ for cls in service_module.ASKED_AGAIN_ERRORS}
    assert asked_again <= _ASKED_AGAIN <= set(_CASES)
