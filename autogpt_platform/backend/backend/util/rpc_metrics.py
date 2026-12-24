"""What the RPC layer counts about its calls, as Prometheus metrics, and which
attempt of a call a server is answering.

- Every client attempt, by method, whether it was the first or a retry, and
  how it ended (`count_attempt`). Each carries its number in
  `CALL_ATTEMPT_HEADER`.
- On the server: the calls sent again (an attempt after the first), the calls
  in flight now and when the server is told to stop (`CallsInFlight`), the
  calls answered busy by the lock that was busy (`count_busy_answer`), and
  how late its event loop runs (`watch_loop_lag`). While it answers a call,
  the attempt the call is (`answering_attempt`): a write keyed by its caller
  reads it to tell its own resend from a second request
  (`backend.data.keyed_writes`).
- The database connection pool's timeouts are counted where the query engine
  answers (`backend.data.db_errors`)."""

import asyncio
import logging
from collections import Counter as Tally
from collections.abc import Awaitable, Callable
from contextvars import ContextVar

import httpx
from prometheus_client import Counter, Gauge, Histogram
from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

CALL_ATTEMPT_HEADER = "X-Call-Attempt"
# The attempt a client call is making now: 1, then 2 and on for its retries.
call_attempt: ContextVar[int] = ContextVar("rpc_call_attempt", default=1)
# The HTTP status of the answer the attempt got; None while it has none.
answer_status: ContextVar[int | None] = ContextVar("rpc_answer_status", default=None)
# On a server, the attempt the call it is answering is, from the call's
# `CALL_ATTEMPT_HEADER`: 1 for a first send, and for a call that names none or
# isn't a call at all, such as a function a process with its own database
# calls in process.
answering_attempt: ContextVar[int] = ContextVar("rpc_answering_attempt", default=1)

# Routes that aren't calls: a health check or a metrics scrape.
_NOT_CALLS = frozenset({"health_check", "health_check_async", "metrics"})
LOOP_LAG_INTERVAL_SECONDS = 1.0

CLIENT_ATTEMPTS = Counter(
    "autogpt_rpc_client_attempts_total",
    "RPC client attempts, by method, first or a retry, and how each ended",
    ["service", "method", "attempt", "outcome"],
)
REPLAYED_CALLS = Counter(
    "autogpt_rpc_replayed_calls_total",
    "RPC calls a server was sent again: an attempt after the first",
    ["service", "method"],
)
BUSY_ANSWERS = Counter(
    "autogpt_rpc_busy_answers_total",
    "RPC calls a server answered busy (503, ask again), by the lock that was busy",
    ["service", "method", "lock"],
)
CALLS_IN_FLIGHT = Gauge(
    "autogpt_rpc_calls_in_flight",
    "RPC calls a server is handling now",
    ["service"],
)
CALLS_IN_FLIGHT_AT_SHUTDOWN = Counter(
    "autogpt_rpc_calls_in_flight_at_shutdown_total",
    "RPC calls a server was still handling when it was told to stop",
    ["service"],
)
LOOP_LAG = Histogram(
    "autogpt_event_loop_lag_seconds",
    "How late a service's event loop ran a timer that was due",
    ["service"],
    buckets=(0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)


# Every way a client attempt can end (`attempt_outcome`).
ATTEMPT_OUTCOMES = (
    "answered",
    "lost",
    "unavailable",
    "server_error",
    "client_error",
    "bad_answer",
    "cancelled",
    "failed",
)


def attempt_outcome(error: BaseException | None, status: int | None) -> str:
    """How a client attempt ended, in a word: "answered"; "lost" when no
    answer came back (a connect or transport error, or a timeout);
    "unavailable" for a 503; "server_error" for the other 5xx and
    "client_error" for a 4xx; "bad_answer" for any other answer the client
    failed on, such as a 200 it couldn't read; "cancelled"; and "failed" for
    an error raised before anything was sent."""
    if error is None:
        return "answered"
    if isinstance(error, asyncio.CancelledError):
        return "cancelled"
    if status is None:
        return "lost" if isinstance(error, httpx.TransportError) else "failed"
    if status == 503:
        return "unavailable"
    if status >= 500:
        return "server_error"
    return "client_error" if status >= 400 else "bad_answer"


def count_attempt(
    service: str, method: str, attempt: int, error: BaseException | None
) -> None:
    CLIENT_ATTEMPTS.labels(
        service,
        method,
        "first" if attempt == 1 else "retry",
        attempt_outcome(error, answer_status.get()),
    ).inc()


def count_busy_answer(service: str, method: str, lock: str) -> None:
    """Count a call answered busy because a lock it needed was held, by that
    lock: for locks a service holds across its calls, such as an
    organization's. Each `ScopeLocksBusyError` a server answers is counted
    here (`AppService._handle_internal_http_error`)."""
    BUSY_ANSWERS.labels(service, method, lock).inc()


class CallsInFlight:
    """ASGI middleware counting a server's calls: those sent again
    (`CALL_ATTEMPT_HEADER` past 1), and those in flight, kept by method in
    *in_flight* for the count made when the server is told to stop
    (`report_calls_in_flight_at_shutdown`). Each call is answered with its
    attempt in `answering_attempt`."""

    def __init__(
        self,
        app: ASGIApp,
        service: str,
        in_flight: Tally[str],
        methods: frozenset[str],
    ) -> None:
        self.app = app
        self.service = service
        self.in_flight = in_flight
        # The service's methods: a call to any other path is counted under
        # "unknown", so the method label holds the service's methods alone.
        self.methods = methods

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        method = scope["path"].lstrip("/") if scope["type"] == "http" else ""
        if not method or method in _NOT_CALLS:
            await self.app(scope, receive, send)
            return
        if method not in self.methods:
            method = "unknown"
        attempt = _attempt_of(scope)
        if attempt > 1:
            REPLAYED_CALLS.labels(self.service, method).inc()
        self.in_flight[method] += 1
        CALLS_IN_FLIGHT.labels(self.service).inc()
        answering = answering_attempt.set(attempt)
        try:
            await self.app(scope, receive, send)
        finally:
            answering_attempt.reset(answering)
            self.in_flight[method] -= 1
            if not self.in_flight[method]:
                del self.in_flight[method]
            CALLS_IN_FLIGHT.labels(self.service).dec()


def _attempt_of(scope: Scope) -> int:
    header = CALL_ATTEMPT_HEADER.lower().encode()
    for name, value in scope.get("headers") or ():
        if name == header:
            try:
                return int(value)
            except ValueError:
                return 1
    return 1


def report_calls_in_flight_at_shutdown(service: str, in_flight: Tally[str]) -> None:
    """Count and log the calls *service* is still handling as it is told to
    stop: each loses its answer if the process ends before it does. It runs
    on the thread the signal reaches, while the event loop's thread may be
    ending a call, so it reads *in_flight* once, in a single copy, and filters
    the copy."""
    calls = Tally({method: n for method, n in dict(in_flight).items() if n > 0})
    total = calls.total()
    if total:
        CALLS_IN_FLIGHT_AT_SHUTDOWN.labels(service).inc(total)
    logger.info(
        f"[{service}] Told to stop with {total} call(s) in flight"
        + (f": {dict(sorted(calls.items()))}" if total else "")
    )


async def watch_loop_lag(
    service: str,
    interval: float = LOOP_LAG_INTERVAL_SECONDS,
    *,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Observe, once every *interval*, how late the loop ran a timer due
    then: a loop held up by a blocking call runs every timer late by as long.
    Runs until cancelled."""
    now = clock or asyncio.get_running_loop().time
    while True:
        due = now() + interval
        await sleep(interval)
        LOOP_LAG.labels(service).observe(max(now() - due, 0.0))
