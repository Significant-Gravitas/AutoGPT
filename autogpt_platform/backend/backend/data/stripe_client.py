"""One door for every Stripe SDK call.

The SDK's native ``*_async`` methods are used directly (no thread pool), a
timeout well under the SDK's 80s default is applied, and every call is
counted by resource, method and outcome. Nothing about Stripe semantics is
changed: the original exception is always re-raised unchanged, so callers
that branch on ``stripe.InvalidRequestError`` etc. keep working.

Retries are deliberately left to the SDK (``stripe.max_network_retries``),
which only retries with idempotency keys. Wrapping this in our own retry
decorator would re-issue non-idempotent writes such as PaymentIntent.create.

On timeout the coroutine is cancelled on our side and a
``stripe.APIConnectionError`` is raised, the same type the SDK uses for its own
network timeouts, so existing ``except stripe.StripeError`` handling keeps
working. For a write that Stripe may
already have applied (a charge, a refund) that leaves the caller unsure, which
is inherent to any client-side timeout on a non-idempotent call; the outcome is
recorded as ``timeout`` and logged at error level so it is never silent.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import ParamSpec, TypeVar

import stripe

from backend.data.stripe_object import stripe_dict as stripe_dict
from backend.monitoring.instrumentation import record_stripe_request

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")
StripeResource = TypeVar("StripeResource", bound=stripe.StripeObject)

# Stripe's own p99 is low single-digit seconds; 80s (the SDK default) only
# ever means a stalled socket, and holding a request that long serves nobody.
DEFAULT_TIMEOUT_SECONDS = 30.0

# Stripe turned the request away without carrying it out: the parameters are
# wrong, the key isn't valid or allowed, or there were too many requests
# (docs.stripe.com/error-low-level, "Content errors"). Any other error leaves
# open what Stripe did: a lost connection, a 5xx, a 409 for a request still
# being worked on, a key used before. True of one request only: the SDK's own
# retries hide what became of the tries before.
REFUSED_UNDONE = (
    stripe.RateLimitError,
    stripe.InvalidRequestError,
    stripe.AuthenticationError,
    stripe.PermissionError,
)


class StripeNotAsked(stripe.APIConnectionError):
    """Too little time was left, so the request was never sent."""


class CallDeadline:
    """Until when Stripe calls may take, by *clock*. One isn't made with less
    than *least* seconds left: a write sent off with no time for its answer may
    be applied unseen."""

    def __init__(
        self,
        ends_at: float,
        least: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ends_at = ends_at
        self._least = least
        self._clock = clock

    def time_for(self, call: str, wanted: float) -> float:
        """How long *call* may take, *wanted* at most."""
        time_left = self._ends_at - self._clock()
        if time_left < self._least:
            raise StripeNotAsked(
                f"No time was left to call Stripe {call}.", should_retry=False
            )
        return min(wanted, time_left)


_deadline: ContextVar[CallDeadline | None] = ContextVar("_deadline", default=None)


@contextmanager
def stripe_calls_end_by(deadline: CallDeadline) -> Iterator[None]:
    """Hold each Stripe call made inside to *deadline*."""
    token = _deadline.set(deadline)
    try:
        yield
    finally:
        _deadline.reset(token)


def time_for_a_call(call: str, wanted: float) -> float:
    """How long a Stripe call made now may take, *wanted* at most, or
    `StripeNotAsked` when `stripe_calls_end_by` leaves it too little."""
    deadline = _deadline.get()
    return wanted if deadline is None else deadline.time_for(call, wanted)


TEST_KEY_PREFIXES = ("sk_test_", "rk_test_")


def api_base_override(api_base: str, api_key: str) -> str | None:
    """Where to send the SDK's requests instead of Stripe, if anywhere.

    ``STRIPE_API_BASE`` is for test stacks that run a fake Stripe, so it is
    applied only beside a test key or no key at all. Any other key, a live
    one or one this can't recognise, keeps the SDK on Stripe: a live key and
    real charges never go anywhere else. The refusal is logged rather than
    raised, so a stray setting can't keep a service from starting.
    """
    if not api_base:
        return None
    key = api_key.strip()
    if key and not key.startswith(TEST_KEY_PREFIXES):
        logger.error(
            "STRIPE_API_BASE is ignored: it is applied only with a Stripe test"
            " key (sk_test_ or rk_test_), and requests with any other key only"
            " go to Stripe"
        )
        return None
    return api_base


async def stripe_call(
    fn: Callable[P, Awaitable[T]], /, *args: P.args, **kwargs: P.kwargs
) -> T:
    """Await ``fn(*args, **kwargs)`` with the default timeout, recording the outcome.

    ``fn`` must be one of the SDK's ``*_async`` methods, e.g.
    ``stripe.Subscription.list_async``. The original exception is re-raised.
    """
    return await _call(DEFAULT_TIMEOUT_SECONDS, fn, *args, **kwargs)


async def stripe_call_timeout(
    timeout_seconds: float,
    fn: Callable[P, Awaitable[T]],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> T:
    """As :func:`stripe_call`, with an explicit timeout. Rarely needed."""
    return await _call(timeout_seconds, fn, *args, **kwargs)


async def stripe_list_items(
    page: stripe.ListObject[StripeResource],
    timeout_seconds: float | None = None,
) -> AsyncIterator[StripeResource]:
    """Keep subsequent SDK list requests inside the same timeout/metrics
    boundary. Pass the first page's ``timeout_seconds`` when it wasn't the
    default."""
    while True:
        for item in page.data:
            yield item
        if not page.has_more:
            return
        if not page.data:
            raise ValueError("Stripe returned an empty page with more results")
        page = await _call(
            DEFAULT_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds,
            page.next_page_async,
        )


async def _call(
    timeout_seconds: float,
    fn: Callable[P, Awaitable[T]],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> T:
    resource, method = _labels(fn)
    timeout_seconds = time_for_a_call(f"{resource}.{method}", timeout_seconds)
    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(fn(*args, **kwargs), timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        record_stripe_request(
            resource, method, "timeout", time.perf_counter() - started
        )
        logger.error(
            f"Stripe {resource}.{method} exceeded {timeout_seconds}s and was cancelled"
        )
        raise stripe.APIConnectionError(
            f"Stripe {resource}.{method} exceeded {timeout_seconds}s and was cancelled.",
            should_retry=False,
        ) from exc
    except Exception as exc:
        record_stripe_request(
            resource, method, _outcome(exc), time.perf_counter() - started
        )
        raise
    record_stripe_request(resource, method, "ok", time.perf_counter() - started)
    return result


def _labels(fn: Callable[..., object]) -> tuple[str, str]:
    """``stripe.Subscription.list_async`` -> ("Subscription", "list")."""
    # Test doubles (AsyncMock) refuse to synthesise dunder attributes, so a
    # default is needed here; this is a label lookup, not type dispatch.
    qual = getattr(fn, "__qualname__", "") or ""
    resource, _, method = qual.rpartition(".")
    resource = resource.rsplit(".", 1)[-1] or "unknown"
    return resource, method.removesuffix("_async") or "unknown"


def _outcome(exc: BaseException) -> str:
    if isinstance(exc, stripe.RateLimitError):
        return "rate_limited"
    if isinstance(exc, stripe.APIConnectionError):
        return "connection_error"
    return "api_error"
