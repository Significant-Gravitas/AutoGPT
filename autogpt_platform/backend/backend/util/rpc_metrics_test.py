"""Counting the calls a server still has as it is told to stop, while its
event loop's thread ends one of them (`report_calls_in_flight_at_shutdown`).
And what organizations add to a server's calls: the attempt each call is
answered as, which a keyed write reads, checked only after the internal key,
and the busy answers counted by the lock that was busy."""

from collections import Counter
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

import httpx
import pytest
from prometheus_client import REGISTRY

from backend.util.exceptions import ScopeLocksBusyError
from backend.util.rpc_metrics import (
    CALL_ATTEMPT_HEADER,
    answering_attempt,
    report_calls_in_flight_at_shutdown,
)
from backend.util.service import AppService, expose
from backend.util.service_auth import internal_auth_headers


class _OneEndsMidRead(Counter):
    """Calls in flight, one of which ends while they are read item by item:
    the bad order between the signal's thread, counting, and the event
    loop's thread, ending a call, forced at the read."""

    def items(self) -> Iterator[tuple[str, int]]:
        ended = False
        for pair in super().items():
            yield pair
            if not ended:
                ended = True
                del self["quick"]


def test_calls_ending_as_the_stop_counts_them_are_counted_without_error():
    """The count reads the calls in flight once, in a single copy, so a call
    that ends meanwhile neither breaks the count nor stops the shutdown: both
    calls the stop found are counted."""
    labels = {"service": "_StoppedMidCall"}
    name = "autogpt_rpc_calls_in_flight_at_shutdown_total"
    before = REGISTRY.get_sample_value(name, labels) or 0.0

    report_calls_in_flight_at_shutdown(
        "_StoppedMidCall", _OneEndsMidRead({"long": 1, "quick": 1})
    )

    assert (REGISTRY.get_sample_value(name, labels) or 0.0) - before == 2


class _MeteredService(AppService):
    """Never started: its app is called in-process."""

    @classmethod
    def get_port(cls) -> int:
        return 18995

    @expose
    def ping(self) -> int:
        return 1

    @expose
    def busy(self) -> int:
        error = ScopeLocksBusyError("A lock this call needs stayed held for 10s")
        error.lock = "org"
        raise error

    @expose
    async def attempt(self) -> int:
        return answering_attempt.get()


def _sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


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
async def test_a_call_without_the_internal_key_is_refused_before_its_attempt_counts():
    """The internal key is checked before anything reads a call's attempt:
    a call without it that names a resend is refused, and nothing counts it
    as one. A keyed write trusts the attempt it is answered as only because
    of this order (`backend.util.service.AppService.build_fastapi_app`)."""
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
