"""Test support only, imported by the database tests of checked writes and by
nothing else: a service's own app, served as another process would serve it,
behind the retrying client its callers use (`served`, `database_manager`), and
a transaction a write makes outlive its bound (`open_transaction`,
`until_it_has_ended`)."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any, TypeVar, cast

import httpx
import pytest
from prometheus_client import REGISTRY

from backend.data import tenancy
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.scoped_writes_test import AnotherProcess
from backend.util import service as service_module
from backend.util.service import AppServiceClient, get_service_client
from backend.util.service_auth import internal_auth_headers

# A checked write's transaction bound, shortened so a write can outlive it
# here. What runs before the write in it, the scope's lock and a membership
# read, takes a small fraction of it even on a slow runner.
SHORT_BOUND = timedelta(seconds=5)
# How long the engine may take to end a transaction once it is past its
# bound, before a test gives up: twelve times the bound.
ENDS_WITHIN = SHORT_BOUND * 12

ClientT = TypeVar("ClientT", bound=AppServiceClient)


@asynccontextmanager
async def served(
    monkeypatch: pytest.MonkeyPatch,
    client_type: type[ClientT],
    transport: AnotherProcess,
) -> AsyncIterator[ClientT]:
    """*client_type*'s retrying client, three quick attempts, answered through
    *transport*, which serves its service's own app as another process
    would."""
    monkeypatch.setattr(service_module, "instrument_fastapi", lambda *_a, **_k: None)
    monkeypatch.setattr(service_module, "api_comm_retry", 3)
    monkeypatch.setattr(service_module, "api_comm_max_wait", 0)
    client = get_service_client(client_type, request_retry=True)
    inner = cast(Any, client)
    inner._async_clients[asyncio.get_running_loop()] = httpx.AsyncClient(
        transport=transport, base_url=inner.base_url, headers=internal_auth_headers()
    )
    try:
        yield client
    finally:
        await inner.aclose()


@asynccontextmanager
async def database_manager(
    monkeypatch: pytest.MonkeyPatch, transport: AnotherProcess | None = None
) -> AsyncIterator[tuple[DatabaseManagerAsyncClient, AnotherProcess]]:
    """The executor's retrying client, answered by the database manager's own
    app as another process would serve it, or through *transport*, which
    serves that app; and the transport, which keeps each answer's status."""
    transport = transport or AnotherProcess(DatabaseManager().build_fastapi_app())
    async with served(monkeypatch, DatabaseManagerAsyncClient, transport) as client:
        yield client, transport


async def open_transaction() -> dict[str, Any]:
    """The backend that runs the transaction open on this task, the checked
    write's or one a barrier inside it opened, and when that transaction
    started: read on the transaction itself."""
    active = tenancy._active_live_request_transaction.get()
    assert active is not None, "no transaction is open on this task"
    (started,) = await active.tx.query_raw(
        "SELECT pid, xact_start::text AS started FROM pg_stat_activity "
        "WHERE pid = pg_backend_pid()"
    )
    return started


async def until_it_has_ended(started: dict[str, Any]) -> None:
    """Return once the transaction *started* names has ended: its backend runs
    no transaction, or another one. The engine ends it once it is past its
    bound; one that outlasts ``ENDS_WITHIN`` fails the test."""
    try:
        async with asyncio.timeout(ENDS_WITHIN.total_seconds()):
            while True:
                now = await prisma.query_raw(
                    "SELECT xact_start::text AS started FROM pg_stat_activity "
                    "WHERE pid = $1",
                    started["pid"],
                )
                if not now or now[0]["started"] != started["started"]:
                    return
                await asyncio.sleep(0.1)
    except TimeoutError:
        raise AssertionError(
            "The transaction was still open after ENDS_WITHIN "
            f"({ENDS_WITHIN.total_seconds():g}s): the engine never ended it"
        ) from None


def calls(method: str, outcome: str) -> float:
    """How many of *method*'s checked calls have ended with *outcome*
    (`backend.data.scoped_writes.SCOPED_WRITE_CALLS`)."""
    return (
        REGISTRY.get_sample_value(
            "autogpt_scoped_write_calls_total",
            {"method": method, "outcome": outcome},
        )
        or 0.0
    )
