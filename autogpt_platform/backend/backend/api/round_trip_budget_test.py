"""How many database round trips the hot reads of a personal account make, end
to end through the real app: the request context, the organizations rollout
check, the live-tenancy barrier and the handler, against Postgres.

Each round trip costs the REST process about a millisecond of CPU. A count
doesn't flake on a slow runner the way a time does, so these reads' counts are
pinned: a change that adds a round trip to one of them fails here, and so does
one that removes some until it lowers the count.

The token is stubbed, so the counts leave out the session check, one round
trip that every signed-in request makes. The scheduler's answer is stubbed: it
is an RPC, not a round trip.

Lives outside ``orgs/``, whose conftest stubs the ``server`` fixture: these
tests need only Postgres and Redis, so they connect Prisma themselves.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.dependencies import get_unbanned_jwt_payload
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.features.blocks import routes as block_routes
from backend.api.features.library import _schedule_info
from backend.api.org_rollout import install_org_rollout_boundary
from backend.api.rest_api import app
from backend.api.utils.exceptions import REQUEST_SLOT_RETRY_AFTER_SECONDS
from backend.blocks.basic import StoreValueBlock
from backend.data import graph as graph_db
from backend.data import request_slots, tenancy
from backend.data.db import prisma
from backend.data.org_migration import create_personal_org
from backend.data.round_trip_count import RoundTrips
from backend.util.settings import LiveLeaseMode

pytestmark = pytest.mark.asyncio(loop_scope="session")

CountRoundTrips = Callable[[], AbstractContextManager[RoundTrips]]


class Personal(BaseModel):
    """An account with organizations off, one workflow in its library."""

    user_id: str
    org_id: str
    team_id: str
    graph_id: str
    library_agent_id: str

    def web_headers(self) -> dict[str, str]:
        """What the web app sends with each scoped call."""
        return {"X-Org-Id": self.org_id, "X-Team-Id": self.team_id}


class Budget(BaseModel):
    """The round trips one read makes, and how many of them are transactions
    and advisory-lock statements."""

    path: str
    scoped: bool
    round_trips: int
    transactions: int
    lock_statements: int


BUDGETS = [
    Budget(
        path="/api/library/agents/{library_agent_id}",
        scoped=True,
        round_trips=19,
        transactions=1,
        lock_statements=4,
    ),
    Budget(
        path="/api/library/agents",
        scoped=True,
        round_trips=17,
        transactions=1,
        lock_statements=3,
    ),
    Budget(
        path="/api/library/agents/favorites",
        scoped=True,
        round_trips=15,
        transactions=1,
        lock_statements=3,
    ),
    Budget(
        path="/api/graphs/{graph_id}",
        scoped=True,
        round_trips=18,
        transactions=1,
        lock_statements=4,
    ),
    Budget(
        path="/api/executions",
        scoped=True,
        round_trips=13,
        transactions=1,
        lock_statements=3,
    ),
    Budget(
        path="/api/orgs/default",
        scoped=False,
        round_trips=3,
        transactions=0,
        lock_statements=0,
    ),
]


@pytest.fixture(autouse=True)
def deployed_settings(monkeypatch: pytest.MonkeyPatch, set_live_leases, mocker):
    """Organizations off for the account, and ``LIVE_LEASES`` at its default."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    set_live_leases(LiveLeaseMode.OFF)
    scheduler = MagicMock()
    scheduler.get_graph_execution_schedules = AsyncMock(return_value=[])
    mocker.patch.object(_schedule_info, "get_scheduler_client", return_value=scheduler)


@pytest_asyncio.fixture(loop_scope="session")
async def personal() -> AsyncIterator[Personal]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    user_id = f"round-trips-{uuid.uuid4().hex[:8]}"
    org_ids: list[str] = []
    try:
        await prisma.user.create(
            data={"id": user_id, "email": f"{user_id}@example.com"}
        )
        org = await create_personal_org(user_id, user_id, user_id)
        org_ids.append(org.id)
        team = await prisma.team.find_first_or_raise(
            where={"orgId": org.id, "isDefault": True}
        )
        graph = await graph_db.create_graph(
            graph_db.make_graph_model(
                graph_db.Graph(name="Budgeted", description=""), user_id
            ),
            user_id,
            organization_id=org.id,
            team_id=team.id,
        )
        library_agent = await prisma.libraryagent.create(
            data={
                "userId": user_id,
                "agentGraphId": graph.id,
                "agentGraphVersion": graph.version,
                "organizationId": org.id,
                "teamId": team.id,
                "isFavorite": True,
            }
        )
        yield Personal(
            user_id=user_id,
            org_id=org.id,
            team_id=team.id,
            graph_id=graph.id,
            library_agent_id=library_agent.id,
        )
    finally:
        try:
            if prisma.is_connected():
                await prisma.libraryagent.delete_many(where={"userId": user_id})
                await prisma.user.delete_many(where={"id": user_id})
                await prisma.organization.delete_many(where={"id": {"in": org_ids}})
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest_asyncio.fixture(loop_scope="session")
async def client(personal: Personal) -> AsyncIterator[httpx.AsyncClient]:
    # Restored, not cleared: a session's SpinTestServer keeps its own
    # get_user_id override on this app.
    previous = dict(app.dependency_overrides)
    # The rollout check is itself an override, which another test may have
    # cleared from this app.
    install_org_rollout_boundary(app)
    app.dependency_overrides[get_unbanned_jwt_payload] = lambda: {
        "sub": personal.user_id,
        "role": "authenticated",
        "email": f"{personal.user_id}@example.com",
    }
    app.dependency_overrides[get_user_id] = lambda: personal.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: personal.user_id
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


@pytest.mark.parametrize("budget", BUDGETS, ids=lambda budget: budget.path)
async def test_a_personal_read_makes_its_round_trips(
    client: httpx.AsyncClient,
    personal: Personal,
    round_trips: CountRoundTrips,
    budget: Budget,
):
    path = budget.path.format(**personal.model_dump())
    headers = personal.web_headers() if budget.scoped else {}
    # The first request fills the per-process caches every later one reads.
    warm = await client.get(path, headers=headers)
    assert warm.status_code == 200, warm.text

    with round_trips() as counted:
        response = await client.get(path, headers=headers)

    assert response.status_code == 200, response.text
    # Pinned, not capped: a counter that stopped counting would read 0.
    made = f"{path} made {counted.total} round trips:\n{counted}"
    assert counted.total == budget.round_trips, made
    assert counted.transactions == budget.transactions, made
    assert counted.lock_statements == budget.lock_statements, made


async def test_a_request_refused_a_slot_answers_503_and_the_next_one_is_served(
    client: httpx.AsyncClient,
    personal: Personal,
    monkeypatch: pytest.MonkeyPatch,
):
    """Every slot is held past the wait's bound: the request is refused with
    503 and ``Retry-After``, not queued for as long as the slots are held, and
    once they are free the same request is served."""
    monkeypatch.setattr(request_slots, "LIVE_REQUEST_SLOT_WAIT_SECONDS", 0.2)
    slots = request_slots.loop_request_slots()
    held = 0
    try:
        for _ in range(request_slots.LIVE_REQUEST_TRANSACTION_LIMIT):
            await slots.acquire()
            held += 1
        refused = await asyncio.wait_for(
            client.get("/api/library/agents", headers=personal.web_headers()),
            timeout=30,
        )
    finally:
        for _ in range(held):
            slots.release()

    assert refused.status_code == 503, refused.text
    assert refused.headers["Retry-After"] == str(REQUEST_SLOT_RETRY_AFTER_SECONDS)
    served = await client.get("/api/library/agents", headers=personal.web_headers())
    assert served.status_code == 200, served.text


async def test_a_block_that_has_run_waits_for_its_access_check_instead_of_a_503(
    client: httpx.AsyncClient,
    personal: Personal,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
):
    """While the block runs, every slot is taken and stays taken past the
    wait's bound. The block has run and been charged by then, so the access
    check before its output is returned waits for a slot, and the caller gets
    the output rather than a 503 asking them to run it again."""
    monkeypatch.setattr(request_slots, "LIVE_REQUEST_SLOT_WAIT_SECONDS", 0.05)
    # No run parent here; the block's own run is stubbed below.
    mocker.patch.object(
        block_routes,
        "claim_direct_block_execution_slot",
        lambda _user_id: nullcontext(),
    )
    mocker.patch.object(
        block_routes.execution_utils,
        "charge_for_direct_block_execution",
        AsyncMock(),
    )
    slots = request_slots.loop_request_slots()
    held = 0
    check_waiting = asyncio.Event()
    take_slot = tenancy.request_slot

    @asynccontextmanager
    async def noticed_slot(*, bounded_wait: bool = False) -> AsyncIterator[None]:
        if held:
            check_waiting.set()
        async with take_slot(bounded_wait=bounded_wait):
            yield

    monkeypatch.setattr(tenancy, "request_slot", noticed_slot)

    async def give_them_back_after_the_bound() -> None:
        nonlocal held
        await check_waiting.wait()
        # Six times the bound: a bounded wait would have been refused by now.
        await asyncio.sleep(request_slots.LIVE_REQUEST_SLOT_WAIT_SECONDS * 6)
        while held:
            slots.release()
            held -= 1

    releasing: list[asyncio.Task] = []

    async def run_while_every_slot_is_taken(*_args, **_kwargs) -> bytes:
        nonlocal held
        for _ in range(request_slots.LIVE_REQUEST_TRANSACTION_LIMIT):
            await slots.acquire()
            held += 1
        releasing.append(asyncio.create_task(give_them_back_after_the_bound()))
        return b'{"output": ["ran"]}'

    mocker.patch.object(
        block_routes, "run_block_in_child", run_while_every_slot_is_taken
    )

    try:
        response = await asyncio.wait_for(
            client.post(
                f"/api/blocks/{StoreValueBlock().id}/execute",
                headers=personal.web_headers(),
                json={},
            ),
            timeout=30,
        )
    finally:
        for task in releasing:
            task.cancel()
        await asyncio.gather(*releasing, return_exceptions=True)
        while held:
            slots.release()
            held -= 1

    assert response.status_code == 200, response.text
    assert response.json() == {"output": ["ran"]}
    # The check after the run asked for a slot while every one was taken.
    assert check_waiting.is_set()
