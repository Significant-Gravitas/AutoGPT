"""How many database round trips the hot reads of a personal account make, end
to end through the real app (``conftest.py``), and how a request waits for a
request-transaction slot.

Each round trip costs the REST process about a millisecond of CPU. A count
doesn't flake on a slow runner the way a time does, so these reads' counts are
pinned: a change that adds a round trip to one of them fails here, and so does
one that removes some until it lowers the count.

A round trip here is one call from the Prisma client to its query engine: a
read with nested relations is one, though the engine may run a statement for
each level. The token is stubbed, so the counts leave out the session check,
one round trip that every signed-in request makes.
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.features.blocks import routes as block_routes
from backend.api.request_path.conftest import Accounts
from backend.api.utils.exceptions import REQUEST_SLOT_RETRY_AFTER_SECONDS
from backend.blocks.basic import StoreValueBlock
from backend.data import request_slots, tenancy
from backend.data.db import prisma
from backend.data.round_trip_count import RoundTrips

pytestmark = pytest.mark.asyncio(loop_scope="session")

CountRoundTrips = Callable[[], AbstractContextManager[RoundTrips]]


class Budget(BaseModel):
    """The round trips one read makes, and how many of them are transactions
    and advisory-lock statements."""

    path: str
    scoped: bool
    round_trips: int
    transactions: int
    lock_statements: int


BUDGETS = [
    # The entry, checked, then read in full; no lock, not even the workflow's
    # (`backend.data.tenancy.view_takes_workflow_locks`). Its latest runs are a
    # read of their own: an include can't leave out their stored inputs.
    Budget(
        path="/api/library/agents/{library_agent_id}",
        scoped=True,
        round_trips=6,
        transactions=0,
        lock_statements=0,
    ),
    # The caller's teams; their org membership comes from the request's
    # verified context.
    Budget(
        path="/api/library/agents",
        scoped=True,
        round_trips=6,
        transactions=0,
        lock_statements=0,
    ),
    Budget(
        path="/api/library/agents/favorites",
        scoped=True,
        round_trips=5,
        transactions=0,
        lock_statements=0,
    ),
    # The caller's teams and the graph, read once.
    Budget(
        path="/api/graphs/{graph_id}",
        scoped=True,
        round_trips=3,
        transactions=0,
        lock_statements=0,
    ),
    Budget(
        path="/api/executions",
        scoped=True,
        round_trips=3,
        transactions=0,
        lock_statements=0,
    ),
    # The org, its default team and that team's members, in one read.
    Budget(
        path="/api/orgs/default",
        scoped=False,
        round_trips=1,
        transactions=0,
        lock_statements=0,
    ),
]


@pytest.mark.parametrize("budget", BUDGETS, ids=lambda budget: budget.path)
async def test_a_personal_read_makes_its_round_trips(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    budget: Budget,
):
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    path = budget.path.format(**workflow.model_dump())
    headers = me.headers() if budget.scoped else me.signed_in()
    # The first request fills the per-process caches every later one reads.
    warm = await api.get(path, headers=headers)
    assert warm.status_code == 200, warm.text

    with round_trips() as counted:
        response = await api.get(path, headers=headers)

    assert response.status_code == 200, response.text
    # Pinned, not capped: a counter that stopped counting would read 0.
    made = f"{path} made {counted.total} round trips:\n{counted}"
    assert counted.total == budget.round_trips, made
    assert counted.transactions == budget.transactions, made
    assert counted.lock_statements == budget.lock_statements, made


class TeamBudget(Budget):
    workflow_lock_statements: int


# A team org's member takes the live-tenancy locks, in one statement, and reads
# the membership once under them, in a transaction that ends before the
# handler runs: these are reads. A view of a workflow takes the workflow's lock
# too, in a transaction of its own after that one, never inside it.
TEAM_BUDGETS = [
    # The handler's own barrier answers from the check.
    TeamBudget(
        path="/api/library/agents/{library_agent_id}",
        scoped=True,
        round_trips=13,
        transactions=2,
        lock_statements=2,
        workflow_lock_statements=1,
    ),
    TeamBudget(
        path="/api/library/agents",
        scoped=True,
        round_trips=11,
        transactions=1,
        lock_statements=1,
        workflow_lock_statements=0,
    ),
    # The graph read, then read again under the workflow's lock with the same
    # read of the caller's teams.
    TeamBudget(
        path="/api/graphs/{graph_id}",
        scoped=True,
        round_trips=14,
        transactions=2,
        lock_statements=2,
        workflow_lock_statements=1,
    ),
]


@pytest.mark.parametrize("budget", TEAM_BUDGETS, ids=lambda budget: budget.path)
async def test_a_team_org_members_read_makes_its_round_trips(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
    budget: TeamBudget,
):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, me = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)
    workflow = await accounts.workflow(me, org_id, team_id)
    path = budget.path.format(**workflow.model_dump())
    headers = me.headers(org_id=org_id, team_id=team_id)
    warm = await api.get(path, headers=headers)
    assert warm.status_code == 200, warm.text

    with round_trips() as counted:
        response = await api.get(path, headers=headers)

    assert response.status_code == 200, response.text
    made = f"{path} made {counted.total} round trips:\n{counted}"
    assert counted.total == budget.round_trips, made
    assert counted.transactions == budget.transactions, made
    assert counted.most_open_transactions == 1, made
    assert counted.lock_statements == budget.lock_statements, made
    # The scope's locks: one statement.
    assert counted.lock_statements_on("tenancy") == 1, made
    assert (
        counted.lock_statements_on("agent-graph") == budget.workflow_lock_statements
    ), made


async def test_a_listing_over_several_teams_reads_no_more_to_say_what_may_be_deleted(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
):
    """At the organization's home the library lists every team the caller is
    in: their role in each comes from the read of their teams that picks the
    page's entries, so entries in more teams cost no more round trips."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, me = await accounts.personal(), await accounts.personal()
    org_id, default_team = await accounts.team_org(owner)
    await accounts.join(me, org_id, default_team)
    runs_it, joined = [await accounts.team(org_id, me) for _ in range(2)]
    await prisma.teammember.update_many(
        where={"teamId": runs_it, "userId": me.user_id}, data={"isAdmin": True}
    )
    headers = {**me.signed_in(), "X-Org-Id": org_id}

    async def listed() -> tuple[dict[str, bool], RoundTrips]:
        with round_trips() as counted:
            response = await api.get("/api/library/agents", headers=headers)
        assert response.status_code == 200, response.text
        agents = response.json()["agents"]
        return {agent["id"]: agent["can_delete"] for agent in agents}, counted

    first = await accounts.workflow(me, org_id, runs_it)
    await listed()
    may_delete, one_team = await listed()
    assert may_delete == {first.library_agent_id: True}

    second = await accounts.workflow(me, org_id, joined)
    may_delete, two_teams = await listed()

    assert may_delete == {
        first.library_agent_id: True,
        second.library_agent_id: False,
    }
    assert two_teams.total == one_team.total, f"{one_team}\n\n{two_teams}"
    assert "findManyOrgMember" not in two_teams.calls


async def _team_org_members_headers(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> dict[str, str]:
    """A team-org member's request headers: their requests take the
    live-tenancy locks, so each takes a request slot
    (`backend.data.lock_policy`)."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, me = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)
    return me.headers(org_id=org_id, team_id=team_id)


async def test_a_request_refused_a_slot_answers_503_and_the_next_one_is_served(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
):
    """Every slot is held past the wait's bound: the request is refused with
    503 and ``Retry-After``, not queued for as long as the slots are held, and
    once they are free the same request is served. A team-org member's, so
    the request takes a slot."""
    headers = await _team_org_members_headers(accounts, monkeypatch)
    monkeypatch.setattr(request_slots, "LIVE_REQUEST_SLOT_WAIT_SECONDS", 0.2)
    slots = request_slots.loop_request_slots()
    held = 0
    try:
        for _ in range(request_slots.LIVE_REQUEST_TRANSACTION_LIMIT):
            await slots.acquire()
            held += 1
        refused = await asyncio.wait_for(
            api.get("/api/library/agents", headers=headers), timeout=30
        )
    finally:
        for _ in range(held):
            slots.release()

    assert refused.status_code == 503, refused.text
    assert refused.headers["Retry-After"] == str(REQUEST_SLOT_RETRY_AFTER_SECONDS)
    served = await api.get("/api/library/agents", headers=headers)
    assert served.status_code == 200, served.text


async def test_a_block_that_has_run_waits_for_its_access_check_instead_of_a_503(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
):
    """While the block runs, every slot is taken and stays taken past the
    wait's bound. The block has run and been charged by then, so the access
    check before its output is returned waits for a slot, and the caller gets
    the output rather than a 503 asking them to run it again. A team-org
    member's, so its checks take a slot."""
    headers = await _team_org_members_headers(accounts, monkeypatch)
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
            api.post(
                f"/api/blocks/{StoreValueBlock().id}/execute",
                headers=headers,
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
