"""How many database round trips the hot reads of a personal account make, end
to end through the real app (``conftest.py``).

Each round trip costs the REST process about a millisecond of CPU, and these
reads made 3-6 times the round trips on the organizations branch that they make
on ``dev``. A count doesn't flake on a slow runner the way a time does, so the
budgets are counts: a change that adds a round trip to one of these reads fails
here, and a change that removes some lowers its budget.

The token is stubbed, so the counts leave out the session check, one round
trip that every signed-in request makes.
"""

import asyncio
from collections.abc import Callable
from contextlib import AbstractContextManager

import httpx
import pytest
from pydantic import BaseModel

from backend.api.request_path.conftest import Accounts
from backend.api.utils.exceptions import REQUEST_SLOT_RETRY_AFTER_SECONDS
from backend.data import request_slots
from backend.data.round_trip_count import RoundTrips

pytestmark = pytest.mark.asyncio(loop_scope="session")

CountRoundTrips = Callable[[], AbstractContextManager[RoundTrips]]


class Budget(BaseModel):
    """The most round trips one read may make, and how many of them may be
    transactions and advisory-lock statements."""

    path: str
    scoped: bool
    round_trips: int
    transactions: int
    lock_statements: int


BUDGETS = [
    Budget(
        path="/api/library/agents/{library_agent_id}",
        scoped=True,
        round_trips=16,
        transactions=1,
        lock_statements=4,
    ),
    Budget(
        path="/api/library/agents",
        scoped=True,
        round_trips=14,
        transactions=1,
        lock_statements=3,
    ),
    Budget(
        path="/api/library/agents/favorites",
        scoped=True,
        round_trips=12,
        transactions=1,
        lock_statements=3,
    ),
    Budget(
        path="/api/graphs/{graph_id}",
        scoped=True,
        round_trips=15,
        transactions=1,
        lock_statements=4,
    ),
    Budget(
        path="/api/executions",
        scoped=True,
        round_trips=10,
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


@pytest.mark.parametrize("budget", BUDGETS, ids=lambda budget: budget.path)
async def test_a_personal_read_stays_within_its_round_trip_budget(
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
    made = f"{path} made {counted.total} round trips:\n{counted}"
    assert counted.total <= budget.round_trips, made
    assert counted.transactions <= budget.transactions, made
    assert counted.lock_statements <= budget.lock_statements, made


async def test_a_request_refused_a_slot_answers_503_and_the_next_one_is_served(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
):
    """Every slot is held past the wait's bound: the request is refused with
    503 and ``Retry-After``, not queued for as long as the slots are held, and
    once they are free the same request is served."""
    me = await accounts.personal()
    monkeypatch.setattr(request_slots, "LIVE_REQUEST_SLOT_WAIT_SECONDS", 0.2)
    slots = request_slots.loop_request_slots()
    held = 0
    try:
        for _ in range(request_slots.LIVE_REQUEST_TRANSACTION_LIMIT):
            await slots.acquire()
            held += 1
        refused = await asyncio.wait_for(
            api.get("/api/library/agents", headers=me.headers()), timeout=30
        )
    finally:
        for _ in range(held):
            slots.release()

    assert refused.status_code == 503, refused.text
    assert refused.headers["Retry-After"] == str(REQUEST_SLOT_RETRY_AFTER_SECONDS)
    served = await api.get("/api/library/agents", headers=me.headers())
    assert served.status_code == 200, served.text
