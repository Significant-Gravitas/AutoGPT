"""One request holds one request slot at most
(`backend.data.tenancy.live_request_transaction`).

A request's live dependency holds its transaction, on a slot, until the handler
returns. Tasks the handler starts share that transaction: a child that asked
for a slot of its own would wait for the request's, which waits for the child,
and with every slot held that way nothing would ever come free. A lease taken
inside the request has a transaction of its own, on the lease pool, but its
holder still reads the scope the request holds from the request.
"""

import asyncio
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from datetime import timedelta

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import OrgAction, RequestContext, TeamAction

from backend.api.live_auth import requires_live_resource_permission
from backend.api.request_path.conftest import LOCK_WAIT, Accounts, waiting_on
from backend.api.rest_api import app
from backend.data import request_slots
from backend.data.db import prisma
from backend.data.request_scopes import request_scope_record
from backend.data.round_trip_count import RoundTrips
from backend.data.tenancy import (
    acquire_live_resource_lease,
    connect_live_transaction_lease_database,
    disconnect_live_transaction_lease_database,
    live_resource_access_barrier,
    release_live_resource_lease,
)
from backend.util.settings import LiveLeaseMode

pytestmark = pytest.mark.asyncio(loop_scope="session")

GATHER = "/api/request-path/gather-two-barriers"


async def _gather_two_barriers(
    team_id: str,
    ctx: RequestContext = requires_live_resource_permission(
        OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS
    ),
) -> list[bool]:
    """Two child tasks, each in a barrier on a scope of its own: the org's
    home and the team *team_id*, neither the request's."""

    async def child(team: str | None) -> bool:
        async with live_resource_access_barrier(
            ctx.user_id, ctx.org_id, team, "view"
        ) as allowed:
            return allowed

    return list(await asyncio.gather(child(None), child(team_id)))


@pytest.fixture
def gathering_route() -> Iterator[str]:
    app.add_api_route(GATHER, _gather_two_barriers, methods=["GET"])
    route = app.router.routes[-1]
    try:
        yield GATHER
    finally:
        app.router.routes.remove(route)


@pytest_asyncio.fixture(loop_scope="session")
async def one_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """This process allows one request transaction at a time."""
    monkeypatch.setitem(
        request_slots._slots, asyncio.get_running_loop(), asyncio.Semaphore(1)
    )


async def test_a_handler_that_gathers_two_barriers_completes_on_one_slot(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    round_trips: Callable[[], AbstractContextManager[RoundTrips]],
    gathering_route: str,
    one_slot: None,
):
    """A team org's member, so the request's dependency takes the scope's
    locks and holds the only slot until the handler returns. Its two child
    tasks take their scopes' locks in the request's transaction. Organizations
    on, so the member may act in the team org."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, me = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)
    other_team = await accounts.team(org_id, me)

    with round_trips() as counted:
        async with asyncio.timeout(LOCK_WAIT):
            response = await api.get(
                gathering_route,
                params={"team_id": other_team},
                headers=me.headers(org_id=org_id, team_id=team_id),
            )

    assert response.status_code == 200, response.text
    assert response.json() == [True, True]
    made = str(counted)
    # The request's scope, then each child's, all in the one transaction.
    assert counted.lock_statements_on("tenancy") == 3, made
    assert counted.transactions == 1, made
    assert counted.most_open_transactions == 1, made


async def _lock_exclusively(key: str) -> None:
    """Take the exclusive side of *key*, as a membership change does, and
    commit as soon as it is granted."""
    async with prisma.tx(timeout=timedelta(seconds=LOCK_WAIT * 2)) as tx:
        await tx.execute_raw(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", key
        )


async def test_a_lease_inside_a_request_is_granted_while_a_change_waits_for_it(
    accounts: Accounts,
    set_live_leases,
):
    """Under ``all`` a request holds its scope's shared locks, and a
    membership change waits for the exclusive side. A resource lease the
    request takes on the same scope is still granted: its holder reads the
    scope from the request. Asked for again from the lease pool's own
    session, the shared locks would queue behind the waiting change, which
    waits for the request, which waits for the lease, until the lease's
    acquisition timed out."""
    set_live_leases(LiveLeaseMode.ALL)
    owner, me = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)
    org_user = f"tenancy:org-user:{org_id}:{me.user_id}"
    connected_here = await connect_live_transaction_lease_database()
    change: asyncio.Task | None = None
    try:
        with request_scope_record():
            async with live_resource_access_barrier(
                me.user_id, org_id, team_id, "view"
            ) as allowed:
                assert allowed
                change = asyncio.create_task(_lock_exclusively(org_user))
                assert await waiting_on([org_user]) == org_user
                lease_id = await acquire_live_resource_lease(
                    me.user_id, org_id, team_id, "view"
                )
                assert lease_id is not None
                assert await release_live_resource_lease(lease_id)
        # The request's locks are released here, so the change goes ahead.
        async with asyncio.timeout(LOCK_WAIT):
            await change
    finally:
        if change is not None and not change.done():
            change.cancel()
            await asyncio.gather(change, return_exceptions=True)
        if connected_here:
            await disconnect_live_transaction_lease_database()
