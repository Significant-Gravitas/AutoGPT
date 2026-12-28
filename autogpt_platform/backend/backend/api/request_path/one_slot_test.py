"""One request holds one request slot at most
(`backend.data.tenancy.live_request_transaction`).

A request's live dependency holds its transaction, on a slot, until the handler
returns. Tasks the handler starts share that transaction: a child that asked
for a slot of its own would wait for the request's, which waits for the child,
and with every slot held that way nothing would ever come free.
"""

import asyncio
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from datetime import timedelta

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import OrgAction, RequestContext, TeamAction
from prometheus_client import REGISTRY

from backend.api.live_auth import requires_live_resource_permission
from backend.api.request_path.conftest import LOCK_WAIT, Accounts, waiting_on
from backend.api.rest_api import app
from backend.data import request_slots
from backend.data.db import prisma
from backend.data.round_trip_count import RoundTrips
from backend.data.tenancy import live_resource_access_barrier

pytestmark = pytest.mark.asyncio(loop_scope="session")

GATHER = "/api/request-path/gather-two-barriers"


async def _gather_two_barriers(
    team_id: str,
    other_team_id: str,
    ctx: RequestContext = requires_live_resource_permission(
        OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS, hold_until_return=True
    ),
) -> list[bool]:
    """Two child tasks, each in a barrier on a team of its own, neither the
    request's (whose check also proves the org's home). The dependency holds
    the request's slot until the handler returns, as a write's does; a view's
    would let it go once checked (`requires_live_resource_permission`)."""

    async def child(team: str) -> bool:
        async with live_resource_access_barrier(
            ctx.user_id, ctx.org_id, team, "view"
        ) as allowed:
            return allowed

    return list(await asyncio.gather(child(team_id), child(other_team_id)))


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
    other_teams = [await accounts.team(org_id, me) for _ in range(2)]

    with round_trips() as counted:
        async with asyncio.timeout(LOCK_WAIT):
            response = await api.get(
                gathering_route,
                params={"team_id": other_teams[0], "other_team_id": other_teams[1]},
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


WRITE_AND_FAIL = "/api/request-path/gather-a-write-and-a-failure"
OUTLIVED = "autogpt_live_request_transactions_outlived_total"


class _ChildFailed(Exception):
    """The child that fails while its sibling is in its barrier's body."""


class _ForcedOrder:
    """What the test and the handler share to force the order: the writer is
    in its barrier's body, then its sibling fails."""

    def __init__(self) -> None:
        self.writer_in_body = asyncio.Event()
        self.sibling_fails = asyncio.Event()
        self.writer_writes = asyncio.Event()
        self.writer: asyncio.Task[object] | None = None
        self.writer_cancelled = False
        self.order: list[str] = []


_FORCED: dict[str, _ForcedOrder] = {}


def _folder_name(user_id: str) -> str:
    return f"written by {user_id}"


async def _gather_a_write_and_a_failure(
    ctx: RequestContext = requires_live_resource_permission(
        OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS
    ),
) -> None:
    """A write handler that gathers two children with plain `asyncio.gather`:
    one writes a folder from inside its barrier on the request's team, and the
    other fails while the first is in its barrier's body."""
    forced = _FORCED["now"]

    async def write() -> None:
        forced.writer = asyncio.current_task()
        try:
            async with live_resource_access_barrier(
                ctx.user_id, ctx.org_id, ctx.team_id, "create"
            ) as allowed:
                assert allowed
                forced.writer_in_body.set()
                await forced.writer_writes.wait()
                await prisma.libraryfolder.create(
                    data={
                        "userId": ctx.user_id,
                        "name": _folder_name(ctx.user_id),
                        "organizationId": ctx.org_id,
                        "teamId": ctx.team_id,
                    }
                )
        except asyncio.CancelledError:
            forced.writer_cancelled = True
            raise
        finally:
            forced.order.append("writer ended")

    async def fail() -> None:
        await forced.sibling_fails.wait()
        raise _ChildFailed()

    await asyncio.gather(write(), fail())


@pytest.fixture
def write_and_fail_route() -> Iterator[_ForcedOrder]:
    _FORCED["now"] = _ForcedOrder()
    app.add_api_route(WRITE_AND_FAIL, _gather_a_write_and_a_failure, methods=["POST"])
    route = app.router.routes[-1]
    try:
        yield _FORCED["now"]
    finally:
        app.router.routes.remove(route)
        _FORCED.clear()


async def test_a_child_still_in_its_barrier_when_the_request_fails_ends_before_its_locks_do(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    write_and_fail_route: _ForcedOrder,
):
    """Plain `asyncio.gather` leaves the writer running when its sibling
    fails, so the handler fails and the request's dependency ends the
    transaction that holds the scope's locks. The writer, paused in its
    barrier's body before its write, is cancelled and waited for first: it
    writes nothing, and a removal waiting on the scope commits only after the
    writer has ended. Organizations on, so the member may act in the team
    org, whose locks every mode takes."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    forced = write_and_fail_route
    owner, me = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)
    org_user = f"tenancy:org-user:{org_id}:{me.user_id}"
    cancelled = {"outcome": "cancelled"}
    outlived = REGISTRY.get_sample_value(OUTLIVED, cancelled) or 0

    async def remove() -> None:
        await _lock_exclusively(org_user)
        forced.order.append("removal committed")

    request = asyncio.create_task(
        api.post(WRITE_AND_FAIL, headers=me.headers(org_id=org_id, team_id=team_id))
    )
    removal: asyncio.Task[None] | None = None
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await forced.writer_in_body.wait()
            removal = asyncio.create_task(remove())
            assert await waiting_on([org_user]) == org_user
            forced.sibling_fails.set()
            (answer,) = await asyncio.gather(request, return_exceptions=True)
            await removal
    finally:
        # A writer the request didn't end writes now, as it would have.
        forced.writer_writes.set()
        async with asyncio.timeout(LOCK_WAIT):
            await asyncio.gather(
                *(t for t in (forced.writer, removal, request) if t is not None),
                return_exceptions=True,
            )
        written = await prisma.libraryfolder.delete_many(
            where={"name": _folder_name(me.user_id)}
        )

    # The app answers 500 and raises the failure on, which the test's
    # transport passes to its caller.
    assert isinstance(answer, _ChildFailed), answer
    assert forced.writer_cancelled
    assert forced.order == ["writer ended", "removal committed"]
    assert written == 0
    assert REGISTRY.get_sample_value(OUTLIVED, cancelled) == outlived + 1
