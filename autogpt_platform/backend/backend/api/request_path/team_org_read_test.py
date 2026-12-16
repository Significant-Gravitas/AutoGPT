"""A team org's member is checked under their scope's locks on every request.
A read lets go of them once checked; a write holds them until it returns
(`backend.api.live_auth.requires_live_resource_permission`).

A read writes nothing, so a membership change that commits while it runs can't
make anything land late: the read finishes, and the member's next request is
refused. Holding the locks across a read's handler bought only that, at the
cost of a request slot for as long as the handler ran, its calls to the
scheduler included. A write still holds them: a removal that starts while it
runs waits for it, and one already under way when it starts stops it.

Inside a read, a barrier that only views answers from the read's check
(`backend.data.request_scopes.checked_context`); one that creates, runs or
deletes takes the locks again, and a lease takes locks of its own. Only a
read keeps such checks: in any other request a view barrier takes the locks
and holds them, and a write sits under a barrier that creates, runs or
deletes on the scope it writes into, as the External API's fork does.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from datetime import timedelta
from typing import Literal
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from autogpt_libs.auth import OrgAction, RequestContext, TeamAction
from prisma import Prisma
from prisma.enums import (
    APIKeyPermission,
    GrantCapability,
    GrantPrincipalType,
    OrgMemberStatus,
)
from pytest_mock import MockerFixture

from backend.api.external.v2 import tenancy as v2_tenancy
from backend.api.features.builder import db as builder_db
from backend.api.features.experts import credentials as expert_credentials
from backend.api.features.library import _schedule_info
from backend.api.features.library import db as library_db
from backend.api.features.library import shared_entries
from backend.api.live_auth import requires_live_resource_permission
from backend.api.request_path.conftest import (
    LOCK_HOLD,
    LOCK_WAIT,
    Account,
    Accounts,
    Workflow,
    held_exclusively,
    waiting_on,
)
from backend.api.rest_api import app
from backend.data import graph as graph_db
from backend.data import tenancy
from backend.data.auth import api_key
from backend.data.db import prisma
from backend.data.request_scopes import (
    answer_views_from_checks,
    record_checked_read,
    request_scope_record,
)
from backend.data.round_trip_count import (
    TRANSACTION_COMMIT,
    TRANSACTION_START,
    RoundTrips,
)
from backend.data.tenancy import (
    acquire_live_resource_lease,
    connect_live_transaction_lease_database,
    disconnect_live_transaction_lease_database,
    live_agent_graph_access_barrier,
    live_resource_access_barrier,
    release_live_resource_lease,
)
from backend.util.settings import LiveLeaseMode

pytestmark = pytest.mark.asyncio(loop_scope="session")

CountRoundTrips = Callable[[], AbstractContextManager[RoundTrips]]
MEMBERSHIP_READ = "queryRaw " + " ".join(tenancy._LIVE_MEMBERSHIP.split())[:40]
READS = {
    "library entry": "/api/library/agents/{library_agent_id}",
    "library": "/api/library/agents",
    "graph": "/api/graphs/{graph_id}",
    "graph version": "/api/graphs/{graph_id}/versions/1",
}


async def _team_member(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> tuple[Account, str, str]:
    """Me, in a team org someone else made, and the org and its team.
    Organizations are on, so the request may act there."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, me = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)
    return me, org_id, team_id


def _scope_locks(me: Account, org_id: str, team_id: str) -> list[str]:
    return [
        f"tenancy:org-user:{org_id}:{me.user_id}",
        f"tenancy:org:{org_id}",
        f"tenancy:team:{team_id}",
    ]


async def _waits(change: asyncio.Task, keys: list[str]) -> bool:
    """Whether *change* waits for one of *keys*, read from ``pg_locks``,
    rather than finishing first; raises if it does neither in time. *change*
    is never cancelled: a task stuck on a database lock is let go by whoever
    holds it."""
    waiting = asyncio.create_task(waiting_on(keys))
    try:
        done, _ = await asyncio.wait(
            {change, waiting}, return_when=asyncio.FIRST_COMPLETED
        )
        if change in done:
            return False
        waiting.result()
        return True
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)


async def _suspend_in_team(
    me: Account,
    team_id: str,
    then: Callable[[Prisma], Awaitable[None]] | None = None,
) -> None:
    """Suspend *me* in the team and commit. The membership's trigger takes the
    exclusive side of the scope's locks first, so this waits for whoever
    holds the shared side; *then*, given the transaction, runs once it has
    them, before the commit."""
    async with prisma.tx(timeout=LOCK_HOLD) as tx:
        await tx.teammember.update(
            where={"teamId_userId": {"teamId": team_id, "userId": me.user_id}},
            data={"status": OrgMemberStatus.SUSPENDED},
        )
        if then is not None:
            await then(tx)


class _Pause:
    """Where a test route's handler stops (`here`), until the test lets it
    go (`go_on`)."""

    def __init__(self) -> None:
        self.reached = asyncio.Event()
        self.go_on = asyncio.Event()

    async def here(self) -> None:
        self.reached.set()
        await self.go_on.wait()


_PAUSES: dict[str, _Pause] = {}


@pytest.fixture
def pause() -> Iterator[_Pause]:
    _PAUSES["now"] = _Pause()
    try:
        yield _PAUSES["now"]
    finally:
        _PAUSES["now"].go_on.set()
        _PAUSES.clear()


@contextmanager
def _route(path: str, handler: Callable, method: str) -> Iterator[str]:
    """*handler* served at *path* on the real app while this is open."""
    app.add_api_route(path, handler, methods=[method])
    route = app.router.routes[-1]
    try:
        yield path
    finally:
        app.router.routes.remove(route)


@pytest.mark.parametrize("path", READS.values(), ids=READS.keys())
async def test_a_team_org_read_is_checked_once_under_the_locks_and_lets_go_first(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    round_trips: CountRoundTrips,
    path: str,
):
    """One lock statement and one membership read, in a transaction that
    commits before the handler's first query. The handler's own barriers
    answer from that check; a view's workflow lock is a transaction of its
    own after it, never inside it."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    workflow = await accounts.workflow(me, org_id, team_id)
    url = path.format(**workflow.model_dump())
    headers = me.headers(org_id=org_id, team_id=team_id)
    warm = await api.get(url, headers=headers)
    assert warm.status_code == 200, warm.text

    with round_trips() as counted:
        response = await api.get(url, headers=headers)

    assert response.status_code == 200, response.text
    calls, made = counted.calls, str(counted)
    assert counted.lock_statements_on("tenancy") == 1, made
    assert sum(call.startswith(MEMBERSHIP_READ) for call in calls) == 1, made
    check = calls.index(TRANSACTION_START)
    assert calls[check + 1].startswith("advisory lock tenancy"), made
    assert calls[check + 2].startswith(MEMBERSHIP_READ), made
    assert calls[check + 3] == TRANSACTION_COMMIT, made
    # The handler's reads of its library entries and workflows all come
    # after the check's commit.
    handler = [
        n
        for n, call in enumerate(calls)
        if "LibraryAgent" in call or "AgentGraph" in call
    ]
    assert handler and handler[0] > check + 3, made
    assert counted.most_open_transactions == 1, made


async def test_a_removal_doesnt_wait_for_a_checked_read_and_the_next_read_is_refused(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
):
    """The member's read is paused in its handler, past its check. Their
    removal from the team commits without waiting for it; the read, already
    checked, finishes; their next read is refused."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    workflow = await accounts.workflow(me, org_id, team_id)
    url = f"/api/library/agents/{workflow.library_agent_id}"
    headers = me.headers(org_id=org_id, team_id=team_id)
    paused = _Pause()
    may_use_entry = shared_entries.may_use_entry

    async def pause_past_the_check(entry, user_id, action) -> bool:
        # In the handler: the dependency has checked the request's scope,
        # and the handler's own barriers haven't run yet.
        await paused.here()
        return await may_use_entry(entry, user_id, action)

    monkeypatch.setattr(shared_entries, "may_use_entry", pause_past_the_check)
    reading = asyncio.create_task(api.get(url, headers=headers))
    removal: asyncio.Task | None = None
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await paused.reached.wait()
        removal = asyncio.create_task(_suspend_in_team(me, team_id))
        waited = await _waits(removal, _scope_locks(me, org_id, team_id))
    finally:
        # The read holds the locks if anything does: let it go first.
        paused.go_on.set()
        async with asyncio.timeout(LOCK_WAIT):
            response = await reading
        if removal is not None:
            async with asyncio.timeout(LOCK_WAIT):
                await removal

    assert not waited, "the removal waited for a read that had been checked"
    assert response.status_code == 200, response.text
    after = await api.get(url, headers=headers)
    assert after.status_code == 403, after.text


async def _view_then_create(
    ctx: RequestContext = requires_live_resource_permission(
        OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS
    ),
) -> list[bool]:
    """A read whose handler, past its check, enters a barrier that views the
    request's scope, then one that creates there, then one that views again."""
    await _PAUSES["now"].here()
    answers = []
    for access in ("view", "create", "view"):
        async with live_resource_access_barrier(
            ctx.user_id, ctx.org_id, ctx.team_id, access
        ) as allowed:
            answers.append(allowed)
    return answers


@pytest.fixture
def view_then_create(pause: _Pause) -> Iterator[str]:
    with _route("/api/request-path/view-then-create", _view_then_create, "GET") as path:
        yield path


async def test_past_a_reads_check_a_view_answers_from_it_and_a_create_checks_again(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    round_trips: CountRoundTrips,
    pause: _Pause,
    view_then_create: str,
):
    """The member is removed from the team while the read's handler waits.
    The barrier that views answers from the read's check, made before the
    removal: allowed, with no locks. The barrier that creates takes the
    locks and reads the membership again: refused. What the request read
    last then stands, so the next barrier that views checks again, and is
    refused too."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    headers = me.headers(org_id=org_id, team_id=team_id)
    removal: asyncio.Task | None = None
    with round_trips() as counted:
        reading = asyncio.create_task(api.get(view_then_create, headers=headers))
        try:
            async with asyncio.timeout(LOCK_WAIT):
                await pause.reached.wait()
            removal = asyncio.create_task(_suspend_in_team(me, team_id))
            waited = await _waits(removal, _scope_locks(me, org_id, team_id))
            if not waited:
                async with asyncio.timeout(LOCK_WAIT):
                    await removal
        finally:
            pause.go_on.set()
            async with asyncio.timeout(LOCK_WAIT):
                response = await reading
            if removal is not None:
                async with asyncio.timeout(LOCK_WAIT):
                    await removal

    assert not waited, "the removal waited for a read that had been checked"
    assert response.status_code == 200, response.text
    assert response.json() == [True, False, False]
    made = str(counted)
    # The read's check, the create barrier's, and the last view's.
    assert counted.lock_statements_on("tenancy") == 3, made
    assert sum(call.startswith(MEMBERSHIP_READ) for call in counted.calls) == 3, made


class _LeaseSteps:
    def __init__(self) -> None:
        self.held = asyncio.Event()
        self.release = asyncio.Event()
        self.released = asyncio.Event()
        self.finish = asyncio.Event()

    def let_go(self) -> None:
        self.release.set()
        self.finish.set()


_LEASE_STEPS: dict[str, _LeaseSteps] = {}


async def _lease_past_the_check(
    ctx: RequestContext = requires_live_resource_permission(
        OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS
    ),
) -> bool:
    """A read whose handler, past its check, takes a resource lease on the
    request's scope, lets it go, and then still runs a while."""
    steps = _LEASE_STEPS["now"]
    lease_id = await acquire_live_resource_lease(
        ctx.user_id, ctx.org_id, ctx.team_id, "view"
    )
    if lease_id is None:
        return False
    try:
        steps.held.set()
        await steps.release.wait()
    finally:
        await release_live_resource_lease(lease_id)
    steps.released.set()
    await steps.finish.wait()
    return True


@pytest.fixture
def lease_route() -> Iterator[_LeaseSteps]:
    _LEASE_STEPS["now"] = _LeaseSteps()
    try:
        with _route(
            "/api/request-path/lease-past-the-check", _lease_past_the_check, "GET"
        ):
            yield _LEASE_STEPS["now"]
    finally:
        _LEASE_STEPS["now"].let_go()
        _LEASE_STEPS.clear()


async def _lock_exclusively(key: str) -> None:
    """Take the exclusive side of *key*, as a membership change does, and
    commit as soon as it is granted."""
    async with prisma.tx(timeout=timedelta(seconds=LOCK_WAIT * 2)) as tx:
        await tx.execute_raw(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", key
        )


async def test_a_lease_taken_past_a_reads_check_holds_locks_of_its_own(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    set_live_leases,
    lease_route: _LeaseSteps,
):
    """Under ``all``, so the lease is held. With the read's locks let go, the
    lease takes its own: a change waits for the lease, and once the lease is
    let go the change commits while the handler still runs, since the
    request itself holds nothing."""
    set_live_leases(LiveLeaseMode.ALL)
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    org_user = _scope_locks(me, org_id, team_id)[0]
    steps = lease_route
    connected_here = await connect_live_transaction_lease_database()
    change: asyncio.Task | None = None
    try:
        reading = asyncio.create_task(
            api.get(
                "/api/request-path/lease-past-the-check",
                headers=me.headers(org_id=org_id, team_id=team_id),
            )
        )
        try:
            async with asyncio.timeout(LOCK_WAIT):
                await steps.held.wait()
            change = asyncio.create_task(_lock_exclusively(org_user))
            waited_for_the_lease = await _waits(change, [org_user])
            steps.release.set()
            async with asyncio.timeout(LOCK_WAIT):
                await steps.released.wait()
            done, _ = await asyncio.wait({change}, timeout=LOCK_WAIT)
            committed_while_the_handler_ran = change in done
        finally:
            # The request, if it holds anything, goes first.
            steps.let_go()
            async with asyncio.timeout(LOCK_WAIT):
                response = await reading
            if change is not None:
                async with asyncio.timeout(LOCK_WAIT):
                    await change
    finally:
        if connected_here:
            await disconnect_live_transaction_lease_database()

    assert waited_for_the_lease, "the lease held no lock of its own"
    assert committed_while_the_handler_ran, "the read still held its locks"
    assert response.status_code == 200, response.text
    assert response.json() is True


def _folder_name(user_id: str) -> str:
    return f"written by {user_id}"


async def _write_a_folder(
    ctx: RequestContext = requires_live_resource_permission(
        OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS
    ),
) -> None:
    """A write whose handler stops past its check, before it writes."""
    await _PAUSES["now"].here()
    await prisma.libraryfolder.create(
        data={
            "userId": ctx.user_id,
            "name": _folder_name(ctx.user_id),
            "organizationId": ctx.org_id,
            "teamId": ctx.team_id,
        }
    )


@pytest.fixture
def write_route(pause: _Pause) -> Iterator[str]:
    with _route("/api/request-path/write-a-folder", _write_a_folder, "POST") as path:
        yield path


async def _folder_of(me: Account, db: Prisma = prisma) -> object:
    return await db.libraryfolder.find_first(
        where={"userId": me.user_id, "name": _folder_name(me.user_id)}
    )


async def test_a_removal_that_starts_while_a_write_runs_waits_for_it(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    pause: _Pause,
    write_route: str,
):
    """The write is paused in its handler, past its check and before its
    write. A removal of the member waits for it; the write, let go, writes
    and returns; the removal then gets its locks, and the write's row is
    already there."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    found: list[object] = []

    async def look(tx: Prisma) -> None:
        found.append(await _folder_of(me, tx))

    writing = asyncio.create_task(
        api.post(write_route, headers=me.headers(org_id=org_id, team_id=team_id))
    )
    removal: asyncio.Task | None = None
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await pause.reached.wait()
        removal = asyncio.create_task(_suspend_in_team(me, team_id, look))
        waited = await _waits(removal, _scope_locks(me, org_id, team_id))
    finally:
        # The write is the lock holder: let it go before awaiting the removal.
        pause.go_on.set()
        async with asyncio.timeout(LOCK_WAIT):
            response = await writing
        if removal is not None:
            async with asyncio.timeout(LOCK_WAIT):
                await removal

    assert waited, "the removal didn't wait for the write"
    assert response.status_code == 200, response.text
    assert found and found[0] is not None, "the write landed after the removal"


async def test_a_removal_under_way_stops_a_write(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    pause: _Pause,
    write_route: str,
):
    """The removal holds the scope's locks, uncommitted. The member's write,
    past its request context, waits for them, and once the removal commits
    reads the membership as it is then: suspended, so the write is refused
    and writes nothing."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    pause.go_on.set()
    removed, commit = asyncio.Event(), asyncio.Event()

    async def held_until_committed(_tx: Prisma) -> None:
        removed.set()
        await commit.wait()

    removal = asyncio.create_task(_suspend_in_team(me, team_id, held_until_committed))
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await removed.wait()
        writing = asyncio.create_task(
            api.post(write_route, headers=me.headers(org_id=org_id, team_id=team_id))
        )
        try:
            # Returns once the write is waiting for one of the removal's locks.
            await waiting_on(_scope_locks(me, org_id, team_id))
        finally:
            commit.set()
            async with asyncio.timeout(LOCK_WAIT):
                await removal
            async with asyncio.timeout(LOCK_WAIT):
                response = await writing
    finally:
        commit.set()
        async with asyncio.timeout(LOCK_WAIT):
            await removal

    assert response.status_code == 403, response.text
    assert await _folder_of(me) is None


async def test_a_builder_search_records_the_search_under_its_locks(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
):
    """`GET /api/builder/search` only views, but it records the search in the
    workspace (`update_search`): a write, so it holds its locks until it
    returns. A removal that starts while it runs waits for it, and finds the
    search recorded when it gets them."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    paused = _Pause()
    update_search = builder_db.update_search

    async def record_after_a_pause(*args, **kwargs) -> str:
        await paused.here()
        return await update_search(*args, **kwargs)

    monkeypatch.setattr(builder_db, "update_search", record_after_a_pause)
    found: list[object] = []

    async def look(tx: Prisma) -> None:
        found.append(
            await tx.buildersearchhistory.find_first(where={"userId": me.user_id})
        )

    searching = asyncio.create_task(
        api.get(
            "/api/builder/search",
            params={"search_query": "store", "filter": "blocks"},
            headers=me.headers(org_id=org_id, team_id=team_id),
        )
    )
    removal: asyncio.Task | None = None
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await paused.reached.wait()
        removal = asyncio.create_task(_suspend_in_team(me, team_id, look))
        waited = await _waits(removal, _scope_locks(me, org_id, team_id))
    finally:
        # The search is the lock holder: let it go before awaiting the removal.
        paused.go_on.set()
        async with asyncio.timeout(LOCK_WAIT):
            response = await searching
        if removal is not None:
            async with asyncio.timeout(LOCK_WAIT):
                await removal

    assert waited, "the removal didn't wait for the search"
    assert response.status_code == 200, response.text
    assert found and found[0] is not None, "the search landed after the removal"


async def test_home_seeds_its_experts_credentials_under_its_locks(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
):
    """`GET /api/home` only views, but its roster seeds each expert's
    credential allow-list the first time it reads it
    (`expert_credential_providers`): a write, so it holds its locks until it
    returns. A removal that starts just before the seed is stamped waits for
    it, and finds the expert seeded when it gets them."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    expert = await prisma.expert.create(
        data={
            "ownerUserId": me.user_id,
            "name": "Scout",
            "role": "Research",
            "identity": "Finds things out.",
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    paused = _Pause()
    stamp_seeded = expert_credentials._stamp_seeded

    async def stamp_after_a_pause(expert_id: str) -> None:
        await paused.here()
        await stamp_seeded(expert_id)

    monkeypatch.setattr(expert_credentials, "_stamp_seeded", stamp_after_a_pause)
    found: list[object] = []

    async def look(tx: Prisma) -> None:
        row = await tx.expert.find_unique(where={"id": expert.id})
        found.append(row.credentialsSeededAt if row is not None else None)

    loading = asyncio.create_task(
        api.get("/api/home", headers=me.headers(org_id=org_id, team_id=team_id))
    )
    removal: asyncio.Task | None = None
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await paused.reached.wait()
        removal = asyncio.create_task(_suspend_in_team(me, team_id, look))
        waited = await _waits(removal, _scope_locks(me, org_id, team_id))
    finally:
        # Home is the lock holder: let it go before awaiting the removal.
        paused.go_on.set()
        async with asyncio.timeout(LOCK_WAIT):
            response = await loading
        if removal is not None:
            async with asyncio.timeout(LOCK_WAIT):
                await removal

    assert waited, "the removal didn't wait for Home's seed"
    assert response.status_code == 200, response.text
    assert found and found[0] is not None, "the seed landed after the removal"


async def _let_go_within(key: str, seconds: float) -> bool:
    """Whether no session holds *key* any more within *seconds*."""
    try:
        async with asyncio.timeout(seconds):
            while await _lock_is_held(key):
                await asyncio.sleep(0.05)
    except TimeoutError:
        return False
    return True


async def _lock_is_held(key: str) -> bool:
    """Whether some session holds *key*, either side."""
    rows = await prisma.query_raw(
        """
        SELECT 1 FROM pg_locks l
        WHERE l.locktype = 'advisory' AND l.granted AND l.objsubid = 1
          AND l.classid::bigint = (hashtextextended($1, 0) >> 32) & 4294967295
          AND l.objid::bigint = hashtextextended($1, 0) & 4294967295
        """,
        key,
    )
    return bool(rows)


async def test_a_team_org_library_view_lets_go_of_the_workflows_lock_before_the_scheduler_answers(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
):
    """The scheduler doesn't answer until the test lets it. The member's
    library view takes the workflow's lock, does its reads under it, and
    lets go of it while the scheduler still hasn't answered: the lock's
    transaction holds one of the process's request slots, so nothing slow
    waits under it."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    workflow = await accounts.workflow(me, org_id, team_id)
    key = f"agent-graph:{workflow.graph_id}"
    asked, answer = asyncio.Event(), asyncio.Event()

    async def schedules(**_kwargs) -> list:
        asked.set()
        await answer.wait()
        return []

    scheduler = MagicMock()
    scheduler.get_graph_execution_schedules = schedules
    mocker.patch.object(_schedule_info, "get_scheduler_client", return_value=scheduler)
    # The read gives the scheduler up after a while; here it waits for the
    # answer the whole test, so only the view itself can let the lock go.
    monkeypatch.setattr(
        _schedule_info.settings.config, "schedule_read_timeout_seconds", LOCK_WAIT * 4
    )
    paused = _Pause()
    fetch_store_listing = library_db._fetch_store_listing

    async def store_listing_paused(graph_id: str):
        # One of the view's reads under the workflow's lock.
        await paused.here()
        return await fetch_store_listing(graph_id)

    monkeypatch.setattr(library_db, "_fetch_store_listing", store_listing_paused)
    viewing = asyncio.create_task(
        api.get(
            f"/api/library/agents/{workflow.library_agent_id}",
            headers=me.headers(org_id=org_id, team_id=team_id),
        )
    )
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await paused.reached.wait()
        held_under_the_reads = await _lock_is_held(key)
        asked_under_the_reads = asked.is_set()
        paused.go_on.set()
        # The scheduler is only answered below, once this has looked.
        let_go_unanswered = await _let_go_within(key, LOCK_WAIT)
    finally:
        # The view, waiting on the scheduler or on its lock, goes on.
        paused.go_on.set()
        answer.set()
        async with asyncio.timeout(LOCK_WAIT):
            response = await viewing

    assert held_under_the_reads
    assert asked_under_the_reads, "the scheduler wasn't asked beside the lock"
    assert (
        let_go_unanswered
    ), "the view held the workflow's lock until the scheduler answered"
    assert response.status_code == 200, response.text


async def test_someone_who_only_views_a_team_is_answered_from_their_check_only_to_view(
    accounts: Accounts,
    round_trips: CountRoundTrips,
):
    """An org admin who isn't in the team may only view it (`team_access`).
    Their view-only context is recorded here directly, as a read's check
    records one, in a request that opened its record as a read's check does,
    so this pins the record's rule on its own. It answers a barrier that
    views, with no round trip, and never one that creates: that one takes
    the locks and reads the membership again, which has no place for them in
    the team, so it is refused."""
    owner, admin = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await prisma.orgmember.create(
        data={
            "orgId": org_id,
            "userId": admin.user_id,
            "status": "ACTIVE",
            "isAdmin": True,
        }
    )
    viewer = RequestContext(
        user_id=admin.user_id,
        org_id=org_id,
        team_id=team_id,
        is_org_owner=False,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
        org_is_personal=False,
        team_view_only=True,
    )
    answers = {}
    with request_scope_record():
        answer_views_from_checks()
        record_checked_read((admin.user_id, org_id, team_id), viewer)
        for access in ("view", "create"):
            with round_trips() as counted:
                async with live_resource_access_barrier(
                    admin.user_id, org_id, team_id, access
                ) as allowed:
                    answers[access] = (allowed, counted.lock_statements_on("tenancy"))

    assert answers == {"view": (True, 0), "create": (False, 1)}


async def _one_workflow_version(
    graph_id: str,
    access: Literal["view", "create"],
    ctx: RequestContext = requires_live_resource_permission(
        OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS
    ),
) -> bool:
    """A read whose handler, past its check, enters the barrier on one version
    of a workflow in the request's scope, for *access*."""
    async with live_agent_graph_access_barrier(
        ctx.user_id, ctx.org_id, ctx.team_id, access, graph_id, 1
    ) as allowed:
        return allowed


@pytest.fixture
def one_workflow_version() -> Iterator[str]:
    with _route(
        "/api/request-path/one-workflow-version", _one_workflow_version, "GET"
    ) as path:
        yield path


@pytest.mark.parametrize("access, checks", [("view", 1), ("create", 2)])
async def test_past_a_reads_check_one_workflow_versions_barrier_views_from_it(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    round_trips: CountRoundTrips,
    one_workflow_version: str,
    access: str,
    checks: int,
):
    """The barrier on one workflow version (`live_agent_graph_access_barrier`)
    follows the scope barriers' rule. Viewing, it answers from the read's
    check: no tenancy lock statement or membership read of its own, only the
    workflow's lock. Creating, it takes the scope's locks and reads the
    membership again, then the workflow's lock."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    workflow = await accounts.workflow(me, org_id, team_id)

    with round_trips() as counted:
        response = await api.get(
            one_workflow_version,
            params={"graph_id": workflow.graph_id, "access": access},
            headers=me.headers(org_id=org_id, team_id=team_id),
        )

    assert response.status_code == 200, response.text
    assert response.json() is True
    made = str(counted)
    # The read's own check, then the barrier's when it creates.
    assert counted.lock_statements_on("tenancy") == checks, made
    assert (
        sum(call.startswith(MEMBERSHIP_READ) for call in counted.calls) == checks
    ), made
    assert counted.lock_statements_on("agent-graph") == 1, made


async def _a_key(me: Account, org_id: str, team_id: str) -> str:
    """A key of *me*'s with every permission, acting in *team_id*: its
    plaintext."""
    _, plaintext = await api_key.create_api_key(
        name="request path",
        user_id=me.user_id,
        permissions=list(APIKeyPermission),
        organization_id=org_id,
        team_id_restriction=team_id,
    )
    return plaintext


async def _forks_of(graph_id: str, db: Prisma = prisma) -> dict[str, bool]:
    """Each copy of the workflow, and whether it has its library entry."""
    copies = await db.agentgraph.find_many(where={"forkedFromId": graph_id})
    entries = await db.libraryagent.find_many(
        where={"agentGraphId": {"in": [copy.id for copy in copies]}}
    )
    listed = {entry.agentGraphId for entry in entries}
    return {copy.id: copy.id in listed for copy in copies}


async def test_a_removal_that_starts_while_an_external_api_fork_writes_waits_for_it(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    pause: _Pause,
):
    """The External API's fork views the workflow it copies, then writes the
    copy where its key acts. Its route's check holds nothing, so the copy's
    own check for creating holds the scope's locks while it writes. The fork
    is paused before its first write: a removal of the member waits for it,
    and finds the copy whole, its workflow and its library entry."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    workflow = await accounts.workflow(me, org_id, team_id)
    plaintext = await _a_key(me, org_id, team_id)
    # The plan isn't what this is about.
    monkeypatch.setattr(v2_tenancy, "enforce_entitlement", AsyncMock())
    fork_graph = graph_db.fork_graph

    async def fork_after_a_pause(*args, **kwargs):
        await pause.here()
        return await fork_graph(*args, **kwargs)

    monkeypatch.setattr(graph_db, "fork_graph", fork_after_a_pause)
    found: list[dict[str, bool]] = []

    async def look(tx: Prisma) -> None:
        found.append(await _forks_of(workflow.graph_id, tx))

    forking = asyncio.create_task(
        api.post(
            f"/api/v2/library/agents/{workflow.library_agent_id}/fork",
            headers={"X-API-Key": plaintext},
        )
    )
    removal: asyncio.Task | None = None
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await pause.reached.wait()
        removal = asyncio.create_task(_suspend_in_team(me, team_id, look))
        waited = await _waits(removal, _scope_locks(me, org_id, team_id))
    finally:
        # The fork is the lock holder: let it go before awaiting the removal.
        pause.go_on.set()
        async with asyncio.timeout(LOCK_WAIT):
            response = await forking
        if removal is not None:
            async with asyncio.timeout(LOCK_WAIT):
                await removal

    assert waited, "the removal didn't wait for the fork's writes"
    assert response.status_code == 201, response.text
    assert found and list(found[0].values()) == [True], found
    assert list((await _forks_of(workflow.graph_id)).values()) == [True]


async def test_an_external_api_fork_into_another_team_holds_that_teams_lock(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
):
    """The workflow lives in one team and is shared with another, where the
    key acts and the copy goes. A change holding that team's lock, as archiving
    it does, is under way: the fork waits for it before writing, though the
    source's team is free, then writes the copy there."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    other_team = await accounts.team(org_id, me)
    workflow = await accounts.workflow(me, org_id, team_id)
    plaintext = await _a_key(me, org_id, other_team)
    monkeypatch.setattr(v2_tenancy, "enforce_entitlement", AsyncMock())
    team_lock = f"tenancy:team:{other_team}"

    async with _shared_with(workflow, org_id, other_team, me):
        async with held_exclusively(team_lock) as commit:
            forking = asyncio.create_task(
                api.post(
                    f"/api/v2/library/agents/{workflow.library_agent_id}/fork",
                    headers={"X-API-Key": plaintext},
                )
            )
            try:
                waited = await _waits(forking, [team_lock])
            finally:
                # The change is the lock holder: commit it before awaiting the
                # fork.
                await commit()
                async with asyncio.timeout(LOCK_WAIT):
                    response = await forking

    assert waited, "the fork wrote into a team without holding its lock"
    assert response.status_code == 201, response.text
    copies = await prisma.agentgraph.find_many(
        where={"forkedFromId": workflow.graph_id}
    )
    assert [copy.teamId for copy in copies] == [other_team]


async def test_an_external_api_fork_of_another_teams_workflow_is_refused(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
):
    """Not shared with the team the key is pinned to, the workflow isn't one
    the key reaches: 404, as if it didn't exist, and no copy is written."""
    me, org_id, team_id = await _team_member(accounts, monkeypatch)
    other_team = await accounts.team(org_id, me)
    workflow = await accounts.workflow(me, org_id, team_id)
    plaintext = await _a_key(me, org_id, other_team)
    monkeypatch.setattr(v2_tenancy, "enforce_entitlement", AsyncMock())

    response = await api.post(
        f"/api/v2/library/agents/{workflow.library_agent_id}/fork",
        headers={"X-API-Key": plaintext},
    )

    assert response.status_code == 404, response.text
    assert await _forks_of(workflow.graph_id) == {}


@asynccontextmanager
async def _shared_with(
    workflow: Workflow, org_id: str, team_id: str, sharer: Account
) -> AsyncIterator[None]:
    """*workflow* shared with team *team_id* while this is open: a grant to
    view it, following its active version. Removed after, as the workflow
    can't be deleted while a grant names it."""
    grant = await prisma.agentgraphgrant.create(
        data={
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": 1,
            "followLatest": True,
            "principalType": GrantPrincipalType.TEAM,
            "principalId": team_id,
            "capability": GrantCapability.VIEW,
            "organizationId": org_id,
            "createdByUserId": sharer.user_id,
        }
    )
    try:
        yield
    finally:
        await prisma.agentgraphgrant.delete(where={"id": grant.id})
