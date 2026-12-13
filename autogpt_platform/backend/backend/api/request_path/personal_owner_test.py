"""A personal org's owner takes no live-tenancy locks, and is still checked on
every request (`backend.data.lease_policy.request_needs_locks`).

No membership change can end the owner's access to their own personal org, so
their requests make nothing wait and wait for nothing. Their membership is
still read on every request: the request context's read is the check, and the
barriers answer from what it verified (`backend.data.request_scopes`).
Everyone else takes the locks: anyone in a personal org who isn't its owner,
every team-org member in every ``LIVE_LEASES`` mode, and a personal org's
owner under ``all``. So does the owner of a personal org converted to a team
org, from their next request on.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager, asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import httpx
import pytest
from prisma.enums import OrgMemberStatus

from backend.api.features.orgs import team_db
from backend.api.features.store import db as store_db
from backend.api.request_path.conftest import (
    LOCK_WAIT,
    Account,
    Accounts,
    waiting_on,
)
from backend.blocks.agent import AgentExecutorBlock
from backend.data import request_slots, tenancy
from backend.data.db import prisma
from backend.data.round_trip_count import RoundTrips
from backend.util.json import SafeJson
from backend.util.settings import LiveLeaseMode

pytestmark = pytest.mark.asyncio(loop_scope="session")

CountRoundTrips = Callable[[], AbstractContextManager[RoundTrips]]
LIBRARY = "/api/library/agents"
# One statement takes the org-user, org and team locks.
TEAM_SCOPE_LOCK_STATEMENTS = 1
# What a locked read adds to the same read without locks: the transaction's
# start and commit, the lock statement and the membership read.
LOCKED_READ_EXTRA_ROUND_TRIPS = 4


async def _read(
    api: httpx.AsyncClient,
    round_trips: CountRoundTrips,
    headers: dict[str, str],
) -> RoundTrips:
    """Read the library, after a first read fills the per-process caches."""
    warm = await api.get(LIBRARY, headers=headers)
    assert warm.status_code == 200, warm.text
    with round_trips() as counted:
        response = await api.get(LIBRARY, headers=headers)
    assert response.status_code == 200, response.text
    return counted


@pytest.mark.parametrize("path", [LIBRARY, "/api/credits"])
async def test_a_personal_owner_takes_no_locks(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    path: str,
):
    """A resource read in the org's default team, and an org-level one."""
    me = await accounts.personal()
    warm = await api.get(path, headers=me.headers())
    assert warm.status_code == 200, warm.text

    with round_trips() as counted:
        response = await api.get(path, headers=me.headers())

    assert response.status_code == 200, response.text
    assert counted.lock_statements_on("tenancy") == 0, str(counted)
    assert counted.transactions == 0, str(counted)


async def test_a_personal_owners_read_that_locks_no_workflow_takes_no_request_slot(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
):
    """Every slot is held while the owner reads their library: a check that
    asked for one would be refused with 503 once the bound passed."""
    monkeypatch.setattr(request_slots, "LIVE_REQUEST_SLOT_WAIT_SECONDS", 0.2)
    me = await accounts.personal()
    await accounts.workflow(me)
    slots = request_slots.loop_request_slots()
    held = 0
    try:
        for _ in range(request_slots.LIVE_REQUEST_TRANSACTION_LIMIT):
            await slots.acquire()
            held += 1
        async with asyncio.timeout(10):
            response = await api.get(LIBRARY, headers=me.headers())
        assert response.status_code == 200, response.text
    finally:
        for _ in range(held):
            slots.release()


async def test_a_personal_owners_workflow_lock_waits_for_a_request_slot(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
):
    """A write that locks a workflow holds a transaction while its handler
    queries on other pooled connections, so it takes a request slot, as the
    request's own transaction would: with every slot held it waits, and once
    one comes free it is served. (The owner's library and graph views lock
    none: `workflow_view_test.py`.)"""
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    slots = request_slots.loop_request_slots()
    held = 0
    asked = asyncio.Event()
    take_slot = tenancy.request_slot

    @asynccontextmanager
    async def noticed_slot(*, bounded_wait: bool = False) -> AsyncIterator[None]:
        if held:
            asked.set()
        async with take_slot(bounded_wait=bounded_wait):
            yield

    monkeypatch.setattr(tenancy, "request_slot", noticed_slot)
    writing: asyncio.Task | None = None
    try:
        for _ in range(request_slots.LIVE_REQUEST_TRANSACTION_LIMIT):
            await slots.acquire()
            held += 1
        writing = asyncio.create_task(
            api.patch(
                f"{LIBRARY}/{workflow.library_agent_id}",
                headers=me.headers(),
                json={"is_favorite": False},
            )
        )
        async with asyncio.timeout(10):
            await asked.wait()
        assert not writing.done()
    finally:
        for _ in range(held):
            slots.release()
        held = 0
        if writing is not None:
            # Served once a slot is free, whatever happened above.
            async with asyncio.timeout(10):
                response = await writing
    assert response.status_code == 200, response.text


async def test_more_workflow_writes_at_once_than_the_pool_has_connections_are_served(
    api: httpx.AsyncClient,
    accounts: Accounts,
):
    """Each write holds its workflow-lock transaction while its handler takes
    another pooled connection. Taken without a slot, enough of them at once
    held every connection and waited on each other until the pool timed out;
    on slots, all of them are served."""
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    path = f"{LIBRARY}/{workflow.library_agent_id}"

    async with asyncio.timeout(60):
        responses = await asyncio.gather(
            *(
                api.patch(path, headers=me.headers(), json={"is_favorite": n % 2 == 0})
                for n in range(40)
            )
        )

    assert [r.status_code for r in responses] == [200] * 40, [
        r.text for r in responses if r.status_code != 200
    ][:3]


async def test_a_submission_and_the_workflow_it_runs_share_one_lock_transaction(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
):
    """Submitting a workflow to the Marketplace locks it and the workflow it
    runs, then checks each in a barrier of its own, nested in the last. The
    owner's request opened no transaction for its scope, so those barriers
    share the transaction the locks were taken in, and the submission writes
    in one more: two open at most, however many workflows it runs."""
    monkeypatch.setattr(store_db, "ensure_embedding", AsyncMock())
    me = await accounts.personal()
    await prisma.profile.create(
        data={
            "userId": me.user_id,
            "name": me.user_id,
            "username": me.user_id,
            "description": "",
            "links": [],
        }
    )
    runs = await accounts.workflow(me)
    submitted = await accounts.workflow(me)
    await prisma.agentnode.create(
        data={
            "agentGraphId": submitted.graph_id,
            "agentGraphVersion": 1,
            "agentBlockId": AgentExecutorBlock().id,
            "constantInput": SafeJson({"graph_id": runs.graph_id, "graph_version": 1}),
        }
    )
    try:
        with round_trips() as counted:
            response = await api.post(
                "/api/store/submissions",
                headers=me.headers(),
                json={
                    "graph_id": submitted.graph_id,
                    "graph_version": 1,
                    "slug": f"request-path-{uuid.uuid4().hex[:8]}",
                    "name": "Request path",
                    "sub_heading": "Runs another workflow",
                    "categories": ["research"],
                },
            )
    finally:
        await prisma.storelisting.delete_many(where={"owningUserId": me.user_id})

    assert response.status_code == 200, response.text
    made = str(counted)
    # Both workflows are locked, and nothing else is.
    assert counted.lock_statements_on("agent-graph") == 2, made
    assert counted.lock_statements == 2, made
    assert counted.transactions == 2, made
    assert counted.most_open_transactions == 2, made


async def test_a_team_org_members_workflow_write_locks_in_the_requests_own_transaction(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
):
    """A team-org member's write holds its scope's locks in a transaction of
    its own from its first barrier until its handler returns, so the workflow
    lock its handler takes joins it: one transaction, the scope's locks and
    the workflow's. (A read lets go of its scope's locks once checked, so its
    workflow lock is a transaction of its own: `team_org_read_test.py`.)
    Organizations on, so the member may act in the team org."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner = await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    workflow = await accounts.workflow(owner, org_id, team_id)
    path = f"{LIBRARY}/{workflow.library_agent_id}"
    headers = owner.headers(org_id=org_id, team_id=team_id)
    warm = await api.patch(path, headers=headers, json={"is_favorite": False})
    assert warm.status_code == 200, warm.text

    with round_trips() as counted:
        response = await api.patch(path, headers=headers, json={"is_favorite": True})

    assert response.status_code == 200, response.text
    made = str(counted)
    assert counted.lock_statements_on("tenancy") == TEAM_SCOPE_LOCK_STATEMENTS, made
    assert counted.lock_statements_on("agent-graph") == 1, made
    assert counted.lock_statements_on("unparsed") == 0, made
    assert counted.transactions == 1, made
    assert counted.most_open_transactions == 1, made


async def test_a_personal_owners_workspace_that_isnt_the_default_takes_the_locks(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
):
    """A workspace other than the default one can be archived, or left, so
    the owner's reads in it take the scope's locks; the same owner's reads in
    the default team and at the org's home take none. Organizations on, so
    the owner may act in the workspace."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    me = await accounts.personal()
    workspace = await accounts.team(me.org_id, me)
    await accounts.workflow(me)
    await accounts.workflow(me, team_id=workspace)

    in_default_team = await _read(api, round_trips, me.headers())
    in_workspace = await _read(api, round_trips, me.headers(team_id=workspace))
    # An org-level read names the workspace but is checked at the org's home,
    # which the same org membership proves.
    with round_trips() as at_home:
        response = await api.get("/api/credits", headers=me.headers(team_id=workspace))
    assert response.status_code == 200, response.text

    for unlocked in (in_default_team, at_home):
        assert unlocked.lock_statements_on("tenancy") == 0, str(unlocked)
        assert unlocked.transactions == 0, str(unlocked)
    made = str(in_workspace)
    assert (
        in_workspace.lock_statements_on("tenancy") == TEAM_SCOPE_LOCK_STATEMENTS
    ), made
    assert in_workspace.transactions == 1, made
    assert (
        in_workspace.total == in_default_team.total + LOCKED_READ_EXTRA_ROUND_TRIPS
    ), made


async def test_an_archive_of_a_personal_owners_workspace_holds_their_read_then_refuses_it(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
):
    """The archive takes the workspace's locks and deletes its memberships,
    then waits to commit. The owner's read in the workspace, already past its
    request context, waits for the archive's locks, and once the archive
    commits it reads the workspace as it is then: archived, so the read is
    refused."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    me = await accounts.personal()
    workspace = await accounts.team(me.org_id, me)
    archived, commit = asyncio.Event(), asyncio.Event()
    revoke_keys = team_db.revoke_api_keys

    async def revoke_keys_then_wait(tx, where) -> None:
        # The archive's last step, inside its transaction.
        await revoke_keys(tx, where)
        archived.set()
        await commit.wait()

    monkeypatch.setattr(team_db, "revoke_api_keys", revoke_keys_then_wait)
    archive = asyncio.create_task(
        team_db.delete_team(workspace, org_id=me.org_id, actor_user_id=me.user_id)
    )
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await archived.wait()
        reading = asyncio.create_task(
            api.get(LIBRARY, headers=me.headers(team_id=workspace))
        )
        # Done once the read is waiting for one of the archive's locks.
        waiting = asyncio.create_task(
            waiting_on(
                [
                    f"tenancy:org-user:{me.org_id}:{me.user_id}",
                    f"tenancy:org:{me.org_id}",
                    f"tenancy:team:{workspace}",
                ]
            )
        )
        try:
            done, _ = await asyncio.wait(
                {reading, waiting}, return_when=asyncio.FIRST_COMPLETED
            )
            assert waiting in done, "the read didn't wait for the archive's locks"
        finally:
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)
            commit.set()
            await archive
            async with asyncio.timeout(LOCK_WAIT):
                response = await reading
    finally:
        commit.set()
        await archive

    assert response.status_code == 403, response.text


async def _suspended(accounts: Accounts, me: Account) -> dict[str, str]:
    await prisma.orgmember.update(
        where={"orgId_userId": {"orgId": me.org_id, "userId": me.user_id}},
        data={"status": OrgMemberStatus.SUSPENDED},
    )
    return {}


async def _org_deleted(accounts: Accounts, me: Account) -> dict[str, str]:
    await prisma.organization.update(
        where={"id": me.org_id}, data={"deletedAt": datetime.now(timezone.utc)}
    )
    return {}


async def _someone_elses_personal_org(
    accounts: Accounts, me: Account
) -> dict[str, str]:
    other = await accounts.personal()
    return {"org_id": other.org_id, "team_id": other.team_id}


async def _a_team_that_isnt_the_default(
    accounts: Accounts, me: Account
) -> dict[str, str]:
    return {"team_id": await accounts.team(me.org_id, me)}


@pytest.mark.parametrize(
    "refusal",
    [
        _suspended,
        _org_deleted,
        _someone_elses_personal_org,
        _a_team_that_isnt_the_default,
    ],
    ids=[
        "a suspended membership",
        "a deleted org",
        "someone else's personal org",
        "a team that isn't the default",
    ],
)
async def test_a_personal_owner_is_still_checked_on_every_request(
    api: httpx.AsyncClient, accounts: Accounts, refusal
):
    """Each is refused although the account's earlier request was served:
    the request context checks the membership on every request."""
    me = await accounts.personal()
    served = await api.get(LIBRARY, headers=me.headers())
    assert served.status_code == 200, served.text

    scope = await refusal(accounts, me)
    response = await api.get(LIBRARY, headers=me.headers(**scope))

    assert response.status_code == 403, response.text


async def test_under_all_a_personal_owner_takes_the_locks(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    set_live_leases,
):
    set_live_leases(LiveLeaseMode.ALL)
    me = await accounts.personal()

    counted = await _read(api, round_trips, me.headers())

    assert counted.lock_statements_on("tenancy") > 0, str(counted)
    assert counted.transactions == 1, str(counted)


async def test_after_a_conversion_the_owners_next_request_takes_the_locks(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
):
    """Organizations on, so the request may act in the org once it is a team
    org."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    me = await accounts.personal()
    before = await _read(api, round_trips, me.headers())
    assert before.lock_statements_on("tenancy") == 0, str(before)

    await accounts.convert(me)
    after = await _read(api, round_trips, me.headers())

    assert after.lock_statements_on("tenancy") > 0, str(after)


async def test_a_member_of_a_personal_org_who_isnt_its_owner_takes_the_locks(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, me = await accounts.personal(), await accounts.personal()
    await accounts.join(me, owner.org_id, owner.team_id)

    counted = await _read(
        api, round_trips, me.headers(org_id=owner.org_id, team_id=owner.team_id)
    )

    assert counted.lock_statements_on("tenancy") > 0, str(counted)


@pytest.mark.parametrize("mode", [LiveLeaseMode.OFF, LiveLeaseMode.TEAM_ORGS])
async def test_a_team_org_member_takes_the_locks_in_every_mode(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
    set_live_leases,
    mode: LiveLeaseMode,
):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    set_live_leases(mode)
    owner, me = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)

    counted = await _read(api, round_trips, me.headers(org_id=org_id, team_id=team_id))

    assert counted.lock_statements_on("tenancy") > 0, str(counted)
