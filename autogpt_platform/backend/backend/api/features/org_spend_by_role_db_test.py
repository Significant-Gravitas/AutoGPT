"""Each person sees the charges relevant to them; real database, real app.

A team organization with two teams, Alpha and Beta, and seven people: its
owner, an admin, a billing manager, Alpha's admin (also a plain member of
Beta), a member of each team, and Beta's billing manager. Four of them ran a
workflow: the two members and Alpha's admin in their teams (Alpha's two at
the same moment), the admin at the organization's home. Through the app's
credit history and spend routes, with its real organization checks:

- a member sees only their own charges, with what each was for;
- Alpha's admin sees Alpha's, per person, and their own, but nothing of Beta's;
- Beta's billing manager sees Beta's money, but not what any charge was for;
- the owner and the admin see every charge, by team and person, with totals;
- the billing manager sees every charge's money and the same totals, but not
  what any charge was for, except their own;
- every page of the history holds charges no other page does;
- a team role change waits for a request that read the role before it (and
  the check that sees it wait counts no wait for another lock);
- only its owner reads a personal organization's wallet;
- a member removed from the organization is refused on their next request,
  and goes by a name they gave, never their email;
- a charge links to a run only for a reader who may open that run.

Outside ``orgs/``, whose conftest stubs ``server`` and the live tenancy checks
these tests read for real.
"""

import asyncio
import base64
import json
import uuid
from collections.abc import AsyncIterator, Collection
from datetime import datetime, timedelta, timezone

import httpx
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.enums import AgentExecutionStatus, CreditTransactionType, OwnerType
from pydantic import BaseModel

from backend.api.features.library._add_to_library import library_scope_key
from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import member_removal, team_db
from backend.api.rest_api import app
from backend.data import credit
from backend.data import execution as execution_db
from backend.data import spend_view
from backend.data.db import prisma as database
from backend.data.db import query_raw_with_schema
from backend.data.user import get_or_create_user
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer

STEP = "AITextGeneratorBlock"


class Person(BaseModel):
    user_id: str
    email: str
    name: str


class Charge(BaseModel):
    """One person's run and what it cost: a step and the run's fee."""

    run: str
    graph: str
    workflow: str
    person: str
    team: str | None
    amount: int


class World(BaseModel):
    org: str
    alpha: str
    beta: str
    people: dict[str, Person]
    charges: dict[str, Charge]

    def charge_of(self, who: str) -> Charge:
        return self.charges[who]


@pytest.fixture(autouse=True)
def organizations_and_credits_on(monkeypatch):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)


@pytest_asyncio.fixture(loop_scope="session")
async def client(server: SpinTestServer) -> AsyncIterator[httpx.AsyncClient]:
    # Restored, not cleared: the session's SpinTestServer keeps its own
    # get_user_id override on this app.
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest_asyncio.fixture(loop_scope="session")
async def world(server: SpinTestServer) -> AsyncIterator[World]:
    people = {
        role: await _person(role)
        for role in (
            "owner",
            "admin",
            "billing",
            "alpha_admin",
            "alpha_member",
            "beta_member",
            "beta_billing",
        )
    }
    ids = {role: person.user_id for role, person in people.items()}
    org = await orgs_db.create_org("Spend by role", f"spend-{_hex()}", ids["owner"])
    try:
        await orgs_db.add_org_member(org.id, ids["admin"], is_admin=True)
        await orgs_db.add_org_member(org.id, ids["billing"], is_billing_manager=True)
        for role in ("alpha_admin", "alpha_member", "beta_member", "beta_billing"):
            await orgs_db.add_org_member(org.id, ids[role])
        alpha = await team_db.create_team(org.id, "Alpha", ids["owner"])
        beta = await team_db.create_team(org.id, "Beta", ids["owner"])
        await team_db.add_team_member(
            alpha.id, ids["alpha_admin"], org.id, is_admin=True
        )
        await team_db.add_team_member(alpha.id, ids["alpha_member"], org.id)
        await team_db.add_team_member(beta.id, ids["alpha_admin"], org.id)
        await team_db.add_team_member(beta.id, ids["beta_member"], org.id)
        await team_db.add_team_member(
            beta.id, ids["beta_billing"], org.id, is_billing_manager=True
        )
        graphs = {
            "alpha": await _workflow(org.id, alpha.id, "Alpha notes"),
            "beta": await _workflow(org.id, beta.id, "Beta digest"),
            "home": await _workflow(org.id, None, "Company report"),
        }
        start = datetime.now(timezone.utc) - timedelta(minutes=10)
        charges: dict[str, Charge] = {}
        # Alpha's two charges share their moment, so a page boundary between
        # them is told apart by its key alone.
        for role, graph, team, amount, seconds in [
            ("alpha_member", "alpha", alpha.id, 30, 0),
            ("alpha_admin", "alpha", alpha.id, 20, 0),
            ("beta_member", "beta", beta.id, 40, 1),
            ("admin", "home", None, 10, 2),
        ]:
            graph_id, workflow = graphs[graph]
            charges[role] = await _charged_run(
                org.id,
                team,
                ids[role],
                graph_id,
                workflow,
                amount,
                start + timedelta(seconds=seconds),
            )
        await prisma.models.OrgCreditTransaction.prisma().create(
            data={
                "orgId": org.id,
                "transactionKey": f"grant-{_hex()}",
                "createdAt": start - timedelta(minutes=1),
                "amount": 1000,
                "type": CreditTransactionType.GRANT,
            }
        )
        yield World(
            org=org.id,
            alpha=alpha.id,
            beta=beta.id,
            people=people,
            charges=charges,
        )
    finally:
        await _clean_up(list(ids.values()), org.id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_member_sees_only_their_own_charges(
    client: httpx.AsyncClient, world: World
):
    history = await _history(client, world, "alpha_member")
    own = world.charge_of("alpha_member")

    assert history["view"] == "own"
    (item,) = history["transactions"]
    assert item["usage_execution_id"] == own.run
    assert item["agent_name"] == "Alpha notes"
    assert item["initiated_by_you"] is True
    assert item["team_name"] == "Alpha"
    assert item["details_hidden"] is False
    assert STEP in [charge["block_name"] for charge in item["charges"]]
    # Their own run, which they open from here.
    assert item["execution_available"] is True
    assert item["library_agent_id"]

    spend = await _spend(client, world, "alpha_member")
    assert spend["view"] == "own"
    assert _totals(spend, world) == {("Alpha", "alpha_member"): 30}
    assert spend["total_spent"] == 30


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_admin_sees_their_teams_charges_but_not_another_teams(
    client: httpx.AsyncClient, world: World
):
    history = await _history(client, world, "alpha_admin")

    assert history["view"] == "teams"
    by_run = {item["usage_execution_id"]: item for item in history["transactions"]}
    alpha_member = world.charge_of("alpha_member")
    assert set(by_run) == {alpha_member.run, world.charge_of("alpha_admin").run}
    teammate = by_run[alpha_member.run]
    assert teammate["initiated_by_name"] == world.people["alpha_member"].name
    assert teammate["initiated_by_you"] is False
    assert teammate["agent_name"] == "Alpha notes"
    assert STEP in [charge["block_name"] for charge in teammate["charges"]]
    assert teammate["details_hidden"] is False
    # Beta's charge, though Alpha's admin is a member of Beta, and the admin's
    # at the organization's home, are not theirs to see.
    body = json.dumps(history)
    assert world.charge_of("beta_member").run not in body
    assert world.charge_of("admin").run not in body

    spend = await _spend(client, world, "alpha_admin")
    assert spend["view"] == "teams"
    assert _totals(spend, world) == {
        ("Alpha", "alpha_member"): 30,
        ("Alpha", "alpha_admin"): 20,
    }
    (alpha,) = spend["teams"]
    assert alpha["includes_everyone"] is True
    assert alpha["total_spent"] == 50


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("role", ["admin", "owner"])
async def test_the_owner_and_an_admin_see_every_charge_with_team_and_person_totals(
    client: httpx.AsyncClient, world: World, role: str
):
    history = await _history(client, world, role)

    assert history["view"] == "org"
    usage = [i for i in history["transactions"] if i["transaction_type"] == "USAGE"]
    assert {item["usage_execution_id"] for item in usage} == {
        charge.run for charge in world.charges.values()
    }
    assert all(not item["details_hidden"] for item in usage)
    assert {item["agent_name"] for item in usage} == {
        "Alpha notes",
        "Beta digest",
        "Company report",
    }
    assert [i["amount"] for i in history["transactions"] if i["amount"] > 0] == [1000]

    spend = await _spend(client, world, role)
    assert spend["view"] == "org"
    assert _totals(spend, world) == _every_total()
    assert [(team["team_name"], team["total_spent"]) for team in spend["teams"]] == [
        ("Alpha", 50),
        ("Beta", 40),
        (None, 10),
    ]
    assert spend["total_spent"] == 100


@pytest.mark.asyncio(loop_scope="session")
async def test_a_billing_manager_gets_every_charges_money_but_not_what_it_was_for(
    client: httpx.AsyncClient, world: World
):
    spend = await _spend(client, world, "billing")
    assert spend["view"] == "billing"
    assert _totals(spend, world) == _every_total()
    assert spend["total_spent"] == 100

    history = await _history(client, world, "billing")
    assert history["view"] == "billing"
    usage = [i for i in history["transactions"] if i["transaction_type"] == "USAGE"]
    assert sorted(-item["amount"] for item in usage) == [10, 20, 30, 40]
    assert {item["initiated_by_name"] for item in usage} == {
        world.people[role].name for role in world.charges
    }
    assert {item["team_name"] for item in usage} == {"Alpha", "Beta", None}
    for item in usage:
        assert item["details_hidden"] is True
        assert item["agent_name"] is None
        assert item["usage_graph_id"] is None
        assert item["usage_execution_id"] is None
        assert item["execution_available"] is False
    _assert_names_nothing_of(history, world.charges.values())
    paged = await _history(client, world, "billing", transaction_count_limit=1)
    _assert_names_nothing_of(paged, world.charges.values())


@pytest.mark.asyncio(loop_scope="session")
async def test_a_billing_manager_sees_their_own_charge_in_full_with_nothing_to_open(
    client: httpx.AsyncClient, world: World
):
    """From work of theirs before the role, say. Their role opens none of the
    organization's workflows or runs, so the charge links to neither."""
    home = world.charge_of("admin")
    own = await _charged_run(
        world.org,
        None,
        world.people["billing"].user_id,
        home.graph,
        home.workflow,
        5,
        datetime.now(timezone.utc) - timedelta(minutes=1),
    )

    history = await _history(client, world, "billing")

    by_you = [item for item in history["transactions"] if item["initiated_by_you"]]
    (item,) = by_you
    assert item["details_hidden"] is False
    assert item["usage_execution_id"] == own.run
    assert item["agent_name"] == "Company report"
    assert STEP in [charge["block_name"] for charge in item["charges"]]
    assert item["library_agent_id"] is None
    assert item["execution_available"] is False
    # Everyone else's stays money only.
    assert all(
        other["details_hidden"]
        for other in history["transactions"]
        if other["transaction_type"] == "USAGE" and not other["initiated_by_you"]
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_billing_manager_gets_the_teams_money_but_not_what_it_was_for(
    client: httpx.AsyncClient, world: World
):
    history = await _history(client, world, "beta_billing")

    assert history["view"] == "teams"
    (item,) = history["transactions"]
    assert -item["amount"] == world.charge_of("beta_member").amount
    assert item["initiated_by_name"] == world.people["beta_member"].name
    assert item["team_name"] == "Beta"
    assert item["details_hidden"] is True
    assert item["agent_name"] is None
    _assert_names_nothing_of(history, world.charges.values())

    spend = await _spend(client, world, "beta_billing")
    assert spend["view"] == "teams"
    assert _totals(spend, world) == {("Beta", "beta_member"): 40}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("role", ["owner", "billing", "alpha_admin"])
async def test_paging_one_charge_at_a_time_shows_each_charge_once(
    client: httpx.AsyncClient, world: World, role: str
):
    whole = await _history(client, world, role)
    ids = [item["id"] for item in whole["transactions"]]
    assert whole["next_cursor"] is None

    paged: list[str] = []
    cursor: str | None = None
    for _ in range(len(ids) + 1):
        params: dict[str, object] = {"transaction_count_limit": 1}
        if cursor:
            params["cursor"] = cursor
        page = await _history(client, world, role, **params)
        paged += [item["id"] for item in page["transactions"]]
        cursor = page["next_cursor"]
        if cursor is None:
            break

    assert cursor is None
    assert paged == ids
    assert len(set(paged)) == len(paged)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_role_change_waits_for_a_request_that_read_the_role(
    client: httpx.AsyncClient, world: World, mocker
):
    """The team roles a view comes from are read under the organization's
    locks, which every team role change takes: demoting Alpha's admin waits
    for the request that read them as Alpha's admin to finish with them."""
    read = asyncio.Event()
    release = asyncio.Event()
    read_memberships = spend_view.live_team_memberships

    async def read_then_hold(user_id: str, organization_id: str):
        memberships = await read_memberships(user_id, organization_id)
        read.set()
        await release.wait()
        return memberships

    mocker.patch.object(spend_view, "live_team_memberships", read_then_hold)
    request = asyncio.create_task(_history(client, world, "alpha_admin"))
    demotion: asyncio.Task[object] | None = None
    try:
        async with asyncio.timeout(30):
            await read.wait()
        demotion = asyncio.create_task(
            team_db.update_team_member(
                world.alpha,
                world.people["alpha_admin"].user_id,
                is_admin=False,
                is_billing_manager=None,
                org_id=world.org,
                requesting_user_id=world.people["owner"].user_id,
            )
        )
        waits = await _waits_for_a_lock_held_shared(
            demotion, _locks_of(world, "alpha_admin")
        )
        assert (
            waits and not demotion.done()
        ), "the role changed under a view read from it"
    finally:
        # The request first: it holds what the demotion waits for.
        release.set()
        await _settled(request)
        if demotion is not None:
            await _settled(demotion)
    assert request.result()["view"] == "teams"
    assert demotion.result()
    assert (await _history(client, world, "alpha_admin"))["view"] == "own"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "held_shared, listed, counted",
    [(True, True, True), (True, False, False), (False, True, False)],
    ids=[
        "a-listed-lock-held-shared",
        "another-lock-held-shared",
        "a-listed-lock-held-exclusively",
    ],
)
async def test_the_race_tests_lock_check_counts_only_a_wait_on_a_shared_holder(
    server: SpinTestServer, held_shared: bool, listed: bool, counted: bool
):
    """The race test goes on once a connection waits for one of the
    request's locks while the request holds it shared. Here one connection
    holds a lock and another waits for it exclusively. The check counts that
    wait only when the lock is one it was given and its holder holds it
    shared: a wait for another lock fails the key filter alone, and a wait
    behind an exclusive holder fails the shared-holder join alone."""
    key = f"race-check-{_hex()}"
    held, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        async with database.tx(timeout=timedelta(seconds=90)) as tx:
            await tx.execute_raw(_TAKE_SHARED_LOCK if held_shared else _TAKE_LOCK, key)
            held.set()
            await release.wait()

    async def wait_behind() -> None:
        async with database.tx(timeout=timedelta(seconds=90)) as tx:
            await tx.execute_raw(_TAKE_LOCK, key)

    holder = asyncio.create_task(hold())
    waiter: asyncio.Task[object] | None = None
    checking: asyncio.Task[object] | None = None
    try:
        async with asyncio.timeout(30):
            await held.wait()
        waiter = asyncio.create_task(wait_behind())
        assert await _waits_for_lock(waiter, key), "the waiter never waited"
        checking = asyncio.create_task(asyncio.sleep(1))
        keys = [key] if listed else [f"tenancy:org:{_hex()}"]
        assert await _waits_for_a_lock_held_shared(checking, keys) is counted
    finally:
        release.set()
        await _settled(holder)
        if waiter is not None:
            await _settled(waiter)
        if checking is not None:
            await _settled(checking)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_removed_member_is_refused_on_their_next_request(
    client: httpx.AsyncClient, world: World
):
    assert (await _history(client, world, "beta_member"))["view"] == "own"

    await member_removal.remove_org_member(
        world.org,
        world.people["beta_member"].user_id,
        requesting_user_id=world.people["owner"].user_id,
    )

    for url in ("/api/credits/transactions", f"/api/orgs/{world.org}/spend"):
        refused = await _as(client, world, "beta_member", "GET", url)
        assert refused.status_code == 403, refused.text
    # Their charge stays in the organization's books, under a name they gave.
    former = world.people["beta_member"]
    assert _names_of(await _history(client, world, "owner"), former) == {former.name}
    # Without one, under nothing that identifies them: never their email,
    # which only the organization's current members' lists show.
    await prisma.models.User.prisma().update(
        where={"id": former.user_id}, data={"name": None}
    )
    owners = await _history(client, world, "owner")
    assert world.charge_of("beta_member").run in json.dumps(owners)
    assert _names_of(owners, former) == {None}
    spend = await _spend(client, world, "owner")
    for answer in (owners, spend):
        assert former.email not in json.dumps(answer)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_charge_links_only_to_a_run_its_reader_may_open(
    client: httpx.AsyncClient, world: World
):
    linked: dict[str, set[str]] = {}
    for role in world.people:
        history = await _history(client, world, role)
        runs = set()
        for item in history["transactions"]:
            if item["execution_available"] and item["usage_execution_id"]:
                runs.add(item["usage_execution_id"])
            runs |= {
                related["execution_id"]
                for related in item["related_executions"]
                if related["execution_available"]
            }
        for run in runs:
            opened = await execution_db.get_graph_execution_meta(
                world.people[role].user_id, run, organization_id=world.org
            )
            assert opened is not None, f"{role} is linked to a run they can't open"
        linked[role] = runs
    # Each runner reads a link to their own run, and nobody else's.
    assert linked == {
        role: ({world.charges[role].run} if role in world.charges else set())
        for role in world.people
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_only_its_owner_reads_a_personal_wallets_history(
    client: httpx.AsyncClient, world: World
):
    """A personal organization has one member, its owner, and its wallet is
    the owner's own. Someone else listed as a member there anyway is refused
    its history, rather than reading the owner's."""
    owner, other = world.people["alpha_member"], world.people["beta_member"]
    home = await prisma.models.OrgMember.prisma().find_first(
        where={
            "userId": owner.user_id,
            "isOwner": True,
            "Org": {"is": {"isPersonal": True}},
        }
    )
    assert home is not None
    key = f"personal-{_hex()}"
    await prisma.models.CreditTransaction.prisma().create(
        data={
            "userId": owner.user_id,
            "transactionKey": key,
            "amount": 77,
            "type": CreditTransactionType.GRANT,
        }
    )
    await prisma.models.OrgMember.prisma().create(
        data={"orgId": home.orgId, "userId": other.user_id}
    )

    url = "/api/credits/transactions"
    refused = await _as(client, world, "beta_member", "GET", url, org=home.orgId)
    assert refused.status_code == 403, refused.text
    assert key not in refused.text
    mine = await _as(client, world, "alpha_member", "GET", url, org=home.orgId)
    assert mine.status_code == 200, mine.text
    assert key in mine.text


def _locks_of(world: World, role: str) -> list[str]:
    """The live-tenancy locks a request of *role*'s holds shared while it reads
    the organization's charges (`tenancy._lock_live_scope`): their membership
    and the organization. A role change takes both exclusively."""
    person = world.people[role].user_id
    return [f"tenancy:org-user:{world.org}:{person}", f"tenancy:org:{world.org}"]


async def _waits_for_a_lock_held_shared(
    task: asyncio.Task[object], keys: list[str]
) -> bool:
    """True once a connection waits for the exclusive side of one of *keys*'
    advisory locks while another connection (the request's) holds it shared,
    as long as *task* runs; False if *task* finishes first. A wait for any
    other lock in the database doesn't count."""
    async with asyncio.timeout(30):
        while not task.done():
            rows = await query_raw_with_schema(
                """
                SELECT count(*)::int AS waiting
                FROM pg_locks waiter
                JOIN pg_database d ON d.oid = waiter.database
                JOIN pg_locks holder
                  ON holder.locktype = 'advisory' AND holder.granted
                 AND holder.mode = 'ShareLock' AND holder.pid <> waiter.pid
                 AND holder.database = waiter.database
                 AND holder.classid = waiter.classid
                 AND holder.objid = waiter.objid
                 AND holder.objsubid = waiter.objsubid
                WHERE waiter.locktype = 'advisory' AND NOT waiter.granted
                  AND waiter.mode = 'ExclusiveLock' AND waiter.objsubid = 1
                  AND d.datname = current_database()
                  AND EXISTS (
                      SELECT 1 FROM unnest($1::text[]) AS key
                      WHERE waiter.classid::bigint
                              = (hashtextextended(key, 0) >> 32) & 4294967295
                        AND waiter.objid::bigint
                              = hashtextextended(key, 0) & 4294967295)
                """,
                keys,
            )
            if rows[0]["waiting"]:
                return True
            await asyncio.sleep(0.05)
    return False


_TAKE_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))"
_TAKE_SHARED_LOCK = "SELECT pg_advisory_xact_lock_shared(hashtextextended($1, 0))"


async def _waits_for_lock(task: asyncio.Task[object], key: str) -> bool:
    """True once some connection waits for *key*'s advisory lock while *task*
    runs; False if *task* finishes first."""
    async with asyncio.timeout(30):
        while not task.done():
            rows = await query_raw_with_schema(
                """
                SELECT count(*)::int AS waiting FROM pg_locks l
                WHERE l.locktype = 'advisory' AND NOT l.granted
                  AND l.classid::bigint = (hashtextextended($1, 0) >> 32) & 4294967295
                  AND l.objid::bigint = hashtextextended($1, 0) & 4294967295
                """,
                key,
            )
            if rows[0]["waiting"]:
                return True
            await asyncio.sleep(0.05)
    return False


async def _settled(task: asyncio.Task[object]) -> None:
    """Wait for *task* to finish, and cancel it if it hasn't within 30 s, so
    the test leaves nothing running. Its outcome stays on the task."""
    try:
        async with asyncio.timeout(30):
            await asyncio.wait({task})
    except TimeoutError:
        task.cancel()
        await asyncio.wait({task})


def _assert_names_nothing_of(history: dict, charges: Collection[Charge]) -> None:
    """Nothing in *history* names a workflow, a step or a run of *charges*:
    not the items' own ids, nor the cursor that pages on from one of them."""
    texts = [json.dumps(history)]
    if history["next_cursor"]:
        texts.append(base64.urlsafe_b64decode(history["next_cursor"] + "==").decode())
    for text in texts:
        for charge in charges:
            assert charge.run not in text
            assert charge.graph not in text
            assert charge.workflow not in text
        assert STEP not in text


def _names_of(history: dict, person: Person) -> set[str | None]:
    return {
        item["initiated_by_name"]
        for item in history["transactions"]
        if item["initiated_by_user_id"] == person.user_id
    }


def _every_total() -> dict[tuple[str | None, str], int]:
    return {
        ("Alpha", "alpha_member"): 30,
        ("Alpha", "alpha_admin"): 20,
        ("Beta", "beta_member"): 40,
        (None, "admin"): 10,
    }


def _totals(spend: dict, world: World) -> dict[tuple[str | None, str], int]:
    """Each person's total in each team, by role."""
    roles = {person.user_id: role for role, person in world.people.items()}
    return {
        (team["team_name"], roles[person["user_id"]]): person["total_spent"]
        for team in spend["teams"]
        for person in team["people"]
    }


async def _history(
    client: httpx.AsyncClient, world: World, role: str, **params: object
) -> dict:
    response = await _as(
        client, world, role, "GET", "/api/credits/transactions", params=params
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _spend(client: httpx.AsyncClient, world: World, role: str) -> dict:
    response = await _as(client, world, role, "GET", f"/api/orgs/{world.org}/spend")
    assert response.status_code == 200, response.text
    return response.json()


async def _as(
    client: httpx.AsyncClient,
    world: World,
    role: str,
    method: str,
    url: str,
    org: str | None = None,
    **kwargs,
) -> httpx.Response:
    person = world.people[role]
    payload = {"sub": person.user_id, "role": "user", "email": person.email}
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_user_id] = lambda: person.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: person.user_id
    headers = {"X-Org-Id": org or world.org}
    return await client.request(method, url, headers=headers, **kwargs)


async def _workflow(org: str, team: str | None, name: str) -> tuple[str, str]:
    """A workflow owned by *team*, or by the organization at its home, with
    the one Library entry its owner keeps."""
    owner_type = OwnerType.TEAM if team else OwnerType.ORG
    graph = await prisma.models.AgentGraph.prisma().create(
        data={
            "ownerType": owner_type,
            "name": name,
            "organizationId": org,
            "teamId": team,
        }
    )
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "ownerType": owner_type,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": True,
            "organizationId": org,
            "teamId": team,
            "scopeKey": library_scope_key(org, team),
        }
    )
    return graph.id, name


async def _charged_run(
    org: str,
    team: str | None,
    user_id: str,
    graph_id: str,
    workflow: str,
    amount: int,
    when: datetime,
) -> Charge:
    """A finished run of *user_id*'s and its charges: a step costing all but
    one credit of *amount*, and a one-credit fee, as the executor books them."""
    run = await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "userId": user_id,
            "organizationId": org,
            "teamId": team,
            "visibility": "PRIVATE",
            "executionStatus": AgentExecutionStatus.COMPLETED,
            "startedAt": when,
            "endedAt": when,
        }
    )
    for key, cost, metadata in [
        (
            "step",
            amount - 1,
            {"node_exec_id": f"node-{_hex()}", "block": STEP, "block_id": "b"},
        ),
        ("fee", 1, {"input": {"charge": "Execution Cost"}}),
    ]:
        await prisma.models.OrgCreditTransaction.prisma().create(
            data={
                "orgId": org,
                "transactionKey": f"{key}-{_hex()}",
                "createdAt": when,
                "amount": -cost,
                "type": CreditTransactionType.USAGE,
                "initiatedByUserId": user_id,
                "teamId": team,
                "metadata": SafeJson(
                    {"graph_exec_id": run.id, "graph_id": graph_id, **metadata}
                ),
            }
        )
    return Charge(
        run=run.id,
        graph=graph_id,
        workflow=workflow,
        person=user_id,
        team=team,
        amount=amount,
    )


async def _clean_up(users: list[str], org: str) -> None:
    memberships = await prisma.models.OrgMember.prisma().find_many(
        where={"userId": {"in": users}}
    )
    orgs = sorted({membership.orgId for membership in memberships} | {org})
    # The ledger keeps its organization, so it goes first; runs go with their
    # people, the workflows and their entries with the organization.
    await prisma.models.OrgCreditTransaction.prisma().delete_many(
        where={"orgId": {"in": orgs}}
    )
    await prisma.models.CreditTransaction.prisma().delete_many(
        where={"userId": {"in": users}}
    )
    await prisma.models.User.prisma().delete_many(where={"id": {"in": users}})
    await prisma.models.LibraryAgent.prisma().delete_many(
        where={"organizationId": {"in": orgs}}
    )
    await prisma.models.AgentGraph.prisma().delete_many(
        where={"organizationId": {"in": orgs}}
    )
    await prisma.models.Organization.prisma().delete_many(where={"id": {"in": orgs}})


async def _person(role: str) -> Person:
    email = f"spend-{role.replace('_', '-')}-{_hex()}@example.com"
    user = await get_or_create_user({"sub": str(uuid.uuid4()), "email": email})
    name = role.replace("_", " ").title()
    await prisma.models.User.prisma().update(where={"id": user.id}, data={"name": name})
    return Person(user_id=user.id, email=email, name=name)


def _hex() -> str:
    return uuid.uuid4().hex[:12]
