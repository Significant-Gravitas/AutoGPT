"""Each person sees the charges relevant to them; real database, real app.

A team organization with two teams, Alpha and Beta, and six people: its owner,
an admin, a billing manager, Alpha's admin (also a plain member of Beta), and
a member of each team. Four of them ran a workflow: the two members and
Alpha's admin in their teams, the admin at the organization's home. Through
the app's credit history and spend routes, with its real organization checks:

- a member sees only their own charges, with what each was for;
- Alpha's admin sees Alpha's, per person, and their own, but nothing of Beta's;
- the owner and the admin see every charge, by team and person, with totals;
- the billing manager sees every charge's money and the same totals, but not
  what any charge was for;
- a member removed from the organization is refused on their next request;
- a charge links to a run only for a reader who may open that run.

Outside ``orgs/``, whose conftest stubs ``server`` and the live tenancy checks
these tests read for real.
"""

import base64
import json
import uuid
from collections.abc import AsyncIterator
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
        )
    }
    ids = {role: person.user_id for role, person in people.items()}
    org = await orgs_db.create_org("Spend by role", f"spend-{_hex()}", ids["owner"])
    try:
        await orgs_db.add_org_member(org.id, ids["admin"], is_admin=True)
        await orgs_db.add_org_member(org.id, ids["billing"], is_billing_manager=True)
        for role in ("alpha_admin", "alpha_member", "beta_member"):
            await orgs_db.add_org_member(org.id, ids[role])
        alpha = await team_db.create_team(org.id, "Alpha", ids["owner"])
        beta = await team_db.create_team(org.id, "Beta", ids["owner"])
        await team_db.add_team_member(
            alpha.id, ids["alpha_admin"], org.id, is_admin=True
        )
        await team_db.add_team_member(alpha.id, ids["alpha_member"], org.id)
        await team_db.add_team_member(beta.id, ids["alpha_admin"], org.id)
        await team_db.add_team_member(beta.id, ids["beta_member"], org.id)
        graphs = {
            "alpha": await _workflow(org.id, alpha.id, "Alpha notes"),
            "beta": await _workflow(org.id, beta.id, "Beta digest"),
            "home": await _workflow(org.id, None, "Company report"),
        }
        start = datetime.now(timezone.utc) - timedelta(minutes=10)
        charges: dict[str, Charge] = {}
        for index, (role, graph, team, amount) in enumerate(
            [
                ("alpha_member", "alpha", alpha.id, 30),
                ("alpha_admin", "alpha", alpha.id, 20),
                ("beta_member", "beta", beta.id, 40),
                ("admin", "home", None, 10),
            ]
        ):
            graph_id, workflow = graphs[graph]
            charges[role] = await _charged_run(
                org.id,
                team,
                ids[role],
                graph_id,
                workflow,
                amount,
                start + timedelta(seconds=index),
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
    # Nothing anywhere in the answer names a workflow, a step or a run: not
    # the items' own ids, nor the cursor that pages on from one of them.
    paged = await _history(client, world, "billing", transaction_count_limit=1)
    cursor = base64.urlsafe_b64decode(paged["next_cursor"] + "==").decode()
    for text in (json.dumps(history), json.dumps(paged), cursor):
        for charge in world.charges.values():
            assert charge.run not in text
            assert charge.graph not in text
            assert charge.workflow not in text
        assert STEP not in text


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
    # Their charge stays in the organization's books.
    owners = await _history(client, world, "owner")
    assert world.charge_of("beta_member").run in json.dumps(owners)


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
    **kwargs,
) -> httpx.Response:
    person = world.people[role]
    payload = {"sub": person.user_id, "role": "user", "email": person.email}
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_user_id] = lambda: person.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: person.user_id
    return await client.request(method, url, headers={"X-Org-Id": world.org}, **kwargs)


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
