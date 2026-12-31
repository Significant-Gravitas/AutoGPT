"""A teammate's own library entry, where another member still meets it: looked up by its
workflow, to look at and to copy. It shows the workflow and nothing of what the teammate
did with it. Nothing else names or links it: not Home, and not the list of charges. End to
end through the real app and Postgres."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import pytest_asyncio
from prisma.enums import AgentExecutionStatus, CreditTransactionType
from pydantic import BaseModel

from backend.api.features.library import db as library_db
from backend.api.request_path.conftest import Account, Accounts
from backend.data import credit
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

LONG_AGO = datetime(2026, 1, 2, tzinfo=UTC)


class Pair(BaseModel):
    ann: Account
    ben: Account
    org_id: str
    team_id: str
    graph_id: str
    entry_id: str
    folder_id: str

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.team_id)


@pytest.fixture(autouse=True)
def organizations_and_credits_on(
    monkeypatch: pytest.MonkeyPatch, no_schedules: None
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)


@pytest_asyncio.fixture(loop_scope="session")
async def pair(accounts: Accounts) -> Any:
    """Ann's own workflow in a team she is in with Ben, as saved before the team owned
    new work, in a folder of hers."""
    ann, ben = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(ann)
    await accounts.join(ben, org_id, team_id)
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name="Budget check", description="Checks it"), ann.user_id
        ),
        ann.user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    own = {"userId": ann.user_id, "ownerType": "USER"}
    await prisma.agentgraph.update_many(where={"id": graph.id}, data=own)
    place = {"organizationId": org_id, "teamId": team_id}
    folder = await prisma.libraryfolder.create(
        data={"userId": ann.user_id, "name": f"Ann's {uuid.uuid4().hex[:6]}", **place}
    )
    entry = await prisma.libraryagent.create(
        data={
            **own,
            **place,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "folderId": folder.id,
            "isFavorite": True,
            "isHidden": True,
            "name": "Ann's own",
            "description": "What Ann uses it for",
            "imageUrl": "https://example.com/anns.png",
            "createdAt": LONG_AGO,
            "lastRunAt": LONG_AGO + timedelta(days=1),
            "settings": SafeJson({"human_in_the_loop_safe_mode": False}),
        }
    )
    try:
        yield Pair(
            ann=ann,
            ben=ben,
            org_id=org_id,
            team_id=team_id,
            graph_id=graph.id,
            entry_id=entry.id,
            folder_id=folder.id,
        )
    finally:
        await prisma.orgcredittransaction.delete_many(where={"orgId": org_id})
        await prisma.agentgraphexecution.delete_many(where={"organizationId": org_id})


async def test_it_shows_the_workflow_and_nothing_its_owner_did_with_it(
    api: httpx.AsyncClient, pair: Pair
) -> None:
    async def looked_up(person: Account) -> dict[str, Any]:
        found = await api.get(
            f"/api/library/agents/by-graph/{pair.graph_id}",
            headers=pair.headers(person),
        )
        assert found.status_code == 200, found.text
        return found.json()

    anns, bens = await looked_up(pair.ann), await looked_up(pair.ben)

    assert anns["id"] == bens["id"] == pair.entry_id
    assert (anns["folder_id"], anns["is_favorite"], anns["is_hidden"]) == (
        pair.folder_id,
        True,
        True,
    )
    assert anns["last_run_at"] is not None
    told = ("folder_id", "folder_name", "is_favorite", "is_hidden", "last_run_at")
    assert [bens[field] for field in told] == [None, None, False, False, None]
    workflow = await prisma.agentgraph.find_first_or_raise(where={"id": pair.graph_id})
    assert datetime.fromisoformat(bens["created_at"]) == workflow.createdAt
    assert datetime.fromisoformat(bens["updated_at"]) >= workflow.createdAt
    named = ("name", "description", "image_url")
    assert [anns[field] for field in named] == [
        "Ann's own",
        "What Ann uses it for",
        "https://example.com/anns.png",
    ]
    assert [bens[field] for field in named] == ["Budget check", "Checks it", None]
    assert "2026-01-0" not in str(bens) and "Ann" not in str(bens)


async def test_home_and_the_charges_link_no_entry_that_wouldnt_open(
    api: httpx.AsyncClient, pair: Pair
) -> None:
    run_id = await _bens_run(pair)

    async def linked(person: Account) -> tuple[str, set[str | None]]:
        home = await api.get("/api/home", headers=pair.headers(person))
        assert home.status_code == 200, home.text
        charges = await api.get(
            "/api/credits/transactions", headers=pair.headers(person)
        )
        assert charges.status_code == 200, charges.text
        listed = charges.json()["transactions"]
        assert [charge["usage_execution_id"] for charge in listed] == [run_id]
        # It is still named.
        assert listed[0]["agent_name"] == "Budget check"
        # By the workflow's own name, not what its owner calls it.
        assert "Budget check" in home.text and "Ann's own" not in home.text
        return home.text, {charge["library_agent_id"] for charge in listed}

    home, charges = await linked(pair.ben)
    assert pair.entry_id not in home
    assert charges == {None}

    # Kept by the team, it is Ben's to open too.
    await prisma.agentgraph.update_many(
        where={"id": pair.graph_id}, data={"userId": None, "ownerType": "TEAM"}
    )
    await prisma.libraryagent.update(
        where={"id": pair.entry_id},
        data={"userId": None, "ownerType": "TEAM", "folderId": None, "name": None},
    )
    home, charges = await linked(pair.ben)
    assert pair.entry_id in home
    assert charges == {pair.entry_id}


@pytest.mark.parametrize("reader", ["ann", "ben"])
async def test_a_charge_for_a_marketplace_workflow_a_teammate_added_is_named(
    api: httpx.AsyncClient, accounts: Accounts, pair: Pair, reader: str
) -> None:
    """The workflow lives with its publisher, so only the entry places it here."""
    publisher = await accounts.personal()
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name="Lead finder", description=""), publisher.user_id
        ),
        publisher.user_id,
        organization_id=publisher.org_id,
        team_id=None,
    )
    await prisma.libraryagent.create(
        data={
            "userId": pair.ben.user_id if reader == "ann" else pair.ann.user_id,
            "organizationId": pair.org_id,
            "teamId": pair.team_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "name": "A name of one's own",
        }
    )
    run_id = await _bens_run(pair, graph.id)

    answer = await api.get(
        "/api/credits/transactions", headers=pair.headers(getattr(pair, reader))
    )

    assert answer.status_code == 200, answer.text
    [charge] = answer.json()["transactions"]
    assert (
        charge["usage_execution_id"],
        charge["agent_name"],
        charge["library_agent_id"],
    ) == (run_id, "Lead finder", None)


async def test_ones_own_removed_entry_still_names_the_workflow_before_a_teammates(
    pair: Pair,
) -> None:
    await prisma.libraryagent.create(
        data={
            "userId": pair.ben.user_id,
            "organizationId": pair.org_id,
            "teamId": pair.team_id,
            "agentGraphId": pair.graph_id,
            "agentGraphVersion": 1,
            "name": "Ben's check",
            "isDeleted": True,
        }
    )

    [ref] = await library_db.get_library_agent_refs_by_graph_ids(
        pair.ben.user_id,
        [pair.graph_id],
        pair.org_id,
        pair.team_id,
        include_deleted=True,
    )

    assert (ref.name, ref.is_deleted) == ("Ben's check", True)


async def test_it_is_in_the_list_of_company_wide_workflows_for_its_owner_alone(
    api: httpx.AsyncClient, pair: Pair
) -> None:
    await prisma.libraryagent.update(
        where={"id": pair.entry_id},
        data={"folderId": None, "teamId": None, "isHidden": False},
    )

    async def listed(person: Account) -> tuple[list[str], int]:
        answer = await api.get(
            "/api/library/agents",
            params={"company_wide": True},
            headers=pair.headers(person),
        )
        assert answer.status_code == 200, answer.text
        page = answer.json()
        return [one["id"] for one in page["agents"]], page["pagination"]["total_items"]

    assert await listed(pair.ann) == ([pair.entry_id], 1)
    assert await listed(pair.ben) == ([], 0)


async def _bens_run(pair: Pair, graph_id: str | None = None) -> str:
    """A run of Ben's from when he had an entry of his own, and its charge."""
    graph_id = graph_id or pair.graph_id
    now = datetime.now(UTC)
    run = await prisma.agentgraphexecution.create(
        data={
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "userId": pair.ben.user_id,
            "executionStatus": AgentExecutionStatus.COMPLETED,
            "organizationId": pair.org_id,
            "teamId": pair.team_id,
            "startedAt": now - timedelta(minutes=2),
            "endedAt": now - timedelta(minutes=1),
        }
    )
    await prisma.orgcredittransaction.create(
        data={
            "orgId": pair.org_id,
            "teamId": pair.team_id,
            "initiatedByUserId": pair.ben.user_id,
            "transactionKey": f"run-{uuid.uuid4().hex}",
            "amount": -10,
            "type": CreditTransactionType.USAGE,
            "metadata": SafeJson({"graph_exec_id": run.id, "graph_id": graph_id}),
        }
    )
    return run.id
