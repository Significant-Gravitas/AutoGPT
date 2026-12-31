"""Somebody leaves a team, or is removed from it, where they made a workflow of their own
that others use: who takes it over is decided before anything of theirs is stopped. The
organization's owner is the case of interest, as nobody above them could take it. End to
end through the real app and Postgres; only the scheduler and the run queue are replaced."""

from typing import Any

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OwnerType
from pydantic import BaseModel

from backend.api.features.orgs import member_removal
from backend.api.request_path.conftest import Account, Accounts
from backend.data import graph as graph_db
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Company(BaseModel):
    owner: Account
    colleague: Account
    org_id: str
    team: str
    elsewhere: str

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.team)


@pytest.fixture(autouse=True)
def stopped(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> list[str]:
    """What was stopped of theirs, in turn."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    done: list[str] = []
    for name in ("stop_member_work_in_org", "stop_member_runs"):

        async def stops(*_: Any, _name: str = name) -> None:
            done.append(_name)

        monkeypatch.setattr(member_removal, name, stops)
    return done


@pytest_asyncio.fixture(loop_scope="session")
async def company(accounts: Accounts) -> Any:
    """The owner is the only one in Design, and not its admin."""
    owner, colleague = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(colleague, org_id, general)
    team = await accounts.team(org_id, owner)
    await prisma.team.update(where={"id": team}, data={"name": "Design"})
    try:
        yield Company(
            owner=owner,
            colleague=colleague,
            org_id=org_id,
            team=team,
            elsewhere=await accounts.team(org_id, colleague),
        )
    finally:
        # A workflow can't be deleted while a grant names it.
        await prisma.agentgraphgrant.delete_many(where={"organizationId": org_id})


async def test_alone_there_they_are_refused_before_anything_is_stopped(
    api: httpx.AsyncClient, company: Company, stopped: list[str]
) -> None:
    first = await _own_workflow(company, company.owner, shared=True)

    refused = await _leave(api, company, company.owner)

    assert refused.status_code == 409, refused.text
    assert refused.json() == {
        "detail": "You're the only one in Design, and other people still use a workflow "
        "you made here. Add someone to the team first, then leave.",
        "code": "only_one_in_team",
    }
    second = await _own_workflow(company, company.owner, shared=True)
    # One that nobody else uses isn't counted.
    await _own_workflow(company, company.owner, shared=False)
    again = await _leave(api, company, company.owner)
    assert "still use 2 workflows you made here" in again.json()["detail"]

    assert stopped == []
    assert await _members(company) == [company.owner.user_id]
    assert await _owners(company, first, second) == [company.owner.user_id] * 2


async def test_alone_there_with_nothing_others_use_they_leave(
    api: httpx.AsyncClient, company: Company, stopped: list[str]
) -> None:
    workflow = await _own_workflow(company, company.owner, shared=False)

    left = await _leave(api, company, company.owner)

    assert left.status_code == 204, left.text
    assert stopped == ["stop_member_work_in_org", "stop_member_runs"]
    assert await _members(company) == []
    assert not await prisma.agentgraph.count(where={"id": workflow})


@pytest.mark.parametrize("how", ["leaves", "is removed by the team's admin"])
async def test_somebody_in_the_team_takes_them_over_its_admin_first(
    api: httpx.AsyncClient, accounts: Accounts, company: Company, how: str
) -> None:
    """Though somebody else has been there for longer."""
    workflow = await _own_workflow(company, company.owner, shared=True)
    await _joins(company, company.colleague)
    admin = await accounts.personal()
    general = await prisma.team.find_first_or_raise(
        where={"orgId": company.org_id, "isDefault": True}
    )
    await accounts.join(admin, company.org_id, general.id)
    await _joins(company, admin, is_admin=True)

    done = (
        await _leave(api, company, company.owner)
        if how == "leaves"
        else await _remove(api, company, company.owner, by=admin)
    )

    assert done.status_code == 204, done.text
    assert await _owners(company, workflow) == [admin.user_id]
    assert await _members(company) == [company.colleague.user_id, admin.user_id]


async def test_without_an_admin_whoever_is_there_longest_takes_them(
    api: httpx.AsyncClient, accounts: Accounts, company: Company
) -> None:
    workflow = await _own_workflow(company, company.owner, shared=False)
    await _joins(company, company.colleague)

    # Everybody in a team uses what is in it.
    assert (await _leave(api, company, company.owner)).status_code == 204

    assert await _owners(company, workflow) == [company.colleague.user_id]


async def test_whoever_removes_them_is_told_so(
    api: httpx.AsyncClient, company: Company, stopped: list[str]
) -> None:
    await _own_workflow(company, company.owner, shared=True)
    await prisma.orgmember.update_many(
        where={"orgId": company.org_id, "userId": company.colleague.user_id},
        data={"isAdmin": True},
    )

    refused = await _remove(api, company, company.owner, by=company.colleague)

    assert (refused.status_code, refused.json()["code"]) == (409, "only_one_in_team")
    assert refused.json()["detail"] == (
        "They're the only one in Design, and other people still use a workflow they "
        "made there. Add someone to the team first."
    )
    assert stopped == []
    assert await _members(company) == [company.owner.user_id]


async def test_from_anybody_else_the_organizations_owner_takes_them(
    api: httpx.AsyncClient, accounts: Accounts, company: Company
) -> None:
    alone = company.model_copy(
        update={"team": await accounts.team(company.org_id, company.colleague)}
    )
    workflow = await _own_workflow(alone, company.colleague, shared=True)

    assert (await _leave(api, alone, company.colleague)).status_code == 204

    assert await _owners(alone, workflow) == [company.owner.user_id]
    assert await _members(alone) == [company.owner.user_id]


# --------------------------------------------------------------------- helpers


async def _own_workflow(company: Company, person: Account, *, shared: bool) -> str:
    """One of *person*'s own in the team, as saved before teams owned new work, shared
    with the other team or not."""
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name="Budget check", description=""), person.user_id
        ),
        person.user_id,
        organization_id=company.org_id,
        team_id=company.team,
    )
    own: Any = {"userId": person.user_id, "ownerType": OwnerType.USER}
    await prisma.agentgraph.update_many(where={"id": graph.id}, data=own)
    if shared:
        await prisma.agentgraphgrant.create(
            data={
                "agentGraphId": graph.id,
                "agentGraphVersion": graph.version,
                "principalType": "TEAM",
                "principalId": company.elsewhere,
                "capability": "EXECUTE",
                "credentialMode": "CONSUMER",
                "organizationId": company.org_id,
                "createdByUserId": person.user_id,
            }
        )
    return graph.id


async def _joins(company: Company, person: Account, *, is_admin: bool = False) -> None:
    await prisma.teammember.create(
        data={
            "teamId": company.team,
            "userId": person.user_id,
            "isAdmin": is_admin,
            "status": "ACTIVE",
        }
    )


async def _leave(
    api: httpx.AsyncClient, company: Company, person: Account
) -> httpx.Response:
    return await api.post(
        f"/api/orgs/{company.org_id}/workspaces/{company.team}/leave",
        headers=company.headers(person),
    )


async def _remove(
    api: httpx.AsyncClient, company: Company, person: Account, *, by: Account
) -> httpx.Response:
    return await api.delete(
        f"/api/orgs/{company.org_id}/workspaces/{company.team}"
        f"/members/{person.user_id}",
        headers={**by.signed_in(), "X-Org-Id": company.org_id},
    )


async def _members(company: Company) -> list[str]:
    """Who is in the team, longest first."""
    members = await prisma.teammember.find_many(
        where={"teamId": company.team, "status": "ACTIVE"}, order={"joinedAt": "asc"}
    )
    return [member.userId for member in members]


async def _owners(company: Company, *workflows: str) -> list[str | None]:
    """Whose each is now, all still in the team."""
    rows = {
        row.id: row
        for row in await prisma.agentgraph.find_many(
            where={"id": {"in": list(workflows)}, "teamId": company.team}
        )
    }
    return [rows[workflow].userId for workflow in workflows]
