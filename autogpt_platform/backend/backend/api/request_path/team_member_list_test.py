"""Who reads a team's member list, end to end through the real app and Postgres.

An open team's is anybody's in the organization. A private team's is its
members', and the organization's owner's and admins', who look after it without
being in it. Reading it is all that gives them: the team's chats, files,
workflows and runs stay closed to them, and so does the list to everybody else.
"""

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Company(BaseModel):
    """Finance has a team admin and a clerk in it. Nobody else is."""

    people: dict[str, Account]
    stranger: Account
    org_id: str
    general: str
    finance: str

    def path(self, rest: str = "/members", *, team: str | None = None) -> str:
        return f"/api/orgs/{self.org_id}/workspaces/{team or self.finance}{rest}"

    def headers(self, person: Account) -> dict[str, str]:
        """As the web app calls from General."""
        return person.headers(self.org_id, self.general)


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def company(accounts: Accounts) -> AsyncIterator[Company]:
    names = ("owner", "admin", "billing manager", "member", "team admin", "clerk")
    people = {name: await accounts.personal() for name in names}
    org_id, general = await accounts.team_org(people["owner"])
    for name in names[1:]:
        await accounts.join(people[name], org_id, general)
    for name, role in (("admin", "isAdmin"), ("billing manager", "isBillingManager")):
        await prisma.orgmember.update_many(
            where={"orgId": org_id, "userId": people[name].user_id}, data={role: True}
        )
    finance = await accounts.team(org_id, people["team admin"])
    await prisma.team.update(where={"id": finance}, data={"joinPolicy": "PRIVATE"})
    await prisma.teammember.update_many(
        where={"teamId": finance}, data={"isAdmin": True}
    )
    await prisma.teammember.create(
        data={"teamId": finance, "userId": people["clerk"].user_id}
    )
    yield Company(
        people=people,
        stranger=await accounts.personal(),
        org_id=org_id,
        general=general,
        finance=finance,
    )


async def test_a_private_teams_members_are_read_by_them_and_the_owner_and_admins(
    api: httpx.AsyncClient, company: Company
) -> None:
    read = {name: await _members(api, company, name) for name in company.people}

    in_it = {
        company.people["team admin"].user_id: True,
        company.people["clerk"].user_id: False,
    }
    assert read == {
        "owner": in_it,
        "admin": in_it,
        "team admin": in_it,
        "clerk": in_it,
        # Not told that there is such a team.
        "billing manager": 404,
        "member": 404,
    }


async def test_an_open_teams_members_are_read_by_the_whole_organization(
    api: httpx.AsyncClient, company: Company
) -> None:
    await prisma.team.update(where={"id": company.finance}, data={"joinPolicy": "OPEN"})

    read = [await _members(api, company, name) for name in company.people]

    assert all(isinstance(members, dict) and len(members) == 2 for members in read)


async def test_nobody_reads_them_once_their_role_or_place_is_gone(
    api: httpx.AsyncClient, accounts: Accounts, company: Company
) -> None:
    owner = company.headers(company.people["owner"])
    admin = company.people["admin"]
    member = f"/api/orgs/{company.org_id}/members/{admin.user_id}"

    demoted = await api.patch(member, json={"is_admin": False}, headers=owner)
    assert demoted.status_code == 200, demoted.text
    assert await _members(api, company, "admin") == 404

    removed = await api.delete(member, headers=owner)
    assert removed.status_code == 204, removed.text
    assert await _members(api, company, "admin") == 403

    # Someone in another organization, naming this one or theirs, as its owner.
    for headers in (company.headers(company.stranger), company.stranger.headers()):
        refused = await api.get(company.path(), headers=headers)
        assert refused.status_code == 403, refused.text
    # Another organization's team isn't found through one's own.
    theirs, _ = await accounts.team_org(company.stranger)
    elsewhere = await accounts.team(theirs, company.stranger)
    not_here = await api.get(company.path(team=elsewhere), headers=owner)
    assert not_here.status_code == 404, not_here.text


async def test_a_deleted_teams_members_are_nobodys_to_read(
    api: httpx.AsyncClient, company: Company
) -> None:
    await prisma.team.update(
        where={"id": company.finance}, data={"archivedAt": datetime.now(UTC)}
    )

    for name in company.people:
        assert await _members(api, company, name) == 404, name


@pytest.mark.parametrize("name", ["owner", "admin"])
async def test_reading_its_members_opens_nothing_else_of_the_team(
    api: httpx.AsyncClient, accounts: Accounts, company: Company, name: str
) -> None:
    clerk = company.people["clerk"]
    place = {"organizationId": company.org_id, "teamId": company.finance}
    await prisma.team.update(
        where={"id": company.finance}, data={"description": "Pays people."}
    )
    chat = await prisma.chatsession.create(
        data={"userId": clerk.user_id, "title": "Salaries", **place}
    )
    workflow = await accounts.workflow(clerk, company.org_id, company.finance)
    run = await prisma.agentgraphexecution.create(
        data={
            "userId": clerk.user_id,
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": 1,
            "executionStatus": "COMPLETED",
            **place,
        }
    )
    file = await prisma.userworkspacefile.create(
        data={
            "Workspace": {"create": {"userId": clerk.user_id}},
            "name": "payroll.csv",
            "path": "/payroll.csv",
            "storagePath": "local://payroll.csv",
            "mimeType": "text/csv",
            "sizeBytes": 1,
            **place,
        }
    )
    person = company.people[name]
    assert isinstance(await _members(api, company, name), dict)

    lists = {
        "/api/chat/sessions": chat.id,
        "/api/workspace/files": file.id,
        "/api/library/agents": workflow.library_agent_id,
        "/api/executions": run.id,
    }
    # Each is there to be seen: the clerk's own lists have it.
    for path, theirs in lists.items():
        listed = await api.get(
            path, headers=clerk.headers(company.org_id, company.finance)
        )
        assert theirs in listed.text, path
    in_finance = person.headers(company.org_id, company.finance)
    assert [
        (await api.get(path, headers=in_finance)).status_code for path in lists
    ] == [403] * 4
    from_general = company.headers(person)
    for path in lists:
        listed = await api.get(path, headers=from_general)
        assert listed.status_code == 200, listed.text
        for theirs in ("Salaries", "payroll", workflow.graph_id, *lists.values()):
            assert theirs not in listed.text, path
    opened = await api.get(f"/api/chat/sessions/{chat.id}", headers=from_general)
    assert opened.status_code == 404, opened.text
    # Nor does it put them in it.
    details = await api.get(company.path(""), headers=from_general)
    assert details.json()["is_member"] is False
    assert details.json()["description"] is None


async def _members(
    api: httpx.AsyncClient, company: Company, name: str
) -> dict[str, bool] | int:
    """Who is in Finance and whether they are its admin, as *name* reads it, or
    the refusal's status."""
    listed = await api.get(
        company.path(), headers=company.headers(company.people[name])
    )
    if listed.status_code != 200:
        assert company.people["clerk"].user_id not in listed.text
        return listed.status_code
    return {row["user_id"]: row["is_admin"] for row in listed.json()}
