"""Somebody leaves a team, or is removed from it, where they made a workflow of their own
that others use: who takes it over is decided before anything of theirs is stopped. The
organization's owner is the case of interest, as nobody above them could take it. End to
end through the real app and Postgres; only the scheduler and the run queue are replaced."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OwnerType
from pydantic import BaseModel

from backend.api.features.orgs import member_removal
from backend.api.request_path.conftest import Account, Accounts
from backend.data import graph as graph_db
from backend.data.account_erasure import shared_agents
from backend.data.db import prisma
from backend.data.profile import ensure_user_profile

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
        "detail": "Nobody else in Design can take over the workflow you made here that "
        "other people still use. Add someone to the team first, then leave.",
        "code": "only_one_in_team",
    }
    second = await _own_workflow(company, company.owner, shared=True)
    # One that nobody else uses isn't counted.
    await _own_workflow(company, company.owner, shared=False)
    again = await _leave(api, company, company.owner)
    assert again.json()["detail"] == (
        "Nobody else in Design can take over the 2 workflows you made here that other "
        "people still use. Add someone to the team first, then leave."
    )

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
    admin = await _in_the_organization(accounts, company)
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
    await _joins(company, await _in_the_organization(accounts, company))

    # Everybody in a team uses what is in it.
    assert (await _leave(api, company, company.owner)).status_code == 204

    assert await _owners(company, workflow) == [company.colleague.user_id]


async def test_a_member_suspended_in_the_organization_cant_take_them(
    api: httpx.AsyncClient, company: Company, stopped: list[str]
) -> None:
    """Though the team still lists them."""
    workflow = await _own_workflow(company, company.owner, shared=True)
    await _joins(company, company.colleague)
    await prisma.orgmember.update_many(
        where={"orgId": company.org_id, "userId": company.colleague.user_id},
        data={"status": "SUSPENDED"},
    )

    refused = await _leave(api, company, company.owner)

    assert (refused.status_code, refused.json()["code"]) == (409, "only_one_in_team")
    assert stopped == []
    assert await _owners(company, workflow) == [company.owner.user_id]


async def test_whoever_would_take_them_leaves_meanwhile(
    api: httpx.AsyncClient, company: Company, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same refusal, for all the workflows and not only the listed one, with their
    place in the team given back, so that they can leave once somebody else is there."""
    workflow = await _own_workflow(company, company.owner, shared=True)
    other = await _own_workflow(company, company.owner, shared=True)
    await _joins(company, company.colleague)

    async def leaves(*_: Any) -> None:
        await prisma.teammember.delete_many(
            where={"teamId": company.team, "userId": company.colleague.user_id}
        )

    monkeypatch.setattr(member_removal, "stop_member_runs", leaves)
    async with _listing(company, workflow):
        refused = await _leave(api, company, company.owner)

    assert refused.status_code == 409, refused.text
    assert refused.json() == {
        "detail": "Nobody else in Design can take over the 2 workflows you made here "
        "that other people still use. Add someone to the team first, then leave.",
        "code": "only_one_in_team",
    }
    assert await _members(company) == [company.owner.user_id]
    assert await _owners(company, workflow, other) == [company.owner.user_id] * 2

    monkeypatch.setattr(member_removal, "stop_member_runs", AsyncMock())
    await _joins(company, company.colleague)
    assert (await _leave(api, company, company.owner)).status_code == 204
    assert await _owners(company, workflow, other) == [company.colleague.user_id] * 2


async def test_a_listing_goes_to_somebody_who_had_no_profile(
    api: httpx.AsyncClient, company: Company
) -> None:
    """A listing names its creator's profile, which account setup may not have made."""
    workflow = await _own_workflow(company, company.owner, shared=True)
    await _joins(company, company.colleague)
    taker = {"userId": company.colleague.user_id}
    await prisma.profile.delete_many(where=taker)

    async with _listing(company, workflow) as listing_id:
        left = await _leave(api, company, company.owner)

        assert left.status_code == 204, left.text
        kept = await prisma.storelisting.find_unique_or_raise(where={"id": listing_id})
        assert kept.owningUserId == company.colleague.user_id
        assert await prisma.profile.count(where=taker) == 1


@pytest.mark.parametrize("somebody_is_left", [True, False])
async def test_whoever_was_chosen_leaves_as_they_are_to_take_over(
    api: httpx.AsyncClient,
    accounts: Accounts,
    company: Company,
    monkeypatch: pytest.MonkeyPatch,
    somebody_is_left: bool,
) -> None:
    """Between the two steps of the hand-over. It is tried once more, for whoever is
    chosen then, who has no profile either; with nobody left it is refused, for all the
    workflows and not only the listed one."""
    listed = await _own_workflow(company, company.owner, shared=True)
    other = await _own_workflow(company, company.owner, shared=True)
    await _joins(company, company.colleague)
    next_one = await _in_the_organization(accounts, company)
    if somebody_is_left:
        await _joins(company, next_one)
    taker_ids = [company.colleague.user_id, next_one.user_id]
    await prisma.profile.delete_many(where={"userId": {"in": taker_ids}})
    chosen: list[str] = []

    async def then_leaves(user_id: str) -> None:
        await ensure_user_profile(user_id)
        chosen.append(user_id)
        if user_id == company.colleague.user_id:
            await prisma.teammember.delete_many(
                where={"teamId": company.team, "userId": user_id}
            )

    monkeypatch.setattr(shared_agents, "ensure_user_profile", then_leaves)
    async with _listing(company, listed) as listing_id:
        left = await _leave(api, company, company.owner)
        listing = await prisma.storelisting.find_unique_or_raise(
            where={"id": listing_id}
        )

    if somebody_is_left:
        assert left.status_code == 204, left.text
        assert chosen == taker_ids
        assert await _owners(company, listed, other) == [next_one.user_id] * 2
        assert listing.owningUserId == next_one.user_id
    else:
        assert (left.status_code, left.json()["code"]) == (409, "only_one_in_team")
        assert "take over the 2 workflows you made here" in left.json()["detail"]
        assert await _owners(company, listed, other) == [company.owner.user_id] * 2
        assert await _members(company) == [company.owner.user_id]


async def test_after_a_second_change_they_are_asked_to_try_again(
    api: httpx.AsyncClient, company: Company, monkeypatch: pytest.MonkeyPatch
) -> None:
    workflow = await _own_workflow(company, company.owner, shared=True)
    await _joins(company, company.colleague)
    await prisma.profile.delete_many(where={"userId": company.colleague.user_id})
    # As if somebody else had been chosen each time.
    prepares = AsyncMock()
    monkeypatch.setattr(shared_agents, "ensure_user_profile", prepares)

    async with _listing(company, workflow):
        refused = await _leave(api, company, company.owner)

        assert refused.status_code == 409, refused.text
        assert refused.json()["detail"] == shared_agents.PEOPLE_CHANGED
        assert "code" not in refused.json()
        assert prepares.await_count == 2
        assert await _owners(company, workflow) == [company.owner.user_id]
        assert company.owner.user_id in await _members(company)

        monkeypatch.setattr(shared_agents, "ensure_user_profile", ensure_user_profile)
        assert (await _leave(api, company, company.owner)).status_code == 204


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
        "Nobody else in Design can take over the workflow they made there that other "
        "people still use. Add someone to the team first."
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


@asynccontextmanager
async def _listing(company: Company, workflow: str) -> AsyncIterator[str]:
    """The owner's listing of it, gone before their account is."""
    await ensure_user_profile(company.owner.user_id)
    listing = await prisma.storelisting.create(
        data={
            "slug": f"budget-check-{workflow}",
            "agentGraphId": workflow,
            "owningUserId": company.owner.user_id,
            "owningOrgId": company.org_id,
        }
    )
    try:
        yield listing.id
    finally:
        await prisma.storelisting.delete_many(where={"id": listing.id})


async def _in_the_organization(accounts: Accounts, company: Company) -> Account:
    """Somebody more in it, in none of its teams but the one everybody is in."""
    person = await accounts.personal()
    general = await prisma.team.find_first_or_raise(
        where={"orgId": company.org_id, "isDefault": True}
    )
    await accounts.join(person, company.org_id, general.id)
    return person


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
