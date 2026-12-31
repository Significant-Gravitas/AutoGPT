"""What the list of workflows shared with one's teams says of each, end to end
through the real app and Postgres: who shared it, the team it comes from, and
whether it starts by itself.

Platform shares with Design. Grace is a plain member of Design, Elena an admin
of the organization in it, and Ivy is in both teams. A private team that shares
stays unknown to whoever may not see it.
"""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OwnerType
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.api.request_path.round_trip_budget_test import CountRoundTrips
from backend.blocks.generic_webhook.triggers import GenericWebhookTriggerBlock
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Company(BaseModel):
    owner: Account
    lee: Account  # Platform's admin, who shares
    grace: Account
    elena: Account
    ivy: Account
    stranger: Account
    org_id: str
    general: str
    platform: str
    design: str

    async def workflow(self, name: str, **changed: Any) -> str:
        """One Platform owns."""
        graph = await prisma.agentgraph.create(
            data={
                "name": name,
                "description": "",
                "ownerType": OwnerType.TEAM,
                "organizationId": self.org_id,
                "teamId": self.platform,
                "createdByUserId": self.lee.user_id,
                **changed,
            }
        )
        return graph.id


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def company(accounts: Accounts) -> AsyncIterator[Company]:
    owner, lee, grace, elena, ivy = [await accounts.personal() for _ in range(5)]
    org_id, general = await accounts.team_org(owner)
    for person in (lee, grace, elena, ivy):
        await accounts.join(person, org_id, general)
    await prisma.orgmember.update_many(
        where={"orgId": org_id, "userId": elena.user_id}, data={"isAdmin": True}
    )
    platform = await accounts.team(org_id, lee)
    await prisma.teammember.update_many(
        where={"teamId": platform}, data={"isAdmin": True}
    )
    await prisma.team.update(where={"id": platform}, data={"name": "Platform"})
    design = await accounts.team(org_id, grace)
    for team, person in ((design, elena), (design, ivy), (platform, ivy)):
        await prisma.teammember.create(data={"teamId": team, "userId": person.user_id})
    await prisma.user.update(where={"id": lee.user_id}, data={"name": "Lee Chen"})
    try:
        yield Company(
            owner=owner,
            lee=lee,
            grace=grace,
            elena=elena,
            ivy=ivy,
            stranger=await accounts.personal(),
            org_id=org_id,
            general=general,
            platform=platform,
            design=design,
        )
    finally:
        # A workflow can't be deleted while a grant names it.
        await prisma.agentgraphgrant.delete_many(where={"organizationId": org_id})


@pytest.mark.parametrize("policy", ["OPEN", "PRIVATE"])
async def test_it_names_who_shared_it_and_the_team_if_one_may_see_that_team(
    api: httpx.AsyncClient, company: Company, policy: str
) -> None:
    await prisma.team.update(
        where={"id": company.platform}, data={"joinPolicy": policy}
    )
    await _share(api, company, await company.workflow("Release notes"))

    told = {
        name: (row["shared_by_name"], row["from_team_id"], row["from_team_name"])
        for name in ("grace", "elena", "ivy")
        for row in await _received(api, company, getattr(company, name))
    }

    platform = ("Lee Chen", company.platform, "Platform")
    assert told == {
        "grace": platform if policy == "OPEN" else ("Lee Chen", None, None),
        "elena": platform,
        "ivy": platform,
    }
    listed = await _get(api, company, company.grace)
    for told_of_it in ("Platform", company.platform):
        assert (told_of_it in listed.text) is (policy == "OPEN")


async def test_someone_who_left_goes_by_a_name_they_gave_and_never_by_address(
    api: httpx.AsyncClient, company: Company
) -> None:
    await _share(api, company, await company.workflow("Release notes"))
    named = await _received(api, company, company.grace)
    await prisma.user.update(where={"id": company.lee.user_id}, data={"name": None})
    by_address = await _received(api, company, company.grace)
    await prisma.orgmember.update_many(
        where={"orgId": company.org_id, "userId": company.lee.user_id},
        data={"status": "REMOVED"},
    )
    left = await _get(api, company, company.grace)

    assert named[0]["shared_by_name"] == "Lee Chen"
    # As the organization's member list shows somebody without a name.
    assert by_address[0]["shared_by_name"] == f"{company.lee.user_id}@example.com"
    assert left.json()[0]["shared_by_name"] is None
    assert f"{company.lee.user_id}@example.com" not in left.text


async def test_a_persons_own_workflow_comes_from_no_team(
    api: httpx.AsyncClient, company: Company
) -> None:
    own = await company.workflow(
        "Lee's own", ownerType=OwnerType.USER, userId=company.lee.user_id
    )
    await _share(api, company, own)

    [row] = await _received(api, company, company.ivy)

    assert (row["shared_by_name"], row["from_team_id"], row["from_team_name"]) == (
        "Lee Chen",
        None,
        None,
    )


async def test_a_deleted_team_isnt_named(
    api: httpx.AsyncClient, company: Company
) -> None:
    await _share(api, company, await company.workflow("Release notes"))
    await prisma.team.update(
        where={"id": company.platform}, data={"archivedAt": datetime.now(UTC)}
    )

    for person in (company.grace, company.elena):
        [row] = await _received(api, company, person)
        assert (row["from_team_id"], row["from_team_name"]) == (None, None)


async def test_it_starts_by_itself_if_the_version_the_team_opens_does(
    api: httpx.AsyncClient, company: Company
) -> None:
    kept, followed = [await company.workflow(name) for name in ("Kept", "Followed")]
    await _share(api, company, kept)
    await _share(api, company, followed, follow_latest=True)
    before = await _received(api, company, company.grace)
    for graph_id in (kept, followed):
        await prisma.agentgraph.update_many(
            where={"id": graph_id}, data={"isActive": False}
        )
        await company.workflow(
            "Now with a trigger",
            id=graph_id,
            version=2,
            Nodes={"create": [{"agentBlockId": GenericWebhookTriggerBlock().id}]},
        )

    after = await _received(api, company, company.grace)

    assert {row["graph_name"]: row["has_external_trigger"] for row in before} == {
        "Kept": False,
        "Followed": False,
    }
    # What each says is of the version it opens.
    assert {
        row["agent_graph_id"]: (row["graph_name"], row["has_external_trigger"])
        for row in after
    } == {kept: ("Kept", False), followed: ("Now with a trigger", True)}
    opened = await api.get(
        f"/api/graphs/{followed}",
        headers=company.grace.headers(company.org_id, company.design),
    )
    assert opened.json()["has_external_trigger"] is True


async def test_a_share_that_opens_nothing_says_nothing_of_the_workflow(
    api: httpx.AsyncClient, company: Company
) -> None:
    """One that follows a workflow, of which no version is active."""
    followed = await company.workflow("Followed", description="As it was")
    await _share(api, company, followed, follow_latest=True)
    await prisma.agentgraph.update_many(
        where={"id": followed}, data={"isActive": False}
    )
    # Another team of the reader's keeps the version it was shared at.
    await _share(api, company, followed, principal_id=company.general, graph_version=1)

    kept, row = sorted(
        await _received(api, company, company.grace),
        key=lambda row: row["follow_latest"],
    )

    assert (kept["graph_name"], kept["graph_description"]) == ("Followed", "As it was")
    assert (row["agent_graph_id"], row["shared_by_name"]) == (followed, "Lee Chen")
    said = ("graph_name", "graph_description", "from_team_id", "from_team_name")
    assert [row[field] for field in said] == [None] * 4
    assert (await _opened(api, company, followed)).status_code == 404


async def test_of_two_active_versions_it_is_the_newest_as_in_opening_it(
    api: httpx.AsyncClient, company: Company
) -> None:
    followed = await company.workflow("Followed")
    await _share(api, company, followed, follow_latest=True)
    for version, name in ((2, "Older"), (3, "Newer")):
        await company.workflow(name, id=followed, version=version)

    [row] = await _received(api, company, company.grace)

    opened = await _opened(api, company, followed)
    assert row["graph_name"] == opened.json()["name"] == "Newer"


async def _opened(
    api: httpx.AsyncClient, company: Company, graph_id: str
) -> httpx.Response:
    return await api.get(
        f"/api/graphs/{graph_id}",
        headers=company.grace.headers(company.org_id, company.design),
    )


async def test_more_shares_cost_no_more_reads(
    api: httpx.AsyncClient, company: Company, round_trips: CountRoundTrips
) -> None:
    await _share(api, company, await company.workflow("One"), follow_latest=True)
    await _received(api, company, company.grace)
    with round_trips() as one:
        await _received(api, company, company.grace)
    for name in ("Two", "Three"):
        await _share(api, company, await company.workflow(name), follow_latest=True)
    with round_trips() as three:
        listed = await _received(api, company, company.grace)

    assert len(listed) == 3
    assert three.total == one.total, str(three)


async def test_nobody_outside_the_team_or_the_organization_reads_it(
    api: httpx.AsyncClient, company: Company
) -> None:
    await _share(api, company, await company.workflow("Release notes"))

    assert await _received(api, company, company.lee) == []
    outside = await _get(api, company, company.stranger)
    assert outside.status_code == 403, outside.text
    removed = await api.delete(
        f"/api/orgs/{company.org_id}/members/{company.grace.user_id}",
        headers=company.owner.headers(company.org_id, company.general),
    )
    assert removed.status_code == 204, removed.text
    gone = await _get(api, company, company.grace)
    assert gone.status_code == 403, gone.text


async def _share(
    api: httpx.AsyncClient, company: Company, graph_id: str, **asked: Any
) -> None:
    shared = await api.post(
        f"/api/orgs/{company.org_id}/graphs/{graph_id}/grants",
        json={"principal_id": company.design, **asked},
        headers=company.lee.headers(company.org_id, company.platform),
    )
    assert shared.is_success, shared.text


async def _received(
    api: httpx.AsyncClient, company: Company, person: Account
) -> list[dict[str, Any]]:
    listed = await _get(api, company, person)
    assert listed.status_code == 200, listed.text
    return listed.json()


async def _get(
    api: httpx.AsyncClient, company: Company, person: Account
) -> httpx.Response:
    return await api.get(
        f"/api/orgs/{company.org_id}/grants/received",
        headers=person.headers(company.org_id, company.general),
    )
