"""A member shares the workflow they made for their team with another team of theirs,
and stops that share, end to end through the real app. Design owns the workflow; its
maker is in Design and Research, and not in Finance."""

from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.features.orgs.grant_access import (
    ONLY_WITH_YOUR_TEAMS,
    SOMEBODY_ELSES_SHARE,
)
from backend.api.request_path.conftest import Account, Accounts
from backend.data import graph as graph_db
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

TEAM_ADMINS = (
    "Only an admin of the team this workflow belongs to, or an organization owner or "
    "admin"
)


class Scene(BaseModel):
    owner: Account
    lead: Account
    maker: Account
    member: Account
    org_id: str
    general: str
    design: str
    research: str
    finance: str
    workflow: str

    @property
    def grants(self) -> str:
        return f"/api/orgs/{self.org_id}/graphs/{self.workflow}/grants"

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.general)


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def scene(api: httpx.AsyncClient, accounts: Accounts) -> AsyncIterator[Scene]:
    owner, lead, maker, member = [await accounts.personal() for _ in range(4)]
    org_id, general = await accounts.team_org(owner)
    for person in (lead, maker, member):
        await accounts.join(person, org_id, general)
    design = await accounts.team(org_id, maker)
    research = await accounts.team(org_id, maker)
    finance = await accounts.team(org_id, member)
    for team in (design, research):
        await prisma.teammember.create(data={"teamId": team, "userId": member.user_id})
    await prisma.teammember.create(
        data={"teamId": design, "userId": lead.user_id, "isAdmin": True}
    )
    workflow = await _saved(api, maker.headers(org_id, design))
    yield Scene(
        owner=owner,
        lead=lead,
        maker=maker,
        member=member,
        org_id=org_id,
        general=general,
        design=design,
        research=research,
        finance=finance,
        workflow=workflow,
    )
    # A share keeps its workflow from being deleted.
    await prisma.agentgraphgrant.delete_many(where={"organizationId": org_id})


async def test_the_maker_shares_it_with_another_team_of_theirs_and_stops_that(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    assert await _sees(api, scene, scene.maker) == (True, True, {})

    shared = await _share(api, scene, scene.maker, scene.research)
    assert shared.status_code == 200, shared.text
    assert await _sees(api, scene, scene.maker) == (True, True, {scene.research: True})
    changed = await _share(api, scene, scene.maker, scene.research, capability="VIEW")
    assert (changed.json()["id"], changed.json()["capability"]) == (
        shared.json()["id"],
        "VIEW",
    )

    stopped = await _stop(api, scene, scene.maker, shared.json()["id"])
    assert stopped.status_code == 204, stopped.text
    assert await _sees(api, scene, scene.maker) == (True, True, {})


async def test_not_with_a_team_they_are_not_in(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    refused = await _share(api, scene, scene.maker, scene.finance)

    assert (refused.status_code, refused.json()["detail"]) == (
        403,
        ONLY_WITH_YOUR_TEAMS,
    )
    assert await _sees(api, scene, scene.lead) == (True, False, {})


async def test_a_share_somebody_else_made_is_not_theirs_to_change_or_stop(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    grant = (await _share(api, scene, scene.lead, scene.research, "VIEW")).json()

    assert await _sees(api, scene, scene.maker) == (
        True,
        True,
        {scene.research: False},
    )
    for refused in (
        await _share(api, scene, scene.maker, scene.research),
        await _stop(api, scene, scene.maker, grant["id"]),
    ):
        assert (refused.status_code, refused.json()["detail"]) == (
            403,
            SOMEBODY_ELSES_SHARE,
        )
    row = await prisma.agentgraphgrant.find_unique_or_raise(where={"id": grant["id"]})
    assert (row.capability, row.createdByUserId) == ("VIEW", scene.lead.user_id)


async def test_nobody_else_in_the_team_may_even_who_saved_a_later_version(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    grant = (await _share(api, scene, scene.maker, scene.research)).json()
    graph = graph_db.Graph(id=scene.workflow, name="Weekly brief", description="v2")
    later = await api.put(
        f"/api/graphs/{scene.workflow}",
        json=graph.model_dump(mode="json"),
        headers=scene.member.headers(scene.org_id, scene.design),
    )
    assert later.status_code == 200, later.text

    for refused in (
        await _share(api, scene, scene.member, scene.research),
        await _stop(api, scene, scene.member, grant["id"]),
        await api.get(scene.grants, headers=scene.headers(scene.member)),
    ):
        assert refused.status_code == 403
        assert refused.json()["detail"].startswith(TEAM_ADMINS)
    # The one who made it still may, and the team's admin changes any share.
    assert (await _share(api, scene, scene.maker, scene.research)).status_code == 200
    assert await _sees(api, scene, scene.lead) == (True, False, {scene.research: True})
    assert (await _stop(api, scene, scene.lead, grant["id"])).status_code == 204


@pytest.mark.parametrize("left", ["design", "research"])
async def test_it_ends_with_their_place_in_either_team(
    api: httpx.AsyncClient, scene: Scene, left: str
) -> None:
    grant = (await _share(api, scene, scene.maker, scene.research)).json()
    team = scene.design if left == "design" else scene.research
    await prisma.teammember.delete_many(
        where={"teamId": team, "userId": scene.maker.user_id}
    )

    again = await _share(api, scene, scene.maker, scene.research)
    stopped = await _stop(api, scene, scene.maker, grant["id"])

    assert again.status_code == 403
    # Out of the other team they still stop what they shared; out of the workflow's
    # own, nothing there is theirs any more.
    assert stopped.status_code == (403 if left == "design" else 204), stopped.text


async def test_whoever_made_one_that_is_the_organizations_does_not_share_it(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    workflow = await _saved(api, {**scene.owner.signed_in(), "X-Org-Id": scene.org_id})
    await prisma.agentgraph.update_many(
        where={"id": workflow}, data={"createdByUserId": scene.maker.user_id}
    )

    refused = await api.post(
        f"/api/orgs/{scene.org_id}/graphs/{workflow}/grants",
        json={"principal_id": scene.research},
        headers=scene.headers(scene.maker),
    )

    assert refused.status_code == 403, refused.text


async def _saved(api: httpx.AsyncClient, headers: dict[str, str]) -> str:
    graph = graph_db.Graph(name="Weekly brief", description="")
    made = await api.post(
        "/api/graphs",
        json={"graph": graph.model_dump(mode="json"), "source": "builder"},
        headers=headers,
    )
    assert made.status_code == 200, made.text
    return made.json()["id"]


async def _share(
    api: httpx.AsyncClient,
    scene: Scene,
    person: Account,
    team: str,
    capability: str = "EXECUTE",
) -> httpx.Response:
    return await api.post(
        scene.grants,
        json={"principal_id": team, "capability": capability},
        headers=scene.headers(person),
    )


async def _stop(
    api: httpx.AsyncClient, scene: Scene, person: Account, grant_id: str
) -> httpx.Response:
    return await api.delete(f"{scene.grants}/{grant_id}", headers=scene.headers(person))


async def _sees(
    api: httpx.AsyncClient, scene: Scene, person: Account
) -> tuple[bool, bool, dict[str, bool]]:
    """Whether they may share it, only with their own teams, and, by the team each
    share is with, whether they may stop it."""
    listed = await api.get(scene.grants, headers=scene.headers(person))
    assert listed.status_code == 200, listed.text
    answer = listed.json()
    return (
        answer["may_share"],
        answer["only_own_teams"],
        {grant["principal_id"]: grant["may_stop"] for grant in answer["grants"]},
    )
