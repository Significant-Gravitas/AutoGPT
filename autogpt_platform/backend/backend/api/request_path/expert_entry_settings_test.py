"""An expert of a team keeps the settings it runs a workflow with when two of the
team's library entries for that workflow become one. End to end through the real app
and Postgres."""

import uuid
from collections.abc import AsyncIterator

import httpx
import prisma.models
import pytest
import pytest_asyncio
from prisma.enums import OwnerType, ResourceVisibility, SubmissionStatus
from pydantic import BaseModel

from backend.api.features.experts import team_expert_chats, team_expert_workflows
from backend.api.features.library import db as library_db
from backend.api.features.library import shared_entries
from backend.api.features.library.shared_entries import EXPERT_HAS_IT
from backend.api.request_path.conftest import Account, Accounts
from backend.data import graph as graph_db
from backend.data.db import prisma as db
from backend.data.profile import ensure_profile
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

ASKS = "human_in_the_loop_safe_mode"


class Scene(BaseModel):
    """A team whose admin manages its experts, a member of it, and a workflow the team
    owns, in two versions."""

    admin: Account
    member: Account
    org_id: str
    team_id: str
    graph_id: str

    @property
    def place(self) -> dict[str, str]:
        return {"organizationId": self.org_id, "teamId": self.team_id}

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.team_id)


@pytest_asyncio.fixture(loop_scope="session")
async def scene(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, no_schedules: None
) -> AsyncIterator[Scene]:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    admin, member = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(admin)
    await accounts.join(member, org_id, general)
    team_id = await accounts.team(org_id, admin)
    await db.teammember.update(
        where={"teamId_userId": {"teamId": team_id, "userId": admin.user_id}},
        data={"isAdmin": True},
    )
    await db.teammember.create(
        data={"teamId": team_id, "userId": member.user_id, "status": "ACTIVE"}
    )
    made = await accounts.workflow(admin, org_id, team_id)
    await db.libraryagent.delete(where={"id": made.library_agent_id})
    scene = Scene(
        admin=admin,
        member=member,
        org_id=org_id,
        team_id=team_id,
        graph_id=made.graph_id,
    )
    await _save_version(scene, 2)
    try:
        yield scene
    finally:
        await db.expert.delete_many(where={"organizationId": org_id})
        await db.libraryagent.delete_many(where={"organizationId": org_id})
        await db.storelisting.delete_many(where={"owningOrgId": org_id})


@pytest.mark.parametrize("asks", [True, False])
async def test_the_entry_that_stays_takes_the_experts_settings(
    api: httpx.AsyncClient, scene: Scene, asks: bool
) -> None:
    experts = await _entry(scene, 1, asks=asks)
    other = await _entry(scene, 2, asks=not asks)
    expert = await _expert(scene, experts)

    moved = await _patch(api, scene, scene.member, other, graph_version=1)

    assert moved.status_code == 200, moved.text
    assert [entry.id for entry in await _entries(scene)] == [other]
    assert await _runs_with(scene, expert) == (1, asks)


@pytest.mark.parametrize("moving", [True, False])
@pytest.mark.parametrize("giving_way", [True, False])
async def test_when_experts_have_both_the_one_that_asks_wins(
    api: httpx.AsyncClient, scene: Scene, moving: bool, giving_way: bool
) -> None:
    first = await _entry(scene, 1, asks=giving_way)
    second = await _entry(scene, 2, asks=moving)
    has_first, has_second = await _expert(scene, first), await _expert(scene, second)

    moved = await _patch(api, scene, scene.admin, second, graph_version=1)

    assert moved.status_code == 200, moved.text
    asks = moving or giving_way
    assert await _runs_with(scene, has_first) == (1, asks)
    assert await _runs_with(scene, has_second) == (1, asks)


@pytest.mark.parametrize("expert_has_it", [True, False])
@pytest.mark.parametrize("managers", ["ADMINS", "MEMBERS"])
async def test_an_entry_says_who_may_update_it(
    api: httpx.AsyncClient,
    accounts: Accounts,
    scene: Scene,
    expert_has_it: bool,
    managers: str,
) -> None:
    """As an update itself answers. Somebody who only looks at the team can't read the
    entry, and may not."""
    await db.team.update(
        where={"id": scene.team_id},
        data={"expertManagers": managers, "joinPolicy": "OPEN"},
    )
    looks = await accounts.personal()
    general = await db.team.find_first_or_raise(
        where={"orgId": scene.org_id, "isDefault": True}
    )
    await accounts.join(looks, scene.org_id, general.id)
    entry = await _entry(scene, 1, asks=True)
    if expert_has_it:
        await _expert(scene, entry)

    async def told(headers: dict[str, str]) -> bool | None:
        read = await api.get(f"/api/library/agents/{entry}", headers=headers)
        by_graph = await api.get(
            f"/api/library/agents/by-graph/{scene.graph_id}", headers=headers
        )
        batch = await api.get(
            "/api/library/agents/batch", params={"ids": entry}, headers=headers
        )
        assert read.status_code == 200, read.text
        said = read.json()["can_update"]
        assert by_graph.json()["can_update"] is said, by_graph.text
        assert [one["can_update"] for one in batch.json()] == [said], batch.text
        return said

    asking = {
        "member": scene.headers(scene.member),
        "admin": scene.headers(scene.admin),
    }
    answers = {who: await told(headers) for who, headers in asking.items()}

    assert answers == {
        "admin": True,
        "member": managers == "MEMBERS" or not expert_has_it,
    }
    row = await db.libraryagent.find_unique_or_raise(where={"id": entry})
    told = await shared_entries.updatable_entries([row], looks.user_id)
    assert told == {entry: False}
    for who, headers in asking.items():
        updated = await api.patch(
            f"/api/library/agents/{entry}", json={"graph_version": 2}, headers=headers
        )
        assert updated.is_success is answers[who], (who, updated.text)
        await db.libraryagent.update_many(
            where={"id": entry}, data={"agentGraphVersion": 1}
        )


async def test_who_may_update_isnt_said_of_ones_own_nor_in_a_list(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene
) -> None:
    own = await accounts.workflow(scene.member, scene.org_id, scene.team_id)
    shared = await _entry(scene, 1, asks=True)
    headers = scene.headers(scene.member)

    read = await api.get(f"/api/library/agents/{own.library_agent_id}", headers=headers)
    listed = await api.get("/api/library/agents", headers=headers)

    assert read.json()["can_update"] is None
    told = {one["id"]: one["can_update"] for one in listed.json()["agents"]}
    assert told == {own.library_agent_id: None, shared: None}


@pytest.mark.parametrize("who", ["member", "admin"])
async def test_settings_sent_with_the_version_are_for_who_manages_the_experts(
    api: httpx.AsyncClient, scene: Scene, who: str
) -> None:
    experts = await _entry(scene, 1, asks=True)
    other = await _entry(scene, 2, asks=True)
    expert = await _expert(scene, experts)
    person = scene.admin if who == "admin" else scene.member

    moved = await _patch(
        api, scene, person, other, graph_version=1, settings={ASKS: False}
    )

    if who == "admin":
        assert moved.status_code == 200, moved.text
        assert await _runs_with(scene, expert) == (1, False)
        return
    assert moved.status_code == 403, moved.text
    assert EXPERT_HAS_IT in moved.text
    assert {entry.id for entry in await _entries(scene)} == {experts, other}
    assert await _runs_with(scene, expert) == (1, True)


SHOWN = {
    "is_archived": "isArchived",
    "is_hidden": "isHidden",
    "is_favorite": "isFavorite",
    "auto_update_version": "useGraphIsActiveVersion",
}


@pytest.mark.parametrize("field", SHOWN)
@pytest.mark.parametrize("who", ["member", "admin"])
async def test_what_is_sent_with_the_version_is_for_who_manages_the_experts(
    api: httpx.AsyncClient, scene: Scene, who: str, field: str
) -> None:
    """When it would change what the expert has, and then before anything moves."""
    experts = await _entry(scene, 1, asks=True)
    other = await _entry(scene, 2, asks=True)
    expert = await _expert(scene, experts)
    before = await _entries(scene)
    person = scene.admin if who == "admin" else scene.member

    moved = await _patch(api, scene, person, other, graph_version=1, **{field: True})

    if who == "admin":
        assert moved.status_code == 200, moved.text
        [entry] = await _entries(scene)
        assert (entry.id, getattr(entry, SHOWN[field])) == (other, True)
        return
    assert moved.status_code == 403, moved.text
    assert EXPERT_HAS_IT in moved.text
    assert await _entries(scene) == before
    row = await db.expertworkflow.find_first_or_raise(where={"expertId": expert})
    assert row.libraryAgentId == experts


async def test_sent_as_the_expert_has_it_nothing_is_asked(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _expert(scene, await _entry(scene, 1, asks=True))
    other = await _entry(scene, 2, asks=True)

    moved = await _patch(
        api, scene, scene.member, other, graph_version=1, is_archived=False
    )

    assert moved.status_code == 200, moved.text


@pytest.mark.parametrize("field", SHOWN)
@pytest.mark.parametrize("way", ["the version", "the active one"])
async def test_the_entry_that_stays_is_shown_as_the_experts_was(
    api: httpx.AsyncClient, scene: Scene, field: str, way: str
) -> None:
    """The other, which no expert has, was changed before, as any member may."""
    other = await _entry(scene, 2, asks=True)
    expert = await _expert(scene, await _entry(scene, 1, asks=True))
    changed = await _patch(api, scene, scene.member, other, **{field: True})
    assert changed.status_code == 200, changed.text

    if way == "the version":
        moved = await _patch(api, scene, scene.member, other, graph_version=1)
    else:
        moved = await api.put(
            f"/api/graphs/{scene.graph_id}/versions/active",
            json={"active_graph_version": 1},
            headers=scene.headers(scene.member),
        )

    assert moved.status_code == 200, moved.text
    [entry] = await _entries(scene)
    assert (entry.id, getattr(entry, SHOWN[field])) == (other, False)
    assert await _runs_with(scene, expert) == (1, True)


@pytest.mark.parametrize("moving", [True, False])
async def test_when_experts_have_both_it_stays_shown_if_either_was(
    api: httpx.AsyncClient, scene: Scene, moving: bool
) -> None:
    first, second = await _entry(scene, 1, asks=True), await _entry(scene, 2, asks=True)
    await _expert(scene, first)
    await _expert(scene, second)
    await db.libraryagent.update(
        where={"id": second if moving else first},
        data={"isArchived": True, "isHidden": True, "isFavorite": True},
    )

    moved = await _patch(api, scene, scene.admin, second, graph_version=1)

    assert moved.status_code == 200, moved.text
    [entry] = await _entries(scene)
    assert (entry.isArchived, entry.isHidden, entry.isFavorite) == (False, False, True)


async def test_when_experts_have_both_and_neither_is_in_sight_it_stays_out_of_it(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """One is archived and the other hidden."""
    first, second = await _entry(scene, 1, asks=True), await _entry(scene, 2, asks=True)
    await _expert(scene, first)
    await _expert(scene, second)
    await db.libraryagent.update(where={"id": first}, data={"isArchived": True})
    await db.libraryagent.update(where={"id": second}, data={"isHidden": True})

    moved = await _patch(api, scene, scene.admin, second, graph_version=1)

    assert moved.status_code == 200, moved.text
    [entry] = await _entries(scene)
    assert entry.isArchived or entry.isHidden


async def test_a_member_still_saves_the_workflow_that_an_expert_has(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert = await _expert(scene, await _entry(scene, 1, asks=True))
    await _entry(scene, 2, asks=True)
    headers = scene.headers(scene.member)
    read = await api.get(f"/api/graphs/{scene.graph_id}", headers=headers)
    assert read.status_code == 200, read.text

    saved = await api.put(
        f"/api/graphs/{scene.graph_id}",
        json={**read.json(), "description": "Shorter"},
        headers=headers,
    )

    assert saved.status_code == 200, saved.text
    assert await db.agentgraph.count(where={"id": scene.graph_id}) == 3
    assert (await _runs_with(scene, expert))[1] is True


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("older", ["the expert's", "the other"])
@pytest.mark.parametrize("touched_last", ["the expert's", "the other"])
async def test_setting_the_active_version_keeps_them_whichever_entry_comes_first(
    api: httpx.AsyncClient, scene: Scene, version: int, older: str, touched_last: str
) -> None:
    """It names no entry. Nobody is refused, and the oldest one moves, however the
    database returns them."""
    if older == "the expert's":
        experts, other = await _entry(scene, 1, True), await _entry(scene, 2, False)
    else:
        other, experts = await _entry(scene, 2, False), await _entry(scene, 1, True)
    expert = await _expert(scene, experts)
    # A row that is written goes to the end of its table.
    touched = experts if touched_last == "the expert's" else other
    await db.libraryagent.update(where={"id": touched}, data={"isFavorite": False})

    active = await api.put(
        f"/api/graphs/{scene.graph_id}/versions/active",
        json={"active_graph_version": version},
        headers=scene.headers(scene.member),
    )

    assert active.status_code == 200, active.text
    left = [(entry.id, entry.agentGraphVersion) for entry in await _entries(scene)]
    if older == "the expert's" and version == 2:
        assert left == [(experts, 2)]
        runs = 2
    elif older == "the other" and version == 1:
        assert left == [(other, 1)]
        runs = 1
    else:
        assert left == [(experts, 1), (other, 2)]
        runs = 1
    assert await _runs_with(scene, expert) == (runs, True)


async def test_a_deleted_entry_isnt_moved_in_place_of_a_live_one(scene: Scene) -> None:
    gone = await _entry(scene, 1, asks=True)
    await db.libraryagent.update(where={"id": gone}, data={"isDeleted": True})
    live = await _entry(scene, 2, asks=True)
    await _save_version(scene, 3)

    await library_db.update_agent_version_in_library(
        scene.member.user_id, scene.graph_id, 3, scene.org_id, scene.team_id
    )

    versions = {entry.id: entry.agentGraphVersion for entry in await _entries(scene)}
    assert versions == {gone: 1, live: 3}


async def test_an_expert_that_has_the_teams_own_listing_keeps_them_too(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Both entries as the product makes them: the team has published version 1 and
    works on version 2, and its admin gives the expert the listing."""
    own = await _entry(scene, 2, asks=True)
    expert = await _expert(scene)
    await team_expert_workflows.add_marketplace_workflow(
        scene.admin.user_id,
        scene.org_id,
        scene.team_id,
        expert,
        await _publish(scene, 1),
    )
    assert await _runs_with(scene, expert) == (1, True)

    changed = await _patch(api, scene, scene.member, own, settings={ASKS: False})
    assert changed.status_code == 200, changed.text
    moved = await _patch(api, scene, scene.member, own, graph_version=1)

    assert moved.status_code == 200, moved.text
    assert [entry.id for entry in await _entries(scene)] == [own]
    assert await _runs_with(scene, expert) == (1, True)


async def _save_version(scene: Scene, version: int) -> None:
    graph = graph_db.Graph(
        id=scene.graph_id,
        version=version,
        is_active=False,
        name="Brief",
        description="",
    )
    await graph_db.create_graph(
        graph_db.make_graph_model(graph, scene.admin.user_id),
        scene.admin.user_id,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )


async def _entry(scene: Scene, version: int, asks: bool) -> str:
    """One the team keeps for that version."""
    entry = await db.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": scene.graph_id,
            "agentGraphVersion": version,
            "settings": SafeJson({ASKS: asks}),
            **scene.place,
        }
    )
    return entry.id


async def _expert(scene: Scene, *entries: str) -> str:
    expert = await db.expert.create(
        data={
            "name": "Bo",
            "role": "",
            "identity": "You are Bo.",
            "ownerType": OwnerType.TEAM,
            "visibility": ResourceVisibility.TEAM,
            "Workflows": {"create": [{"libraryAgentId": each} for each in entries]},
            **scene.place,
        }
    )
    return expert.id


async def _publish(scene: Scene, version: int) -> str:
    await ensure_profile(scene.admin.user_id, f"{scene.admin.user_id}@example.com")
    listing = await db.storelisting.create(
        data={
            "slug": f"brief-{uuid.uuid4().hex[:8]}",
            "agentGraphId": scene.graph_id,
            "owningUserId": scene.admin.user_id,
            "owningOrgId": scene.org_id,
            "hasApprovedVersion": True,
        }
    )
    published = await db.storelistingversion.create(
        data={
            "storeListingId": listing.id,
            "agentGraphId": scene.graph_id,
            "agentGraphVersion": version,
            "name": "Brief",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
            **scene.place,
        }
    )
    return published.id


async def _patch(
    api: httpx.AsyncClient, scene: Scene, person: Account, entry: str, **sent: object
) -> httpx.Response:
    return await api.patch(
        f"/api/library/agents/{entry}", json=sent, headers=scene.headers(person)
    )


async def _entries(scene: Scene) -> list[prisma.models.LibraryAgent]:
    return await db.libraryagent.find_many(
        where={"agentGraphId": scene.graph_id, "teamId": scene.team_id},
        order={"agentGraphVersion": "asc"},
    )


async def _runs_with(scene: Scene, expert_id: str) -> tuple[int, bool]:
    """The version of the workflow the expert runs for a member, and whether it asks."""
    [version] = await team_expert_chats.versions_given_to_team_expert(
        scene.member.user_id, expert_id, scene.graph_id
    )
    settings = await graph_db.get_team_expert_graph_settings(
        expert_id=expert_id, graph_id=scene.graph_id, graph_version=version
    )
    return version, settings.human_in_the_loop_safe_mode
