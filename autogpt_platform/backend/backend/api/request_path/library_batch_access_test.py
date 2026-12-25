"""The batch read of the library gives a person the entries that
`GET /library/agents/{id}` gives them, and no others. A request to
`GET /library/agents/batch` gets those of the place it names; a caller inside the
backend that names none gets those of every place. End to end through the real app and
Postgres."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OrgMemberStatus
from pydantic import BaseModel

from backend.api.features.library._get_many import get_library_agents_by_ids
from backend.api.request_path.conftest import Account, Accounts
from backend.data import tenancy
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

SUSPENDED = {"status": OrgMemberStatus.SUSPENDED}


class Scene(BaseModel):
    """Entries of one person's own: in their space, in an organization's home and in
    two teams there, and in a team of another organization."""

    person: Account
    org_id: str
    other_org_id: str
    places: dict[str, tuple[str, str | None]]
    entries: dict[str, str]


@pytest_asyncio.fixture(loop_scope="session")
async def scene(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, no_schedules: None
) -> AsyncIterator[Scene]:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    person, owner = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    other_org_id, others_general = await accounts.team_org(owner)
    await accounts.join(person, org_id, general)
    await accounts.join(person, other_org_id, others_general)
    squad = await accounts.team(org_id, owner)
    await prisma.teammember.create(data={"teamId": squad, "userId": person.user_id})
    places: dict[str, tuple[str, str | None]] = {
        "own space": (person.org_id, person.team_id),
        "home": (org_id, None),
        "general": (org_id, general),
        "squad": (org_id, squad),
        "other organization": (other_org_id, others_general),
    }
    entries: dict[str, str] = {}
    for name, (org, team) in places.items():
        graph = await prisma.agentgraph.create(
            data={
                "userId": person.user_id,
                "name": name,
                "organizationId": org,
                "teamId": team,
            }
        )
        entry = await prisma.libraryagent.create(
            data={
                "userId": person.user_id,
                "agentGraphId": graph.id,
                "agentGraphVersion": 1,
                "organizationId": org,
                "teamId": team,
            }
        )
        entries[name] = entry.id
    yield Scene(
        person=person,
        org_id=org_id,
        other_org_id=other_org_id,
        places=places,
        entries=entries,
    )


every_change = pytest.mark.parametrize(
    ("change", "lost"),
    [
        ("nothing", set()),
        ("suspended in the organization", {"home", "general", "squad"}),
        ("removed from the organization", {"home", "general", "squad"}),
        ("the organization deleted", {"home", "general", "squad"}),
        ("suspended in the team", {"squad"}),
        ("removed from the team", {"squad"}),
        ("the team archived", {"squad"}),
    ],
)
# An organization open with no team shows its home and the person's teams there.
SHOWN_WITH_NO_TEAM = {"home", "general", "squad"}


@every_change
async def test_a_request_gets_what_the_single_read_gives_in_the_place_it_names(
    api: httpx.AsyncClient, scene: Scene, change: str, lost: set[str]
) -> None:
    await _apply(change, scene)

    for place, (org, team) in scene.places.items():
        headers = scene.person.headers(org, team)
        if team is None:
            del headers["X-Team-Id"]
        shown = SHOWN_WITH_NO_TEAM if place == "home" else {place}
        expected = [name for name in scene.entries if name in shown - lost]

        batch = await api.get(
            "/api/library/agents/batch",
            params={"ids": list(scene.entries.values())},
            headers=headers,
        )
        # Someone who may not open the place at all is refused.
        assert batch.status_code in ((200, 403) if place in lost else (200,))
        found = [entry["id"] for entry in batch.json()] if batch.is_success else []
        assert found == [scene.entries[name] for name in expected], place

        for name, entry_id in scene.entries.items():
            one = await api.get(f"/api/library/agents/{entry_id}", headers=headers)
            assert (one.status_code == 200) is (name in expected), (place, name)


@every_change
async def test_a_caller_that_names_no_organization_gets_every_place_still_open(
    scene: Scene, change: str, lost: set[str]
) -> None:
    await _apply(change, scene)

    found = await get_library_agents_by_ids(
        list(scene.entries.values()), scene.person.user_id
    )

    expected = [entry for name, entry in scene.entries.items() if name not in lost]
    assert [entry.id for entry in found] == expected


async def test_all_places_are_checked_in_one_query(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[Any] = []
    real = tenancy.prisma.query_raw

    async def query_raw(query: Any, *args: Any, **kwargs: Any) -> Any:
        if query == tenancy._LIVE_MEMBERSHIPS:
            asked.append(args)
        return await real(query, *args, **kwargs)

    monkeypatch.setattr(tenancy.prisma, "query_raw", query_raw)

    found = await get_library_agents_by_ids(
        list(scene.entries.values()), scene.person.user_id
    )

    assert len(found) == 5
    assert len(asked) == 1


async def _apply(change: str, scene: Scene) -> None:
    person = {"userId": scene.person.user_id}
    in_org = {"orgId": scene.org_id, **person}
    in_team = {"teamId": scene.places["squad"][1] or "", **person}
    now = datetime.now(UTC)
    if change == "suspended in the organization":
        await prisma.orgmember.update_many(where=in_org, data=SUSPENDED)
    elif change == "removed from the organization":
        await prisma.orgmember.delete_many(where=in_org)
    elif change == "the organization deleted":
        await prisma.organization.update(
            where={"id": scene.org_id}, data={"deletedAt": now}
        )
    elif change == "suspended in the team":
        await prisma.teammember.update_many(where=in_team, data=SUSPENDED)
    elif change == "removed from the team":
        await prisma.teammember.delete_many(where=in_team)
    elif change == "the team archived":
        await prisma.team.update(
            where={"id": in_team["teamId"]}, data={"archivedAt": now}
        )
    else:
        assert change == "nothing"
