"""`GET /library/agents/batch` answers with the entries that `GET /library/agents/{id}`
gives the person, each where it is, and leaves out the others. End to end through the
real app and Postgres."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OrgMemberStatus
from pydantic import BaseModel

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


@pytest.mark.parametrize(
    ("change", "left_out"),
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
async def test_the_batch_read_follows_the_single_reads_access(
    api: httpx.AsyncClient, scene: Scene, change: str, left_out: set[str]
) -> None:
    await _apply(change, scene)

    found = await _batch(api, scene, list(scene.entries.values()))

    expected = [name for name in scene.entries if name not in left_out]
    assert found == [scene.entries[name] for name in expected]
    for name, (org, team) in scene.places.items():
        headers = scene.person.headers(org, team)
        if team is None:
            del headers["X-Team-Id"]
        one = await api.get(
            f"/api/library/agents/{scene.entries[name]}", headers=headers
        )
        assert (one.status_code == 200) is (name in expected), (name, one.text)


async def test_all_places_are_checked_in_one_query(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[Any] = []
    real = tenancy.prisma.query_raw

    async def query_raw(query: Any, *args: Any, **kwargs: Any) -> Any:
        if query == tenancy._LIVE_MEMBERSHIPS:
            asked.append(args)
        return await real(query, *args, **kwargs)

    monkeypatch.setattr(tenancy.prisma, "query_raw", query_raw)

    assert len(await _batch(api, scene, list(scene.entries.values()))) == 5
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


async def _batch(api: httpx.AsyncClient, scene: Scene, ids: list[str]) -> list[str]:
    answer = await api.get(
        "/api/library/agents/batch",
        params={"ids": ids},
        headers=scene.person.headers(),
    )
    assert answer.status_code == 200, answer.text
    return [entry["id"] for entry in answer.json()]
