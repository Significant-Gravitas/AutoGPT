"""A key made in the personal organization, end to end: the app's own
`POST /api/api-keys`, the real v2 app, and Postgres.

The app stores every key made in a personal organization pinned to that
organization's default team. Such a key still reaches everything its owner has
in the personal organization, as the app shows a personal user: the rows in its
default team, and those written with no team, as the release before this one
wrote personal work (the personal organization's own rows go to its default
team). It reaches nothing of its owner's company organization, and nothing of
another user's. A key pinned to a team of a company organization is
held to that team (`pinned_key_db_test.py`).

These tests need only Postgres, so they connect Prisma themselves; the
scheduler's own methods run in this process, over jobs held in memory.
"""

import uuid
from collections.abc import AsyncIterator

import fastapi
import httpx
import pytest
import pytest_asyncio
import pytest_mock
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import BaseModel

from backend.api.external.v2.app import v2_app
from backend.api.features.api_keys.routes import router as api_keys_router
from backend.data.auth.api_key import OAUTH_ONLY_PERMISSIONS, APIKeyPermission
from backend.data.db import prisma
from backend.data.org_migration import create_personal_org
from backend.data.organization_settings import with_company_workflow_managers
from backend.util.json import SafeJson

from .key_scope_test_support import (
    InProcessScheduler,
    Rows,
    clean_up,
    ids,
    make_rows,
)

# The owner's rows: in the personal organization's default team, and written
# there with no team, as the release before this one did. Then the rows it
# can't reach: its own in teams
# A and B and at the home of a company organization it is in, and another
# user's in that user's personal organization.
MINE, UNTAGGED = "mine", "untagged"
A, B, HOME, THEIRS = "a", "b", "home", "theirs"
PERSONAL = (MINE, UNTAGGED)
ELSEWHERE = (A, B, HOME, THEIRS)

# The app's own route for making a key.
app = fastapi.FastAPI()
app.include_router(api_keys_router, prefix="/api/api-keys")


class World(BaseModel):
    personal_org: str
    personal_team: str
    key: dict[str, str]
    key_id: str
    rows: dict[str, Rows]

    def ids(self, field: str, *places: str) -> set[str]:
        return {getattr(self.rows[place], field) for place in places}


@pytest_asyncio.fixture(loop_scope="session")
async def world() -> AsyncIterator[World]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    users: list[str] = []
    orgs: list[str] = []
    try:
        yield await _build_world(users, orgs)
    finally:
        try:
            if prisma.is_connected():
                await clean_up(users, orgs)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


async def _build_world(users: list[str], orgs: list[str]) -> World:
    suffix = uuid.uuid4().hex[:8]
    owner, other = [await _user(f"{who}-{suffix}", users) for who in ("owner", "other")]
    personal, theirs = [
        (await create_personal_org(user, user, user)).id for user in (owner, other)
    ]
    orgs.extend([personal, theirs])
    company = await prisma.organization.create(
        data={
            "name": f"Personal keys {suffix}",
            "slug": f"personal-keys-{suffix}",
            # Its plain members save in its home as well.
            "settings": SafeJson(with_company_workflow_managers({}, "MEMBERS")),
        }
    )
    orgs.append(company.id)
    await prisma.orgmember.create(
        data={"orgId": company.id, "userId": owner, "status": "ACTIVE"}
    )
    teams: dict[str, str | None] = {HOME: None}
    for place in (A, B):
        team = await prisma.team.create(
            data={"name": f"Team {place}", "orgId": company.id}
        )
        await prisma.teammember.create(
            data={"teamId": team.id, "userId": owner, "status": "ACTIVE"}
        )
        teams[place] = team.id
    personal_team = await _default_team(personal)
    key, key_id = await _key_made_in_the_app(owner)
    rows = {
        MINE: await make_rows(owner, personal, personal_team, MINE, company=False),
        UNTAGGED: await make_rows(owner, personal, None, UNTAGGED, company=False),
        THEIRS: await make_rows(
            other, theirs, await _default_team(theirs), THEIRS, company=False
        ),
    }
    for place in (A, B, HOME):
        rows[place] = await make_rows(
            owner, company.id, teams[place], place, company=True
        )
    return World(
        personal_org=personal,
        personal_team=personal_team,
        key={"X-API-Key": key},
        key_id=key_id,
        rows=rows,
    )


async def _user(tag: str, users: list[str]) -> str:
    user = f"personal-key-{tag}"
    await prisma.user.create(data={"id": user, "email": f"{user}@example.com"})
    users.append(user)
    return user


async def _default_team(organization_id: str) -> str:
    team = await prisma.team.find_first(
        where={"orgId": organization_id, "isDefault": True}
    )
    assert team is not None
    return team.id


async def _key_made_in_the_app(user: str) -> tuple[str, str]:
    """A key made the way the app's API keys page makes one: no team asked for,
    and no organization or team header, so the personal organization's."""
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": user,
        "role": "user",
        "email": f"{user}@example.com",
    }
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            made = await client.post(
                "/api/api-keys",
                json={
                    "name": "Personal",
                    "permissions": sorted(
                        p.value for p in set(APIKeyPermission) - OAUTH_ONLY_PERMISSIONS
                    ),
                },
            )
    finally:
        app.dependency_overrides.clear()
    assert made.status_code == 200, made.text
    return made.json()["plain_text_key"], made.json()["api_key"]["id"]


@pytest.fixture
def scheduler(world: World, mocker: pytest_mock.MockFixture) -> InProcessScheduler:
    """A schedule in each place, made afresh for each test."""
    in_process = InProcessScheduler(world.rows.values())
    mocker.patch(
        "backend.api.external.v2.schedules.get_scheduler_client",
        return_value=in_process,
    )
    return in_process


@pytest.fixture(autouse=True)
def no_background_work(mocker: pytest_mock.MockFixture) -> None:
    mocker.patch("backend.api.features.library.db.add_generated_agent_image")
    mocker.patch("backend.api.features.library.db.schedule_library_agent_embedding")


@pytest_asyncio.fixture(loop_scope="session")
async def v2(world: World) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=v2_app), base_url="http://test"
    ) as client:
        yield client


READS = {
    "graph": "/graphs/{}",
    "run": "/runs/{}",
    "entry": "/library/agents/{}",
    "preset": "/library/presets/{}",
    "folder": "/library/folders/{}",
}
LISTS = {
    "/graphs": "graph",
    "/runs": "run",
    "/library/agents": "entry",
    "/library/folders": "folder",
    "/library/folders/tree": "folder",
}


@pytest.mark.asyncio(loop_scope="session")
async def test_the_app_stores_a_personal_key_pinned_to_the_default_team(
    world: World,
):
    """What the rest of this file is about: the key is stored restricted."""
    key = await prisma.apikey.find_unique(where={"id": world.key_id})

    assert key is not None
    assert (key.organizationId, key.teamIdRestriction) == (
        world.personal_org,
        world.personal_team,
    )


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("kind", list(READS))
@pytest.mark.parametrize("place", PERSONAL)
async def test_a_personal_key_reads_its_owners_rows_in_and_outside_the_team(
    v2: httpx.AsyncClient, world: World, kind: str, place: str
):
    read = await v2.get(
        READS[kind].format(getattr(world.rows[place], kind)), headers=world.key
    )

    assert read.status_code == 200, read.text


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("kind", list(READS))
@pytest.mark.parametrize("place", ELSEWHERE)
async def test_a_personal_key_cant_read_rows_elsewhere(
    v2: httpx.AsyncClient, world: World, kind: str, place: str
):
    """Not its owner's in the company organization, nor another user's."""
    path = READS[kind]

    read = await v2.get(
        path.format(getattr(world.rows[place], kind)), headers=world.key
    )

    assert read.status_code == 404, read.text


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("path", list(LISTS))
async def test_a_personal_key_lists_its_owners_personal_rows_only(
    v2: httpx.AsyncClient, world: World, path: str
):
    listed = await v2.get(path, headers=world.key)

    assert listed.status_code == 200, listed.text
    assert ids(listed) == world.ids(LISTS[path], *PERSONAL)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_personal_key_lists_its_owners_presets_in_the_personal_org(
    v2: httpx.AsyncClient, world: World
):
    listed = await v2.get("/library/presets", headers=world.key)

    assert listed.status_code == 200, listed.text
    assert world.rows[MINE].preset in ids(listed)
    assert not ids(listed) & world.ids("preset", *ELSEWHERE)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_personal_key_lists_and_deletes_only_its_owners_schedules(
    v2: httpx.AsyncClient, world: World, scheduler: InProcessScheduler
):
    """In the personal organization, with or without a team; not its owner's
    in the company organization, nor another user's."""
    listed = await v2.get("/schedules", headers=world.key)
    refused = [
        await v2.delete(f"/schedules/{world.rows[place].schedule}", headers=world.key)
        for place in ELSEWHERE
    ]

    assert listed.status_code == 200, listed.text
    assert ids(listed) == world.ids("schedule", *PERSONAL)
    for answer in refused:
        assert answer.status_code == 404, answer.text
    assert world.ids("schedule", *ELSEWHERE) <= set(scheduler.jobs)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_personal_key_files_its_owners_entry_in_their_folder(
    v2: httpx.AsyncClient, world: World
):
    """The owner's folder in the personal organization, which the key
    reaches, takes their entry there."""
    rows = world.rows[MINE]
    try:
        filed = await v2.patch(
            f"/library/agents/{rows.entry}",
            headers=world.key,
            json={"folder_id": rows.folder},
        )

        assert filed.status_code == 200, filed.text
        entry = await prisma.libraryagent.find_unique(where={"id": rows.entry})
        assert entry is not None and entry.folderId == rows.folder
    finally:
        await prisma.libraryagent.update(
            where={"id": rows.entry}, data={"Folder": {"disconnect": True}}
        )
