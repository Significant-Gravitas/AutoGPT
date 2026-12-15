"""A key pinned to a team, end to end: the real v2 app, real API keys, and an
organization with two teams and its home in Postgres.

The key reaches only its own team's workflows, runs, library, presets,
folders and schedules. Another team's, and the organization's home ones,
answer 404 by id and are left out of lists, and a delete of another team's
schedule changes nothing. A key of the same user that isn't pinned reaches
all of them, as before.

These tests need only Postgres, so they connect Prisma themselves; the
scheduler's own methods run in this process, over jobs held in memory.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from unittest.mock import MagicMock

import httpx
import pytest
import pytest_asyncio
import pytest_mock
from prisma.enums import APIKeyPermission, OwnerType
from pydantic import BaseModel

from backend.api.external.v2.app import v2_app
from backend.api.features.library._add_to_library import library_scope_key
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data.auth import api_key
from backend.data.db import prisma
from backend.data.org_migration import create_personal_org
from backend.executor.scheduler import (
    GraphExecutionJobArgs,
    GraphExecutionJobInfo,
    Scheduler,
)

# Where the rows are: team A, which the key is pinned to, team B, and the
# organization's home, which has no team.
A, B, HOME = "a", "b", "home"
PLACES = (A, B, HOME)


def secret(place: str) -> str:
    """The input of the run in *place*, which only that place may read."""
    return f"notes only {place} should read"


class Rows(BaseModel):
    """One of each row a team owns, in one place of the organization."""

    team: str | None
    graph: str
    graph_version: int
    entry: str
    run: str
    preset: str
    folder: str
    schedule: str


class World(BaseModel):
    """One user in teams A and B of one organization, with rows in A, B and
    the organization's home, and two keys: one pinned to A, one not."""

    org: str
    user: str
    pinned: dict[str, str]
    unpinned: dict[str, str]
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
                await _clean_up(users, orgs)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


async def _build_world(users: list[str], orgs: list[str]) -> World:
    suffix = uuid.uuid4().hex[:8]
    user = f"pinned-key-{suffix}"
    await prisma.user.create(data={"id": user, "email": f"{user}@example.com"})
    users.append(user)
    orgs.append((await create_personal_org(user, user, user)).id)
    org = await prisma.organization.create(
        data={"name": f"Pinned keys {suffix}", "slug": f"pinned-keys-{suffix}"}
    )
    orgs.append(org.id)
    await prisma.orgmember.create(
        data={"orgId": org.id, "userId": user, "status": "ACTIVE"}
    )
    teams: dict[str, str | None] = {HOME: None}
    for place in (A, B):
        team = await prisma.team.create(data={"name": f"Team {place}", "orgId": org.id})
        await prisma.teammember.create(
            data={"teamId": team.id, "userId": user, "status": "ACTIVE"}
        )
        teams[place] = team.id
    return World(
        org=org.id,
        user=user,
        pinned={"X-API-Key": await _key(user, org.id, teams[A])},
        unpinned={"X-API-Key": await _key(user, org.id)},
        rows={
            place: await _rows(user, org.id, teams[place], place) for place in PLACES
        },
    )


async def _rows(user: str, org: str, team: str | None, place: str) -> Rows:
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name=f"Workflow {place}", description=""), user
        ),
        user,
        organization_id=org,
        team_id=team,
    )
    # New work in a team organization belongs to its team or the organization.
    entry = await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM if team else OwnerType.ORG,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": True,
            "organizationId": org,
            "teamId": team,
            "scopeKey": library_scope_key(org, team),
        }
    )
    run = await execution_db.create_graph_execution(
        graph_id=graph.id,
        graph_version=graph.version,
        starting_nodes_input=[],
        inputs={"brief": secret(place)},
        user_id=user,
        organization_id=org,
        team_id=team,
    )
    preset = await prisma.agentpreset.create(
        data={
            "userId": user,
            "name": f"Preset {place}",
            "description": "",
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": org,
            "teamId": team,
        }
    )
    folder = await prisma.libraryfolder.create(
        data={
            "userId": user,
            "name": f"Folder {place}",
            "organizationId": org,
            "teamId": team,
        }
    )
    return Rows(
        team=team,
        graph=graph.id,
        graph_version=graph.version,
        entry=entry.id,
        run=run.id,
        preset=preset.id,
        folder=folder.id,
        schedule=str(uuid.uuid4()),
    )


async def _key(user_id: str, organization_id: str, team_id: str | None = None) -> str:
    _, plaintext = await api_key.create_api_key(
        name="pinned keys",
        user_id=user_id,
        permissions=list(APIKeyPermission),
        organization_id=organization_id,
        team_id_restriction=team_id,
    )
    return plaintext


async def _clean_up(users: list[str], orgs: list[str]) -> None:
    mine = {"OR": [{"userId": {"in": users}}, {"organizationId": {"in": orgs}}]}
    await prisma.agentpreset.delete_many(where=mine)
    await prisma.libraryfolder.delete_many(where=mine)
    await prisma.agentgraphexecution.delete_many(where=mine)
    await prisma.libraryagent.delete_many(where=mine)
    await prisma.agentgraph.delete_many(where=mine)
    await prisma.user.delete_many(where={"id": {"in": users}})
    await prisma.organization.delete_many(where={"id": {"in": orgs}})


class InProcessScheduler:
    """The scheduler service's own listing and delete, run in this process
    over ``jobs``, which stand for its jobstore. A schedule asked for is only
    recorded in ``added``."""

    def __init__(self, jobs: dict[str, MagicMock]) -> None:
        self.jobs = jobs
        self.added: list[dict] = []
        self.service = Scheduler(register_system_tasks=False)
        self.service.scheduler = MagicMock(
            get_jobs=lambda jobstore: list(jobs.values()),
            get_job=lambda job_id, jobstore: jobs.get(job_id),
        )

    async def get_graph_execution_schedules(self, **kwargs):
        return self.service.get_graph_execution_schedules(**kwargs)

    async def delete_schedule(self, schedule_id: str, user_id: str, **kwargs):
        return self.service.delete_graph_execution_schedule(
            schedule_id, user_id, **kwargs
        )

    async def add_execution_schedule(self, **kwargs) -> GraphExecutionJobInfo:
        self.added.append(kwargs)
        return GraphExecutionJobInfo(
            id=str(uuid.uuid4()),
            name=kwargs["name"],
            next_run_time="",
            user_id=kwargs["user_id"],
            graph_id=kwargs["graph_id"],
            graph_version=kwargs["graph_version"],
            cron=kwargs["cron"],
            input_data=kwargs["input_data"],
            organization_id=kwargs["organization_id"],
            team_id=kwargs["team_id"],
        )


@pytest.fixture
def scheduler(world: World, mocker: pytest_mock.MockFixture) -> InProcessScheduler:
    """A schedule in each place, made afresh for each test."""
    jobs: dict[str, MagicMock] = {}
    for rows in world.rows.values():
        jobs[rows.schedule] = _job(jobs, rows, world.user, world.org)
    in_process = InProcessScheduler(jobs)
    mocker.patch(
        "backend.api.external.v2.schedules.get_scheduler_client",
        return_value=in_process,
    )
    return in_process


def _job(jobs: dict[str, MagicMock], rows: Rows, user: str, org: str) -> MagicMock:
    job = MagicMock()
    job.id = rows.schedule
    job.name = "Weekly"
    job.kwargs = GraphExecutionJobArgs(
        schedule_id=rows.schedule,
        user_id=user,
        graph_id=rows.graph,
        graph_version=rows.graph_version,
        cron="0 9 * * 1",
        input_data={},
        organization_id=org,
        team_id=rows.team,
    ).model_dump()
    job.next_run_time = datetime(2027, 1, 4, 9, tzinfo=timezone.utc)
    job.trigger.timezone = "UTC"
    job.remove = lambda: jobs.pop(rows.schedule)
    return job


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


# Each listing, and the kind of row it lists; then the by-id read of each kind.
LISTS = {
    "/graphs": "graph",
    "/runs": "run",
    "/library/agents": "entry",
    "/library/presets": "preset",
    "/library/folders": "folder",
    "/library/folders/tree": "folder",
}
READS = {
    "graph": "/graphs/{}",
    "run": "/runs/{}",
    "entry": "/library/agents/{}",
    "preset": "/library/presets/{}",
    "folder": "/library/folders/{}",
}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("path", list(LISTS))
async def test_a_pinned_key_lists_only_its_teams_rows(
    v2: httpx.AsyncClient, world: World, path: str
):
    """Not another team's, and not the organization's home ones."""
    listed = await v2.get(path, headers=world.pinned)

    assert listed.status_code == 200, listed.text
    assert _ids(listed) == world.ids(LISTS[path], A)
    assert listed.json()["total_count"] == 1
    for place in (B, HOME):
        assert secret(place) not in listed.text


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("kind", list(READS))
@pytest.mark.parametrize("place", [B, HOME])
async def test_a_pinned_key_cant_read_rows_outside_its_team(
    v2: httpx.AsyncClient, world: World, kind: str, place: str
):
    """404, as for a row that doesn't exist, so its id isn't confirmed."""
    row = getattr(world.rows[place], kind)

    refused = await v2.get(READS[kind].format(row), headers=world.pinned)
    own = await v2.get(
        READS[kind].format(getattr(world.rows[A], kind)), headers=world.pinned
    )

    assert refused.status_code == 404, refused.text
    assert secret(place) not in refused.text
    assert own.status_code == 200, own.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pinned_key_reads_its_own_teams_run_in_full(
    v2: httpx.AsyncClient, world: World
):
    read = await v2.get(f"/runs/{world.rows[A].run}", headers=world.pinned)

    assert read.status_code == 200, read.text
    assert read.json()["inputs"] == {"brief": secret(A)}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("place", [B, HOME])
async def test_a_pinned_key_cant_reach_another_places_workflow_by_its_paths(
    v2: httpx.AsyncClient, world: World, place: str
):
    """The routes under a workflow's id are held to the team too."""
    graph = world.rows[place].graph

    answers = [
        await v2.get(f"/graphs/{graph}/versions", headers=world.pinned),
        await v2.get(f"/graphs/{graph}/library-agent", headers=world.pinned),
        await v2.get(f"/graphs/{graph}/blocks", headers=world.pinned),
        await v2.get(f"/graphs/{graph}/credentials", headers=world.pinned),
        await v2.patch(
            f"/graphs/{graph}/settings",
            headers=world.pinned,
            json={"human_in_the_loop_safe_mode": False},
        ),
        await v2.get(
            f"/library/agents/{world.rows[place].entry}/credentials",
            headers=world.pinned,
        ),
    ]

    for answer in answers:
        assert answer.status_code == 404, f"{answer.request.url}: {answer.text}"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("place", [B, HOME])
async def test_a_pinned_key_cant_change_rows_outside_its_team(
    v2: httpx.AsyncClient, world: World, place: str, scheduler: InProcessScheduler
):
    """Each answers 404 and the row is still there, unchanged: no new version
    of the workflow, and no preset or schedule made for it."""
    rows = world.rows[place]
    on_its_workflow = {"graph_id": rows.graph, "graph_version": rows.graph_version}

    answers = [
        await v2.put(
            f"/graphs/{rows.graph}",
            headers=world.pinned,
            json={"name": "Rewritten", "description": "", "nodes": [], "links": []},
        ),
        await v2.put(
            f"/graphs/{rows.graph}/versions/active",
            headers=world.pinned,
            json={"active_graph_version": rows.graph_version},
        ),
        await v2.post(
            "/library/presets",
            headers=world.pinned,
            json={"name": "Another preset", **on_its_workflow},
        ),
        await v2.post(
            "/schedules",
            headers=world.pinned,
            json={"name": "Another schedule", "cron": "0 9 * * 1", **on_its_workflow},
        ),
        await v2.delete(f"/runs/{rows.run}", headers=world.pinned),
        await v2.post(f"/runs/{rows.run}/stop", headers=world.pinned),
        await v2.post(f"/runs/{rows.run}/share", headers=world.pinned),
        await v2.delete(f"/library/agents/{rows.entry}", headers=world.pinned),
        await v2.delete(f"/library/presets/{rows.preset}", headers=world.pinned),
        await v2.delete(f"/library/folders/{rows.folder}", headers=world.pinned),
    ]

    for answer in answers:
        assert answer.status_code == 404, f"{answer.request.url}: {answer.text}"
    assert await prisma.agentgraph.count(where={"id": rows.graph}) == 1
    assert await prisma.agentpreset.count(where={"agentGraphId": rows.graph}) == 1
    assert not scheduler.added
    run = await prisma.agentgraphexecution.find_unique(where={"id": rows.run})
    assert run is not None and not run.isDeleted and not run.isShared
    entry = await prisma.libraryagent.find_unique(where={"id": rows.entry})
    assert entry is not None and not entry.isDeleted
    preset = await prisma.agentpreset.find_unique(where={"id": rows.preset})
    assert preset is not None and not preset.isDeleted
    folder = await prisma.libraryfolder.find_unique(where={"id": rows.folder})
    assert folder is not None and not folder.isDeleted


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pinned_key_lists_and_deletes_only_its_teams_schedules(
    v2: httpx.AsyncClient, world: World, scheduler: InProcessScheduler
):
    """The scheduler keeps the organization's home schedules beside a team's;
    the key sees neither those nor another team's, and can't delete them."""
    listed = await v2.get("/schedules", headers=world.pinned)
    others = [
        await v2.delete(
            f"/schedules/{world.rows[place].schedule}", headers=world.pinned
        )
        for place in (B, HOME)
    ]

    assert listed.status_code == 200, listed.text
    assert _ids(listed) == world.ids("schedule", A)
    for answer in others:
        assert answer.status_code == 404, answer.text
    assert set(scheduler.jobs) == world.ids("schedule", *PLACES)

    own = await v2.delete(f"/schedules/{world.rows[A].schedule}", headers=world.pinned)

    assert own.status_code == 204, own.text
    assert set(scheduler.jobs) == world.ids("schedule", B, HOME)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pinned_key_makes_presets_and_schedules_in_its_team(
    v2: httpx.AsyncClient, world: World, scheduler: InProcessScheduler
):
    """On its own team's workflow, made in that team."""
    rows = world.rows[A]
    on_its_workflow = {"graph_id": rows.graph, "graph_version": rows.graph_version}

    preset = await v2.post(
        "/library/presets",
        headers=world.pinned,
        json={"name": "Own preset", **on_its_workflow},
    )
    schedule = await v2.post(
        "/schedules",
        headers=world.pinned,
        json={"name": "Own schedule", "cron": "0 9 * * 1", **on_its_workflow},
    )

    assert preset.status_code == 201, preset.text
    made = preset.json()
    assert (made["organization_id"], made["team_id"]) == (world.org, rows.team)
    removed = await v2.delete(f"/library/presets/{made['id']}", headers=world.pinned)
    assert removed.status_code == 204, removed.text
    assert schedule.status_code == 201, schedule.text
    assert [(s["organization_id"], s["team_id"]) for s in scheduler.added] == [
        (world.org, rows.team)
    ]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("path", list(LISTS))
async def test_a_key_that_isnt_pinned_still_lists_every_place(
    v2: httpx.AsyncClient, world: World, path: str
):
    """Its owner's rows in both teams and at the organization's home, as
    before. Folders list one place at a time, the request's, as before."""
    kind = LISTS[path]
    listed = await v2.get(path, headers=world.unpinned)

    assert listed.status_code == 200, listed.text
    if kind == "folder":
        assert _ids(listed) == world.ids(kind, HOME)
    else:
        assert _ids(listed) == world.ids(kind, *PLACES)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("kind", ["graph", "run", "entry", "preset"])
@pytest.mark.parametrize("place", PLACES)
async def test_a_key_that_isnt_pinned_still_reads_every_place(
    v2: httpx.AsyncClient, world: World, kind: str, place: str
):
    read = await v2.get(
        READS[kind].format(getattr(world.rows[place], kind)), headers=world.unpinned
    )

    assert read.status_code == 200, read.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_key_that_isnt_pinned_still_lists_every_schedule(
    v2: httpx.AsyncClient, world: World, scheduler: InProcessScheduler
):
    listed = await v2.get("/schedules", headers=world.unpinned)

    assert listed.status_code == 200, listed.text
    assert _ids(listed) == world.ids("schedule", *PLACES)


def _ids(response: httpx.Response) -> set[str]:
    return {item["id"] for item in response.json()["items"]}
