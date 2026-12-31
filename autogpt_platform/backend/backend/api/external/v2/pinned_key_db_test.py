"""A key pinned to a team, end to end: the real v2 app, real API keys, and an
organization with two teams and its home in Postgres.

The key reaches only its own team's workflows, runs, library, presets,
folders and schedules. Another team's, and the organization's home ones,
answer 404 by id and are left out of lists, and a delete of another team's
schedule changes nothing. A key of the same user that isn't pinned reaches
all of them: a team narrows nothing such a key reads.

These tests need only Postgres, so they connect Prisma themselves; the
scheduler's own methods run in this process, over jobs held in memory.
"""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import pytest
import pytest_asyncio
import pytest_mock
from prisma.enums import (
    AgentExecutionStatus,
    GrantCapability,
    GrantPrincipalType,
    OwnerType,
    SubmissionStatus,
)
from pydantic import BaseModel

from backend.api.external.v2.app import v2_app
from backend.api.features.library._add_to_library import library_scope_key
from backend.data.db import prisma
from backend.data.org_migration import create_personal_org
from backend.data.organization_settings import with_company_workflow_managers
from backend.util.json import SafeJson

from .key_scope_test_support import (
    InProcessScheduler,
    Rows,
    clean_up,
    ids,
    make_key,
    make_rows,
    secret,
)

# Where the rows are: team A, which the key is pinned to, team B, and the
# organization's home, which has no team.
A, B, HOME = "a", "b", "home"
PLACES = (A, B, HOME)
# What a run is in before it ends: a stop that went through would end it.
STOPPABLE = {
    AgentExecutionStatus.INCOMPLETE,
    AgentExecutionStatus.QUEUED,
    AgentExecutionStatus.RUNNING,
    AgentExecutionStatus.REVIEW,
}


class World(BaseModel):
    """One user, the admin of teams A and B of one organization, with rows in
    A, B and the organization's home, and two keys: one pinned to A, one
    not."""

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
                await clean_up(users, orgs)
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
        data={
            "name": f"Pinned keys {suffix}",
            "slug": f"pinned-keys-{suffix}",
            # Its plain members save in its home as well.
            "settings": SafeJson(with_company_workflow_managers({}, "MEMBERS")),
        }
    )
    orgs.append(org.id)
    await prisma.orgmember.create(
        data={"orgId": org.id, "userId": user, "status": "ACTIVE"}
    )
    teams: dict[str, str | None] = {HOME: None}
    for place in (A, B):
        team = await prisma.team.create(data={"name": f"Team {place}", "orgId": org.id})
        # Its admin: deleting there takes that role, as in the web app.
        await prisma.teammember.create(
            data={
                "teamId": team.id,
                "userId": user,
                "status": "ACTIVE",
                "isAdmin": True,
            }
        )
        teams[place] = team.id
    return World(
        org=org.id,
        user=user,
        pinned={"X-API-Key": await make_key(user, org.id, teams[A])},
        unpinned={"X-API-Key": await make_key(user, org.id)},
        rows={
            place: await make_rows(user, org.id, teams[place], place, company=True)
            for place in PLACES
        },
    )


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
    assert ids(listed) == world.ids(LISTS[path], A)
    assert listed.json()["total_count"] == 1
    for place in (B, HOME):
        assert secret(place) not in listed.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pinned_key_lists_a_workflow_shared_with_its_team(
    v2: httpx.AsyncClient, world: World
):
    """As it opens one by id: listed, counted and paged with its team's own.
    One shared with another team is neither listed nor opened."""
    team_a, team_b = world.rows[A].team, world.rows[B].team
    assert team_a is not None and team_b is not None
    async with _shared(world, B, team_a), _shared(world, HOME, team_b):
        listed = await v2.get("/graphs", headers=world.pinned)
        pages = await _pages_of(v2, "/graphs", world.pinned)
        opened = await v2.get(f"/graphs/{world.rows[B].graph}", headers=world.pinned)
        refused = await v2.get(
            f"/graphs/{world.rows[HOME].graph}", headers=world.pinned
        )

    assert listed.status_code == 200, listed.text
    assert ids(listed) == world.ids("graph", A, B)
    assert listed.json()["total_count"] == 2
    assert [len(page["items"]) for page in pages] == [1, 1]
    assert {page["total_count"] for page in pages} == {2}
    assert {item["id"] for page in pages for item in page["items"]} == world.ids(
        "graph", A, B
    )
    assert opened.status_code == 200, opened.text
    assert refused.status_code == 404, refused.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pinned_key_lists_a_workflow_in_its_teams_library(
    v2: httpx.AsyncClient, world: World
):
    """Submitted to the marketplace and added to the user's library in the
    key's team, another team's workflow opens by id through that entry, so
    the key's listing holds and counts it too."""
    team_a = world.rows[A].team
    assert team_a is not None
    async with _in_library(world, B, team_a):
        listed = await v2.get("/graphs", headers=world.pinned)
        opened = await v2.get(f"/graphs/{world.rows[B].graph}", headers=world.pinned)

    assert listed.status_code == 200, listed.text
    assert ids(listed) == world.ids("graph", A, B)
    assert listed.json()["total_count"] == 2
    assert opened.status_code == 200, opened.text


@asynccontextmanager
async def _shared(world: World, place: str, team_id: str) -> AsyncIterator[None]:
    """The workflow in *place* shared with team *team_id* to view, following
    its active version, while this is open."""
    rows = world.rows[place]
    grant = await prisma.agentgraphgrant.create(
        data={
            "agentGraphId": rows.graph,
            "agentGraphVersion": rows.graph_version,
            "followLatest": True,
            "principalType": GrantPrincipalType.TEAM,
            "principalId": team_id,
            "capability": GrantCapability.VIEW,
            "organizationId": world.org,
            "createdByUserId": world.user,
        }
    )
    try:
        yield
    finally:
        await prisma.agentgraphgrant.delete(where={"id": grant.id})


@asynccontextmanager
async def _in_library(world: World, place: str, team_id: str) -> AsyncIterator[None]:
    """The workflow in *place* submitted to the marketplace, and added to the
    user's library in team *team_id*, while this is open."""
    rows = world.rows[place]
    suffix = uuid.uuid4().hex[:8]
    profile = await prisma.profile.create(
        data={
            "userId": world.user,
            "name": "Creator",
            "username": f"pinned-creator-{suffix}",
            "description": "",
            "links": [],
        }
    )
    listing = await prisma.storelisting.create(
        data={
            "slug": f"pinned-listing-{suffix}",
            "agentGraphId": rows.graph,
            "owningUserId": world.user,
            "owningOrgId": world.org,
        }
    )
    version = await prisma.storelistingversion.create(
        data={
            "storeListingId": listing.id,
            "organizationId": world.org,
            "teamId": rows.team,
            "version": 1,
            "agentGraphId": rows.graph,
            "agentGraphVersion": rows.graph_version,
            "name": f"Workflow {place}",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.PENDING,
        }
    )
    entry = await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.USER,
            "userId": world.user,
            "agentGraphId": rows.graph,
            "agentGraphVersion": rows.graph_version,
            "isCreatedByUser": False,
            "organizationId": world.org,
            "teamId": team_id,
            "scopeKey": library_scope_key(world.org, team_id),
        }
    )
    try:
        yield
    finally:
        await prisma.libraryagent.delete(where={"id": entry.id})
        await prisma.storelistingversion.delete(where={"id": version.id})
        await prisma.storelisting.delete(where={"id": listing.id})
        await prisma.profile.delete(where={"id": profile.id})


async def _pages_of(
    v2: httpx.AsyncClient, path: str, headers: dict[str, str]
) -> list[dict]:
    """Every page of *path*, one item a page, following `next_cursor`."""
    pages: list[dict] = []
    params: dict[str, str | int] = {"limit": 1}
    while True:
        page = await v2.get(path, params=params, headers=headers)
        assert page.status_code == 200, page.text
        pages.append(page.json())
        if not (cursor := page.json()["next_cursor"]):
            return pages
        params = {"limit": 1, "cursor": cursor}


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
@pytest.mark.parametrize("fork", [False, True], ids=["read", "fork"])
async def test_a_pinned_key_cant_tell_another_teams_entry_from_a_missing_one(
    v2: httpx.AsyncClient, world: World, fork: bool
):
    """Team B's library entry and an id that names nothing answer with the
    same 404 and words, a fork's source as a read."""
    call = v2.post if fork else v2.get
    path = "/library/agents/{}/fork" if fork else "/library/agents/{}"
    others, missing_id = world.rows[B].entry, _new_id()

    other = await call(path.format(others), headers=world.pinned)
    missing = await call(path.format(missing_id), headers=world.pinned)

    assert other.status_code == missing.status_code == 404, other.text
    assert _message(other).replace(others, "#") == _message(missing).replace(
        missing_id, "#"
    )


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
    of the workflow, no preset or schedule made for it, and its run still
    waiting to run, not stopped."""
    rows = world.rows[place]
    on_its_workflow = {"graph_id": rows.graph, "graph_version": rows.graph_version}
    waiting = await prisma.agentgraphexecution.find_unique(where={"id": rows.run})
    assert waiting is not None
    assert waiting.executionStatus in STOPPABLE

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
    assert run.executionStatus == waiting.executionStatus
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
    assert ids(listed) == world.ids("schedule", A)
    for answer in others:
        assert answer.status_code == 404, answer.text
    assert set(scheduler.jobs) == world.ids("schedule", *PLACES)

    own = await v2.delete(f"/schedules/{world.rows[A].schedule}", headers=world.pinned)

    assert own.status_code == 204, own.text
    assert set(scheduler.jobs) == world.ids("schedule", B, HOME)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("key", ["pinned", "unpinned"])
async def test_a_key_cant_delete_a_schedule_someone_else_owns(
    v2: httpx.AsyncClient, world: World, scheduler: InProcessScheduler, key: str
):
    """A teammate's schedule in team A, which the key lists, answers its
    delete with the same 404 and words as a schedule that doesn't exist, and
    stays."""
    theirs = world.rows[A].model_copy(
        update={"user": f"teammate-{uuid.uuid4().hex[:8]}", "schedule": _new_id()}
    )
    scheduler.hold(theirs)
    headers = getattr(world, key)
    missing_id = _new_id()

    listed = await v2.get("/schedules", headers=headers)
    refused = await v2.delete(f"/schedules/{theirs.schedule}", headers=headers)
    missing = await v2.delete(f"/schedules/{missing_id}", headers=headers)

    assert theirs.schedule in ids(listed)
    assert refused.status_code == missing.status_code == 404, refused.text
    assert _message(refused).replace(theirs.schedule, "#") == _message(missing).replace(
        missing_id, "#"
    )
    assert theirs.schedule in scheduler.jobs


def _new_id() -> str:
    return str(uuid.uuid4())


def _message(answer: httpx.Response) -> str:
    return answer.json()["error"]["message"]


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
async def test_a_key_that_isnt_pinned_makes_presets_where_the_request_acts(
    v2: httpx.AsyncClient, world: World
):
    """As the app makes them: on team A's workflow in team A, when the
    request selects it; on the home's workflow at the home; and not on team
    A's workflow from the home."""
    a, home = world.rows[A], world.rows[HOME]
    in_team_a = {**world.unpinned, "X-Team-Id": a.team or ""}
    made: list[str] = []
    try:
        in_team = await v2.post(
            "/library/presets", headers=in_team_a, json=_preset_on(a)
        )
        at_home = await v2.post(
            "/library/presets", headers=world.unpinned, json=_preset_on(home)
        )
        refused = await v2.post(
            "/library/presets", headers=world.unpinned, json=_preset_on(a)
        )
        made = [
            answer.json()["id"]
            for answer in (in_team, at_home)
            if answer.status_code == 201
        ]

        assert in_team.status_code == 201, in_team.text
        assert (in_team.json()["organization_id"], in_team.json()["team_id"]) == (
            world.org,
            a.team,
        )
        assert at_home.status_code == 201, at_home.text
        assert (at_home.json()["organization_id"], at_home.json()["team_id"]) == (
            world.org,
            None,
        )
        assert refused.status_code == 404, refused.text
    finally:
        await prisma.agentpreset.delete_many(where={"id": {"in": made}})


@pytest.mark.asyncio(loop_scope="session")
async def test_a_key_that_isnt_pinned_submits_the_workflow_of_the_team_it_picks(
    v2: httpx.AsyncClient, world: World
):
    """A key not pinned to a team, picking team A with X-Team-Id, submits its
    owner's own workflow in team A to the marketplace, as the web app does
    with team A selected: the workflow is looked for in the team the request
    acts in, not at the organization's home."""
    a = world.rows[A]
    in_team_a = {**world.unpinned, "X-Team-Id": a.team or ""}
    slug = f"team-pick-{uuid.uuid4().hex[:8]}"
    # Their own, as workflows saved before teams owned new work are.
    graph = await prisma.agentgraph.create(
        data={
            "name": "Saved in team A",
            "userId": world.user,
            "ownerType": OwnerType.USER,
            "organizationId": world.org,
            "teamId": a.team,
        }
    )
    await prisma.profile.upsert(
        where={"userId": world.user},
        data={
            "create": {
                "userId": world.user,
                "name": "Team A",
                "username": f"team-a-{uuid.uuid4().hex[:8]}",
                "description": "",
                "links": [],
            },
            "update": {},
        },
    )
    try:
        submitted = await v2.post(
            "/marketplace/submissions",
            headers=in_team_a,
            json={
                "graph_id": graph.id,
                "graph_version": graph.version,
                "slug": slug,
                "name": "Team A's workflow",
                "sub_heading": "Made in team A",
                "description": "Submitted with team A picked.",
                "categories": ["productivity"],
            },
        )
        assert submitted.status_code == 201, submitted.text
    finally:
        await prisma.storelisting.delete_many(where={"slug": slug})


def _preset_on(rows: Rows) -> dict:
    return {
        "name": _name(),
        "graph_id": rows.graph,
        "graph_version": rows.graph_version,
    }


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("path", list(LISTS))
async def test_a_key_that_isnt_pinned_still_lists_every_place(
    v2: httpx.AsyncClient, world: World, path: str
):
    """Its owner's rows in both teams and at the organization's home."""
    listed = await v2.get(path, headers=world.unpinned)

    assert listed.status_code == 200, listed.text
    assert ids(listed) == world.ids(LISTS[path], *PLACES)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("kind", list(READS))
@pytest.mark.parametrize("place", PLACES)
async def test_a_key_that_isnt_pinned_still_reads_every_place(
    v2: httpx.AsyncClient, world: World, kind: str, place: str
):
    read = await v2.get(
        READS[kind].format(getattr(world.rows[place], kind)), headers=world.unpinned
    )

    assert read.status_code == 200, read.text


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("key", ["pinned", "unpinned", "unpinned in a team"])
async def test_a_key_changes_the_folders_it_reaches(
    v2: httpx.AsyncClient, world: World, key: str
):
    """Folders the key makes where the request acts: in its team when pinned,
    in the team a key that isn't pinned asks for, and at the organization's
    home otherwise. Each is read, renamed, one moved under the other, then
    both deleted, each where the folder is, not where the key is held."""
    headers = (
        {**world.unpinned, "X-Team-Id": world.rows[A].team or ""}
        if key == "unpinned in a team"
        else getattr(world, key)
    )
    made = [
        await v2.post("/library/folders", headers=headers, json={"name": _name()})
        for _ in range(2)
    ]
    assert [answer.status_code for answer in made] == [201, 201], made[0].text
    parent, child = (answer.json()["id"] for answer in made)
    new_name = _name()

    read = await v2.get(f"/library/folders/{parent}", headers=headers)
    renamed = await v2.patch(
        f"/library/folders/{parent}", headers=headers, json={"name": new_name}
    )
    moved = await v2.post(
        f"/library/folders/{child}/move",
        headers=headers,
        json={"target_parent_id": parent},
    )
    deleted = await v2.delete(f"/library/folders/{parent}", headers=headers)

    assert read.status_code == 200, read.text
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["name"] == new_name
    assert moved.status_code == 200, moved.text
    assert moved.json()["parent_id"] == parent
    assert deleted.status_code == 204, deleted.text
    assert not await prisma.libraryfolder.find_many(
        where={"id": {"in": [parent, child]}, "isDeleted": False}
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_key_that_isnt_pinned_cant_reach_a_folder_in_a_team_its_owner_left(
    v2: httpx.AsyncClient, world: World
):
    """As the app shows folders: its owner's folder in a team they are no
    longer active in is neither listed nor read."""
    team = await prisma.team.create(data={"name": "Team left", "orgId": world.org})
    await prisma.teammember.create(
        data={"teamId": team.id, "userId": world.user, "status": "ACTIVE"}
    )
    folder = await prisma.libraryfolder.create(
        data={
            "name": _name(),
            "userId": world.user,
            "organizationId": world.org,
            "teamId": team.id,
        }
    )
    await prisma.teammember.update_many(
        where={"teamId": team.id, "userId": world.user}, data={"status": "REMOVED"}
    )

    listed = await v2.get("/library/folders", headers=world.unpinned)
    read = await v2.get(f"/library/folders/{folder.id}", headers=world.unpinned)

    assert listed.status_code == 200, listed.text
    assert folder.id not in ids(listed)
    assert read.status_code == 404, read.text


def _name() -> str:
    return f"Folder {uuid.uuid4().hex[:8]}"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_key_that_isnt_pinned_still_lists_every_schedule(
    v2: httpx.AsyncClient, world: World, scheduler: InProcessScheduler
):
    listed = await v2.get("/schedules", headers=world.unpinned)

    assert listed.status_code == 200, listed.text
    assert ids(listed) == world.ids("schedule", *PLACES)
