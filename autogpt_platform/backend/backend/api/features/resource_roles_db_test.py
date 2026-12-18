"""Org and team roles on the workflow, run, library and marketplace routes, end
to end: the real routes, the real request-context resolution, and membership
rows in Postgres.

A billing manager, of the organization or of a team, is a member like any
other there: they see the team's workflows and their own runs, and create,
run, change, publish and share them as a member does. Billing adds nothing
else: deleting in a team takes its admin, and a run stays private to whoever
started it, for them as for every member, admin and owner.

Lives outside ``orgs/``, whose conftest stubs the ``server`` fixture; these
tests need only Postgres, so they connect Prisma themselves.
"""

import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth.dependencies import get_unbanned_jwt_payload
from pydantic import BaseModel

from backend.api.features.graph_executions.routes import router as executions_router
from backend.api.features.graphs.routes import router as graphs_router
from backend.api.features.library.routes import router as library_router
from backend.api.features.orgs.db import resolve_member_tenancy
from backend.api.features.store import submission_media
from backend.api.features.store.routes import router as store_router
from backend.api.utils.exceptions import add_exception_handlers
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.entitlement import enforce_payment_paywall
from backend.data.execution import GraphExecutionMeta
from backend.data.org_migration import create_personal_org

USER_HEADER = "X-Test-User"


class World(BaseModel):
    """One shared org with one team. ``team_billing`` is a plain org member who
    also manages the team's billing, ``org_billing`` manages the org's billing
    and is a plain member of the team, as adding them to the org leaves them
    on its default team. ``admin_billing`` is an org admin who also manages its
    billing."""

    org: str
    team: str
    owner: str
    member: str
    team_billing: str
    org_billing: str
    admin_billing: str
    personal: dict[str, tuple[str, str]]
    owner_graph: str
    owner_run: str
    owner_home_run: str
    member_graph: str
    member_run: str
    billing_graph: str
    billing_run: str
    billing_preset: str
    shown_media: str
    unshown_media: str
    orphan_media: str
    outsider_media: str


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
                await prisma.agentpreset.delete_many(where={"userId": {"in": users}})
                # A listing holds its owner against deletion.
                await prisma.storelisting.delete_many(
                    where={"owningUserId": {"in": users}}
                )
                await prisma.user.delete_many(where={"id": {"in": users}})
                # What the orgs or their teams own goes with no account, and a
                # team's workflow would block its team's delete.
                await prisma.libraryagent.delete_many(
                    where={"organizationId": {"in": orgs}}
                )
                await prisma.agentgraph.delete_many(
                    where={"organizationId": {"in": orgs}}
                )
                await prisma.organization.delete_many(where={"id": {"in": orgs}})
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


async def _build_world(users: list[str], orgs: list[str]) -> World:
    suffix = uuid.uuid4().hex[:8]
    owner, member, team_billing, org_billing, admin_billing = [
        await _user(f"{role}-{suffix}", users)
        for role in ("owner", "member", "teambill", "orgbill", "adminbill")
    ]
    personal = {uid: await _personal_org(uid, orgs) for uid in users}
    org = await prisma.organization.create(
        data={"name": f"Roles {suffix}", "slug": f"roles-{suffix}"}
    )
    orgs.append(org.id)
    team = await prisma.team.create(data={"name": "Squad", "orgId": org.id})
    for uid, flags in (
        (owner, {"isOwner": True, "isAdmin": True}),
        (member, {}),
        (team_billing, {}),
        (org_billing, {"isBillingManager": True}),
        (admin_billing, {"isAdmin": True, "isBillingManager": True}),
    ):
        await prisma.orgmember.create(
            data={"orgId": org.id, "userId": uid, "status": "ACTIVE", **flags}
        )
        await prisma.teammember.create(
            data={
                "teamId": team.id,
                "userId": uid,
                "status": "ACTIVE",
                "isAdmin": uid == owner,
            }
        )

    owner_graph = await _workflow(owner, org.id, team.id)
    member_graph = await _workflow(member, org.id, team.id)
    billing_graph = await _workflow(team_billing, org.id, team.id)
    for uid, name in ((member, "Member"), (team_billing, "Team billing")):
        await prisma.profile.create(
            data={
                "userId": uid,
                "name": name,
                "username": uid,
                "description": "",
                "links": [],
            }
        )
    # Each submission gets a graph of its own, because a listing holds its graph
    # against the deletion the workflow tests below make.
    shown = await _submission(
        member, await _workflow(member, org.id, team.id), org.id, "shown.png"
    )
    # Another organization's submission: its workflow is there too, since a
    # listing version sits where its workflow and listing do.
    unshown = await _submission(
        member,
        await _workflow(member, *personal[member]),
        personal[member][0],
        "unshown.png",
    )
    outsider = await _user(f"outsider-{suffix}", users)
    # Every account owns a personal org, so the subject belongs elsewhere, not nowhere.
    await _personal_org(outsider, orgs)
    pointed_elsewhere = await _submission(
        member,
        await _workflow(member, org.id, team.id),
        org.id,
        "elsewhere.png",
        media_owner=outsider,
    )
    # Generated workflow images take this name, not a stored UUID.
    orphan = f"/store/submissions/media/{member}/images/agent_{member_graph.id}.jpeg"
    world = World(
        org=org.id,
        team=team.id,
        owner=owner,
        member=member,
        team_billing=team_billing,
        org_billing=org_billing,
        admin_billing=admin_billing,
        personal=personal,
        owner_graph=owner_graph.id,
        owner_run=await _run(owner, owner_graph, org.id, team.id),
        owner_home_run=await _run(owner, owner_graph, org.id, None),
        member_graph=member_graph.id,
        member_run=await _run(member, member_graph, org.id, team.id),
        billing_graph=billing_graph.id,
        billing_run=await _run(team_billing, billing_graph, org.id, team.id),
        billing_preset=(
            await prisma.agentpreset.create(
                data={
                    "name": "Weekly digest",
                    "description": "",
                    "userId": team_billing,
                    "agentGraphId": billing_graph.id,
                    "agentGraphVersion": billing_graph.version,
                    "organizationId": org.id,
                    "teamId": team.id,
                }
            )
        ).id,
        shown_media=shown,
        unshown_media=unshown,
        orphan_media=orphan,
        outsider_media=pointed_elsewhere,
    )
    # What team_billing made above they made as a plain member; an admin has
    # since made them the team's billing manager too.
    await prisma.teammember.update(
        where={"teamId_userId": {"teamId": team.id, "userId": team_billing}},
        data={"isBillingManager": True},
    )
    return world


async def _user(tag: str, users: list[str]) -> str:
    user_id = f"roles-{tag}"
    await prisma.user.create(data={"id": user_id, "email": f"{user_id}@example.com"})
    users.append(user_id)
    return user_id


async def _personal_org(user_id: str, orgs: list[str]) -> tuple[str, str]:
    org = await create_personal_org(user_id, user_id, user_id)
    orgs.append(org.id)
    team = await prisma.team.find_first(where={"orgId": org.id, "isDefault": True})
    assert team is not None
    return org.id, team.id


async def _workflow(user_id: str, org_id: str, team_id: str) -> graph_db.GraphModel:
    # The person's own workflow in the team, as saved before a team owned new
    # work there: who sees it turns on where it lives, whoever owns it.
    graph = graph_db.GraphModel.from_db(
        await prisma.agentgraph.create(
            data={
                "userId": user_id,
                "createdByUserId": user_id,
                "name": "Briefing",
                "description": "Summarises the week",
                "organizationId": org_id,
                "teamId": team_id,
            }
        )
    )
    # A run is only created for a workflow in its owner's library.
    await prisma.libraryagent.create(
        data={
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": True,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return graph


async def _submission(
    user_id: str,
    graph: graph_db.GraphModel,
    org_id: str,
    image: str,
    media_owner: str | None = None,
) -> str:
    """A pending submission of ``org_id``'s showing one private image of
    ``media_owner``'s, the listing owner's unless another is named; returns the
    path that serves that image."""
    media_owner = media_owner or user_id
    listing = await prisma.storelisting.create(
        data={
            "slug": graph.id,
            "agentGraphId": graph.id,
            "owningUserId": user_id,
            "owningOrgId": org_id,
        }
    )
    await prisma.storelistingversion.create(
        data={
            "storeListingId": listing.id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "name": "Briefing",
            "subHeading": "Summarises the week",
            "description": "",
            "categories": [],
            "imageUrls": [submission_media.url(media_owner, "images", image)],
            "submissionStatus": "PENDING",
            # A version sits where its workflow and listing do.
            "organizationId": graph.organization_id,
            "teamId": graph.team_id,
        }
    )
    return f"/store/submissions/media/{media_owner}/images/{image}"


async def _run(
    user_id: str, graph: graph_db.GraphModel, org_id: str, team_id: str | None
) -> str:
    run = await execution_db.create_graph_execution(
        graph_id=graph.id,
        graph_version=graph.version,
        starting_nodes_input=[],
        inputs={"brief": f"confidential notes of {user_id}"},
        user_id=user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    return run.id


@pytest_asyncio.fixture(loop_scope="session")
async def api(world: World) -> AsyncIterator[httpx.AsyncClient]:
    app = fastapi.FastAPI()
    app.include_router(graphs_router)
    app.include_router(executions_router)
    app.include_router(library_router, prefix="/library")
    app.include_router(store_router, prefix="/store")
    add_exception_handlers(app)

    async def token(request: fastapi.Request) -> dict:
        user_id = request.headers[USER_HEADER]
        return {"sub": user_id, "role": "authenticated", "email": f"{user_id}@x.io"}

    app.dependency_overrides[get_unbanned_jwt_payload] = token
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


@pytest.fixture
def other_services(mocker) -> None:
    """The scheduler runs as its own service, and a new library entry starts
    image and embedding jobs that call out; this test runs none of them."""
    scheduler = AsyncMock()
    scheduler.get_graph_execution_schedules = AsyncMock(return_value=[])
    for site in ("db", "_schedule_info"):
        mocker.patch(
            f"backend.api.features.library.{site}.get_scheduler_client",
            return_value=scheduler,
        )
    mocker.patch("backend.api.features.library.db.add_generated_agent_image")
    mocker.patch("backend.api.features.library.db.schedule_library_agent_embedding")


@pytest.fixture
def private_media(mocker) -> None:
    """The bytes themselves live in a bucket this test does not reach."""
    mocker.patch.object(
        submission_media, "metadata", AsyncMock(return_value={"size": 3})
    )

    async def media_bytes(*_args):
        yield b"png"

    mocker.patch.object(submission_media, "stream", media_bytes)


async def _call(
    api: httpx.AsyncClient,
    method: str,
    path: str,
    user: str,
    org: str | None = None,
    team: str | None = None,
    json: dict | None = None,
) -> httpx.Response:
    headers = {USER_HEADER: user}
    if org:
        headers["X-Org-Id"] = org
    if team:
        headers["X-Team-Id"] = team
    return await api.request(method, path, headers=headers, json=json)


def _refused_by_role(response: httpx.Response) -> bool:
    """A 403 from the role checks, not from something else turning the
    request away."""
    return response.status_code == 403 and "role in this" in str(
        response.json().get("detail")
    )


async def _run_ids(api: httpx.AsyncClient, user: str, org: str, team=None) -> set:
    response = await _call(api, "GET", "/executions", user, org, team)
    assert response.status_code == 200, response.text
    return {run["id"] for run in response.json()}


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_billing_manager_sees_the_teams_workflows_and_their_own_runs(
    api, world
):
    """As any member of the team does, in the team and from the org's home;
    everyone else's runs stay theirs."""
    w = world
    for team in (None, w.team):
        listed = await _call(api, "GET", "/graphs", w.team_billing, w.org, team)
        assert listed.status_code == 200, listed.text
        graphs = {g["id"] for g in listed.json()}
        assert {w.owner_graph, w.billing_graph} <= graphs, team
        read = await _call(
            api, "GET", f"/graphs/{w.owner_graph}", w.team_billing, w.org, team
        )
        assert read.status_code == 200, read.text

        runs = await _run_ids(api, w.team_billing, w.org, team)
        assert w.billing_run in runs
        assert not {w.owner_run, w.member_run} & runs
        others_run = await _call(
            api,
            "GET",
            f"/graphs/{w.owner_graph}/executions/{w.owner_run}",
            w.team_billing,
            w.org,
            team,
        )
        assert others_run.status_code == 404, others_run.text
        assert "confidential" not in others_run.text


@pytest.mark.asyncio(loop_scope="session")
async def test_team_members_and_admins_see_their_own_runs_in_the_team(api, world):
    """A run is private to whoever started it: the owner, an org admin, sees
    none of the member's runs, and the member none of the owner's."""
    w = world
    for user, own, theirs in (
        (w.member, w.member_run, w.owner_run),
        (w.owner, w.owner_run, w.member_run),
        (w.team_billing, w.billing_run, w.member_run),
    ):
        for team in (None, w.team):
            listed = await _run_ids(api, user, w.org, team)
            assert own in listed
            assert theirs not in listed
    detail = await _call(
        api,
        "GET",
        f"/graphs/{w.owner_graph}/executions/{w.owner_run}",
        w.member,
        w.org,
        w.team,
    )
    assert detail.status_code == 404, detail.text
    assert "confidential" not in detail.text
    own_detail = await _call(
        api,
        "GET",
        f"/graphs/{w.owner_graph}/executions/{w.owner_run}",
        w.owner,
        w.org,
        w.team,
    )
    assert own_detail.status_code == 200, own_detail.text
    assert own_detail.json()["inputs"] == {"brief": f"confidential notes of {w.owner}"}


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_billing_manager_creates_runs_and_changes_workflows_in_the_team(
    api, world, other_services, mocker
):
    w = world
    queued = mocker.patch(
        "backend.executor.utils.add_graph_execution",
        AsyncMock(return_value=_queued_run(w.team_billing, w.billing_graph)),
    )
    body = {"graph": {"name": "New", "description": "", "nodes": [], "links": []}}

    created = await _call(api, "POST", "/graphs", w.team_billing, w.org, w.team, body)
    run = await _call(
        api,
        "POST",
        f"/graphs/{w.billing_graph}/execute/1",
        w.team_billing,
        w.org,
        w.team,
        {"inputs": {}},
    )
    updated = await _call(
        api,
        "PUT",
        f"/graphs/{w.billing_graph}",
        w.team_billing,
        w.org,
        w.team,
        {"id": w.billing_graph, "name": "Renamed", "description": ""},
    )

    assert created.status_code == 200, created.text
    stored = await prisma.agentgraph.find_first(where={"id": created.json()["id"]})
    assert stored is not None and stored.teamId == w.team
    assert run.status_code == 200, run.text
    assert queued.await_args.kwargs["team_id"] == w.team
    assert updated.status_code == 200, updated.text
    renamed = await prisma.agentgraph.find_first(
        where={"id": w.billing_graph}, order={"version": "desc"}
    )
    assert renamed is not None and renamed.name == "Renamed"


@pytest.mark.asyncio(loop_scope="session")
async def test_deleting_a_teams_workflow_takes_its_admin_billing_manager_or_not(
    api, world, other_services
):
    """A billing manager is answered as a plain member is, in the team and from
    the org's home, and neither deletes it."""
    w = world
    for team in (w.team, None):
        by_billing = await _call(
            api, "DELETE", f"/graphs/{w.billing_graph}", w.team_billing, w.org, team
        )
        by_member = await _call(
            api, "DELETE", f"/graphs/{w.member_graph}", w.member, w.org, team
        )
        assert by_billing.status_code == by_member.status_code == 403, (
            team,
            by_billing.text,
            by_member.text,
        )
        if team:
            assert _refused_by_role(by_billing), by_billing.text
    assert await prisma.agentgraph.count(where={"id": w.billing_graph}) == 1
    assert await prisma.agentgraph.count(where={"id": w.member_graph}) == 1

    by_admin = await _call(
        api, "DELETE", f"/graphs/{w.owner_graph}", w.owner, w.org, w.team
    )
    assert by_admin.status_code == 200, by_admin.text
    assert by_admin.json()["version_counts"] == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_billing_manager_shares_their_team_run(api, world):
    """Not from their personal org: the run lives in the team, so it isn't
    found there."""
    w = world
    share_path = f"/graphs/{w.billing_graph}/executions/{w.billing_run}/share"

    elsewhere = await _call(api, "POST", share_path, w.team_billing)
    shared = await _call(api, "POST", share_path, w.team_billing, w.org, w.team)
    withdrawn = await _call(api, "DELETE", share_path, w.team_billing, w.org, w.team)

    assert elsewhere.status_code == 404, elsewhere.text
    assert shared.status_code == 200, shared.text
    assert withdrawn.status_code == 204, withdrawn.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_billing_manager_runs_their_team_preset(api, world, mocker):
    """Its run lands in the preset's team, the only place the preset is found."""
    w = world
    queued = mocker.patch(
        "backend.api.features.library.routes.presets.add_graph_execution",
        AsyncMock(return_value=_queued_run(w.team_billing, w.billing_graph)),
    )

    for org, team in ((None, None), (w.org, None)):
        elsewhere = await _call(
            api,
            "POST",
            f"/library/presets/{w.billing_preset}/execute",
            w.team_billing,
            org,
            team,
            json={"inputs": {}},
        )
        assert elsewhere.status_code == 404, elsewhere.text
    response = await _call(
        api,
        "POST",
        f"/library/presets/{w.billing_preset}/execute",
        w.team_billing,
        w.org,
        w.team,
        json={"inputs": {}},
    )

    assert response.status_code == 200, response.text
    assert queued.await_args.kwargs["organization_id"] == w.org
    assert queued.await_args.kwargs["team_id"] == w.team


@pytest.mark.asyncio(loop_scope="session")
async def test_a_member_still_runs_their_team_preset(api, world, mocker):
    w = world
    preset = await prisma.agentpreset.create(
        data={
            "name": "Daily digest",
            "description": "",
            "userId": w.member,
            "agentGraphId": w.member_graph,
            "agentGraphVersion": 1,
            "organizationId": w.org,
            "teamId": w.team,
        }
    )
    queued = mocker.patch(
        "backend.api.features.library.routes.presets.add_graph_execution",
        AsyncMock(return_value=_queued_run(w.member, w.member_graph, preset.id)),
    )

    response = await _call(
        api,
        "POST",
        f"/library/presets/{preset.id}/execute",
        w.member,
        w.org,
        w.team,
        json={},
    )

    assert response.status_code == 200, response.text
    assert queued.await_args.kwargs["organization_id"] == w.org
    assert queued.await_args.kwargs["team_id"] == w.team


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_billing_manager_publishes_their_team_workflow(api, world):
    w = world
    submission = {
        "graph_id": w.billing_graph,
        "graph_version": 1,
        "slug": f"briefing-{uuid.uuid4().hex[:6]}",
        "name": "Briefing",
        "sub_heading": "Summarises the week",
        "categories": ["research"],
    }
    # The workflow lives in the team, so the org's home doesn't find it.
    at_home = await _call(
        api, "POST", "/store/submissions", w.team_billing, w.org, None, submission
    )
    in_team = await _call(
        api, "POST", "/store/submissions", w.team_billing, w.org, w.team, submission
    )

    assert at_home.status_code == 404, at_home.text
    assert in_team.status_code == 200, in_team.text
    assert await prisma.storelisting.count(where={"agentGraphId": w.billing_graph}) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_an_org_billing_manager_reaches_the_orgs_workflows_and_runs(api, world):
    """At the org's home and on a team where they're a member, as any member
    does; the owner's run stays the owner's."""
    w = world
    calls = [
        ("GET", "/executions", None),
        ("GET", "/graphs", None),
        ("POST", "/graphs", {"graph": {"name": "N", "description": "", "nodes": []}}),
        ("GET", "/library/agents", None),
        ("GET", "/store/submissions", None),
    ]
    for team in (None, w.team):
        for method, path, body in calls:
            response = await _call(api, method, path, w.org_billing, w.org, team, body)
            assert response.status_code == 200, (method, path, team, response.text)
        owners_run = await _call(
            api,
            "GET",
            f"/graphs/{w.owner_graph}/executions/{w.owner_home_run}",
            w.org_billing,
            w.org,
            team,
        )
        assert owners_run.status_code == 404, owners_run.text
        assert "confidential" not in owners_run.text
    assert await prisma.agentgraph.count(where={"createdByUserId": w.org_billing}) == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_private_submission_media_is_read_by_the_organizations_members(
    api, world, private_media
):
    """As listing the org's submissions is, billing managers included."""
    w = world
    for reader in (w.owner, w.team_billing, w.admin_billing, w.org_billing):
        response = await _call(api, "GET", w.shown_media, reader)
        assert response.status_code == 200, reader


@pytest.mark.asyncio(loop_scope="session")
async def test_private_submission_media_is_read_through_the_submission_showing_it(
    api, world, private_media
):
    """Qualifying for one of an owner's submissions is not a key to the rest of
    their uploads: ``unshown_media`` sits on a listing of the same owner's in an
    organization these readers do not share with them, and ``orphan_media`` is
    on no listing at all."""
    w = world
    paths = (w.shown_media, w.unshown_media, w.orphan_media)
    for reader, expected in (
        (w.member, [200, 200, 200]),
        (w.owner, [200, 404, 404]),
        (w.admin_billing, [200, 404, 404]),
        (w.org_billing, [200, 404, 404]),
    ):
        # One assertion over the three, so a widening shows which paths it opened.
        statuses = [
            (await _call(api, "GET", path, reader)).status_code for path in paths
        ]
        assert statuses == expected, reader


@pytest.mark.asyncio(loop_scope="session")
async def test_a_submission_shows_a_file_only_of_its_organizations_own_members(
    api, world, private_media
):
    """A version naming a path is not by itself a claim on it: ``outsider_media``
    is a listing of this organization's whose version names a file belonging to
    someone who does not belong to the organization."""
    w = world
    for reader in (w.owner, w.admin_billing, w.member, w.org_billing):
        assert (
            await _call(api, "GET", w.outsider_media, reader)
        ).status_code == 404, reader


@pytest.mark.asyncio(loop_scope="session")
async def test_runs_presets_and_triggers_land_where_their_starter_is_a_member(
    world,
):
    """Whatever starts them: a schedule, a trigger, a preset or another run. A
    billing manager is a member there like anyone else; an org they aren't in
    gives way to their own."""
    w = world
    assert await resolve_member_tenancy(w.team_billing, w.org, w.team) == (
        w.org,
        w.team,
    )
    assert await resolve_member_tenancy(w.org_billing, w.org, None) == (w.org, None)
    assert await resolve_member_tenancy(w.member, w.org, w.team) == (w.org, w.team)
    assert await resolve_member_tenancy(w.owner, w.org, None) == (w.org, None)
    assert await resolve_member_tenancy(w.team_billing, *w.personal[w.member]) == (
        w.personal[w.team_billing]
    )


def _queued_run(
    user_id: str, graph_id: str, preset_id: str | None = None
) -> GraphExecutionMeta:
    return GraphExecutionMeta.model_validate(
        {
            "id": "queued-run",
            "user_id": user_id,
            "graph_id": graph_id,
            "graph_version": 1,
            "inputs": {},
            "credential_inputs": None,
            "nodes_input_masks": None,
            "preset_id": preset_id,
            "status": "QUEUED",
            "stats": None,
        }
    )
