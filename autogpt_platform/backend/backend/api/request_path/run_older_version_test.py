"""Running and scheduling an older version of a workflow, whose library entry follows
the newest one. End to end through the real app and Postgres; the queue and the
scheduler service are stubbed."""

from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import (
    APIKeyPermission,
    OrgMemberStatus,
    OwnerType,
    SubmissionStatus,
)
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend import blocks
from backend.api.features.graphs.run_access import runs_as_an_owner
from backend.api.features.library import db as library_db
from backend.api.features.schedules import routes as schedule_routes
from backend.api.request_path.conftest import USER_HEADER, Account, Accounts
from backend.blocks import _base as block_base
from backend.blocks._base import AnyBlockSchema
from backend.blocks.generic_webhook.triggers import GenericWebhookTriggerBlock
from backend.blocks.time_blocks import GetCurrentTimeBlock
from backend.data import graph as graph_db
from backend.data.auth.api_key import create_api_key
from backend.data.db import prisma
from backend.data.execution import GraphExecutionEntry
from backend.data.includes import AGENT_GRAPH_INCLUDE
from backend.data.org_credit import OrgCreditModel
from backend.data.profile import ensure_profile
from backend.executor import utils as execution_utils
from backend.executor.scheduler import GraphExecutionJobInfo
from backend.integrations.webhooks import _base as webhooks_base

pytestmark = pytest.mark.asyncio(loop_scope="session")

IN_THE_APP = ["run", "schedule"]
WAYS = [*IN_THE_APP, "external API"]


class Scene(BaseModel):
    """A team in an organization: its maker, a teammate, and a colleague who isn't
    in it."""

    maker: Account
    teammate: Account
    colleague: Account
    org_id: str
    general: str
    team_id: str


class Started(BaseModel):
    """The versions handed to the executor and to the scheduler."""

    runs: list[tuple[str, int, str | None]] = []
    schedules: list[tuple[str, int, str | None]] = []


@pytest_asyncio.fixture(loop_scope="session")
async def scene(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Scene]:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    maker, teammate, colleague = [await accounts.personal() for _ in range(3)]
    org_id, general = await accounts.team_org(maker)
    for person in (teammate, colleague):
        await accounts.join(person, org_id, general)
    team_id = await accounts.team(org_id, maker)
    await prisma.teammember.create(data={"teamId": team_id, "userId": teammate.user_id})
    try:
        yield Scene(
            maker=maker,
            teammate=teammate,
            colleague=colleague,
            org_id=org_id,
            general=general,
            team_id=team_id,
        )
    finally:
        await prisma.agentpreset.delete_many(where={"organizationId": org_id})
        await prisma.integrationwebhook.delete_many(where={"organizationId": org_id})
        await prisma.storelisting.delete_many(where={"owningUserId": maker.user_id})


@pytest.fixture(autouse=True)
def started(mocker: MockerFixture) -> Started:
    handed = Started()

    async def publish(*, message: str, **_: Any) -> None:
        run = GraphExecutionEntry.model_validate_json(message)
        team_id = run.execution_context.team_id
        handed.runs.append((run.graph_id, run.graph_version, team_id))

    async def add_execution_schedule(**schedule: Any) -> GraphExecutionJobInfo:
        handed.schedules.append(
            (schedule["graph_id"], schedule["graph_version"], schedule["team_id"])
        )
        return GraphExecutionJobInfo(
            id="schedule",
            name=schedule["name"],
            next_run_time="",
            user_id=schedule["user_id"],
            graph_id=schedule["graph_id"],
            graph_version=schedule["graph_version"],
            cron=schedule["cron"],
            input_data=schedule["input_data"],
        )

    mocker.patch.object(library_db, "schedule_library_agent_embedding")
    mocker.patch.object(library_db, "add_generated_agent_image")
    mocker.patch.object(OrgCreditModel, "get_credits", AsyncMock(return_value=1000))
    mocker.patch.object(
        execution_utils,
        "get_async_execution_queue",
        AsyncMock(return_value=MagicMock(publish_message=publish)),
    )
    mocker.patch.object(
        schedule_routes,
        "get_scheduler_client",
        return_value=MagicMock(add_execution_schedule=add_execution_schedule),
    )
    return handed


@pytest.fixture
def webhooks_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trigger blocks need a platform URL, which a test run has none of."""
    for config in (block_base.app_config, webhooks_base.app_config):
        monkeypatch.setattr(config, "platform_base_url", "https://example.com")
    # Those made before, switched off.
    monkeypatch.setattr(blocks, "_block_definitions", {})


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("version", [1, 2])
async def test_each_version_of_a_teams_workflow_is_its_members_to_run(
    api: httpx.AsyncClient, scene: Scene, started: Started, way: str, version: int
) -> None:
    graph_id = await _two_versions(api, scene.maker, scene.org_id, scene.team_id)
    [row] = await prisma.libraryagent.find_many(where={"agentGraphId": graph_id})
    assert (row.ownerType, row.agentGraphVersion) == (OwnerType.TEAM, 2)

    for person in (scene.maker, scene.teammate):
        headers = person.headers(scene.org_id, scene.team_id)
        answer = await _start(api, way, graph_id, version, headers)
        assert answer.status_code == 200, answer.text

    handed = started.schedules if way == "schedule" else started.runs
    assert handed == [(graph_id, version, scene.team_id)] * 2


@pytest.mark.parametrize("way", IN_THE_APP)
@pytest.mark.parametrize(
    "who",
    ["not in the team", "from another space", "suspended in the team"],
)
async def test_nobody_else_runs_an_older_version(
    api: httpx.AsyncClient, scene: Scene, started: Started, way: str, who: str
) -> None:
    graph_id = await _two_versions(api, scene.maker, scene.org_id, scene.team_id)
    headers = {
        "not in the team": scene.colleague.headers(scene.org_id, scene.team_id),
        "from another space": scene.colleague.headers(scene.org_id, scene.general),
        "suspended in the team": scene.teammate.headers(scene.org_id, scene.team_id),
    }[who]
    if who == "suspended in the team":
        await prisma.teammember.update_many(
            where={"teamId": scene.team_id, "userId": scene.teammate.user_id},
            data={"status": OrgMemberStatus.SUSPENDED},
        )

    answer = await _start(api, way, graph_id, 1, headers)

    assert answer.status_code in (403, 404), answer.text
    assert started == Started()


@pytest.mark.parametrize("way", WAYS)
async def test_a_version_runs_only_where_the_workflow_lives(
    api: httpx.AsyncClient, scene: Scene, started: Started, way: str
) -> None:
    """Not billed to another team of the same person."""
    graph_id = await _two_versions(api, scene.maker, scene.org_id, scene.team_id)

    headers = scene.maker.headers(scene.org_id, scene.general)
    answer = await _start(api, way, graph_id, 1, headers)

    assert answer.status_code == 404, answer.text
    assert started == Started()


@pytest.mark.parametrize("way", WAYS)
async def test_an_older_version_in_a_personal_space_still_runs(
    api: httpx.AsyncClient, scene: Scene, started: Started, way: str
) -> None:
    maker = scene.maker
    graph_id = await _two_versions(api, maker, maker.org_id, maker.team_id)

    answer = await _start(api, way, graph_id, 1, maker.headers())

    assert answer.status_code == 200, answer.text
    handed = started.schedules if way == "schedule" else started.runs
    assert handed == [(graph_id, 1, maker.team_id)]


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("where", ["team", "own space"])
@pytest.mark.parametrize("version", [1, 2])
async def test_an_archived_workflow_still_runs(
    api: httpx.AsyncClient,
    scene: Scene,
    started: Started,
    way: str,
    where: str,
    version: int,
) -> None:
    """Archiving hides it, it doesn't take it away."""
    maker = scene.maker
    place = (scene.org_id, scene.team_id)
    if where == "own space":
        place = (maker.org_id, maker.team_id)
    graph_id = await _two_versions(api, maker, *place)
    await prisma.libraryagent.update_many(
        where={"agentGraphId": graph_id}, data={"isArchived": True}
    )

    answer = await _start(api, way, graph_id, version, maker.headers(*place))

    assert answer.status_code == 200, answer.text
    handed = started.schedules if way == "schedule" else started.runs
    assert handed == [(graph_id, version, place[1])]


@pytest.mark.parametrize("way", WAYS)
async def test_a_workflow_the_team_removed_from_its_library_isnt_run(
    api: httpx.AsyncClient, scene: Scene, started: Started, way: str
) -> None:
    graph_id = await _two_versions(api, scene.maker, scene.org_id, scene.team_id)
    await prisma.libraryagent.update_many(
        where={"agentGraphId": graph_id}, data={"isDeleted": True}
    )

    headers = scene.teammate.headers(scene.org_id, scene.team_id)
    answer = await _start(api, way, graph_id, 1, headers)

    assert answer.status_code == 404, answer.text
    assert started == Started()


@pytest.mark.parametrize("whose", ["suspended since", "for the organization"])
async def test_nobody_elses_key_runs_an_older_version(
    api: httpx.AsyncClient, scene: Scene, started: Started, whose: str
) -> None:
    """A teammate's from before they were suspended, and a colleague's who isn't in the
    team."""
    graph_id = await _two_versions(api, scene.maker, scene.org_id, scene.team_id)
    suspended = whose == "suspended since"
    _, plaintext = await create_api_key(
        name="Theirs",
        user_id=(scene.teammate if suspended else scene.colleague).user_id,
        permissions=[APIKeyPermission.EXECUTE_GRAPH],
        organization_id=scene.org_id,
        team_id_restriction=scene.team_id if suspended else None,
    )
    if suspended:
        await prisma.teammember.update_many(
            where={"teamId": scene.team_id, "userId": scene.teammate.user_id},
            data={"status": OrgMemberStatus.SUSPENDED},
        )

    answer = await _run_with_a_key(api, plaintext, graph_id, 1)

    assert answer.status_code in (401, 403, 404), answer.text
    assert started == Started()


@pytest.mark.parametrize("whose", ["the maker's", "a teammate's"])
@pytest.mark.parametrize("version", [1, 2])
async def test_a_key_for_the_whole_organization_runs_no_teams_workflow(
    api: httpx.AsyncClient, scene: Scene, started: Started, version: int, whose: str
) -> None:
    """Not even one its owner may run: that takes a key for the team."""
    graph_id = await _two_versions(api, scene.maker, scene.org_id, scene.team_id)
    person = scene.maker if whose == "the maker's" else scene.teammate
    _, plaintext = await create_api_key(
        name="For the whole organization",
        user_id=person.user_id,
        permissions=[APIKeyPermission.EXECUTE_GRAPH],
        organization_id=scene.org_id,
    )

    answer = await _run_with_a_key(api, plaintext, graph_id, version)

    assert answer.status_code == 404, answer.text
    assert started == Started()


@pytest.mark.parametrize("where", ["in the team", "in their own space"])
async def test_a_key_runs_no_older_version_another_person_keeps(
    api: httpx.AsyncClient,
    accounts: Accounts,
    scene: Scene,
    started: Started,
    where: str,
) -> None:
    maker, teammate = scene.maker, scene.teammate
    if where == "in the team":
        graph_id = await _kept_in_the_team(accounts, scene)
        asked_from = teammate.headers(scene.org_id, scene.team_id)
    else:
        graph_id = await _two_versions(api, maker, maker.org_id, maker.team_id)
        asked_from = teammate.headers()

    answer = await _start(api, "external API", graph_id, 1, asked_from)

    assert answer.status_code == 404, answer.text
    assert started == Started()


async def test_a_key_runs_a_marketplace_workflow_only_in_the_version_added(
    api: httpx.AsyncClient, scene: Scene, started: Started
) -> None:
    """Though the marketplace lists both."""
    maker, buyer = scene.maker, scene.teammate
    graph_id = await _two_versions(api, maker, maker.org_id, maker.team_id)
    newest = await _listed(maker, graph_id)

    not_added = await _start(api, "external API", graph_id, 2, buyer.headers())
    assert not_added.status_code == 404, not_added.text

    added = await api.post(
        "/api/library/agents",
        json={"store_listing_version_id": newest},
        headers=buyer.headers(),
    )
    assert added.status_code == 201, added.text
    older = await _start(api, "external API", graph_id, 1, buyer.headers())
    assert older.status_code == 404, older.text
    assert started == Started()

    current = await _start(api, "external API", graph_id, 2, buyer.headers())
    assert current.status_code == 200, current.text
    assert started.runs == [(graph_id, 2, buyer.team_id)]


@pytest.mark.parametrize("way", ["app", "external API"])
@pytest.mark.parametrize("version", [1, 2])
async def test_a_preset_keeps_and_runs_the_version_it_was_made_for(
    api: httpx.AsyncClient, scene: Scene, started: Started, way: str, version: int
) -> None:
    graph_id = await _two_versions(api, scene.maker, scene.org_id, scene.team_id)
    path, headers = await _presets(scene, scene.teammate, scene.team_id, way)

    made = await api.post(path, json=_preset(graph_id, version), headers=headers)

    assert made.status_code in (200, 201), made.text
    assert made.json()["graph_version"] == version
    run = await api.post(
        f"{path}/{made.json()['id']}/execute", json={"inputs": {}}, headers=headers
    )
    assert run.status_code in (200, 202), run.text
    assert started.runs == [(graph_id, version, scene.team_id)]


@pytest.mark.parametrize("way", ["app", "external API"])
@pytest.mark.parametrize("where", ["another team", "removed from the library"])
async def test_no_preset_where_the_workflow_isnt_there_to_run(
    api: httpx.AsyncClient, scene: Scene, where: str, way: str
) -> None:
    graph_id = await _two_versions(api, scene.maker, scene.org_id, scene.team_id)
    team_id = scene.general if where == "another team" else scene.team_id
    if where == "removed from the library":
        await prisma.libraryagent.update_many(
            where={"agentGraphId": graph_id}, data={"isDeleted": True}
        )
    path, headers = await _presets(scene, scene.maker, team_id, way)

    refused = await api.post(path, json=_preset(graph_id, 1), headers=headers)

    assert refused.status_code == 404, refused.text
    assert not await prisma.agentpreset.count(where={"agentGraphId": graph_id})


@pytest.mark.usefixtures("webhooks_on")
@pytest.mark.parametrize("way", ["app", "external API"])
@pytest.mark.parametrize("version", [1, 2])
async def test_a_trigger_is_set_up_for_the_version_it_was_asked_for(
    api: httpx.AsyncClient, scene: Scene, way: str, version: int
) -> None:
    graph_id = await _two_versions(
        api, scene.maker, scene.org_id, scene.team_id, GenericWebhookTriggerBlock()
    )
    path, headers = await _presets(scene, scene.teammate, scene.team_id, way)

    made = await api.post(
        f"{path}/setup-trigger", json=_trigger(graph_id, version), headers=headers
    )

    assert made.status_code in (200, 201), made.text
    [preset] = await prisma.agentpreset.find_many(where={"agentGraphId": graph_id})
    assert (preset.id, preset.agentGraphVersion) == (made.json()["id"], version)
    assert (preset.organizationId, preset.teamId) == (scene.org_id, scene.team_id)
    assert preset.webhookId


@pytest.mark.usefixtures("webhooks_on")
@pytest.mark.parametrize("way", ["app", "external API"])
@pytest.mark.parametrize("where", ["another team", "removed from the library"])
async def test_no_trigger_where_the_workflow_isnt_there_to_run(
    api: httpx.AsyncClient, scene: Scene, where: str, way: str
) -> None:
    graph_id = await _two_versions(
        api, scene.maker, scene.org_id, scene.team_id, GenericWebhookTriggerBlock()
    )
    team_id = scene.general if where == "another team" else scene.team_id
    if where == "removed from the library":
        await prisma.libraryagent.update_many(
            where={"agentGraphId": graph_id}, data={"isDeleted": True}
        )
    path, headers = await _presets(scene, scene.maker, team_id, way)

    refused = await api.post(
        f"{path}/setup-trigger", json=_trigger(graph_id, 1), headers=headers
    )

    assert refused.status_code == 404, refused.text
    assert not await prisma.integrationwebhook.count(
        where={"userId": scene.maker.user_id}
    )


@pytest.mark.parametrize("version", [1, 2])
async def test_a_key_for_the_owners_own_space_runs_each_version(
    api: httpx.AsyncClient, scene: Scene, started: Started, version: int
) -> None:
    """Made without naming an organization, it is given its owner's personal one, as
    the keys from before organizations were."""
    maker = scene.maker
    graph_id = await _two_versions(api, maker, maker.org_id, maker.team_id)
    _, plaintext = await create_api_key(
        name="For my own space",
        user_id=maker.user_id,
        permissions=[APIKeyPermission.EXECUTE_GRAPH],
    )

    answer = await _run_with_a_key(api, plaintext, graph_id, version)

    assert answer.status_code == 200, answer.text
    assert started.runs == [(graph_id, version, maker.team_id)]


async def test_who_is_one_of_its_owners(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene
) -> None:
    """Asked alone, without what the routes check before."""
    org_id, team_id, maker = scene.org_id, scene.team_id, scene.maker
    teams = await _version(await _two_versions(api, maker, org_id, team_id), 1)
    kept = await _version(await accounts.own_workflow(maker, org_id, team_id), 1)

    async def owns(graph: graph_db.GraphModel, person: Account, team: str) -> bool:
        return await runs_as_an_owner(graph, person.user_id, org_id, team)

    assert await owns(teams, maker, team_id)
    assert await owns(teams, scene.teammate, team_id)
    assert not await owns(teams, scene.colleague, team_id)
    assert not await owns(teams, maker, scene.general)
    # One the maker kept as their own.
    assert await owns(kept, maker, team_id)
    assert not await owns(kept, scene.teammate, team_id)
    assert not await owns(kept, maker, scene.general)

    await prisma.teammember.update_many(
        where={"teamId": team_id, "userId": scene.teammate.user_id},
        data={"status": OrgMemberStatus.SUSPENDED},
    )
    assert not await owns(teams, scene.teammate, team_id)
    await prisma.libraryagent.update_many(
        where={"agentGraphId": teams.id}, data={"isDeleted": True}
    )
    assert not await owns(teams, maker, team_id)


async def _version(graph_id: str, version: int) -> graph_db.GraphModel:
    row = await prisma.agentgraph.find_unique_or_raise(
        where={"graphVersionId": {"id": graph_id, "version": version}},
        include=AGENT_GRAPH_INCLUDE,
    )
    return graph_db.GraphModel.from_db(row)


async def _two_versions(
    api: httpx.AsyncClient,
    maker: Account,
    org_id: str,
    team_id: str,
    step: AnyBlockSchema | None = None,
) -> str:
    """Made and saved again in the builder, whose second version is the active one."""
    headers = maker.headers(org_id, team_id)
    made = await api.post(
        "/api/graphs",
        json={"graph": _workflow("Clock", step), "source": "builder"},
        headers=headers,
    )
    assert made.status_code == 200, made.text
    graph_id = made.json()["id"]
    saved = await api.put(
        f"/api/graphs/{graph_id}",
        json={**_workflow("Clock, newer", step), "id": graph_id},
        headers=headers,
    )
    assert saved.status_code == 200, saved.text
    return graph_id


async def _kept_in_the_team(accounts: Accounts, scene: Scene) -> str:
    """The maker's own in the team, in two versions."""
    maker = scene.maker
    graph_id = await accounts.own_workflow(maker, scene.org_id, scene.team_id)
    await prisma.agentgraph.create(
        data={
            "id": graph_id,
            "version": 2,
            "userId": maker.user_id,
            "createdByUserId": maker.user_id,
            "name": "My brief, newer",
            "description": "",
            "organizationId": scene.org_id,
            "teamId": scene.team_id,
        }
    )
    await prisma.libraryagent.update_many(
        where={"agentGraphId": graph_id}, data={"agentGraphVersion": 2}
    )
    return graph_id


async def _listed(maker: Account, graph_id: str) -> str:
    """Both versions approved in the marketplace; the newest one's listing."""
    await ensure_profile(maker.user_id, f"{maker.user_id}@example.com")
    listing = await prisma.storelisting.create(
        data={
            "slug": f"clock-{graph_id[:8]}",
            "agentGraphId": graph_id,
            "owningUserId": maker.user_id,
            "owningOrgId": maker.org_id,
            "hasApprovedVersion": True,
        }
    )
    versions = [
        await prisma.storelistingversion.create(
            data={
                "storeListingId": listing.id,
                "version": version,
                "agentGraphId": graph_id,
                "agentGraphVersion": version,
                "name": "Clock",
                "subHeading": "",
                "description": "",
                "imageUrls": [],
                "categories": [],
                "submissionStatus": SubmissionStatus.APPROVED,
                "organizationId": maker.org_id,
                "teamId": maker.team_id,
            }
        )
        for version in (1, 2)
    ]
    await prisma.storelisting.update(
        where={"id": listing.id}, data={"activeVersionId": versions[-1].id}
    )
    return versions[-1].id


def _workflow(name: str, step: AnyBlockSchema | None) -> dict[str, Any]:
    """Of the one step, by default one that says the time."""
    node = graph_db.Node(block_id=step.id, input_default={}) if step else _clock()
    return graph_db.Graph(name=name, description="", nodes=[node]).model_dump(
        mode="json"
    )


def _clock() -> graph_db.Node:
    return graph_db.Node(
        block_id=GetCurrentTimeBlock().id, input_default={"trigger": "now"}
    )


async def _presets(
    scene: Scene, person: Account, team_id: str, way: str
) -> tuple[str, dict[str, str]]:
    """Where the person makes one in the team, and the headers it takes."""
    if way == "app":
        return "/api/library/presets", person.headers(scene.org_id, team_id)
    _, plaintext = await create_api_key(
        name="A key for one team",
        user_id=person.user_id,
        permissions=list(APIKeyPermission),
        organization_id=scene.org_id,
        team_id_restriction=team_id,
    )
    return "/api/v2/library/presets", {"X-API-Key": plaintext}


def _preset(graph_id: str, version: int) -> dict[str, Any]:
    return {
        "graph_id": graph_id,
        "graph_version": version,
        "name": "Morning",
        "description": "",
        "inputs": {},
        "credentials": {},
        "credentials_inputs": {},
    }


def _trigger(graph_id: str, version: int) -> dict[str, Any]:
    return {
        "graph_id": graph_id,
        "graph_version": version,
        "name": "On a call",
        "trigger_config": {"constants": {}},
    }


async def _run_with_a_key(
    api: httpx.AsyncClient, plaintext: str, graph_id: str, version: int
) -> httpx.Response:
    return await api.post(
        f"/external-api/v1/graphs/{graph_id}/execute/{version}",
        json={"node_input": {}},
        headers={"X-API-Key": plaintext},
    )


async def _start(
    api: httpx.AsyncClient,
    way: str,
    graph_id: str,
    version: int,
    headers: dict[str, str],
) -> httpx.Response:
    if way == "external API":
        _, plaintext = await create_api_key(
            name="A key for one team",
            user_id=headers[USER_HEADER],
            permissions=[APIKeyPermission.EXECUTE_GRAPH],
            organization_id=headers["X-Org-Id"],
            team_id_restriction=headers["X-Team-Id"],
        )
        return await _run_with_a_key(api, plaintext, graph_id, version)
    if way == "run":
        return await api.post(
            f"/api/graphs/{graph_id}/execute/{version}",
            json={"inputs": {}, "credentials_inputs": {}},
            headers=headers,
        )
    return await api.post(
        f"/api/graphs/{graph_id}/schedules",
        json={
            "graph_version": version,
            "name": "Every morning",
            "cron": "0 9 * * *",
            "inputs": {},
            "timezone": "UTC",
        },
        headers=headers,
    )
