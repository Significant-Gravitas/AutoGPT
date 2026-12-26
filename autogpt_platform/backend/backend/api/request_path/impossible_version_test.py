"""Naming the version of a workflow, end to end through the real app: the web
app's routes and both external APIs.

A number too large or too small for any workflow to have is refused. It is
never a server error, and nothing about the workflow changes: not the version
that runs, not its triggers, schedules or shares. The version a workflow really
has always works, also when it was saved below version 1, as an import that
names its own version can be.
"""

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth.dependencies import get_unbanned_jwt_payload
from prisma.enums import APIKeyPermission
from pydantic import BaseModel
from pytest_mock import MockerFixture
from starlette.routing import Mount

from backend.api.external.v2 import schedules as v2_schedules
from backend.api.features.schedules import routes as schedule_routes
from backend.api.request_path.conftest import USER_HEADER, Account, Accounts
from backend.api.rest_api import app
from backend.blocks import _base as block_base
from backend.blocks.generic_webhook.triggers import GenericWebhookTriggerBlock
from backend.blocks.io import AgentInputBlock
from backend.data.auth import api_key
from backend.data.db import prisma
from backend.executor import utils as execution_utils
from backend.executor.scheduler_models import GraphExecutionJobInfo
from backend.integrations.webhooks import _base as webhooks_base

pytestmark = pytest.mark.asyncio(loop_scope="session")

# What Postgres can count up to in the column that holds a version, and beyond.
LARGEST = 2**31 - 1
IMPOSSIBLE = [LARGEST + 1, -(2**31) - 1, 2**63, -(2**63) - 1, 10**30]
# Versions a workflow can have been saved at.
SAVED_AT = [1, 0, -3]

V1 = "/external-api/v1"
V2 = "/api/v2"
VERSION = "<the version>"

# Someone, and the organization and team they work in.
Place = tuple[Account, str, str]


class Desk(BaseModel):
    """Someone with two workflows saved at the same version, in the
    organization they work in: one to run, and one a webhook starts."""

    user_id: str
    headers: dict[str, str]
    org_id: str
    team_id: str
    in_a_company: bool
    graph_id: str
    library_agent_id: str
    triggered_graph_id: str


class Ask(BaseModel):
    """A request naming a version, of a route as its API documents it."""

    route: str
    params: dict[str, Any] = {}
    body: dict[str, Any] | None = None
    # A listing is of one's own workflow, not a team's.
    own_only: bool = False
    # The lowest version the route has ever taken.
    lowest: int = -(2**31)
    # It acts on an expert's paused schedule, which the desk has none of, so
    # it is asked only to refuse a version, never to work with one.
    refuses_only: bool = False


@pytest.fixture(autouse=True)
def outside_the_api(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    """The queue and the scheduler, services these tests don't start: a run is
    queued, and a schedule is answered as the scheduler would."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    # Triggers need a platform URL, which CI doesn't set.
    for config in (block_base.app_config, webhooks_base.app_config):
        monkeypatch.setattr(config, "platform_base_url", "https://example.com")
    queue = MagicMock(publish_message=AsyncMock())
    mocker.patch.object(
        execution_utils, "get_async_execution_queue", AsyncMock(return_value=queue)
    )

    async def scheduled(**asked: Any) -> GraphExecutionJobInfo:
        return GraphExecutionJobInfo(
            **{name: value for name, value in asked.items() if value is not None},
            id="schedule",
            next_run_time="2099-01-01T09:00:00+00:00",
        )

    scheduler = MagicMock(add_execution_schedule=scheduled)
    # A saved workflow gets a cover picture later, from an image service.
    mocker.patch("backend.api.features.library.db.add_generated_agent_image")
    for routes in (schedule_routes, v2_schedules):
        mocker.patch.object(routes, "get_scheduler_client", return_value=scheduler)


@pytest_asyncio.fixture(loop_scope="session")
async def site(api: httpx.AsyncClient) -> AsyncIterator[httpx.AsyncClient]:
    """The real app, whose failures reach the caller as the 500 they'd see."""

    def payload(request: fastapi.Request) -> dict:
        user_id = request.headers[USER_HEADER]
        return {"sub": user_id, "role": "admin", "email": f"{user_id}@example.com"}

    app.dependency_overrides[get_unbanned_jwt_payload] = payload
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        yield client


@pytest_asyncio.fixture(loop_scope="session", params=["their own", "a company"])
async def place(request, accounts: Accounts) -> AsyncIterator[Place]:
    me = await accounts.personal()
    await prisma.profile.create(
        data={
            "userId": me.user_id,
            "name": "Me",
            "username": me.user_id,
            "description": "",
            "links": [],
        }
    )
    org_id, team_id = me.org_id, me.team_id
    if request.param == "a company":
        org_id, team_id = await accounts.team_org(me)
    yield me, org_id, team_id
    # These hold on to the workflow, which the accounts' clean-up deletes.
    await prisma.agentgraphgrant.delete_many(where={"organizationId": org_id})
    await prisma.agentpreset.delete_many(where={"userId": me.user_id})
    await prisma.integrationwebhook.delete_many(where={"userId": me.user_id})
    await prisma.storelisting.delete_many(where={"owningUserId": me.user_id})


async def _desk(site: httpx.AsyncClient, place: Place, version: int) -> Desk:
    me, org_id, team_id = place
    _, plaintext = await api_key.create_api_key(
        name="versions",
        user_id=me.user_id,
        permissions=list(APIKeyPermission),
        organization_id=org_id,
        team_id_restriction=team_id,
    )
    headers = {**me.headers(org_id, team_id), "X-API-Key": plaintext}

    async def saved(node: dict[str, Any]) -> str:
        graph = {"name": "Brief", "description": "", "nodes": [node], "links": []}
        answer = await site.post(
            "/api/graphs",
            headers=headers,
            json={"graph": {**graph, "version": version}},
        )
        assert answer.status_code == 200, answer.text
        assert answer.json()["version"] == version
        return answer.json()["id"]

    graph_id = await saved(
        {
            "block_id": AgentInputBlock().id,
            "input_default": {"name": "brief", "value": "This week"},
        }
    )
    entry = await prisma.libraryagent.find_first_or_raise(
        where={"agentGraphId": graph_id}
    )
    return Desk(
        user_id=me.user_id,
        headers=headers,
        org_id=org_id,
        team_id=team_id,
        in_a_company=org_id != me.org_id,
        graph_id=graph_id,
        library_agent_id=entry.id,
        triggered_graph_id=await saved({"block_id": GenericWebhookTriggerBlock().id}),
    )


def _asks(desk: Desk) -> list[Ask]:
    """One request for each route that takes the version of a workflow, the
    one that saves a new version last."""
    graph = {"name": "Brief", "description": "", "nodes": [], "links": []}
    preset = {
        "name": "Mine",
        "description": "",
        "graph_id": desk.graph_id,
        "graph_version": VERSION,
    }
    listing = {**preset, "sub_heading": "Brief", "image_urls": []}
    schedule = {"name": "Daily", "cron": "0 9 * * *", "graph_version": VERSION}
    trigger = {**preset, "graph_id": desk.triggered_graph_id, "trigger_config": {}}
    slug = desk.user_id[-8:]
    return [
        Ask(route="GET /api/graphs/{graph_id}", params={"version": VERSION}),
        Ask(route="GET /api/graphs/{graph_id}/versions/{version}"),
        Ask(
            route="GET /api/library/agents/by-graph/{graph_id}",
            params={"version": VERSION},
        ),
        Ask(route=f"GET {V2}/graphs/{{graph_id}}", params={"version": VERSION}),
        Ask(
            route="POST /api/graphs/{graph_id}/execute/{graph_version}",
            body={"inputs": {}, "credentials_inputs": {}, "dry_run": True},
        ),
        Ask(
            route=f"POST {V1}/graphs/{{graph_id}}/execute/{{graph_version}}",
            body={"node_input": {}},
        ),
        Ask(
            route="POST /api/graphs/{graph_id}/schedules",
            body={**schedule, "inputs": {}},
        ),
        Ask(route=f"POST {V2}/schedules", body={**schedule, "graph_id": desk.graph_id}),
        Ask(
            route="POST /api/library/presets",
            body={**preset, "inputs": {}, "credentials": {}},
        ),
        Ask(route=f"POST {V2}/library/presets", body=preset),
        Ask(route="POST /api/library/presets/setup-trigger", body=trigger),
        Ask(route=f"POST {V2}/library/presets/setup-trigger", body=trigger),
        Ask(
            route="POST /api/orgs/{org_id}/graphs/{graph_id}/grants",
            body={"principal_id": desk.team_id, "graph_version": VERSION},
        ),
        Ask(
            route="POST /api/store/submissions",
            body={**listing, "slug": f"web-{slug}", "categories": ["productivity"]},
            own_only=True,
            lowest=1,
        ),
        Ask(
            route=f"POST {V2}/marketplace/submissions",
            body={**listing, "slug": f"api-{slug}"},
            own_only=True,
        ),
        Ask(
            route="POST /api/executions/admin/execution_analytics",
            body={"graph_id": desk.graph_id, "graph_version": VERSION},
        ),
        Ask(
            route="PUT /api/graphs/{graph_id}/versions/active",
            body={"active_graph_version": VERSION},
        ),
        Ask(
            route=f"PUT {V2}/graphs/{{graph_id}}/versions/active",
            body={"active_graph_version": VERSION},
        ),
        Ask(
            route="PATCH /api/library/agents/{library_agent_id}",
            body={"graph_version": VERSION},
        ),
        Ask(
            route=f"PATCH {V2}/library/agents/{{agent_id}}",
            body={"graph_version": VERSION},
        ),
        Ask(
            route="POST /api/graphs",
            body={"graph": {**graph, "forked_from_version": VERSION}},
        ),
        Ask(route="POST /api/graphs", body={"graph": {**graph, "version": VERSION}}),
        Ask(route=f"POST {V1}/graphs", body={**graph, "forked_from_version": VERSION}),
        Ask(
            route="PUT /api/graphs/{graph_id}",
            body={**graph, "id": desk.graph_id, "forked_from_version": VERSION},
        ),
        Ask(
            route="POST /api/experts/{expert_id}/schedules/{schedule_id}/resume",
            params={"workflow_id": "no-such-workflow"},
            body={
                **schedule,
                "id": "no-such-schedule",
                "user_id": desk.user_id,
                "graph_id": desk.graph_id,
                "input_data": {},
                "next_run_time": "",
            },
            refuses_only=True,
        ),
    ]


async def test_an_impossible_version_is_refused_and_changes_nothing(
    site: httpx.AsyncClient, place: Place
):
    desk = await _desk(site, place, 1)
    before = await _kept(desk)

    wrong = [
        f"{ask.route} with {version}: {answer.status_code}"
        for ask in _asks(desk)
        for version in IMPOSSIBLE
        if (answer := await _send(site, desk, ask, version)).status_code
        not in (400, 404, 422)
    ]

    assert not wrong, "\n".join(wrong)
    assert await _kept(desk) == before


@pytest.mark.parametrize("version", SAVED_AT)
async def test_a_workflow_works_at_the_version_it_was_saved_at(
    site: httpx.AsyncClient, place: Place, version: int
):
    desk = await _desk(site, place, version)

    failed = [
        f"{ask.route}: {answer.status_code} {answer.text[:200]}"
        for ask in _asks(desk)
        if version >= ask.lowest
        and not ask.refuses_only
        and not (ask.own_only and desk.in_a_company)
        and not (answer := await _send(site, desk, ask, version)).is_success
    ]

    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("version", SAVED_AT)
async def test_a_preset_is_saved_from_a_run_of_that_version(
    site: httpx.AsyncClient, place: Place, version: int
):
    desk = await _desk(site, place, version)
    run = await site.post(
        f"/api/graphs/{desk.graph_id}/execute/{version}",
        headers=desk.headers,
        json={"inputs": {}, "credentials_inputs": {}, "dry_run": True},
    )
    assert run.status_code == 200, run.text

    saved = await site.post(
        "/api/library/presets",
        headers=desk.headers,
        json={
            "graph_execution_id": run.json()["id"],
            "name": "Again",
            "description": "",
        },
    )

    assert saved.status_code == 200, saved.text
    assert saved.json()["graph_version"] == version
    listed = await site.get(
        "/api/library/presets",
        headers=desk.headers,
        params={"graph_id": desk.graph_id},
    )
    assert listed.status_code == 200, listed.text
    assert [preset["name"] for preset in listed.json()["presets"]] == ["Again"]


async def test_a_version_the_workflow_does_not_have_is_never_a_server_error(
    site: httpx.AsyncClient, place: Place
):
    desk = await _desk(site, place, 1)
    answers = {
        (ask.route, version): (await _send(site, desk, ask, version)).status_code
        for ask in _asks(desk)
        for version in (0, -1, -(2**31), 7, LARGEST)
    }

    assert not {asked: code for asked, code in answers.items() if code >= 500}
    reads = {asked: code for asked, code in answers.items() if "GET " in asked[0]}
    assert reads == dict.fromkeys(reads, 404)


async def test_every_route_that_takes_a_version_is_asked_here(
    site: httpx.AsyncClient, place: Place
):
    """The APIs' own documents say which routes those are."""
    desk = await _desk(site, place, 1)
    documented = {
        f"{method.upper()} {prefix}{path}"
        for prefix, served in _served(app)
        for path, operations in served.openapi()["paths"].items()
        for method, operation in operations.items()
        if _takes_a_version(operation, served.openapi())
    }

    assert documented - {ask.route for ask in _asks(desk)} == set()


async def _send(
    site: httpx.AsyncClient, desk: Desk, ask: Ask, version: int
) -> httpx.Response:
    def fill(value: Any) -> Any:
        return json.loads(json.dumps(value).replace(f'"{VERSION}"', str(version)))

    method, path = ask.route.split(" ")
    path = path.format(
        graph_id=desk.graph_id,
        library_agent_id=desk.library_agent_id,
        agent_id=desk.library_agent_id,
        org_id=desk.org_id,
        version=version,
        graph_version=version,
        expert_id="no-such-expert",
        schedule_id="no-such-schedule",
    )
    return await site.request(
        method,
        path,
        headers=desk.headers,
        params=fill(ask.params),
        json=fill(ask.body),
    )


async def _kept(desk: Desk) -> dict[str, list[dict]]:
    """The rows a request naming a version could change."""
    here: Any = {"organizationId": desk.org_id}
    mine: Any = {"userId": desk.user_id}
    tables = {
        "workflows": await prisma.agentgraph.find_many(where=here),
        "library": await prisma.libraryagent.find_many(where=here),
        "presets": await prisma.agentpreset.find_many(where=mine),
        "webhooks": await prisma.integrationwebhook.find_many(where=mine),
        "runs": await prisma.agentgraphexecution.find_many(where=mine),
        "shares": await prisma.agentgraphgrant.find_many(where=here),
        "listings": await prisma.storelisting.find_many(
            where={"owningUserId": desk.user_id}
        ),
    }
    return {
        name: sorted((row.model_dump() for row in rows), key=lambda row: row["id"])
        for name, rows in tables.items()
    }


def _served(
    served: fastapi.FastAPI, prefix: str = ""
) -> Iterator[tuple[str, fastapi.FastAPI]]:
    yield prefix, served
    for route in served.routes:
        if isinstance(route, Mount) and isinstance(route.app, fastapi.FastAPI):
            yield from _served(route.app, prefix + route.path)


def _takes_a_version(operation: dict, document: dict) -> bool:
    asked = [
        (parameter["name"], parameter["schema"])
        for parameter in operation.get("parameters", [])
    ]
    for content in operation.get("requestBody", {}).get("content", {}).values():
        asked += _fields(content["schema"], document, set())
    return any(
        name.removeprefix("active_").removeprefix("forked_from_")
        in ("version", "graph_version")
        and '"integer"' in json.dumps(schema)
        and "const" not in schema
        for name, schema in asked
    )


def _fields(schema: dict, document: dict, seen: set[str]) -> Iterator[tuple[str, dict]]:
    if reference := schema.get("$ref"):
        if reference in seen:
            return
        seen.add(reference)
        schema = document["components"]["schemas"][reference.rsplit("/", 1)[-1]]
    for part in ("anyOf", "allOf", "oneOf"):
        for branch in schema.get(part, []):
            yield from _fields(branch, document, seen)
    if isinstance(schema.get("items"), dict):
        yield from _fields(schema["items"], document, seen)
    for name, field in schema.get("properties", {}).items():
        yield name, field
        yield from _fields(field, document, seen)
