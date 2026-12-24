"""Asking for a version of a workflow that no workflow can have, end to end
through the real app: the web app's routes and both external APIs.

Someone who types a version number wrong is told so. It is never a server
error, however large or small the number, and nothing about their workflow
changes: not the version that runs, not its triggers, schedules or shares.
"""

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth.dependencies import get_unbanned_jwt_payload
from prisma.enums import APIKeyPermission
from pydantic import BaseModel
from starlette.routing import Mount

from backend.api.request_path.conftest import USER_HEADER, Accounts, Workflow
from backend.api.rest_api import app
from backend.data.auth import api_key
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

# What Postgres can count up to in the column that holds a version, and beyond.
LARGEST = 2**31 - 1
IMPOSSIBLE = [LARGEST + 1, -(2**31) - 1, 2**63, -(2**63) - 1, 10**30]

V1 = "/external-api/v1"
V2 = "/api/v2"
VERSION = "<the version>"


class Desk(BaseModel):
    """Someone with one workflow, in the organization they work in."""

    user_id: str
    headers: dict[str, str]
    org_id: str
    team_id: str
    workflow: Workflow


class Ask(BaseModel):
    """A request naming a version, of a route as its API documents it."""

    route: str
    params: dict[str, Any] = {}
    body: dict[str, Any] | None = None
    # Whether an acceptable one goes on to a service these tests don't start.
    needs_service: bool = False


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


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
async def desk(request, accounts: Accounts) -> AsyncIterator[Desk]:
    me = await accounts.personal()
    org_id, team_id = me.org_id, me.team_id
    if request.param == "a company":
        org_id, team_id = await accounts.team_org(me)
    _, plaintext = await api_key.create_api_key(
        name="versions",
        user_id=me.user_id,
        permissions=list(APIKeyPermission),
        organization_id=org_id,
        team_id_restriction=team_id,
    )
    yield Desk(
        user_id=me.user_id,
        headers={**me.headers(org_id, team_id), "X-API-Key": plaintext},
        org_id=org_id,
        team_id=team_id,
        workflow=await accounts.workflow(me, org_id, team_id),
    )
    # These hold on to the workflow, which the accounts' clean-up deletes.
    await prisma.agentgraphgrant.delete_many(where={"organizationId": org_id})
    await prisma.agentpreset.delete_many(where={"userId": me.user_id})
    await prisma.storelisting.delete_many(where={"owningUserId": me.user_id})


def _asks(desk: Desk) -> list[Ask]:
    """One request for each route that takes the version of a workflow."""
    graph = {"name": "Brief", "description": "", "nodes": [], "links": []}
    named = {"name": "Mine", "description": ""}
    preset = {**named, "graph_id": desk.workflow.graph_id, "graph_version": VERSION}
    listing = {**preset, "slug": "brief", "sub_heading": "Brief", "image_urls": []}
    schedule = {"name": "Daily", "cron": "0 9 * * *", "graph_version": VERSION}
    trigger = {**preset, "trigger_config": {}}
    return [
        Ask(route="GET /api/graphs/{graph_id}", params={"version": VERSION}),
        Ask(route="GET /api/graphs/{graph_id}/versions/{version}"),
        Ask(
            route="PUT /api/graphs/{graph_id}/versions/active",
            body={"active_graph_version": VERSION},
        ),
        Ask(
            route="POST /api/graphs/{graph_id}/execute/{graph_version}",
            body={"inputs": {}, "credentials_inputs": {}, "dry_run": True},
            needs_service=True,
        ),
        Ask(
            route="POST /api/graphs/{graph_id}/schedules",
            body={**schedule, "inputs": {}},
            needs_service=True,
        ),
        Ask(
            route="POST /api/graphs",
            body={"graph": {**graph, "forked_from_version": VERSION}},
        ),
        Ask(route="POST /api/graphs", body={"graph": {**graph, "version": VERSION}}),
        Ask(
            route="PUT /api/graphs/{graph_id}",
            body={
                **graph,
                "id": desk.workflow.graph_id,
                "forked_from_version": VERSION,
            },
        ),
        Ask(
            route="GET /api/library/agents/by-graph/{graph_id}",
            params={"version": VERSION},
        ),
        Ask(
            route="PATCH /api/library/agents/{library_agent_id}",
            body={"graph_version": VERSION},
        ),
        Ask(
            route="POST /api/library/presets",
            body={**preset, "inputs": {}, "credentials": {}},
        ),
        Ask(route="POST /api/library/presets/setup-trigger", body=trigger),
        Ask(
            route="POST /api/orgs/{org_id}/graphs/{graph_id}/grants",
            body={"principal_id": desk.team_id, "graph_version": VERSION},
        ),
        Ask(
            route="POST /api/store/submissions",
            body={**listing, "categories": ["productivity"]},
        ),
        Ask(
            route="POST /api/executions/admin/execution_analytics",
            body={"graph_id": desk.workflow.graph_id, "graph_version": VERSION},
        ),
        Ask(route=f"POST {V1}/graphs", body={**graph, "forked_from_version": VERSION}),
        Ask(
            route=f"POST {V1}/graphs/{{graph_id}}/execute/{{graph_version}}",
            body={"node_input": {}},
            needs_service=True,
        ),
        Ask(route=f"GET {V2}/graphs/{{graph_id}}", params={"version": VERSION}),
        Ask(
            route=f"PUT {V2}/graphs/{{graph_id}}/versions/active",
            body={"active_graph_version": VERSION},
        ),
        Ask(
            route=f"PATCH {V2}/library/agents/{{agent_id}}",
            body={"graph_version": VERSION},
        ),
        Ask(
            route=f"POST {V2}/schedules",
            body={**schedule, "graph_id": desk.workflow.graph_id},
            needs_service=True,
        ),
        Ask(route=f"POST {V2}/library/presets", body=preset),
        Ask(route=f"POST {V2}/library/presets/setup-trigger", body=trigger),
        Ask(route=f"POST {V2}/marketplace/submissions", body=listing),
    ]


async def test_an_impossible_version_is_refused_and_changes_nothing(
    site: httpx.AsyncClient, desk: Desk
):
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


async def test_zero_and_below_are_never_a_server_error(
    site: httpx.AsyncClient, desk: Desk
):
    failed = [
        f"{ask.route} with {version}: {answer.status_code}"
        for ask in _asks(desk)
        if not ask.needs_service
        for version in (0, -1, -(2**31))
        if (answer := await _send(site, desk, ask, version)).status_code >= 500
    ]

    assert not failed, "\n".join(failed)


async def test_the_version_was_the_only_thing_wrong(
    site: httpx.AsyncClient, desk: Desk
):
    """Or these requests would be refused whatever version they named."""
    refused = {
        ask.route: answer.text
        for ask in _asks(desk)
        if not ask.needs_service
        and (answer := await _send(site, desk, ask, 1)).status_code == 422
    }

    assert not refused


async def test_the_largest_possible_version_is_simply_not_there(
    site: httpx.AsyncClient, desk: Desk
):
    before = await _kept(desk)
    reads = [ask for ask in _asks(desk) if ask.route.startswith("GET ")]

    answers = {
        ask.route: (await _send(site, desk, ask, LARGEST)).status_code for ask in reads
    }
    first = {ask.route: (await _send(site, desk, ask, 1)).status_code for ask in reads}

    assert answers == dict.fromkeys(answers, 404)
    assert first == dict.fromkeys(first, 200)
    assert await _kept(desk) == before


async def test_every_route_that_takes_a_version_is_asked_here(desk: Desk):
    """The APIs' own documents say which routes those are."""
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
        graph_id=desk.workflow.graph_id,
        library_agent_id=desk.workflow.library_agent_id,
        agent_id=desk.workflow.library_agent_id,
        org_id=desk.org_id,
        version=version,
        graph_version=version,
    )
    return await site.request(
        method,
        path,
        headers=desk.headers,
        params=fill(ask.params),
        json=fill(ask.body),
    )


async def _kept(desk: Desk) -> dict[str, list[dict]]:
    """The rows the person has that a request naming a version could change."""
    mine: Any = {"userId": desk.user_id}
    tables = {
        "workflows": await prisma.agentgraph.find_many(where=mine),
        "library": await prisma.libraryagent.find_many(where=mine),
        "presets": await prisma.agentpreset.find_many(where=mine),
        "runs": await prisma.agentgraphexecution.find_many(where=mine),
        "shares": await prisma.agentgraphgrant.find_many(
            where={"agentGraphId": desk.workflow.graph_id}
        ),
        "listings": await prisma.storelisting.find_many(
            where={"agentGraphId": desk.workflow.graph_id}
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
