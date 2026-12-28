"""A run in an organization is private to whoever started it; real database.

Three people share a team organization's default team and a workflow there:
the owner, who made the organization, the runner and a teammate. The runner's
finished run carries their notes in its inputs, a step's input and its summary.
Asked by the teammate or the owner, every way the app reads a run leaves it out
or refuses it, and the runner still reads it: the run lists, opening it with
its steps, the Library, Home, its share link, saving it as a preset, the credit
history's run link, the websocket, Otto's output tool and the External API. A
run marked TEAM is read by the team, except an expert's.

Outside ``orgs/``, whose conftest stubs ``server`` and the live tenancy checks
these tests read for real.
"""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import httpx
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException, WebSocket
from prisma import Json
from prisma.enums import (
    AgentExecutionStatus,
    APIKeyPermission,
    OwnerType,
    ResourceVisibility,
)
from pydantic import BaseModel

import backend.data.redis_client as redis_client
from backend.api.conn_manager import ConnectionManager
from backend.api.external import middleware, rate_limit
from backend.api.external.fastapi_app import external_api
from backend.api.external.v2.app import v2_app
from backend.api.features.graph_executions import routes as run_routes
from backend.api.features.graph_executions import sharing
from backend.api.features.graph_executions.model import ExecutionShareRequest
from backend.api.features.home.service import build_home_dashboard
from backend.api.features.library import db as library_db
from backend.api.features.library._add_to_library import library_scope_key
from backend.api.features.library.model import (
    LibraryAgentPresetCreatableFromGraphExecution,
)
from backend.api.features.orgs import db as orgs_db
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.copilot.tools._test_data import make_session
from backend.copilot.tools.agent_output import AgentOutputTool
from backend.copilot.tools.execution_utils import wait_for_execution
from backend.copilot.tools.models import ErrorResponse
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data.auth import api_key
from backend.data.credit_history.enrichment import enrich_credit_history
from backend.data.execution import (
    AsyncRedisExecutionEventBus,
    get_graph_executions_paginated,
)
from backend.data.model import CreditTransactionItem
from backend.data.user import get_or_create_user
from backend.util.exceptions import NotFoundError
from backend.util.test import SpinTestServer

SECRET = "the runner's private notes"


class World(BaseModel):
    """``run`` is the runner's, in the default team ``team`` they all share."""

    org: str
    team: str
    owner: str
    runner: str
    teammate: str
    graph_id: str
    graph_version: int
    input_node: str
    run: str

    def ctx(self, user_id: str, team_id: str | None = None) -> RequestContext:
        owner = user_id == self.owner
        return RequestContext(
            user_id=user_id,
            org_id=self.org,
            team_id=team_id,
            is_org_owner=owner,
            is_org_admin=owner,
            is_org_billing_manager=False,
            is_team_admin=owner,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )

    def others(self) -> tuple[str, str]:
        """Everyone in the organization who didn't start the run."""
        return self.teammate, self.owner


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def world(server: SpinTestServer) -> AsyncIterator[World]:
    owner, runner, teammate = [await _user() for _ in range(3)]
    org = await orgs_db.create_org("Private runs", f"private-runs-{_hex()}", owner)
    for user_id in (runner, teammate):
        await orgs_db.add_org_member(org.id, user_id)
    team = await prisma.models.Team.prisma().find_first_or_raise(
        where={"orgId": org.id, "isDefault": True}
    )
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(_echo_graph(), runner),
        runner,
        organization_id=org.id,
        team_id=team.id,
    )
    # A run is only created for a workflow in a library. New work in a team
    # belongs to the team, so the entry is the team's.
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": True,
            "organizationId": org.id,
            "teamId": team.id,
            "scopeKey": library_scope_key(org.id, team.id),
        }
    )
    input_node = next(
        node.id for node in graph.nodes if node.block_id == AgentInputBlock().id
    )
    world = World(
        org=org.id,
        team=team.id,
        owner=owner,
        runner=runner,
        teammate=teammate,
        graph_id=graph.id,
        graph_version=graph.version,
        input_node=input_node,
        run=await _finished_run(runner, graph.id, graph.version, input_node, org.id),
    )
    try:
        yield world
    finally:
        await _clean_up([owner, runner, teammate], org.id)


@pytest.fixture
def membership_cache():
    """The External API caches who holds a membership; empty it before and
    after the test, whether or not the test passes."""
    middleware.holds_membership.cache_clear()
    yield
    middleware.holds_membership.cache_clear()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_teammate_does_not_see_a_members_private_run(server: SpinTestServer):
    """The first release promises runs private to whoever started them."""
    users = [await _user() for _ in range(3)]
    owner, runner, teammate = users
    org = await orgs_db.create_org("Recheck org", f"recheck-{_hex()}", owner)
    try:
        for user_id in (runner, teammate):
            await orgs_db.add_org_member(org.id, user_id)
        default_team = await prisma.models.Team.prisma().find_first_or_raise(
            where={"orgId": org.id, "isDefault": True}
        )
        graph = await prisma.models.AgentGraph.prisma().create(
            data={
                "userId": runner,
                "name": "Recheck workflow",
                "organizationId": org.id,
                "teamId": default_team.id,
            }
        )
        run = await prisma.models.AgentGraphExecution.prisma().create(
            data={
                "agentGraphId": graph.id,
                "agentGraphVersion": graph.version,
                "userId": runner,
                "organizationId": org.id,
                "teamId": default_team.id,
                "visibility": "PRIVATE",
            }
        )

        seen = await get_graph_executions_paginated(
            user_id=teammate, graph_id=graph.id, organization_id=org.id
        )

        assert run.id not in {execution.id for execution in seen.executions}
    finally:
        await _clean_up(users, org.id)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("in_team", [False, True], ids=["org request", "team request"])
async def test_the_run_lists_leave_out_a_teammates_run(world: World, in_team: bool):
    team = world.team if in_team else None
    for user_id in (*world.others(), world.runner):
        listed = await _listed_runs(world, user_id, team)
        if user_id == world.runner:
            assert listed == {"all runs": True, "workflow runs": True, "data": True}
        else:
            assert listed == {"all runs": False, "workflow runs": False, "data": False}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("in_team", [False, True], ids=["org request", "team request"])
async def test_a_teammates_run_and_its_steps_cannot_be_opened(
    world: World, in_team: bool
):
    team = world.team if in_team else None
    for user_id in world.others():
        with pytest.raises(HTTPException) as refused:
            await run_routes.get_graph_execution(
                world.graph_id, world.run, user_id, world.ctx(user_id, team)
            )
        assert refused.value.status_code == 404
        assert SECRET not in str(refused.value.detail)
        assert (
            await execution_db.get_graph_execution_meta(
                user_id, world.run, organization_id=world.org
            )
            is None
        )

    opened = await run_routes.get_graph_execution(
        world.graph_id, world.run, world.runner, world.ctx(world.runner, team)
    )
    assert isinstance(opened, execution_db.GraphExecutionWithNodes)
    assert opened.inputs == {"brief": SECRET}
    assert {"value": SECRET} in [step.input_data for step in opened.node_executions]


@pytest.mark.asyncio(loop_scope="session")
async def test_the_library_shows_no_teammates_run(world: World):
    for user_id in (*world.others(), world.runner):
        listed = await library_db.list_library_agents(
            user_id, include_executions=True, organization_id=world.org
        )
        entry = next(a for a in listed.agents if a.graph_id == world.graph_id)
        ran = user_id == world.runner
        assert entry.execution_count == (1 if ran else 0)
        assert [r.activity_summary for r in entry.recent_executions] == (
            [SECRET] if ran else []
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_home_shows_no_teammates_run(world: World):
    for user_id in (*world.others(), world.runner):
        home = await build_home_dashboard(
            user_id=user_id, organization_id=world.org, ctx=world.ctx(user_id)
        )
        shown = home.model_dump_json()
        assert (world.run in shown) is (user_id == world.runner)
        if user_id != world.runner:
            assert SECRET not in shown


@pytest.mark.asyncio(loop_scope="session")
async def test_a_teammates_run_cannot_be_shared(world: World):
    for user_id in world.others():
        with pytest.raises(HTTPException) as refused:
            await run_routes.enable_execution_sharing(
                world.graph_id,
                world.run,
                user_id,
                world.ctx(user_id, world.team),
                ExecutionShareRequest(),
            )
        assert refused.value.status_code == 404
        with pytest.raises(NotFoundError):
            await sharing.share_execution(user_id, world.run)

    stored = await prisma.models.AgentGraphExecution.prisma().find_unique_or_raise(
        where={"id": world.run}
    )
    assert (stored.isShared, stored.shareToken) == (False, None)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_teammates_run_cannot_be_saved_as_a_preset(world: World):
    """Saving a run as a preset copies its inputs and connections."""
    for user_id in world.others():
        with pytest.raises(NotFoundError):
            await library_db.create_preset_from_graph_execution(
                user_id,
                LibraryAgentPresetCreatableFromGraphExecution(
                    graph_execution_id=world.run,
                    name="Copied",
                    description="",
                ),
                organization_id=world.org,
                team_id=world.team,
            )
    assert not await prisma.models.AgentPreset.prisma().find_first(
        where={"agentGraphId": world.graph_id}
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_the_credit_history_links_only_to_runs_its_reader_can_open(
    world: World,
):
    """The organization's ledger still lists every member's charge, named
    after the workflow everyone opens; the link to the run, its status and
    start time are for those who can open it."""
    charge = CreditTransactionItem(
        user_id=world.runner,
        usage_graph_id=world.graph_id,
        usage_execution_id=world.run,
        amount=-12,
    )
    for user_id in (*world.others(), world.runner):
        (item,) = await enrich_credit_history([charge], user_id, world.org)
        ran = user_id == world.runner
        assert item.usage_execution_id == world.run
        assert item.agent_name == "Weekly notes"
        assert item.execution_available is ran
        assert item.execution_status == (
            AgentExecutionStatus.COMPLETED if ran else None
        )
        assert (item.execution_started_at is not None) is ran


@pytest.mark.asyncio(loop_scope="session")
async def test_a_teammate_cannot_subscribe_to_a_teammates_run(world: World):
    """Nor do its events reach their subscription to the workflow's runs."""
    # Subscriptions are per user: a subscription to one run finds it among the
    # subscriber's own runs, and each channel carries one user's runs. These
    # checks pass with or without run_reader_filter, so they cover the
    # websocket, not the run rule.
    manager = ConnectionManager()
    sockets = {user_id: _socket() for user_id in (*world.others(), world.runner)}
    redis_client.get_redis.cache_clear()
    try:
        for user_id in world.others():
            with pytest.raises(ValueError, match="not found"):
                await manager.subscribe_graph_exec(
                    user_id=user_id,
                    graph_exec_id=world.run,
                    websocket=sockets[user_id].websocket,
                )
            await manager.subscribe_graph_execs(
                user_id=user_id,
                graph_id=world.graph_id,
                organization_id=world.org,
                team_id=world.team,
                websocket=sockets[user_id].websocket,
            )
        await manager.subscribe_graph_exec(
            user_id=world.runner,
            graph_exec_id=world.run,
            websocket=sockets[world.runner].websocket,
        )
        await asyncio.sleep(0.2)

        meta = await execution_db.get_graph_execution_meta(world.runner, world.run)
        assert meta is not None
        await AsyncRedisExecutionEventBus().publish(meta)

        assert await _arrives(lambda: sockets[world.runner].events)
        # The runner's socket has the event, so a delivery would be in by now.
        await asyncio.sleep(0.5)
        for user_id in world.others():
            assert sockets[user_id].events == []
    finally:
        for user_id, socket in sockets.items():
            await manager.disconnect_socket(socket.websocket, user_id=user_id)
        redis_client.disconnect()


@pytest.mark.asyncio(loop_scope="session")
async def test_otto_cannot_read_a_teammates_run(world: World):
    for user_id in world.others():
        session = make_session(user_id, organization_id=world.org, team_id=world.team)
        answer = await AgentOutputTool()._execute(
            user_id=user_id, session=session, execution_id=world.run
        )
        assert isinstance(answer, ErrorResponse)
        assert "not found" in answer.message
        assert SECRET not in answer.model_dump_json()
        waited = await wait_for_execution(
            user_id=user_id,
            graph_id=world.graph_id,
            execution_id=world.run,
            timeout_seconds=1,
            organization_id=world.org,
            team_id=world.team,
        )
        assert waited is None

    session = make_session(world.runner, organization_id=world.org, team_id=world.team)
    answer = await AgentOutputTool()._execute(
        user_id=world.runner,
        session=session,
        execution_id=world.run,
        show_execution_details=True,
    )
    assert not isinstance(answer, ErrorResponse), answer.message
    assert SECRET in answer.model_dump_json()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.usefixtures("membership_cache")
async def test_the_external_api_does_not_read_a_teammates_run(world: World, mocker):
    # v1's per-key request counter lives in Redis; its own tests cover it.
    mocker.patch.object(rate_limit, "_incr_window", AsyncMock(return_value=1))
    results = f"/v1/graphs/{world.graph_id}/executions/{world.run}/results"
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=external_api), base_url="http://test"
        ) as v1,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=v2_app), base_url="http://test"
        ) as v2,
    ):
        for user_id in (*world.others(), world.runner):
            key = {"X-API-Key": await _key(user_id, world.org)}
            read = {
                "v1 results": await v1.get(results, headers=key),
                "v2 run": await v2.get(f"/runs/{world.run}", headers=key),
            }
            listed = await v2.get("/runs", headers=key)
            ran = user_id == world.runner
            for name, response in read.items():
                assert response.status_code == (200 if ran else 404), name
                assert (SECRET in response.text) is ran, name
            assert listed.status_code == 200, listed.text
            assert (world.run in listed.text) is ran


@pytest.mark.asyncio(loop_scope="session")
async def test_a_run_shared_with_the_team_is_read_by_it_unless_an_experts(
    world: World,
):
    await prisma.models.AgentGraphExecution.prisma().update(
        where={"id": world.run}, data={"visibility": ResourceVisibility.TEAM}
    )
    expert = await prisma.models.Expert.prisma().create(
        data={
            "name": "Analyst",
            "role": "Analysis",
            "identity": "Analyst",
            "ownerUserId": world.runner,
            "organizationId": world.org,
            "teamId": world.team,
        }
    )
    expert_run = await _finished_run(
        world.runner, world.graph_id, world.graph_version, world.input_node, world.org
    )
    await prisma.models.AgentGraphExecution.prisma().update(
        where={"id": expert_run},
        data={"visibility": ResourceVisibility.TEAM, "expertId": expert.id},
    )

    for user_id in world.others():
        listed = await get_graph_executions_paginated(
            user_id, graph_id=world.graph_id, organization_id=world.org
        )
        assert [run.id for run in listed.executions] == [world.run]
        opened = await run_routes.get_graph_execution(
            world.graph_id, world.run, user_id, world.ctx(user_id, world.team)
        )
        assert opened.inputs == {"brief": SECRET}


class _Socket(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    websocket: AsyncMock
    events: list[dict]


def _socket() -> _Socket:
    websocket = AsyncMock(spec=WebSocket)
    socket = _Socket(websocket=websocket, events=[])
    websocket.send_text = AsyncMock(
        side_effect=lambda text: socket.events.append(json.loads(text))
    )
    return socket


async def _arrives(events, timeout: float = 10.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if events():
            return True
        await asyncio.sleep(0.05)
    return False


async def _listed_runs(world: World, user_id: str, team: str | None) -> dict:
    """Whether each run list shows the runner's run to *user_id*."""
    ctx = world.ctx(user_id, team)
    every = await run_routes.list_graphs_executions(user_id, ctx)
    of_workflow = await run_routes.list_graph_executions(
        world.graph_id, user_id, ctx, page=1, page_size=25
    )
    data = await get_graph_executions_paginated(
        user_id, graph_id=world.graph_id, organization_id=world.org
    )
    return {
        "all runs": world.run in {run.id for run in every},
        "workflow runs": world.run in {run.id for run in of_workflow.executions},
        "data": world.run in {run.id for run in data.executions},
    }


def _echo_graph() -> graph_db.Graph:
    """Its input straight to its output."""
    nodes = [
        graph_db.Node(block_id=AgentInputBlock().id, input_default={"name": "brief"}),
        graph_db.Node(block_id=AgentOutputBlock().id, input_default={"name": "notes"}),
    ]
    return graph_db.Graph(
        name="Weekly notes",
        description="",
        nodes=nodes,
        links=[
            graph_db.Link(
                source_id=nodes[0].id,
                sink_id=nodes[1].id,
                source_name="result",
                sink_name="value",
            )
        ],
    )


async def _finished_run(
    user_id: str, graph_id: str, graph_version: int, input_node: str, org: str
) -> str:
    team = await prisma.models.Team.prisma().find_first_or_raise(
        where={"orgId": org, "isDefault": True}
    )
    run = await execution_db.create_graph_execution(
        graph_id=graph_id,
        graph_version=graph_version,
        starting_nodes_input=[(input_node, {"value": SECRET})],
        inputs={"brief": SECRET},
        user_id=user_id,
        organization_id=org,
        team_id=team.id,
    )
    now = datetime.now(timezone.utc)
    await prisma.models.AgentGraphExecution.prisma().update(
        where={"id": run.id},
        data={
            "executionStatus": AgentExecutionStatus.COMPLETED,
            "startedAt": now,
            "endedAt": now,
            "stats": Json({"activity_status": SECRET}),
        },
    )
    return run.id


async def _key(user_id: str, organization_id: str) -> str:
    _, plaintext = await api_key.create_api_key(
        name="private runs",
        user_id=user_id,
        permissions=list(APIKeyPermission),
        organization_id=organization_id,
    )
    return plaintext


async def _clean_up(users: list[str], org: str) -> None:
    memberships = await prisma.models.OrgMember.prisma().find_many(
        where={"userId": {"in": users}}
    )
    orgs = sorted({membership.orgId for membership in memberships} | {org})
    # Their runs go with them; the team's workflow and entry go by the org.
    await prisma.models.User.prisma().delete_many(where={"id": {"in": users}})
    await prisma.models.LibraryAgent.prisma().delete_many(
        where={"organizationId": {"in": orgs}}
    )
    await prisma.models.AgentGraph.prisma().delete_many(
        where={"organizationId": {"in": orgs}}
    )
    await prisma.models.Organization.prisma().delete_many(where={"id": {"in": orgs}})


async def _user() -> str:
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"private-runs-{_hex()}@example.com"}
    )
    return user.id


def _hex() -> str:
    return uuid.uuid4().hex[:12]
