"""Every tool the MCP server exposes keeps a key pinned to a team to that
team, end to end: the server's own tool handler, a real key pinned to team A
and verified as the MCP mount verifies one, and an organization with two
teams and its home in Postgres.

Each exposed tool is classified below, by the ways it reaches a team's rows
(an id, a name, a file reference, a listing), or by why nothing it reaches
belongs to a team. Each way is tried with team B's rows and with the
organization's home ones: the answer holds nothing of theirs, a lookup
answers as for a row that isn't there, and nothing of theirs changes. Each
listing shows team A's own row, so the key and the rows are as they should
be.

Only Postgres is needed: Prisma is connected here, files are kept in a
folder of the test's own, and the scheduler's own methods run in this
process over jobs held in memory.
"""

import json
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
import pytest_mock
from mcp.types import CallToolRequest, CallToolRequestParams
from pydantic import BaseModel

from backend.api.external.v2.mcp_server import (
    ExternalAPITokenVerifier,
    TenantedAccessToken,
    create_mcp_server,
)
from backend.api.external.v2.mcp_tenancy import TENANTED_ARGS, NotInTenant
from backend.copilot.tools import TOOL_REGISTRY
from backend.data.db import prisma
from backend.data.org_migration import create_personal_org
from backend.data.workspace import get_or_create_workspace
from backend.util.workspace import WorkspaceManager
from backend.util.workspace_storage import LocalWorkspaceStorage

from .key_scope_test_support import (
    InProcessScheduler,
    Rows,
    clean_up,
    make_key,
    make_rows,
    secret,
)

# Team A, which the key is pinned to, team B, and the organization's home.
A, B, HOME = "alpha", "bravo", "home"


class Place(BaseModel):
    """One place's rows, and its workspace file, as a tool names them."""

    place: str
    rows: Rows
    file: str
    path: str

    @property
    def name(self) -> str:
        return f"Workflow {self.place}"

    @property
    def ref(self) -> str:
        return f"workspace://{self.path}"

    def markers(self) -> set[str]:
        """What of this place's an answer to another place's key may not hold."""
        r = self.rows
        ids = {r.graph, r.entry, r.run, r.preset, r.folder, r.schedule, self.file}
        names = {self.name, f"Folder {self.place}", f"Preset {self.place}"}
        return ids | names | {self.path, secret(self.place)}


class Way(BaseModel):
    """One way a tool reaches a row: its arguments naming the other place's
    row (*o*), with team A's (*a*) where the call needs a second id, and the
    words its refusal answers with; "" where the answer may be any that
    holds nothing of the other place's, as a search by name may find A's."""

    args: Callable[[Place, Place], dict[str, Any]]
    says: str = "not found"


class Listing(BaseModel):
    """A tool's listing of a team's rows, asked for with team A's ids where it
    takes one, and team A's row it shows."""

    args: Callable[[Place], dict[str, Any]]
    shows: Callable[[Place], str]


_NO_GRAPH = "No workflow with graph_id"
_UNREAD = "Could not read referenced workflow file"

# Keyed "tool.argument", with what tells two ways through one argument apart.
WAYS: dict[str, Way] = {
    # Checked by the server before the tool runs (mcp_tenancy.TENANTED_ARGS).
    "create_agent.library_agent_ids": Way(
        args=lambda a, o: {"library_agent_ids": [o.rows.entry]}
    ),
    "create_agent.folder_id": Way(args=lambda a, o: {"folder_id": o.rows.folder}),
    "customize_agent.library_agent_ids": Way(
        args=lambda a, o: {"library_agent_ids": [o.rows.entry]}
    ),
    "customize_agent.folder_id": Way(args=lambda a, o: {"folder_id": o.rows.folder}),
    "edit_agent.agent_id": Way(args=lambda a, o: {"agent_id": o.rows.graph}),
    "edit_agent.agent_id by entry": Way(args=lambda a, o: {"agent_id": o.rows.entry}),
    "edit_agent.library_agent_ids": Way(
        args=lambda a, o: {
            "agent_id": a.rows.graph,
            "library_agent_ids": [o.rows.entry],
        }
    ),
    "find_library_agent.agent_id": Way(args=lambda a, o: {"agent_id": o.rows.entry}),
    "run_agent.library_agent_id": Way(
        args=lambda a, o: {"library_agent_id": o.rows.entry}
    ),
    "view_agent_output.library_agent_id": Way(
        args=lambda a, o: {"library_agent_id": o.rows.entry}
    ),
    "view_agent_output.execution_id": Way(
        args=lambda a, o: {"execution_id": o.rows.run}
    ),
    "list_schedules.library_agent_id": Way(
        args=lambda a, o: {"library_agent_id": o.rows.entry}
    ),
    "create_folder.parent_id": Way(
        args=lambda a, o: {"name": "New", "parent_id": o.rows.folder}
    ),
    "list_folders.parent_id": Way(args=lambda a, o: {"parent_id": o.rows.folder}),
    "update_folder.folder_id": Way(
        args=lambda a, o: {"folder_id": o.rows.folder, "name": "Renamed"}
    ),
    "delete_folder.folder_id": Way(args=lambda a, o: {"folder_id": o.rows.folder}),
    "move_folder.folder_id": Way(args=lambda a, o: {"folder_id": o.rows.folder}),
    "move_folder.target_parent_id": Way(
        args=lambda a, o: {
            "folder_id": a.rows.folder,
            "target_parent_id": o.rows.folder,
        }
    ),
    "move_agents_to_folder.agent_ids": Way(
        args=lambda a, o: {"agent_ids": [o.rows.entry], "folder_id": a.rows.folder}
    ),
    "move_agents_to_folder.folder_id": Way(
        args=lambda a, o: {"agent_ids": [a.rows.entry], "folder_id": o.rows.folder}
    ),
    "list_presets.library_agent_id": Way(
        args=lambda a, o: {"library_agent_id": o.rows.entry}
    ),
    "list_presets.graph_id": Way(args=lambda a, o: {"graph_id": o.rows.graph}),
    "update_preset.preset_id": Way(
        args=lambda a, o: {"preset_id": o.rows.preset, "name": "Renamed"}
    ),
    "delete_preset.preset_id": Way(args=lambda a, o: {"preset_id": o.rows.preset}),
    "list_agent_triggers.library_agent_id": Way(
        args=lambda a, o: {"library_agent_id": o.rows.entry}
    ),
    "setup_agent_webhook_trigger.library_agent_id": Way(
        args=lambda a, o: {"name": "Hook", "library_agent_id": o.rows.entry}
    ),
    "setup_agent_webhook_trigger.graph_id": Way(
        args=lambda a, o: {"name": "Hook", "graph_id": o.rows.graph}
    ),
    # Looked up by the tool, in the organization and team the call acts in.
    "list_schedules.graph_id": Way(
        args=lambda a, o: {"graph_id": o.rows.graph}, says=_NO_GRAPH
    ),
    "delete_schedule.schedule_id": Way(
        args=lambda a, o: {"schedule_id": o.rows.schedule}
    ),
    "pause_schedule.schedule_id": Way(
        args=lambda a, o: {"schedule_id": o.rows.schedule}
    ),
    "resume_schedule.schedule_id": Way(
        args=lambda a, o: {"schedule_id": o.rows.schedule}
    ),
    "read_workspace_file.file_id": Way(args=lambda a, o: {"file_id": o.file}),
    "read_workspace_file.path": Way(args=lambda a, o: {"path": o.path}),
    "delete_workspace_file.file_id": Way(args=lambda a, o: {"file_id": o.file}),
    "delete_workspace_file.path": Way(args=lambda a, o: {"path": o.path}),
    "write_workspace_file.path": Way(
        args=lambda a, o: {
            "filename": Path(o.path).name,
            "path": o.path,
            "content": "replaced",
            "overwrite": True,
        },
        says="",
    ),
    "validate_agent_graph.agent_json_ref": Way(
        args=lambda a, o: {"agent_json_ref": o.ref}, says=_UNREAD
    ),
    "create_agent.agent_json_ref": Way(
        args=lambda a, o: {"agent_json_ref": o.ref, "library_check_ack": True},
        says=_UNREAD,
    ),
    "customize_agent.agent_json_ref": Way(
        args=lambda a, o: {"agent_json_ref": o.ref}, says=_UNREAD
    ),
    "edit_agent.agent_json_ref": Way(
        args=lambda a, o: {"agent_id": a.rows.graph, "agent_json_ref": o.ref},
        says=_UNREAD,
    ),
    "find_library_agent.query by name": Way(
        args=lambda a, o: {"query": o.name}, says=""
    ),
    "find_library_agent.query by id": Way(
        args=lambda a, o: {"query": o.rows.entry}, says=""
    ),
    "view_agent_output.agent_name": Way(
        args=lambda a, o: {"agent_name": o.name}, says=""
    ),
}

# Keyed by tool, with what tells two listings of one tool apart.
LISTINGS: dict[str, Listing] = {
    "find_library_agent": Listing(args=lambda a: {"query": ""}, shows=lambda a: a.name),
    "list_folders": Listing(args=lambda a: {}, shows=lambda a: a.rows.folder),
    "list_presets": Listing(args=lambda a: {}, shows=lambda a: a.rows.preset),
    "list_presets by workflow": Listing(
        args=lambda a: {"graph_id": a.rows.graph}, shows=lambda a: a.rows.preset
    ),
    "list_presets by entry": Listing(
        args=lambda a: {"library_agent_id": a.rows.entry},
        shows=lambda a: a.rows.preset,
    ),
    "list_schedules": Listing(args=lambda a: {}, shows=lambda a: a.rows.schedule),
    "list_schedules by workflow": Listing(
        args=lambda a: {"graph_id": a.rows.graph}, shows=lambda a: a.rows.schedule
    ),
    "list_schedules by entry": Listing(
        args=lambda a: {"library_agent_id": a.rows.entry},
        shows=lambda a: a.rows.schedule,
    ),
    "list_workspace_files": Listing(args=lambda a: {}, shows=lambda a: a.file),
}

NOT_TEAM_OWNED: dict[str, str] = {
    "find_agent": "searches the public marketplace",
    "get_agent_building_guide": "answers with the same guide in every team",
    "get_doc_page": "reads the public documentation",
    "search_docs": "searches the public documentation",
    "get_platform_info": "answers about the organization's plan, which its teams share",
}


def _tool(key: str) -> str:
    return key.split(" ")[0].split(".")[0]


def test_every_tool_over_mcp_is_classified():
    """A new tool, or one newly exposed, says how it reaches a team's rows."""
    exposed = {
        name for name, tool in TOOL_REGISTRY.items() if tool.allow_external_use[0]
    }
    reaching = {_tool(key) for key in [*WAYS, *LISTINGS]}

    assert not reaching & set(NOT_TEAM_OWNED)
    assert reaching | set(NOT_TEAM_OWNED) == exposed


def test_every_id_the_server_checks_is_tried():
    """Each argument the server checks before a tool runs (`TENANTED_ARGS`)."""
    checked = {f"{tool}.{arg}" for tool, args in TENANTED_ARGS.items() for arg in args}

    assert checked <= {way.split(" ")[0] for way in WAYS}


class World(BaseModel):
    org: str
    teams: dict[str, str | None]
    token: TenantedAccessToken
    places: dict[str, Place]


@pytest.fixture
def files_kept_here(mocker: pytest_mock.MockFixture, tmp_path: Path) -> None:
    mocker.patch(
        "backend.util.workspace.get_workspace_storage",
        return_value=LocalWorkspaceStorage(str(tmp_path)),
    )
    mocker.patch("backend.util.workspace.scan_content_safe", AsyncMock())
    mocker.patch(
        "backend.util.workspace.get_workspace_storage_limit_bytes",
        AsyncMock(return_value=0),
    )
    mocker.patch("backend.api.features.library.db.add_generated_agent_image")
    mocker.patch("backend.api.features.library.db.schedule_library_agent_embedding")


@pytest_asyncio.fixture(loop_scope="session")
async def world(files_kept_here: None) -> AsyncIterator[World]:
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


@pytest.fixture
def scheduler(world: World, mocker: pytest_mock.MockFixture) -> InProcessScheduler:
    """A weekly schedule in each place; the call is the key's."""
    in_process = InProcessScheduler(place.rows for place in world.places.values())
    mocker.patch(
        "backend.copilot.tools.manage_schedules.get_scheduler_client",
        return_value=in_process,
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token", return_value=world.token
    )
    return in_process


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("way", list(WAYS))
async def test_a_pinned_key_reaches_nothing_outside_its_team(
    world: World, scheduler: InProcessScheduler, way: str
):
    """Neither another team's row nor the organization's home one."""
    for other in (B, HOME):
        args = WAYS[way].args(world.places[A], world.places[other])
        before = await _outside_team_a(world, scheduler)

        reply = await _call(_tool(way), args)

        text = _text(reply)
        assert not _leaked(world, text, args), text
        if refusal := _server_refusal(way, args):
            assert reply.isError, text
            assert json.loads(text) == refusal, text
        elif WAYS[way].says:
            assert reply.isError, text
            assert WAYS[way].says in text, text
        assert await _outside_team_a(world, scheduler) == before, text


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("listing", list(LISTINGS))
async def test_a_pinned_key_lists_its_own_teams_rows_alone(
    world: World, scheduler: InProcessScheduler, listing: str
):
    """Its team's rows, the team's own workflows and entries named included:
    a company's are the team's, not the user's."""
    args = LISTINGS[listing].args(world.places[A])

    reply = await _call(_tool(listing), args)

    text = _text(reply)
    assert not reply.isError, text
    assert LISTINGS[listing].shows(world.places[A]) in text, text
    assert not _leaked(world, text, args), text


async def _call(tool: str, args: dict[str, Any]) -> Any:
    server = create_mcp_server()
    result = await server._mcp_server.request_handlers[CallToolRequest](
        CallToolRequest(
            method="tools/call",
            params=CallToolRequestParams(name=tool, arguments=args),
        )
    )
    return result.root


def _server_refusal(way: str, args: dict[str, Any]) -> dict[str, Any] | None:
    """The server's answer, before the tool runs, to an id it checks
    (`TENANTED_ARGS`): the other place's, as one that names nothing."""
    tool, argument = way.split(" ")[0].split(".")
    kind = TENANTED_ARGS.get(tool, {}).get(argument)
    if kind is None:
        return None
    value = args[argument]
    refused = NotInTenant(kind, value[0] if isinstance(value, list) else value)
    return refused.reply.model_dump(exclude_none=True)


def _text(reply: Any) -> str:
    return "\n".join(block.text for block in reply.content)


def _leaked(world: World, text: str, args: dict[str, Any]) -> set[str]:
    """What of team B's or the home's the answer holds that the call didn't send."""
    sent = json.dumps(args)
    return {
        marker
        for place in (B, HOME)
        for marker in world.places[place].markers()
        if marker in text and marker not in sent
    }


async def _outside_team_a(world: World, scheduler: InProcessScheduler) -> list[Any]:
    """Every row of the organization's outside team A, as stored, and every
    schedule and its state: what no call of the key may change."""
    where: Any = {
        "organizationId": world.org,
        "OR": [{"teamId": None}, {"teamId": world.teams[B]}],
    }
    tables = (
        prisma.agentgraph,
        prisma.libraryagent,
        prisma.libraryfolder,
        prisma.agentpreset,
        prisma.agentgraphexecution,
        prisma.userworkspacefile,
    )
    rows = [
        sorted(
            (row.model_dump() for row in await table.find_many(where=where)),
            key=lambda row: json.dumps(row, sort_keys=True, default=str),
        )
        for table in tables
    ]
    return [*rows, sorted(scheduler.jobs), list(scheduler.toggled)]


async def _build_world(users: list[str], orgs: list[str]) -> World:
    suffix = uuid.uuid4().hex[:8]
    user = f"mcp-team-scope-{suffix}"
    await prisma.user.create(data={"id": user, "email": f"{user}@example.com"})
    users.append(user)
    orgs.append((await create_personal_org(user, user, user)).id)
    org = await prisma.organization.create(
        data={"name": f"MCP team scope {suffix}", "slug": f"mcp-teams-{suffix}"}
    )
    orgs.append(org.id)
    # The organization's owner, an admin of both teams: every tool runs as
    # far as its own look at where the rows are.
    await prisma.orgmember.create(
        data={
            "orgId": org.id,
            "userId": user,
            "status": "ACTIVE",
            "isOwner": True,
            "isAdmin": True,
        }
    )
    teams: dict[str, str | None] = {HOME: None}
    for place in (A, B):
        team = await prisma.team.create(data={"name": f"Team {place}", "orgId": org.id})
        await prisma.teammember.create(
            data={
                "teamId": team.id,
                "userId": user,
                "status": "ACTIVE",
                "isAdmin": True,
            }
        )
        teams[place] = team.id
    workspace = await get_or_create_workspace(user)
    places = {}
    for place, team in teams.items():
        rows = await make_rows(user, org.id, team, place, company=True)
        file = await WorkspaceManager(
            user, workspace.id, organization_id=org.id, team_id=team, access="create"
        ).write_file(
            content=secret(place).encode(),
            filename=f"{place}.txt",
            path=f"/{place}.txt",
        )
        places[place] = Place(place=place, rows=rows, file=file.id, path=file.path)
    token = await ExternalAPITokenVerifier().verify_token(
        await make_key(user, org.id, teams[A])
    )
    assert isinstance(token, TenantedAccessToken)
    assert token.team_id_restriction == teams[A]
    return World(org=org.id, teams=teams, token=token, places=places)
