"""A team made in an organization, end to end, against the real schema and
services.

The owner creates a second team through the team routes and adds a member to
it. The member picks that team and saves a workflow, as the builder's team
picker sends it, and the workflow belongs to the team. Someone else in the
organization, in its first team only, can neither list it nor open it, nor
name the second team in a request: a team's rows are visible to that team's
members, the organization's home rows to every member
(`backend/data/tenancy.py` `visibility_filter`). Every request's context comes
from the routes' own dependency, `get_request_context`, as its headers name it.
"""

import uuid

import fastapi
import prisma.models
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException
from prisma.enums import OwnerType

from backend.api.features.graphs import routes as graphs_routes
from backend.api.features.library import model as library_model
from backend.api.features.library.routes import agents as library_routes
from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import team_routes
from backend.api.features.orgs.team_model import (
    AddTeamMemberRequest,
    CreateTeamRequest,
)
from backend.api.model import CreateGraph
from backend.data.user import get_or_create_user
from backend.usecases.sample import create_test_graph
from backend.util.test import SpinTestServer


@pytest.mark.asyncio(loop_scope="session")
async def test_a_second_teams_workflow_is_its_members_and_hidden_from_the_first(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, member, colleague = [await _user() for _ in range(3)]
    org = await orgs_db.create_org("Second team org", f"second-team-{_hex()}", owner)
    for user_id in (member, colleague):
        await orgs_db.add_org_member(org.id, user_id)
    first_team = await prisma.models.Team.prisma().find_first_or_raise(
        where={"orgId": org.id, "isDefault": True}
    )
    as_owner = await _resolve(owner, org.id, None)

    second_team = await team_routes.create_team(
        org.id, CreateTeamRequest(name="Research"), as_owner
    )
    await team_routes.add_member(
        org.id, second_team.id, AddTeamMemberRequest(user_id=member), as_owner
    )
    roster = await team_routes.list_members(org.id, second_team.id, as_owner)
    assert {row.user_id for row in roster} == {owner, member}

    # The member picks the second team and saves a workflow there.
    created = await graphs_routes.create_new_graph(
        CreateGraph(graph=create_test_graph()),
        member,
        await _resolve(member, org.id, second_team.id),
    )
    stored = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": created.id}
    )
    assert (stored.organizationId, stored.teamId, stored.ownerType) == (
        org.id,
        second_team.id,
        OwnerType.TEAM,
    )
    assert (stored.userId, stored.createdByUserId) == (None, member)

    # The colleague is in the first team only.
    first_roster = await team_routes.list_members(org.id, first_team.id, as_owner)
    assert colleague in {row.user_id for row in first_roster}
    assert colleague not in {row.user_id for row in roster}
    # Naming the second team doesn't get the colleague into it: the routes'
    # dependency refuses a team they aren't in.
    with pytest.raises(HTTPException) as refused:
        await _resolve(colleague, org.id, second_team.id)
    assert refused.value.status_code == 403

    # A workflow in the organization's home is every member's to see.
    home = await graphs_routes.create_new_graph(
        CreateGraph(graph=create_test_graph()),
        member,
        await _resolve(member, org.id, None),
    )

    # Its team lists and opens it; the colleague lists and opens the home
    # workflow but neither lists nor opens the second team's.
    assert created.id in await _library_graph_ids(member, org.id)
    opened_in_team = await graphs_routes.get_graph(
        created.id,
        member,
        await _resolve(member, org.id, second_team.id),
        version=None,
        for_export=False,
    )
    assert opened_in_team.id == created.id
    colleague_lists = await _library_graph_ids(colleague, org.id)
    assert home.id in colleague_lists
    assert created.id not in colleague_lists
    opened = await graphs_routes.get_graph(
        home.id,
        colleague,
        await _resolve(colleague, org.id, None),
        version=None,
        for_export=False,
    )
    assert opened.id == home.id
    with pytest.raises(HTTPException) as hidden:
        await graphs_routes.get_graph(
            created.id,
            colleague,
            await _resolve(colleague, org.id, None),
            version=None,
            for_export=False,
        )
    assert hidden.value.status_code == 404


async def _library_graph_ids(user_id: str, organization_id: str) -> set[str]:
    """The workflows the library page lists for *user_id* in the organization,
    with no team filter, as the page asks for them."""
    listed = await library_routes.list_library_agents(
        user_id=user_id,
        ctx=await _resolve(user_id, organization_id, None),
        search_term=None,
        sort_by=library_model.LibraryAgentSort.UPDATED_AT,
        page=1,
        page_size=50,
        folder_id=None,
        include_root_only=False,
        is_hidden=None,
    )
    return {agent.graph_id for agent in listed.agents}


async def _resolve(
    user_id: str, organization_id: str, team_id: str | None
) -> RequestContext:
    """The context the routes' own dependency gives a request from *user_id*
    naming the organization, and the team if any, in its headers."""
    headers = [(b"x-org-id", organization_id.encode())]
    if team_id is not None:
        headers.append((b"x-team-id", team_id.encode()))
    request = fastapi.Request(
        {"type": "http", "method": "GET", "path": "/", "headers": headers}
    )
    return await get_request_context(request, {"sub": user_id})


async def _user() -> str:
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"second-team-{_hex()}@example.com"}
    )
    return user.id


def _hex() -> str:
    return uuid.uuid4().hex[:12]
