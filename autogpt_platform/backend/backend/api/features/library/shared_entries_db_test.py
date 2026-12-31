"""The library entry a team keeps for its workflow, and giving a person's
workflow to their team, against the real schema."""

import re
import uuid

import prisma.models
import pytest
from autogpt_libs.auth.models import RequestContext
from prisma.enums import OwnerType, TeamJoinPolicy

from backend.api.features.graphs import routes as graphs_routes
from backend.api.features.library import db as library_db
from backend.api.features.library._get_many import get_library_agents_by_ids
from backend.api.features.library.exceptions import FolderValidationError
from backend.api.features.library.model import parse_settings
from backend.api.features.orgs import db as orgs_db
from backend.api.model import CreateGraph
from backend.blocks.agent import AgentExecutorBlock
from backend.data import graph as graph_db
from backend.data import ownership
from backend.data.graph import GraphSettings
from backend.data.organization_settings import with_company_workflow_managers
from backend.data.user import get_or_create_user
from backend.usecases.sample import create_test_graph
from backend.util.exceptions import NotAuthorizedError, NotFoundError
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer


@pytest.mark.asyncio(loop_scope="session")
async def test_a_teams_entry_is_its_members_to_use_by_their_role(
    server: SpinTestServer,
):
    owner, maker, teammate, team_admin, colleague = [await _user() for _ in range(5)]
    org = await orgs_db.create_org("Entry org", f"entry-{_hex()}", owner)
    for user_id in (maker, teammate, team_admin, colleague):
        await orgs_db.add_org_member(org.id, user_id)
    # Private: on an open team, anyone in the org may look at its workflows.
    team = await _team(org.id, maker, teammate, team_admin, private=True)
    await prisma.models.TeamMember.prisma().update_many(
        where={"teamId": team, "userId": team_admin}, data={"isAdmin": True}
    )
    graph = await graphs_routes.create_new_graph(
        CreateGraph(graph=create_test_graph()), maker, _ctx(maker, org.id, team)
    )
    entry = await prisma.models.LibraryAgent.prisma().find_first_or_raise(
        where={"agentGraphId": graph.id}
    )

    opened = await library_db.get_library_agent(entry.id, teammate)
    assert opened.graph_id == graph.id
    # Someone in the org but not in the team doesn't see it at all.
    with pytest.raises(NotFoundError):
        await library_db.get_library_agent(entry.id, colleague)

    await library_db.update_library_agent(
        entry.id,
        teammate,
        is_favorite=True,
        settings=GraphSettings(human_in_the_loop_safe_mode=False),
    )
    changed = await prisma.models.LibraryAgent.prisma().find_unique_or_raise(
        where={"id": entry.id}
    )
    assert (changed.isFavorite, changed.userId, changed.ownerType) == (
        True,
        None,
        OwnerType.TEAM,
    )
    with pytest.raises(NotFoundError):
        await library_db.update_library_agent(entry.id, colleague, is_favorite=False)

    folder = await library_db.create_folder(
        teammate, f"Mine {_hex()}", organization_id=org.id, team_id=team
    )
    with pytest.raises(FolderValidationError):
        await library_db.update_library_agent(entry.id, teammate, folder_id=folder.id)

    # Someone outside the team can't put the team's workflow back in the
    # library either.
    stored = await graph_db.get_graph(
        graph.id, graph.version, user_id=maker, organization_id=org.id
    )
    assert stored is not None
    with pytest.raises(NotAuthorizedError, match=re.escape(ownership.NOT_IN_THE_TEAM)):
        await library_db.create_library_agent(
            stored, colleague, organization_id=org.id, team_id=team
        )

    # Taking it out of the library takes it out of everyone's: team admins only,
    # and each reader is told whether they may, listed or opened.
    for reader, may in ((teammate, False), (maker, False), (team_admin, True)):
        assert (await library_db.get_library_agent(entry.id, reader)).can_delete is may
        listed = await library_db.list_library_agents(
            reader, organization_id=org.id, team_id_restriction=team
        )
        assert [(agent.id, agent.can_delete) for agent in listed.agents] == [
            (entry.id, may)
        ]
    with pytest.raises(NotAuthorizedError, match=re.escape(ownership.ROLE_REFUSES)):
        await library_db.delete_library_agent(entry.id, teammate)
    await library_db.delete_library_agent(entry.id, team_admin)
    removed = await prisma.models.LibraryAgent.prisma().find_unique_or_raise(
        where={"id": entry.id}
    )
    assert removed.isDeleted


@pytest.mark.asyncio(loop_scope="session")
async def test_giving_a_workflow_to_its_team_takes_what_it_runs_and_its_entry(
    server: SpinTestServer,
):
    owner, maker, teammate = await _user(), await _user(), await _user()
    org = await orgs_db.create_org("Give org", f"give-{_hex()}", owner)
    for user_id in (maker, teammate):
        await orgs_db.add_org_member(org.id, user_id)
    team = await _team(org.id, maker, teammate)
    # Saved before workflows had owners other than people.
    sub = await _persons_graph(maker, org.id, team, "Sub-workflow")
    parent = await _persons_graph(maker, org.id, team, "Workflow", runs=sub)
    elsewhere = await _persons_graph(maker, org.id, None, "Not in the team")
    folder = await library_db.create_folder(
        maker, f"Folder {_hex()}", organization_id=org.id, team_id=team
    )
    entry = await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": maker,
            "agentGraphId": parent.id,
            "agentGraphVersion": parent.version,
            "isCreatedByUser": True,
            "organizationId": org.id,
            "teamId": team,
            "folderId": folder.id,
            "settings": SafeJson(
                {
                    "human_in_the_loop_safe_mode": False,
                    "builder_chat_session_id": "the-makers-builder-chat",
                }
            ),
        }
    )

    # Still the maker's own, but a team's admins alone delete anything in it.
    assert (await library_db.get_library_agent(entry.id, maker)).can_delete is False
    [listed] = (
        await library_db.list_library_agents(
            maker, organization_id=org.id, team_id_restriction=team
        )
    ).agents
    [read] = await get_library_agents_by_ids([entry.id], maker)
    assert (listed.id, listed.can_delete) == (entry.id, False)
    assert (read.id, read.can_delete) == (entry.id, False)
    with pytest.raises(NotAuthorizedError):
        await library_db.delete_library_agent(entry.id, maker)
    await prisma.models.TeamMember.prisma().update_many(
        where={"teamId": team, "userId": maker}, data={"isAdmin": True}
    )
    assert (await library_db.get_library_agent(entry.id, maker)).can_delete is True
    await prisma.models.TeamMember.prisma().update_many(
        where={"teamId": team, "userId": maker}, data={"isAdmin": False}
    )
    with pytest.raises(NotFoundError):
        await graph_db.give_graph_to_team(
            parent.id, user_id=teammate, organization_id=org.id
        )
    # Out of the team, the maker can't give it to the team.
    await prisma.models.TeamMember.prisma().update_many(
        where={"teamId": team, "userId": maker}, data={"status": "REMOVED"}
    )
    with pytest.raises(NotAuthorizedError):
        await graph_db.give_graph_to_team(
            parent.id, user_id=maker, organization_id=org.id
        )
    await prisma.models.TeamMember.prisma().update_many(
        where={"teamId": team, "userId": maker}, data={"status": "ACTIVE"}
    )
    owner_type = await graph_db.give_graph_to_team(
        parent.id, user_id=maker, organization_id=org.id
    )

    assert owner_type == OwnerType.TEAM
    for graph in (parent, sub):
        moved = await prisma.models.AgentGraph.prisma().find_unique_or_raise(
            where={"graphVersionId": {"id": graph.id, "version": graph.version}}
        )
        assert (moved.userId, moved.ownerType, moved.createdByUserId) == (
            None,
            OwnerType.TEAM,
            maker,
        )
    untouched = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": elsewhere.id}
    )
    assert (untouched.userId, untouched.ownerType) == (maker, OwnerType.USER)
    given = await prisma.models.LibraryAgent.prisma().find_unique_or_raise(
        where={"id": entry.id}
    )
    assert (given.userId, given.ownerType, given.folderId) == (
        None,
        OwnerType.TEAM,
        None,
    )
    # The team's entry keeps the workflow's settings, not the maker's chat.
    assert parse_settings(given.settings) == GraphSettings(
        human_in_the_loop_safe_mode=False
    )
    audit = await prisma.models.AuditLog.prisma().find_first_or_raise(
        where={"entityId": parent.id, "action": "GRAPH_GIVEN_TO_TEAM"}
    )
    assert (audit.actorUserId, audit.organizationId, audit.teamId) == (
        maker,
        org.id,
        team,
    )
    # Theirs now: the teammate saves its next version.
    assert not await graph_db.is_others_graph(parent.id, teammate)
    # Giving it again changes nothing.
    again = await graph_db.give_graph_to_team(
        parent.id, user_id=teammate, organization_id=org.id
    )
    assert again == OwnerType.TEAM


@pytest.mark.asyncio(loop_scope="session")
async def test_a_workflow_in_a_personal_organization_stays_its_persons(
    server: SpinTestServer,
):
    user_id = await _user()
    personal_org, personal_team = await orgs_db.get_user_default_team(user_id)
    assert personal_org and personal_team
    graph = await _persons_graph(user_id, personal_org, personal_team, "Mine")

    with pytest.raises(NotAuthorizedError):
        await graph_db.give_graph_to_team(
            graph.id, user_id=user_id, organization_id=personal_org
        )
    kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": graph.id}
    )
    assert (kept.userId, kept.ownerType) == (user_id, OwnerType.USER)
    entry = await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": True,
            "organizationId": personal_org,
            "teamId": personal_team,
        }
    )
    assert (await library_db.get_library_agent(entry.id, user_id)).can_delete is True
    await library_db.delete_library_agent(entry.id, user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_organizations_own_entry_is_its_admins_to_delete(
    server: SpinTestServer,
):
    owner, admin, maker = await _user(), await _user(), await _user()
    org = await orgs_db.create_org("Home org", f"home-{_hex()}", owner)
    for user_id in (admin, maker):
        await orgs_db.add_org_member(org.id, user_id)
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": admin}, data={"isAdmin": True}
    )
    await prisma.models.Organization.prisma().update(
        where={"id": org.id},
        data={"settings": SafeJson(with_company_workflow_managers({}, "MEMBERS"))},
    )
    graph = await graphs_routes.create_new_graph(
        CreateGraph(graph=create_test_graph()), maker, _ctx(maker, org.id, None)
    )
    entry = await prisma.models.LibraryAgent.prisma().find_first_or_raise(
        where={"agentGraphId": graph.id}
    )
    assert (entry.ownerType, entry.teamId) == (OwnerType.ORG, None)

    for reader, may in ((owner, True), (admin, True), (maker, False)):
        assert (await library_db.get_library_agent(entry.id, reader)).can_delete is may
    with pytest.raises(NotAuthorizedError, match=re.escape(ownership.ROLE_REFUSES)):
        await library_db.delete_library_agent(entry.id, maker)
    await library_db.delete_library_agent(entry.id, admin)


async def _persons_graph(
    user_id: str,
    organization_id: str,
    team_id: str | None,
    name: str,
    *,
    runs: prisma.models.AgentGraph | None = None,
) -> prisma.models.AgentGraph:
    graph = await prisma.models.AgentGraph.prisma().create(
        data={
            "userId": user_id,
            "name": name,
            "organizationId": organization_id,
            **({"teamId": team_id} if team_id else {}),
        }
    )
    if runs is not None:
        await prisma.models.AgentNode.prisma().create(
            data={
                "agentGraphId": graph.id,
                "agentGraphVersion": graph.version,
                "agentBlockId": AgentExecutorBlock().id,
                "constantInput": prisma.Json(
                    {"graph_id": runs.id, "graph_version": runs.version}
                ),
            }
        )
    return graph


def _ctx(user_id: str, organization_id: str, team_id: str | None) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id=organization_id,
        team_id=team_id,
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


async def _user() -> str:
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"entry-{_hex()}@example.com"}
    )
    return user.id


async def _team(organization_id: str, *member_ids: str, private: bool = False) -> str:
    team = await prisma.models.Team.prisma().create(
        data={
            "name": f"Entry team {_hex()}",
            "orgId": organization_id,
            "joinPolicy": (TeamJoinPolicy.PRIVATE if private else TeamJoinPolicy.OPEN),
        }
    )
    for member_id in member_ids:
        await prisma.models.TeamMember.prisma().create(
            data={"teamId": team.id, "userId": member_id}
        )
    return team.id


def _hex() -> str:
    return uuid.uuid4().hex[:12]
