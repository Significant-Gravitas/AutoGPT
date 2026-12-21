"""A team's workflow, end to end, against the real schema and services.

Alice saves a workflow in her team. Bob, in the same team, saves a second
version and makes it the active one. Alice is removed from the organization,
then her account is erased. The workflow, both its versions and the team's
library entry stay, and Bob runs the version he saved.
"""

import uuid

import prisma.errors
import prisma.models
import pytest
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException
from prisma.enums import OwnerType

from backend.api.features.graphs import routes as graphs_routes
from backend.api.features.library.model import parse_settings
from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import member_removal
from backend.api.model import CreateGraph
from backend.blocks.text import FillTextTemplateBlock
from backend.copilot.model import get_or_create_builder_session
from backend.data import graph as graph_db
from backend.data.account_erasure.database import delete_rows
from backend.data.account_erasure.marketplace import delete_marketplace
from backend.data.account_erasure.other_members import clear_other_members
from backend.data.account_erasure.preflight import load_subject
from backend.data.account_erasure.shared_agents import (
    plan_transfer,
    transfer_shared_agents,
)
from backend.data.graph import validate_graph_execution_permissions
from backend.data.user import get_or_create_user
from backend.usecases.sample import create_test_graph
from backend.util.exceptions import GraphNotAccessibleError, NotFoundError
from backend.util.test import SpinTestServer, wait_execution


@pytest.mark.asyncio(loop_scope="session")
async def test_a_teams_workflow_outlives_whoever_made_it(server: SpinTestServer):
    owner, alice, bob = await _user(), await _user(), await _user()
    org = await orgs_db.create_org("Team workflow org", f"team-wf-{_hex()}", owner)
    for user_id in (alice, bob):
        await orgs_db.add_org_member(org.id, user_id)
    team = await _team(org.id, alice, bob)
    await prisma.models.OrgBalance.prisma().upsert(
        where={"orgId": org.id},
        data={
            "create": {"orgId": org.id, "balance": 10_000},
            "update": {"balance": 10_000},
        },
    )

    created = await graphs_routes.create_new_graph(
        CreateGraph(graph=create_test_graph()), alice, _ctx(alice, org.id, team)
    )
    assert await _owners(created.id) == [(1, None, OwnerType.TEAM, alice)]
    entry = await prisma.models.LibraryAgent.prisma().find_first_or_raise(
        where={"agentGraphId": created.id, "isDeleted": False}
    )
    assert (entry.userId, entry.ownerType, entry.teamId) == (
        None,
        OwnerType.TEAM,
        team,
    )

    # Bob saves a version of the team's workflow, not a copy of his own.
    edited = create_test_graph()
    edited.id = created.id
    template = next(
        node for node in edited.nodes if node.block_id == FillTextTemplateBlock().id
    )
    template.input_default["format"] = "{{a}} and {{b}}{{c}}"
    edited.is_active = True
    saved = await graphs_routes.update_graph(
        created.id,
        edited,
        bob,
        _ctx(bob, org.id, team),
        target_team_id=team,
        team_id=None,
    )
    assert (saved.graph.id, saved.graph.version) == (created.id, 2)
    assert await _owners(created.id) == [
        (1, None, OwnerType.TEAM, alice),
        (2, None, OwnerType.TEAM, bob),
    ]

    await member_removal.remove_org_member(org.id, alice, requesting_user_id=owner)
    await _erase(alice)

    assert await prisma.models.User.prisma().find_unique(where={"id": alice}) is None
    assert await _owners(created.id) == [
        (1, None, OwnerType.TEAM, None),
        (2, None, OwnerType.TEAM, bob),
    ]
    active = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": created.id, "isActive": True}
    )
    assert active.version == 2
    kept = await prisma.models.LibraryAgent.prisma().find_unique_or_raise(
        where={"id": entry.id}
    )
    assert (kept.isDeleted, kept.agentGraphVersion) == (False, 2)

    run = await graphs_routes.execute_graph(
        user_id=bob,
        ctx=_ctx(bob, org.id, team),
        graph_id=created.id,
        inputs={"input_1": "Hello", "input_2": "World"},
        credentials_inputs={},
    )
    results = await wait_execution(bob, run.id, 30)
    assert "Hello and World!!!" in {
        output
        for result in results
        if result.block_id == FillTextTemplateBlock().id
        for output in result.output_data.get("output", [])
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_only_its_team_runs_a_teams_workflow_and_its_admins_delete_it(
    server: SpinTestServer,
):
    owner, maker, teammate, team_admin = [await _user() for _ in range(4)]
    colleague, outsider = await _user(), await _user()
    org = await orgs_db.create_org("Team delete org", f"team-del-{_hex()}", owner)
    for user_id in (maker, teammate, team_admin, colleague):
        await orgs_db.add_org_member(org.id, user_id)
    team = await _team(org.id, maker, teammate, team_admin)
    await prisma.models.TeamMember.prisma().update_many(
        where={"teamId": team, "userId": team_admin}, data={"isAdmin": True}
    )
    graph = await graphs_routes.create_new_graph(
        CreateGraph(graph=create_test_graph()), maker, _ctx(maker, org.id, team)
    )

    await validate_graph_execution_permissions(
        teammate, graph.id, graph.version, organization_id=org.id
    )
    for stranger in (colleague, outsider):
        with pytest.raises(GraphNotAccessibleError):
            await validate_graph_execution_permissions(
                stranger, graph.id, graph.version, organization_id=org.id
            )

    # Someone in the org but not in the team can't change it either: their
    # save would be their own copy, and the data layer refuses them the team's.
    assert await graph_db.is_others_graph(graph.id, colleague)
    assert not await graph_db.is_others_graph(graph.id, teammate)
    version = create_test_graph()
    version.id = graph.id
    with pytest.raises(NotFoundError):
        await graph_db.create_graph(
            version, colleague, organization_id=org.id, team_id=team
        )
    with pytest.raises(NotFoundError):
        await graph_db.set_graph_active_version(
            graph.id, graph.version, colleague, organization_id=org.id, team_id=team
        )
    with pytest.raises(NotFoundError):
        await graph_db.assert_graph_within(graph.id, colleague, {org.id})
    await graph_db.assert_graph_within(graph.id, teammate, {org.id})
    # Nor start a new workflow of the team's.
    with pytest.raises(NotFoundError):
        await graph_db.create_graph(
            create_test_graph(), colleague, organization_id=org.id, team_id=team
        )
    # Teammates read it whole; whoever saved a version is who its unscoped
    # logins go to.
    stored = await graph_db.get_graph(graph.id, graph.version, user_id=teammate)
    assert stored is None
    stored = await graph_db.get_graph(
        graph.id, graph.version, user_id=teammate, organization_id=org.id
    )
    assert stored is not None
    owner = (stored.owner_type, stored.user_id, stored.organization_id, team)
    assert await graph_db.reads_as_owner(teammate, *owner)
    assert not await graph_db.reads_as_owner(colleague, *owner)
    assert await graph_db.is_graph_version_owner(graph.id, graph.version, maker)
    assert not await graph_db.is_graph_version_owner(graph.id, graph.version, teammate)

    async def delete(user_id: str) -> int:
        response = await graphs_routes.delete_graph(
            graph.id, user_id, _ctx(user_id, org.id, team), target_team_id=team
        )
        return response["version_counts"]

    # Outside the team, nothing happens and nothing shows it exists.
    assert await delete(colleague) == 0
    with pytest.raises(HTTPException) as refused:
        await delete(teammate)
    assert refused.value.status_code == 403
    preset = await prisma.models.AgentPreset.prisma().create(
        data={
            "userId": teammate,
            "name": "Teammate's preset",
            "description": "",
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": org.id,
            "teamId": team,
        }
    )
    with pytest.raises(HTTPException) as waiting:
        await delete(team_admin)
    assert waiting.value.status_code == 409
    await prisma.models.AgentPreset.prisma().delete(where={"id": preset.id})
    # Nor while someone outside its organization uses it.
    personal_org, personal_team = await orgs_db.get_user_default_team(outsider)
    assert personal_org and personal_team
    outside = await prisma.models.AgentPreset.prisma().create(
        data={
            "userId": outsider,
            "name": "Outsider's preset",
            "description": "",
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": personal_org,
            "teamId": personal_team,
        }
    )
    with pytest.raises(HTTPException) as in_use:
        await delete(team_admin)
    assert in_use.value.status_code == 409
    await prisma.models.AgentPreset.prisma().delete(where={"id": outside.id})

    assert await delete(team_admin) == 1
    assert not await prisma.models.AgentGraph.prisma().count(where={"id": graph.id})
    assert not await prisma.models.LibraryAgent.prisma().count(
        where={"agentGraphId": graph.id}
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_the_organizations_workflow_is_its_members_by_their_org_role(
    server: SpinTestServer,
):
    owner, admin, maker, billing, outsider = [await _user() for _ in range(5)]
    org = await orgs_db.create_org("Org home org", f"org-home-{_hex()}", owner)
    for user_id in (admin, maker, billing):
        await orgs_db.add_org_member(org.id, user_id)
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": admin}, data={"isAdmin": True}
    )
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": billing}, data={"isBillingManager": True}
    )
    graph = await graphs_routes.create_new_graph(
        CreateGraph(graph=create_test_graph()), maker, _ctx(maker, org.id, None)
    )
    assert await _owners(graph.id) == [(1, None, OwnerType.ORG, maker)]

    # A billing manager is a member like any other: they run it and set its
    # active version; someone outside the organization does neither.
    for user_id in (owner, billing):
        await validate_graph_execution_permissions(
            user_id, graph.id, graph.version, organization_id=org.id
        )
    await graph_db.set_graph_active_version(
        graph.id, graph.version, billing, organization_id=org.id
    )
    with pytest.raises(GraphNotAccessibleError):
        await validate_graph_execution_permissions(
            outsider, graph.id, graph.version, organization_id=org.id
        )

    async def delete(user_id: str) -> int:
        response = await graphs_routes.delete_graph(
            graph.id, user_id, _ctx(user_id, org.id, None), target_team_id=None
        )
        return response["version_counts"]

    # Its maker and a billing manager are members like any other: deleting is
    # for its admins.
    for user_id in (maker, billing):
        with pytest.raises(HTTPException) as refused:
            await delete(user_id)
        assert refused.value.status_code == 403
    assert await delete(admin) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_erasing_an_organizations_only_member_takes_its_workflows(
    server: SpinTestServer,
):
    """Alone in a team organization, someone's workflows there belong to it
    and its team, not to them: they go when the erasure deletes the org."""
    solo = await _user()
    org = await orgs_db.create_org("Solo org", f"solo-{_hex()}", solo)
    team = await _team(org.id, solo)
    teams = await graphs_routes.create_new_graph(
        CreateGraph(graph=create_test_graph()), solo, _ctx(solo, org.id, team)
    )
    orgs = await graphs_routes.create_new_graph(
        CreateGraph(graph=create_test_graph()), solo, _ctx(solo, org.id, None)
    )
    assert [owner for _, _, owner, _ in await _owners(teams.id)] == [OwnerType.TEAM]
    assert [owner for _, _, owner, _ in await _owners(orgs.id)] == [OwnerType.ORG]

    await _erase(solo)

    assert not await prisma.models.Organization.prisma().count(where={"id": org.id})
    for graph in (teams, orgs):
        assert not await prisma.models.AgentGraph.prisma().count(where={"id": graph.id})
        assert not await prisma.models.LibraryAgent.prisma().count(
            where={"agentGraphId": graph.id}
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_teammates_keep_their_own_builder_chats(server: SpinTestServer):
    """Alice and Bob take turns talking to Otto in the builder of their team's
    workflow. Each comes back to their own chat, and the team's library entry
    points at neither."""
    owner, alice, bob = await _user(), await _user(), await _user()
    org = await orgs_db.create_org("Builder chat org", f"builder-{_hex()}", owner)
    for user_id in (alice, bob):
        await orgs_db.add_org_member(org.id, user_id)
    team = await _team(org.id, alice, bob)
    created = await graphs_routes.create_new_graph(
        CreateGraph(graph=create_test_graph()), alice, _ctx(alice, org.id, team)
    )

    async def builder_chat(user_id: str) -> str:
        session = await get_or_create_builder_session(
            user_id, created.id, organization_id=org.id, team_id=team
        )
        return session.session_id

    alices, bobs = await builder_chat(alice), await builder_chat(bob)
    assert alices != bobs
    assert [await builder_chat(alice), await builder_chat(bob)] == [alices, bobs]
    entry = await prisma.models.LibraryAgent.prisma().find_first_or_raise(
        where={"agentGraphId": created.id, "isDeleted": False}
    )
    assert entry.ownerType == OwnerType.TEAM
    assert parse_settings(entry.settings).builder_chat_session_id is None


@pytest.mark.asyncio(loop_scope="session")
async def test_the_database_keeps_a_rows_owner_and_place_together(
    server: SpinTestServer,
):
    user_id = await _user()
    org = await orgs_db.create_org("Check org", f"check-{_hex()}", user_id)
    team = await _team(org.id, user_id)
    for data in (
        # A team's row with a person in it would go with that person.
        {"userId": user_id, "ownerType": OwnerType.TEAM, "teamId": team},
        # A team's row must be in a team.
        {"ownerType": OwnerType.TEAM},
        # The organization's row lives in its home.
        {"ownerType": OwnerType.ORG, "teamId": team},
        # A person's row names its person.
        {"ownerType": OwnerType.USER},
    ):
        with pytest.raises(prisma.errors.PrismaError):
            await prisma.models.AgentGraph.prisma().create(
                data={"name": "Inconsistent", "organizationId": org.id, **data}
            )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_teams_row_names_a_team_of_its_own_organization(
    server: SpinTestServer,
):
    """A row a team owns names no person, so no membership check reaches it:
    the database still refuses one whose team is another organization's, and
    takes one whose team is its own."""
    user_id = await _user()
    org = await orgs_db.create_org("Own team", f"own-{_hex()}", user_id)
    other = await orgs_db.create_org("Other team", f"other-{_hex()}", user_id)
    team = await _team(org.id, user_id)
    elsewhere = await _team(other.id, user_id)
    refusal = "resource team must belong to its organization"

    with pytest.raises(prisma.errors.PrismaError, match=refusal):
        await prisma.models.AgentGraph.prisma().create(
            data={
                "name": "Elsewhere",
                "ownerType": OwnerType.TEAM,
                "organizationId": org.id,
                "teamId": elsewhere,
            }
        )
    graph = await prisma.models.AgentGraph.prisma().create(
        data={
            "name": "At home",
            "ownerType": OwnerType.TEAM,
            "organizationId": org.id,
            "teamId": team,
        }
    )
    with pytest.raises(prisma.errors.PrismaError, match=refusal):
        await prisma.models.LibraryAgent.prisma().create(
            data={
                "ownerType": OwnerType.TEAM,
                "agentGraphId": graph.id,
                "agentGraphVersion": graph.version,
                "organizationId": org.id,
                "teamId": elsewhere,
            }
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_restricted_keys_other_team_is_a_team_of_its_organization(
    server: SpinTestServer,
):
    """An API key restricted to a team names a team twice, the same one as the
    code writes it. The database refuses a key whose other team is another
    organization's, and takes one that names its own team both times."""
    user_id = await _user()
    org = await orgs_db.create_org("Key team", f"key-{_hex()}", user_id)
    other = await orgs_db.create_org("Key elsewhere", f"keyx-{_hex()}", user_id)
    team = await _team(org.id, user_id)
    elsewhere = await _team(other.id, user_id)
    key = {
        "name": "Restricted",
        "head": "agpt",
        "tail": "1234",
        "permissions": [],
        "userId": user_id,
        "organizationId": org.id,
        "teamIdRestriction": team,
    }

    with pytest.raises(
        prisma.errors.PrismaError, match="resource team must belong to its organization"
    ):
        await prisma.models.APIKey.prisma().create(
            data={**key, "hash": _hex(), "teamId": elsewhere}
        )
    await prisma.models.APIKey.prisma().create(
        data={**key, "hash": _hex(), "teamId": team}
    )


async def _owners(
    graph_id: str,
) -> list[tuple[int, str | None, OwnerType, str | None]]:
    """(version, userId, ownerType, createdByUserId) of each version."""
    versions = await prisma.models.AgentGraph.prisma().find_many(
        where={"id": graph_id}, order={"version": "asc"}
    )
    return [
        (version.version, version.userId, version.ownerType, version.createdByUserId)
        for version in versions
    ]


async def _erase(user_id: str) -> None:
    """The erasure's steps that change rows, as account_erasure_db_test runs
    them, without the routine's outside services."""
    subject = await load_subject(user_id)
    plan = await plan_transfer(user_id)
    subject.shared_graph_ids = plan.graph_ids
    subject.kept_listing_ids = plan.listing_ids
    await clear_other_members(subject, dry_run=False)
    await transfer_shared_agents(subject, dry_run=False)
    await delete_marketplace(subject, dry_run=False)
    await delete_rows(subject, dry_run=False)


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
        {"sub": str(uuid.uuid4()), "email": f"team-wf-{_hex()}@example.com"}
    )
    return user.id


async def _team(organization_id: str, *member_ids: str) -> str:
    team = await prisma.models.Team.prisma().create(
        data={"name": f"Team workflow team {_hex()}", "orgId": organization_id}
    )
    for member_id in member_ids:
        await prisma.models.TeamMember.prisma().create(
            data={"teamId": team.id, "userId": member_id}
        )
    return team.id


def _hex() -> str:
    return uuid.uuid4().hex[:12]
