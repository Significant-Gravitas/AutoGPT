"""Someone looking at a team they aren't in: the organization's owner or an
admin, or, on an open team, anyone whose org role covers workflows.

They read the team's workflow as anyone outside its owners does: the shared
copy, without the secrets stored on it or the ids of who saved it and where
it lives. Its members read it whole.
"""

import uuid

import prisma.models
import pytest
from autogpt_libs.auth.models import RequestContext
from prisma.enums import GrantCapability, GrantPrincipalType

from backend.api.features.graphs import routes as graphs_routes
from backend.api.features.orgs import db as orgs_db
from backend.blocks.generic_webhook.triggers import GenericWebhookTriggerBlock
from backend.data import graph as graph_db
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

SECRET = "the-teams-trigger-secret"


@pytest.mark.asyncio(loop_scope="session")
async def test_someone_outside_a_team_reads_its_workflows_shared_copy(
    server: SpinTestServer,
):
    owner, admin, colleague, maker = [await _user() for _ in range(4)]
    org = await orgs_db.create_org("Viewed team org", f"viewed-{_hex()}", owner)
    for user_id in (admin, colleague, maker):
        await orgs_db.add_org_member(org.id, user_id)
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": admin}, data={"isAdmin": True}
    )
    team = await _team(org.id, maker)
    saved = await graph_db.create_graph(
        graph_db.make_graph_model(_workflow_with_a_secret(), maker),
        maker,
        organization_id=org.id,
        team_id=team,
    )

    whole = await graphs_routes.get_graph(saved.id, maker, _member(maker, org.id, team))
    assert (whole.created_by_user_id, whole.organization_id, whole.team_id) == (
        maker,
        org.id,
        team,
    )
    assert whole.nodes[0].input_default["secret_token"] == SECRET

    # The team is open, so the colleague may look as well.
    for viewer in (
        _viewer(owner, org.id, team, is_org_owner=True, is_org_admin=True),
        _viewer(admin, org.id, team, is_org_admin=True),
        _viewer(colleague, org.id, team),
    ):
        copy = await graphs_routes.get_graph(saved.id, viewer.user_id, viewer)
        assert (copy.created_by_user_id, copy.organization_id, copy.team_id) == (
            None,
            None,
            None,
        )
        assert "secret_token" not in copy.nodes[0].input_default


@pytest.mark.asyncio(loop_scope="session")
async def test_giving_a_teams_workflow_again_answers_with_what_the_caller_reads(
    server: SpinTestServer,
):
    """Giving a workflow its team already owns changes nothing. Someone who
    only views that team, and reads the workflow through a share with their
    own team, gets its shared copy back, as from any read."""
    owner, colleague, maker = [await _user() for _ in range(3)]
    org = await orgs_db.create_org("Given team org", f"given-{_hex()}", owner)
    for user_id in (colleague, maker):
        await orgs_db.add_org_member(org.id, user_id)
    team, their_team = await _team(org.id, maker), await _team(org.id, colleague)
    saved = await graph_db.create_graph(
        graph_db.make_graph_model(_workflow_with_a_secret(), maker),
        maker,
        organization_id=org.id,
        team_id=team,
    )
    await prisma.models.AgentGraphGrant.prisma().create(
        data={
            "agentGraphId": saved.id,
            "agentGraphVersion": saved.version,
            "followLatest": True,
            "principalType": GrantPrincipalType.TEAM,
            "principalId": their_team,
            "capability": GrantCapability.VIEW,
            "organizationId": org.id,
            "createdByUserId": owner,
        }
    )

    answer = await graphs_routes.give_graph_to_team(
        saved.id, colleague, _member(colleague, org.id, their_team)
    )

    assert (answer.created_by_user_id, answer.team_id) == (None, None)
    assert "secret_token" not in answer.nodes[0].input_default


def _workflow_with_a_secret() -> graph_db.Graph:
    return graph_db.Graph(
        name="Team trigger",
        description="Starts on the team's webhook",
        nodes=[
            graph_db.Node(
                id=str(uuid.uuid4()),
                block_id=GenericWebhookTriggerBlock().id,
                input_default={"secret_token": SECRET, "constants": {}},
            )
        ],
    )


def _member(user_id: str, organization_id: str, team_id: str) -> RequestContext:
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


def _viewer(
    user_id: str,
    organization_id: str,
    team_id: str,
    *,
    is_org_owner: bool = False,
    is_org_admin: bool = False,
) -> RequestContext:
    """The context someone gets for a team they only view."""
    return RequestContext(
        user_id=user_id,
        org_id=organization_id,
        team_id=team_id,
        is_org_owner=is_org_owner,
        is_org_admin=is_org_admin,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
        org_is_personal=False,
        team_view_only=True,
    )


async def _user() -> str:
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"team-view-{_hex()}@example.com"}
    )
    return user.id


async def _team(organization_id: str, *member_ids: str) -> str:
    team = await prisma.models.Team.prisma().create(
        data={"name": f"Viewed team {_hex()}", "orgId": organization_id}
    )
    for member_id in member_ids:
        await prisma.models.TeamMember.prisma().create(
            data={"teamId": team.id, "userId": member_id}
        )
    return team.id


def _hex() -> str:
    return uuid.uuid4().hex[:12]
