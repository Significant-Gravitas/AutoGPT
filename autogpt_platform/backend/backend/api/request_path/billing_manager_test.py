"""A billing manager is a member who also manages billing, end to end through
the real app and database. Someone invited as one opens the organization's
default team and joins an open team as any member does. Nothing else widens:
a private team they aren't in, and the organization to someone outside it,
stay closed.

That they keep everything a member has, route by route, is swept in
``billing_manager_parity_test.py``."""

from datetime import datetime, timedelta, timezone

import httpx
import pytest
from prisma.enums import OwnerType, TeamJoinPolicy
from pydantic import BaseModel

from backend.api.features.library._add_to_library import library_scope_key
from backend.api.request_path.conftest import Account, Accounts
from backend.data import graph as graph_db
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


class TeamWorkflow(BaseModel):
    graph_id: str
    library_agent_id: str


@pytest.fixture
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


async def test_someone_invited_as_billing_manager_opens_general_and_joins_an_open_team(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    owner = await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    open_team = await accounts.team(org_id, owner)
    private_team = await _private_team(org_id, owner)
    in_general = await _team_workflow(owner, org_id, general)
    in_open_team = await _team_workflow(owner, org_id, open_team)
    newcomer = await accounts.personal()
    await accounts.prove_email(newcomer)
    invitation = await prisma.orginvitation.create(
        data={
            "orgId": org_id,
            "email": f"{newcomer.user_id}@example.com",
            "invitedByUserId": owner.user_id,
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=1),
            "isBillingManager": True,
        }
    )

    accepted = await api.post(
        f"/api/invitations/{invitation.token}/accept", headers=newcomer.signed_in()
    )

    assert accepted.status_code == 200, accepted.text
    in_their_default_team = newcomer.headers(org_id, general)
    assert await _listed(api, in_their_default_team) == {in_general.library_agent_id}
    chats = await api.get("/api/chat/sessions", headers=in_their_default_team)
    assert chats.status_code == 200, chats.text
    credits = await api.get("/api/credits", headers=in_their_default_team)
    assert credits.status_code == 200, credits.text

    teams = await api.get(
        f"/api/orgs/{org_id}/workspaces",
        params={"detail": "full"},
        headers=in_their_default_team,
    )
    assert teams.status_code == 200, teams.text
    counts = {team["id"]: team["workflow_count"] for team in teams.json()}
    # An open team's workflows they may look at, as any member may; a private
    # team they aren't in isn't even listed.
    assert counts.get(open_team) == 1
    assert private_team not in counts

    joined = await api.post(
        f"/api/orgs/{org_id}/workspaces/{open_team}/join",
        headers=in_their_default_team,
    )
    assert joined.status_code == 200, joined.text
    assert joined.json()["is_member"] is True
    in_open_team_headers = newcomer.headers(org_id, open_team)
    assert await _listed(api, in_open_team_headers) == {in_open_team.library_agent_id}

    # Nothing beyond a member's: a private team stays shut to them.
    closed = await api.get(
        "/api/library/agents", headers=newcomer.headers(org_id, private_team)
    )
    not_joined = await api.post(
        f"/api/orgs/{org_id}/workspaces/{private_team}/join",
        headers=in_their_default_team,
    )
    assert closed.status_code == 403, closed.text
    assert not_joined.status_code == 400, not_joined.text


async def test_someone_outside_the_organization_is_still_refused(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    owner, _, org_id, general, squad = await _company_with_squad(accounts)
    await _team_workflow(owner, org_id, squad)
    outsider = await accounts.personal()

    for team in (general, squad):
        refused = await api.get(
            "/api/library/agents", headers=outsider.headers(org_id, team)
        )
        assert refused.status_code == 403, refused.text


async def _company_with_squad(
    accounts: Accounts,
) -> tuple[Account, Account, str, str, str]:
    """An owner, a plain member, the company, its General, and Squad, an
    open team both are in."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(member, org_id, general)
    squad = await accounts.team(org_id, member)
    await prisma.teammember.create(
        data={"teamId": squad, "userId": owner.user_id, "status": "ACTIVE"}
    )
    return owner, member, org_id, general, squad


async def _team_workflow(maker: Account, org_id: str, team_id: str) -> TeamWorkflow:
    """A workflow *team_id* owns, with its library entry there, as saving one
    in a team makes."""
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name="Team brief", description=""), maker.user_id
        ),
        maker.user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    entry = await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": True,
            "organizationId": org_id,
            "teamId": team_id,
            "scopeKey": library_scope_key(org_id, team_id),
        }
    )
    return TeamWorkflow(graph_id=graph.id, library_agent_id=entry.id)


async def _private_team(org_id: str, member: Account) -> str:
    team = await prisma.team.create(
        data={
            "name": "Private",
            "orgId": org_id,
            "joinPolicy": TeamJoinPolicy.PRIVATE,
        }
    )
    await prisma.teammember.create(
        data={"teamId": team.id, "userId": member.user_id, "status": "ACTIVE"}
    )
    return team.id


async def _listed(api: httpx.AsyncClient, headers: dict[str, str]) -> set[str]:
    """The library entries the Workflows page lists with these headers."""
    response = await api.get("/api/library/agents", headers=headers)
    assert response.status_code == 200, response.text
    return {agent["id"] for agent in response.json()["agents"]}
