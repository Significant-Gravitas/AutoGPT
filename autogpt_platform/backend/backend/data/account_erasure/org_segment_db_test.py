"""Removing a member from an organization, against the real schema.

In an organization shared with its owner and a teammate, the member has
workflows at its home and in a team with the teammate, which the owner and
the teammate can open; one granted to another team from a team only they are
in; one nobody else can open, listed in the marketplace; and library entries,
a preset and a run of the first, a folder, a chat and a place in the owner's
chat, an expert, a workspace file and a stored credential of their own.
Removing them gives the first three to the owner and the teammate, with their
listing and the member's library entry for them, deletes everything else they
had there, and leaves what they have in their personal organization and what
the others have.
"""

import uuid

import prisma.enums
import prisma.models
import prisma.types
import pytest

from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import member_removal
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer


@pytest.mark.asyncio(loop_scope="session")
async def test_removing_a_member_hands_over_what_others_use_and_deletes_the_rest(
    server: SpinTestServer,
):
    owner, member, teammate = await _user(), await _user(), await _user()
    org = await orgs_db.create_org("Removal test org", f"removal-{_hex()}", owner)
    for user_id in (member, teammate):
        await orgs_db.add_org_member(org.id, user_id)
    shared_team = await _team(org.id, member, teammate)
    solo_team = await _team(org.id, member)
    owners_team = await _team(org.id, owner)
    org_home = await _graph(member, org.id)
    team_graph = await _graph(member, org.id, shared_team)
    granted = await _graph(member, org.id, solo_team)
    private = await _graph(member, org.id, solo_team)
    owners_graph = await _graph(owner, org.id)
    await prisma.models.AgentGraphGrant.prisma().create(
        data={
            "agentGraphId": granted.id,
            "agentGraphVersion": granted.version,
            "principalType": prisma.enums.GrantPrincipalType.TEAM,
            "principalId": owners_team,
            "organizationId": org.id,
            "createdByUserId": member,
        }
    )
    org_listing = await _listing(member, org.id, org_home)
    private_listing = await _listing(member, org.id, private)
    own_entry = await _library_entry(member, org.id, org_home, created=True)
    entry_for_owners = await _library_entry(member, org.id, owners_graph)
    theirs = await _everything_else(member, owner, org.id, org_home)
    personal_org, personal_team = await orgs_db.get_user_default_team(member)
    assert personal_org and personal_team
    personal_graph = await _graph(member, personal_org, personal_team)
    personal_chat = await prisma.models.ChatSession.prisma().create(
        data={
            "userId": member,
            "organizationId": personal_org,
            "teamId": personal_team,
        }
    )

    await member_removal.remove_org_member(org.id, member, requesting_user_id=owner)

    for graph, heir, team_id in (
        (org_home, owner, None),
        (team_graph, teammate, shared_team),
        # The owner joins the team nobody else was in, to keep it there.
        (granted, owner, solo_team),
    ):
        kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
            where={"id": graph.id}
        )
        assert (kept.userId, kept.organizationId, kept.teamId) == (
            heir,
            org.id,
            team_id,
        )
    assert await prisma.models.AgentGraphGrant.prisma().count(
        where={"agentGraphId": granted.id}
    )
    assert await prisma.models.TeamMember.prisma().count(
        where={"teamId": solo_team, "userId": owner, "status": "ACTIVE"}
    )
    entry = await prisma.models.LibraryAgent.prisma().find_unique_or_raise(
        where={"id": own_entry.id}
    )
    assert entry.userId == owner
    listing = await prisma.models.StoreListing.prisma().find_unique_or_raise(
        where={"id": org_listing.id}
    )
    assert (listing.owningUserId, listing.owningOrgId) == (owner, org.id)

    gone = {
        "workflow nobody else could open": (prisma.models.AgentGraph, private.id),
        "its listing": (prisma.models.StoreListing, private_listing.id),
        "library entry": (prisma.models.LibraryAgent, entry_for_owners.id),
        **theirs,
    }
    for what, (model, row_id) in gone.items():
        assert not await model.prisma().count(where={"id": row_id}), what
    assert not await prisma.models.ChatSessionParticipant.prisma().count(
        where={"userId": member, "Session": {"is": {"organizationId": org.id}}}
    )
    assert not await prisma.models.OrgMember.prisma().count(
        where={"orgId": org.id, "userId": member}
    )
    assert not await prisma.models.TeamMember.prisma().count(
        where={"userId": member, "Team": {"is": {"orgId": org.id}}}
    )

    for model, row_id in (
        (prisma.models.AgentGraph, personal_graph.id),
        (prisma.models.ChatSession, personal_chat.id),
        (prisma.models.AgentGraph, owners_graph.id),
    ):
        assert await model.prisma().count(where={"id": row_id})


async def _everything_else(
    member: str, owner: str, organization_id: str, graph: prisma.models.AgentGraph
) -> dict[str, tuple[type, str]]:
    """The member's other rows in the organization, by what they are, and
    their place in a chat of the owner's there. The preset and the run are
    of *graph*."""
    preset = await prisma.models.AgentPreset.prisma().create(
        data={
            "name": "Removal preset",
            "description": "",
            "userId": member,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": organization_id,
        }
    )
    run = await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "userId": member,
            "organizationId": organization_id,
            "executionStatus": prisma.enums.AgentExecutionStatus.COMPLETED,
        }
    )
    folder = await prisma.models.LibraryFolder.prisma().create(
        data={
            "userId": member,
            "name": "Removal folder",
            "organizationId": organization_id,
        }
    )
    chat = await prisma.models.ChatSession.prisma().create(
        data={"userId": member, "organizationId": organization_id}
    )
    owners_chat = await prisma.models.ChatSession.prisma().create(
        data={"userId": owner, "organizationId": organization_id}
    )
    await prisma.models.ChatSessionParticipant.prisma().create(
        data={"sessionId": owners_chat.id, "userId": member}
    )
    expert = await prisma.models.Expert.prisma().create(
        data={
            "name": "Removal expert",
            "role": "Tester",
            "identity": "Tests removals",
            "ownerUserId": member,
            "organizationId": organization_id,
        }
    )
    workspace = await prisma.models.UserWorkspace.prisma().upsert(
        where={"userId": member},
        data={"create": {"userId": member}, "update": {}},
    )
    file = await prisma.models.UserWorkspaceFile.prisma().create(
        data={
            "workspaceId": workspace.id,
            "name": "notes.txt",
            "path": f"/removal-{_hex()}/notes.txt",
            "storagePath": f"local://removal-{_hex()}/notes.txt",
            "mimeType": "text/plain",
            "sizeBytes": 5,
            "organizationId": organization_id,
        }
    )
    credential = await prisma.models.IntegrationCredential.prisma().create(
        data={
            "organizationId": organization_id,
            "ownerType": prisma.enums.CredentialOwnerType.USER,
            "ownerId": member,
            "provider": "github",
            "credentialType": "api_key",
            "displayName": "Removal key",
            "encryptedPayload": "not-a-secret",
            "createdByUserId": member,
        }
    )
    return {
        "preset": (prisma.models.AgentPreset, preset.id),
        "run": (prisma.models.AgentGraphExecution, run.id),
        "folder": (prisma.models.LibraryFolder, folder.id),
        "chat": (prisma.models.ChatSession, chat.id),
        "expert": (prisma.models.Expert, expert.id),
        "workspace file": (prisma.models.UserWorkspaceFile, file.id),
        "stored credential": (prisma.models.IntegrationCredential, credential.id),
    }


async def _user() -> str:
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"removal-{_hex()}@example.com"}
    )
    return user.id


async def _team(organization_id: str, *member_ids: str) -> str:
    team = await prisma.models.Team.prisma().create(
        data={"name": f"Removal team {_hex()}", "orgId": organization_id}
    )
    for member_id in member_ids:
        await prisma.models.TeamMember.prisma().create(
            data={"teamId": team.id, "userId": member_id}
        )
    return team.id


async def _graph(
    user_id: str, organization_id: str, team_id: str | None = None
) -> prisma.models.AgentGraph:
    data: prisma.types.AgentGraphCreateInput = {
        "userId": user_id,
        "name": "Removal test workflow",
        "organizationId": organization_id,
    }
    if team_id is not None:
        data["teamId"] = team_id
    return await prisma.models.AgentGraph.prisma().create(data=data)


async def _listing(
    user_id: str, organization_id: str, graph: prisma.models.AgentGraph
) -> prisma.models.StoreListing:
    return await prisma.models.StoreListing.prisma().create(
        data={
            "slug": f"removal-{graph.id}",
            "agentGraphId": graph.id,
            "owningUserId": user_id,
            "owningOrgId": organization_id,
        }
    )


async def _library_entry(
    user_id: str,
    organization_id: str,
    graph: prisma.models.AgentGraph,
    created: bool = False,
) -> prisma.models.LibraryAgent:
    return await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": created,
            "organizationId": organization_id,
        }
    )


def _hex() -> str:
    return uuid.uuid4().hex[:12]
