"""Removing a member from an organization, or from one of its teams, against
the real schema.

In an organization shared with its owner and a teammate, the member has
workflows at its home and in a team with the teammate, which the owner and
the teammate can open; one granted to another team from a team only they are
in; one nobody else can open, listed in the marketplace; and library entries,
a preset and a run of the first, a folder, a chat and a place in the owner's
chat, an expert, a workspace file, a stored credential, memory, a learned
skill, a routine, a skill listing and two OAuth apps of their own, the owner
holding a live grant to one. Removing them gives the first three workflows to
the owner and the teammate, with their listing and the member's library entry
for them, and the app in use to the owner; deletes everything else they had
there; and leaves what they have in their personal organization and what the
others have.

Leaving a team does the same for what they had in that team, and leaves what
is theirs across the organization.
"""

import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import prisma.enums
import prisma.models
import prisma.types
import pytest

from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import member_removal
from backend.copilot.graphiti.scope import MemoryScope
from backend.data import skill_versions
from backend.data.account_erasure import org_segment
from backend.data.memory_scope import register_memory_scope
from backend.data.skill_package import file_sha256
from backend.data.skill_version_files import SkillVersionFile
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer


@pytest.mark.asyncio(loop_scope="session")
async def test_removing_a_member_hands_over_what_others_use_and_deletes_the_rest(
    server: SpinTestServer, mocker
):
    graphs_deleted = mocker.patch.object(
        org_segment, "delete_memory_graphs", AsyncMock(return_value=1)
    )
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
    org_level, app_in_use = await _org_level(member, owner, org.id)
    memory = await _memory(member, org.id)
    owners_memory = await _memory(owner, org.id)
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

    graphs_deleted.assert_awaited_once_with({memory.group_id})
    app = await prisma.models.OAuthApplication.prisma().find_unique_or_raise(
        where={"id": app_in_use}
    )
    assert app.ownerId == owner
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
        **org_level,
    }
    for what, (model, row_id) in gone.items():
        assert not await model.prisma().count(where={"id": row_id}), what
    assert not await _memory_rows(memory)
    assert await _memory_rows(owners_memory)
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


@pytest.mark.asyncio(loop_scope="session")
async def test_leaving_a_team_hands_over_what_others_there_use_and_deletes_the_rest(
    server: SpinTestServer, mocker
):
    graphs_deleted = mocker.patch.object(
        org_segment, "delete_memory_graphs", AsyncMock(return_value=1)
    )
    owner, member, teammate = await _user(), await _user(), await _user()
    org = await orgs_db.create_org("Team leave test org", f"leave-{_hex()}", owner)
    for user_id in (member, teammate):
        await orgs_db.add_org_member(org.id, user_id)
    team = await _team(org.id, member, teammate)
    team_graph = await _graph(member, org.id, team)
    org_home = await _graph(member, org.id)
    team_chat = await prisma.models.ChatSession.prisma().create(
        data={"userId": member, "organizationId": org.id, "teamId": team}
    )
    org_chat = await prisma.models.ChatSession.prisma().create(
        data={"userId": member, "organizationId": org.id}
    )
    expert = await prisma.models.Expert.prisma().create(
        data={
            "name": "Team expert",
            "role": "Tester",
            "identity": "Tests team removals",
            "ownerUserId": member,
            "organizationId": org.id,
            "teamId": team,
        }
    )
    otto_memory = await _memory(member, org.id)
    expert_memory = await _memory(member, org.id, expert.id)
    otto_skill = await _skill(member, org.id)
    expert_skill = await _skill(member, org.id, expert.id)

    await member_removal.leave_team(team, member, org.id)

    kept = await prisma.models.AgentGraph.prisma().find_first_or_raise(
        where={"id": team_graph.id}
    )
    assert (kept.userId, kept.teamId) == (teammate, team)
    graphs_deleted.assert_awaited_once_with({expert_memory.group_id})
    assert not await _memory_rows(expert_memory)
    for model, row_id in (
        (prisma.models.ChatSession, team_chat.id),
        (prisma.models.Expert, expert.id),
        (prisma.models.SkillHead, expert_skill.id),
    ):
        assert not await model.prisma().count(where={"id": row_id})
    # What is theirs across the organization stays, and so do they.
    assert await _memory_rows(otto_memory)
    for model, row_id in (
        (prisma.models.AgentGraph, org_home.id),
        (prisma.models.ChatSession, org_chat.id),
        (prisma.models.SkillHead, otto_skill.id),
    ):
        assert await model.prisma().count(where={"id": row_id})
    assert await prisma.models.OrgMember.prisma().count(
        where={"orgId": org.id, "userId": member, "status": "ACTIVE"}
    )
    assert not await prisma.models.TeamMember.prisma().count(
        where={"teamId": team, "userId": member}
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_removing_a_member_deletes_the_skill_files_only_that_org_used(
    server: SpinTestServer, mocker
):
    mocker.patch.object(org_segment, "delete_memory_graphs", AsyncMock(return_value=1))
    owner, member = await _user(), await _user()
    org = await orgs_db.create_org("Skill files org", f"files-{_hex()}", owner)
    await orgs_db.add_org_member(org.id, member)
    only_there = SkillVersionFile.from_content("there.md", b"only there")
    in_both = SkillVersionFile.from_content("both.md", b"in both")
    await _skill_version(member, org.id, [only_there, in_both])
    personal = await _skill_version(member, None, [in_both])

    await member_removal.remove_org_member(org.id, member, requesting_user_id=owner)

    held = await prisma.models.SkillFileContent.prisma().find_many(
        where={"userId": member}
    )
    assert [file.sha256 for file in held] == [file_sha256(in_both.content)]
    kept = await skill_versions.get_version(member, personal.id)
    assert kept is not None and kept.files == [in_both]


async def _org_level(
    member: str, owner: str, organization_id: str
) -> tuple[dict[str, tuple[type, str]], str]:
    """The member's things across the organization: a learned skill, a
    routine, a skill listing and two OAuth apps, the owner holding a live
    grant to one. Returns those that should go, by what they are, and the app
    that should stay."""
    skill = await _skill(member, organization_id)
    routine = await prisma.models.ExpertRoutine.prisma().create(
        data={
            "userId": member,
            "organizationId": organization_id,
            "title": "Morning digest",
            "prompt": "Summarize the day",
        }
    )
    listing = await prisma.models.SkillListing.prisma().create(
        data={
            "slug": f"removal-{_hex()}",
            "owningUserId": member,
            "owningOrgId": organization_id,
        }
    )
    used, unused = [
        await prisma.models.OAuthApplication.prisma().create(
            data={
                "name": f"Removal app {_hex()}",
                "clientId": f"client-{_hex()}",
                "clientSecret": "not-a-secret",
                "clientSecretSalt": "not-a-salt",
                "ownerId": member,
                "organizationId": organization_id,
            }
        )
        for _ in range(2)
    ]
    await prisma.models.OAuthAccessToken.prisma().create(
        data={
            "token": f"token-{_hex()}",
            "expiresAt": datetime.now(UTC) + timedelta(hours=1),
            "applicationId": used.id,
            "userId": owner,
        }
    )
    gone = {
        "learned skill": (prisma.models.SkillHead, skill.id),
        "routine": (prisma.models.ExpertRoutine, routine.id),
        "skill listing": (prisma.models.SkillListing, listing.id),
        "app nobody else uses": (prisma.models.OAuthApplication, unused.id),
    }
    return gone, used.id


async def _memory(
    user_id: str, organization_id: str, expert_id: str | None = None
) -> MemoryScope:
    """A memory scope there, registered as a first turn registers it."""
    scope = MemoryScope.build(user_id, expert_id, organization_id)
    await register_memory_scope(scope)
    return scope


async def _memory_rows(scope: MemoryScope) -> int:
    return await prisma.models.MemoryScopeRegistry.prisma().count(
        where={"scopeKey": scope.scope_key}
    )


async def _skill(
    user_id: str, organization_id: str, expert_id: str | None = None
) -> prisma.models.SkillHead:
    data: prisma.types.SkillHeadCreateInput = {
        "userId": user_id,
        "organizationId": organization_id,
        "ownerKey": expert_id or user_id,
        "skillName": f"skill-{_hex()}",
    }
    if expert_id is not None:
        data["expertId"] = expert_id
    return await prisma.models.SkillHead.prisma().create(data=data)


async def _skill_version(
    user_id: str, organization_id: str | None, files: list[SkillVersionFile]
) -> skill_versions.SkillVersionRecord:
    head = await skill_versions.ensure_head(
        user_id, None, "packaged", organization_id=organization_id
    )
    return await skill_versions.create_version(
        user_id,
        head=head,
        content="Run it",
        description="Packaged",
        triggers=[],
        origin="requested",
        files=files,
    )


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
