"""Who may act on what a team or organization owns, against the real schema."""

import uuid
from datetime import UTC, datetime

import prisma.models
import pytest
from autogpt_libs.auth.permissions import TeamAccess
from prisma.enums import OwnerType, TeamJoinPolicy

from backend.api.features.orgs import db as orgs_db
from backend.data import ownership
from backend.data.ownership import SharedAction
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

ALLOWED = None
# Everything but looking.
_ACTING = [action for action in SharedAction if action is not SharedAction.VIEW]
# Everything but looking and removing a connection.
_ACTING_IN_THE_TEAM = [
    action for action in _ACTING if action is not SharedAction.REMOVE_CONNECTION
]


@pytest.mark.asyncio(loop_scope="session")
async def test_who_may_act_on_a_teams_and_an_organizations_rows(
    server: SpinTestServer,
):
    owner, admin, member, teammate, team_admin = [await _user() for _ in range(5)]
    billing, team_billing, outsider, former = [await _user() for _ in range(4)]
    org = await orgs_db.create_org("Ownership org", f"own-{_hex()}", owner)
    for user_id in (admin, member, teammate, team_admin, billing, team_billing):
        await orgs_db.add_org_member(org.id, user_id)
    await orgs_db.add_org_member(org.id, former)
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": admin}, data={"isAdmin": True}
    )
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": billing},
        data={"isBillingManager": True},
    )
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": former}, data={"status": "REMOVED"}
    )
    team = await _team(org.id, teammate, team_admin, team_billing, private=True)
    await prisma.models.TeamMember.prisma().update_many(
        where={"teamId": team, "userId": team_admin}, data={"isAdmin": True}
    )
    await prisma.models.TeamMember.prisma().update_many(
        where={"teamId": team, "userId": team_billing},
        data={"isBillingManager": True},
    )

    async def refusal(user_id: str, team_id: str | None, action: SharedAction):
        return await ownership.shared_role_refusal(user_id, org.id, team_id, action)

    # The organization's own rows: its role decides.
    for user_id in (owner, admin, member, teammate):
        for action in (SharedAction.VIEW, SharedAction.EDIT, SharedAction.RUN):
            assert await refusal(user_id, None, action) is ALLOWED
    assert await refusal(owner, None, SharedAction.DELETE) is ALLOWED
    assert await refusal(admin, None, SharedAction.DELETE) is ALLOWED
    assert await refusal(member, None, SharedAction.DELETE) == ownership.ROLE_REFUSES
    assert await refusal(billing, None, SharedAction.VIEW) == ownership.ROLE_REFUSES
    for user_id in (outsider, former):
        assert await refusal(user_id, None, SharedAction.VIEW) == ownership.NOT_A_MEMBER
    # Every member uses the org's connections; its owner and admins manage them.
    for user_id in (owner, admin, member):
        assert await refusal(user_id, None, SharedAction.USE_CONNECTION) is ALLOWED
    for user_id in (owner, admin):
        for action in (SharedAction.MANAGE_CONNECTIONS, SharedAction.REMOVE_CONNECTION):
            assert await refusal(user_id, None, action) is ALLOWED
    for action in (SharedAction.MANAGE_CONNECTIONS, SharedAction.REMOVE_CONNECTION):
        assert await refusal(member, None, action) == ownership.ROLE_REFUSES
    assert await refusal(billing, None, SharedAction.USE_CONNECTION) == (
        ownership.ROLE_REFUSES
    )

    # A team's rows: its members by their role there.
    for action in SharedAction:
        assert await refusal(team_admin, team, action) is ALLOWED
    for action in (SharedAction.VIEW, SharedAction.EDIT, SharedAction.RUN):
        assert await refusal(teammate, team, action) is ALLOWED
    assert await refusal(teammate, team, SharedAction.DELETE) == ownership.ROLE_REFUSES
    assert await refusal(teammate, team, SharedAction.SHARE) == ownership.ROLE_REFUSES
    assert await refusal(team_billing, team, SharedAction.VIEW) == (
        ownership.ROLE_REFUSES
    )
    # Its members use the team's connections; its admins manage them.
    assert await refusal(teammate, team, SharedAction.USE_CONNECTION) is ALLOWED
    for action in (SharedAction.MANAGE_CONNECTIONS, SharedAction.REMOVE_CONNECTION):
        assert await refusal(teammate, team, action) == ownership.ROLE_REFUSES
    assert await refusal(team_billing, team, SharedAction.USE_CONNECTION) == (
        ownership.ROLE_REFUSES
    )
    # Anyone else in the org sees nothing of a private team's.
    for action in SharedAction:
        assert await refusal(member, team, action) == ownership.NOT_IN_THE_TEAM
    assert await refusal(billing, team, SharedAction.VIEW) == ownership.ROLE_REFUSES
    assert await refusal(outsider, team, SharedAction.VIEW) == ownership.NOT_A_MEMBER

    # The org's owner and admins outside the team may look at its rows, and
    # remove its connections, which they may not use. Anything else there
    # takes joining it.
    for user_id in (owner, admin):
        for action in (SharedAction.VIEW, SharedAction.REMOVE_CONNECTION):
            assert await refusal(user_id, team, action) is ALLOWED
        for action in _ACTING_IN_THE_TEAM:
            assert await refusal(user_id, team, action) == ownership.NOT_IN_THE_TEAM
    # On an open team, anyone whose org role covers workflows may look, and
    # do nothing else; a billing manager's role still covers none of it.
    open_team = await _team(org.id, teammate)
    assert await refusal(member, open_team, SharedAction.VIEW) is ALLOWED
    for action in _ACTING:
        assert await refusal(member, open_team, action) == ownership.NOT_IN_THE_TEAM
    assert await refusal(billing, open_team, SharedAction.VIEW) == (
        ownership.ROLE_REFUSES
    )

    # Once in the team, their role there decides, as it does for anyone in
    # it, and the owner and admins still remove its connections.
    await prisma.models.TeamMember.prisma().create(
        data={"teamId": team, "userId": owner}
    )
    await prisma.models.TeamMember.prisma().create(
        data={"teamId": team, "userId": admin, "isAdmin": True}
    )
    for action in (
        SharedAction.VIEW,
        SharedAction.EDIT,
        SharedAction.RUN,
        SharedAction.USE_CONNECTION,
        SharedAction.REMOVE_CONNECTION,
    ):
        assert await refusal(owner, team, action) is ALLOWED
    for action in (SharedAction.DELETE, SharedAction.MANAGE_CONNECTIONS):
        assert await refusal(owner, team, action) == ownership.ROLE_REFUSES
    for action in SharedAction:
        assert await refusal(admin, team, action) is ALLOWED

    # An archived team's rows are its members' no longer, nor anyone's to
    # look at or remove; a deleted org's are nobody's.
    await prisma.models.Team.prisma().update(
        where={"id": team}, data={"archivedAt": datetime.now(UTC)}
    )
    for user_id in (teammate, owner, admin):
        for action in (SharedAction.VIEW, SharedAction.REMOVE_CONNECTION):
            assert await refusal(user_id, team, action) == ownership.NOT_IN_THE_TEAM
    await prisma.models.Organization.prisma().update(
        where={"id": org.id}, data={"deletedAt": datetime.now(UTC)}
    )
    assert await refusal(owner, None, SharedAction.VIEW) == ownership.NOT_A_MEMBER


@pytest.mark.asyncio(loop_scope="session")
async def test_who_reads_a_teams_rows_as_one_of_its_own(server: SpinTestServer):
    """The team's members, and the org's members on its own rows, read them
    as theirs. The org's owner and admins outside a team only view its rows,
    and so does anyone whose org role covers workflows on an open team; anyone
    else sees nothing of them, and a personal organization has no viewers."""
    owner, admin, member, teammate, billing = [await _user() for _ in range(5)]
    org = await orgs_db.create_org("Access org", f"acc-{_hex()}", owner)
    for user_id in (admin, member, teammate, billing):
        await orgs_db.add_org_member(org.id, user_id)
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": admin}, data={"isAdmin": True}
    )
    await prisma.models.OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": billing},
        data={"isBillingManager": True},
    )
    team = await _team(org.id, teammate, private=True)
    open_team = await _team(org.id, teammate)

    async def access(user_id: str, team_id: str | None) -> TeamAccess | None:
        return await ownership.shared_access(user_id, org.id, team_id)

    for team_id in (team, open_team):
        assert await access(teammate, team_id) is TeamAccess.MEMBER
        for user_id in (owner, admin):
            assert await access(user_id, team_id) is TeamAccess.VIEW
        assert await access(billing, team_id) is None
    assert await access(member, team) is None
    assert await access(member, open_team) is TeamAccess.VIEW
    for user_id in (owner, admin, member, teammate):
        assert await access(user_id, None) is TeamAccess.MEMBER
    assert await access(billing, None) is None

    personal_org, _ = await orgs_db.get_user_default_team(owner)
    assert personal_org
    workspace = await _team(personal_org)
    assert await ownership.shared_access(owner, personal_org, workspace) is None
    assert await ownership.shared_role_refusal(
        owner, personal_org, workspace, SharedAction.VIEW
    ) == (ownership.NOT_IN_THE_TEAM)


@pytest.mark.asyncio(loop_scope="session")
async def test_new_work_belongs_to_the_team_or_organization_it_is_made_in(
    server: SpinTestServer,
):
    user_id = await _user()
    org = await orgs_db.create_org("New work org", f"new-{_hex()}", user_id)
    team = await _team(org.id, user_id)
    personal_org, personal_team = await orgs_db.get_user_default_team(user_id)
    assert personal_org and personal_team

    assert await ownership.owner_type_for_new_row(org.id, team) == OwnerType.TEAM
    assert await ownership.owner_type_for_new_row(org.id, None) == OwnerType.ORG
    assert await ownership.owner_type_for_new_row(personal_org, personal_team) == (
        OwnerType.USER
    )
    assert await ownership.owner_type_for_new_row(None, None) == OwnerType.USER


async def _user() -> str:
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"own-{_hex()}@example.com"}
    )
    return user.id


async def _team(organization_id: str, *member_ids: str, private: bool = False) -> str:
    team = await prisma.models.Team.prisma().create(
        data={
            "name": f"Ownership team {_hex()}",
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
