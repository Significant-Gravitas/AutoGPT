"""Tests for grant access resolution (share-with-team, teams-only v1)."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import GrantCapability, GrantPrincipalType

from backend.data.grants import (
    GrantPrincipalNotSupportedError,
    grant_covers_version,
    resolve_graph_grant,
)


def _grant(
    *,
    principal_type=GrantPrincipalType.TEAM,
    principal_id="team-1",
    capability=GrantCapability.EXECUTE,
    version=3,
    follow_latest=False,
    grant_id="grant-1",
    org_id="org-1",
):
    row = MagicMock()
    row.id = grant_id
    row.principalType = principal_type
    row.principalId = principal_id
    row.capability = capability
    row.agentGraphVersion = version
    row.followLatest = follow_latest
    row.organizationId = org_id
    return row


def _membership(team_id="team-1", org_id="org-1", *, billing_manager=False):
    membership = MagicMock()
    membership.teamId = team_id
    membership.Team = MagicMock(orgId=org_id)
    membership.isAdmin = False
    membership.isBillingManager = billing_manager
    return membership


def _org_membership(org_id="org-1", *, billing_manager=False):
    return MagicMock(
        orgId=org_id,
        isOwner=False,
        isAdmin=False,
        isBillingManager=billing_manager,
    )


@pytest.fixture
def mock_prisma(mocker):
    mock = MagicMock()
    mock.agentgraphgrant.find_many = AsyncMock(return_value=[])
    mock.teammember.find_many = AsyncMock(return_value=[])
    mock.orgmember.find_many = AsyncMock(return_value=[_org_membership()])
    mock.orgmember.find_first = AsyncMock(return_value=_org_membership())
    mocker.patch("backend.data.grants.prisma", mock)
    return mock


class TestResolveGraphGrant:
    @pytest.mark.asyncio
    async def test_no_grants_returns_none(self, mock_prisma):
        assert (
            await resolve_graph_grant("u1", "g1", capability=GrantCapability.EXECUTE)
            is None
        )
        mock_prisma.teammember.find_many.assert_not_called()

    @pytest.mark.asyncio
    async def test_active_team_member_gets_grant(self, mock_prisma):
        grant = _grant()
        mock_prisma.agentgraphgrant.find_many = AsyncMock(return_value=[grant])
        membership = _membership()
        mock_prisma.teammember.find_many = AsyncMock(return_value=[membership])

        result = await resolve_graph_grant(
            "u1", "g1", capability=GrantCapability.EXECUTE
        )

        assert result is grant
        where = mock_prisma.teammember.find_many.call_args.kwargs["where"]
        assert where["status"] == "ACTIVE"
        assert where["teamId"] == {"in": ["team-1"]}
        # Archived workspaces must not keep granting access.
        assert where["Team"] == {"is": {"archivedAt": None}}
        assert mock_prisma.teammember.find_many.call_args.kwargs["include"] == {
            "Team": True
        }
        org_where = mock_prisma.orgmember.find_many.call_args.kwargs["where"]
        assert org_where["status"] == "ACTIVE"
        assert org_where["Org"] == {"is": {"deletedAt": None}}

    @pytest.mark.asyncio
    async def test_non_member_gets_nothing(self, mock_prisma):
        mock_prisma.agentgraphgrant.find_many = AsyncMock(return_value=[_grant()])
        mock_prisma.teammember.find_many = AsyncMock(return_value=[])

        assert (
            await resolve_graph_grant("u1", "g1", capability=GrantCapability.EXECUTE)
            is None
        )

    @pytest.mark.asyncio
    async def test_view_check_satisfied_by_view_or_execute_grant(self, mock_prisma):
        view_grant = _grant(capability=GrantCapability.VIEW)
        mock_prisma.agentgraphgrant.find_many = AsyncMock(return_value=[view_grant])
        membership = _membership()
        mock_prisma.teammember.find_many = AsyncMock(return_value=[membership])

        assert (
            await resolve_graph_grant("u1", "g1", capability=GrantCapability.VIEW)
            is view_grant
        )

    @pytest.mark.asyncio
    async def test_execute_check_rejects_view_only_grant(self, mock_prisma):
        mock_prisma.agentgraphgrant.find_many = AsyncMock(
            return_value=[_grant(capability=GrantCapability.VIEW)]
        )

        assert (
            await resolve_graph_grant("u1", "g1", capability=GrantCapability.EXECUTE)
            is None
        )
        mock_prisma.teammember.find_many.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_team_principal_raises_loudly(self, mock_prisma):
        """A USER-principal row can only exist by bypassing the grants API;
        enforcement must fail loudly, never silently skip it."""
        mock_prisma.agentgraphgrant.find_many = AsyncMock(
            return_value=[
                _grant(),
                _grant(
                    principal_type=GrantPrincipalType.USER,
                    principal_id="u2",
                    grant_id="grant-2",
                ),
            ]
        )

        with pytest.raises(GrantPrincipalNotSupportedError, match="grant-2"):
            await resolve_graph_grant("u1", "g1", capability=GrantCapability.EXECUTE)

    @pytest.mark.asyncio
    async def test_membership_in_second_of_two_granted_teams(self, mock_prisma):
        first = _grant(principal_id="team-1", grant_id="grant-1")
        second = _grant(principal_id="team-2", grant_id="grant-2")
        mock_prisma.agentgraphgrant.find_many = AsyncMock(return_value=[first, second])
        membership = _membership("team-2")
        mock_prisma.teammember.find_many = AsyncMock(return_value=[membership])

        result = await resolve_graph_grant(
            "u1", "g1", capability=GrantCapability.EXECUTE
        )

        assert result is second

    @pytest.mark.asyncio
    async def test_multiple_memberships_choose_deterministically(self, mock_prisma):
        pinned_old = _grant(principal_id="team-1", grant_id="z-grant", version=2)
        follow_latest = _grant(
            principal_id="team-2",
            grant_id="a-grant",
            version=1,
            follow_latest=True,
        )
        mock_prisma.agentgraphgrant.find_many = AsyncMock(
            return_value=[pinned_old, follow_latest]
        )
        first_membership = _membership("team-1")
        second_membership = _membership("team-2")
        mock_prisma.teammember.find_many = AsyncMock(
            return_value=[first_membership, second_membership]
        )

        result = await resolve_graph_grant(
            "u1", "g1", capability=GrantCapability.EXECUTE
        )

        assert result is follow_latest

    @pytest.mark.asyncio
    async def test_team_membership_from_different_org_does_not_cover_grant(
        self, mock_prisma
    ):
        grant = _grant(org_id="graph-org")
        mock_prisma.agentgraphgrant.find_many = AsyncMock(return_value=[grant])
        mock_prisma.teammember.find_many = AsyncMock(
            return_value=[_membership(org_id="different-org")]
        )

        assert (
            await resolve_graph_grant("u1", "g1", capability=GrantCapability.EXECUTE)
            is None
        )

    @pytest.mark.asyncio
    async def test_deleted_or_inactive_org_membership_makes_grant_inert(
        self, mock_prisma
    ):
        mock_prisma.agentgraphgrant.find_many = AsyncMock(return_value=[_grant()])
        mock_prisma.teammember.find_many = AsyncMock(return_value=[_membership()])
        mock_prisma.orgmember.find_many = AsyncMock(return_value=[])

        assert (
            await resolve_graph_grant("u1", "g1", capability=GrantCapability.EXECUTE)
            is None
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "org_billing, team_billing",
        [(True, False), (False, True), (True, True)],
        ids=["org-billing-manager", "team-billing-manager", "both"],
    )
    async def test_a_billing_managers_memberships_cover_the_grant(
        self, mock_prisma, org_billing, team_billing
    ):
        """A billing manager is a member of the org and the team like any other."""
        grant = _grant()
        mock_prisma.agentgraphgrant.find_many = AsyncMock(return_value=[grant])
        mock_prisma.teammember.find_many = AsyncMock(
            return_value=[_membership(billing_manager=team_billing)]
        )
        mock_prisma.orgmember.find_many = AsyncMock(
            return_value=[_org_membership(billing_manager=org_billing)]
        )

        assert (
            await resolve_graph_grant("u1", "g1", capability=GrantCapability.EXECUTE)
            is grant
        )


class TestGrantCoversVersion:
    def test_pinned_grant_covers_only_pinned_version(self):
        grant = _grant(version=3, follow_latest=False)
        assert grant_covers_version(grant, 3)
        assert not grant_covers_version(grant, 4)

    def test_follow_latest_covers_any_version(self):
        grant = _grant(version=3, follow_latest=True)
        assert grant_covers_version(grant, 7)
