"""Comprehensive tests for org/workspace backend.

Covers org CRUD, workspace CRUD, invitations, credits, and migration edge
cases. Tests are organized by domain and mock at the Prisma boundary so the
actual logic in db.py / routes.py / team_db.py is exercised.
"""

import inspect
import json
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth.models import RequestContext
from prisma import errors as prisma_errors
from prisma.enums import APIKeyStatus
from pydantic import ValidationError

from backend.api.features.orgs import general_team, member_removal, team_details
from backend.api.features.orgs.invitation_routes import create_invitation
from backend.api.features.orgs.model import CreateInvitationRequest
from backend.data.tenancy import ORG_ROLE_REFUSAL
from backend.util.exceptions import (
    InsufficientBalanceError,
    NotAuthorizedError,
    NotFoundError,
)

# ──────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────────────────────────────────────

USER_ID = "user-owner-1"
OTHER_USER_ID = "user-member-2"
ORG_ID = "org-aaa"
WS_ID = "ws-default"
FIXED_NOW = datetime(2025, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
# An org's default team, as both reads of it take it: live, oldest first, as
# the database picks it (`personal_default_team_id`).
DEFAULT_TEAM_WHERE = {"isDefault": True, "archivedAt": None}
DEFAULT_TEAM_ORDER = [{"createdAt": "asc"}, {"id": "asc"}]


def _fake_transaction(client):
    """create_org wraps its writes in ``transaction()``; route the tx through
    the same mocked client so tests never open a real DB connection (a real
    transaction from these test loops poisons the shared connection pool for
    every later DB-backed test in the run)."""
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _tx():
        yield client

    return _tx


def _configure_mock_client_tx(client):
    tx = MagicMock()
    tx.__aenter__ = AsyncMock(return_value=client)
    tx.__aexit__ = AsyncMock(return_value=False)
    client.tx.return_value = tx


@pytest.fixture(autouse=True)
def _mock_tenancy_advisory_locks(mocker):
    mocker.patch(
        "backend.data.tenancy._lock_advisory_scope",
        new_callable=AsyncMock,
    )


def _configure_member_removal_mocks(mocker, prisma):
    for model in (
        prisma.agentgraph,
        prisma.libraryagent,
        prisma.libraryfolder,
        prisma.agentpreset,
        prisma.apikey,
        prisma.integrationwebhook,
        prisma.chatsession,
        prisma.agentgraphexecution,
        prisma.expert,
        prisma.userworkspacefile,
        prisma.userworkspacefolder,
    ):
        model.count = AsyncMock(return_value=0)
    prisma.user.find_unique = AsyncMock(
        return_value=MagicMock(email="member@example.com")
    )
    prisma.orginvitation.update_many = AsyncMock(return_value=1)
    prisma.orgmember.update = AsyncMock()
    prisma.orgmember.update_many = AsyncMock(return_value=1)
    prisma.teammember.find_many = AsyncMock(return_value=[])
    prisma.teammember.delete_many = AsyncMock(return_value=1)
    tx = MagicMock()
    tx.__aenter__ = AsyncMock(return_value=prisma)
    tx.__aexit__ = AsyncMock(return_value=False)
    prisma.tx.return_value = tx
    mocker.patch(
        "backend.api.features.orgs.db.execute_raw_with_schema",
        new_callable=AsyncMock,
        return_value=1,
    )
    mocker.patch(
        "backend.data.tenancy.get_user_team_ids",
        new_callable=AsyncMock,
        return_value=[],
    )
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[])
    mocker.patch("backend.util.clients.get_scheduler_client", return_value=scheduler)
    _patch_clearing_their_part(mocker)


def _patch_clearing_their_part(mocker):
    """Clearing a member's part of an org or team runs on a real database;
    its tests are in account_erasure/org_segment_db_test.py."""
    for step in (
        "stop_member_work_in_org",
        "stop_member_runs",
        "hand_over_in_org",
        "delete_org_segment",
    ):
        mocker.patch(
            f"backend.api.features.orgs.member_removal.{step}", new_callable=AsyncMock
        )
    mocker.patch(
        "backend.api.features.orgs.member_removal.assert_somebody_takes_over",
        new=AsyncMock(),
    )


def _configure_membership_lock(mocker):
    mocker.patch(
        "backend.api.features.orgs.db.execute_raw_with_schema",
        new_callable=AsyncMock,
        return_value=1,
    )


def _configure_team_removal_mocks(mocker, prisma):
    tx = MagicMock()
    tx.__aenter__ = AsyncMock(return_value=prisma)
    tx.__aexit__ = AsyncMock(return_value=False)
    prisma.tx.return_value = tx
    for model in (
        prisma.agentgraph,
        prisma.libraryagent,
        prisma.libraryfolder,
        prisma.agentpreset,
        prisma.apikey,
        prisma.integrationwebhook,
        prisma.chatsession,
        prisma.agentgraphexecution,
        prisma.expert,
        prisma.userworkspacefile,
        prisma.userworkspacefolder,
    ):
        model.count = AsyncMock(return_value=0)
    prisma.teammember.update = AsyncMock()
    prisma.teammember.update_many = AsyncMock(return_value=1)
    prisma.teammember.delete = AsyncMock()
    # A team's archive reads its members before it locks them.
    prisma.teammember.find_many = AsyncMock(return_value=[])
    prisma.teaminvite.update_many = AsyncMock(return_value=0)
    _configure_membership_lock(mocker)
    mocker.patch(
        "backend.api.features.orgs.team_db.execute_raw_with_schema",
        new_callable=AsyncMock,
        return_value=1,
    )
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[])
    mocker.patch("backend.util.clients.get_scheduler_client", return_value=scheduler)
    _patch_clearing_their_part(mocker)


def _make_org(
    *,
    id=ORG_ID,
    name="Acme",
    slug="acme",
    description=None,
    avatarUrl=None,
    isPersonal=False,
    createdAt=FIXED_NOW,
    deletedAt=None,
):
    m = MagicMock()
    m.id = id
    m.name = name
    m.slug = slug
    m.description = description
    m.avatarUrl = avatarUrl
    m.isPersonal = isPersonal
    m.createdAt = createdAt
    m.deletedAt = deletedAt
    return m


def _make_member(
    *,
    id="mem-1",
    orgId=ORG_ID,
    userId=USER_ID,
    isOwner=False,
    isAdmin=False,
    isBillingManager=False,
    status="ACTIVE",
    joinedAt=FIXED_NOW,
    user_email="test@example.com",
    user_name="Test",
):
    m = MagicMock()
    m.id = id
    m.orgId = orgId
    m.userId = userId
    m.isOwner = isOwner
    m.isAdmin = isAdmin
    m.isBillingManager = isBillingManager
    m.status = status
    m.joinedAt = joinedAt
    user_mock = MagicMock(email=user_email)
    user_mock.name = user_name
    m.User = user_mock
    m.Org = _make_org(id=orgId)
    return m


def _make_workspace(
    *,
    id=WS_ID,
    name="Default",
    slug=None,
    description=None,
    isDefault=True,
    joinPolicy="OPEN",
    orgId=ORG_ID,
    createdAt=FIXED_NOW,
    archivedAt=None,
):
    m = MagicMock()
    m.id = id
    m.name = name
    m.slug = slug
    m.description = description
    m.isDefault = isDefault
    m.joinPolicy = joinPolicy
    m.expertManagers = "ADMINS"
    m.orgId = orgId
    m.createdAt = createdAt
    m.archivedAt = archivedAt
    return m


def _make_ws_member(
    *,
    id="wm-1",
    workspaceId=WS_ID,
    userId=USER_ID,
    isAdmin=False,
    isBillingManager=False,
    status="ACTIVE",
    joinedAt=FIXED_NOW,
    user_email="test@example.com",
    user_name="Test",
):
    m = MagicMock()
    m.id = id
    m.teamId = workspaceId
    m.userId = userId
    m.isAdmin = isAdmin
    m.isBillingManager = isBillingManager
    m.status = status
    m.joinedAt = joinedAt
    # No TeamMemberUse row: the team list reads the membership's joinedAt.
    m.Use = None
    user_mock = MagicMock(email=user_email)
    user_mock.name = user_name
    m.User = user_mock
    m.Team = _make_workspace(id=workspaceId)
    return m


def _answer_writes_as_the_list(client, membership=None, member_count: int = 1):
    """A team write answers with the team as its writer's list shows it
    (`team_db._team_response_after_write`): their active membership, or
    none, and the team's active member count."""
    client.teammember.find_first = AsyncMock(return_value=membership)
    client.teammember.count = AsyncMock(return_value=member_count)


def _owner_ctx(org_id=ORG_ID, user_id=USER_ID, team_id=None) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id=team_id,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


def _member_ctx(org_id=ORG_ID, user_id=OTHER_USER_ID, team_id=None) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id=team_id,
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


def _billing_ctx(org_id=ORG_ID, user_id=OTHER_USER_ID) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id=None,
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=True,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 1. ORG CRUD  (db.py)
# ═══════════════════════════════════════════════════════════════════════════════


class TestOrgDbCreateOrg:
    """Tests for backend.api.features.orgs.db.create_org."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.execute_raw = AsyncMock()
        self.prisma.orgmember.count = AsyncMock(return_value=0)
        self.prisma.organization.find_unique = AsyncMock(return_value=None)
        self.prisma.organizationalias.find_unique = AsyncMock(return_value=None)
        self.prisma.organization.create = AsyncMock(return_value=_make_org())
        self.prisma.orgmember.create = AsyncMock()
        self.prisma.team.create = AsyncMock(return_value=_make_workspace())
        self.prisma.teammember.create = AsyncMock()
        self.prisma.organizationprofile.create = AsyncMock()
        self.prisma.organizationseatassignment.create = AsyncMock()
        self.prisma.orgbalance.create = AsyncMock()
        # The creator holds no admin's grant, so nothing switches the org on,
        # and no setup waits for them.
        self.prisma.orgaccessgrant.find_unique = AsyncMock(return_value=None)
        self.prisma.query_raw = AsyncMock(return_value=[])
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        mocker.patch(
            "backend.api.features.orgs.db.transaction",
            _fake_transaction(self.prisma),
        )

    @pytest.mark.asyncio
    async def test_create_org_success(self):
        from backend.api.features.orgs.db import create_org

        result = await create_org(
            name="Acme", slug="acme", user_id=USER_ID, description="A corp"
        )

        # Verify returned Pydantic model fields
        assert result.id == ORG_ID
        assert result.name == "Acme"
        assert result.slug == "acme"
        assert result.is_personal is False
        assert result.member_count == 1
        assert result.created_at == FIXED_NOW

        # Org created with isPersonal=False
        org_create_data = self.prisma.organization.create.call_args[1]["data"]
        assert org_create_data["isPersonal"] is False
        assert org_create_data["slug"] == "acme"

        # Owner membership was created
        member_data = self.prisma.orgmember.create.call_args[1]["data"]
        assert member_data["isOwner"] is True
        assert member_data["isAdmin"] is True
        assert member_data["userId"] == USER_ID

        # Its default team, General, was created
        ws_data = self.prisma.team.create.call_args[1]["data"]
        assert ws_data["name"] == "General"
        assert ws_data["isDefault"] is True
        assert ws_data["joinPolicy"] == "OPEN"

        # User added to default workspace
        wsm_data = self.prisma.teammember.create.call_args[1]["data"]
        assert wsm_data["isAdmin"] is True
        assert wsm_data["userId"] == USER_ID

        # Profile was created
        self.prisma.organizationprofile.create.assert_called_once()
        profile_data = self.prisma.organizationprofile.create.call_args[1]["data"]
        assert profile_data["username"] == "acme"
        assert profile_data["displayName"] == "Acme"

        # Seat assigned
        self.prisma.organizationseatassignment.create.assert_called_once()
        seat_data = self.prisma.organizationseatassignment.create.call_args[1]["data"]
        assert seat_data["seatType"] == "FREE"
        assert seat_data["userId"] == USER_ID

    @pytest.mark.asyncio
    async def test_create_org_duplicate_slug_raises_value_error(self):
        from backend.api.features.orgs.db import create_org

        self.prisma.organization.find_unique = AsyncMock(
            return_value=_make_org(slug="taken")
        )

        with pytest.raises(ValueError, match="already in use"):
            await create_org(name="Dup", slug="taken", user_id=USER_ID)

        # Org should NOT have been created
        self.prisma.organization.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_org_slug_taken_by_alias_raises_value_error(self):
        from backend.api.features.orgs.db import create_org

        self.prisma.organizationalias.find_unique = AsyncMock(
            return_value=MagicMock(aliasSlug="aliased")
        )

        with pytest.raises(ValueError, match="already in use as an alias"):
            await create_org(name="Dup", slug="aliased", user_id=USER_ID)


class TestOrgDbUpdateOrg:
    """Tests for backend.api.features.orgs.db.update_org."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.orgmember.count = AsyncMock(return_value=1)
        self.old_org = _make_org(slug="old-slug")
        self.updated_org = _make_org(slug="new-slug")

        self.prisma.organization.find_unique = AsyncMock(return_value=self.old_org)
        self.prisma.organizationalias.find_unique = AsyncMock(return_value=None)
        self.prisma.organizationalias.create = AsyncMock()
        self.prisma.organization.update = AsyncMock()
        self.prisma.organizationprofile.update = AsyncMock()
        self.prisma.execute_raw = AsyncMock()
        tx = MagicMock()
        tx.__aenter__ = AsyncMock(return_value=self.prisma)
        tx.__aexit__ = AsyncMock(return_value=False)
        self.prisma.tx.return_value = tx
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)

    @pytest.mark.asyncio
    async def test_update_org_creates_rename_alias_on_slug_change(self):
        from backend.api.features.orgs.db import update_org
        from backend.api.features.orgs.model import UpdateOrgData

        # After update, get_org is called which does find_unique again
        self.prisma.organization.find_unique = AsyncMock(
            side_effect=[
                None,  # slug uniqueness check (new slug not taken)
                self.old_org,  # fetch old org for alias creation
                self.updated_org,  # get_org after update
            ]
        )

        await update_org(ORG_ID, UpdateOrgData(slug="new-slug"))

        # Alias should have been created for the old slug
        self.prisma.organizationalias.create.assert_called_once()
        alias_data = self.prisma.organizationalias.create.call_args[1]["data"]
        assert alias_data["aliasSlug"] == "old-slug"
        assert alias_data["aliasType"] == "RENAME"
        assert alias_data["organizationId"] == ORG_ID

    @pytest.mark.asyncio
    async def test_update_org_rename_back_promotes_own_alias(self):
        """Renaming back to a slug this org holds as a RENAME alias must
        promote the alias (delete it, alias the current slug) — not fail
        with "already in use as an alias"."""
        from backend.api.features.orgs.db import update_org
        from backend.api.features.orgs.model import UpdateOrgData

        current = _make_org(slug="new-slug")
        own_alias = MagicMock(aliasSlug="old-slug", organizationId=ORG_ID)
        self.prisma.organization.find_unique = AsyncMock(
            side_effect=[
                None,  # slug uniqueness check (old-slug not a primary slug)
                current,  # fetch current org for alias creation
                current,  # get_org after update
            ]
        )
        self.prisma.organizationalias.find_unique = AsyncMock(return_value=own_alias)
        self.prisma.organizationalias.delete = AsyncMock()

        await update_org(ORG_ID, UpdateOrgData(slug="old-slug"))

        self.prisma.organizationalias.delete.assert_called_once_with(
            where={"aliasSlug": "old-slug"}
        )
        alias_data = self.prisma.organizationalias.create.call_args[1]["data"]
        assert alias_data["aliasSlug"] == "new-slug"

    @pytest.mark.asyncio
    async def test_update_org_foreign_alias_still_blocks_slug(self):
        """An alias held by a DIFFERENT org still rejects the slug change."""
        from backend.api.features.orgs.db import update_org
        from backend.api.features.orgs.model import UpdateOrgData

        foreign_alias = MagicMock(aliasSlug="taken", organizationId="other-org")
        self.prisma.organization.find_unique = AsyncMock(
            side_effect=[None, self.old_org]
        )
        self.prisma.organizationalias.find_unique = AsyncMock(
            return_value=foreign_alias
        )

        with pytest.raises(ValueError, match="already in use as an alias"):
            await update_org(ORG_ID, UpdateOrgData(slug="taken"))

    @pytest.mark.asyncio
    async def test_update_org_slug_collision_raises_value_error(self):
        from backend.api.features.orgs.db import update_org
        from backend.api.features.orgs.model import UpdateOrgData

        other_org = _make_org(id="other-org", slug="new-slug")
        self.prisma.organization.find_unique = AsyncMock(return_value=other_org)

        with pytest.raises(ValueError, match="already in use"):
            await update_org(ORG_ID, UpdateOrgData(slug="new-slug"))

    @pytest.mark.asyncio
    async def test_update_org_no_op_when_all_none(self):
        from backend.api.features.orgs.db import update_org
        from backend.api.features.orgs.model import UpdateOrgData

        # When all values are None, update_org returns get_org result
        self.prisma.organization.find_unique = AsyncMock(return_value=self.old_org)

        result = await update_org(ORG_ID, UpdateOrgData())

        # No update call should have happened
        self.prisma.organization.update.assert_not_called()
        assert result.id == ORG_ID


class TestOrgDbDeleteOrg:
    """Tests for backend.api.features.orgs.db.delete_org."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.execute_raw = AsyncMock()
        self.prisma.user.find_unique = AsyncMock(return_value=None)
        self.prisma.orginvitation.update_many = AsyncMock()
        self.prisma.execute_raw = AsyncMock()
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        tx = MagicMock()
        tx.__aenter__ = AsyncMock(return_value=self.prisma)
        tx.__aexit__ = AsyncMock(return_value=False)
        self.prisma.tx.return_value = tx
        mocker.patch(
            "backend.api.features.orgs.db.execute_raw_with_schema",
            new_callable=AsyncMock,
            return_value=1,
        )

    @pytest.mark.asyncio
    async def test_delete_personal_org_raises_value_error(self):
        from backend.api.features.orgs.db import delete_org

        self.prisma.organization.find_unique = AsyncMock(
            return_value=_make_org(isPersonal=True)
        )

        with pytest.raises(ValueError, match="Cannot delete a personal"):
            await delete_org(ORG_ID)

        self.prisma.organization.delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_delete_non_personal_org_soft_deletes(self):
        from backend.api.features.orgs.db import delete_org

        self.prisma.organization.find_unique = AsyncMock(
            return_value=_make_org(isPersonal=False)
        )
        self.prisma.organization.update = AsyncMock()
        self.prisma.orginvitation.update_many = AsyncMock()

        await delete_org(ORG_ID)

        # Should soft-delete via update, NOT hard-delete
        self.prisma.organization.update.assert_called_once()
        update_data = self.prisma.organization.update.call_args[1]["data"]
        assert "deletedAt" in update_data
        self.prisma.organization.delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_delete_org_revokes_its_open_invitations(self):
        from backend.api.features.orgs.db import delete_org

        self.prisma.organization.find_unique = AsyncMock(
            return_value=_make_org(isPersonal=False)
        )
        self.prisma.organization.update = AsyncMock()
        self.prisma.orginvitation.update_many = AsyncMock()

        await delete_org(ORG_ID)

        self.prisma.orginvitation.update_many.assert_awaited_once()
        kwargs = self.prisma.orginvitation.update_many.call_args.kwargs
        assert kwargs["where"] == {
            "orgId": ORG_ID,
            "acceptedAt": None,
            "revokedAt": None,
        }
        assert kwargs["data"]["revokedAt"] is not None

    @pytest.mark.asyncio
    async def test_delete_org_not_found_raises(self):
        from backend.api.features.orgs.db import delete_org

        self.prisma.organization.find_unique = AsyncMock(return_value=None)

        with pytest.raises(NotFoundError):
            await delete_org("nonexistent")


class TestOrgDbConvertOrg:
    """Tests for backend.api.features.orgs.db.convert_personal_org."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.orgmember.count = AsyncMock(return_value=1)
        self.prisma.organization.update = AsyncMock()
        _configure_mock_client_tx(self.prisma)
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        # Org creation is delegated to the shared data-layer helper; its exact
        # record shape is covered by org_migration_test.TestCreatePersonalOrg.
        self.create_personal_org = mocker.patch(
            "backend.api.features.orgs.db.create_personal_org",
            new_callable=AsyncMock,
            return_value=_make_org(
                id="new-personal-org", isPersonal=True, slug="myorg-personal-1"
            ),
        )
        self.forget_owner = mocker.patch(
            "backend.api.features.orgs.db.forget_personal_org_owner"
        )

    @pytest.mark.asyncio
    async def test_convert_personal_to_team_org(self):
        from backend.api.features.orgs.db import convert_personal_org

        personal_org = _make_org(isPersonal=True, slug="myorg")
        converted_org = _make_org(isPersonal=False, slug="myorg")

        # find_unique calls: 1) convert check, 2) get_org at end
        self.prisma.organization.find_unique = AsyncMock(
            side_effect=[personal_org, converted_org]
        )
        # User lookup for display name
        self.prisma.user.find_unique = AsyncMock(
            return_value=MagicMock(name="Test User")
        )

        await convert_personal_org(ORG_ID, USER_ID)

        # The old org is flipped inside the new org's transaction, not here.
        self.prisma.organization.update.assert_not_called()
        self.create_personal_org.assert_awaited_once()
        assert self.create_personal_org.await_args.args[0] == USER_ID
        assert self.create_personal_org.await_args.kwargs["replaces_org_id"] == ORG_ID
        self.forget_owner.assert_called_once_with(ORG_ID)

    @pytest.mark.asyncio
    async def test_convert_already_team_org_raises(self):
        from backend.api.features.orgs.db import convert_personal_org

        self.prisma.organization.find_unique = AsyncMock(
            return_value=_make_org(isPersonal=False)
        )

        with pytest.raises(ValueError, match="already a team org"):
            await convert_personal_org(ORG_ID, USER_ID)


class TestOrgDbMembers:
    """Tests for member management in db.py."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.execute_raw = AsyncMock()
        self.prisma.user.find_unique = AsyncMock(return_value=None)
        self.prisma.orginvitation.update_many = AsyncMock()
        self.prisma.orgmember.count = AsyncMock(return_value=0)
        self.prisma.apikey.update_many = AsyncMock(return_value=0)
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        mocker.patch(
            "backend.api.features.orgs.db.transaction",
            _fake_transaction(self.prisma),
        )
        _configure_member_removal_mocks(mocker, self.prisma)

    @pytest.mark.asyncio
    async def test_add_member_auto_joins_default_workspace(self):
        from backend.api.features.orgs.db import add_org_member

        new_member = _make_member(userId=OTHER_USER_ID, user_email="bob@example.com")
        self.prisma.organization.find_first = AsyncMock(return_value=None)
        self.prisma.orgmember.create = AsyncMock(return_value=new_member)
        default_ws = _make_workspace(id="ws-default", isDefault=True)
        self.prisma.team.find_many = AsyncMock(return_value=[default_ws])
        self.prisma.teammember.create = AsyncMock()

        result = await add_org_member(
            org_id=ORG_ID,
            user_id=OTHER_USER_ID,
            is_admin=False,
            invited_by=USER_ID,
        )

        # Org member created
        assert result.user_id == OTHER_USER_ID
        assert result.email == "bob@example.com"

        # Workspace member auto-created for default workspace
        self.prisma.teammember.create.assert_called_once()
        wsm_data = self.prisma.teammember.create.call_args[1]["data"]
        assert wsm_data["teamId"] == "ws-default"
        assert wsm_data["userId"] == OTHER_USER_ID
        assert wsm_data["isBillingManager"] is False

    @pytest.mark.asyncio
    async def test_add_billing_member_marks_default_workspace_billing_only(self):
        from backend.api.features.orgs.db import add_org_member

        self.prisma.orgmember.create = AsyncMock(
            return_value=_make_member(userId=OTHER_USER_ID, isBillingManager=True)
        )
        self.prisma.team.find_many = AsyncMock(
            return_value=[_make_workspace(id="ws-default", isDefault=True)]
        )
        self.prisma.teammember.create = AsyncMock()

        await add_org_member(
            org_id=ORG_ID,
            user_id=OTHER_USER_ID,
            is_billing_manager=True,
        )

        data = self.prisma.teammember.create.call_args.kwargs["data"]
        assert data["isBillingManager"] is True

    @pytest.mark.asyncio
    async def test_add_member_no_default_workspace_skips_ws_join(self):
        from backend.api.features.orgs.db import add_org_member

        new_member = _make_member(userId=OTHER_USER_ID)
        self.prisma.organization.find_first = AsyncMock(return_value=None)
        self.prisma.orgmember.create = AsyncMock(return_value=new_member)
        self.prisma.team.find_many = AsyncMock(return_value=[])
        self.prisma.teammember.create = AsyncMock()

        await add_org_member(org_id=ORG_ID, user_id=OTHER_USER_ID)

        # No workspace member should have been created
        self.prisma.teammember.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_add_member_to_personal_org_adds_the_member(self):
        """Personal organizations take members; their runs bill the owner's
        wallet through the org's billing user."""
        from backend.api.features.orgs.db import add_org_member

        self.prisma.organization.find_first = AsyncMock(
            return_value=_make_org(isPersonal=True)
        )
        self.prisma.orgmember.create = AsyncMock(
            return_value=_make_member(userId=OTHER_USER_ID)
        )
        self.prisma.team.find_many = AsyncMock(return_value=[])
        self.prisma.teammember.create = AsyncMock()

        result = await add_org_member(org_id=ORG_ID, user_id=OTHER_USER_ID)

        assert result.user_id == OTHER_USER_ID
        self.prisma.orgmember.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_remove_member_cascades_workspace_memberships(self):
        from backend.api.features.orgs.member_removal import remove_org_member

        member = _make_member(userId=OTHER_USER_ID, isOwner=False)
        suspended = _make_member(
            userId=OTHER_USER_ID, isOwner=False, status="SUSPENDED"
        )
        self.prisma.orgmember.find_unique = AsyncMock(side_effect=[member, suspended])
        # User has another org — removal allowed
        self.prisma.orgmember.count = AsyncMock(return_value=1)

        ws1 = _make_workspace(id="ws-1")
        ws2 = _make_workspace(id="ws-2")
        self.prisma.team.find_many = AsyncMock(return_value=[ws1, ws2])
        self.prisma.teammember.delete_many = AsyncMock(return_value=1)
        self.prisma.orgmember.delete = AsyncMock()

        await remove_org_member(ORG_ID, OTHER_USER_ID, requesting_user_id=USER_ID)

        self.prisma.teammember.delete_many.assert_awaited_once_with(
            where={
                "teamId": {"in": ["ws-1", "ws-2"]},
                "userId": OTHER_USER_ID,
            }
        )

        # Org membership deleted
        self.prisma.orgmember.delete.assert_called_once()
        invitation_where = self.prisma.orginvitation.update_many.call_args.kwargs[
            "where"
        ]
        assert invitation_where["orgId"] == ORG_ID
        assert {"targetUserId": OTHER_USER_ID} in invitation_where["OR"]
        assert any("email" in identity for identity in invitation_where["OR"])

        # The keys the member made in this org go with it, and only those.
        revoked = self.prisma.apikey.update_many.await_args.kwargs
        assert revoked["where"] == {
            "userId": OTHER_USER_ID,
            "organizationId": ORG_ID,
            "status": {"not": APIKeyStatus.REVOKED},
        }
        assert revoked["data"]["status"] == APIKeyStatus.REVOKED

    @pytest.mark.asyncio
    async def test_remove_owner_raises_value_error(self):
        from backend.api.features.orgs.member_removal import remove_org_member

        owner = _make_member(userId=USER_ID, isOwner=True)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=owner)

        with pytest.raises(ValueError, match="Cannot remove the org owner"):
            await remove_org_member(ORG_ID, USER_ID, requesting_user_id="admin-user")

    @pytest.mark.asyncio
    async def test_remove_member_made_owner_meanwhile_keeps_everything(self):
        """The owner check is repeated by the delete itself."""
        from backend.api.features.orgs.member_removal import remove_org_member

        self.prisma.organization.find_first = AsyncMock(return_value=_make_org())
        member = _make_member(userId=OTHER_USER_ID, isOwner=False)
        self.prisma.orgmember.find_unique = AsyncMock(
            side_effect=[
                member,
                _make_member(userId=OTHER_USER_ID, isOwner=True, status="SUSPENDED"),
            ]
        )
        self.prisma.orgmember.count = AsyncMock(return_value=1)
        self.prisma.orgmember.delete_many = AsyncMock(return_value=0)
        self.prisma.teammember.delete_many = AsyncMock()

        with pytest.raises(ValueError, match="Cannot remove the org owner"):
            await remove_org_member(ORG_ID, OTHER_USER_ID, requesting_user_id=USER_ID)
        self.prisma.teammember.delete_many.assert_not_awaited()
        self.prisma.apikey.update_many.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_remove_nonexistent_member_raises_not_found(self):
        from backend.api.features.orgs.member_removal import remove_org_member

        self.prisma.orgmember.find_unique = AsyncMock(return_value=None)

        with pytest.raises(NotFoundError):
            await remove_org_member(ORG_ID, "ghost-user", requesting_user_id=USER_ID)

    @pytest.mark.asyncio
    async def test_update_owner_role_raises_value_error(self):
        from backend.api.features.orgs.db import update_org_member

        owner = _make_member(userId=USER_ID, isOwner=True)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=owner)

        with pytest.raises(ValueError, match="Cannot change the owner's role"):
            await update_org_member(
                ORG_ID, USER_ID, is_admin=False, is_billing_manager=None
            )

    @pytest.mark.asyncio
    async def test_update_member_not_found_raises(self):
        from backend.api.features.orgs.db import update_org_member

        self.prisma.orgmember.find_unique = AsyncMock(return_value=None)

        with pytest.raises(NotFoundError):
            await update_org_member(
                ORG_ID, "ghost", is_admin=True, is_billing_manager=None
            )


class TestOrgDbTransferOwnership:
    """Tests for transfer_ownership in db.py."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        _configure_mock_client_tx(self.prisma)
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        self.mirror = mocker.patch.object(
            general_team, "mirror_org_roles", new=AsyncMock()
        )
        self.prisma.orgmember.find_unique = AsyncMock(
            side_effect=[
                _make_member(userId=USER_ID, isOwner=True),
                _make_member(userId=OTHER_USER_ID, isOwner=False),
            ]
        )
        tx_context = MagicMock()
        tx_context.__aenter__ = AsyncMock(return_value=self.prisma)
        tx_context.__aexit__ = AsyncMock(return_value=False)
        self.prisma.tx.return_value = tx_context
        self.prisma.execute_raw = AsyncMock()
        self.execute_raw = mocker.patch(
            "backend.api.features.orgs.db.execute_raw_with_schema",
            new_callable=AsyncMock,
            return_value=2,
        )
        self.prisma.organization.find_unique = AsyncMock(
            return_value=_make_org(isPersonal=False)
        )

    @pytest.mark.asyncio
    async def test_transfer_releases_only_a_held_ownership_then_promotes(self):
        from backend.api.features.orgs.db import transfer_ownership

        await transfer_ownership(ORG_ID, USER_ID, OTHER_USER_ID)

        # The transaction first takes both owners' account locks, in id order.
        locks = [call.args[1:] for call in self.prisma.execute_raw.await_args_list]
        assert locks == [
            (),
            *sorted(
                [(f"org-memberships:{USER_ID}",), (f"org-memberships:{OTHER_USER_ID}",)]
            ),
        ]
        # Then it locks the org. In the same transaction the held ownership is
        # released, the old owner staying an admin, and the new owner promoted,
        # in that order, so the one-owner index never holds two owners.
        assert self.execute_raw.await_count == 3
        release, promote = self.execute_raw.await_args_list[1:]
        assert '"isOwner" = false, "isAdmin" = true' in release.args[0]
        assert '"isOwner" = true' in release.args[0]
        assert release.args[1:] == (ORG_ID, OTHER_USER_ID)
        assert '"isOwner" = true, "isAdmin" = true' in promote.args[0]
        assert promote.args[1:] == (ORG_ID, OTHER_USER_ID)
        assert release.kwargs["client"] is promote.kwargs["client"] is self.prisma
        # Both hold their new roles in the default team, in the same
        # transaction and one statement.
        assert [call.args for call in self.mirror.await_args_list] == [
            (self.prisma, ORG_ID, [USER_ID, OTHER_USER_ID]),
        ]

    @pytest.mark.asyncio
    async def test_transfer_to_non_member_raises(self):
        from backend.api.features.orgs.db import transfer_ownership

        self.prisma.orgmember.find_unique = AsyncMock(
            side_effect=[_make_member(userId=USER_ID, isOwner=True), None]
        )

        with pytest.raises(NotFoundError, match="not a member"):
            await transfer_ownership(ORG_ID, USER_ID, "stranger")

    @pytest.mark.asyncio
    async def test_transfer_by_a_non_owner_promotes_no_one(self):
        from backend.api.features.orgs.db import transfer_ownership

        self.prisma.orgmember.find_unique = AsyncMock(
            return_value=_make_member(userId=USER_ID, isOwner=False)
        )

        with pytest.raises(ValueError, match="not the org owner"):
            await transfer_ownership(ORG_ID, USER_ID, OTHER_USER_ID)
        assert self.execute_raw.await_count == 1

    @pytest.mark.asyncio
    async def test_personal_org_ownership_cannot_be_transferred(self):
        from backend.api.features.orgs.db import transfer_ownership

        self.prisma.organization.find_unique = AsyncMock(
            return_value=_make_org(isPersonal=True)
        )

        with pytest.raises(ValueError, match="personal organization"):
            await transfer_ownership(ORG_ID, USER_ID, OTHER_USER_ID)

        self.prisma.orgmember.find_unique.assert_not_called()


class TestOrgDbAliases:
    """Tests for alias operations in db.py."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        _configure_mock_client_tx(self.prisma)
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)

    @pytest.mark.asyncio
    async def test_create_alias_duplicate_raises(self):
        from backend.api.features.orgs.db import create_org_alias

        self.prisma.organization.find_unique = AsyncMock(
            side_effect=[_make_org(), None]
        )
        self.prisma.organizationalias.find_unique = AsyncMock(
            return_value=MagicMock(aliasSlug="existing-alias")
        )

        with pytest.raises(ValueError, match="already used as an alias"):
            await create_org_alias(ORG_ID, "existing-alias", USER_ID)

    @pytest.mark.asyncio
    async def test_create_alias_slug_taken_by_org_raises(self):
        from backend.api.features.orgs.db import create_org_alias

        self.prisma.organization.find_unique = AsyncMock(
            side_effect=[_make_org(), _make_org(slug="org-slug")]
        )

        with pytest.raises(ValueError, match="already used by an organization"):
            await create_org_alias(ORG_ID, "org-slug", USER_ID)

    @pytest.mark.asyncio
    async def test_create_alias_success(self):
        from backend.api.features.orgs.db import create_org_alias

        self.prisma.organization.find_unique = AsyncMock(
            side_effect=[_make_org(), None]
        )
        self.prisma.organizationalias.find_unique = AsyncMock(return_value=None)
        alias_mock = MagicMock()
        alias_mock.id = "alias-1"
        alias_mock.aliasSlug = "my-alias"
        alias_mock.aliasType = "MANUAL"
        alias_mock.createdAt = FIXED_NOW
        self.prisma.organizationalias.create = AsyncMock(return_value=alias_mock)

        result = await create_org_alias(ORG_ID, "my-alias", USER_ID)
        assert result.alias_slug == "my-alias"
        assert result.alias_type == "MANUAL"

    @pytest.mark.asyncio
    async def test_list_aliases_filters_removed(self):
        from backend.api.features.orgs.db import list_org_aliases

        a1 = MagicMock(
            id="a1", aliasSlug="old-name", aliasType="RENAME", createdAt=FIXED_NOW
        )
        self.prisma.organizationalias.find_many = AsyncMock(return_value=[a1])

        result = await list_org_aliases(ORG_ID)

        assert len(result) == 1
        assert result[0].alias_slug == "old-name"

        # Verify the query filters by removedAt=None
        find_call = self.prisma.organizationalias.find_many.call_args
        assert find_call[1]["where"]["removedAt"] is None


# ═══════════════════════════════════════════════════════════════════════════════
# 1b. ORG ROUTES  (routes.py) -- HTTP-level tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestOrgRoutes:
    """HTTP-level tests for org routes including security checks."""

    @pytest.fixture(autouse=True)
    def _setup(self, mocker, mock_jwt_user):
        from backend.api.features.orgs.routes import router as org_router

        self.app = fastapi.FastAPI()
        self.app.include_router(org_router, prefix="/orgs")

        from autogpt_libs.auth.jwt_utils import get_jwt_payload

        self.app.dependency_overrides[get_jwt_payload] = mock_jwt_user[
            "get_jwt_payload"
        ]
        self._user_id = mock_jwt_user["user_id"]

        # Mock the db module
        self.mock_db = mocker.patch("backend.api.features.orgs.routes.org_db")

        self.client = fastapi.testclient.TestClient(self.app)
        yield
        self.app.dependency_overrides.clear()

    def test_create_org_returns_200(self):
        from backend.api.features.orgs.model import OrgResponse

        self.mock_db.create_org = AsyncMock(
            return_value=OrgResponse(
                id=ORG_ID,
                name="Acme",
                slug="acme",
                avatar_url=None,
                description=None,
                is_personal=False,
                member_count=1,
                created_at=FIXED_NOW,
            )
        )

        resp = self.client.post(
            "/orgs",
            json={"name": "Acme", "slug": "acme"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["slug"] == "acme"
        assert data["is_personal"] is False

    def test_write_route_rejects_mismatched_org_id(self):
        """SECURITY: _verify_org_path blocks when ctx.org_id != path org_id."""
        from backend.api.features.orgs.routes import _verify_org_path

        ctx = _owner_ctx(org_id="org-A", user_id=self._user_id)
        with pytest.raises(fastapi.HTTPException) as exc_info:
            _verify_org_path(ctx, "org-B")

        assert exc_info.value.status_code == 403
        assert "Not a member" in exc_info.value.detail

    def test_write_route_accepts_matching_org_id(self):
        """_verify_org_path passes silently when ctx.org_id matches."""
        from backend.api.features.orgs.routes import _verify_org_path

        ctx = _owner_ctx(org_id="org-A", user_id=self._user_id)
        # Should not raise
        _verify_org_path(ctx, "org-A")

    def test_get_org_mismatched_ctx_returns_403(self):
        """GET /orgs/{org_id} also checks ctx.org_id matches via inline check."""
        from backend.api.features.orgs.routes import get_org

        wrong_ctx = _member_ctx(org_id="org-X")

        # The route handler directly checks ctx.org_id != org_id
        with pytest.raises(fastapi.HTTPException) as exc_info:
            # Call the async handler synchronously using run
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                get_org(org_id="org-Y", ctx=wrong_ctx)
            )

        assert exc_info.value.status_code == 403

    def test_billing_manager_can_read_org_members_and_aliases(self):
        from autogpt_libs.auth import get_request_context

        from backend.api.features.orgs.model import OrgResponse

        self.app.dependency_overrides[get_request_context] = lambda: _billing_ctx(
            user_id=self._user_id
        )
        self.mock_db.get_org = AsyncMock(
            return_value=OrgResponse(
                id=ORG_ID,
                name="Acme",
                slug="acme",
                avatar_url=None,
                description=None,
                is_personal=False,
                member_count=1,
                created_at=FIXED_NOW,
            )
        )
        self.mock_db.list_org_members = AsyncMock(return_value=[])
        self.mock_db.list_org_aliases = AsyncMock(return_value=[])

        assert self.client.get(f"/orgs/{ORG_ID}").status_code == 200
        assert self.client.get(f"/orgs/{ORG_ID}/members").status_code == 200
        assert self.client.get(f"/orgs/{ORG_ID}/aliases").status_code == 200


class TestOrgAvatarUpload:
    """HTTP-level tests for POST /orgs/{org_id}/avatar.

    Storage (store_media.upload_media) and the DB layer are mocked; the
    permission gate runs for real against an overridden RequestContext.
    """

    PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

    @pytest.fixture(autouse=True)
    def _setup(self, mocker):
        from backend.api.features.orgs.routes import router as org_router

        self.app = fastapi.FastAPI()
        self.app.include_router(org_router, prefix="/orgs")
        self.mocker = mocker

        self.mock_db = mocker.patch("backend.api.features.orgs.routes.org_db")
        self.mock_upload = mocker.patch(
            "backend.api.features.orgs.routes.store_media.upload_media",
            new_callable=AsyncMock,
            return_value=(
                f"https://storage.googleapis.com/bucket/orgs/{ORG_ID}/images/av.png"
            ),
        )

        self.client = fastapi.testclient.TestClient(self.app)
        yield
        self.app.dependency_overrides.clear()

    def _authenticate_as(self, ctx):
        from autogpt_libs.auth import get_request_context, get_user_id
        from autogpt_libs.auth.permissions import check_org_permission

        from backend.api.features.orgs import routes

        self.app.dependency_overrides[get_request_context] = lambda: ctx
        self.app.dependency_overrides[get_user_id] = lambda: ctx.user_id

        @asynccontextmanager
        async def scoped_access(user_id, org_id, action):
            yield (
                user_id == ctx.user_id
                and org_id == ctx.org_id
                and check_org_permission(ctx, action)
            )

        self.mocker.patch.object(routes, "live_org_permission_barrier", scoped_access)
        self._live_context_is(ctx)

    def _live_context_is(self, live_ctx):
        """What the upload's live check reads of the caller: *live_ctx*, or
        None for a membership that is gone."""
        from backend.api.features.orgs import routes

        @asynccontextmanager
        async def live_context(*_args, **_kwargs):
            yield live_ctx

        self.mocker.patch.object(routes, "live_org_context_barrier", live_context)

    def _authenticate_user(self):
        from autogpt_libs.auth import get_request_context, get_user_id

        from backend.api.features.orgs import routes

        self.app.dependency_overrides[get_request_context] = lambda: _member_ctx(
            org_id="personal-org", user_id=USER_ID
        )
        self.app.dependency_overrides[get_user_id] = lambda: USER_ID

        @asynccontextmanager
        async def target_membership(*_args, **_kwargs):
            yield True

        self.mocker.patch.object(
            routes, "live_org_permission_barrier", target_membership
        )

    def _post_avatar(
        self,
        org_id=ORG_ID,
        filename="logo.png",
        content=None,
        content_type="image/png",
    ):
        return self.client.post(
            f"/orgs/{org_id}/avatar",
            files={"file": (filename, content or self.PNG_BYTES, content_type)},
        )

    def test_admin_upload_persists_and_returns_avatar_url(self):
        from backend.api.features.orgs.model import OrgResponse

        expected_url = self.mock_upload.return_value
        self.mock_db.update_org = AsyncMock(
            return_value=OrgResponse(
                id=ORG_ID,
                name="Acme",
                slug="acme",
                avatar_url=expected_url,
                description=None,
                is_personal=False,
                member_count=1,
                created_at=FIXED_NOW,
            )
        )
        self._authenticate_as(_owner_ctx())

        resp = self._post_avatar()

        assert resp.status_code == 200
        assert resp.json()["avatar_url"] == expected_url

        # Storage path is scoped to the verified org id server-side
        upload_kwargs = self.mock_upload.call_args.kwargs
        assert upload_kwargs["organization_id"] == ORG_ID
        assert upload_kwargs["user_id"] == USER_ID

        # URL persisted on the org via the structured update model
        org_id_arg, update_data = self.mock_db.update_org.call_args.args
        assert org_id_arg == ORG_ID
        assert update_data.avatar_url == expected_url

    def test_an_avatar_over_5_mb_is_refused_before_it_is_stored(self):
        self._authenticate_as(_owner_ctx())

        resp = self._post_avatar(content=self.PNG_BYTES + b"\x00" * (5 * 1024 * 1024))

        assert resp.status_code == 413
        self.mock_upload.assert_not_awaited()

    def test_plain_member_upload_returns_403(self):
        self._authenticate_as(_member_ctx())

        resp = self._post_avatar()

        assert resp.status_code == 403
        assert "Missing org permission" in resp.json()["detail"]
        self.mock_upload.assert_not_called()

    @pytest.mark.parametrize(
        "live_ctx, detail",
        [
            (None, "Organization access was revoked"),
            (_member_ctx(user_id=USER_ID), ORG_ROLE_REFUSAL),
        ],
        ids=["membership-gone", "role-lacks-it"],
    )
    def test_an_upload_refused_live_says_whether_access_or_the_role_refused(
        self, live_ctx, detail
    ):
        """The request's own check passed as the owner; by the live check
        they have left, or are a plain member now, and are told which."""
        self._authenticate_as(_owner_ctx())
        self._live_context_is(live_ctx)

        resp = self._post_avatar()

        assert (resp.status_code, resp.json()["detail"]) == (403, detail)
        self.mock_upload.assert_not_called()

    def test_upload_targeting_org_outside_context_returns_403(self):
        """Admin of org-other cannot upload an avatar for ORG_ID via the path."""
        self._authenticate_as(_owner_ctx(org_id="org-other"))

        resp = self._post_avatar(org_id=ORG_ID)

        assert resp.status_code == 403
        assert "Not a member" in resp.json()["detail"]
        self.mock_upload.assert_not_called()

    def test_non_image_content_type_returns_400(self):
        self._authenticate_as(_owner_ctx())

        resp = self._post_avatar(
            filename="notes.txt", content=b"hello", content_type="text/plain"
        )

        assert resp.status_code == 400
        assert "must be an image" in resp.json()["detail"]
        self.mock_upload.assert_not_called()

    def test_image_content_type_with_disallowed_extension_returns_400(self):
        """image/* content type with an extension outside the allowlist (e.g.
        .svg) is rejected before any storage call."""
        self._authenticate_as(_owner_ctx())

        resp = self._post_avatar(filename="sneaky.svg")

        assert resp.status_code == 400
        assert "extension" in resp.json()["detail"]
        self.mock_upload.assert_not_called()

    def test_image_content_type_must_match_extension(self):
        self._authenticate_as(_owner_ctx())

        resp = self._post_avatar(filename="logo.png", content_type="image/jpeg")

        assert resp.status_code == 400
        assert "does not match" in resp.json()["detail"]
        self.mock_upload.assert_not_called()

    def test_oversized_upload_returns_400_and_persists_nothing(self):
        from backend.api.features.store import exceptions as store_exceptions

        self.mock_upload.side_effect = store_exceptions.FileSizeTooLargeError(
            "File too large. Maximum size is 50MB"
        )
        self._authenticate_as(_owner_ctx())

        resp = self._post_avatar()

        assert resp.status_code == 400
        assert "too large" in resp.json()["detail"].lower()
        self.mock_db.update_org.assert_not_called()

    def test_org_response_carries_avatar_url(self):
        from backend.api.features.orgs.model import OrgResponse

        # Written out, as existing rows hold it: a new format for uploads must
        # keep giving these out.
        uploaded = f"/api/orgs/{ORG_ID}/avatar/logo.png"
        org = _make_org(id=ORG_ID, avatarUrl=uploaded)

        model = OrgResponse.from_db(org, member_count=3)

        assert model.avatar_url == uploaded

    @pytest.mark.parametrize(
        "address",
        [
            None,
            "",
            "https://cdn.example.com/logo.png",
            "//cdn.example.com/logo.png",
            f"https://cdn.example.com/api/orgs/{ORG_ID}/avatar/logo.png",
            "/api/orgs/another-org/avatar/logo.png",
            f"/api/orgs/{ORG_ID}/avatar/",
            f"/api/orgs/{ORG_ID}/avatar/..",
            f"/api/orgs/{ORG_ID}/avatar/%2E%2E",
            f"/api/orgs/{ORG_ID}/avatar/../members",
            f"/api/orgs/{ORG_ID}/avatar/a\\b.png",
            f"/api/orgs/{ORG_ID}/avatar/a%2Fb.png",
            f"/api/orgs/{ORG_ID}/avatar/logo.png?size=1",
        ],
    )
    def test_org_response_leaves_out_an_address_that_is_no_upload(
        self, address: str | None
    ):
        from backend.api.features.orgs.model import OrgResponse

        org = _make_org(id=ORG_ID, avatarUrl=address)

        assert OrgResponse.from_db(org, member_count=3).avatar_url is None

    def test_member_can_read_local_avatar(self, tmp_path, mocker):
        avatar = tmp_path / "orgs" / ORG_ID / "images" / "avatar.png"
        avatar.parent.mkdir(parents=True)
        avatar.write_bytes(self.PNG_BYTES)
        mocker.patch(
            "backend.api.features.orgs.routes.store_media.get_local_media_root",
            return_value=str(tmp_path),
        )
        self._authenticate_user()

        resp = self.client.get(f"/orgs/{ORG_ID}/avatar/avatar.png")

        assert resp.status_code == 200
        assert resp.content == self.PNG_BYTES
        assert resp.headers["content-type"] == "image/png"

    def test_non_member_cannot_read_local_avatar(self):
        self._authenticate_as(_member_ctx(org_id="org-other"))

        resp = self.client.get(f"/orgs/{ORG_ID}/avatar/avatar.png")

        assert resp.status_code == 403

    def test_unauthenticated_user_cannot_read_local_avatar(self):
        resp = self.client.get(f"/orgs/{ORG_ID}/avatar/avatar.png")

        assert resp.status_code == 401

    def test_missing_local_avatar_returns_404(self, tmp_path, mocker):
        mocker.patch(
            "backend.api.features.orgs.routes.store_media.get_local_media_root",
            return_value=str(tmp_path),
        )
        self._authenticate_user()

        resp = self.client.get(f"/orgs/{ORG_ID}/avatar/missing.png")

        assert resp.status_code == 404

    def test_disallowed_local_avatar_extension_returns_404(self):
        self.mock_db.is_org_member = AsyncMock(return_value=True)
        self._authenticate_user()

        resp = self.client.get(f"/orgs/{ORG_ID}/avatar/avatar.svg")

        assert resp.status_code == 404


# ═══════════════════════════════════════════════════════════════════════════════
# 2. WORKSPACE CRUD (team_db.py)
# ═══════════════════════════════════════════════════════════════════════════════


class TestWorkspaceDbCreate:
    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        _configure_mock_client_tx(self.prisma)
        self.prisma.execute_raw = AsyncMock()
        self.prisma.team.count = AsyncMock(return_value=0)
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)
        mocker.patch(
            "backend.api.features.orgs.team_db.transaction",
            _fake_transaction(self.prisma),
        )

    @pytest.mark.asyncio
    async def test_create_team_creator_becomes_admin(self):
        from backend.api.features.orgs.team_db import create_team

        ws = _make_workspace(id="ws-new", isDefault=False)
        self.prisma.execute_raw = AsyncMock(return_value=1)
        self.prisma.orgmember.find_first = AsyncMock(return_value=_make_member())
        self.prisma.team.create = AsyncMock(return_value=ws)
        self.prisma.teammember.create = AsyncMock(
            return_value=_make_ws_member(workspaceId="ws-new", isAdmin=True)
        )

        result = await create_team(org_id=ORG_ID, name="Dev", user_id=USER_ID)

        assert result.name == "Default"  # from mock
        assert result.member_count == 1
        # The creator's answer is the team as their list shows it.
        assert (result.is_member, result.is_team_admin) == (True, True)
        assert result.last_used_at == FIXED_NOW

        # Verify creator is marked as admin
        wsm_data = self.prisma.teammember.create.call_args[1]["data"]
        assert wsm_data["isAdmin"] is True
        assert wsm_data["userId"] == USER_ID
        assert wsm_data["status"] == "ACTIVE"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", ["Finance", "General"])
    async def test_a_billing_manager_may_not_create_a_team(self, name: str):
        """Refused for want of the permission, before any word on the name: a
        team called General too."""
        from backend.api.features.orgs.team_db import create_team

        self.prisma.orgmember.find_first = AsyncMock(
            return_value=_make_member(isBillingManager=True)
        )
        self.prisma.team.create = AsyncMock()

        with pytest.raises(
            NotAuthorizedError, match="^Team creation access was revoked$"
        ):
            await create_team(
                org_id=ORG_ID,
                name=name,
                user_id=USER_ID,
                require_live_permission=True,
            )

        self.prisma.team.create.assert_not_awaited()


class TestWorkspaceDbJoinLeave:
    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        _configure_mock_client_tx(self.prisma)
        self.prisma.execute_raw = AsyncMock()
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.apikey.update_many = AsyncMock(return_value=0)
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)
        _configure_team_removal_mocks(mocker, self.prisma)

    @pytest.mark.asyncio
    async def test_join_open_workspace_success(self):
        from backend.api.features.orgs.team_db import join_team

        open_ws = _make_workspace(joinPolicy="OPEN", isDefault=False)
        self.prisma.team.find_unique = AsyncMock(return_value=open_ws)
        # User is an org member
        self.prisma.orgmember.find_unique = AsyncMock(
            return_value=_make_member(userId=OTHER_USER_ID)
        )
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.teammember.create = AsyncMock()
        _answer_writes_as_the_list(
            self.prisma, _make_ws_member(userId=OTHER_USER_ID), member_count=2
        )

        result = await join_team(WS_ID, OTHER_USER_ID, ORG_ID)

        assert result.id == WS_ID
        self.prisma.teammember.create.assert_called_once()
        create_data = self.prisma.teammember.create.call_args[1]["data"]
        assert create_data["userId"] == OTHER_USER_ID
        # The joiner's answer is the team as their list shows it.
        assert (result.is_member, result.member_count) == (True, 2)
        assert result.last_used_at == FIXED_NOW

    @pytest.mark.asyncio
    async def test_join_open_workspace_already_member_is_idempotent(self):
        from backend.api.features.orgs.team_db import join_team

        open_ws = _make_workspace(joinPolicy="OPEN")
        self.prisma.team.find_unique = AsyncMock(return_value=open_ws)
        # User is an org member
        self.prisma.orgmember.find_unique = AsyncMock(
            return_value=_make_member(userId=USER_ID)
        )
        self.prisma.teammember.find_unique = AsyncMock(return_value=_make_ws_member())
        _answer_writes_as_the_list(self.prisma, _make_ws_member())

        await join_team(WS_ID, USER_ID, ORG_ID)

        # Should return workspace without creating a duplicate member
        self.prisma.teammember.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_join_private_workspace_raises(self):
        from backend.api.features.orgs.team_db import join_team

        private_ws = _make_workspace(joinPolicy="PRIVATE")
        self.prisma.team.find_unique = AsyncMock(return_value=private_ws)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=_make_member())

        with pytest.raises(ValueError, match="Cannot self-join a PRIVATE"):
            await join_team(WS_ID, OTHER_USER_ID, ORG_ID)

    @pytest.mark.asyncio
    async def test_join_team_wrong_org_raises(self):
        from backend.api.features.orgs.team_db import join_team

        ws = _make_workspace(orgId="other-org")
        self.prisma.team.find_unique = AsyncMock(return_value=ws)

        with pytest.raises(ValueError, match="does not belong"):
            await join_team(WS_ID, USER_ID, ORG_ID)

    @pytest.mark.asyncio
    async def test_leave_default_workspace_raises(self):
        from backend.api.features.orgs.member_removal import leave_team

        default_ws = _make_workspace(isDefault=True)
        self.prisma.team.find_unique = AsyncMock(return_value=default_ws)
        self.prisma.organization.find_unique = AsyncMock(
            return_value=MagicMock(isPersonal=False)
        )

        with pytest.raises(ValueError, match="Leave the organization instead"):
            await leave_team(WS_ID, USER_ID, ORG_ID)

    @pytest.mark.asyncio
    async def test_leave_non_default_workspace_success(self):
        from backend.api.features.orgs.member_removal import leave_team

        ws = _make_workspace(isDefault=False)
        self.prisma.team.find_unique = AsyncMock(return_value=ws)
        member = _make_ws_member(userId=USER_ID)
        suspended = _make_ws_member(userId=USER_ID, status="SUSPENDED")
        self.prisma.teammember.find_unique = AsyncMock(side_effect=[member, suspended])

        await leave_team(WS_ID, USER_ID, ORG_ID)

        self.prisma.teammember.delete.assert_awaited_once()


class TestWorkspaceDbDelete:
    # What removing a Team row deletes through its foreign keys.
    CASCADED = ("TeamMember", "TeamInvite", "APIKey", "IntegrationCredential")

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.apikey.update_many = AsyncMock(return_value=0)
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)
        tx = MagicMock()
        tx.__aenter__ = AsyncMock(return_value=self.prisma)
        tx.__aexit__ = AsyncMock(return_value=False)
        self.prisma.tx.return_value = tx
        self.prisma.execute_raw = AsyncMock(return_value=1)
        for name in (
            "teammember",
            "teaminvite",
            "apikey",
            "integrationcredential",
            "expertcredential",
        ):
            getattr(self.prisma, name).delete_many = AsyncMock(return_value=0)
        self.prisma.apikey.update_many = AsyncMock(return_value=0)
        self.prisma.teammember.find_many = AsyncMock(return_value=[])

    @pytest.mark.asyncio
    async def test_delete_default_workspace_raises(self):
        from backend.api.features.orgs.team_db import delete_team

        default_ws = _make_workspace(isDefault=True)
        self.prisma.team.find_unique = AsyncMock(return_value=default_ws)

        with pytest.raises(ValueError, match="Cannot delete the default"):
            await delete_team(WS_ID)

    @pytest.mark.asyncio
    async def test_delete_archives_the_workspace(self):
        from backend.api.features.orgs.team_db import delete_team

        ws = _make_workspace(name="Research", isDefault=False)
        self.prisma.team.find_unique = AsyncMock(return_value=ws)
        self.prisma.team.update = AsyncMock()
        self.prisma.expert.find_many = AsyncMock(return_value=[])

        await delete_team(WS_ID)

        self.prisma.team.update.assert_awaited_once()
        update = self.prisma.team.update.await_args.kwargs
        assert update["where"] == {"id": WS_ID}
        assert update["data"]["archivedAt"] is not None
        assert update["data"]["slug"] is None

    def test_the_archive_removes_every_cascade_of_a_delete(self):
        schema = (Path(__file__).parents[4] / "schema.prisma").read_text()
        cascading = {
            model
            for model, body in re.findall(
                r"^model (\w+) \{(.*?)^\}", schema, re.M | re.S
            )
            if re.search(
                r"^\s*\w+\s+Team\??\s+@relation\([^)]*onDelete: Cascade", body, re.M
            )
        }

        assert cascading == set(self.CASCADED)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "call, error",
        [
            (lambda db: db.get_team(WS_ID, expected_org_id=ORG_ID), NotFoundError),
            (lambda db: db.delete_team(WS_ID), NotFoundError),
            (lambda db: db.join_team(WS_ID, OTHER_USER_ID, ORG_ID), NotFoundError),
            (
                lambda db: member_removal.leave_team(WS_ID, OTHER_USER_ID),
                NotFoundError,
            ),
            (lambda db: db.add_team_member(WS_ID, OTHER_USER_ID, ORG_ID), ValueError),
        ],
    )
    async def test_a_deleted_workspace_is_not_found(self, call, error):
        from backend.api.features.orgs import team_db

        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(isDefault=False, archivedAt=FIXED_NOW)
        )

        with pytest.raises(error):
            await call(team_db)

        self.prisma.teammember.create.assert_not_called()
        self.prisma.team.update.assert_not_called()

    @pytest.mark.asyncio
    async def test_delete_team_not_found_raises(self):
        from backend.api.features.orgs.team_db import delete_team

        self.prisma.team.find_unique = AsyncMock(return_value=None)

        with pytest.raises(NotFoundError):
            await delete_team("nonexistent-ws")


class TestWorkspaceDbGetWorkspace:
    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)

    @pytest.mark.asyncio
    async def test_get_team_wrong_org_raises(self):
        from backend.api.features.orgs.team_db import get_team

        ws = _make_workspace(orgId="org-real")
        self.prisma.team.find_unique = AsyncMock(return_value=ws)

        with pytest.raises(NotFoundError, match="not found in org"):
            await get_team(WS_ID, expected_org_id="org-wrong")

    @pytest.mark.asyncio
    async def test_get_team_correct_org_success(self):
        from backend.api.features.orgs.team_db import get_team

        ws = _make_workspace(orgId=ORG_ID)
        self.prisma.team.find_unique = AsyncMock(return_value=ws)

        result = await get_team(WS_ID, expected_org_id=ORG_ID)
        assert result.id == WS_ID
        assert result.org_id == ORG_ID

    @pytest.mark.asyncio
    async def test_get_team_no_org_check_success(self):
        from backend.api.features.orgs.team_db import get_team

        ws = _make_workspace(orgId="any-org")
        self.prisma.team.find_unique = AsyncMock(return_value=ws)

        result = await get_team(WS_ID)
        assert result.id == WS_ID


class TestWorkspaceDbMembers:
    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)
        tx = MagicMock()
        tx.__aenter__ = AsyncMock(return_value=self.prisma)
        tx.__aexit__ = AsyncMock(return_value=False)
        self.prisma.tx.return_value = tx
        _configure_membership_lock(mocker)
        mocker.patch(
            "backend.api.features.orgs.team_db.execute_raw_with_schema",
            new_callable=AsyncMock,
            return_value=1,
        )

    @pytest.mark.asyncio
    async def test_add_team_member_requires_org_membership(self):
        from backend.api.features.orgs.team_db import add_team_member

        # An ordinary team in the org: nobody is added to the default one
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(orgId=ORG_ID, isDefault=False)
        )
        self.prisma.orgmember.find_unique = AsyncMock(return_value=None)

        with pytest.raises(
            ValueError, match="not an active member of the organization"
        ):
            await add_team_member(
                ws_id=WS_ID,
                user_id="outsider",
                org_id=ORG_ID,
            )

    @pytest.mark.asyncio
    async def test_add_team_member_success(self):
        from backend.api.features.orgs.team_db import add_team_member

        # An ordinary team in the org: nobody is added to the default one
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(orgId=ORG_ID, isDefault=False)
        )
        org_mem = _make_member(userId=OTHER_USER_ID)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=org_mem)
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        ws_mem = _make_ws_member(
            userId=OTHER_USER_ID,
            isAdmin=True,
            user_email="bob@example.com",
        )
        self.prisma.teammember.create = AsyncMock(return_value=ws_mem)

        result = await add_team_member(
            ws_id=WS_ID,
            user_id=OTHER_USER_ID,
            org_id=ORG_ID,
            is_admin=True,
        )

        assert result.user_id == OTHER_USER_ID
        assert result.is_admin is True

    @pytest.mark.asyncio
    async def test_list_team_members_returns_active_only(self):
        from backend.api.features.orgs.team_db import list_team_members

        m1 = _make_ws_member(userId="u1", user_email="a@example.com", user_name="A")
        m2 = _make_ws_member(userId="u2", user_email="b@example.com", user_name="B")
        self.prisma.teammember.find_many = AsyncMock(return_value=[m1, m2])

        result = await list_team_members(WS_ID)

        assert len(result) == 2
        # Verify the query filters for active status
        find_call = self.prisma.teammember.find_many.call_args
        assert find_call[1]["where"]["status"] == "ACTIVE"


# ═══════════════════════════════════════════════════════════════════════════════
# 2b. WORKSPACE ROUTES -- HTTP-level tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestWorkspaceRoutes:
    """Route-level security tests for workspace endpoints.

    Since the route handlers use inline `ctx.org_id != org_id` checks,
    we test the handlers directly rather than fighting with nested
    FastAPI Security dependency overrides.
    """

    def test_list_teams_wrong_org_returns_403(self):
        """list_teams raises 403 when ctx.org_id != path org_id."""
        from backend.api.features.orgs.team_routes import list_teams

        ctx = _member_ctx(org_id="org-X")

        with pytest.raises(fastapi.HTTPException) as exc_info:
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                list_teams(org_id="org-Y", ctx=ctx)
            )

        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_billing_manager_can_list_visible_teams(self, mocker):
        from backend.api.features.orgs import team_routes

        ctx = _billing_ctx()

        @asynccontextmanager
        async def live_context(*_args, **_kwargs):
            yield ctx

        mocker.patch.object(team_routes, "live_org_context_barrier", live_context)
        list_visible = mocker.patch.object(
            team_routes.team_db,
            "list_teams",
            new_callable=AsyncMock,
            return_value=[],
        )

        assert await team_routes.list_teams(ORG_ID, ctx) == []
        list_visible.assert_awaited_once_with(
            ORG_ID,
            ctx.user_id,
            can_manage_workspaces=False,
            detail_for=None,
        )

    def test_list_team_members_requires_org_membership(self, mocker):
        """list_members raises 403 when ctx.org_id != path org_id."""
        from backend.api.features.orgs.team_routes import list_members

        ctx = _member_ctx(org_id="org-mine")

        with pytest.raises(fastapi.HTTPException) as exc_info:
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                list_members(org_id="org-different", ws_id=WS_ID, ctx=ctx)
            )

        assert exc_info.value.status_code == 403

    def test_get_team_wrong_org_returns_403(self):
        """get_team raises 403 when ctx.org_id != path org_id."""
        from backend.api.features.orgs.team_routes import get_team

        ctx = _member_ctx(org_id="org-A")

        with pytest.raises(fastapi.HTTPException) as exc_info:
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                get_team(org_id="org-B", ws_id=WS_ID, ctx=ctx)
            )

        assert exc_info.value.status_code == 403

    def test_delete_team_wrong_org_returns_403(self):
        """delete_team must reject when the caller's active org differs from
        the path org. Regression: the route previously lacked this guard, so
        an owner/admin of org A could delete a workspace in org B — the
        MANAGE_WORKSPACES permission only proves admin of the *active* org."""
        from backend.api.features.orgs.team_routes import delete_team

        ctx = _member_ctx(org_id="org-A")

        with pytest.raises(fastapi.HTTPException) as exc_info:
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                delete_team(org_id="org-B", ws_id=WS_ID, ctx=ctx)
            )

        assert exc_info.value.status_code == 403


class TestWorkspaceRouteValueErrorsBecome400:
    """team_db raises ValueError for user-triggerable rejections; the mutating
    route handlers must surface those as HTTP 400s carrying the db-layer message
    as the detail, not as generic 500s. Handlers are called directly (matching
    TestWorkspaceRoutes) so the route-level translation is exercised without
    fighting nested FastAPI Security dependency overrides."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)
        _configure_team_removal_mocks(mocker, self.prisma)

    @pytest.mark.asyncio
    async def test_delete_default_team_returns_400_with_detail(self):
        from backend.api.features.orgs.team_routes import delete_team

        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(isDefault=True, orgId=ORG_ID)
        )
        ctx = _owner_ctx(org_id=ORG_ID)

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await delete_team(org_id=ORG_ID, ws_id=WS_ID, ctx=ctx)

        assert exc_info.value.status_code == 400
        assert exc_info.value.detail == "Cannot delete the default workspace"

    @pytest.mark.asyncio
    async def test_update_default_team_join_policy_returns_400(self):
        from backend.api.features.orgs.team_model import UpdateTeamRequest
        from backend.api.features.orgs.team_routes import update_team

        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(isDefault=True, orgId=ORG_ID)
        )
        ctx = _owner_ctx(org_id=ORG_ID)
        request = UpdateTeamRequest(join_policy="PRIVATE")

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await update_team(org_id=ORG_ID, ws_id=WS_ID, request=request, ctx=ctx)

        assert exc_info.value.status_code == 400
        assert (
            exc_info.value.detail == "Cannot change the default workspace's join policy"
        )

    @pytest.mark.asyncio
    async def test_remove_last_team_admin_returns_400(self):
        from backend.api.features.orgs.team_routes import remove_member

        # An ordinary team: nobody is removed from the default one at all.
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(orgId=ORG_ID, isDefault=False)
        )
        self.prisma.teammember.find_unique = AsyncMock(
            return_value=_make_ws_member(userId=OTHER_USER_ID, isAdmin=True)
        )
        self.prisma.teammember.count = AsyncMock(return_value=1)
        ctx = _owner_ctx(org_id=ORG_ID)

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await remove_member(org_id=ORG_ID, ws_id=WS_ID, uid=OTHER_USER_ID, ctx=ctx)

        assert exc_info.value.status_code == 400
        assert exc_info.value.detail.startswith("Cannot remove the team's last admin")

    @pytest.mark.asyncio
    async def test_leave_default_team_returns_400(self):
        from backend.api.features.orgs.team_routes import leave_team

        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(isDefault=True, orgId=ORG_ID)
        )
        self.prisma.organization.find_unique = AsyncMock(
            return_value=MagicMock(isPersonal=False)
        )
        ctx = _owner_ctx(org_id=ORG_ID)

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await leave_team(org_id=ORG_ID, ws_id=WS_ID, ctx=ctx)

        assert exc_info.value.status_code == 400
        assert exc_info.value.detail == (
            "Everyone in the organization is in Default, so it can't be left on "
            "its own. Leave the organization instead."
        )

    @pytest.mark.asyncio
    async def test_self_join_private_team_returns_400(self):
        from backend.api.features.orgs.team_routes import join_team

        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(joinPolicy="PRIVATE", orgId=ORG_ID)
        )
        self.prisma.orgmember.find_unique = AsyncMock(return_value=_make_member())
        ctx = _member_ctx(org_id=ORG_ID)

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await join_team(org_id=ORG_ID, ws_id=WS_ID, ctx=ctx)

        assert exc_info.value.status_code == 400
        assert exc_info.value.detail == (
            "Cannot self-join a PRIVATE workspace. Request an invite."
        )

    @pytest.mark.asyncio
    async def test_add_non_org_member_returns_400(self):
        from backend.api.features.orgs.team_model import AddTeamMemberRequest
        from backend.api.features.orgs.team_routes import add_member

        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(orgId=ORG_ID, isDefault=False)
        )
        self.prisma.orgmember.find_unique = AsyncMock(return_value=None)
        ctx = _owner_ctx(org_id=ORG_ID)
        request = AddTeamMemberRequest(user_id="outsider")

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await add_member(org_id=ORG_ID, ws_id=WS_ID, request=request, ctx=ctx)

        assert exc_info.value.status_code == 400
        assert "not an active member of the organization" in exc_info.value.detail


# ═══════════════════════════════════════════════════════════════════════════════
# 3. INVITATION (invitation_routes.py)
# ═══════════════════════════════════════════════════════════════════════════════


class TestInvitationAcceptance:
    """Tests for the token-based invitation acceptance flow."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.orgmember.find_unique = AsyncMock(return_value=None)
        self.prisma.orgmember.find_first = AsyncMock(
            return_value=_make_member(isOwner=True)
        )
        # Accepting counts the account's other memberships first.
        self.prisma.execute_raw = AsyncMock()
        self.prisma.orgmember.count = AsyncMock(return_value=0)
        mocker.patch("backend.api.features.orgs.invitation_routes.prisma", self.prisma)
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        mocker.patch(
            "backend.api.features.orgs.invitation_routes.transaction",
            _fake_transaction(self.prisma),
        )
        mocker.patch(
            "backend.api.features.orgs.db.transaction",
            _fake_transaction(self.prisma),
        )
        mocker.patch(
            "backend.api.features.orgs.invitation_routes.execute_raw_with_schema",
            new_callable=AsyncMock,
            return_value=1,
        )
        # An admin or billing invitation takes an account that has proved its
        # address (`owner_only_roles_db_test.py` runs that check for real).
        mocker.patch(
            "backend.api.features.orgs.invitation_routes.has_proven_email",
            new_callable=AsyncMock,
            return_value=True,
        )
        _configure_membership_lock(mocker)

    def _make_invitation(
        self,
        *,
        token="tok-abc",
        email="alice@example.com",
        orgId=ORG_ID,
        acceptedAt=None,
        revokedAt=None,
        expiresAt=None,
        isAdmin=False,
        isBillingManager=False,
        teamIds=None,
        orgDeletedAt=None,
        orgIsPersonal=False,
    ):
        inv = MagicMock()
        inv.id = "inv-1"
        inv.token = token
        inv.email = email
        inv.orgId = orgId
        inv.isAdmin = isAdmin
        inv.isBillingManager = isBillingManager
        inv.acceptedAt = acceptedAt
        inv.revokedAt = revokedAt
        inv.expiresAt = expiresAt or (datetime.now(timezone.utc) + timedelta(days=3))
        inv.createdAt = FIXED_NOW
        inv.invitedByUserId = USER_ID
        inv.teamIds = teamIds or []
        inv.Org = _make_org(id=orgId, deletedAt=orgDeletedAt, isPersonal=orgIsPersonal)
        return inv

    @pytest.fixture
    def _app_and_client(self, mock_jwt_user):
        from backend.api.features.orgs.invitation_routes import router

        app = fastapi.FastAPI()
        app.include_router(router, prefix="/invitations")

        from autogpt_libs.auth.jwt_utils import get_jwt_payload

        app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
        client = fastapi.testclient.TestClient(app)
        yield app, client
        app.dependency_overrides.clear()

    def test_accept_invitation_success(self, _app_and_client, test_user_id):
        app, client = _app_and_client

        invitation = self._make_invitation(email="test@example.com")
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=invitation)
        accepting_user = SimpleNamespace(
            id=test_user_id, name=None, email="test@example.com"
        )
        self.prisma.user.find_unique = AsyncMock(return_value=accepting_user)

        self.prisma.organization.find_first = AsyncMock(
            return_value=_make_org(isPersonal=False)
        )
        self.prisma.team.find_many = AsyncMock(return_value=[])
        self.prisma.orginvitation.update_many = AsyncMock(return_value=1)
        self.prisma.orgmember.upsert = AsyncMock(return_value=MagicMock())
        self.prisma.teammember.upsert = AsyncMock(return_value=MagicMock())

        resp = client.post("/invitations/tok-abc/accept")

        assert resp.status_code == 200
        data = resp.json()
        assert data["orgId"] == ORG_ID
        assert "accepted" in data["message"].lower()

    def test_accept_billing_invitation_marks_workspace_billing_only(
        self, _app_and_client, test_user_id
    ):
        _, client = _app_and_client
        invitation = self._make_invitation(
            email="test@example.com",
            isBillingManager=True,
            teamIds=["team-1"],
        )
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=invitation)
        self.prisma.user.find_unique = AsyncMock(
            return_value=SimpleNamespace(
                id=test_user_id, name=None, email="test@example.com"
            )
        )
        self.prisma.organization.find_first = AsyncMock(
            return_value=_make_org(isPersonal=False)
        )
        # An invited team, not the default one, so it takes the invitation's
        # roles; only the default team takes the organization's (`general_team`).
        self.prisma.team.find_many = AsyncMock(
            return_value=[MagicMock(id="team-1", isDefault=False)]
        )
        self.prisma.orginvitation.update_many = AsyncMock(return_value=1)
        self.prisma.orgmember.upsert = AsyncMock(return_value=MagicMock())
        self.prisma.teammember.upsert = AsyncMock(return_value=MagicMock())

        response = client.post("/invitations/tok-abc/accept")

        assert response.status_code == 200
        data = self.prisma.teammember.upsert.call_args.kwargs["data"]
        assert data["create"]["isBillingManager"] is True
        assert data["update"]["isBillingManager"] is True

    def test_accept_invitation_into_a_personal_org_is_refused_and_kept(
        self, _app_and_client, test_user_id
    ):
        """An invitation created before invitations into a personal org were
        refused stays pending: it can be accepted if the owner converts the
        org to a team."""
        _, client = _app_and_client
        self.prisma.orginvitation.find_unique = AsyncMock(
            return_value=self._make_invitation(
                email="test@example.com", orgIsPersonal=True
            )
        )
        self.prisma.user.find_unique = AsyncMock(
            return_value=MagicMock(id=test_user_id, email="test@example.com")
        )
        self.prisma.organization.find_first = AsyncMock(
            return_value=_make_org(isPersonal=True)
        )
        self.prisma.orgmember.create = AsyncMock()
        self.prisma.orginvitation.update = AsyncMock()

        resp = client.post("/invitations/tok-abc/accept")

        assert resp.status_code == 409
        assert "team organization" in resp.json()["detail"]
        self.prisma.orgmember.create.assert_not_called()
        self.prisma.orginvitation.update.assert_not_called()

    def test_accept_expired_invitation_raises(self, _app_and_client):
        _, client = _app_and_client

        expired = self._make_invitation(
            email="test@example.com",
            expiresAt=datetime.now(timezone.utc) - timedelta(days=1),
        )
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=expired)
        user = MagicMock(id="test-user-id", email="test@example.com")
        self.prisma.user.find_unique = AsyncMock(return_value=user)

        resp = client.post("/invitations/tok-expired/accept")

        assert resp.status_code == 400
        assert "expired" in resp.json()["detail"].lower()

    def test_accept_revoked_invitation_raises(self, _app_and_client):
        _, client = _app_and_client

        revoked = self._make_invitation(
            email="test@example.com",
            revokedAt=FIXED_NOW,
        )
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=revoked)

        resp = client.post("/invitations/tok-revoked/accept")

        assert resp.status_code == 400
        assert "revoked" in resp.json()["detail"].lower()

    def test_accept_already_accepted_raises(self, _app_and_client):
        _, client = _app_and_client

        already = self._make_invitation(
            email="test@example.com",
            acceptedAt=FIXED_NOW,
        )
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=already)

        resp = client.post("/invitations/tok-used/accept")

        assert resp.status_code == 400
        assert "already accepted" in resp.json()["detail"].lower()

    def test_accept_wrong_email_raises_403(self, _app_and_client, test_user_id):
        """Bob cannot accept an invitation sent to alice@example.com."""
        _, client = _app_and_client

        alice_inv = self._make_invitation(email="alice@example.com")
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=alice_inv)
        bob = MagicMock(id=test_user_id, email="test@example.com")
        self.prisma.user.find_unique = AsyncMock(return_value=bob)

        resp = client.post("/invitations/tok-abc/accept")

        assert resp.status_code == 403
        assert "different email" in resp.json()["detail"].lower()

    def test_accept_rejects_token_rotated_after_lookup(
        self, _app_and_client, test_user_id
    ):
        _, client = _app_and_client
        invitation = self._make_invitation(email="test@example.com")
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=invitation)
        self.prisma.user.find_unique = AsyncMock(
            return_value=MagicMock(id=test_user_id, email="test@example.com")
        )
        self.prisma.organization.find_first = AsyncMock(
            return_value=_make_org(isPersonal=False)
        )
        self.prisma.team.find_many = AsyncMock(return_value=[])
        self.prisma.orginvitation.update_many = AsyncMock(return_value=0)
        self.prisma.orgmember.upsert = AsyncMock()

        resp = client.post("/invitations/tok-abc/accept")

        assert resp.status_code == 409
        claim_where = self.prisma.orginvitation.update_many.call_args.kwargs["where"]
        assert claim_where["token"] == "tok-abc"
        self.prisma.orgmember.upsert.assert_not_awaited()

    def test_accept_invitation_not_found_raises_error(self, _app_and_client):
        """When invitation is not found, NotFoundError is raised.  TestClient
        propagates unhandled exceptions, so we catch it directly."""
        app, _ = _app_and_client

        self.prisma.orginvitation.find_unique = AsyncMock(return_value=None)

        # Use raise_server_exceptions=False to get the 500 response
        safe_client = fastapi.testclient.TestClient(app, raise_server_exceptions=False)
        resp = safe_client.post("/invitations/nonexistent-token/accept")
        assert resp.status_code == 500

    @pytest.mark.asyncio
    async def test_accept_invitation_to_a_deleted_org_is_not_found(self, test_user_id):
        from backend.api.features.orgs.invitation_routes import accept_invitation

        self.prisma.orginvitation.find_unique = AsyncMock(
            return_value=self._make_invitation(
                email="test@example.com",
                orgDeletedAt=FIXED_NOW,
                teamIds=["team-a"],
            )
        )
        self.prisma.user.find_unique = AsyncMock(
            return_value=MagicMock(id=test_user_id, email="test@example.com")
        )
        self.prisma.orgmember.create = AsyncMock()
        self.prisma.teammember.create = AsyncMock()
        self.prisma.orginvitation.update = AsyncMock()

        with pytest.raises(NotFoundError):
            await accept_invitation("tok-abc", user_id=test_user_id)

        self.prisma.orgmember.create.assert_not_called()
        self.prisma.teammember.create.assert_not_called()
        self.prisma.orginvitation.update.assert_not_called()

    @pytest.mark.asyncio
    async def test_accept_invitation_skips_an_archived_team(self, test_user_id):
        from backend.api.features.orgs.invitation_routes import accept_invitation

        teams = {"team-live": None, "team-archived": FIXED_NOW}

        async def find_teams(where):
            # The default team, plus each invited team the archive filter keeps.
            invited = where["OR"][1]["id"]["in"]
            return [
                MagicMock(id=team_id)
                for team_id, archived_at in teams.items()
                if team_id in invited
                and (archived_at is None or "archivedAt" not in where)
            ]

        self.prisma.orginvitation.find_unique = AsyncMock(
            return_value=self._make_invitation(
                email="test@example.com", teamIds=["team-live", "team-archived"]
            )
        )
        self.prisma.user.find_unique = AsyncMock(
            return_value=SimpleNamespace(
                id=test_user_id, name=None, email="test@example.com"
            )
        )
        self.prisma.organization.find_first = AsyncMock(
            return_value=_make_org(isPersonal=False)
        )
        self.prisma.team.find_many = find_teams
        self.prisma.orginvitation.update_many = AsyncMock(return_value=1)
        self.prisma.orgmember.upsert = AsyncMock()
        self.prisma.teammember.upsert = AsyncMock()

        await accept_invitation("tok-abc", user_id=test_user_id)

        self.prisma.orgmember.upsert.assert_awaited_once()
        joined = [
            c.kwargs["where"]["teamId_userId"]["teamId"]
            for c in self.prisma.teammember.upsert.await_args_list
        ]
        assert joined == ["team-live"]

    @pytest.mark.asyncio
    async def test_accepting_at_the_org_bound_is_refused(self, test_user_id):
        """Joining through an invitation counts like creating an org."""
        from backend.api.features.orgs.db import MAX_ORGS_PER_USER
        from backend.api.features.orgs.invitation_routes import accept_invitation

        self.prisma.orginvitation.find_unique = AsyncMock(
            return_value=self._make_invitation(email="test@example.com")
        )
        self.prisma.user.find_unique = AsyncMock(
            return_value=MagicMock(id=test_user_id, email="test@example.com")
        )
        self.prisma.orgmember.count = AsyncMock(return_value=MAX_ORGS_PER_USER)
        self.prisma.orgmember.upsert = AsyncMock()
        self.prisma.orginvitation.update_many = AsyncMock(return_value=1)

        with pytest.raises(fastapi.HTTPException, match="at most 50 organizations"):
            await accept_invitation("tok-abc", user_id=test_user_id)

        self.prisma.orgmember.upsert.assert_not_awaited()
        self.prisma.orginvitation.update_many.assert_not_awaited()
        # The org being joined isn't counted, so a repeat accept stays the
        # "already a member" it always was.
        where = self.prisma.orgmember.count.await_args.kwargs["where"]
        assert where["orgId"] == {"not": ORG_ID}

    @pytest.mark.asyncio
    async def test_decline_invitation_to_a_deleted_org_is_not_found(self, test_user_id):
        from backend.api.features.orgs.invitation_routes import decline_invitation

        self.prisma.orginvitation.find_unique = AsyncMock(
            return_value=self._make_invitation(
                email="test@example.com", orgDeletedAt=FIXED_NOW
            )
        )
        self.prisma.user.find_unique = AsyncMock(
            return_value=MagicMock(id=test_user_id, email="test@example.com")
        )
        self.prisma.orginvitation.update = AsyncMock()

        with pytest.raises(NotFoundError):
            await decline_invitation("tok-abc", user_id=test_user_id)

        self.prisma.orginvitation.update.assert_not_called()

    def test_decline_invitation(self, _app_and_client):
        _, client = _app_and_client

        invitation = self._make_invitation(email="test@example.com")
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=invitation)
        self.prisma.orginvitation.update_many = AsyncMock(return_value=1)
        # decline now checks user email matches invitation
        user = MagicMock(id="test-user-id", email="test@example.com")
        self.prisma.user.find_unique = AsyncMock(return_value=user)

        resp = client.post("/invitations/tok-abc/decline")

        assert resp.status_code == 204
        # Should have set revokedAt
        self.prisma.orginvitation.update_many.assert_called_once()
        update_data = self.prisma.orginvitation.update_many.call_args[1]["data"]
        assert "revokedAt" in update_data


def test_an_org_member_is_added_only_by_their_own_acceptance():
    """An admin invites; membership starts when the invitee accepts, through
    the invitation's link or from their own list."""
    from fastapi.routing import APIRoute

    from backend.api.features.orgs.invitation_routes import join_from_invitation
    from backend.api.rest_api import app

    # Accepting writes the OrgMember row itself, inside its claim transaction.
    member_writes = ("add_org_member", "orgmember.upsert", "orgmember.create")
    assert "orgmember.upsert" in inspect.getsource(join_from_invitation)
    adders = {
        f"{method} {route.path}"
        for route in app.routes
        if isinstance(route, APIRoute)
        and any(
            write in inspect.getsource(route.endpoint)
            for write in (*member_writes, "join_from_invitation")
        )
        for method in route.methods
    }
    assert adders == {
        "POST /api/invitations/{token}/accept",
        "POST /api/invitations/by-id/{invitation_id}/accept",
    }


class TestInvitationListPending:
    """Tests for listing pending invitations for the current user."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.api.features.orgs.invitation_routes.prisma", self.prisma)
        self.prisma.user.find_first = AsyncMock(return_value=None)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=None)
        self.prisma.orginvitation.find_many = AsyncMock(return_value=[])
        self.proven = mocker.patch(
            "backend.api.features.orgs.invitation_routes.has_proven_email",
            AsyncMock(return_value=True),
        )

    @pytest.fixture
    def _app_and_client(self, mock_jwt_user):
        from backend.api.features.orgs.invitation_routes import router

        app = fastapi.FastAPI()
        app.include_router(router, prefix="/invitations")

        from autogpt_libs.auth.jwt_utils import get_jwt_payload

        app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
        client = fastapi.testclient.TestClient(app)
        yield app, client
        app.dependency_overrides.clear()

    def test_list_pending_for_user(self, _app_and_client):
        _, client = _app_and_client

        user = MagicMock(email="test@example.com")
        self.prisma.user.find_unique = AsyncMock(return_value=user)

        inv = MagicMock()
        inv.id = "inv-1"
        inv.email = "test@example.com"
        inv.isAdmin = False
        inv.isBillingManager = False
        inv.token = "tok-1"
        inv.orgId = "org-1"
        inv.Org = MagicMock()
        inv.Org.name = "Acme Org"
        inv.Org.slug = "acme-org"
        inv.expiresAt = datetime.now(timezone.utc) + timedelta(days=5)
        inv.createdAt = FIXED_NOW
        inv.teamIds = []
        self.prisma.orginvitation.find_many = AsyncMock(return_value=[inv])
        self.prisma.user.find_many = AsyncMock(return_value=[])

        resp = client.get("/invitations/pending")

        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert "token" not in data[0]
        assert data[0]["org_id"] == "org-1"
        assert data[0]["org_name"] == "Acme Org"
        assert data[0]["org_slug"] == "acme-org"

    def test_list_pending_matches_the_lowercased_email_in_live_orgs(
        self, _app_and_client
    ):
        _, client = _app_and_client

        self.prisma.user.find_unique = AsyncMock(
            return_value=MagicMock(email="Test@Example.com")
        )
        self.prisma.orginvitation.find_many = AsyncMock(return_value=[])

        resp = client.get("/invitations/pending")

        assert resp.status_code == 200
        where = self.prisma.orginvitation.find_many.call_args.kwargs["where"]
        assert where["email"] == "test@example.com"
        assert where["Org"] == {"is": {"deletedAt": None}}

    def test_list_pending_no_user_returns_empty(self, _app_and_client):
        _, client = _app_and_client

        self.prisma.user.find_unique = AsyncMock(return_value=None)

        resp = client.get("/invitations/pending")

        assert resp.status_code == 200
        assert resp.json() == []

    def test_an_unproven_address_sees_no_invitations(
        self, _app_and_client, test_user_id
    ):
        """Anyone can sign up with an address, and the list names each
        invitation's organization; the emailed link still works."""
        _, client = _app_and_client
        self.prisma.user.find_unique = AsyncMock(
            return_value=MagicMock(email="test@example.com")
        )
        self.prisma.orginvitation.find_many = AsyncMock(return_value=[MagicMock()])
        self.proven.return_value = False

        resp = client.get("/invitations/pending")

        assert resp.status_code == 200
        assert resp.json() == []
        self.proven.assert_awaited_once_with(test_user_id, "test@example.com")
        self.prisma.orginvitation.find_many.assert_not_awaited()


# ═══════════════════════════════════════════════════════════════════════════════
# 4. CREDITS (org_credit.py)
# ═══════════════════════════════════════════════════════════════════════════════


class TestOrgCreditsSpend:
    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        from backend.data import org_credit

        # The org ledger is only read and written with credits on.
        mocker.patch.object(org_credit.settings.config, "enable_credit", True)

        self.prisma = MagicMock()
        # These classes test the ORG-ledger path: the org must not look
        # personal (a bare MagicMock's isPersonal is truthy → the
        # personal-org delegation to the owner's user wallet kicks in).
        non_personal = MagicMock()
        non_personal.isPersonal = False
        self.prisma.organization.find_unique = AsyncMock(return_value=non_personal)
        mocker.patch("backend.data.org_credit.prisma", self.prisma)
        mocker.patch.object(
            org_credit,
            "_personal_org_owner",
            new=AsyncMock(return_value=None),
        )

    @pytest.mark.asyncio
    async def test_spend_credits_success(self):
        from backend.data.org_credit import spend_org_credits

        # Atomic deduct succeeds — query_raw returns RETURNING data
        self.prisma.query_raw = AsyncMock(return_value=[{"balance": 90}])
        self.prisma.orgcredittransaction.create = AsyncMock()

        remaining = await spend_org_credits(org_id=ORG_ID, user_id=USER_ID, amount=10)

        assert remaining == 90
        # The debit and its row, recorded with the negative amount, are one
        # statement.
        statement, amount, org_id, *_ = self.prisma.query_raw.call_args.args
        assert 'INSERT INTO "OrgCreditTransaction"' in statement
        assert "-$1::int" in statement
        assert (amount, org_id) == (10, ORG_ID)
        self.prisma.orgcredittransaction.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_spend_credits_insufficient_balance_raises(self):
        from backend.data.org_credit import spend_org_credits

        # Atomic deduct fails — query_raw returns empty list (no row matched)
        self.prisma.query_raw = AsyncMock(return_value=[])
        balance_row = MagicMock(balance=5)
        self.prisma.orgbalance.find_unique = AsyncMock(return_value=balance_row)

        with pytest.raises(InsufficientBalanceError) as exc_info:
            await spend_org_credits(org_id=ORG_ID, user_id=USER_ID, amount=100)

        assert exc_info.value.balance == 5
        assert exc_info.value.amount == 100

    @pytest.mark.asyncio
    async def test_spend_zero_is_noop_returning_balance(self):
        from backend.data.org_credit import spend_org_credits

        self.prisma.orgbalance.find_unique = AsyncMock(
            return_value=MagicMock(balance=100)
        )
        self.prisma.orgcredittransaction.create = AsyncMock()

        result = await spend_org_credits(org_id=ORG_ID, user_id=USER_ID, amount=0)

        assert result == 100
        self.prisma.orgcredittransaction.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_spend_negative_credits_refund_back(self):
        """Reconciliation refunds (negative amounts) credit the overcharge
        back instead of raising — a raise here silently dropped refunds."""
        from backend.data.org_credit import spend_org_credits

        self.prisma.query_raw = AsyncMock(return_value=[{"balance": 105}])
        self.prisma.orgcredittransaction.create = AsyncMock()

        result = await spend_org_credits(org_id=ORG_ID, user_id=USER_ID, amount=-5)

        assert result == 105
        statement, amount, *_ = self.prisma.query_raw.call_args.args
        assert 'ON CONFLICT ("orgId")' in statement
        assert amount == -5

    @pytest.mark.asyncio
    async def test_spend_credits_with_metadata_and_workspace(self):
        from backend.data.org_credit import spend_org_credits

        self.prisma.query_raw = AsyncMock(return_value=[{"balance": 50}])
        self.prisma.orgcredittransaction.create = AsyncMock()

        await spend_org_credits(
            org_id=ORG_ID,
            user_id=USER_ID,
            amount=10,
            team_id="ws-1",
            metadata={"reason": "block execution"},
        )

        *_, team_id, metadata = self.prisma.query_raw.call_args.args
        assert (team_id, json.loads(metadata)) == (
            "ws-1",
            {"reason": "block execution"},
        )

    @pytest.mark.asyncio
    async def test_spend_credits_no_balance_row_returns_zero_in_error(self):
        from backend.data.org_credit import spend_org_credits

        # Atomic deduct fails — query_raw returns empty list (no row matched)
        self.prisma.query_raw = AsyncMock(return_value=[])
        # No balance row at all
        self.prisma.orgbalance.find_unique = AsyncMock(return_value=None)

        with pytest.raises(InsufficientBalanceError) as exc_info:
            await spend_org_credits(org_id=ORG_ID, user_id=USER_ID, amount=1)

        assert exc_info.value.balance == 0


class TestOrgCreditsTopUp:
    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        from backend.data import org_credit

        self.prisma = MagicMock()
        # These classes test the ORG-ledger path: the org must not look
        # personal (a bare MagicMock's isPersonal is truthy → the
        # personal-org delegation to the owner's user wallet kicks in).
        non_personal = MagicMock()
        non_personal.isPersonal = False
        self.prisma.organization.find_unique = AsyncMock(return_value=non_personal)
        mocker.patch("backend.data.org_credit.prisma", self.prisma)
        mocker.patch.object(
            org_credit,
            "_personal_org_owner",
            new=AsyncMock(return_value=None),
        )

    @pytest.mark.asyncio
    async def test_top_up_creates_balance_if_not_exists(self):
        from backend.data.org_credit import top_up_org_credits

        # Atomic upsert — query_raw returns RETURNING data
        self.prisma.query_raw = AsyncMock(return_value=[{"balance": 100}])
        self.prisma.orgcredittransaction.create = AsyncMock()

        new_balance = await top_up_org_credits(
            org_id=ORG_ID, amount=100, user_id=USER_ID
        )

        assert new_balance == 100

        # Verify raw SQL uses INSERT ... ON CONFLICT (upsert)
        raw_sql = self.prisma.query_raw.call_args[0][0]
        assert "INSERT" in raw_sql
        assert "ON CONFLICT" in raw_sql

        # Transaction recorded with positive amount
        tx_data = self.prisma.orgcredittransaction.create.call_args[1]["data"]
        assert tx_data["amount"] == 100

    @pytest.mark.asyncio
    async def test_top_up_zero_raises_value_error(self):
        from backend.data.org_credit import top_up_org_credits

        with pytest.raises(ValueError, match="must be positive"):
            await top_up_org_credits(org_id=ORG_ID, amount=0)

    @pytest.mark.asyncio
    async def test_top_up_negative_raises_value_error(self):
        from backend.data.org_credit import top_up_org_credits

        with pytest.raises(ValueError, match="must be positive"):
            await top_up_org_credits(org_id=ORG_ID, amount=-10)

    @pytest.mark.asyncio
    async def test_top_up_without_user_id_omits_field(self):
        from backend.data.org_credit import top_up_org_credits

        # Atomic upsert — query_raw returns RETURNING data
        self.prisma.query_raw = AsyncMock(return_value=[{"balance": 50}])
        self.prisma.orgcredittransaction.create = AsyncMock()

        await top_up_org_credits(org_id=ORG_ID, amount=50)

        tx_data = self.prisma.orgcredittransaction.create.call_args[1]["data"]
        assert "initiatedByUserId" not in tx_data


class TestOrgCreditsGet:
    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        from backend.data import org_credit

        # The org ledger is only read and written with credits on.
        mocker.patch.object(org_credit.settings.config, "enable_credit", True)

        self.prisma = MagicMock()
        # These classes test the ORG-ledger path: the org must not look
        # personal (a bare MagicMock's isPersonal is truthy → the
        # personal-org delegation to the owner's user wallet kicks in).
        non_personal = MagicMock()
        non_personal.isPersonal = False
        self.prisma.organization.find_unique = AsyncMock(return_value=non_personal)
        mocker.patch("backend.data.org_credit.prisma", self.prisma)
        mocker.patch.object(
            org_credit,
            "_personal_org_owner",
            new=AsyncMock(return_value=None),
        )

    @pytest.mark.asyncio
    async def test_get_credits_returns_balance(self):
        from backend.data.org_credit import get_org_credits

        self.prisma.orgbalance.find_unique = AsyncMock(
            return_value=MagicMock(balance=42)
        )

        result = await get_org_credits(ORG_ID)
        assert result == 42

    @pytest.mark.asyncio
    async def test_get_credits_no_row_returns_zero(self):
        from backend.data.org_credit import get_org_credits

        self.prisma.orgbalance.find_unique = AsyncMock(return_value=None)

        result = await get_org_credits(ORG_ID)
        assert result == 0


# ═══════════════════════════════════════════════════════════════════════════════
# 5. MIGRATION (org_migration.py) -- additional edge cases
# ═══════════════════════════════════════════════════════════════════════════════


class TestMigrationSlugEdgeCases:
    """Additional edge cases beyond what org_migration_test.py covers."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.organization.find_unique = AsyncMock(return_value=None)
        self.prisma.organizationalias.find_unique = AsyncMock(return_value=None)
        self.prisma.organization.create = AsyncMock(
            return_value=MagicMock(id="org-new")
        )
        self.prisma.orgmember.create = AsyncMock()
        self.prisma.orgmember.find_first = AsyncMock(return_value=None)
        self.prisma.team.create = AsyncMock(return_value=MagicMock(id="ws-new"))
        self.prisma.teammember.create = AsyncMock()
        self.prisma.organizationprofile.create = AsyncMock()
        self.prisma.organizationseatassignment.create = AsyncMock()
        self.prisma.query_raw = AsyncMock(return_value=[])
        self.prisma.execute_raw = AsyncMock(return_value=0)
        mocker.patch("backend.data.org_migration.prisma", self.prisma)

        prisma_mock = self.prisma

        class _TxCM:
            async def __aenter__(self):
                return prisma_mock

            async def __aexit__(self, *exc):
                return False

        mocker.patch("backend.data.org_migration.transaction", lambda *a, **k: _TxCM())

    @pytest.mark.asyncio
    async def test_user_with_name_but_no_profile_uses_name_slug(self):
        from backend.data.org_migration import create_orgs_for_existing_users

        self.prisma.query_raw = AsyncMock(
            return_value=[
                {
                    "id": "user-3",
                    "email": "charlie@example.com",
                    "name": "Charlie Brown",
                    "stripeCustomerId": None,
                    "topUpConfig": None,
                    "profile_username": None,
                    "profile_name": None,
                    "profile_description": None,
                    "profile_avatar_url": None,
                    "profile_links": None,
                },
            ]
        )

        result = await create_orgs_for_existing_users()
        assert result == 1

        create_data = self.prisma.organization.create.call_args[1]["data"]
        # "Charlie Brown" -> "charlie-brown"
        assert create_data["slug"] == "charlie-brown"
        # display_name falls through: profile_name(None) -> user_name("Charlie Brown")
        assert create_data["name"] == "Charlie Brown"

    @pytest.mark.asyncio
    async def test_empty_email_uses_user_id_slug(self):
        from backend.data.org_migration import create_orgs_for_existing_users

        self.prisma.query_raw = AsyncMock(
            return_value=[
                {
                    "id": "abcd1234-rest-of-uuid",
                    "email": "",
                    "name": None,
                    "stripeCustomerId": None,
                    "topUpConfig": None,
                    "profile_username": None,
                    "profile_name": None,
                    "profile_description": None,
                    "profile_avatar_url": None,
                    "profile_links": None,
                },
            ]
        )

        result = await create_orgs_for_existing_users()
        assert result == 1

        create_data = self.prisma.organization.create.call_args[1]["data"]
        # Empty email local part -> user-{id[:8]}
        assert create_data["slug"] == "user-abcd1234"

    @pytest.mark.asyncio
    async def test_resolve_unique_slug_exhaustion_raises_runtime_error(self):
        """When every candidate is taken, RuntimeError should be raised."""
        from backend.data.org_migration import _resolve_unique_slug

        # Every slug is "taken"
        self.prisma.organization.find_unique = AsyncMock(
            return_value=MagicMock(id="taken")
        )

        with pytest.raises(RuntimeError, match="after 22 attempts"):
            await _resolve_unique_slug("occupied")


class TestMigrationSanitizeSlugAdditional:
    """Additional _sanitize_slug edge cases."""

    def test_mixed_case_and_numbers(self):
        from backend.data.org_migration import _sanitize_slug

        assert _sanitize_slug("MyOrg123") == "myorg123"

    def test_leading_hyphens_stripped(self):
        from backend.data.org_migration import _sanitize_slug

        assert _sanitize_slug("---hello") == "hello"

    def test_consecutive_spaces_become_single_hyphen(self):
        from backend.data.org_migration import _sanitize_slug

        assert _sanitize_slug("a   b") == "a-b"

    def test_tab_and_newline_treated_as_special(self):
        from backend.data.org_migration import _sanitize_slug

        assert _sanitize_slug("hello\tworld\n") == "hello-world"


# ═══════════════════════════════════════════════════════════════════════════════
# 6. ADDITIONAL DB EDGE CASES
# ═══════════════════════════════════════════════════════════════════════════════


class TestOrgDbGetOrg:
    """Edge cases for get_org."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.orgmember.count = AsyncMock(return_value=1)
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)

    @pytest.mark.asyncio
    async def test_get_org_not_found_raises(self):
        from backend.api.features.orgs.db import get_org

        self.prisma.organization.find_unique = AsyncMock(return_value=None)

        with pytest.raises(NotFoundError, match="not found"):
            await get_org("nonexistent")

    @pytest.mark.asyncio
    async def test_get_org_returns_response(self):
        from backend.api.features.orgs.db import get_org

        org = _make_org()
        self.prisma.organization.find_unique = AsyncMock(return_value=org)

        result = await get_org(ORG_ID)
        assert result.id == ORG_ID
        assert result.name == "Acme"

    @pytest.mark.asyncio
    async def test_get_org_counts_its_active_members(self):
        from backend.api.features.orgs.db import get_org

        self.prisma.organization.find_unique = AsyncMock(return_value=_make_org())
        self.prisma.orgmember.count = AsyncMock(return_value=4)

        result = await get_org(ORG_ID)

        assert result.member_count == 4
        assert self.prisma.orgmember.count.await_args.kwargs["where"] == {
            "orgId": ORG_ID,
            "status": "ACTIVE",
        }


class TestOrgDbListUserOrgs:
    """Tests for list_user_orgs."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)

    @pytest.mark.asyncio
    async def test_list_user_orgs_empty(self):
        from backend.api.features.orgs.db import list_user_orgs

        self.prisma.orgmember.find_many = AsyncMock(return_value=[])

        result = await list_user_orgs(USER_ID)
        assert result == []

    @pytest.mark.asyncio
    async def test_list_user_orgs_skips_null_org(self):
        from backend.api.features.orgs.db import list_user_orgs

        mem_with_null_org = MagicMock()
        mem_with_null_org.Org = None
        self.prisma.orgmember.find_many = AsyncMock(return_value=[mem_with_null_org])

        result = await list_user_orgs(USER_ID)
        assert result == []

    @pytest.mark.asyncio
    async def test_list_user_orgs_returns_multiple(self):
        from backend.api.features.orgs.db import list_user_orgs

        m1 = _make_member(orgId="org-1")
        m1.Org = _make_org(id="org-1", name="Org 1", slug="org-1")
        m2 = _make_member(orgId="org-2")
        m2.Org = _make_org(id="org-2", name="Org 2", slug="org-2")
        self.prisma.orgmember.find_many = AsyncMock(return_value=[m1, m2])
        self.prisma.orgmember.group_by = AsyncMock(
            return_value=[{"orgId": "org-1", "_count": {"_all": 3}}]
        )

        result = await list_user_orgs(USER_ID)
        assert len(result) == 2
        assert (result[0].id, result[0].member_count) == ("org-1", 3)
        assert (result[1].id, result[1].member_count) == ("org-2", 0)
        # One grouped count for the whole list, not one read per organization.
        self.prisma.orgmember.group_by.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_member_check_requires_active_non_deleted_org(self):
        from backend.api.features.orgs.db import is_org_member

        self.prisma.orgmember.find_first = AsyncMock(return_value=None)

        assert await is_org_member(ORG_ID, USER_ID) is False
        where = self.prisma.orgmember.find_first.call_args.kwargs["where"]
        assert where == {
            "orgId": ORG_ID,
            "userId": USER_ID,
            "status": "ACTIVE",
            "Org": {"deletedAt": None},
        }


class TestOrgDbListMembers:
    """Tests for list_org_members."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)

    @pytest.mark.asyncio
    async def test_list_members_returns_correct_fields(self):
        from backend.api.features.orgs.db import list_org_members

        m = _make_member(
            userId="u1",
            isOwner=True,
            isAdmin=True,
            isBillingManager=False,
            user_email="owner@example.com",
            user_name="Owner",
        )
        self.prisma.orgmember.find_many = AsyncMock(return_value=[m])

        result = await list_org_members(ORG_ID, None)

        assert len(result) == 1
        assert result[0].user_id == "u1"
        assert result[0].is_owner is True
        assert result[0].email == "owner@example.com"
        assert result[0].name == "Owner"

    @pytest.mark.asyncio
    async def test_list_members_with_null_user_returns_empty_email(self):
        from backend.api.features.orgs.db import list_org_members

        m = _make_member(userId="u1")
        m.User = None
        self.prisma.orgmember.find_many = AsyncMock(return_value=[m])

        result = await list_org_members(ORG_ID, None)

        assert result[0].email == ""
        assert result[0].name is None


class TestOrgDbUpdateMemberNoop:
    """Test update_org_member no-op when no fields to update."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        mocker.patch(
            "backend.api.features.orgs.db.transaction",
            _fake_transaction(self.prisma),
        )
        _configure_membership_lock(mocker)

    @pytest.mark.asyncio
    async def test_update_member_no_changes_skips_db_update(self):
        from backend.api.features.orgs.db import update_org_member

        member = _make_member(userId=OTHER_USER_ID, isOwner=False)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=member)
        self.prisma.orgmember.update = AsyncMock()

        # Both None => no update_data => skip prisma update
        list_member = _make_member(userId=OTHER_USER_ID)
        self.prisma.orgmember.find_many = AsyncMock(return_value=[list_member])

        result = await update_org_member(
            ORG_ID, OTHER_USER_ID, is_admin=None, is_billing_manager=None
        )

        self.prisma.orgmember.update.assert_not_called()
        assert result.user_id == OTHER_USER_ID


class TestOrgCreditsTransactionHistory:
    """Tests for get_org_transaction_history."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.data.org_credit.prisma", self.prisma)

    @pytest.mark.asyncio
    async def test_transaction_history_returns_formatted(self):
        from backend.data.org_credit import get_org_transaction_history

        tx = MagicMock()
        tx.transactionKey = "tx-1"
        tx.createdAt = FIXED_NOW
        tx.amount = -10
        tx.type = "USAGE"
        tx.runningBalance = 90
        tx.initiatedByUserId = USER_ID
        tx.teamId = None
        tx.metadata = None
        self.prisma.orgcredittransaction.find_many = AsyncMock(return_value=[tx])

        result = await get_org_transaction_history(ORG_ID)

        assert len(result) == 1
        assert result[0]["transactionKey"] == "tx-1"
        assert result[0]["amount"] == -10

    @pytest.mark.asyncio
    async def test_transaction_history_respects_limit_and_offset(self):
        from backend.data.org_credit import get_org_transaction_history

        self.prisma.orgcredittransaction.find_many = AsyncMock(return_value=[])

        await get_org_transaction_history(ORG_ID, limit=10, offset=5)

        call_kwargs = self.prisma.orgcredittransaction.find_many.call_args[1]
        assert call_kwargs["take"] == 10
        assert call_kwargs["skip"] == 5


class TestOrgCreditsSeatInfo:
    """Tests for seat management."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.data.org_credit.prisma", self.prisma)

    @pytest.mark.asyncio
    async def test_get_seat_info_counts_active_and_inactive(self):
        from backend.data.org_credit import get_seat_info

        s1 = MagicMock(
            userId="u1", seatType="FREE", status="ACTIVE", createdAt=FIXED_NOW
        )
        s2 = MagicMock(
            userId="u2", seatType="FREE", status="INACTIVE", createdAt=FIXED_NOW
        )
        s3 = MagicMock(
            userId="u3", seatType="PRO", status="ACTIVE", createdAt=FIXED_NOW
        )
        self.prisma.organizationseatassignment.find_many = AsyncMock(
            return_value=[s1, s2, s3]
        )

        result = await get_seat_info(ORG_ID)

        assert result["total"] == 3
        assert result["active"] == 2
        assert result["inactive"] == 1
        assert len(result["seats"]) == 3


# ============================================================================
# GAP FIX TESTS — conversion, soft-delete, self-removal, workspace guards
# ============================================================================


class TestConversionSpawnsNewPersonalOrg:
    """Tests for the personal→team conversion that spawns a new personal org."""

    @pytest.fixture(autouse=True)
    def setup(self, mocker):
        self.prisma = MagicMock()
        self.prisma.orgmember.count = AsyncMock(return_value=1)
        _configure_mock_client_tx(self.prisma)
        self.prisma.organization.find_unique = AsyncMock(return_value=None)
        self.prisma.organization.update = AsyncMock()
        self.prisma.user.find_unique = AsyncMock(
            return_value=MagicMock(name="Test User")
        )
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        # New personal org creation is delegated to the shared data-layer
        # helper (create_personal_org); its full record shape + zero balance
        # are covered by org_migration_test.TestCreatePersonalOrg.
        self.create_personal_org = mocker.patch(
            "backend.api.features.orgs.db.create_personal_org",
            new_callable=AsyncMock,
            return_value=_make_org(
                id="new-personal", isPersonal=True, slug="acme-personal-1"
            ),
        )
        self.forget_owner = mocker.patch(
            "backend.api.features.orgs.db.forget_personal_org_owner"
        )

    @pytest.mark.asyncio
    async def test_convert_creates_new_personal_org(self):
        from backend.api.features.orgs.db import convert_personal_org

        personal_org = _make_org(isPersonal=True, slug="acme")
        converted_org = _make_org(isPersonal=False, slug="acme")
        self.prisma.organization.find_unique = AsyncMock(
            side_effect=[personal_org, converted_org]
        )

        await convert_personal_org(ORG_ID, USER_ID)

        self.create_personal_org.assert_awaited_once()
        assert self.create_personal_org.await_args.args[0] == USER_ID
        assert self.create_personal_org.await_args.kwargs["replaces_org_id"] == ORG_ID

    @pytest.mark.asyncio
    async def test_convert_delegates_new_org_creation_to_shared_helper(self):
        """Conversion must delegate creation to create_personal_org (which
        builds the full record set) rather than open-coding it here."""
        from backend.api.features.orgs.db import convert_personal_org

        personal_org = _make_org(isPersonal=True, slug="acme")
        converted_org = _make_org(isPersonal=False, slug="acme")
        self.prisma.organization.find_unique = AsyncMock(
            side_effect=[personal_org, converted_org]
        )

        await convert_personal_org(ORG_ID, USER_ID)

        self.create_personal_org.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_convert_returns_the_converted_team_org(self):
        from backend.api.features.orgs.db import convert_personal_org

        personal_org = _make_org(isPersonal=True, slug="acme")
        converted_org = _make_org(isPersonal=False, slug="acme")
        self.prisma.organization.find_unique = AsyncMock(
            side_effect=[personal_org, converted_org]
        )

        result = await convert_personal_org(ORG_ID, USER_ID)

        assert result.is_personal is False

    @pytest.mark.asyncio
    async def test_a_failed_conversion_never_writes_the_old_org(self):
        """A failed conversion writes nothing to the old org."""
        from backend.api.features.orgs.db import convert_personal_org

        personal_org = _make_org(isPersonal=True, slug="acme")
        self.prisma.organization.find_unique = AsyncMock(return_value=personal_org)
        # Make the delegated org creation fail
        self.create_personal_org.side_effect = RuntimeError("DB connection lost")

        with pytest.raises(RuntimeError, match="DB connection lost"):
            await convert_personal_org(ORG_ID, USER_ID)

        self.prisma.organization.update.assert_not_called()
        self.forget_owner.assert_not_called()

    @pytest.mark.asyncio
    async def test_convert_already_team_org_fails(self):
        from backend.api.features.orgs.db import convert_personal_org

        self.prisma.organization.find_unique = AsyncMock(
            return_value=_make_org(isPersonal=False)
        )

        with pytest.raises(ValueError, match="already a team org"):
            await convert_personal_org(ORG_ID, USER_ID)

    @pytest.mark.asyncio
    async def test_convert_user_without_name_uses_org_name(self):
        from backend.api.features.orgs.db import convert_personal_org

        personal_org = _make_org(isPersonal=True, slug="acme", name="Acme Corp")
        converted_org = _make_org(isPersonal=False, slug="acme")
        self.prisma.organization.find_unique = AsyncMock(
            side_effect=[personal_org, converted_org]
        )
        user_mock = MagicMock()
        user_mock.name = None  # MagicMock.name is special, must set after init
        self.prisma.user.find_unique = AsyncMock(return_value=user_mock)

        await convert_personal_org(ORG_ID, USER_ID)

        # Should use org name as display name for the new personal org — passed
        # as the display_name arg to the shared create_personal_org helper.
        assert self.create_personal_org.await_args.args[2] == "Acme Corp"


class TestSoftDeleteOrg:
    """Tests for soft-delete org behavior."""

    @pytest.fixture(autouse=True)
    def setup(self, mocker):
        self.prisma = MagicMock()
        self.prisma.user.find_unique = AsyncMock(return_value=None)
        self.prisma.orginvitation.update_many = AsyncMock()
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        tx = MagicMock()
        tx.__aenter__ = AsyncMock(return_value=self.prisma)
        tx.__aexit__ = AsyncMock(return_value=False)
        self.prisma.tx.return_value = tx
        mocker.patch(
            "backend.api.features.orgs.db.execute_raw_with_schema",
            new_callable=AsyncMock,
            return_value=1,
        )

    @pytest.mark.asyncio
    async def test_delete_org_sets_deleted_at(self):
        from backend.api.features.orgs.db import delete_org

        org = _make_org(isPersonal=False)
        org.deletedAt = None
        self.prisma.organization.find_unique = AsyncMock(return_value=org)
        self.prisma.organization.update = AsyncMock()
        self.prisma.orginvitation.update_many = AsyncMock()

        await delete_org(ORG_ID)

        self.prisma.organization.update.assert_called_once()
        update_data = self.prisma.organization.update.call_args[1]["data"]
        assert "deletedAt" in update_data
        # Should NOT have called delete
        self.prisma.organization.delete.assert_not_called()

    @pytest.mark.asyncio
    async def test_delete_personal_org_blocked(self):
        from backend.api.features.orgs.db import delete_org

        org = _make_org(isPersonal=True)
        org.deletedAt = None
        self.prisma.organization.find_unique = AsyncMock(return_value=org)

        with pytest.raises(ValueError, match="Cannot delete a personal"):
            await delete_org(ORG_ID)

    @pytest.mark.asyncio
    async def test_delete_already_deleted_org_blocked(self):
        from backend.api.features.orgs.db import delete_org

        org = _make_org(isPersonal=False)
        org.deletedAt = FIXED_NOW  # already deleted
        self.prisma.organization.find_unique = AsyncMock(return_value=org)

        with pytest.raises(ValueError, match="already deleted"):
            await delete_org(ORG_ID)

    @pytest.mark.asyncio
    async def test_get_org_filters_deleted(self):
        from backend.api.features.orgs.db import get_org

        org = _make_org()
        org.deletedAt = FIXED_NOW  # soft-deleted
        self.prisma.organization.find_unique = AsyncMock(return_value=org)

        with pytest.raises(NotFoundError):
            await get_org(ORG_ID)

    @pytest.mark.asyncio
    async def test_list_orgs_filters_deleted(self):
        from backend.api.features.orgs.db import list_user_orgs

        self.prisma.orgmember.find_many = AsyncMock(return_value=[])

        result = await list_user_orgs(USER_ID)
        assert result == []

        # Verify the query includes deletedAt filter
        where = self.prisma.orgmember.find_many.call_args[1]["where"]
        assert where["Org"]["deletedAt"] is None


class TestSelfRemovalPrevention:
    """Who `remove_org_member` refuses: yourself, the owner, a non-member."""

    @pytest.fixture(autouse=True)
    def setup(self, mocker):
        self.prisma = MagicMock()
        self.prisma.apikey.update_many = AsyncMock(return_value=0)
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        _configure_member_removal_mocks(mocker, self.prisma)

    @pytest.mark.asyncio
    async def test_remove_self_blocked(self):
        from backend.api.features.orgs.member_removal import remove_org_member

        member = _make_member(userId=USER_ID, isOwner=False, isAdmin=True)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=member)

        with pytest.raises(ValueError, match="Cannot remove yourself"):
            await remove_org_member(ORG_ID, USER_ID, requesting_user_id=USER_ID)

    @pytest.mark.asyncio
    async def test_remove_member_who_would_become_orgless_blocked(self):
        from backend.api.features.orgs.member_removal import remove_org_member

        member = _make_member(userId=OTHER_USER_ID, isOwner=False)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=member)
        # User has NO other org memberships
        self.prisma.orgmember.count = AsyncMock(return_value=0)

        with pytest.raises(ValueError, match="no other organization"):
            await remove_org_member(ORG_ID, OTHER_USER_ID, requesting_user_id=USER_ID)

    @pytest.mark.asyncio
    async def test_remove_member_with_other_orgs_allowed(self):
        from backend.api.features.orgs.member_removal import remove_org_member

        member = _make_member(userId=OTHER_USER_ID, isOwner=False)
        suspended = _make_member(
            userId=OTHER_USER_ID, isOwner=False, status="SUSPENDED"
        )
        self.prisma.orgmember.find_unique = AsyncMock(side_effect=[member, suspended])
        # User has 1 other org membership
        self.prisma.orgmember.count = AsyncMock(return_value=1)
        self.prisma.team.find_many = AsyncMock(return_value=[])
        self.prisma.orgmember.delete = AsyncMock()

        # Should not raise
        await remove_org_member(ORG_ID, OTHER_USER_ID, requesting_user_id=USER_ID)
        self.prisma.orgmember.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_remove_owner_blocked(self):
        from backend.api.features.orgs.member_removal import remove_org_member

        member = _make_member(userId=USER_ID, isOwner=True)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=member)

        with pytest.raises(ValueError, match="Cannot remove the org owner"):
            await remove_org_member(ORG_ID, USER_ID, requesting_user_id="admin-2")

    @pytest.mark.asyncio
    async def test_remove_nonexistent_member_raises(self):
        from backend.api.features.orgs.member_removal import remove_org_member

        self.prisma.orgmember.find_unique = AsyncMock(return_value=None)

        with pytest.raises(NotFoundError):
            await remove_org_member(ORG_ID, "ghost", requesting_user_id=USER_ID)

    @pytest.mark.parametrize("resource", ["userworkspacefile", "userworkspacefolder"])
    @pytest.mark.asyncio
    async def test_remove_member_with_workspace_storage_left_is_blocked_and_restored(
        self, resource
    ):
        """What the removal clears is patched out here, so the member still
        has storage, as one who made it meanwhile would: the last step
        refuses, and the membership comes back."""
        from backend.api.features.orgs.member_removal import remove_org_member

        member = _make_member(userId=OTHER_USER_ID, isOwner=False)
        suspended = _make_member(
            userId=OTHER_USER_ID, isOwner=False, status="SUSPENDED"
        )
        self.prisma.orgmember.find_unique = AsyncMock(side_effect=[member, suspended])
        self.prisma.orgmember.count = AsyncMock(return_value=1)
        self.prisma.organization.find_first = AsyncMock(return_value=_make_org())
        getattr(self.prisma, resource).count = AsyncMock(return_value=1)

        with pytest.raises(ValueError, match="own active resources"):
            await remove_org_member(ORG_ID, OTHER_USER_ID, requesting_user_id=USER_ID)

        getattr(self.prisma, resource).count.assert_awaited_once_with(
            where={
                "organizationId": ORG_ID,
                "Workspace": {"is": {"userId": OTHER_USER_ID}},
                "isDeleted": False,
            }
        )
        self.prisma.orgmember.update_many.assert_awaited_once_with(
            where={
                "orgId": ORG_ID,
                "userId": OTHER_USER_ID,
                "status": "SUSPENDED",
            },
            data={"status": "ACTIVE"},
        )


class TestDefaultWorkspaceProtection:
    """Tests for guarding default workspace invariants."""

    @pytest.fixture(autouse=True)
    def setup(self, mocker):
        self.prisma = MagicMock()
        _configure_mock_client_tx(self.prisma)
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)

    @pytest.mark.asyncio
    async def test_update_default_workspace_join_policy_blocked(self):
        from backend.api.features.orgs.team_db import update_team

        default_ws = _make_workspace(isDefault=True, joinPolicy="OPEN")
        self.prisma.team.find_unique = AsyncMock(return_value=default_ws)

        with pytest.raises(ValueError, match="Cannot change the default workspace"):
            await update_team(WS_ID, {"joinPolicy": "PRIVATE"})

    @pytest.mark.asyncio
    async def test_renaming_the_default_workspace_is_refused(self):
        from backend.api.features.orgs.team_db import update_team

        default_ws = _make_workspace(isDefault=True, name="General")
        self.prisma.team.find_unique = AsyncMock(return_value=default_ws)
        self.prisma.team.update = AsyncMock(return_value=default_ws)
        self.prisma.organization.find_unique = AsyncMock(
            return_value=MagicMock(isPersonal=False)
        )
        _answer_writes_as_the_list(self.prisma)

        with pytest.raises(ValueError, match="its name can't be changed"):
            await update_team(WS_ID, {"name": "Everyone"})
        self.prisma.team.update.assert_not_called()

    @pytest.mark.asyncio
    async def test_update_non_default_workspace_join_policy_allowed(self):
        from backend.api.features.orgs.team_db import update_team

        non_default_ws = _make_workspace(isDefault=False, joinPolicy="OPEN")
        updated_ws = _make_workspace(isDefault=False, joinPolicy="PRIVATE")
        self.prisma.team.find_unique = AsyncMock(
            side_effect=[non_default_ws, updated_ws]
        )
        self.prisma.team.update = AsyncMock(return_value=updated_ws)
        _answer_writes_as_the_list(self.prisma)

        await update_team("ws-other", {"joinPolicy": "PRIVATE"})
        self.prisma.team.update.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "change, answer",
        [
            (
                {"name": "Ops"},
                "Another team in this organization is already called Ops.",
            ),
            ({"description": "Ops work"}, None),
        ],
    )
    async def test_a_unique_violation_names_the_clash_only_for_a_new_name(
        self, change: dict[str, str | None], answer: str | None
    ):
        """A rename that collides with another team's name says so; a
        violation of anything else is left as it was raised."""
        from backend.api.features.orgs.team_db import update_team

        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(isDefault=False, name="Design")
        )
        self.prisma.team.update = AsyncMock(
            side_effect=prisma_errors.UniqueViolationError({})
        )

        with pytest.raises(
            ValueError if answer else prisma_errors.UniqueViolationError
        ) as raised:
            await update_team("ws-other", change)
        if answer:
            assert str(raised.value) == answer


class TestLastAdminGuard:
    """Tests for preventing removal of the team's last admin."""

    @pytest.fixture(autouse=True)
    def setup(self, mocker):
        self.prisma = MagicMock()
        self.prisma.execute_raw = AsyncMock()
        self.prisma.apikey.update_many = AsyncMock(return_value=0)
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)
        # An ordinary team: nobody is removed from the default one at all.
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(isDefault=False)
        )
        _configure_team_removal_mocks(mocker, self.prisma)

    @pytest.mark.asyncio
    async def test_remove_last_workspace_admin_blocked(self):
        from backend.api.features.orgs.member_removal import remove_team_member

        admin = _make_ws_member(isAdmin=True, userId="admin-1")
        self.prisma.teammember.find_unique = AsyncMock(return_value=admin)
        # Only 1 admin exists
        self.prisma.teammember.count = AsyncMock(return_value=1)

        with pytest.raises(ValueError, match="team's last admin"):
            await remove_team_member(WS_ID, "admin-1")

    @pytest.mark.asyncio
    async def test_remove_workspace_admin_when_others_exist_allowed(self):
        from backend.api.features.orgs.member_removal import remove_team_member

        admin = _make_ws_member(isAdmin=True, userId="admin-1")
        suspended = _make_ws_member(isAdmin=True, userId="admin-1", status="SUSPENDED")
        self.prisma.teammember.find_unique = AsyncMock(side_effect=[admin, suspended])
        # 2 admins exist — safe to remove one
        self.prisma.teammember.count = AsyncMock(return_value=2)
        self.prisma.teammember.delete = AsyncMock()

        await remove_team_member(WS_ID, "admin-1")
        self.prisma.teammember.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_remove_non_admin_workspace_member_always_allowed(self):
        from backend.api.features.orgs.member_removal import remove_team_member

        member = _make_ws_member(isAdmin=False, userId="regular-1")
        suspended = _make_ws_member(
            isAdmin=False, userId="regular-1", status="SUSPENDED"
        )
        self.prisma.teammember.find_unique = AsyncMock(side_effect=[member, suspended])
        self.prisma.teammember.delete = AsyncMock()

        await remove_team_member(WS_ID, "regular-1")
        self.prisma.teammember.delete.assert_called_once()
        # Should NOT have checked admin count
        self.prisma.teammember.count.assert_not_called()
        revoked = self.prisma.apikey.update_many.await_args.kwargs
        assert revoked["where"] == {
            "userId": "regular-1",
            "teamIdRestriction": WS_ID,
            "status": {"not": APIKeyStatus.REVOKED},
        }

    @pytest.mark.parametrize("resource", ["userworkspacefile", "userworkspacefolder"])
    @pytest.mark.asyncio
    async def test_remove_member_with_workspace_storage_left_is_blocked_and_restored(
        self, resource
    ):
        """What the removal clears is patched out here, so the member still
        has storage in the team, as one who made it meanwhile would: the last
        step refuses, and the membership comes back."""
        from backend.api.features.orgs.member_removal import remove_team_member

        team = _make_workspace(isDefault=False)
        member = _make_ws_member(isAdmin=False, userId="regular-1")
        suspended = _make_ws_member(
            isAdmin=False, userId="regular-1", status="SUSPENDED"
        )
        self.prisma.team.find_unique = AsyncMock(return_value=team)
        self.prisma.teammember.find_unique = AsyncMock(side_effect=[member, suspended])
        self.prisma.organization.find_first = AsyncMock(return_value=_make_org())
        getattr(self.prisma, resource).count = AsyncMock(return_value=1)

        with pytest.raises(ValueError, match="own active resources"):
            await remove_team_member(WS_ID, "regular-1")

        getattr(self.prisma, resource).count.assert_awaited_once_with(
            where={
                "organizationId": ORG_ID,
                "Workspace": {"is": {"userId": "regular-1"}},
                "isDeleted": False,
                "teamId": WS_ID,
            }
        )
        self.prisma.teammember.update_many.assert_awaited_once_with(
            where={
                "teamId": WS_ID,
                "userId": "regular-1",
                "status": "SUSPENDED",
            },
            data={"status": "ACTIVE"},
        )


class TestInvitationIdempotency:
    """Tests for invitation acceptance edge cases."""

    @pytest.fixture(autouse=True)
    def setup(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.api.features.orgs.invitation_routes.prisma", self.prisma)

    @pytest.mark.asyncio
    async def test_accept_already_accepted_raises_400(self):
        from backend.api.features.orgs.invitation_routes import accept_invitation

        inv = MagicMock()
        inv.acceptedAt = FIXED_NOW  # already accepted
        inv.revokedAt = None
        inv.expiresAt = FIXED_NOW + timedelta(days=7)
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=inv)

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await accept_invitation("token-1", user_id=USER_ID)
        assert exc_info.value.status_code == 400
        assert "already accepted" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_accept_expired_raises_400(self):
        from backend.api.features.orgs.invitation_routes import accept_invitation

        inv = MagicMock()
        inv.acceptedAt = None
        inv.revokedAt = None
        inv.expiresAt = FIXED_NOW - timedelta(days=1)  # expired
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=inv)

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await accept_invitation("token-1", user_id=USER_ID)
        assert exc_info.value.status_code == 400
        assert "expired" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_accept_wrong_email_raises_403(self):
        from backend.api.features.orgs.invitation_routes import accept_invitation

        inv = MagicMock()
        inv.acceptedAt = None
        inv.revokedAt = None
        inv.expiresAt = datetime.now(timezone.utc) + timedelta(
            days=7
        )  # Must be in future
        inv.email = "alice@example.com"
        inv.Org = _make_org()
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=inv)

        # User's email doesn't match
        user = MagicMock()
        user.email = "bob@example.com"
        self.prisma.user.find_unique = AsyncMock(return_value=user)

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await accept_invitation("token-1", user_id=USER_ID)
        assert exc_info.value.status_code == 403
        assert "different email" in exc_info.value.detail


class TestUpdateOrgTypedModel:
    """Tests for the typed UpdateOrgData model."""

    @pytest.fixture(autouse=True)
    def setup(self, mocker):
        self.prisma = MagicMock()
        self.prisma.orgmember.count = AsyncMock(return_value=1)
        _configure_mock_client_tx(self.prisma)
        self.prisma.organizationprofile.update = AsyncMock()
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)

    @pytest.mark.asyncio
    async def test_update_org_with_typed_model(self):
        from backend.api.features.orgs.db import update_org
        from backend.api.features.orgs.model import UpdateOrgData

        org = _make_org(slug="old-slug")
        org.deletedAt = None
        self.prisma.organization.find_unique = AsyncMock(return_value=org)
        self.prisma.organization.update = AsyncMock()
        self.prisma.organizationalias.find_unique = AsyncMock(return_value=None)
        self.prisma.organizationalias.create = AsyncMock()

        data = UpdateOrgData(name="New Name", description="Updated")
        await update_org(ORG_ID, data)

        update_args = self.prisma.organization.update.call_args[1]["data"]
        assert update_args["name"] == "New Name"
        assert update_args["description"] == "Updated"
        # Should NOT contain any field not in UpdateOrgData
        assert "isPersonal" not in update_args
        assert "stripeCustomerId" not in update_args

    @pytest.mark.asyncio
    async def test_update_org_empty_data_is_noop(self):
        from backend.api.features.orgs.db import update_org
        from backend.api.features.orgs.model import UpdateOrgData

        org = _make_org()
        org.deletedAt = None
        self.prisma.organization.find_unique = AsyncMock(return_value=org)

        await update_org(ORG_ID, UpdateOrgData())

        # Should not have called update
        self.prisma.organization.update.assert_not_called()


class TestAuthErrorMessage:
    """Test that auth fallback gives actionable error."""

    @pytest.mark.asyncio
    async def test_auth_fallback_no_org_returns_contact_support(self, mocker):
        from autogpt_libs.auth.dependencies import get_request_context

        mock_prisma = MagicMock()
        mock_prisma.orgmember.find_first = AsyncMock(return_value=None)
        mocker.patch("backend.data.db.prisma", mock_prisma)
        # The auth path now self-heals via bootstrap before 400ing — keep
        # this unit test off the real DB/Redis by making bootstrap fail too.
        mocker.patch(
            "backend.api.features.orgs.db.get_user_default_team",
            AsyncMock(return_value=(None, None)),
        )

        mock_request = MagicMock()
        mock_request.headers = {}

        jwt_payload = {"sub": "orphaned-user"}

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await get_request_context(mock_request, jwt_payload)

        assert exc_info.value.status_code == 400
        assert "contact support" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_auth_fallback_bootstraps_missing_personal_org(self, mocker):
        """A user with no personal-org membership (seeded test accounts,
        direct DB inserts) gets one bootstrapped instead of a 400 — the e2e
        QA accounts hit exactly this on every request."""
        from autogpt_libs.auth.dependencies import get_request_context

        booted_member = _make_member(
            orgId="org-booted", userId="seeded-user", isOwner=True, isAdmin=True
        )
        mock_prisma = MagicMock()
        mock_prisma.orgmember.find_first = AsyncMock(return_value=None)
        mock_prisma.orgmember.find_unique = AsyncMock(return_value=booted_member)
        mocker.patch("backend.data.db.prisma", mock_prisma)
        mocker.patch(
            "backend.api.features.orgs.db.get_user_default_team",
            AsyncMock(return_value=("org-booted", "ws-default")),
        )

        mock_request = MagicMock()
        mock_request.headers = {}

        ctx = await get_request_context(mock_request, {"sub": "seeded-user"})

        assert ctx.org_id == "org-booted"
        assert ctx.user_id == "seeded-user"

    @pytest.mark.asyncio
    async def test_fresh_user_with_bootstrapped_personal_org_resolves(self, mocker):
        """A freshly signed-up user whose personal org was bootstrapped at
        creation resolves cleanly (no X-Org-Id header, no 400). This is the
        state get_or_create_user's ensure_personal_org now guarantees."""
        from autogpt_libs.auth.dependencies import get_request_context

        personal_member = _make_member(
            orgId="org-personal", userId="fresh-user", isOwner=True, isAdmin=True
        )

        mock_prisma = MagicMock()
        # No X-Org-Id header -> falls back to the user's personal org.
        mock_prisma.orgmember.find_first = AsyncMock(return_value=personal_member)
        # OrgMember validation lookup for that org.
        mock_prisma.orgmember.find_unique = AsyncMock(return_value=personal_member)
        mocker.patch("backend.data.db.prisma", mock_prisma)

        mock_request = MagicMock()
        mock_request.headers = {}

        ctx = await get_request_context(mock_request, {"sub": "fresh-user"})

        assert ctx.org_id == "org-personal"
        assert ctx.user_id == "fresh-user"
        assert ctx.is_org_owner is True

    @pytest.mark.asyncio
    async def test_explicit_team_header_rejects_nonmember_instead_of_widening(
        self, mocker
    ):
        from autogpt_libs.auth.dependencies import get_request_context

        member = _make_member(isOwner=False, isAdmin=False)
        # The team read with the membership comes back without the caller's
        # membership in it.
        team = _make_workspace(id="ws-private")
        team.Members = []
        member.Org.Teams = [team]
        mock_prisma = MagicMock()
        mock_prisma.orgmember.find_unique = AsyncMock(return_value=member)
        mocker.patch("backend.data.db.prisma", mock_prisma)

        mock_request = MagicMock()
        mock_request.headers = {"X-Org-Id": ORG_ID, "X-Team-Id": "ws-private"}

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await get_request_context(mock_request, {"sub": USER_ID})

        assert exc_info.value.status_code == 403
        assert "active member of this workspace" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_explicit_team_header_keeps_valid_membership(self, mocker):
        from autogpt_libs.auth.dependencies import get_request_context

        team_member = _make_ws_member(
            workspaceId=WS_ID,
            isAdmin=True,
            isBillingManager=True,
        )
        member = _make_member(isOwner=False, isAdmin=False)
        # The named team comes with the membership, with the caller's active
        # membership in it.
        team = _make_workspace(id=WS_ID)
        team.Members = [team_member]
        member.Org.Teams = [team]
        mock_prisma = MagicMock()
        mock_prisma.orgmember.find_unique = AsyncMock(return_value=member)
        mocker.patch("backend.data.db.prisma", mock_prisma)

        mock_request = MagicMock()
        mock_request.headers = {"X-Org-Id": ORG_ID, "X-Team-Id": WS_ID}

        ctx = await get_request_context(mock_request, {"sub": USER_ID})

        assert ctx.team_id == WS_ID
        assert ctx.is_team_admin is True
        assert ctx.is_team_billing_manager is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "archived_at, expected_team", [(None, "team-1"), (FIXED_NOW, None)]
    )
    async def test_an_archived_team_header_is_rejected_instead_of_widening(
        self, mocker, archived_at, expected_team
    ):
        """An archived team is no longer a usable scope, so the explicit header
        fails closed (403) rather than widening to org-home. The read asks for
        the named team only while it is live, so an archived one doesn't come
        back."""
        from autogpt_libs.auth.dependencies import get_request_context

        member = _make_member(userId=USER_ID)
        team = _make_workspace(id="team-1", archivedAt=archived_at)
        team.Members = [_make_ws_member(workspaceId="team-1", userId=USER_ID)]
        member.Org.Teams = [team] if archived_at is None else []
        mock_prisma = MagicMock()
        mock_prisma.orgmember.find_unique = AsyncMock(return_value=member)
        mocker.patch("backend.data.db.prisma", mock_prisma)

        mock_request = MagicMock()
        mock_request.headers = {"X-Org-Id": ORG_ID, "X-Team-Id": "team-1"}

        if expected_team is None:
            with pytest.raises(fastapi.HTTPException) as exc_info:
                await get_request_context(mock_request, {"sub": USER_ID})
            assert exc_info.value.status_code == 403
        else:
            ctx = await get_request_context(mock_request, {"sub": USER_ID})
            assert ctx.org_id == ORG_ID
            assert ctx.team_id == expected_team
        read = mock_prisma.orgmember.find_unique.await_args
        assert read is not None
        assert read.kwargs["include"]["Org"]["include"]["Teams"]["where"] == {
            "id": "team-1",
            "archivedAt": None,
        }


# ============================================================================
# PR REVIEW BUG TESTS — written as xfail first, fixed after
# ============================================================================


class TestPRReviewBugs:
    """Tests for bugs identified in PR review comments.

    Written TDD-style: xfail tests first, then fix the code, then remove xfail.
    """

    @pytest.fixture(autouse=True)
    def setup(self, mocker):
        self.prisma = MagicMock()
        self.prisma.execute_raw = AsyncMock()
        self.prisma.orgmember.count = AsyncMock(return_value=0)
        self.prisma.team.count = AsyncMock(return_value=0)
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        mocker.patch("backend.api.features.orgs.invitation_routes.prisma", self.prisma)
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)
        mocker.patch(
            "backend.api.features.orgs.db.transaction",
            _fake_transaction(self.prisma),
        )

        tx = MagicMock()
        tx.__aenter__ = AsyncMock(return_value=self.prisma)
        tx.__aexit__ = AsyncMock(return_value=False)
        self.prisma.tx.return_value = tx
        _configure_membership_lock(mocker)
        mocker.patch(
            "backend.api.features.orgs.team_db.execute_raw_with_schema",
            new_callable=AsyncMock,
            return_value=1,
        )

    # --- Bug: invitation routes missing _verify_org_path ---

    @pytest.mark.asyncio
    async def test_create_invitation_rejects_mismatched_org_id(self):
        """create_invitation should reject when ctx.org_id != path org_id."""

        ctx = _owner_ctx(org_id="org-A")
        request = MagicMock()
        request.email = "test@test.com"
        request.is_admin = False
        request.is_billing_manager = False
        request.team_ids = []

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await create_invitation(org_id="org-B", request=request, ctx=ctx)
        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_revoke_invitation_rejects_mismatched_org_id(self):
        """revoke_invitation should reject when ctx.org_id != path org_id."""
        from backend.api.features.orgs.invitation_routes import revoke_invitation

        ctx = _owner_ctx(org_id="org-A")

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await revoke_invitation(org_id="org-B", invitation_id="inv-1", ctx=ctx)
        assert exc_info.value.status_code == 403

    # --- Bug: decline_invitation allows any user ---

    @pytest.mark.asyncio
    async def test_decline_invitation_requires_matching_email(self):
        """Only the invited user (by email) should be able to decline."""
        from backend.api.features.orgs.invitation_routes import decline_invitation

        inv = MagicMock()
        inv.acceptedAt = None
        inv.revokedAt = None
        inv.expiresAt = datetime.now(timezone.utc) + timedelta(days=7)
        inv.email = "alice@example.com"
        inv.Org = _make_org()
        self.prisma.orginvitation.find_unique = AsyncMock(return_value=inv)

        # Bob tries to decline Alice's invitation
        user = MagicMock()
        user.email = "bob@example.com"
        self.prisma.user.find_unique = AsyncMock(return_value=user)

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await decline_invitation(token="tok-1", user_id="bob-id")
        assert exc_info.value.status_code == 403

    # --- Bug: create_org missing OrgBalance ---

    @pytest.mark.asyncio
    async def test_create_org_creates_org_balance(self):
        """Team org creation should create an OrgBalance(balance=0) row."""
        from backend.api.features.orgs.db import create_org

        self.prisma.organization.find_unique = AsyncMock(return_value=None)
        self.prisma.organizationalias.find_unique = AsyncMock(return_value=None)
        self.prisma.organization.create = AsyncMock(return_value=_make_org())
        self.prisma.orgmember.create = AsyncMock()
        self.prisma.team.create = AsyncMock(return_value=_make_workspace())
        self.prisma.teammember.create = AsyncMock()
        self.prisma.organizationprofile.create = AsyncMock()
        self.prisma.organizationseatassignment.create = AsyncMock()
        self.prisma.orgbalance.create = AsyncMock()
        self.prisma.orgaccessgrant.find_unique = AsyncMock(return_value=None)
        self.prisma.query_raw = AsyncMock(return_value=[])

        await create_org(name="Test", slug="test", user_id=USER_ID)

        self.prisma.orgbalance.create.assert_called_once()
        balance_data = self.prisma.orgbalance.create.call_args[1]["data"]
        assert balance_data["balance"] == 0

    # --- Bug: transfer_ownership self-transfer ---

    @pytest.mark.asyncio
    async def test_transfer_ownership_to_self_rejected(self):
        """Transferring ownership to yourself should be rejected."""
        from backend.api.features.orgs.db import transfer_ownership

        owner = _make_member(userId=USER_ID, isOwner=True)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=owner)

        with pytest.raises(ValueError, match="same user"):
            await transfer_ownership(ORG_ID, USER_ID, USER_ID)

    # --- Bug: join_team doesn't verify org membership ---

    @pytest.mark.asyncio
    async def test_join_team_requires_org_membership(self, mocker):
        """join_team should verify user is actually an org member."""
        from backend.api.features.orgs.team_db import join_team

        ws = _make_workspace(joinPolicy="OPEN")
        self.prisma.team.find_unique = AsyncMock(return_value=ws)
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        # User is NOT an org member
        self.prisma.orgmember.find_unique = AsyncMock(return_value=None)
        mocker.patch(
            "backend.api.features.orgs.team_db.lock_live_org_permission_scope",
            new=AsyncMock(return_value=None),
        )

        with pytest.raises(ValueError, match="not an active member"):
            await join_team(WS_ID, "non-member-user", ORG_ID)

    # --- Bug: workspace create/delete missing org path check ---

    @pytest.mark.asyncio
    async def test_workspace_create_route_rejects_mismatched_org(self):
        """create_team route should verify ctx.org_id == path org_id."""
        from backend.api.features.orgs.team_routes import create_team

        ctx = _owner_ctx(org_id="org-A")
        request = MagicMock()
        request.name = "Test"
        request.description = None
        request.join_policy = "OPEN"

        with pytest.raises(fastapi.HTTPException) as exc_info:
            await create_team(org_id="org-B", request=request, ctx=ctx)
        assert exc_info.value.status_code == 403


class TestPRReviewBugsRound2:
    """Second round of PR review bugs — TDD: xfail first, fix, remove xfail."""

    @pytest.fixture(autouse=True)
    def setup(self, mocker):
        self.prisma = MagicMock()
        self.prisma.user.find_unique = AsyncMock(return_value=None)
        self.prisma.orginvitation.update_many = AsyncMock()
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        mocker.patch(
            "backend.api.features.orgs.db.transaction",
            _fake_transaction(self.prisma),
        )
        self.mirror = mocker.patch.object(
            general_team, "mirror_org_roles", new=AsyncMock()
        )
        tx = MagicMock()
        tx.__aenter__ = AsyncMock(return_value=self.prisma)
        tx.__aexit__ = AsyncMock(return_value=False)
        self.prisma.tx.return_value = tx
        _configure_membership_lock(mocker)
        mocker.patch(
            "backend.api.features.orgs.team_db.execute_raw_with_schema",
            new_callable=AsyncMock,
            return_value=1,
        )
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)

    # --- Bug: update_org_member bare next() raises StopIteration ---

    @pytest.mark.asyncio
    async def test_update_org_member_missing_member_after_update_raises_not_found(self):
        """If the member disappears between update and re-fetch, should raise
        NotFoundError not StopIteration."""
        from backend.api.features.orgs.db import update_org_member

        member = _make_member(userId=OTHER_USER_ID, isOwner=False)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=member)
        self.prisma.orgmember.update = AsyncMock()
        # list_org_members returns empty — member was deleted concurrently
        self.prisma.orgmember.find_many = AsyncMock(return_value=[])

        with pytest.raises(NotFoundError):
            await update_org_member(
                ORG_ID, OTHER_USER_ID, is_admin=True, is_billing_manager=None
            )

    @pytest.mark.asyncio
    async def test_update_org_member_promotion_syncs_default_team_admin(self):
        """Promoting an org admin mirrors isAdmin onto the default-workspace
        TeamMember — otherwise team-scoped permission checks stay denied."""
        from backend.api.features.orgs.db import update_org_member

        member = _make_member(userId=OTHER_USER_ID, isOwner=False)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=member)
        self.prisma.orgmember.update = AsyncMock()
        promoted = _make_member(userId=OTHER_USER_ID, isAdmin=True)
        self.prisma.orgmember.find_many = AsyncMock(return_value=[promoted])

        await update_org_member(
            ORG_ID, OTHER_USER_ID, is_admin=True, is_billing_manager=None
        )

        self.mirror.assert_awaited_once_with(self.prisma, ORG_ID, [OTHER_USER_ID])

    @pytest.mark.asyncio
    async def test_update_org_billing_role_syncs_default_workspace(self):
        from backend.api.features.orgs.db import update_org_member

        member = _make_member(userId=OTHER_USER_ID, isOwner=False)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=member)
        self.prisma.orgmember.update = AsyncMock()
        updated = _make_member(userId=OTHER_USER_ID, isBillingManager=True)
        self.prisma.orgmember.find_many = AsyncMock(return_value=[updated])

        await update_org_member(
            ORG_ID, OTHER_USER_ID, is_admin=False, is_billing_manager=True
        )

        self.mirror.assert_awaited_once_with(self.prisma, ORG_ID, [OTHER_USER_ID])

    # --- Bug: test_assign_seat asserts wrong seat type ---

    @pytest.mark.asyncio
    async def test_assign_seat_returns_requested_type(self):
        """assign_seat should return the seat type that was requested, not the mock default."""
        from backend.data.org_credit import assign_seat

        # Mock returns the requested values
        mock_prisma = MagicMock()
        mock_prisma.organizationseatassignment.upsert = AsyncMock(
            return_value=MagicMock(userId="u1", seatType="PAID", status="ACTIVE")
        )

        import backend.data.org_credit

        original = backend.data.org_credit.prisma
        backend.data.org_credit.prisma = mock_prisma
        try:
            result = await assign_seat("org-1", "u1", seat_type="PAID")
            assert result["seatType"] == "PAID"
        finally:
            backend.data.org_credit.prisma = original

    # --- Bug: add_team_member doesn't verify workspace belongs to org ---

    @pytest.mark.asyncio
    async def test_add_team_member_verifies_workspace_in_org(self):
        """add_team_member should verify the workspace actually belongs to
        the claimed org, not just that the user is in the org."""
        from backend.api.features.orgs.team_db import add_team_member

        # User is an org member of org-A
        self.prisma.orgmember.find_unique = AsyncMock(
            return_value=_make_member(orgId="org-A")
        )
        # But the workspace belongs to org-B
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(orgId="org-B")
        )

        with pytest.raises(ValueError, match="does not belong"):
            await add_team_member(ws_id=WS_ID, user_id=OTHER_USER_ID, org_id="org-A")


class TestInvitationSeeding:
    """Create-time validation of invitation team seeding."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.organization.find_unique = AsyncMock(return_value=_make_org())
        mocker.patch("backend.api.features.orgs.invitation_routes.prisma", self.prisma)
        mocker.patch(
            "backend.api.features.orgs.invitation_routes.transaction",
            _fake_transaction(self.prisma),
        )
        _configure_membership_lock(mocker)
        self.prisma.organization.find_unique = AsyncMock(
            return_value=MagicMock(isPersonal=False)
        )
        self.prisma.user.find_first = AsyncMock(return_value=None)
        self.prisma.orgmember.find_unique = AsyncMock(return_value=None)
        self.prisma.orginvitation.find_many = AsyncMock(return_value=[])

    @pytest.mark.asyncio
    async def test_a_personal_organization_cannot_invite(self):
        """A personal organization bills only its owner, so an invitee could
        join but never run anything: the invitation is refused instead."""
        from backend.api.features.orgs.invitation_routes import create_invitation
        from backend.api.features.orgs.model import CreateInvitationRequest

        self.prisma.organization.find_unique = AsyncMock(
            return_value=MagicMock(isPersonal=True)
        )
        self.prisma.orginvitation.create = AsyncMock()

        with pytest.raises(fastapi.HTTPException) as exc:
            await create_invitation(
                org_id=ORG_ID,
                request=CreateInvitationRequest(email="new@example.com"),
                ctx=_member_ctx(org_id=ORG_ID),
            )

        assert exc.value.status_code == 409
        assert "team organization" in exc.value.detail
        self.prisma.orginvitation.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_invitation_into_a_personal_org_is_refused(self):
        """A personal org bills only its owner, so a member could join it but
        never run anything there."""

        self.prisma.organization.find_unique = AsyncMock(
            return_value=_make_org(isPersonal=True)
        )
        self.prisma.orginvitation.create = AsyncMock()

        with pytest.raises(fastapi.HTTPException) as exc:
            await create_invitation(
                org_id=ORG_ID,
                request=CreateInvitationRequest(email="new@example.com"),
                ctx=_member_ctx(org_id=ORG_ID),
            )

        assert exc.value.status_code == 409
        assert "team organization" in exc.value.detail
        self.prisma.orginvitation.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_invitation_into_a_team_org_is_stored(self):
        self.prisma.organization.find_unique = AsyncMock(
            return_value=_make_org(isPersonal=False)
        )
        created = MagicMock()
        created.id = "inv-4"
        created.token = "tok-team"
        created.email = "new@example.com"
        created.isAdmin = False
        created.isBillingManager = False
        created.expiresAt = datetime.now(timezone.utc) + timedelta(days=3)
        created.createdAt = FIXED_NOW
        created.teamIds = []
        self.prisma.orginvitation.create = AsyncMock(return_value=created)

        result = await create_invitation(
            org_id=ORG_ID,
            request=CreateInvitationRequest(email="new@example.com"),
            ctx=_member_ctx(org_id=ORG_ID),
        )

        assert result.token == "tok-team"
        self.prisma.orginvitation.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_create_invitation_rejects_foreign_team_ids(self):
        """An invitation must not be seedable with team IDs from another
        org — otherwise accept-time seeding silently no-ops and the
        inviter never learns the invite was poisoned/wrong."""

        foreign_team = MagicMock()
        foreign_team.id = "team-foreign"
        foreign_team.orgId = "org-OTHER"
        self.prisma.team.find_many = AsyncMock(return_value=[foreign_team])
        self.prisma.orginvitation.create = AsyncMock()

        with pytest.raises(fastapi.HTTPException) as exc:
            await create_invitation(
                org_id=ORG_ID,
                request=CreateInvitationRequest(
                    email="new@example.com",
                    team_ids=["team-foreign"],
                ),
                ctx=_member_ctx(org_id=ORG_ID),
            )

        assert exc.value.status_code == 400
        self.prisma.orginvitation.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_create_invitation_accepts_own_org_teams(self):
        own_team = MagicMock()
        own_team.id = "team-own"
        own_team.orgId = ORG_ID
        own_team.archivedAt = None
        self.prisma.team.find_many = AsyncMock(return_value=[own_team])

        created = MagicMock()
        created.id = "inv-2"
        created.token = "tok-xyz"
        created.email = "new@example.com"
        created.orgId = ORG_ID
        created.isAdmin = False
        created.isBillingManager = False
        created.expiresAt = datetime.now(timezone.utc) + timedelta(days=3)
        created.createdAt = FIXED_NOW
        created.invitedByUserId = USER_ID
        created.teamIds = ["team-own"]
        created.acceptedAt = None
        created.revokedAt = None
        self.prisma.orginvitation.create = AsyncMock(return_value=created)

        result = await create_invitation(
            org_id=ORG_ID,
            request=CreateInvitationRequest(
                email="new@example.com",
                team_ids=["team-own"],
            ),
            ctx=_member_ctx(org_id=ORG_ID),
        )

        assert result is not None
        self.prisma.orginvitation.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_invitation_stores_the_email_trimmed_and_lowercased(
        self,
    ):
        created = MagicMock()
        created.id = "inv-3"
        created.token = "tok-norm"
        created.email = "foo@example.com"
        created.isAdmin = False
        created.isBillingManager = False
        created.expiresAt = datetime.now(timezone.utc) + timedelta(days=3)
        created.createdAt = FIXED_NOW
        created.teamIds = []
        self.prisma.orginvitation.create = AsyncMock(return_value=created)

        await create_invitation(
            org_id=ORG_ID,
            request=CreateInvitationRequest(email="  Foo@Example.COM "),
            ctx=_member_ctx(org_id=ORG_ID),
        )

        data = self.prisma.orginvitation.create.call_args.kwargs["data"]
        assert data["email"] == "foo@example.com"

    @pytest.mark.asyncio
    async def test_create_invitation_rejects_an_archived_team(self):
        archived = MagicMock()
        archived.id = "team-archived"
        archived.orgId = ORG_ID
        archived.archivedAt = FIXED_NOW
        self.prisma.team.find_many = AsyncMock(return_value=[archived])
        self.prisma.orginvitation.create = AsyncMock()

        with pytest.raises(fastapi.HTTPException) as exc:
            await create_invitation(
                org_id=ORG_ID,
                request=CreateInvitationRequest(
                    email="new@example.com", team_ids=["team-archived"]
                ),
                ctx=_member_ctx(org_id=ORG_ID),
            )

        assert exc.value.status_code == 400
        self.prisma.orginvitation.create.assert_not_called()

    @pytest.mark.parametrize("email", ["", "   "])
    def test_create_invitation_rejects_a_blank_email(self, email):
        with pytest.raises(ValidationError):
            CreateInvitationRequest(email=email)


class TestPersonalOrgBootstrapOnDemand:
    """Users created AFTER the startup migration (every new signup) must
    get a personal org on first touch — without this, their first API
    call fails with 'No organization context available' (live-repro'd)."""

    @pytest.fixture(autouse=True)
    def _mocks(self, mocker):
        from backend.api.features.orgs import db as org_db

        self.prisma = MagicMock()
        self.prisma.orgmember.count = AsyncMock(return_value=1)
        mocker.patch("backend.api.features.orgs.db.prisma", self.prisma)
        self.redis = MagicMock()
        self.redis.set = AsyncMock(return_value=True)
        self.redis.delete = AsyncMock()
        mocker.patch(
            "backend.data.redis_client.get_redis_async",
            AsyncMock(return_value=self.redis),
        )
        self.create_org = mocker.patch.object(
            org_db,
            "_create_personal_org_for_user",
            AsyncMock(return_value=MagicMock(id="org-new")),
        )

    @pytest.mark.asyncio
    async def test_new_user_gets_personal_org_bootstrapped(self):
        from backend.api.features.orgs.db import get_user_default_team

        user = MagicMock()
        user.email = "newbie@example.com"
        user.name = None
        self.prisma.orgmember.find_first = AsyncMock(return_value=None)
        self.prisma.user.find_unique = AsyncMock(return_value=user)
        default_team = MagicMock()
        default_team.id = "team-new"
        self.prisma.team.find_first = AsyncMock(return_value=default_team)

        org_id, team_id = await get_user_default_team("new-user")

        assert org_id == "org-new"
        assert team_id == "team-new"
        self.create_org.assert_awaited_once()
        # Redis lock held around the bootstrap (parallel first requests)
        self.redis.set.assert_awaited_once()
        assert self.redis.set.await_args.kwargs.get("nx") is True

    @pytest.mark.asyncio
    async def test_existing_user_skips_bootstrap(self):
        from backend.api.features.orgs.db import get_user_default_team

        member = MagicMock()
        member.orgId = "org-existing"
        self.prisma.orgmember.find_first = AsyncMock(return_value=member)
        default_team = MagicMock()
        default_team.id = "team-existing"
        self.prisma.team.find_first = AsyncMock(return_value=default_team)

        org_id, team_id = await get_user_default_team("old-user")

        assert org_id == "org-existing"
        self.create_org.assert_not_called()
        self.redis.set.assert_not_called()

    @pytest.mark.asyncio
    async def test_lock_loser_waits_for_winner(self, mocker):
        from backend.api.features.orgs.db import get_user_default_team

        mocker.patch("backend.api.features.orgs.db.sleep", AsyncMock())
        self.redis.set = AsyncMock(return_value=None)  # lock not acquired
        member = MagicMock()
        member.orgId = "org-from-winner"
        # First check misses; poll inside the wait loop finds the row the
        # lock winner created.
        self.prisma.orgmember.find_first = AsyncMock(side_effect=[None, member])
        default_team = MagicMock()
        default_team.id = "team-w"
        self.prisma.team.find_first = AsyncMock(return_value=default_team)

        org_id, _ = await get_user_default_team("racing-user")

        assert org_id == "org-from-winner"
        self.create_org.assert_not_called()

    @staticmethod
    def _personal_member(org_id: str, member_ids: list[str]) -> MagicMock:
        """An owner's membership row with its personal org and that org's
        default team, whose active members are *member_ids*."""
        team = MagicMock(
            id=f"{org_id}-default",
            slug=None,
            description=None,
            isDefault=True,
            joinPolicy="OPEN",
            expertManagers="ADMINS",
            orgId=org_id,
            createdAt=datetime(2026, 12, 1, tzinfo=timezone.utc),
            # Active members, none with a use recorded yet (no TeamMemberUse).
            Members=[
                MagicMock(
                    userId=user_id,
                    isAdmin=index == 0,
                    joinedAt=datetime(2026, 12, 2, tzinfo=timezone.utc),
                    Use=None,
                )
                for index, user_id in enumerate(member_ids)
            ],
        )
        team.name = "Default"
        org = MagicMock(
            id=org_id,
            slug=org_id,
            avatarUrl=None,
            description=None,
            isPersonal=True,
            createdAt=datetime(2026, 12, 1, tzinfo=timezone.utc),
            settings=None,
            Teams=[team],
        )
        org.name = "Me"
        return MagicMock(orgId=org_id, Org=org)

    @pytest.mark.asyncio
    async def test_personal_context_reads_the_org_and_its_default_team_at_once(self):
        from backend.api.features.orgs.db import get_personal_org_context

        self.prisma.orgmember.find_first = AsyncMock(
            return_value=self._personal_member("org-existing", ["old-user", "other"])
        )

        context = await get_personal_org_context("old-user")

        assert context is not None
        org, team = context
        assert org.id == "org-existing"
        assert team is not None
        assert (team.id, team.is_member, team.member_count) == (
            "org-existing-default",
            True,
            2,
        )
        # The caller's own row, as the list reads it: their role, and when
        # they joined, since they haven't used the team yet.
        assert team.is_team_admin is True
        assert team.last_used_at == datetime(2026, 12, 2, tzinfo=timezone.utc)
        # One read, of the canonical personal org: the oldest one the caller
        # owns, as get_user_default_team finds it.
        self.prisma.orgmember.find_first.assert_awaited_once()
        query = self.prisma.orgmember.find_first.await_args.kwargs
        assert query["where"] == {
            "userId": "old-user",
            "isOwner": True,
            "Org": {"isPersonal": True, "deletedAt": None},
        }
        assert query["order"] == {"createdAt": "asc"}
        # The default team as the workspace list reads it: not archived, and
        # only its active members count toward is_member and member_count.
        teams = query["include"]["Org"]["include"]["Teams"]
        assert teams["where"] == DEFAULT_TEAM_WHERE
        assert teams["order_by"] == DEFAULT_TEAM_ORDER
        assert teams["include"] == {
            "Members": {"where": {"status": "ACTIVE"}, "include": {"Use": True}}
        }
        self.create_org.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_default_team_read_matches_the_personal_context_read(self):
        """`get_user_default_team`, which the request context and credentials
        fall back on, takes the default team as the read behind
        ``/api/orgs/default`` does: live, oldest first."""
        from backend.api.features.orgs.db import get_user_default_team

        self.prisma.orgmember.find_first = AsyncMock(
            return_value=MagicMock(orgId="org-existing")
        )
        self.prisma.team.find_first = AsyncMock(
            return_value=MagicMock(id="org-existing-default")
        )

        assert await get_user_default_team("old-user") == (
            "org-existing",
            "org-existing-default",
        )
        query = self.prisma.team.find_first.await_args.kwargs
        assert query["where"] == {"orgId": "org-existing", **DEFAULT_TEAM_WHERE}
        assert query["order"] == DEFAULT_TEAM_ORDER

    @pytest.mark.asyncio
    async def test_personal_context_says_when_the_caller_is_not_in_the_default_team(
        self,
    ):
        """The web app opens the workspace only from a team the caller is in,
        so `is_member` has to come from the team's members."""
        from backend.api.features.orgs.db import get_personal_org_context

        self.prisma.orgmember.find_first = AsyncMock(
            return_value=self._personal_member("org-existing", ["someone-else"])
        )

        context = await get_personal_org_context("old-user")

        assert context is not None
        _, team = context
        assert team is not None
        assert (team.is_member, team.member_count) == (False, 1)

    @pytest.mark.asyncio
    async def test_personal_context_without_a_default_team_has_no_team(self):
        from backend.api.features.orgs.db import get_personal_org_context

        member = self._personal_member("org-existing", ["old-user"])
        member.Org.Teams = []
        self.prisma.orgmember.find_first = AsyncMock(return_value=member)

        context = await get_personal_org_context("old-user")

        assert context is not None
        org, team = context
        assert org.id == "org-existing"
        assert team is None

    @pytest.mark.asyncio
    async def test_personal_context_bootstraps_a_new_users_org_first(self):
        from backend.api.features.orgs.db import get_personal_org_context

        user = MagicMock()
        user.email = "newbie@example.com"
        user.name = None
        self.prisma.user.find_unique = AsyncMock(return_value=user)
        # The first read finds no org, nor does the check under the lock; the
        # read after the bootstrap does.
        self.prisma.orgmember.find_first = AsyncMock(
            side_effect=[None, None, self._personal_member("org-new", ["new-user"])]
        )

        context = await get_personal_org_context("new-user")

        assert context is not None
        assert context[0].id == "org-new"
        self.create_org.assert_awaited_once()
        # The read after the bootstrap asks for the default team as the first
        # read does: the stand-in answers any read with the team, so only the
        # query shows it.
        first, *_, after = self.prisma.orgmember.find_first.await_args_list
        assert first.kwargs["include"]["Org"]["include"]["Teams"]
        assert after.kwargs["include"] == first.kwargs["include"]


# ═══════════════════════════════════════════════════════════════════════════════
# SECRT-2453: Manage teams by target ws_id, independent of active-team header
# ═══════════════════════════════════════════════════════════════════════════════


def _mgmt_ctx(
    *,
    user_id=USER_ID,
    org_id=ORG_ID,
    team_id=None,
    org_owner=False,
    org_admin=False,
    team_admin=False,
) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id=team_id,
        is_org_owner=org_owner,
        is_org_admin=org_admin,
        is_org_billing_manager=False,
        is_team_admin=team_admin,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


class TestTeamManagementByTeamId:
    """Mutating team routes authorize against the target team in the URL path.

    Allowed for an admin of that team OR an org admin (MANAGE_WORKSPACES),
    regardless of the caller's active-team (X-Team-Id) context. Exercises the
    real ``_authorize_team_management`` helper against a mocked Prisma boundary.
    """

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.execute_raw = AsyncMock()
        self.prisma.teammember.group_by = AsyncMock(return_value=[])
        self.current_ctx = _mgmt_ctx()

        @asynccontextmanager
        async def live_context(*_args, **_kwargs):
            yield self.current_ctx

        mocker.patch(
            "backend.api.features.orgs.team_routes.live_org_context_barrier",
            live_context,
        )
        self.prisma.apikey.update_many = AsyncMock(return_value=0)
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)
        mocker.patch.object(team_details, "_workflow_counts", return_value={})
        # Routes team_db's transactions through the mocked client and stubs the
        # owned-resource checks a removal runs.
        _configure_team_removal_mocks(mocker, self.prisma)

    def _team_rows(self, **rows_by_user):
        """Answer TeamMember lookups per user: the caller's admin check and
        team_db's target-member lookup share one mocked ``find_unique``."""

        async def find_unique(where, include=None):
            return rows_by_user.get(where["teamId_userId"]["userId"])

        self.prisma.teammember.find_unique = AsyncMock(side_effect=find_unique)

    def _looked_up_users(self) -> set[str]:
        return {
            c.kwargs["where"]["teamId_userId"]["userId"]
            for c in self.prisma.teammember.find_unique.await_args_list
        }

    @pytest.fixture
    def _app_and_client(self):
        from fastapi.responses import JSONResponse

        from backend.api.features.orgs.team_routes import router

        app = fastapi.FastAPI()
        app.include_router(router, prefix="/api/orgs/{org_id}/workspaces")

        # Mirror the production mapping of NotFoundError -> 404 (registered on
        # the real app in rest_api.py) so cross-org lookups surface as 404.
        async def _not_found(request, exc):
            return JSONResponse(status_code=404, content={"detail": str(exc)})

        app.add_exception_handler(NotFoundError, _not_found)
        self.app = app
        client = fastapi.testclient.TestClient(app)
        yield app, client
        app.dependency_overrides.clear()

    def _use_ctx(self, ctx: RequestContext):
        from autogpt_libs.auth import get_request_context

        self.current_ctx = ctx
        self.app.dependency_overrides[get_request_context] = lambda: ctx

    # --- team settings update (PATCH /{ws_id}) ------------------------------

    def test_team_admin_updates_settings_without_active_team_context(
        self, _app_and_client
    ):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        self.prisma.teammember.find_unique = AsyncMock(
            return_value=_make_ws_member(
                workspaceId=WS_ID, userId=USER_ID, isAdmin=True
            )
        )
        self.prisma.team.update = AsyncMock(
            return_value=_make_workspace(id=WS_ID, name="Renamed", isDefault=False)
        )
        _answer_writes_as_the_list(
            self.prisma,
            _make_ws_member(workspaceId=WS_ID, userId=USER_ID, isAdmin=True),
        )
        # No active team: team_id is None (no X-Team-Id header).
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, team_id=None, team_admin=False))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 200
        self.prisma.team.update.assert_awaited_once()
        # The admin lookup must target the URL's ws_id, not the caller's
        # (absent) active team.
        self.prisma.teammember.find_unique.assert_awaited_with(
            where={"teamId_userId": {"teamId": WS_ID, "userId": USER_ID}}
        )

    def test_org_admin_updates_team_they_do_not_belong_to(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # Org admin is not a member of the target team.
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.team.update = AsyncMock(
            return_value=_make_workspace(id=WS_ID, name="Renamed", isDefault=False)
        )
        _answer_writes_as_the_list(self.prisma)
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 200
        self.prisma.team.update.assert_awaited_once()
        # Org permission short-circuits before the team-admin lookup.
        self.prisma.teammember.find_unique.assert_not_awaited()

    def test_plain_org_member_cannot_update_team(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.team.update = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=OTHER_USER_ID))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 403
        self.prisma.team.update.assert_not_awaited()

    def test_admin_of_different_team_cannot_update_target(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # No admin row for the *target* team, even though the caller's active
        # team ("ws-other") has them as admin.
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.team.update = AsyncMock()
        self._use_ctx(
            _mgmt_ctx(user_id=OTHER_USER_ID, team_id="ws-other", team_admin=True)
        )

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 403
        self.prisma.team.update.assert_not_awaited()
        self.prisma.teammember.find_unique.assert_awaited_with(
            where={"teamId_userId": {"teamId": WS_ID, "userId": OTHER_USER_ID}}
        )

    # --- member role update (PATCH /{ws_id}/members/{uid}) ------------------

    def _stub_member_update(self):
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        self.prisma.teammember.update = AsyncMock(
            return_value=_make_ws_member(
                workspaceId=WS_ID, userId=OTHER_USER_ID, isAdmin=True
            )
        )

    def test_team_admin_updates_member_without_active_team_context(
        self, _app_and_client
    ):
        _, client = _app_and_client
        self._stub_member_update()
        self._team_rows(
            **{
                USER_ID: _make_ws_member(
                    workspaceId=WS_ID, userId=USER_ID, isAdmin=True
                ),
                OTHER_USER_ID: _make_ws_member(workspaceId=WS_ID, userId=OTHER_USER_ID),
            }
        )
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, team_id=None))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}",
            json={"is_admin": True},
        )

        assert resp.status_code == 200
        self.prisma.teammember.update.assert_awaited_once()

    def test_org_admin_updates_member_of_team_they_do_not_belong_to(
        self, _app_and_client
    ):
        _, client = _app_and_client
        self._stub_member_update()
        self._team_rows(
            **{OTHER_USER_ID: _make_ws_member(workspaceId=WS_ID, userId=OTHER_USER_ID)}
        )
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}",
            json={"is_admin": True},
        )

        assert resp.status_code == 200
        self.prisma.teammember.update.assert_awaited_once()
        # Org permission short-circuits the caller's team-admin lookup; only
        # the target member is read.
        assert self._looked_up_users() == {OTHER_USER_ID}

    def test_plain_org_member_cannot_update_member(self, _app_and_client):
        _, client = _app_and_client
        self._stub_member_update()
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        # Acting on someone else: changing your own role is refused first (400).
        self._use_ctx(_mgmt_ctx(user_id=USER_ID))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}",
            json={"is_admin": True},
        )

        assert resp.status_code == 403
        self.prisma.teammember.update.assert_not_awaited()

    def test_admin_of_different_team_cannot_update_member(self, _app_and_client):
        _, client = _app_and_client
        self._stub_member_update()
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, team_id="ws-other", team_admin=True))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}",
            json={"is_admin": True},
        )

        assert resp.status_code == 403
        self.prisma.teammember.update.assert_not_awaited()

    # --- member add (POST /{ws_id}/members) ---------------------------------

    def test_team_admin_adds_member_without_active_team_context(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # Caller is an active admin of the target team; no X-Team-Id header.
        # The new member has no row yet.
        self._team_rows(
            **{
                USER_ID: _make_ws_member(
                    workspaceId=WS_ID, userId=USER_ID, isAdmin=True
                )
            }
        )
        self.prisma.orgmember.find_unique = AsyncMock(
            return_value=MagicMock(status="ACTIVE")
        )
        self.prisma.teammember.create = AsyncMock(
            return_value=_make_ws_member(workspaceId=WS_ID, userId=OTHER_USER_ID)
        )
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, team_id=None))

        resp = client.post(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members",
            json={"user_id": OTHER_USER_ID},
        )

        assert resp.status_code == 200
        self.prisma.teammember.create.assert_awaited_once()

    def test_plain_org_member_cannot_add_member(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.teammember.create = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=OTHER_USER_ID))

        resp = client.post(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members",
            json={"user_id": "user-new"},
        )

        assert resp.status_code == 403
        self.prisma.teammember.create.assert_not_awaited()

    # --- member removal (DELETE /{ws_id}/members/{uid}) ---------------------

    def test_org_admin_removes_member_of_team_they_do_not_belong_to(
        self, _app_and_client
    ):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # Only remove_team_member's target lookups hit this (org permission
        # short-circuits before is_admin_of_team); target is not an admin. The
        # removal suspends the membership first, then deletes it.
        active = _make_ws_member(workspaceId=WS_ID, userId=OTHER_USER_ID, isAdmin=False)
        suspended = _make_ws_member(
            workspaceId=WS_ID, userId=OTHER_USER_ID, isAdmin=False, status="SUSPENDED"
        )
        self.prisma.teammember.find_unique = AsyncMock(side_effect=[active, suspended])
        self.prisma.teammember.delete = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.delete(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}"
        )

        assert resp.status_code == 204
        self.prisma.teammember.delete.assert_awaited_once()

    def test_admin_of_different_team_cannot_remove_member(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # No membership row for the *target* team despite the caller's active
        # team ("ws-other") having them as admin.
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.teammember.delete = AsyncMock()
        self._use_ctx(
            _mgmt_ctx(user_id=OTHER_USER_ID, team_id="ws-other", team_admin=True)
        )

        resp = client.delete(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}"
        )

        assert resp.status_code == 403
        self.prisma.teammember.delete.assert_not_awaited()

    # --- is_admin_of_team denial branches -----------------------------------

    def test_active_non_admin_member_cannot_update_team(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # Caller IS an active member of the target team — but not an admin.
        self.prisma.teammember.find_unique = AsyncMock(
            return_value=_make_ws_member(
                workspaceId=WS_ID, userId=USER_ID, isAdmin=False, status="ACTIVE"
            )
        )
        self.prisma.team.update = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=USER_ID))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 403
        self.prisma.team.update.assert_not_awaited()

    @pytest.mark.parametrize("member_status", ["INVITED", "SUSPENDED"])
    def test_non_active_team_admin_cannot_update_team(
        self, _app_and_client, member_status
    ):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # Caller has an admin row for the target team, but is not ACTIVE.
        self.prisma.teammember.find_unique = AsyncMock(
            return_value=_make_ws_member(
                workspaceId=WS_ID, userId=USER_ID, isAdmin=True, status=member_status
            )
        )
        self.prisma.team.update = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=USER_ID))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 403
        self.prisma.team.update.assert_not_awaited()

    # --- cross-org guard ----------------------------------------------------

    def test_caller_from_other_org_is_rejected_before_any_lookup(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock()
        self.prisma.team.update = AsyncMock()
        # Caller's header org context differs from the org in the URL path.
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_id="org-bbb", org_admin=True))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 403
        self.prisma.team.find_unique.assert_not_awaited()
        self.prisma.team.update.assert_not_awaited()

    def test_target_team_in_other_org_is_rejected(self, _app_and_client):
        _, client = _app_and_client
        # Target team belongs to a different org than the caller's context.
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, orgId="org-other", isDefault=False)
        )
        self.prisma.teammember.find_unique = AsyncMock(
            return_value=_make_ws_member(
                workspaceId=WS_ID, userId=USER_ID, isAdmin=True
            )
        )
        self.prisma.team.update = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        # get_team raises NotFoundError because the team is not in ORG_ID.
        assert resp.status_code == 404
        self.prisma.team.update.assert_not_awaited()

    # --- team details and roster (GET /{ws_id}, GET /{ws_id}/members) -------

    @pytest.mark.parametrize("path", ["", "/members"])
    @pytest.mark.parametrize(
        "join_policy, caller_status, org_admin, expected",
        [
            ("PRIVATE", None, False, 404),
            ("PRIVATE", "SUSPENDED", False, 404),
            ("PRIVATE", "ACTIVE", False, 200),
            ("PRIVATE", None, True, 200),
            ("OPEN", None, False, 200),
        ],
    )
    def test_team_reads_follow_the_team_list(
        self, _app_and_client, path, join_policy, caller_status, org_admin, expected
    ):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(
                id=WS_ID, isDefault=False, joinPolicy=join_policy
            )
        )
        self._team_rows(
            **(
                {
                    OTHER_USER_ID: _make_ws_member(
                        workspaceId=WS_ID, userId=OTHER_USER_ID, status=caller_status
                    )
                }
                if caller_status
                else {}
            )
        )

        async def memberships(where, **_kwargs):
            if "userId" in where:
                assert where["userId"] == OTHER_USER_ID
                assert where["status"] == "ACTIVE"
                return (
                    [_make_ws_member(workspaceId=WS_ID, userId=OTHER_USER_ID)]
                    if caller_status == "ACTIVE"
                    else []
                )
            return [_make_ws_member(workspaceId=WS_ID, userId=USER_ID)]

        self.prisma.teammember.find_many = AsyncMock(side_effect=memberships)
        self._use_ctx(_mgmt_ctx(user_id=OTHER_USER_ID, org_admin=org_admin))

        resp = client.get(f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}{path}")

        assert resp.status_code == expected
        if expected == 404:
            # The same answer as for an id that does not exist.
            assert resp.json() == {"detail": f"Workspace {WS_ID} not found"}
            assert all(
                call.kwargs["where"].get("userId") == OTHER_USER_ID
                for call in self.prisma.teammember.find_many.await_args_list
            )


class TestCanonicalPersonalOrgOrdering:
    """The personal-org lookup must agree with auth's oldest-first rule so
    every path resolves the same canonical org when a user briefly has more
    than one."""

    @pytest.mark.asyncio
    async def test_find_personal_org_member_is_ordered_oldest_first(self, mocker):
        from backend.api.features.orgs.db import _find_personal_org_member

        prisma = MagicMock()
        prisma.orgmember.find_first = AsyncMock(return_value=None)
        mocker.patch("backend.api.features.orgs.db.prisma", prisma)

        await _find_personal_org_member("user-1")

        order = prisma.orgmember.find_first.call_args.kwargs["order"]
        assert order == {"createdAt": "asc"}


class TestResolveDefaultTenancy:
    """resolve_default_tenancy is the single best-effort wrapper the
    born-tenanted create paths (executions, library, notifications) share."""

    @pytest.mark.asyncio
    async def test_passes_through_resolved_org_team(self, mocker):
        from backend.api.features.orgs import db as orgs_db

        mocker.patch.object(
            orgs_db,
            "get_user_default_team",
            new=AsyncMock(return_value=("org-x", "team-x")),
        )

        assert await orgs_db.resolve_default_tenancy("u1") == ("org-x", "team-x")

    @pytest.mark.asyncio
    async def test_lookup_exception_yields_none_none(self, mocker):
        from backend.api.features.orgs import db as orgs_db

        mocker.patch.object(
            orgs_db,
            "get_user_default_team",
            new=AsyncMock(side_effect=RuntimeError("bootstrap unavailable")),
        )

        assert await orgs_db.resolve_default_tenancy("u1") == (None, None)


# ═══════════════════════════════════════════════════════════════════════════════
# SECRT-2453: Manage teams by target ws_id, independent of active-team header
# ═══════════════════════════════════════════════════════════════════════════════


def _mgmt_ctx(
    *,
    user_id=USER_ID,
    org_id=ORG_ID,
    team_id=None,
    org_owner=False,
    org_admin=False,
    team_admin=False,
) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id=team_id,
        is_org_owner=org_owner,
        is_org_admin=org_admin,
        is_org_billing_manager=False,
        is_team_admin=team_admin,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


class TestTeamManagementByTeamIdScope:
    """Mutating team routes authorize against the target team in the URL path.

    Allowed for an admin of that team OR an org admin (MANAGE_WORKSPACES),
    regardless of the caller's active-team (X-Team-Id) context. Exercises the
    real ``_authorize_team_management`` helper against a mocked Prisma boundary.
    """

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        self.prisma.apikey.update_many = AsyncMock(return_value=0)
        _configure_mock_client_tx(self.prisma)
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)
        _configure_team_removal_mocks(mocker, self.prisma)
        self.current_ctx = _mgmt_ctx()
        self.target_team_admin = False

        async def authorize(*_args, **_kwargs):
            if self.current_ctx.is_org_admin or self.current_ctx.is_org_owner:
                return self.current_ctx
            return self.current_ctx if self.target_team_admin else None

        mocker.patch(
            "backend.api.features.orgs.team_db.lock_live_org_or_team_permission_scope",
            new=AsyncMock(side_effect=authorize),
        )

    @pytest.fixture
    def _app_and_client(self):
        from fastapi.responses import JSONResponse

        from backend.api.features.orgs.team_routes import router

        app = fastapi.FastAPI()
        app.include_router(router, prefix="/api/orgs/{org_id}/workspaces")

        # Mirror the production mapping of NotFoundError -> 404 (registered on
        # the real app in rest_api.py) so cross-org lookups surface as 404.
        async def _not_found(request, exc):
            return JSONResponse(status_code=404, content={"detail": str(exc)})

        app.add_exception_handler(NotFoundError, _not_found)

        async def _not_authorized(request, exc):
            return JSONResponse(status_code=403, content={"detail": str(exc)})

        app.add_exception_handler(NotAuthorizedError, _not_authorized)
        self.app = app
        client = fastapi.testclient.TestClient(app)
        yield app, client
        app.dependency_overrides.clear()

    def _use_ctx(self, ctx: RequestContext, *, target_team_admin: bool = False):
        from autogpt_libs.auth import get_request_context

        self.current_ctx = ctx
        self.target_team_admin = target_team_admin
        self.app.dependency_overrides[get_request_context] = lambda: ctx

    # --- team settings update (PATCH /{ws_id}) ------------------------------

    def test_team_admin_updates_settings_without_active_team_context(
        self, _app_and_client
    ):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        self.prisma.teammember.find_unique = AsyncMock(
            return_value=_make_ws_member(
                workspaceId=WS_ID, userId=USER_ID, isAdmin=True
            )
        )
        self.prisma.team.update = AsyncMock(
            return_value=_make_workspace(id=WS_ID, name="Renamed", isDefault=False)
        )
        _answer_writes_as_the_list(
            self.prisma,
            _make_ws_member(workspaceId=WS_ID, userId=USER_ID, isAdmin=True),
        )
        # No active team: team_id is None (no X-Team-Id header).
        self._use_ctx(
            _mgmt_ctx(user_id=USER_ID, team_id=None, team_admin=False),
            target_team_admin=True,
        )

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 200
        self.prisma.team.update.assert_awaited_once()

    def test_org_admin_updates_team_they_do_not_belong_to(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # Org admin is not a member of the target team.
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.team.update = AsyncMock(
            return_value=_make_workspace(id=WS_ID, name="Renamed", isDefault=False)
        )
        _answer_writes_as_the_list(self.prisma)
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 200
        self.prisma.team.update.assert_awaited_once()
        # Org permission short-circuits before the team-admin lookup.
        self.prisma.teammember.find_unique.assert_not_awaited()

    def test_plain_org_member_cannot_update_team(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.team.update = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=OTHER_USER_ID))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 403
        self.prisma.team.update.assert_not_awaited()

    def test_admin_of_different_team_cannot_update_target(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # No admin row for the *target* team, even though the caller's active
        # team ("ws-other") has them as admin.
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.team.update = AsyncMock()
        self._use_ctx(
            _mgmt_ctx(user_id=OTHER_USER_ID, team_id="ws-other", team_admin=True)
        )

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 403
        self.prisma.team.update.assert_not_awaited()

    # --- member role update (PATCH /{ws_id}/members/{uid}) ------------------

    def _stub_member_update(self):
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        self.prisma.teammember.update = AsyncMock(
            return_value=_make_ws_member(
                workspaceId=WS_ID, userId=OTHER_USER_ID, isAdmin=True
            )
        )
        self.prisma.teammember.find_many = AsyncMock(
            return_value=[_make_ws_member(workspaceId=WS_ID, userId=OTHER_USER_ID)]
        )

    def test_team_admin_updates_member_without_active_team_context(
        self, _app_and_client
    ):
        _, client = _app_and_client
        self._stub_member_update()
        self.prisma.teammember.find_unique = AsyncMock(
            side_effect=[
                _make_ws_member(workspaceId=WS_ID, userId=USER_ID, isAdmin=True),
                _make_ws_member(workspaceId=WS_ID, userId=OTHER_USER_ID),
            ]
        )
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, team_id=None), target_team_admin=True)

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}",
            json={"is_admin": True},
        )

        assert resp.status_code == 200
        self.prisma.teammember.update.assert_awaited_once()

    def test_org_admin_updates_member_of_team_they_do_not_belong_to(
        self, _app_and_client
    ):
        _, client = _app_and_client
        self._stub_member_update()
        self.prisma.teammember.find_unique = AsyncMock(
            return_value=_make_ws_member(workspaceId=WS_ID, userId=OTHER_USER_ID)
        )
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}",
            json={"is_admin": True},
        )

        assert resp.status_code == 200
        self.prisma.teammember.update.assert_awaited_once()
        self.prisma.teammember.find_unique.assert_awaited_once()

    def test_demoting_a_teams_last_admin_is_refused_with_a_400(self, _app_and_client):
        _, client = _app_and_client
        self._stub_member_update()
        self.prisma.teammember.find_unique = AsyncMock(
            return_value=_make_ws_member(
                workspaceId=WS_ID, userId=OTHER_USER_ID, isAdmin=True
            )
        )
        self.prisma.teammember.count = AsyncMock(return_value=1)
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}",
            json={"is_admin": False},
        )

        assert resp.status_code == 400
        assert "team's last admin" in resp.json()["detail"]
        self.prisma.teammember.update.assert_not_awaited()

    def test_plain_org_member_cannot_update_member(self, _app_and_client):
        _, client = _app_and_client
        self._stub_member_update()
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self._use_ctx(_mgmt_ctx(user_id=USER_ID))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}",
            json={"is_admin": True},
        )

        assert resp.status_code == 403
        self.prisma.teammember.update.assert_not_awaited()

    def test_admin_of_different_team_cannot_update_member(self, _app_and_client):
        _, client = _app_and_client
        self._stub_member_update()
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, team_id="ws-other", team_admin=True))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}",
            json={"is_admin": True},
        )

        assert resp.status_code == 403
        self.prisma.teammember.update.assert_not_awaited()

    # --- member add (POST /{ws_id}/members) ---------------------------------

    def test_team_admin_adds_member_without_active_team_context(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # Caller is an active admin of the target team; no X-Team-Id header.
        # The new member has no row yet (adding an existing one is a 409).
        caller = _make_ws_member(workspaceId=WS_ID, userId=USER_ID, isAdmin=True)

        async def team_member(where, include=None):
            return caller if where["teamId_userId"]["userId"] == USER_ID else None

        self.prisma.teammember.find_unique = AsyncMock(side_effect=team_member)
        self.prisma.orgmember.find_unique = AsyncMock(
            return_value=MagicMock(status="ACTIVE")
        )
        self.prisma.teammember.create = AsyncMock(
            return_value=_make_ws_member(workspaceId=WS_ID, userId=OTHER_USER_ID)
        )
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, team_id=None), target_team_admin=True)

        resp = client.post(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members",
            json={"user_id": OTHER_USER_ID},
        )

        assert resp.status_code == 200
        self.prisma.teammember.create.assert_awaited_once()

    def test_plain_org_member_cannot_add_member(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.teammember.create = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=OTHER_USER_ID))

        resp = client.post(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members",
            json={"user_id": "user-new"},
        )

        assert resp.status_code == 403
        self.prisma.teammember.create.assert_not_awaited()

    # --- member removal (DELETE /{ws_id}/members/{uid}) ---------------------

    def test_org_admin_removes_member_of_team_they_do_not_belong_to(
        self, _app_and_client
    ):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # Only remove_team_member's target lookup hits this (org permission
        # short-circuits before is_team_admin); target is not an admin.
        active = _make_ws_member(workspaceId=WS_ID, userId=OTHER_USER_ID, isAdmin=False)
        suspended = _make_ws_member(
            workspaceId=WS_ID,
            userId=OTHER_USER_ID,
            isAdmin=False,
            status="SUSPENDED",
        )
        self.prisma.teammember.find_unique = AsyncMock(side_effect=[active, suspended])
        self.prisma.teammember.delete = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.delete(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}"
        )

        assert resp.status_code == 204
        self.prisma.teammember.delete.assert_awaited_once()

    def test_admin_of_different_team_cannot_remove_member(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # No membership row for the *target* team despite the caller's active
        # team ("ws-other") having them as admin.
        self.prisma.teammember.find_unique = AsyncMock(return_value=None)
        self.prisma.teammember.delete = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, team_id="ws-other", team_admin=True))

        resp = client.delete(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members/{OTHER_USER_ID}"
        )

        assert resp.status_code == 403
        self.prisma.teammember.delete.assert_not_awaited()

    # --- is_team_admin denial branches --------------------------------------

    def test_active_non_admin_member_cannot_update_team(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # Caller IS an active member of the target team — but not an admin.
        self.prisma.teammember.find_unique = AsyncMock(
            return_value=_make_ws_member(
                workspaceId=WS_ID, userId=USER_ID, isAdmin=False, status="ACTIVE"
            )
        )
        self.prisma.team.update = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=USER_ID))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 403
        self.prisma.team.update.assert_not_awaited()

    @pytest.mark.parametrize("member_status", ["INVITED", "SUSPENDED"])
    def test_non_active_team_admin_cannot_update_team(
        self, _app_and_client, member_status
    ):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, isDefault=False)
        )
        # Caller has an admin row for the target team, but is not ACTIVE.
        self.prisma.teammember.find_unique = AsyncMock(
            return_value=_make_ws_member(
                workspaceId=WS_ID, userId=USER_ID, isAdmin=True, status=member_status
            )
        )
        self.prisma.team.update = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=USER_ID))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 403
        self.prisma.team.update.assert_not_awaited()

    # --- cross-org guard ----------------------------------------------------

    def test_caller_from_other_org_is_rejected_before_any_lookup(self, _app_and_client):
        _, client = _app_and_client
        self.prisma.team.find_unique = AsyncMock()
        self.prisma.team.update = AsyncMock()
        # Caller's header org context differs from the org in the URL path.
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_id="org-bbb", org_admin=True))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        assert resp.status_code == 403
        self.prisma.team.find_unique.assert_not_awaited()
        self.prisma.team.update.assert_not_awaited()

    def test_target_team_in_other_org_is_rejected(self, _app_and_client):
        _, client = _app_and_client
        # Target team belongs to a different org than the caller's context.
        self.prisma.team.find_unique = AsyncMock(
            return_value=_make_workspace(id=WS_ID, orgId="org-other", isDefault=False)
        )
        self.prisma.teammember.find_unique = AsyncMock(
            return_value=_make_ws_member(
                workspaceId=WS_ID, userId=USER_ID, isAdmin=True
            )
        )
        self.prisma.team.update = AsyncMock()
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.patch(
            f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}", json={"name": "Renamed"}
        )

        # get_team raises NotFoundError because the team is not in ORG_ID.
        assert resp.status_code == 404
        self.prisma.team.update.assert_not_awaited()


# ═══════════════════════════════════════════════════════════════════════════════
# SECRT-2464 / SECRT-2447: Private-team list & details visibility
# ═══════════════════════════════════════════════════════════════════════════════


def _count_row(team_id: str, n: int) -> dict:
    """A prisma group_by(count=True) row shape: {team_id, _count._all}."""
    return {"teamId": team_id, "_count": {"_all": n}}


class TestTeamListVisibility:
    """List/details visibility for PRIVATE teams.

    Org admins (MANAGE_WORKSPACES) see PRIVATE teams they're not in as name +
    member count only (description redacted); regular members don't see them at
    all. Every returned row carries a per-caller ``is_member`` flag. Exercises
    the real routes + team_db against a mocked Prisma boundary.
    """

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)
        mocker.patch.object(team_details, "_workflow_counts", return_value={})
        self.current_ctx = _mgmt_ctx()

        @asynccontextmanager
        async def live_context(*_args, **_kwargs):
            yield self.current_ctx

        mocker.patch(
            "backend.api.features.orgs.team_routes.live_org_context_barrier",
            live_context,
        )

    @pytest.fixture
    def _app_and_client(self):
        from fastapi.responses import JSONResponse

        from backend.api.features.orgs.team_routes import router

        app = fastapi.FastAPI()
        app.include_router(router, prefix="/api/orgs/{org_id}/workspaces")

        # Mirror production's NotFoundError -> 404 mapping (rest_api.py) so a
        # hidden private team surfaces as 404 rather than a 500.
        async def _not_found(request, exc):
            return JSONResponse(status_code=404, content={"detail": str(exc)})

        app.add_exception_handler(NotFoundError, _not_found)
        self.app = app
        client = fastapi.testclient.TestClient(app)
        yield app, client
        app.dependency_overrides.clear()

    def _use_ctx(self, ctx: RequestContext):
        from autogpt_libs.auth import get_request_context

        self.current_ctx = ctx
        self.app.dependency_overrides[get_request_context] = lambda: ctx

    # --- list (GET "") ------------------------------------------------------

    def test_org_admin_list_includes_redacted_private_non_member_team(
        self, _app_and_client
    ):
        _, client = _app_and_client
        open_ws = _make_workspace(
            id="ws-open", name="Open", joinPolicy="OPEN", description="open desc"
        )
        mine_ws = _make_workspace(
            id="ws-mine", name="Mine", joinPolicy="PRIVATE", description="mine desc"
        )
        secret_ws = _make_workspace(
            id="ws-secret",
            name="Secret",
            joinPolicy="PRIVATE",
            description="secret desc",
        )
        self.prisma.team.find_many = AsyncMock(
            return_value=[open_ws, mine_ws, secret_ws]
        )
        # Admin is an active member of ws-mine only.
        self.prisma.teammember.find_many = AsyncMock(
            return_value=[_make_ws_member(workspaceId="ws-mine", userId=USER_ID)]
        )
        self.prisma.teammember.group_by = AsyncMock(
            return_value=[
                _count_row("ws-open", 5),
                _count_row("ws-mine", 2),
                _count_row("ws-secret", 3),
            ]
        )
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.get(f"/api/orgs/{ORG_ID}/workspaces")

        assert resp.status_code == 200
        teams = {t["id"]: t for t in resp.json()}
        # Admin bypasses the OPEN/member visibility filter.
        assert "OR" not in self.prisma.team.find_many.call_args[1]["where"]

        secret = teams["ws-secret"]
        assert secret["is_member"] is False
        assert secret["description"] is None  # redacted
        assert secret["name"] == "Secret"  # name still visible
        assert secret["member_count"] == 3  # count still visible
        assert secret["join_policy"] == "PRIVATE"

        assert teams["ws-mine"]["is_member"] is True
        assert teams["ws-mine"]["description"] == "mine desc"
        assert teams["ws-mine"]["member_count"] == 2

        # OPEN team the admin isn't in: visible and NOT redacted.
        assert teams["ws-open"]["is_member"] is False
        assert teams["ws-open"]["description"] == "open desc"

    def test_regular_member_list_excludes_private_non_member_team(
        self, _app_and_client
    ):
        _, client = _app_and_client
        open_ws = _make_workspace(
            id="ws-open", name="Open", joinPolicy="OPEN", description="open desc"
        )
        mine_ws = _make_workspace(
            id="ws-mine", name="Mine", joinPolicy="PRIVATE", description="mine desc"
        )
        # A non-admin gets the OPEN-or-member filter applied by the query, so
        # ws-secret is never returned by the DB.
        self.prisma.team.find_many = AsyncMock(return_value=[open_ws, mine_ws])
        self.prisma.teammember.find_many = AsyncMock(
            return_value=[_make_ws_member(workspaceId="ws-mine", userId=OTHER_USER_ID)]
        )
        self.prisma.teammember.group_by = AsyncMock(
            return_value=[_count_row("ws-open", 4), _count_row("ws-mine", 1)]
        )
        self._use_ctx(_mgmt_ctx(user_id=OTHER_USER_ID))  # plain member

        resp = client.get(f"/api/orgs/{ORG_ID}/workspaces")

        assert resp.status_code == 200
        teams = {t["id"]: t for t in resp.json()}
        assert set(teams) == {"ws-open", "ws-mine"}
        # Non-admins get the visibility filter applied in the query.
        assert "OR" in self.prisma.team.find_many.call_args[1]["where"]

        # Own private team is full with is_member true.
        assert teams["ws-mine"]["is_member"] is True
        assert teams["ws-mine"]["description"] == "mine desc"
        # OPEN team the caller isn't in: is_member false, not redacted.
        assert teams["ws-open"]["is_member"] is False
        assert teams["ws-open"]["description"] == "open desc"

    def test_open_team_is_member_true_when_caller_belongs(self, _app_and_client):
        _, client = _app_and_client
        open_ws = _make_workspace(
            id="ws-open", name="Open", joinPolicy="OPEN", description="d"
        )
        self.prisma.team.find_many = AsyncMock(return_value=[open_ws])
        self.prisma.teammember.find_many = AsyncMock(
            return_value=[_make_ws_member(workspaceId="ws-open", userId=OTHER_USER_ID)]
        )
        self.prisma.teammember.group_by = AsyncMock(
            return_value=[_count_row("ws-open", 7)]
        )
        self._use_ctx(_mgmt_ctx(user_id=OTHER_USER_ID))

        resp = client.get(f"/api/orgs/{ORG_ID}/workspaces")

        assert resp.status_code == 200
        row = resp.json()[0]
        assert row["is_member"] is True
        assert row["member_count"] == 7

    # --- details (GET "/{ws_id}") -------------------------------------------

    def test_details_org_admin_non_member_gets_redacted_private_team(
        self, _app_and_client
    ):
        _, client = _app_and_client
        secret_ws = _make_workspace(
            id=WS_ID,
            name="Secret",
            joinPolicy="PRIVATE",
            description="secret desc",
            isDefault=False,
        )
        self.prisma.team.find_unique = AsyncMock(return_value=secret_ws)
        self.prisma.teammember.find_many = AsyncMock(return_value=[])  # not a member
        self.prisma.teammember.group_by = AsyncMock(return_value=[_count_row(WS_ID, 3)])
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.get(f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}")

        assert resp.status_code == 200
        body = resp.json()
        assert body["is_member"] is False
        assert body["description"] is None  # redacted
        assert body["name"] == "Secret"
        assert body["member_count"] == 3
        assert body["join_policy"] == "PRIVATE"

    def test_details_regular_member_cannot_see_private_non_member_team(
        self, _app_and_client
    ):
        _, client = _app_and_client
        secret_ws = _make_workspace(
            id=WS_ID,
            name="Secret",
            joinPolicy="PRIVATE",
            description="secret desc",
            isDefault=False,
        )
        self.prisma.team.find_unique = AsyncMock(return_value=secret_ws)
        self.prisma.teammember.find_many = AsyncMock(return_value=[])
        self.prisma.teammember.group_by = AsyncMock(return_value=[])
        self._use_ctx(_mgmt_ctx(user_id=OTHER_USER_ID))  # plain member

        resp = client.get(f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}")

        # Invisible in the list -> invisible by id too (404, not a redacted body).
        assert resp.status_code == 404

    def test_details_member_sees_full_private_team(self, _app_and_client):
        _, client = _app_and_client
        mine_ws = _make_workspace(
            id=WS_ID,
            name="Mine",
            joinPolicy="PRIVATE",
            description="mine desc",
            isDefault=False,
        )
        self.prisma.team.find_unique = AsyncMock(return_value=mine_ws)
        self.prisma.teammember.find_many = AsyncMock(
            return_value=[_make_ws_member(workspaceId=WS_ID, userId=OTHER_USER_ID)]
        )
        self.prisma.teammember.group_by = AsyncMock(return_value=[_count_row(WS_ID, 2)])
        self._use_ctx(_mgmt_ctx(user_id=OTHER_USER_ID))

        resp = client.get(f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}")

        assert resp.status_code == 200
        body = resp.json()
        assert body["is_member"] is True
        assert body["description"] == "mine desc"  # own team -> full
        assert body["member_count"] == 2


class TestTeamMembersVisibility:
    """Members list their workspace's roster, anyone in the org an OPEN one's,
    and org admins every private one's too; regular non-members get the same 404
    as everywhere else."""

    @pytest.fixture(autouse=True)
    def _mock_prisma(self, mocker):
        self.prisma = MagicMock()
        mocker.patch("backend.api.features.orgs.team_db.prisma", self.prisma)
        self.current_ctx = _mgmt_ctx()

        @asynccontextmanager
        async def live_context(*_args, **_kwargs):
            yield self.current_ctx

        mocker.patch(
            "backend.api.features.orgs.team_routes.live_org_context_barrier",
            live_context,
        )

    @pytest.fixture
    def _app_and_client(self):
        from fastapi.responses import JSONResponse

        from backend.api.features.orgs.team_routes import router

        app = fastapi.FastAPI()
        app.include_router(router, prefix="/api/orgs/{org_id}/workspaces")

        async def _not_found(request, exc):
            return JSONResponse(status_code=404, content={"detail": str(exc)})

        app.add_exception_handler(NotFoundError, _not_found)
        self.app = app
        client = fastapi.testclient.TestClient(app)
        yield app, client
        app.dependency_overrides.clear()

    def _use_ctx(self, ctx: RequestContext):
        from autogpt_libs.auth import get_request_context

        self.current_ctx = ctx
        self.app.dependency_overrides[get_request_context] = lambda: ctx

    def _mock_team(self, join_policy: str, caller_is_member: bool):
        ws = _make_workspace(
            id=WS_ID, name="Team", joinPolicy=join_policy, description="d"
        )
        self.prisma.team.find_unique = AsyncMock(return_value=ws)
        facts_rows = (
            [_make_ws_member(workspaceId=WS_ID, userId=USER_ID)]
            if caller_is_member
            else []
        )
        # First find_many call = _member_facts; second = list_team_members.
        self.prisma.teammember.find_many = AsyncMock(side_effect=[facts_rows, []])
        self.prisma.teammember.group_by = AsyncMock(return_value=[_count_row(WS_ID, 1)])

    def test_member_of_private_team_lists_roster(self, _app_and_client):
        _, client = _app_and_client
        self._mock_team("PRIVATE", caller_is_member=True)
        self._use_ctx(_mgmt_ctx(user_id=USER_ID))

        resp = client.get(f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members")
        assert resp.status_code == 200

    def test_non_member_lists_open_team_roster(self, _app_and_client):
        _, client = _app_and_client
        self._mock_team("OPEN", caller_is_member=False)
        self._use_ctx(_mgmt_ctx(user_id=USER_ID))

        resp = client.get(f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members")
        assert resp.status_code == 200

    def test_org_admin_lists_a_private_teams_roster_from_outside(self, _app_and_client):
        _, client = _app_and_client
        self._mock_team("PRIVATE", caller_is_member=False)
        self._use_ctx(_mgmt_ctx(user_id=USER_ID, org_admin=True))

        resp = client.get(f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members")
        assert resp.status_code == 200

    def test_regular_member_gets_404_for_private_non_member_roster(
        self, _app_and_client
    ):
        _, client = _app_and_client
        self._mock_team("PRIVATE", caller_is_member=False)
        self._use_ctx(_mgmt_ctx(user_id=USER_ID))

        resp = client.get(f"/api/orgs/{ORG_ID}/workspaces/{WS_ID}/members")
        assert resp.status_code == 404
