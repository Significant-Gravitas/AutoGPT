"""Removing someone from an organization revokes the invitations they sent
there, as it revokes those sent to them: an invitation speaks for the
organization only while its sender is a member. Someone else's invitation
stays open.

Lives outside ``orgs/``, whose conftest stubs out the ``server`` fixture these
tests need for Postgres."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import prisma.models
import pytest

from backend.api.features.member_removal_busy_db_test import (
    _shared_organization,
    people,
)
from backend.api.features.orgs import db as orgs_db

__all__ = ["people"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("server"),
]


async def _invitation(org: str, invited_by: str, email: str) -> str:
    invitation = await prisma.models.OrgInvitation.prisma().create(
        data={
            "orgId": org,
            "email": email,
            "invitedByUserId": invited_by,
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=7),
            "teamIds": [],
        }
    )
    return invitation.id


async def test_removing_a_member_revokes_the_invitations_they_sent(
    people: list[str], monkeypatch: pytest.MonkeyPatch
):
    org, _team, owner, member = await _shared_organization(people)
    theirs = await _invitation(org, member, "their-guest@example.com")
    owners = await _invitation(org, owner, "owners-guest@example.com")
    monkeypatch.setattr(orgs_db, "assert_no_owned_schedules", AsyncMock())

    await orgs_db.start_org_member_removal(org, member, owner)
    await orgs_db.finalize_org_member_removal(org, member, owner)

    revoked = {
        row.id: row.revokedAt
        for row in await prisma.models.OrgInvitation.prisma().find_many(
            where={"id": {"in": [theirs, owners]}}
        )
    }
    assert revoked[theirs] is not None
    assert revoked[owners] is None
