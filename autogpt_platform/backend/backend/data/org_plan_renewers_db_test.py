"""Where an ended plan's refusal sends each reader (``query_renewal_role``):
an active owner, admin or billing manager of the organization, whom the
banner offers Renew, to AutoGPT; another active member to the owner; anyone
else to "its owner". And whom the owner is: the banner's name or email
(``query_owner_name``), and the refusal's display name only
(``query_owner_display_name``). Read from the database.

It needs only Postgres, so it connects Prisma itself.
"""

import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from backend.data.db import prisma
from backend.data.org_plan import (
    query_owner_display_name,
    query_owner_name,
    query_renewal_role,
)


@pytest_asyncio.fixture(loop_scope="session")
async def org_id() -> AsyncIterator[str]:
    """A team organization, removed with its members afterwards."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    suffix = uuid.uuid4().hex[:8]
    org = await prisma.organization.create(
        data={"name": f"Renewers {suffix}", "slug": f"renewers-{suffix}"}
    )
    try:
        yield org.id
    finally:
        await prisma.organization.delete_many(where={"id": org.id})
        if connected_here:
            await prisma.disconnect()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "roles, status, role",
    [
        ({"isOwner": True}, "ACTIVE", "renewer"),
        ({"isAdmin": True}, "ACTIVE", "renewer"),
        ({"isBillingManager": True}, "ACTIVE", "renewer"),
        ({}, "ACTIVE", "member"),
        ({"isOwner": True, "isAdmin": True}, "SUSPENDED", "outsider"),
        ({}, "SUSPENDED", "outsider"),
    ],
    ids=[
        "owner",
        "admin",
        "billing-manager",
        "member",
        "suspended-owner",
        "suspended-member",
    ],
)
async def test_only_an_active_owner_admin_or_billing_manager_can_renew(
    org_id: str, roles: dict[str, bool], status: str, role: str
):
    """Everyone else who is active is a member; someone suspended, or with no
    membership at all, is outside the organization."""
    user_id = str(uuid.uuid4())
    await prisma.user.create(
        data={"id": user_id, "email": f"renewer-{user_id}@example.com"}
    )
    try:
        await prisma.orgmember.create(
            data={"orgId": org_id, "userId": user_id, "status": status, **roles}
        )

        assert await query_renewal_role(org_id, user_id) == role
        assert await query_renewal_role(org_id, str(uuid.uuid4())) == "outsider"
    finally:
        await prisma.user.delete_many(where={"id": user_id})


@pytest.mark.asyncio(loop_scope="session")
async def test_members_are_sent_to_the_active_owner_by_name_or_email(org_id: str):
    """The owner the banner names: the active owner's name, their email when
    they have none, and nobody while no owner is active. The refusal reads
    the name alone: never the email, and nobody for an owner without a
    name."""
    named, unnamed = str(uuid.uuid4()), str(uuid.uuid4())
    await prisma.user.create(
        data={"id": named, "email": f"owner-{named}@example.com", "name": "Dana"}
    )
    await prisma.user.create(
        data={"id": unnamed, "email": f"owner-{unnamed}@example.com"}
    )
    named_membership = {"orgId_userId": {"orgId": org_id, "userId": named}}
    try:
        assert await query_owner_name(org_id) is None
        assert await query_owner_display_name(org_id) is None

        await prisma.orgmember.create(
            data={"orgId": org_id, "userId": named, "status": "ACTIVE", "isOwner": True}
        )
        assert await query_owner_name(org_id) == "Dana"
        assert await query_owner_display_name(org_id) == "Dana"

        await prisma.orgmember.update(
            where=named_membership, data={"status": "SUSPENDED"}
        )
        assert await query_owner_name(org_id) is None
        assert await query_owner_display_name(org_id) is None

        await prisma.orgmember.delete(where=named_membership)
        await prisma.orgmember.create(
            data={
                "orgId": org_id,
                "userId": unnamed,
                "status": "ACTIVE",
                "isOwner": True,
            }
        )
        assert await query_owner_name(org_id) == f"owner-{unnamed}@example.com"
        assert await query_owner_display_name(org_id) is None
    finally:
        await prisma.user.delete_many(where={"id": {"in": [named, unnamed]}})
