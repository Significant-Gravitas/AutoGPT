"""A personal organization converted to a team one answers by its own plan at
once; real database and the shared plan cache.

The paid-feature check keeps an organization's kind and plan for a minute,
shared across processes. Converting a personal organization drops that, so its
next request is judged by the team organization's plan, not by the owner's own.

Outside `orgs/`, whose conftest replaces the `server` fixture with a no-op.
"""

import uuid
from collections.abc import Callable

import prisma.models
import pytest
from prisma.enums import SubscriptionTier

from backend.api.features.orgs import db as orgs_db
from backend.data.entitlement import paywall_reason
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer


@pytest.mark.asyncio(loop_scope="session")
async def test_a_converted_personal_org_answers_by_its_own_plan_at_once(
    server: SpinTestServer, set_platform_payment: Callable[[bool], None]
):
    set_platform_payment(True)
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"converts-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Converts",
        }
    )
    await prisma.models.User.prisma().update(
        where={"id": user.id}, data={"subscriptionTier": SubscriptionTier.PRO}
    )
    personal = await prisma.models.Organization.prisma().find_first_or_raise(
        where={"bootstrapUserId": user.id, "isPersonal": True}
    )
    # Personal: the owner's own Pro plan decides, and the organization's kind
    # is now cached.
    assert await paywall_reason(user.id, personal.id) is None

    await orgs_db.convert_personal_org(personal.id, user.id)

    # A team organization with no plan of its own, from the next request on.
    assert await paywall_reason(user.id, personal.id) == "org_plan_required"
