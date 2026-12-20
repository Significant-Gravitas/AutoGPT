"""Which team organization's plan covers someone, if any, on a real
database.

Onboarding opens that organization before it lays out its steps
(``GET /api/orgs/default`` names it): an employee of a company that bought a
team plan works in the company's organization, so they are never asked to pay
for a plan of their own there.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone

import prisma.models
import pytest
import pytest_asyncio
from prisma.enums import OrgMemberStatus
from prisma.types import OrganizationSubscriptionUpdateInput, OrganizationUpdateInput

from backend.api.features.orgs import db as orgs_db
from backend.copilot.rate_limit import SubscriptionTier, set_user_tier
from backend.data import entitlement
from backend.data.org_plan import forget_org_plan
from backend.data.org_plan_admin import OrgPlanInput, set_org_plan
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

NOW = datetime.now(timezone.utc)


@pytest_asyncio.fixture(loop_scope="session")
async def users() -> AsyncIterator[list[str]]:
    """Ids of the users a test makes; they, every org they belong to and the
    admin's record of each plan go after it."""
    made: list[str] = []
    try:
        yield made
    finally:
        members = await prisma.models.OrgMember.prisma().find_many(
            where={"userId": {"in": made}}
        )
        org_ids = list({member.orgId for member in members})
        await prisma.models.AuditLog.prisma().delete_many(
            where={"organizationId": {"in": org_ids}}
        )
        await prisma.models.Organization.prisma().delete_many(
            where={"id": {"in": org_ids}}
        )
        await prisma.models.User.prisma().delete_many(where={"id": {"in": made}})


@pytest.mark.asyncio(loop_scope="session")
async def test_an_employee_of_a_company_with_a_plan_is_covered(
    server: SpinTestServer, users: list[str]
):
    org_id, employee = await _company_with_an_employee(users)

    assert await entitlement.covering_org_id(employee) == org_id
    # Covered by the company's plan, not given one: their own tier is unchanged.
    user = await prisma.models.User.prisma().find_unique(where={"id": employee})
    assert user is not None and user.subscriptionTier == SubscriptionTier.NO_TIER


@pytest.mark.asyncio(loop_scope="session")
async def test_someone_in_no_company_is_not_covered(
    server: SpinTestServer, users: list[str]
):
    loner = await _user(users)
    personal_org_id, _ = await orgs_db.get_user_default_team(loner)
    assert personal_org_id is not None

    assert await entitlement.covering_org_id(loner) is None


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "plan_change",
    [
        OrganizationSubscriptionUpdateInput(endsAt=NOW - timedelta(minutes=1)),
        OrganizationSubscriptionUpdateInput(status="canceled"),
        OrganizationSubscriptionUpdateInput(planTier=None),
    ],
    ids=["ended", "canceled", "no-tier"],
)
async def test_a_plan_that_doesnt_count_covers_nobody(
    server: SpinTestServer,
    users: list[str],
    plan_change: OrganizationSubscriptionUpdateInput,
):
    org_id, employee = await _company_with_an_employee(users)
    await prisma.models.OrganizationSubscription.prisma().update(
        where={"organizationId": org_id}, data=plan_change
    )
    forget_org_plan(org_id)

    assert await entitlement.covering_org_id(employee) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_with_payments_off_a_company_without_a_plan_covers_nobody(
    server: SpinTestServer, users: list[str], monkeypatch: pytest.MonkeyPatch
):
    org_id, employee = await _company_with_an_employee(users)
    await prisma.models.OrganizationSubscription.prisma().delete(
        where={"organizationId": org_id}
    )
    forget_org_plan(org_id)
    monkeypatch.setattr(entitlement, "is_platform_payment_enabled", lambda: False)

    assert await entitlement.covering_org_id(employee) is None


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "gone",
    [
        OrganizationUpdateInput(archivedAt=NOW),
        OrganizationUpdateInput(deletedAt=NOW),
    ],
    ids=["archived", "deleted"],
)
async def test_an_archived_or_deleted_company_covers_nobody(
    server: SpinTestServer, users: list[str], gone: OrganizationUpdateInput
):
    org_id, employee = await _company_with_an_employee(users)
    await prisma.models.Organization.prisma().update(where={"id": org_id}, data=gone)
    forget_org_plan(org_id)

    assert await entitlement.covering_org_id(employee) is None


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "status",
    [OrgMemberStatus.INVITED, OrgMemberStatus.SUSPENDED, OrgMemberStatus.REMOVED],
)
async def test_someone_whose_membership_isnt_active_is_not_covered(
    server: SpinTestServer, users: list[str], status: OrgMemberStatus
):
    org_id, employee = await _company_with_an_employee(users)
    await prisma.models.OrgMember.prisma().update(
        where={"orgId_userId": {"orgId": org_id, "userId": employee}},
        data={"status": status},
    )

    assert await entitlement.covering_org_id(employee) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_of_several_companies_that_cover_someone_theirs_is_the_one_joined_last(
    server: SpinTestServer, users: list[str]
):
    """Where a device with no workspace saved opens them: the company they
    joined most recently, while that membership is active."""
    first, employee = await _company_with_an_employee(users)
    second = await _company_joined_by(employee, users)
    await _joined_at(first, employee, NOW - timedelta(days=2))
    await _joined_at(second, employee, NOW - timedelta(days=1))

    assert await entitlement.covering_org_id(employee) == second

    await prisma.models.OrgMember.prisma().update(
        where={"orgId_userId": {"orgId": second, "userId": employee}},
        data={"status": OrgMemberStatus.SUSPENDED},
    )
    assert await entitlement.covering_org_id(employee) == first


@pytest.mark.asyncio(loop_scope="session")
async def test_a_company_joined_later_without_a_plan_leaves_the_one_that_covers_them(
    server: SpinTestServer, users: list[str]
):
    covering, employee = await _company_with_an_employee(users)
    unpaid = await _company_joined_by(employee, users)
    await prisma.models.OrganizationSubscription.prisma().delete(
        where={"organizationId": unpaid}
    )
    forget_org_plan(unpaid)
    await _joined_at(covering, employee, NOW - timedelta(days=2))
    await _joined_at(unpaid, employee, NOW - timedelta(days=1))

    assert await entitlement.covering_org_id(employee) == covering


@pytest.mark.asyncio(loop_scope="session")
async def test_a_device_opens_the_company_only_for_someone_their_personal_org_would_refuse(
    server: SpinTestServer, users: list[str], set_platform_payment
):
    """With payments on, a covered employee with no plan of their own would
    meet their personal organization's paywall, so a device with nothing
    saved opens the company's organization; once they have a plan of their
    own, it opens their personal one, as before."""
    set_platform_payment(True)
    company, employee = await _company_with_an_employee(users)
    personal, _ = await orgs_db.get_user_default_team(employee)
    assert personal is not None

    assert await entitlement.covering_org_to_open(employee, personal) == company

    await set_user_tier(employee, SubscriptionTier.PRO)
    assert await entitlement.covering_org_to_open(employee, personal) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_someone_in_no_company_has_no_covering_organization(
    server: SpinTestServer, users: list[str]
):
    loner = await _user(users)
    await orgs_db.get_user_default_team(loner)

    assert await entitlement.covering_org_id(loner) is None


async def _company_with_an_employee(users: list[str]) -> tuple[str, str]:
    """A team organization with the plan an admin sets for the company that
    bought it, and a brand-new employee, with a personal organization of their
    own, who has joined it."""
    employee = await _user(users)
    await orgs_db.get_user_default_team(employee)
    return await _company_joined_by(employee, users), employee


async def _company_joined_by(employee: str, users: list[str]) -> str:
    """A company's team organization on a plan an admin set, which
    *employee* has joined."""
    owner = await _user(users)
    org = await orgs_db.create_org(
        "Coverage Co", f"coverage-{uuid.uuid4().hex[:12]}", owner
    )
    await set_org_plan(
        org.id, owner, OrgPlanInput(tier=SubscriptionTier.BUSINESS, seats=3)
    )
    await orgs_db.add_org_member(org.id, employee, invited_by=owner)
    return org.id


async def _joined_at(org_id: str, user_id: str, when: datetime) -> None:
    await prisma.models.OrgMember.prisma().update(
        where={"orgId_userId": {"orgId": org_id, "userId": user_id}},
        data={"joinedAt": when},
    )


async def _user(users: list[str]) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"coverage-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Coverage",
        }
    )
    users.append(user.id)
    return user.id
