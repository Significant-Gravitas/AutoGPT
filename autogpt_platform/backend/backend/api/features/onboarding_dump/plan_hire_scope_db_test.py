"""Where onboarding's hire puts the plan's team, on the real app and database.

The hire joins the organization the request works in, as every other hire
does. A company's new employee onboarding in the company's organization gets
their team there, where the company's plan pays and Home lists them, and none
of it lands in their personal organization. A request naming an organization
the person isn't a member of is refused before anything is written.
"""

import uuid
from collections.abc import AsyncIterator

import httpx
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.experts import experts_db
from backend.api.features.onboarding_dump import plan_service
from backend.api.features.onboarding_dump.models import RecommendedExpert
from backend.api.features.onboarding_dump.plan_models import PlanResponse
from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import rollout
from backend.api.rest_api import app
from backend.copilot.rate_limit import SubscriptionTier
from backend.data.org_plan_admin import OrgPlanInput, set_org_plan
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

HIRE_URL = "/api/onboarding/brain-dump/plan/hire"


class _World:
    """What a test makes, removed after it: people, their organizations,
    and the template their plan's team is hired from."""

    def __init__(self) -> None:
        self.users: list[str] = []
        self.template_id = ""


@pytest_asyncio.fixture(loop_scope="session")
async def world(
    server: SpinTestServer,
    set_platform_payment,
    real_entitlement,
    monkeypatch: pytest.MonkeyPatch,
    mocker,
) -> AsyncIterator[_World]:
    made = _World()
    template = await prisma.models.Expert.prisma().create(
        data={
            "name": "Scope Bookkeeper",
            "role": "Finance",
            "identity": "I keep the books.",
            "isTemplate": True,
        }
    )
    made.template_id = template.id
    # Payments on, as on the hosted platform: the hire is behind the paywall,
    # which the company's plan answers in its organization.
    set_platform_payment(True)

    # Organizations are on for these people, as an admin turns them on for a
    # customer; without them the API refuses any organization but their own.
    async def granted(_user_id: str) -> bool:
        return True

    monkeypatch.setattr(rollout, "org_access_granted", granted)
    # The settled plan names the one template; the plan's own reads are
    # tested beside it.
    mocker.patch.object(
        plan_service,
        "settle_plan",
        new=mocker.AsyncMock(
            return_value=PlanResponse(
                ready=True,
                source="fallback",
                skipped_dump=True,
                team=[
                    RecommendedExpert(
                        template_id=template.id, name=template.name, role="Finance"
                    )
                ],
                tasks=[],
            )
        ),
    )
    # A hire's setup installs the template's contents after the response;
    # where the hire's row lands is what is under test.
    mocker.patch.object(
        experts_db, "spawn_background_task", side_effect=lambda coro, **_: coro.close()
    )
    mocker.patch.object(experts_db, "emit_funnel_event")
    try:
        yield made
    finally:
        await prisma.models.Expert.prisma().delete_many(
            where={"ownerUserId": {"in": made.users}}
        )
        members = await prisma.models.OrgMember.prisma().find_many(
            where={"userId": {"in": made.users}}
        )
        org_ids = list({member.orgId for member in members})
        await prisma.models.AuditLog.prisma().delete_many(
            where={"organizationId": {"in": org_ids}}
        )
        await prisma.models.Organization.prisma().delete_many(
            where={"id": {"in": org_ids}}
        )
        await prisma.models.User.prisma().delete_many(where={"id": {"in": made.users}})
        await prisma.models.Expert.prisma().delete(where={"id": template.id})


@pytest_asyncio.fixture(loop_scope="session")
async def client() -> AsyncIterator[httpx.AsyncClient]:
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_hire_in_the_company_puts_the_team_in_the_company_alone(
    world: _World, client: httpx.AsyncClient
):
    employee, company = await _employee_of_a_company(world)
    personal, _ = await orgs_db.get_user_default_team(employee)
    company_team = await prisma.models.Team.prisma().find_first(
        where={"orgId": company, "isDefault": True}
    )
    assert company_team is not None

    response = await _hire(client, employee, org_id=company)

    assert response.status_code == 200, response.text
    assert [e["name"] for e in response.json()["hired"]] == ["Scope Bookkeeper"]
    assert response.json()["failed"] == []
    hires = await prisma.models.Expert.prisma().find_many(
        where={"ownerUserId": employee}
    )
    assert [(h.organizationId, h.teamId) for h in hires] == [(company, company_team.id)]
    assert personal is not None
    assert (
        await experts_db.list_experts(
            employee, organization_id=personal, with_metrics=False
        )
        == []
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_hire_naming_an_organization_the_person_isnt_in_is_refused_and_writes_nothing(
    world: _World, client: httpx.AsyncClient
):
    employee, _ = await _employee_of_a_company(world)
    _, elsewhere = await _employee_of_a_company(world)

    response = await _hire(client, employee, org_id=elsewhere)

    assert response.status_code == 403, response.text
    assert (
        await prisma.models.Expert.prisma().count(where={"ownerUserId": employee}) == 0
    )


async def _hire(
    client: httpx.AsyncClient, user_id: str, *, org_id: str
) -> httpx.Response:
    user = await prisma.models.User.prisma().find_unique(where={"id": user_id})
    assert user is not None
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": user_id,
        "role": "user",
        "email": user.email,
    }
    app.dependency_overrides[get_user_id] = lambda: user_id
    return await client.post(HIRE_URL, headers={"X-Org-Id": org_id})


async def _employee_of_a_company(world: _World) -> tuple[str, str]:
    """A brand-new employee, with a personal organization and no plan of
    their own, who has joined a company's team organization on the plan an
    admin set for it."""
    owner, employee = await _user(world), await _user(world)
    await orgs_db.get_user_default_team(employee)
    org = await orgs_db.create_org("Scope Co", f"scope-{uuid.uuid4().hex[:12]}", owner)
    await set_org_plan(
        org.id, owner, OrgPlanInput(tier=SubscriptionTier.BUSINESS, seats=3)
    )
    await orgs_db.add_org_member(org.id, employee, invited_by=owner)
    return employee, org.id


async def _user(world: _World) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"plan-hire-scope-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Scope",
        }
    )
    world.users.append(user.id)
    return user.id
