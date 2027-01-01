"""Hiring an expert for oneself, end to end through the real app: in an organization
without a plan that counts it is refused, as a team's hire is. On their own a person may
hire without a plan, as ever."""

import asyncio
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import rate_limit
from backend.copilot.executor import utils as turn_utils
from backend.data import entitlement
from backend.data.db import prisma
from backend.data.org_plan import forget_org_plan
from backend.util.background import _background_tasks

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Company(BaseModel):
    owner: Account
    org_id: str
    general: str
    template_id: str


@pytest.fixture(autouse=True)
def plans_count(
    monkeypatch: pytest.MonkeyPatch,
    no_schedules: None,
    real_entitlement: None,
    set_platform_payment: Callable[[bool], None],
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(turn_utils, "enqueue_copilot_turn", AsyncMock())
    set_platform_payment(True)


@pytest_asyncio.fixture(loop_scope="session")
async def company(accounts: Accounts) -> AsyncIterator[Company]:
    """An organization that never had a plan; nobody in it has one of their own."""
    owner = await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    template = await prisma.expert.create(
        data={"name": "Maria", "role": "", "identity": "", "isTemplate": True}
    )
    yield Company(owner=owner, org_id=org_id, general=general, template_id=template.id)
    await _plan(org_id, None)
    await prisma.expert.delete_many(where={"sourceTemplateId": template.id})
    await prisma.expert.delete(where={"id": template.id})


@pytest.mark.parametrize(
    "plan, says",
    [
        (None, "needs an active plan"),
        ("canceled", "needs an active plan"),
        ("ended", "plan has ended"),
    ],
)
async def test_an_organization_without_a_plan_refuses_it_as_a_teams(
    api: httpx.AsyncClient, company: Company, plan: str | None, says: str
) -> None:
    """Also for someone with a plan of their own, which counts for nothing there."""
    owner, headers = company.owner, company.owner.headers(
        company.org_id, company.general
    )
    await prisma.user.update(
        where={"id": owner.user_id}, data={"subscriptionTier": "BUSINESS"}
    )
    await _plan(company.org_id, plan)

    own = await _hire(api, company, headers)
    teams = await api.post(
        f"/api/orgs/{company.org_id}/workspaces/{company.general}/experts/hire",
        json={"template_id": company.template_id},
        headers=headers,
    )

    assert (own.status_code, teams.status_code) == (402, 402), own.text + teams.text
    assert says in own.json()["detail"]
    assert own.json()["detail"] == teams.json()["detail"]
    assert not await _hired(company, owner)
    # Their own plan does count where they work on their own.
    assert (await _hire(api, company, owner.headers())).status_code == 200


async def test_one_that_is_there_already_is_not_set_up_again_either(
    api: httpx.AsyncClient, company: Company
) -> None:
    headers = company.owner.headers(company.org_id, company.general)
    await _plan(company.org_id, "active")
    assert (await _hire(api, company, headers)).status_code == 200

    await _plan(company.org_id, "ended")

    assert (await _hire(api, company, headers)).status_code == 402
    listed = await api.get("/api/experts", headers=headers)
    assert [expert["name"] for expert in listed.json()] == ["Maria"]


async def test_someone_invited_to_a_company_with_a_plan_hires(
    api: httpx.AsyncClient, accounts: Accounts, company: Company
) -> None:
    invited = await accounts.personal()
    await accounts.join(invited, company.org_id, company.general)
    await _plan(company.org_id, "active")

    hired = await _hire(api, company, invited.headers(company.org_id, company.general))

    assert hired.status_code == 200, hired.text
    assert await _hired(company, invited) == [company.org_id]


@pytest.mark.parametrize("named", [True, False])
async def test_a_person_on_their_own_hires_without_a_plan(
    api: httpx.AsyncClient, accounts: Accounts, company: Company, named: bool
) -> None:
    """Whether the request names their personal organization or none."""
    person = await accounts.personal()

    hired = await _hire(api, company, person.headers() if named else person.signed_in())

    assert hired.status_code == 200, hired.text
    assert await _hired(company, person) == [person.org_id]


async def test_where_their_own_plan_does_not_matter_nothing_is_looked_up(
    api: httpx.AsyncClient,
    accounts: Accounts,
    company: Company,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan that can't be read stops nobody who needs none. In an organization it is
    a 503, as for creating an expert."""
    person = await accounts.personal()
    await _plan(company.org_id, "active")
    in_company = company.owner.headers(company.org_id, company.general)
    unreadable = AsyncMock(side_effect=ConnectionError("no answer"))
    monkeypatch.setattr(rate_limit, "is_user_paywalled", unreadable)
    monkeypatch.setattr(entitlement, "get_org_plan_snapshot", unreadable)

    # From the expert's page, which sends the first message itself: when the server
    # sends it, that reads the plan.
    for headers in (person.headers(), person.signed_in()):
        hired = await _hire(api, company, headers, surface="expert_page")
        assert hired.status_code == 200, hired.text
    unreadable.assert_not_awaited()

    refused = await _hire(api, company, in_company)
    created = await api.post(
        "/api/experts/raise", json={"name": "Bo"}, headers=in_company
    )
    assert (refused.status_code, created.status_code) == (503, 503)
    assert refused.headers["Retry-After"] == created.headers["Retry-After"]


async def test_where_nobody_pays_an_organization_needs_no_plan(
    api: httpx.AsyncClient,
    company: Company,
    set_platform_payment: Callable[[bool], None],
) -> None:
    set_platform_payment(False)

    hired = await _hire(
        api, company, company.owner.headers(company.org_id, company.general)
    )

    assert hired.status_code == 200, hired.text


async def _hire(
    api: httpx.AsyncClient, company: Company, headers: dict[str, str], **asked: str
) -> httpx.Response:
    """What a hire starts behind its answer, and what that starts, is done when this
    returns: it holds rows that the clean-up deletes."""
    before = set(_background_tasks)
    answer = await api.post(
        "/api/experts",
        json={"template_id": company.template_id, **asked},
        headers=headers,
    )
    async with asyncio.timeout(60):
        while started := _background_tasks - before:
            await asyncio.gather(*started)
    return answer


async def _hired(company: Company, person: Account) -> list[str | None]:
    """Where the person has the expert."""
    rows = await prisma.expert.find_many(
        where={
            "sourceTemplateId": company.template_id,
            "ownerUserId": person.user_id,
        }
    )
    return [row.organizationId for row in rows]


async def _plan(org_id: str, state: str | None) -> None:
    await prisma.organizationsubscription.delete_many(where={"organizationId": org_id})
    if state is not None:
        days = -1 if state == "ended" else 30
        await prisma.organizationsubscription.create(
            data={
                "organizationId": org_id,
                "planTier": "BUSINESS",
                "status": "canceled" if state == "canceled" else "active",
                "seats": 6,
                "endsAt": datetime.now(UTC) + timedelta(days=days),
            }
        )
    forget_org_plan(org_id)
