"""When each person learns a team plan's last day, end to end through the real
app and Postgres with payments on: everybody in the organization from two weeks
before it, through the plan-status call. Until then only its owner, admins and
billing managers read it, on the Billing page's call."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma
from backend.data.org_plan import forget_org_plan

pytestmark = pytest.mark.asyncio(loop_scope="session")

RENEWS = ("owner", "admin", "billing manager")
TOLD = ("team admin", "member")


class Company(BaseModel):
    people: dict[str, Account]
    stranger: Account
    org_id: str
    general: str

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.general)


@pytest.fixture(autouse=True)
def payments_on(
    monkeypatch: pytest.MonkeyPatch,
    set_platform_payment,
    real_entitlement,
    no_schedules: None,
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    set_platform_payment(True)


@pytest_asyncio.fixture(loop_scope="session")
async def company(accounts: Accounts) -> AsyncIterator[Company]:
    people = {name: await accounts.personal() for name in (*RENEWS, *TOLD)}
    owner = people["owner"]
    org_id, general = await accounts.team_org(owner)
    for name in (*RENEWS[1:], *TOLD):
        await accounts.join(people[name], org_id, general)
    for name, role in (("admin", "isAdmin"), ("billing manager", "isBillingManager")):
        await prisma.orgmember.update_many(
            where={"orgId": org_id, "userId": people[name].user_id}, data={role: True}
        )
    team = await accounts.team(org_id, people["team admin"])
    await prisma.teammember.update_many(where={"teamId": team}, data={"isAdmin": True})
    yield Company(
        people=people,
        stranger=await accounts.personal(),
        org_id=org_id,
        general=general,
    )


async def test_everybody_learns_the_last_day_two_weeks_before_it(
    api: httpx.AsyncClient, company: Company
) -> None:
    ends_at = await _plan_ends_in(company, days=13.9)

    for name, person in company.people.items():
        status = await _read(api, company, person, "plan-status")
        assert (status["state"], _at(status)) == ("ending", ends_at), name
        assert status["can_renew"] is (name in RENEWS), name
    # Billing's own call goes on telling it to whoever can renew.
    for name, person in company.people.items():
        plan = await _read(api, company, person, "plan")
        assert _at(plan) == (ends_at if name in RENEWS else None), name


async def test_before_that_only_whoever_can_renew_reads_it(
    api: httpx.AsyncClient, company: Company
) -> None:
    ends_at = await _plan_ends_in(company, days=14.1)

    for name, person in company.people.items():
        status = await _read(api, company, person, "plan-status")
        assert (status["state"], _at(status)) == ("none", None), name
        assert status["full_access_until"] is None, name
        plan = await _read(api, company, person, "plan")
        assert _at(plan) == (ends_at if name in RENEWS else None), name


async def test_nobody_outside_the_organization_learns_it(
    api: httpx.AsyncClient, company: Company
) -> None:
    """Someone in another one, and a member removed a moment ago."""
    await _plan_ends_in(company, days=5)
    member = company.people["member"]
    removed = await api.delete(
        f"/api/orgs/{company.org_id}/members/{member.user_id}",
        headers=company.headers(company.people["owner"]),
    )
    assert removed.status_code == 204, removed.text

    path = f"/api/orgs/{company.org_id}/plan-status"
    for headers in (
        company.headers(member),
        company.headers(company.stranger),
        company.stranger.headers(),
    ):
        refused = await api.get(path, headers=headers)
        assert refused.status_code == 403, refused.text
        assert "ends_at" not in refused.text


async def _plan_ends_in(company: Company, *, days: float) -> datetime:
    ends_at = datetime.now(UTC).replace(microsecond=0) + timedelta(days=days)
    await prisma.organizationsubscription.create(
        data={
            "organizationId": company.org_id,
            "planTier": "BUSINESS",
            "status": "active",
            "seats": 9,
            "endsAt": ends_at,
        }
    )
    forget_org_plan(company.org_id)
    return ends_at


async def _read(
    api: httpx.AsyncClient, company: Company, person: Account, what: str
) -> dict[str, Any]:
    answer = await api.get(
        f"/api/orgs/{company.org_id}/{what}", headers=company.headers(person)
    )
    assert answer.status_code == 200, answer.text
    return answer.json()


def _at(told: dict[str, Any]) -> datetime | None:
    return datetime.fromisoformat(told["ends_at"]) if told["ends_at"] else None
