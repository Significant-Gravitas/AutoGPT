"""An admin looking up or resetting someone's Otto usage by user ID, end to end
through the real app, Postgres and Redis.

An ID that is nobody's, such as a typo or a closed account's, is answered as
"not found", never as a server error, and changes nobody's usage. An ID that is
somebody's shows and resets that person's usage, where the admin asked: their
own, or theirs in one organization.
"""

import uuid
from collections.abc import AsyncIterator

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth.dependencies import get_unbanned_jwt_payload

from backend.api.request_path.conftest import USER_HEADER, Account, Accounts
from backend.api.rest_api import app
from backend.copilot.org_cost_context import capture_org_cost_context
from backend.copilot.rate_limit import record_cost_usage
from backend.copilot.trial_cost_context import trial_cost_context
from backend.data.db import prisma
from backend.data.subscription_trial_integration_fixtures import pin_usage_clock

pytestmark = pytest.mark.asyncio(loop_scope="session")

USAGE = "/api/copilot/admin/rate_limit"
RESET = "/api/copilot/admin/rate_limit/reset"


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest.fixture(autouse=True)
def one_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run over midnight UTC, or into a new week, still reads what it spent."""
    pin_usage_clock(monkeypatch)


@pytest_asyncio.fixture(loop_scope="session")
async def site(api: httpx.AsyncClient) -> AsyncIterator[httpx.AsyncClient]:
    """The real app, whose failures reach the caller as the 500 they'd see."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        yield client


@pytest_asyncio.fixture(loop_scope="session")
async def admin(
    site: httpx.AsyncClient, accounts: Accounts
) -> AsyncIterator[dict[str, str]]:
    """The headers of a platform admin; everyone else stays a plain user."""
    staff = await accounts.personal()

    def payload(request: fastapi.Request) -> dict:
        user_id = request.headers[USER_HEADER]
        role = "admin" if user_id == staff.user_id else "authenticated"
        return {"sub": user_id, "role": role, "email": f"{user_id}@example.com"}

    app.dependency_overrides[get_unbanned_jwt_payload] = payload
    yield staff.signed_in()


def _nobodys_ids(near: Account) -> dict[str, str]:
    return {
        "a random ID": str(uuid.uuid4()),
        "a name": "siobhan",
        "a real ID pasted with a space": f" {near.user_id}",
        "a real ID in capitals": near.user_id.upper(),
    }


async def test_an_id_that_is_nobodys_is_not_found_and_resets_nobody(
    site: httpx.AsyncClient, accounts: Accounts, admin: dict[str, str]
):
    person = await accounts.personal()
    company, _ = await accounts.team_org(person)
    await _spend(person, 700)
    await _spend(person, 90, company)

    answers = {}
    for what, user_id in _nobodys_ids(person).items():
        for org_id in (None, company):
            where = "own" if org_id is None else "company"
            reset = await site.post(
                RESET,
                headers=admin,
                json={"user_id": user_id, "reset_weekly": True, "org_id": org_id},
            )
            answers[f"reset {what}, {where}"] = reset.status_code
            read = await _read(site, admin, user_id, org_id)
            answers[f"read {what}, {where}"] = read.status_code

    assert answers == dict.fromkeys(answers, 404)
    assert await _used(site, admin, person) == (700, 700)
    assert await _used(site, admin, person, company) == (90, 90)


async def test_a_closed_accounts_id_is_not_found(
    site: httpx.AsyncClient, accounts: Accounts, admin: dict[str, str]
):
    person = await accounts.personal()
    assert (await _read(site, admin, person.user_id)).status_code == 200

    await prisma.user.delete(where={"id": person.user_id})

    read = await _read(site, admin, person.user_id)
    reset = await site.post(RESET, headers=admin, json={"user_id": person.user_id})
    assert (read.status_code, reset.status_code) == (404, 404)


async def test_a_reset_reaches_only_the_person_and_the_place_it_names(
    site: httpx.AsyncClient, accounts: Accounts, admin: dict[str, str]
):
    person, colleague = await accounts.personal(), await accounts.personal()
    company, general = await accounts.team_org(person)
    await accounts.join(colleague, company, general)
    other_company, _ = await accounts.team_org(person)
    for account, org_id, spent in (
        (person, None, 700),
        (person, company, 90),
        (person, other_company, 40),
        (colleague, None, 500),
        (colleague, company, 60),
    ):
        await _spend(account, spent, org_id)

    async def everyone() -> dict[str, tuple[int, int]]:
        return {
            "person": await _used(site, admin, person),
            "person in the company": await _used(site, admin, person, company),
            "person in the other": await _used(site, admin, person, other_company),
            "colleague": await _used(site, admin, colleague),
            "colleague in the company": await _used(site, admin, colleague, company),
        }

    before = {
        "person": (700, 700),
        "person in the company": (90, 90),
        "person in the other": (40, 40),
        "colleague": (500, 500),
        "colleague in the company": (60, 60),
    }
    assert await everyone() == before

    in_company = await site.post(
        RESET,
        headers=admin,
        json={"user_id": person.user_id, "reset_weekly": True, "org_id": company},
    )

    assert in_company.status_code == 200, in_company.text
    assert in_company.json()["user_email"] == f"{person.user_id}@example.com"
    after_company = {**before, "person in the company": (0, 0)}
    assert await everyone() == after_company

    own = await site.post(RESET, headers=admin, json={"user_id": person.user_id})

    assert own.status_code == 200, own.text
    assert await everyone() == {**after_company, "person": (0, 700)}


async def test_usage_in_an_organization_they_are_not_in_is_not_found(
    site: httpx.AsyncClient, accounts: Accounts, admin: dict[str, str]
):
    person, outsider = await accounts.personal(), await accounts.personal()
    company, _ = await accounts.team_org(person)

    read = await _read(site, admin, outsider.user_id, company)
    reset = await site.post(
        RESET, headers=admin, json={"user_id": outsider.user_id, "org_id": company}
    )

    assert (read.status_code, reset.status_code) == (404, 404)


async def test_only_an_admin_learns_whether_an_id_exists(
    site: httpx.AsyncClient, accounts: Accounts, admin: dict[str, str]
):
    person, nosy = await accounts.personal(), await accounts.personal()
    await _spend(person, 700)

    refusals = [
        response.status_code
        for user_id in (person.user_id, str(uuid.uuid4()))
        for response in (
            await _read(site, nosy.signed_in(), user_id),
            await site.post(RESET, headers=nosy.signed_in(), json={"user_id": user_id}),
        )
    ]

    assert refusals == [403] * 4
    assert await _used(site, admin, person) == (700, 700)


async def _spend(person: Account, cost: int, org_id: str | None = None) -> None:
    context = await capture_org_cost_context(person.user_id, org_id)
    async with trial_cost_context(person.user_id, context):
        await record_cost_usage(person.user_id, cost)


async def _read(
    site: httpx.AsyncClient,
    headers: dict[str, str],
    user_id: str,
    org_id: str | None = None,
) -> httpx.Response:
    params = {"user_id": user_id} | ({"org_id": org_id} if org_id else {})
    return await site.get(USAGE, headers=headers, params=params)


async def _used(
    site: httpx.AsyncClient,
    admin: dict[str, str],
    person: Account,
    org_id: str | None = None,
) -> tuple[int, int]:
    """What the admin is shown *person* spent today and this week."""
    response = await _read(site, admin, person.user_id, org_id)
    assert response.status_code == 200, response.text
    shown = response.json()
    assert shown["user_id"] == person.user_id
    return (
        shown["daily_cost_used_microdollars"],
        shown["weekly_cost_used_microdollars"],
    )
