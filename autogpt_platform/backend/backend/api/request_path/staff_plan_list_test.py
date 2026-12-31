"""The list of every team organization with a plan that AutoGPT's staff read, end to end
through the real app and Postgres. The database is shared with other tests, so each search
is for a word of its own."""

import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel
from sentry_sdk.consts import DEFAULT_OPTIONS
from sentry_sdk.utils import event_from_exception

from backend.api.request_path import customer_setup_test
from backend.api.request_path.conftest import USER_HEADER, Accounts
from backend.api.request_path.customer_setup_test import Shop, shop
from backend.api.rest_api import app
from backend.data import org_plan, org_plan_list
from backend.data.db import prisma
from backend.data.org_plan import OrgPlan
from backend.data.org_plan_list import OrgPlansUnreadableError
from backend.util.metrics import _before_send

__all__ = ["shop"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.real_org_access,
]
payments_on = customer_setup_test.payments_on

URL = "/api/admin/org-plans/search"
# Days until the last day (None: none), and the status.
PLANS: dict[str, tuple[float | None, str]] = {
    "Runs on": (None, "active"),
    "Next year": (300, "active"),
    "In 31 days": (31, "active"),
    "In 29 days": (29, "active"),
    "Tomorrow": (1, "active"),
    "Yesterday": (-1, "active"),
    "Last year": (-300, "active"),
    "Called off": (100, "canceled"),
}


class Customers(BaseModel):
    word: str
    # By the first part of its name.
    ids: dict[str, str]


@pytest.fixture(autouse=True)
def no_grace_days(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(org_plan.settings.config, "org_plan_grace_days", 0)


@pytest_asyncio.fixture(loop_scope="session")
async def customers(shop: Shop) -> AsyncIterator[Customers]:
    word = uuid.uuid4().hex[:10]
    ids = {}
    for name, (days, status) in PLANS.items():
        ids[name] = await _organization(shop.accounts, f"{name} {word}", days, status)
    yield Customers(word=word, ids=ids)


async def test_the_soonest_last_day_comes_first_and_each_state_is_counted(
    shop: Shop, customers: Customers
) -> None:
    listed = await _search(shop, name_or_email=customers.word)

    assert _names(listed) == [
        "Last year",
        "Yesterday",
        "Tomorrow",
        "In 29 days",
        "In 31 days",
        "Called off",
        "Next year",
        "Runs on",
    ]
    assert [plan["state"] for plan in listed["plans"]] == [
        "ended",
        "ended",
        "ending",
        "ending",
        "active",
        "canceled",
        "active",
        "active",
    ]
    counts = {"active": 3, "ending": 2, "grace": 0, "ended": 2, "canceled": 1}
    assert (listed["counts"], listed["total"]) == (counts, 8)

    over = await _search(
        shop,
        name_or_email=customers.word,
        states=["ended", "canceled"],
        latest_first=True,
    )
    assert _names(over) == ["Called off", "Yesterday", "Last year"]
    latest = await _search(
        shop, name_or_email=customers.word, states=["active"], latest_first=True
    )
    assert _names(latest) == ["Next year", "In 31 days", "Runs on"]
    # Every tab's number, whichever one is open.
    assert (over["counts"], over["total"]) == (counts, 3)


async def test_grace_days_keep_a_plan_that_is_past_its_last_day(
    shop: Shop, customers: Customers, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(org_plan.settings.config, "org_plan_grace_days", 7)
    listed = await _search(shop, name_or_email=customers.word, states=["grace"])

    assert _names(listed) == ["Yesterday"]
    (plan,) = listed["plans"]
    ends, until = [
        datetime.fromisoformat(plan[key]) for key in ("ends_at", "full_access_until")
    ]
    assert until - ends == timedelta(days=7)
    record = await shop.send(
        shop.staff, "GET", f"/api/admin/org-plans/orgs/{plan['org_id']}"
    )
    assert record.json()["plan"]["in_effect"] is True


async def test_a_state_says_what_the_plan_counts_for(
    shop: Shop, customers: Customers
) -> None:
    """A row can't say active where the organization's own record says it isn't in
    effect, or name other seats, another owner or another switch."""
    member = await shop.accounts.personal()
    org_id = customers.ids["Next year"]
    general = await prisma.team.find_first_or_raise(
        where={"orgId": org_id, "isDefault": True}
    )
    await shop.accounts.join(member, org_id, general.id)
    for days in (3, -3):
        await prisma.orginvitation.create(
            data={
                "orgId": org_id,
                "email": f"{uuid.uuid4().hex}@example.com",
                "invitedByUserId": member.user_id,
                "expiresAt": datetime.now(UTC) + timedelta(days=days),
            }
        )
    await prisma.organizationaccess.create(
        data={"organizationId": org_id, "grantedByUserId": shop.staff}
    )

    listed = await _search(shop, name_or_email=customers.word)
    for row in listed["plans"]:
        answered = await shop.send(
            shop.staff, "GET", f"/api/admin/org-plans/orgs/{row['org_id']}"
        )
        record = answered.json()
        plan = OrgPlan(**record["plan"])
        assert record["plan"]["in_effect"] is (row["state"] in ("active", "ending"))
        assert plan.has_ended() is (row["state"] == "ended")
        assert {key: row[key] for key in ("tier", "seats", "ends_at")} == {
            key: record["plan"][key] for key in ("tier", "seats", "ends_at")
        }
        for key in ("name", "owner_user_id", "owner_email", "seats_in_use"):
            assert row[key] == record[key]
        assert row["access_enabled"] is record["access_enabled"]
    (busy,) = [row for row in listed["plans"] if row["org_id"] == org_id]
    # The owner, the member and the invitation that hasn't run out.
    assert (busy["seats_in_use"], busy["access_enabled"]) == (3, True)


async def test_a_search_is_for_the_name_or_the_owners_address_as_typed(
    shop: Shop, customers: Customers
) -> None:
    owner = await prisma.orgmember.find_first_or_raise(
        where={"orgId": customers.ids["Tomorrow"], "isOwner": True}
    )
    address = f"{owner.userId}@EXAMPLE.com"
    assert _names(await _search(shop, name_or_email=f" {address} ")) == ["Tomorrow"]
    assert _names(await _search(shop, name_or_email=f"TOMORROW {customers.word}")) == [
        "Tomorrow"
    ]
    # Not a pattern.
    for pattern in (
        f"%{customers.word}",
        customers.word.replace(customers.word[3], "_"),
    ):
        assert (await _search(shop, name_or_email=pattern))["total"] == 0


async def test_an_owner_who_is_not_active_is_not_its_owner_here(
    shop: Shop, customers: Customers
) -> None:
    """As in the organization's own record. It stays in the list by its name."""
    org_id = customers.ids["Next year"]
    (listed,) = (await _search(shop, name_or_email=f"Next year {customers.word}"))[
        "plans"
    ]
    email = listed["owner_email"]
    assert _names(await _search(shop, name_or_email=email)) == ["Next year"]

    await prisma.orgmember.update_many(
        where={"orgId": org_id, "isOwner": True}, data={"status": "SUSPENDED"}
    )

    (listed,) = (await _search(shop, name_or_email=f"Next year {customers.word}"))[
        "plans"
    ]
    record = await shop.send(shop.staff, "GET", f"/api/admin/org-plans/orgs/{org_id}")
    for seen in (listed, record.json()):
        assert (seen["owner_user_id"], seen["owner_email"]) == (None, None)
    assert _names(await _search(shop, name_or_email=email)) == []


async def test_a_search_no_text_can_hold_is_refused(shop: Shop) -> None:
    refused = await shop.send(
        shop.staff, "POST", URL, json={"name_or_email": "maya\x00bakery"}
    )
    assert refused.status_code == 400, refused.text


async def test_a_canceled_plan_past_its_last_day_was_canceled(
    shop: Shop, customers: Customers
) -> None:
    await prisma.organizationsubscription.update(
        where={"organizationId": customers.ids["Last year"]},
        data={"status": "canceled"},
    )
    listed = await _search(shop, name_or_email=f"Last year {customers.word}")
    assert [plan["state"] for plan in listed["plans"]] == ["canceled"]


async def test_the_pages_hold_each_once(shop: Shop, customers: Customers) -> None:
    pages = [
        await _search(shop, name_or_email=customers.word, page=page, page_size=3)
        for page in (1, 2, 3, 4)
    ]
    assert [len(page["plans"]) for page in pages] == [3, 3, 2, 0]
    assert {page["total"] for page in pages} == {8}
    listed = [plan["org_id"] for page in pages for plan in page["plans"]]
    assert sorted(listed) == sorted(customers.ids.values())


async def test_only_live_team_organizations_with_a_plan_are_in_it(
    shop: Shop, customers: Customers
) -> None:
    gone, own, planless, archived, no_tier = [
        customers.ids[name] for name in list(PLANS)[:5]
    ]
    await prisma.organization.update(
        where={"id": archived}, data={"archivedAt": datetime.now(UTC)}
    )
    await prisma.organizationsubscription.update(
        where={"organizationId": no_tier}, data={"planTier": "NO_TIER"}
    )
    await prisma.organization.update(
        where={"id": gone}, data={"deletedAt": datetime.now(UTC)}
    )
    await prisma.organization.update(
        where={"id": own}, data={"isPersonal": True, "bootstrapUserId": None}
    )
    await prisma.organizationsubscription.update(
        where={"organizationId": planless}, data={"planTier": None}
    )
    listed = await _search(shop, name_or_email=customers.word)
    left_out = {gone, own, planless, archived, no_tier}
    assert left_out.isdisjoint(p["org_id"] for p in listed["plans"])
    assert listed["total"] == 3


async def test_who_read_it_is_logged_and_not_what_for(
    shop: Shop, customers: Customers, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO"):
        await _search(shop, name_or_email=customers.word, states=["ended"], page=2)
    logged = [r.getMessage() for r in caplog.records if r.name.startswith("backend")]
    assert any(
        shop.staff in line and "page=2" in line and "ended" in line for line in logged
    )
    assert customers.word not in "\n".join(logged)


async def test_only_staff_read_it(shop: Shop, customers: Customers) -> None:
    owner = await prisma.orgmember.find_first_or_raise(
        where={"orgId": customers.ids["Tomorrow"], "isOwner": True}
    )
    answered = await shop.send(
        owner.userId,
        "POST",
        URL,
        org_id=customers.ids["Tomorrow"],
        json={"name_or_email": customers.word},
    )
    assert answered.status_code == 403, answered.text
    assert customers.word not in answered.text


SEARCHED = "maya@bakery.example"


@pytest.mark.parametrize("failure", [ConnectionError, ValueError])
async def test_the_report_of_a_failed_search_holds_nothing_of_it(
    shop: Shop, monkeypatch: pytest.MonkeyPatch, failure: type[Exception]
) -> None:
    """Of the whole request: every frame of the app, down to the query that fails."""

    async def fails(*args: object, **_: object) -> None:
        raise failure(f"no answer to {args}")

    async def receive() -> dict[str, object]:
        body = json.dumps({"name_or_email": SEARCHED}).encode()
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(_: object) -> None:
        pass

    monkeypatch.setattr(org_plan_list, "query_raw_with_schema", fails)
    headers = {USER_HEADER: shop.staff, "Content-Type": "application/json"}
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": URL,
        "raw_path": URL.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": ("127.0.0.1", 1),
        "server": ("test", 80),
    }
    # The app answers 500, and lets the error through to whoever reports it.
    with pytest.raises(OrgPlansUnreadableError) as failed:
        await app(scope, receive, send)
    event, hint = event_from_exception(
        (failed.type, failed.value, failed.tb), client_options=DEFAULT_OPTIONS
    )
    before = json.dumps(event, default=str)
    after = json.dumps(_before_send(event, hint), default=str)

    # The frame that holds the body is there, raw and read, so this can fail.
    assert all(f'"{name}"' in before for name in ("body", "body_bytes", "json_body"))
    assert "maya" in before
    assert "maya" not in after and "bakery" not in after
    assert failure.__name__ in after


async def _organization(
    accounts: Accounts, name: str, days: float | None, status: str
) -> str:
    org_id, _ = await accounts.team_org(await accounts.personal())
    await prisma.organization.update(where={"id": org_id}, data={"name": name})
    await prisma.organizationsubscription.create(
        data={
            "organizationId": org_id,
            "planTier": "BUSINESS",
            "status": status,
            "seats": 6,
            "endsAt": (
                None if days is None else datetime.now(UTC) + timedelta(days=days)
            ),
        }
    )
    return org_id


async def _search(shop: Shop, **asked: Any) -> dict[str, Any]:
    answered: httpx.Response = await shop.send(shop.staff, "POST", URL, json=asked)
    assert answered.status_code == 200, answered.text
    return answered.json()


def _names(listed: dict[str, Any]) -> list[str]:
    return [plan["name"].rsplit(" ", 1)[0] for plan in listed["plans"]]
