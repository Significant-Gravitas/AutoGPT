"""Which accounts have organizations without a plan, as staff list them: through the
real app, Postgres and the setups' own routes."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from backend.api.request_path.customer_setup_test import (
    Shop,
    _handed_over_to,
    payments_on,
    shop,
)
from backend.data.db import prisma

__all__ = ["payments_on", "shop"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.real_org_access,
]

ACCESS = "/api/admin/org-access"


async def test_each_account_comes_with_its_organizations_and_whether_they_have_a_plan(
    shop: Shop,
) -> None:
    alone, unplanned, customer = [shop.buyer() for _ in range(3)]
    for account in (alone, unplanned):
        await shop.sign_in(account)
        await shop.switch_access(account, True)
    assert (await shop.create_org(unplanned, "Oakline")).status_code == 200
    colleagues = await _handed_over_to(shop, unplanned, "Birch")
    await shop.sign_in(customer)
    await shop.saved(customer, organization_name="Acme")

    assert await _listed(shop, alone) == []
    assert await _listed(shop, unplanned) == [("Birch", False), ("Oakline", False)]
    assert await _listed(shop, customer) == [("Acme", True)]
    assert await _without_plan(shop, alone, unplanned, customer) == {alone, unplanned}

    # A plan that was canceled is one: the customer is in the list of plans.
    await _plan(shop, colleagues, status="canceled")
    assert await _listed(shop, unplanned) == [("Birch", True), ("Oakline", False)]
    assert await _without_plan(shop, alone, unplanned, customer) == {alone}


async def test_only_a_live_plan_of_their_own_leaves_them_out(shop: Shop) -> None:
    """The plan of an organization they are only a member of isn't theirs, nor that of
    one they are leaving, nor of a deleted one."""
    owner, colleague = shop.buyer(), shop.buyer()
    for account in (owner, colleague):
        await shop.sign_in(account)
        await shop.switch_access(account, True)
    await shop.saved(owner, organization_name="Acme")
    [acme] = await shop.orgs(owner)
    org_id = acme["org_id"]
    await prisma.orgmember.create(
        data={"orgId": org_id, "userId": colleague, "status": "ACTIVE"}
    )
    assert await _without_plan(shop, owner, colleague) == {colleague}

    await prisma.orgmember.update_many(
        where={"orgId": org_id, "userId": owner}, data={"status": "SUSPENDED"}
    )
    assert await _without_plan(shop, owner) == {owner}
    await prisma.orgmember.update_many(
        where={"orgId": org_id, "userId": owner}, data={"status": "ACTIVE"}
    )
    assert await _without_plan(shop, owner) == set()
    await prisma.organization.update(
        where={"id": org_id}, data={"deletedAt": datetime.now(UTC)}
    )
    assert await _without_plan(shop, owner) == {owner}


async def test_whom_a_setup_waits_for_is_not_without_one(shop: Shop) -> None:
    waited_for, unproved = shop.buyer(), shop.buyer()
    for account, proven in ((waited_for, True), (unproved, False)):
        await shop.sign_in(account, proven=proven)
        await shop.switch_access(account, True)
    assert await _without_plan(shop, waited_for, unproved) == {waited_for, unproved}

    claimed = await shop.saved(waited_for)
    assert claimed["pending"]["state"] == "organization"
    waiting = (await shop.saved(unproved))["pending"]
    assert waiting["state"] == "email_not_verified"
    assert await _without_plan(shop, waited_for, unproved) == set()

    # Whoever claimed it has it, whatever their address is now.
    await prisma.authuser.update(
        where={"id": waited_for}, data={"email": f"moved-{waited_for}@example.com"}
    )
    assert await _without_plan(shop, waited_for, unproved) == set()
    canceled = await shop.send(
        shop.staff, "DELETE", f"/api/admin/org-customer-setups/{waiting['id']}"
    )
    assert canceled.status_code == 204, canceled.text
    assert await _without_plan(shop, waited_for, unproved) == {unproved}


async def test_the_count_and_the_pages_are_of_what_was_asked_for(shop: Shop) -> None:
    accounts = [shop.buyer() for _ in range(3)]
    for account in accounts:
        await shop.sign_in(account)
        await shop.switch_access(account, True)
    await shop.saved(accounts[0], organization_name="Acme")
    before = (await _page(shop, without_plan=True, page_size=1))["total"]
    everyone = (await _page(shop, page_size=1))["total"]

    await shop.saved(accounts[1], organization_name="Oakline")

    after = await _page(shop, without_plan=True, page_size=1)
    assert (after["total"], len(after["grants"])) == (before - 1, 1)
    assert (await _page(shop, page_size=1))["total"] == everyone
    found = await _page(shop, search=accounts[1], without_plan=True)
    assert (found["total"], found["grants"]) == (0, [])


async def test_the_pages_follow_each_other_newest_first(shop: Shop) -> None:
    accounts = [shop.buyer() for _ in range(3)]
    for account in accounts:
        await shop.sign_in(account)
        await shop.switch_access(account, True)
    # A minute apart, as two made in one millisecond have no order.
    now = datetime.now(UTC)
    for age, account in enumerate(reversed(accounts)):
        await prisma.orgaccessgrant.update(
            where={"userId": account}, data={"createdAt": now - timedelta(minutes=age)}
        )
    shared = f"pages-{accounts[0][-8:]}"
    await prisma.user.update_many(where={"id": {"in": accounts}}, data={"name": shared})

    pages = [
        await _page(shop, search=shared, without_plan=True, page=page, page_size=1)
        for page in (1, 2, 3, 4)
    ]

    assert [page["total"] for page in pages] == [3] * 4
    assert [[grant["user_id"] for grant in page["grants"]] for page in pages] == [
        *([account] for account in reversed(accounts)),
        [],
    ]


async def test_only_staff_read_it(shop: Shop) -> None:
    account = shop.buyer()
    await shop.sign_in(account)

    refused = await shop.send(account, "GET", ACCESS, params={"without_plan": True})

    assert refused.status_code == 403


async def _page(shop: Shop, **params: Any) -> dict[str, Any]:
    listed = await shop.send(shop.staff, "GET", ACCESS, params=params)
    assert listed.status_code == 200, listed.text
    return listed.json()


async def _listed(shop: Shop, account: str) -> list[tuple[str, bool]]:
    [grant] = (await _page(shop, search=account))["grants"]
    assert grant["user_id"] == account
    return [(o["org_name"], o["has_plan"]) for o in grant["owned_organizations"]]


async def _without_plan(shop: Shop, *accounts: str) -> set[str]:
    return {
        grant["user_id"]
        for account in accounts
        for grant in (await _page(shop, search=account, without_plan=True))["grants"]
    }


async def _plan(shop: Shop, org_id: str, **terms: Any) -> None:
    saved = await shop.send(
        shop.staff,
        "PUT",
        f"/api/admin/org-plans/orgs/{org_id}",
        json={"tier": "BUSINESS", "seats": 3, **terms},
    )
    assert saved.status_code == 200, saved.text
