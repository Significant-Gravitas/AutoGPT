"""What staff see of an address before they set a customer up, through the real app and
Postgres: the account that signs in with it and where it stands, with nothing saved."""

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from backend.api.request_path.customer_setup_test import (
    SETUPS,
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


async def test_an_address_nobody_uses_says_only_whether_a_setup_waits(
    shop: Shop, caplog: pytest.LogCaptureFixture
) -> None:
    buyer = shop.buyer()

    with caplog.at_level(logging.INFO):
        nobody = await _checked(shop, f"  {buyer.upper()}@Example.com ")
    assert nobody == {"account": None, "waiting_setup_id": None}
    assert buyer not in caplog.text.lower()

    setup = (await shop.saved(buyer))["pending"]
    assert await _checked(shop, f"{buyer}@example.com") == {
        "account": None,
        "waiting_setup_id": setup["id"],
    }
    assert await _checked(shop, f"other-{buyer}@example.com") == {
        "account": None,
        "waiting_setup_id": None,
    }


async def test_an_account_comes_with_every_fact_and_nothing_is_saved(
    shop: Shop,
) -> None:
    buyer = shop.buyer()
    await shop.sign_in(buyer, proven=False)
    account = await _account(shop, buyer)
    assert account == {
        "id": buyer,
        "name": account["name"],
        "image": None,
        "created_at": account["created_at"],
        "sign_in_methods": [],
        "last_signed_in_at": None,
        "is_verified": False,
        "is_banned": False,
        "is_closed": False,
        "has_access": False,
        "organizations": [],
    }

    await shop.sign_in(buyer)
    await prisma.user.update(where={"id": buyer}, data={"name": "Kai Moreno"})
    # An address can be stored with capitals.
    await prisma.authuser.update(
        where={"id": buyer},
        data={"email": f"{buyer}@Example.com", "image": "https://example.com/kai.png"},
    )
    for provider in ("google", "credential"):
        await prisma.authaccount.create(
            data={
                "id": uuid.uuid4().hex,
                "accountId": uuid.uuid4().hex,
                "providerId": provider,
                "userId": buyer,
            }
        )
    signed_in = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)
    await prisma.authipevent.create(
        data={
            "userId": buyer,
            "kind": "SIGN_IN",
            "ipAddress": "192.0.2.1",
            "createdAt": signed_in,
        }
    )
    await shop.switch_access(buyer, True)
    assert (await shop.create_org(buyer, "Oakline")).status_code == 200
    planned = await _handed_over_to(shop, buyer, "Acme")
    await shop.send(
        shop.staff,
        "PUT",
        f"/api/admin/org-plans/orgs/{planned}",
        json={"tier": "BUSINESS", "seats": 3, "status": "canceled"},
    )
    joined = await _handed_over_to(shop, buyer, "Birch")
    await prisma.orgmember.update_many(
        where={"orgId": joined, "userId": buyer}, data={"isOwner": False}
    )
    left = await _handed_over_to(shop, buyer, "Cedar")
    await prisma.orgmember.update_many(
        where={"orgId": left, "userId": buyer}, data={"status": "REMOVED"}
    )

    account = await _account(shop, buyer)

    assert account["name"] == "Kai Moreno"
    assert account["image"] == "https://example.com/kai.png"
    assert account["sign_in_methods"] == ["credential", "google"]
    assert datetime.fromisoformat(account["last_signed_in_at"]) == signed_in
    assert (account["is_verified"], account["has_access"]) == (True, True)
    assert [
        (org["name"], org["is_owner"], org["has_plan"])
        for org in account["organizations"]
    ] == [("Acme", True, True), ("Oakline", True, False), ("Birch", False, False)]
    assert await shop.waiting(buyer) is None


async def test_a_banned_and_a_closed_account_say_so(shop: Shop) -> None:
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    await prisma.authuser.update(where={"id": buyer}, data={"banned": True})
    banned = await _account(shop, buyer)
    assert (banned["is_banned"], banned["is_closed"]) == (True, False)

    await prisma.accountdeletionrequest.create(
        data={
            "userId": buyer,
            "eraseAfter": datetime.now(UTC) + timedelta(days=14),
            "source": "SETTINGS",
        }
    )
    try:
        both = await _account(shop, buyer)
        assert (both["is_banned"], both["is_closed"]) == (True, True)
    finally:
        await prisma.accountdeletionrequest.delete_many(where={"userId": buyer})


async def test_it_is_refused_as_saving_a_setup_would_be(shop: Shop) -> None:
    buyer, twin = shop.buyer(), shop.buyer()
    for account in (buyer, twin):
        await shop.sign_in(account)
    await prisma.authuser.update(
        where={"id": twin}, data={"email": f"{buyer}@EXAMPLE.com"}
    )
    two = await _check(shop, shop.staff, f"{buyer}@example.com")
    assert two.status_code == 409
    assert "More than one account" in two.json()["detail"]
    assert two.json()["code"] == "several_accounts"

    for typed in ("nobody", "a@example.com, b@example.com"):
        answer = await _check(shop, shop.staff, typed)
        assert answer.status_code == 422, answer.text
    # This one's first letter only looks like one. Its field says so, by a code as well.
    looks_right = await _check(shop, shop.staff, "\u0430nna@example.com")
    assert looks_right.status_code == 422, looks_right.text
    [why] = looks_right.json()["detail"]
    assert why["type"] == "character_in_address"
    assert why["msg"].startswith("Value error, email has a character that isn't")
    assert (await _check(shop, buyer, "a@example.com")).status_code == 403


async def _check(shop: Shop, who: str, email: str) -> httpx.Response:
    return await shop.send(
        who, "POST", f"{SETUPS}/check-address", json={"email": email}
    )


async def _checked(shop: Shop, email: str) -> dict[str, Any]:
    answer = await _check(shop, shop.staff, email)
    assert answer.status_code == 200, answer.text
    return answer.json()


async def _account(shop: Shop, buyer: str) -> dict[str, Any]:
    account = (await _checked(shop, f"{buyer}@example.com"))["account"]
    assert account is not None
    return account
