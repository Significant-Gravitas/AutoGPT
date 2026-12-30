"""Moving a waiting customer's setup to another address, through the real app against
Postgres and Redis: all or nothing, asked and refused as in a new setup."""

import asyncio
from typing import Any

import httpx
import pytest
from prisma.models import OrgCustomerSetup

from backend.api.features.orgs import customer_setup_move
from backend.api.request_path import customer_setup_test
from backend.api.request_path.customer_setup_test import (
    BARE,
    SETUPS,
    WHOLE,
    Shop,
    _one_then_other,
    _plan,
    _set_plan_by_hand,
    _setup_past_its_last_day,
    _sign_in_methods,
    _team_owner,
    _until,
    shop,
)
from backend.data.db import prisma

__all__ = ["shop"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.real_org_access,
]
payments_on = customer_setup_test.payments_on


async def test_it_waits_for_the_other_address_with_what_was_sold(shop: Shop) -> None:
    typo, buyer = shop.buyer(), shop.buyer()
    terms = {"note": "INV-7", "about": "A bakery", "organization_name": "Acme"}
    before = (await shop.saved(typo, **terms))["pending"]

    moved = await _move(shop, before, f"  {buyer.upper()}@Example.com ")

    assert moved.status_code == 200, moved.text
    pending = moved.json()["pending"]
    assert pending == {**before, "email": f"{buyer}@example.com"}
    assert await shop.waiting(typo) is None
    await shop.sign_in(typo)
    assert await shop.orgs(typo) == []
    assert await shop.can_create(typo) is False
    await shop.sign_in(buyer)
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def test_an_account_there_is_asked_about_before_anything_moves(
    shop: Shop,
) -> None:
    first, buyer = shop.buyer(), shop.buyer()
    setup = (await shop.saved(first))["pending"]
    await shop.sign_in(first)
    await shop.sign_in(buyer)
    await _sign_in_methods(buyer, "google")
    before = await _row(setup)

    for wrong in (None, first):
        asked = await _move(
            shop, setup, buyer, organization_name="Acme", confirmed_account_id=wrong
        )
        account = asked.json()["choice"]["account"]
        assert (account["id"], account["sign_in_methods"]) == (buyer, ["google"])
    assert await _row(setup) == before
    assert await shop.can_create(first) is True
    assert await shop.orgs(buyer) == []

    given = await _move(
        shop, setup, buyer, organization_name="Acme", confirmed_account_id=buyer
    )
    assert given.json()["organization_created"] is True
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]
    assert await shop.can_create(first) is False


async def test_the_account_before_loses_what_the_setup_gave_it(shop: Shop) -> None:
    first, buyer = shop.buyer(), shop.buyer()
    setup = (await shop.saved(first))["pending"]
    await shop.sign_in(first)
    # Not the one the plan is for, so the setup still waits.
    await prisma.orgcustomersetup.update(
        where={"id": setup["id"]}, data={"organizationName": "Later"}
    )
    for name in ("Bare", "Planned"):
        assert (await shop.create_org(first, name)).status_code == 200
    _, planned = await shop.orgs(first)
    await _set_plan_by_hand(shop, planned["org_id"])

    moved = (await _move(shop, setup, buyer)).json()["pending"]

    assert (moved["state"], moved["gave_access"]) == ("no_account", False)
    assert [org["access_enabled"] for org in await shop.orgs(first)] == [False, True]
    assert await prisma.orgaccessgrant.find_unique(where={"userId": first}) is None
    # Their next sign-in finds nothing.
    await shop.sign_in(first)
    assert await prisma.orgaccessgrant.find_unique(where={"userId": first}) is None
    await shop.sign_in(buyer)
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def test_a_stopped_one_goes_on_at_the_other_address(shop: Shop) -> None:
    first, buyer = shop.buyer(), shop.buyer()
    setup = (await shop.saved(first))["pending"]
    await shop.sign_in(first)
    await shop.switch_access(first, on=False)

    moved = (await _move(shop, setup, buyer, organization_name="Acme")).json()

    assert moved["pending"]["state"] == "no_account"
    await shop.sign_in(buyer)
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]
    assert await shop.can_create(first) is False


async def test_the_account_that_has_it_keeps_it_under_its_new_address(
    shop: Shop,
) -> None:
    buyer, renamed = shop.buyer(), shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    await prisma.authuser.update(
        where={"id": buyer}, data={"email": f"{renamed}@example.com"}
    )

    moved = await _move(shop, setup, renamed, confirmed_account_id=buyer)

    pending = moved.json()["pending"]
    assert (pending["state"], pending["gave_access"]) == ("organization", True)
    assert await shop.can_create(buyer) is True
    assert (await shop.create_org(buyer)).status_code == 200
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def test_what_refuses_a_new_setup_refuses_the_move_and_leaves_all_as_it_was(
    shop: Shop,
) -> None:
    first, taken = shop.buyer(), shop.buyer()
    owner = await _team_owner(shop, "Acme")
    (acme,) = await shop.orgs(owner)
    await _set_plan_by_hand(shop, acme["org_id"])
    setup = (await shop.saved(first, organization_name="Acme"))["pending"]
    other = (await shop.saved(taken))["pending"]
    await shop.sign_in(first, proven=False)
    before, others = await _row(setup), await _row(other)

    async def refused(to: str, status: int, says: str, **answers: Any) -> None:
        answer = await _move(shop, setup, to, **answers)
        assert answer.status_code == status, answer.text
        assert says in answer.text
        assert (await _row(setup), await _row(other)) == (before, others)

    await refused(taken, 409, "already waiting")
    await refused(first, 409, "for that address already")
    confirmed = {"confirmed_account_id": owner}
    await refused(owner, 409, "already owns Acme, with a plan", **confirmed)
    await refused(
        owner,
        409,
        "can't take this setup",
        organization_id=acme["org_id"],
        **confirmed,
    )
    await refused(f"{first}@example.com\u200b", 422, "plain letter")
    await refused(
        shop.buyer(), 422, "not both", organization_id="x", organization_name="y"
    )
    assert [_plan(org) for org in await shop.orgs(owner)] == [("PRO", 9, 0, True)]

    await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")
    gone = await _move(shop, setup, shop.buyer())
    assert gone.status_code == 404


async def test_one_whose_last_day_passed_isnt_moved(shop: Shop) -> None:
    first, buyer = shop.buyer(), shop.buyer()
    await shop.saved(first)
    await _setup_past_its_last_day(shop, first)
    setup = await shop.waiting(first)
    assert setup is not None

    refused = await _move(shop, setup, buyer)

    assert refused.status_code == 400
    assert "last day has already passed" in refused.json()["detail"]
    assert await shop.waiting(first) == setup


async def test_an_organization_there_is_chosen_first(shop: Shop) -> None:
    first, owner = shop.buyer(), await _team_owner(shop, "Acme")
    (acme,) = await shop.orgs(owner)
    setup = (await shop.saved(first, organization_name="Globex"))["pending"]
    confirmed = {"confirmed_account_id": owner}

    asked = (await _move(shop, setup, owner, **confirmed)).json()["choice"]

    assert (asked["account"], asked["named"]) == (None, "Globex")
    assert [option["id"] for option in asked["without_plan"]] == [acme["org_id"]]
    assert await shop.waiting(first) is not None
    assert [_plan(org) for org in await shop.orgs(owner)] == [BARE]
    chosen = {"organization_id": acme["org_id"], **confirmed}
    given = (await _move(shop, setup, owner, **chosen)).json()
    assert given["organization"]["org_id"] == acme["org_id"]
    assert [_plan(org) for org in await shop.orgs(owner)] == [WHOLE]


async def test_an_organization_chosen_for_the_address_before_stays_behind(
    shop: Shop,
) -> None:
    first, buyer = await _team_owner(shop, "Acme"), shop.buyer()
    (acme,) = await shop.orgs(first)
    setup = await shop.saved_not_applied(first, organization_id=acme["org_id"])

    moved = (await _move(shop, setup, buyer)).json()["pending"]

    assert (moved["organization_id"], moved["organization_name"]) == (None, None)
    await shop.sign_in(first)
    assert [_plan(org) for org in await shop.orgs(first)] == [BARE]


async def test_the_record_names_both_accounts_and_no_address(shop: Shop) -> None:
    first, buyer, nobody = shop.buyer(), shop.buyer(), shop.buyer()
    setup = (await shop.saved(first))["pending"]
    await shop.sign_in(first, proven=False)
    await shop.sign_in(buyer, proven=False)
    await _move(shop, setup, buyer, confirmed_account_id=buyer)
    await _move(shop, setup, nobody)

    records = await prisma.auditlog.find_many(
        where={"entityId": setup["id"], "action": "org_customer_setup.move"},
        order={"createdAt": "asc"},
    )
    assert [(r.actorUserId, r.afterJson) for r in records] == [
        (shop.staff, {"from_user_id": first, "to_user_id": buyer}),
        (shop.staff, {"from_user_id": buyer, "to_user_id": None}),
    ]
    assert "@" not in str([(r.beforeJson, r.afterJson) for r in records])


async def test_a_move_that_fails_halfway_changes_nothing(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, buyer = shop.buyer(), shop.buyer()
    setup = (await shop.saved(first))["pending"]
    await shop.sign_in(first)
    before = await _row(setup)

    async def fails(*_: Any) -> None:
        raise ValueError("the log can't be written")

    with monkeypatch.context() as broken:
        broken.setattr(customer_setup_move, "audit", fails)
        assert (await _move(shop, setup, buyer)).status_code == 400

    assert await _row(setup) == before
    assert await prisma.orgaccessgrant.find_unique(where={"userId": first})
    assert await shop.can_create(first) is True


@pytest.mark.parametrize("named", [None, "Acme"])
async def test_the_customer_signing_in_meanwhile_keeps_it_or_finds_it_gone(
    shop: Shop, monkeypatch: pytest.MonkeyPatch, named: str | None
) -> None:
    """The move holds the setup as they sign in: they wait, and find nothing. They
    are first: the move is refused, and they have it."""
    first, late, buyer = shop.buyer(), shop.buyer(), shop.buyer()
    setup = (await shop.saved(first, organization_name=named))["pending"]
    lates = (await shop.saved(late, organization_name=named))["pending"]
    held = asyncio.Event()
    others: list[asyncio.Task[Any]] = []
    hold = customer_setup_move.hold_setup

    async def hold_then_they_sign_in(tx: Any, setup_id: str) -> Any:
        found = await hold(tx, setup_id)
        held.set()
        await _until(tx, lambda: bool(others) and others[0].done())
        return found

    with monkeypatch.context() as racing:
        racing.setattr(customer_setup_move, "hold_setup", hold_then_they_sign_in)
        moved, _ = await _one_then_other(
            _move(shop, setup, buyer), held, lambda: shop.sign_in(first), others
        )
    assert moved.status_code == 200, moved.text
    assert await shop.orgs(first) == []
    assert await shop.can_create(first) is False
    assert await shop.waiting(buyer) is not None

    ask = customer_setup_move.account_signing_in_with

    async def ask_then_they_sign_in(email: str) -> Any:
        found = await ask(email)
        await shop.sign_in(late)
        return found

    monkeypatch.setattr(
        customer_setup_move, "account_signing_in_with", ask_then_they_sign_in
    )
    refused = await _move(shop, lates, shop.buyer())
    assert refused.status_code == (409 if named is None else 404)
    assert await shop.can_create(late) is True
    assert len(await shop.orgs(late)) == (0 if named is None else 1)


async def test_only_staff_move_one(shop: Shop) -> None:
    first, buyer = shop.buyer(), shop.buyer()
    setup = (await shop.saved(first))["pending"]
    await shop.sign_in(first)

    answer = await shop.send(
        first,
        "POST",
        f"{SETUPS}/{setup['id']}/move",
        json={"email": f"{buyer}@example.com"},
    )

    assert answer.status_code == 403
    assert await shop.waiting(first) is not None


async def _move(
    shop: Shop, setup: dict[str, Any], to: str, **answers: Any
) -> httpx.Response:
    email = to if "@" in to else f"{to}@example.com"
    return await shop.send(
        shop.staff,
        "POST",
        f"{SETUPS}/{setup['id']}/move",
        json={"email": email, **answers},
    )


async def _row(setup: dict[str, Any]) -> OrgCustomerSetup:
    return await OrgCustomerSetup.prisma().find_unique_or_raise(
        where={"id": setup["id"]}
    )
