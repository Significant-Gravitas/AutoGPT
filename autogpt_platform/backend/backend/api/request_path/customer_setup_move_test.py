"""Moving a waiting customer's setup to another address, through the real app against
Postgres and Redis: all or nothing, asked and refused as in a new setup."""

import asyncio
from typing import Any

import httpx
import pytest
from prisma.enums import AccountDeletionSource
from prisma.models import OrgCustomerSetup

from backend.api.features.orgs import customer_setup_admin, customer_setup_move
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
from backend.data.account_deletion import close_account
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

    async def refused(
        to: str, status: int, says: str, code: str | None, **answers: Any
    ) -> None:
        answer = await _move(shop, setup, to, **answers)
        assert answer.status_code == status, answer.text
        assert says in answer.text
        assert answer.json().get("code") == code
        assert (await _row(setup), await _row(other)) == (before, others)

    await refused(taken, 409, "already waiting", "setup_already_waiting")
    await refused(first, 409, "for that address already", "setup_has_that_address")
    confirmed = {"confirmed_account_id": owner}
    await refused(
        owner, 409, "already owns Acme, with a plan", "owns_that_name", **confirmed
    )
    await refused(
        owner,
        409,
        "can't take this setup",
        "organization_unavailable",
        organization_id=acme["org_id"],
        **confirmed,
    )
    await refused(f"{first}@example.com\u200b", 422, "plain letter", None)
    await refused(
        shop.buyer(), 422, "not both", None, organization_id="x", organization_name="y"
    )
    assert [_plan(org) for org in await shop.orgs(owner)] == [("PRO", 9, 0, True)]

    await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")
    gone = await _move(shop, setup, shop.buyer())
    assert (gone.status_code, gone.json()["code"]) == (404, "setup_gone")


async def test_a_setup_of_a_newer_servers_plan_waits_for_that_server(
    shop: Shop,
) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await prisma.orgcustomersetup.update(
        where={"id": setup["id"]}, data={"planTier": "UNHEARD_OF"}
    )

    before = await _row(setup)

    refused = await _move(shop, setup, shop.buyer())

    assert (refused.status_code, refused.json()["code"]) == (409, "plan_not_known")
    assert await _row(setup) == before


async def test_the_account_there_can_be_given_another_organization(shop: Shop) -> None:
    first, owner = shop.buyer(), await _team_owner(shop, "Acme")
    setup = (await shop.saved(first, organization_name="Globex"))["pending"]
    confirmed = {"confirmed_account_id": owner}
    asked = (await _move(shop, setup, owner, **confirmed)).json()
    assert asked["choice"]["named"] == "Globex"

    given = (await _move(shop, setup, owner, create_another=True, **confirmed)).json()

    assert given["organization_created"] is True
    orgs = [(org["name"], _plan(org)) for org in await shop.orgs(owner)]
    assert orgs == [("Acme", BARE), ("Globex", WHOLE)]


async def test_one_whose_last_day_passed_isnt_moved(shop: Shop) -> None:
    first, buyer = shop.buyer(), shop.buyer()
    await shop.saved(first)
    await _setup_past_its_last_day(shop, first)
    setup = await shop.waiting(first)
    assert setup is not None

    refused = await _move(shop, setup, buyer)

    assert refused.status_code == 400
    assert "last day has already passed" in refused.json()["detail"]
    assert refused.json()["code"] == "last_day_passed"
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


@pytest.mark.parametrize("has_an_account", [True, False])
async def test_an_organization_chosen_for_the_address_before_stays_behind(
    shop: Shop, has_an_account: bool
) -> None:
    first, buyer = await _team_owner(shop, "Acme"), shop.buyer()
    (acme,) = await shop.orgs(first)
    setup = await shop.saved_not_applied(first, organization_id=acme["org_id"])

    if has_an_account:
        await shop.sign_in(buyer)

    moved = (await _move(shop, setup, buyer, confirmed_account_id=buyer)).json()

    waits = moved["pending"]
    assert (waits["organization_id"], waits["organization_name"]) == (None, None)
    await shop.sign_in(first)
    assert [_plan(org) for org in await shop.orgs(first)] == [BARE]


async def test_the_record_names_both_accounts_and_no_address(shop: Shop) -> None:
    first, bystander, nobody = shop.buyer(), shop.buyer(), shop.buyer()
    setup = (await shop.saved(first))["pending"]
    await shop.sign_in(first)
    await shop.sign_in(bystander, proven=False)
    named = {"organization_name": "Acme", "confirmed_account_id": bystander}
    await _move(shop, setup, bystander, **named)
    # The account at that address never proved it, so it had nothing to lose.
    await _move(shop, setup, nobody)

    records = await prisma.auditlog.find_many(
        where={"entityId": setup["id"], "action": "org_customer_setup.move"},
        order={"createdAt": "asc"},
    )
    acme = {"organization_named": True, "organization_id": None}
    assert [(r.actorUserId, r.afterJson) for r in records] == [
        (shop.staff, {"from_user_id": first, "to_user_id": bystander, **acme}),
        (shop.staff, {"from_user_id": None, "to_user_id": None, **acme}),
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
    held_back_by: list[str | None] = []
    hold = customer_setup_move.hold_setup

    async def hold_then_they_sign_in(tx: Any, setup_id: str) -> Any:
        found = await hold(tx, setup_id)
        held.set()
        waited = await _until(tx, lambda: bool(others) and others[0].done())
        held_back_by.append(waited)
        return found

    with monkeypatch.context() as racing:
        racing.setattr(customer_setup_move, "hold_setup", hold_then_they_sign_in)
        moved, _ = await _one_then_other(
            _move(shop, setup, buyer), held, lambda: shop.sign_in(first), others
        )
    assert moved.status_code == 200, moved.text
    # The setup's row, which the move holds until it is written.
    assert held_back_by == ["transactionid"]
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


async def test_what_somebody_saves_meanwhile_isnt_written_over(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the move's look at the setup and its write, another member of staff
    gives it a new name and more seats."""
    first, buyer = shop.buyer(), shop.buyer()
    setup = (await shop.saved(first, organization_name="Acme"))["pending"]
    settle = customer_setup_move.settle

    async def settle_then_it_is_saved(*args: Any, **kwargs: Any) -> Any:
        place = await settle(*args, **kwargs)
        changed = await shop.change(setup, organization_name="Globex", seats=8)
        assert changed.status_code == 200, changed.text
        return place

    with monkeypatch.context() as meanwhile:
        meanwhile.setattr(customer_setup_move, "settle", settle_then_it_is_saved)
        refused = await _move(shop, setup, buyer)

    assert refused.status_code == 409
    assert "changed while it was being moved" in refused.json()["detail"]
    assert refused.json()["code"] == "setup_changed"
    assert await shop.waiting(buyer) is None
    waiting = await shop.waiting(first)
    assert waiting and (waiting["organization_name"], waiting["seats"]) == ("Globex", 8)
    # Looked at again, it moves as it is now.
    moved = (await _move(shop, setup, buyer)).json()["pending"]
    assert (moved["organization_name"], moved["seats"]) == ("Globex", 8)


@pytest.mark.parametrize("doing", ["saved", "canceled"])
async def test_what_was_meant_for_the_address_before_doesnt_reach_the_next(
    shop: Shop, monkeypatch: pytest.MonkeyPatch, doing: str
) -> None:
    """It is moved between another member of staff's look at it and their write: a
    save would put an organization of the account before on it, where it could never
    start, and a cancel would take it from the new address."""
    first, buyer = await _team_owner(shop, "Acme"), shop.buyer()
    (acme,) = await shop.orgs(first)
    setup = await shop.saved_not_applied(
        first, organization_name="Globex", create_another=True
    )
    url = f"{SETUPS}/{setup['id']}"
    name = "settle" if doing == "saved" else "waiting_setup"
    looks = getattr(customer_setup_admin, name)

    async def looks_then_it_is_moved(*args: Any, **kwargs: Any) -> Any:
        found = await looks(*args, **kwargs)
        moved = await _move(shop, setup, buyer)
        assert moved.status_code == 200, moved.text
        return found

    terms = {
        "tier": "MAX",
        "seats": 8,
        "organization_id": acme["org_id"],
        "confirmed_account_id": first,
    }
    with monkeypatch.context() as meanwhile:
        meanwhile.setattr(customer_setup_admin, name, looks_then_it_is_moved)
        refused = (
            await shop.send(shop.staff, "PUT", url, json=terms)
            if doing == "saved"
            else await shop.send(shop.staff, "DELETE", url)
        )

    assert refused.status_code == 409, refused.text
    assert refused.json()["code"] == "setup_changed"
    waiting = await shop.waiting(buyer)
    assert waiting and (waiting["organization_id"], waiting["seats"]) == (None, 3)
    await shop.sign_in(buyer)
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]
    assert [_plan(org) for org in await shop.orgs(first)] == [BARE]


async def test_one_of_an_account_that_cant_sign_in_any_more_is_moved_not_changed(
    shop: Shop,
) -> None:
    first, buyer = shop.buyer(), shop.buyer()
    setup = (await shop.saved(first))["pending"]
    await shop.sign_in(first)
    await prisma.authuser.delete(where={"id": first})

    changed = await shop.change(setup, seats=8)
    assert changed.status_code == 409
    assert "can't sign in any more" in changed.json()["detail"]
    assert changed.json()["code"] == "account_cannot_sign_in"
    row = await _row(setup)
    assert (row.seats, row.claimedByUserId) == (3, first)

    moved = await _move(shop, setup, buyer)
    assert moved.json()["pending"]["state"] == "no_account"


@pytest.mark.parametrize("claimed", [True, False])
async def test_a_move_gives_the_same_account_no_access_back(
    shop: Shop, claimed: bool
) -> None:
    """Theirs was taken back, claimed or not, and they have a new address since. Staff
    give it again, on its own."""
    buyer, renamed = shop.buyer(), shop.buyer()
    if claimed:
        setup = (await shop.saved(buyer))["pending"]
        await shop.sign_in(buyer)
    else:
        await shop.sign_in(buyer)
        setup = await shop.saved_not_applied(buyer)
    await shop.switch_access(buyer, on=False)
    await _now_at(buyer, renamed)

    moved = await _move(shop, setup, renamed, confirmed_account_id=buyer)

    assert moved.json()["pending"]["state"] == "access_revoked"
    assert await prisma.orgaccessgrant.find_unique(where={"userId": buyer}) is None
    again = await shop.change(setup, organization_name="Acme")
    assert again.json()["organization_created"] is True


@pytest.mark.parametrize("state", ["banned", "closed", "open"])
async def test_a_stop_stays_for_an_account_that_gets_nothing(
    shop: Shop, real_ban_lookup: None, state: str
) -> None:
    first, buyer = shop.buyer(), shop.buyer()
    setup = (await shop.saved(first))["pending"]
    await shop.sign_in(first)
    await shop.switch_access(first, on=False)
    await shop.sign_in(buyer)
    if state == "banned":
        await prisma.authuser.update(where={"id": buyer}, data={"banned": True})
    elif state == "closed":
        await close_account(buyer, AccountDeletionSource.SETTINGS)

    moved = await _move(shop, setup, buyer, confirmed_account_id=buyer)

    is_open = state == "open"
    waits = "organization" if is_open else "account_unavailable"
    assert moved.json()["pending"]["state"] == waits
    assert (await _row(setup)).accessRevoked is not is_open


@pytest.mark.parametrize("claimed", [True, False])
async def test_the_organization_chosen_stays_chosen_for_the_same_account(
    shop: Shop, claimed: bool
) -> None:
    buyer, renamed = await _team_owner(shop, "Acme", "Beta"), shop.buyer()
    _, beta = await shop.orgs(buyer)
    setup = await shop.saved_not_applied(buyer, organization_id=beta["org_id"])
    if claimed:
        await prisma.orgcustomersetup.update(
            where={"id": setup["id"]}, data={"claimedByUserId": buyer}
        )
    await _now_at(buyer, renamed)

    # Two could take it, and nobody is asked which.
    moved = (await _move(shop, setup, renamed, confirmed_account_id=buyer)).json()

    assert moved["organization"]["org_id"] == beta["org_id"]
    assert [_plan(org) for org in await shop.orgs(buyer)] == [BARE, WHOLE]


async def _now_at(user_id: str, address: str) -> None:
    """They confirmed a new address, which the frontend's change of it writes to both."""
    email = f"{address}@example.com"
    await prisma.authuser.update(where={"id": user_id}, data={"email": email})
    await prisma.user.update(where={"id": user_id}, data={"email": email})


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
