"""What staff read of what was done for a customer, end to end through the real app:
the setup, the buyer's first sign-in, and every change of the plan, the credits and the
access since."""

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest

from backend.api.request_path.customer_setup_test import (
    SETUPS,
    Shop,
    _team_owner,
    payments_on,
    shop,
)
from backend.data import customer_history
from backend.data.db import prisma

__all__ = ["payments_on", "shop"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.real_org_access,
]

HISTORY = "/api/admin/customer-history"
LAST_DAY = "2099-06-30T23:59:59Z"


async def test_an_organizations_history_begins_with_its_setup(shop: Shop) -> None:
    dana = await _named(shop, "Dana")
    buyer = shop.buyer()
    setup = (await shop.saved(buyer, seats=15, ends_at=LAST_DAY))["pending"]
    changed = await shop.change(
        setup, seats=20, credits=5000, credit_reference=f"INV-{buyer}"
    )
    assert changed.status_code == 200, changed.text
    await shop.sign_in(buyer)
    await prisma.authaccount.create(
        data={
            "id": uuid.uuid4().hex,
            "accountId": uuid.uuid4().hex,
            "providerId": "google",
            "userId": buyer,
        }
    )
    assert (await shop.create_org(buyer)).status_code == 200
    [org] = await shop.orgs(buyer)
    org_id = org["org_id"]

    started, signed_in, change, set_up = await _history(shop, f"/orgs/{org_id}")
    assert [_said(e) for e in (set_up, change, signed_in, started)] == [
        ("set_up", "Dana"),
        ("setup_changed", "Dana"),
        ("buyer_signed_in", None),
        ("started", None),
    ]
    assert {e["setup_id"] for e in (set_up, change, signed_in, started)} == {
        setup["id"]
    }
    assert (set_up["setup"]["seats"], set_up["setup"]["credits"]) == (15, 5000)
    assert _day(set_up["setup"]["ends_at"]) == _day(LAST_DAY)
    assert change["setup"]["seats"] == 20
    assert signed_in["buyer_signs_in_with"] == ["google"]
    # Its plan and credits are part of the start, not steps of their own.
    assert (started["plan_before"], started["plan_after"]["seats"]) == (None, 20)
    assert started["credits"] == {"amount": 5000, "reference": f"INV-{buyer}"}
    assert started["created"] is True
    # The setup's own history says the same.
    assert await _history(shop, f"/setups/{setup['id']}") == [
        started,
        signed_in,
        change,
        set_up,
    ]

    rosa = await _named(shop, "Rosa")
    await _plan(shop, org_id, seats=12, note="Fewer people")
    await _plan(shop, org_id, seats=12, note="Fewer people", status="canceled")
    credited = await shop.send(
        shop.staff,
        "POST",
        f"/api/admin/org-plans/orgs/{org_id}/credits",
        json={"amount": 700, "reference": f"INV-2-{buyer}", "note": "Goodwill"},
    )
    assert credited.status_code == 200, credited.text
    for method in ("DELETE", "PUT"):
        await shop.send(
            shop.staff, method, f"/api/admin/org-access/orgs/{org_id}", json={}
        )

    on, off, credits, canceled, fewer, *before = await _history(shop, f"/orgs/{org_id}")
    assert [_said(e) for e in (fewer, canceled, credits, off, on)] == [
        ("plan_changed", "Rosa"),
        ("plan_changed", "Rosa"),
        ("credits_added", "Rosa"),
        ("turned_off", "Rosa"),
        ("turned_on", "Rosa"),
    ]
    assert (fewer["plan_before"]["seats"], fewer["plan_after"]["seats"]) == (20, 12)
    assert (canceled["plan_before"]["status"], canceled["plan_after"]["status"]) == (
        "active",
        "canceled",
    )
    assert credits["credits"] == {"amount": 700, "reference": f"INV-2-{buyer}"}
    assert before == [started, signed_in, change, set_up]
    assert {e["by_user_id"] for e in (fewer, set_up)} == {rosa, dana}

    # The buyer is named nowhere, nor what staff wrote beside a payment.
    whole = str(await _history(shop, f"/orgs/{org_id}"))
    assert f"{buyer}@example.com" not in whole
    assert "Goodwill" not in whole

    # Of a member of staff whose account is gone, only the id is left.
    await prisma.user.delete(where={"id": rosa})
    entries = await _history(shop, f"/orgs/{org_id}")
    assert (entries[0]["by_user_id"], entries[0]["by_name"]) == (rosa, None)


async def test_a_start_is_told_whole_and_nothing_after_it_is_taken_for_it(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _named(shop, "Dana")
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    await shop.saved(buyer, organization_name=f"Acme {buyer}")
    [org] = await shop.orgs(buyer)
    path = f"/orgs/{org['org_id']}"
    started = (await _history(shop, path))[0]
    assert (started["step"], started["credits"]["amount"]) == ("started", 5000)

    # Off for the organization, on again through the buyer's account: that records the
    # note of the setup, which gave the account its access.
    await shop.send(
        shop.staff, "DELETE", f"/api/admin/org-access/orgs/{org['org_id']}", json={}
    )
    await shop.switch_access(buyer, True)
    on, off, *before = await _history(shop, path)
    assert [_said(e) for e in (off, on)] == [
        ("turned_off", "Dana"),
        ("turned_on", "Dana"),
    ]
    assert before[0] == started

    # Among the newest rows, but not what was written with it.
    monkeypatch.setattr(customer_history, "MOST_ROWS", 3)
    cut = await _read(shop, path)
    assert (cut["is_whole"], cut["entries"]) == (False, [on, off, started])


async def test_a_waiting_setup_says_who_stopped_it_and_when(shop: Shop) -> None:
    await _named(shop, "Dana")
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    await _named(shop, "Rosa")
    await shop.switch_access(buyer, False)

    off, signed_in, set_up = await _history(shop, f"/setups/{setup['id']}")
    assert [_said(e) for e in (set_up, signed_in, off)] == [
        ("set_up", "Dana"),
        ("buyer_signed_in", None),
        ("turned_off_for_buyer", "Rosa"),
    ]

    await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")
    canceled, *rest = await _history(shop, f"/setups/{setup['id']}")
    assert (_said(canceled), rest) == (
        ("setup_canceled", "Rosa"),
        [off, signed_in, set_up],
    )
    # What happens to the account afterwards is not about the setup any more.
    await shop.switch_access(buyer, True)
    assert len(await _history(shop, f"/setups/{setup['id']}")) == 4


async def test_saving_a_stopped_setup_again_turns_the_buyer_on_again(
    shop: Shop,
) -> None:
    await _named(shop, "Dana")
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    await shop.switch_access(buyer, False)
    saved = await shop.change(setup, seats=4)
    assert saved.status_code == 200, saved.text

    history = await _history(shop, f"/setups/{setup['id']}")

    assert [_said(e) for e in reversed(history)][:3] == [
        ("set_up", "Dana"),
        ("buyer_signed_in", None),
        ("turned_off_for_buyer", "Dana"),
    ]
    assert {_said(e) for e in history[:-3]} == {
        ("setup_changed", "Dana"),
        ("turned_on_for_buyer", "Dana"),
    }


async def test_nothing_of_another_customer_is_in_it(shop: Shop) -> None:
    one, other = shop.buyer(), shop.buyer()
    for buyer in (one, other):
        await shop.sign_in(buyer)
        await shop.saved(buyer, organization_name=f"Acme {buyer}")
    [of_one], [of_other] = await shop.orgs(one), await shop.orgs(other)
    await _plan(shop, of_other["org_id"], seats=44)

    history = await _history(shop, f"/orgs/{of_one['org_id']}")

    assert [entry["step"] for entry in history] == [
        "started",
        "buyer_signed_in",
        "set_up",
    ]
    assert "44" not in {str((e["plan_after"] or {}).get("seats")) for e in history}


async def test_a_long_history_says_that_it_is_not_whole(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = await _team_owner(shop, "Acme")
    [org] = await shop.orgs(buyer)
    monkeypatch.setattr(customer_history, "MOST_ROWS", 2)

    for seats in (3, 4):
        await _plan(shop, org["org_id"], seats=seats)
    whole = await _read(shop, f"/orgs/{org['org_id']}")
    await _plan(shop, org["org_id"], seats=5)
    cut = await _read(shop, f"/orgs/{org['org_id']}")

    assert (whole["is_whole"], cut["is_whole"]) == (True, False)
    assert [e["plan_after"]["seats"] for e in cut["entries"]] == [5, 4]


async def test_a_claim_comes_after_the_access_it_gave_at_the_same_moment(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    claimed = {"entityId": setup["id"], "action": "org_customer_setup.claim"}
    claim = await prisma.auditlog.find_first_or_raise(where={**claimed})
    given = {"entityId": buyer, "action": "org_access.grant"}
    # Their ids say nothing of the order.
    await prisma.auditlog.update_many(
        where={**given}, data={"id": f"zz-{claim.id}", "createdAt": claim.createdAt}
    )
    monkeypatch.setattr(customer_history, "MOST_ROWS", 1)

    [entry] = (await _read(shop, f"/setups/{setup['id']}"))["entries"]

    assert entry["step"] == "buyer_signed_in"


async def test_only_staff_read_it_and_only_of_what_there_is(shop: Shop) -> None:
    buyer = await _team_owner(shop, "Acme")
    [org] = await shop.orgs(buyer)
    setup = (await shop.saved(shop.buyer()))["pending"]
    personal = await prisma.orgmember.find_first_or_raise(
        where={"userId": buyer, "Org": {"is": {"isPersonal": True}}}
    )

    for path in (f"/orgs/{org['org_id']}", f"/setups/{setup['id']}"):
        refused = await shop.send(buyer, "GET", f"{HISTORY}{path}")
        assert refused.status_code == 403, refused.text
    for path in (f"/orgs/{personal.orgId}", "/orgs/none", "/setups/none"):
        missing = await shop.send(shop.staff, "GET", f"{HISTORY}{path}")
        assert missing.status_code == 404, missing.text


async def _named(shop: Shop, name: str) -> str:
    """Another member of staff, whom the shop acts as from now on."""
    shop.staff = f"staff-{uuid.uuid4().hex[:8]}"
    shop.accounts._user_ids.append(shop.staff)
    await prisma.user.create(
        data={"id": shop.staff, "email": f"{shop.staff}@example.com", "name": name}
    )
    return shop.staff


async def _plan(shop: Shop, org_id: str, **terms: Any) -> None:
    saved = await shop.send(
        shop.staff,
        "PUT",
        f"/api/admin/org-plans/orgs/{org_id}",
        json={"tier": "BUSINESS", "seats": 3, "ends_at": LAST_DAY, **terms},
    )
    assert saved.status_code == 200, saved.text


async def _read(shop: Shop, path: str) -> dict[str, Any]:
    answer = await shop.send(shop.staff, "GET", f"{HISTORY}{path}")
    assert answer.status_code == 200, answer.text
    return answer.json()


async def _history(shop: Shop, path: str) -> list[dict[str, Any]]:
    answer = await _read(shop, path)
    assert answer["is_whole"] is True
    return answer["entries"]


def _said(entry: dict[str, Any]) -> tuple[str, str | None]:
    return entry["step"], entry["by_name"]


def _day(when: str) -> str:
    return datetime.fromisoformat(when).astimezone(UTC).date().isoformat()
