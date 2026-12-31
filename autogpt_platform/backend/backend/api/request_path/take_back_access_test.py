"""Taking a customer's setup back also takes the owner's organizations away, but only if
nothing else needs them: decided by the server in one step, end to end through the real
app and Postgres."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from backend.api.features.orgs import customer_setup_admin
from backend.api.features.orgs import db as orgs_db
from backend.api.request_path.conftest import waiting_on
from backend.api.request_path.customer_setup_test import (
    Shop,
    _team_owner,
    payments_on,
    shop,
)
from backend.data import org_access_take_back
from backend.data.db import prisma

__all__ = ["payments_on", "shop"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.real_org_access,
]


async def test_it_goes_off_when_only_the_setups_organization_had_it(
    shop: Shop,
) -> None:
    buyer, org_id = await _customer(shop)
    # In somebody else's organization they are only a member, which needs nothing of
    # theirs.
    other = await _team_owner(shop, "Theirs")
    [others_org] = await shop.orgs(other)
    await prisma.orgmember.create(
        data={"orgId": others_org["org_id"], "userId": buyer, "status": "ACTIVE"}
    )

    taken = await _take_back(shop, buyer, org_id)

    assert (taken["outcome"], taken["kept_because"]) == ("turned_off", [])
    assert taken["status"]["grant"] is None
    assert [org["enabled"] for org in taken["status"]["owned_organizations"]] == [False]
    [theirs] = await shop.orgs(other)
    assert theirs["access_enabled"] is True
    assert await _recorded(buyer) == ["org_access.grant", "org_access.revoke"]

    # Asked again, there is nothing left to take.
    again = await _take_back(shop, buyer, org_id)
    assert (again["outcome"], again["kept_because"]) == ("was_off", [])
    assert len(await _recorded(buyer)) == 2


async def test_another_organization_of_theirs_keeps_it(shop: Shop) -> None:
    buyer, org_id = await _customer(shop)
    second = await shop.create_org(buyer, "Second")
    assert second.status_code == 200, second.text

    await _is_kept(shop, buyer, org_id, "other_organization")

    # A deleted one doesn't.
    await prisma.organization.update(
        where={"id": second.json()["id"]}, data={"deletedAt": datetime.now(UTC)}
    )
    assert (await _take_back(shop, buyer, org_id))["outcome"] == "turned_off"


@pytest.mark.parametrize("proven", [True, False])
async def test_a_setup_for_their_address_keeps_it(shop: Shop, proven: bool) -> None:
    buyer, org_id = await _customer(shop)
    await prisma.authuser.update(where={"id": buyer}, data={"emailVerified": proven})
    setup = await _another_setup(shop, buyer)

    await _is_kept(shop, buyer, org_id, "setup_waiting")

    waiting = await prisma.orgcustomersetup.find_unique_or_raise(where={"id": setup})
    assert waiting.accessRevoked is False


async def test_a_setup_they_claimed_keeps_it_whatever_its_address(shop: Shop) -> None:
    buyer, org_id = await _customer(shop)
    setup = await _another_setup(shop, buyer)
    elsewhere: Any = {"email": f"old-{uuid.uuid4().hex}@example.com"}

    await prisma.orgcustomersetup.update(
        where={"id": setup}, data={**elsewhere, "claimedByUserId": buyer}
    )
    await _is_kept(shop, buyer, org_id, "setup_waiting")

    # Claimed by somebody else, it is none of theirs.
    await prisma.orgcustomersetup.update(
        where={"id": setup}, data={"claimedByUserId": shop.buyer()}
    )
    assert (await _take_back(shop, buyer, org_id))["outcome"] == "turned_off"


@pytest.mark.parametrize("why", ["it was stopped", "its last day has passed"])
async def test_a_setup_that_gives_nothing_any_more_doesnt_keep_it(
    shop: Shop, why: str
) -> None:
    buyer, org_id = await _customer(shop)
    setup = await _another_setup(shop, buyer)
    await _is_kept(shop, buyer, org_id, "setup_waiting")
    long_ago = datetime.now(UTC) - timedelta(days=400)
    stopped = {"accessRevoked": True}
    ended = {"endsAt": long_ago}
    changed: Any = stopped if why == "it was stopped" else ended

    await prisma.orgcustomersetup.update(where={"id": setup}, data=changed)

    assert (await _take_back(shop, buyer, org_id))["outcome"] == "turned_off"
    # Stopped, as by the plain switch: no sign-in turns it on again.
    left = await prisma.orgcustomersetup.find_unique_or_raise(where={"id": setup})
    assert left.accessRevoked is True


async def test_an_ended_setup_for_an_address_they_havent_proved_is_left_alone(
    shop: Shop,
) -> None:
    """It isn't theirs, so nothing is decided about it."""
    buyer, org_id = await _customer(shop)
    setup = await _another_setup(shop, buyer)
    await prisma.authuser.update(where={"id": buyer}, data={"emailVerified": False})
    long_ago = datetime.now(UTC) - timedelta(days=400)
    await prisma.orgcustomersetup.update(where={"id": setup}, data={"endsAt": long_ago})

    assert (await _take_back(shop, buyer, org_id))["outcome"] == "turned_off"

    left = await prisma.orgcustomersetup.find_unique_or_raise(where={"id": setup})
    assert left.accessRevoked is False


async def test_a_setup_that_becomes_theirs_meanwhile_is_left_alone(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Their address changes between the decision and what follows from it."""
    buyer, org_id = await _customer(shop)
    setup = await _another_setup(shop, buyer)
    address = {"email": f"{buyer}@example.com"}
    elsewhere = {"email": f"other-{uuid.uuid4().hex}@example.com"}
    await prisma.orgcustomersetup.update(where={"id": setup}, data={**elsewhere})
    switch_off = org_access_take_back.switch_off

    async def as_the_address_changes(*args: Any) -> list[str]:
        await prisma.orgcustomersetup.update(where={"id": setup}, data={**address})
        return await switch_off(*args)

    monkeypatch.setattr(org_access_take_back, "switch_off", as_the_address_changes)

    assert (await _take_back(shop, buyer, org_id))["outcome"] == "turned_off"

    left = await prisma.orgcustomersetup.find_unique_or_raise(where={"id": setup})
    assert left.accessRevoked is False


async def test_only_for_an_organization_of_theirs(shop: Shop) -> None:
    buyer, org_id = await _customer(shop)
    other = await _team_owner(shop, "Theirs")
    [others_org] = await shop.orgs(other)
    personal = await prisma.orgmember.find_first_or_raise(
        where={"userId": buyer, "Org": {"is": {"isPersonal": True}}}
    )
    member: Any = {"orgId": others_org["org_id"], "userId": buyer, "status": "ACTIVE"}
    await prisma.orgmember.create(data=member)

    for wrong in (others_org["org_id"], personal.orgId, "none"):
        refused = await _asks(shop, shop.staff, buyer, wrong)
        assert refused.status_code == 404, refused.text
    too_long = await _asks(shop, shop.staff, buyer, "x" * 1000)
    assert too_long.status_code == 422
    assert await _recorded(buyer) == ["org_access.grant"]

    # Nor one they don't actively own any more, or somebody else's that is gone.
    await prisma.orgmember.update_many(
        where={"orgId": org_id, "userId": buyer}, data={"status": "SUSPENDED"}
    )
    assert (await _asks(shop, shop.staff, buyer, org_id)).status_code == 404
    await prisma.orgmember.update_many(
        where={"orgId": org_id, "userId": buyer}, data={"status": "ACTIVE"}
    )
    for owner, theirs in ((other, others_org["org_id"]), (buyer, org_id)):
        deleted = await shop.send(owner, "DELETE", f"/api/orgs/{theirs}", theirs)
        assert deleted.is_success, deleted.text
    gone = await _asks(shop, shop.staff, buyer, others_org["org_id"])
    assert gone.status_code == 404

    # Deleted meanwhile, their own is taken back as well.
    assert (await _take_back(shop, buyer, org_id))["outcome"] == "turned_off"


@pytest.mark.parametrize("when", ["before the setup", "after it"])
async def test_an_admin_who_turned_it_on_by_hand_keeps_it(
    shop: Shop, when: str
) -> None:
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    if when == "before the setup":
        await shop.switch_access(buyer, True)
    org_id = await _set_up(shop, buyer)
    if when == "after it":
        assert await _from_setup(shop, buyer) is True
        await shop.switch_access(buyer, True)
        # Once is enough.
        await shop.switch_access(buyer, True)
        assert await _recorded(buyer) == ["org_access.grant", "org_access.confirm"]
    assert await _from_setup(shop, buyer) is False

    await _is_kept(shop, buyer, org_id, "turned_on_by_admin")

    # The plain switch takes it anyway, as it always did.
    assert (await shop.switch_access(buyer, False))["grant"] is None


async def test_it_says_everything_that_needs_it(shop: Shop) -> None:
    buyer, org_id = await _customer(shop)
    await _another_setup(shop, buyer)
    await shop.switch_access(buyer, True)
    second, _ = await shop.accounts.team_org(await shop.accounts.personal())
    await prisma.orgmember.update_many(
        where={"orgId": second, "isOwner": True}, data={"userId": buyer}
    )

    taken = await _take_back(shop, buyer, org_id)

    assert taken["kept_because"] == [
        "other_organization",
        "setup_waiting",
        "turned_on_by_admin",
    ]


async def test_an_organization_being_started_meanwhile_keeps_it(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whoever comes first, the other sees what it did."""
    buyer, org_id = await _customer(shop)
    write, written, go_on = orgs_db.write_team_org, asyncio.Event(), asyncio.Event()

    async def writes_slowly(*args: Any, **more: Any) -> Any:
        org = await write(*args, **more)
        written.set()
        await asyncio.wait_for(go_on.wait(), 30)
        return org

    monkeypatch.setattr(orgs_db, "write_team_org", writes_slowly)
    tasks = [asyncio.create_task(shop.create_org(buyer, "Second"))]
    try:
        await asyncio.wait_for(written.wait(), 30)
        tasks.append(asyncio.create_task(_asks(shop, shop.staff, buyer, org_id)))
        await waiting_on([f"org-memberships:{buyer}"])
    finally:
        go_on.set()
        answers = await asyncio.gather(*tasks, return_exceptions=True)

    started, asked = answers
    assert isinstance(started, httpx.Response) and isinstance(asked, httpx.Response)
    assert started.status_code == 200, started.text
    assert asked.status_code == 200, asked.text
    taken = asked.json()
    assert (taken["outcome"], taken["kept_because"]) == ("kept", ["other_organization"])


async def test_an_organization_started_just_after_it_finds_the_access_gone(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer, org_id = await _customer(shop)
    switch_off = org_access_take_back.switch_off
    decided, go_on = asyncio.Event(), asyncio.Event()

    async def slowly(*args: Any) -> list[str]:
        decided.set()
        await asyncio.wait_for(go_on.wait(), 30)
        return await switch_off(*args)

    monkeypatch.setattr(org_access_take_back, "switch_off", slowly)
    tasks = [asyncio.create_task(_asks(shop, shop.staff, buyer, org_id))]
    try:
        await asyncio.wait_for(decided.wait(), 30)
        tasks.append(asyncio.create_task(shop.create_org(buyer, "Second")))
        await waiting_on([f"org-memberships:{buyer}"])
    finally:
        go_on.set()
        answers = await asyncio.gather(*tasks, return_exceptions=True)

    asked, started = answers
    assert isinstance(asked, httpx.Response) and isinstance(started, httpx.Response)
    assert asked.json()["outcome"] == "turned_off", asked.text
    assert started.status_code == 403, started.text


async def test_a_setup_saved_just_after_it_gives_the_access_again(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It waits for the decision, which hasn't seen it, and isn't stopped by it."""
    buyer, org_id = await _customer(shop)
    switch_off = org_access_take_back.switch_off
    decided, go_on = asyncio.Event(), asyncio.Event()

    async def slowly(*args: Any) -> list[str]:
        decided.set()
        await asyncio.wait_for(go_on.wait(), 30)
        return await switch_off(*args)

    monkeypatch.setattr(org_access_take_back, "switch_off", slowly)
    tasks = [asyncio.create_task(_asks(shop, shop.staff, buyer, org_id))]
    try:
        await asyncio.wait_for(decided.wait(), 30)
        tasks.append(asyncio.create_task(_saves_another(shop, buyer)))
        await waiting_on([f"org-memberships:{buyer}"])
    finally:
        go_on.set()
        answers = await asyncio.gather(*tasks, return_exceptions=True)

    asked, saved = answers
    assert isinstance(asked, httpx.Response) and isinstance(saved, httpx.Response)
    assert asked.json()["outcome"] == "turned_off", asked.text
    assert saved.status_code == 200, saved.text
    assert await _from_setup(shop, buyer) is True


async def test_a_setup_being_saved_meanwhile_keeps_it(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer, org_id = await _customer(shop)
    give, given, go_on = customer_setup_admin.audit, asyncio.Event(), asyncio.Event()

    async def slowly(*args: Any, **more: Any) -> None:
        await give(*args, **more)
        given.set()
        await asyncio.wait_for(go_on.wait(), 30)

    monkeypatch.setattr(customer_setup_admin, "audit", slowly)
    tasks = [asyncio.create_task(_saves_another(shop, buyer))]
    try:
        await asyncio.wait_for(given.wait(), 30)
        tasks.append(asyncio.create_task(_asks(shop, shop.staff, buyer, org_id)))
        await waiting_on([f"org-memberships:{buyer}"])
    finally:
        go_on.set()
        answers = await asyncio.gather(*tasks, return_exceptions=True)

    saved, asked = answers
    assert isinstance(asked, httpx.Response) and isinstance(saved, httpx.Response)
    assert saved.status_code == 200, saved.text
    assert asked.json()["outcome"] == "kept", asked.text
    assert "setup_waiting" in asked.json()["kept_because"]


async def test_only_staff_take_it_back(shop: Shop) -> None:
    buyer, org_id = await _customer(shop)

    refused = await _asks(shop, buyer, buyer, org_id)
    unknown = await _asks(shop, shop.staff, "nobody", org_id)

    assert (refused.status_code, unknown.status_code) == (403, 404)
    assert await _from_setup(shop, buyer) is True


# --------------------------------------------------------------------- helpers


async def _customer(shop: Shop) -> tuple[str, str]:
    """Somebody a setup gave their only organization and the access, and its id."""
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    return buyer, await _set_up(shop, buyer)


async def _set_up(shop: Shop, buyer: str) -> str:
    await shop.saved(buyer, organization_name=f"Acme {buyer}")
    [org] = await shop.orgs(buyer)
    return org["org_id"]


async def _another_setup(shop: Shop, buyer: str) -> str:
    """One more that waits for their address; its id."""
    waits = await shop.saved_not_applied(
        buyer,
        organization_name=f"Next {buyer}",
        credit_reference=f"INV-{uuid.uuid4().hex[:8]}",
    )
    return waits["id"]


async def _saves_another(shop: Shop, buyer: str) -> httpx.Response:
    return await shop.set_up(
        buyer,
        organization_name=f"Next {buyer}",
        credit_reference=f"INV-{uuid.uuid4().hex[:8]}",
    )


async def _is_kept(shop: Shop, buyer: str, org_id: str, why: str) -> None:
    """Nothing changes, not even for the organization itself."""
    before, recorded = await _status(shop, buyer), await _recorded(buyer)

    taken = await _take_back(shop, buyer, org_id)

    assert (taken["outcome"], taken["kept_because"]) == ("kept", [why])
    assert taken["status"] == before == await _status(shop, buyer)
    assert before["grant"] is not None
    assert all(org["enabled"] for org in before["owned_organizations"])
    assert await _recorded(buyer) == recorded


async def _take_back(shop: Shop, buyer: str, org_id: str) -> dict[str, Any]:
    answer = await _asks(shop, shop.staff, buyer, org_id)
    assert answer.status_code == 200, answer.text
    return answer.json()


async def _asks(shop: Shop, who: str, buyer: str, org_id: str) -> httpx.Response:
    return await shop.send(
        who,
        "POST",
        f"/api/admin/org-access/users/{buyer}/take-back",
        json={"org_id": org_id},
    )


async def _status(shop: Shop, buyer: str) -> dict[str, Any]:
    answer = await shop.send(shop.staff, "GET", f"/api/admin/org-access/users/{buyer}")
    assert answer.status_code == 200, answer.text
    return answer.json()


async def _from_setup(shop: Shop, buyer: str) -> bool:
    return (await _status(shop, buyer))["grant"]["from_setup"]


async def _recorded(buyer: str) -> list[str]:
    rows = await prisma.auditlog.find_many(
        where={"entityType": "OrgAccessGrant", "entityId": buyer},
        order={"createdAt": "asc"},
    )
    return [row.action for row in rows]
