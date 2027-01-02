"""Setting up a customer in one step, through the real app against Postgres
and Redis: the admin's form, the buyer's sign-up, their new organization and
the first invitation, with payments on.

Only the token is stubbed (``conftest.py``); an account named ``staff-…`` signs
in as an admin. Races are forced: the first side goes on only once the other
has reached the same point, or Postgres shows it waiting for a lock.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, patch

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth.dependencies import get_unbanned_jwt_payload
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.orgs import (
    customer_setup,
    customer_setup_admin,
    customer_setup_creation,
)
from backend.api.features.orgs import db as org_db
from backend.api.features.orgs import routes as org_routes
from backend.api.request_path.conftest import USER_HEADER, Accounts
from backend.api.rest_api import app
from backend.data import org_plan, org_plan_admin
from backend.data.account_erasure import database
from backend.data.account_erasure.preflight import load_subject
from backend.data.account_erasure.request import claim_request
from backend.data.db import execute_raw_with_schema, prisma, transaction
from backend.data.org_access import forget_org_access
from backend.data.payment_reference import reference_key
from backend.data.user import forget_refusal
from backend.util.testing import cancel_left_running

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.real_org_access,
]

SETUPS = "/api/admin/org-customer-setups"
WAIT_S = 30


@pytest.fixture(autouse=True)
def payments_on(
    monkeypatch: pytest.MonkeyPatch,
    deployed_settings,
    set_platform_payment,
    real_entitlement,
):
    """Payments on, and organizations only for those an admin gave them."""
    for name in (
        "FORCE_FLAG_SHOW_ORG_SETTINGS",
        "NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS",
        "FORCE_ALL_FLAGS",
    ):
        monkeypatch.delenv(name, raising=False)
    set_platform_payment(True)


class Shop:
    """The admin's and the buyers' side of a test."""

    def __init__(self, api: httpx.AsyncClient, accounts: Accounts) -> None:
        self.api = api
        self.accounts = accounts
        self.staff = f"staff-{uuid.uuid4().hex[:8]}"

    def buyer(self) -> str:
        """Someone with no account yet; their address is ``<id>@example.com``."""
        user_id = f"buyer-{uuid.uuid4().hex[:8]}"
        self.accounts._user_ids.append(user_id)
        return user_id

    async def send(
        self, who: str, method: str, url: str, org_id: str | None = None, **kwargs: Any
    ) -> httpx.Response:
        headers = {USER_HEADER: who, **({"X-Org-Id": org_id} if org_id else {})}
        return await self.api.request(method, url, headers=headers, **kwargs)

    async def set_up(self, buyer: str, **terms: Any) -> httpx.Response:
        body = {
            "email": f"{buyer}@example.com",
            "tier": "BUSINESS",
            "seats": 3,
            "credits": 5000,
            "credit_reference": f"INV-{buyer}",
            **terms,
        }
        return await self.confirmed("POST", SETUPS, body)

    async def confirmed(
        self, method: str, url: str, body: dict[str, Any]
    ) -> httpx.Response:
        """Send a save, and confirm the account that has the address already
        when that is asked."""
        answer = await self.send(self.staff, method, url, json=body)
        choice = answer.json().get("choice") if answer.is_success else None
        if not choice or not choice["account"]:
            return answer
        body = {**body, "confirmed_account_id": choice["account"]["id"]}
        return await self.send(self.staff, method, url, json=body)

    async def saved_not_applied(self, buyer: str, **terms: Any) -> dict[str, Any]:
        """Saved for an account that can take it, whose next sign-in does: what
        an attempt that failed as it was saved leaves."""
        failing = AsyncMock(side_effect=OSError("applied later"))
        with patch.object(customer_setup_admin, "apply_customer_setup", failing):
            return (await self.saved(buyer, **terms))["pending"]

    async def saved(self, buyer: str, **terms: Any) -> dict[str, Any]:
        response = await self.set_up(buyer, **terms)
        assert response.status_code == 200, response.text
        return response.json()

    async def sign_in(self, buyer: str, *, proven: bool = True) -> None:
        """What a sign-up or sign-in does: Better Auth's identity, then the
        frontend's call that sets the account up."""
        await prisma.authuser.upsert(
            where={"id": buyer},
            data={
                "create": {
                    "id": buyer,
                    "name": buyer,
                    "email": f"{buyer}@example.com",
                    "emailVerified": proven,
                },
                "update": {"emailVerified": proven},
            },
        )
        response = await self.send(buyer, "POST", "/api/auth/user")
        assert response.status_code == 200, response.text

    async def create_org(
        self, buyer: str, name: str = "Acme", **more: Any
    ) -> httpx.Response:
        slug = f"setup-{uuid.uuid4().hex[:10]}"
        return await self.send(
            buyer, "POST", "/api/orgs", json={"name": name, "slug": slug, **more}
        )

    async def change(self, setup: dict[str, Any], **terms: Any) -> httpx.Response:
        body = {"tier": "BUSINESS", "seats": 3, **terms}
        return await self.confirmed("PUT", f"{SETUPS}/{setup['id']}", body)

    async def switch_access(self, buyer: str, on: bool) -> dict[str, Any]:
        method, url = "PUT" if on else "DELETE", f"/api/admin/org-access/users/{buyer}"
        body = {"json": {}} if on else {}
        answer = await self.send(self.staff, method, url, **body)
        assert answer.status_code == 200, answer.text
        return answer.json()

    async def orgs(self, buyer: str) -> list[dict[str, Any]]:
        """The buyer's team organizations as the admin page shows them, by
        when they were made."""
        members = await prisma.orgmember.find_many(
            where={"userId": buyer, "Org": {"isPersonal": False, "deletedAt": None}},
            order={"createdAt": "asc"},
        )
        return [
            (
                await self.send(
                    self.staff, "GET", f"/api/admin/org-plans/orgs/{member.orgId}"
                )
            ).json()
            for member in members
        ]

    async def waiting(self, buyer: str) -> dict[str, Any] | None:
        listed = await self.send(self.staff, "GET", SETUPS, params={"page_size": 50})
        assert listed.status_code == 200, listed.text
        email = f"{buyer}@example.com"
        return next((s for s in listed.json()["setups"] if s["email"] == email), None)

    async def can_create(self, buyer: str) -> bool:
        answer = await self.send(buyer, "GET", "/api/orgs/default")
        return answer.json()["can_create_organization"]

    async def clean_up(self) -> None:
        users = self.accounts._user_ids
        # A test may act as several of the staff.
        staff = [self.staff, *(id for id in users if id.startswith("staff-"))]
        await prisma.orgcustomersetup.delete_many(where={"setByUserId": {"in": staff}})
        members = await prisma.orgmember.find_many(where={"userId": {"in": users}})
        self.accounts._org_ids.extend(member.orgId for member in members)
        # The ledger outlives an organization, so it would block its delete.
        await prisma.orgcredittransaction.delete_many(
            where={"orgId": {"in": self.accounts._org_ids}}
        )
        await prisma.auditlog.delete_many(where={"actorUserId": {"in": staff}})


@pytest_asyncio.fixture(loop_scope="session")
async def shop(api: httpx.AsyncClient, accounts: Accounts) -> AsyncIterator[Shop]:
    def payload(request: fastapi.Request) -> dict:
        user_id = request.headers[USER_HEADER]
        role = "admin" if user_id.startswith("staff-") else "authenticated"
        return {"sub": user_id, "role": role, "email": f"{user_id}@example.com"}

    app.dependency_overrides[get_unbanned_jwt_payload] = payload
    app.dependency_overrides[get_jwt_payload] = payload
    made = Shop(api, accounts)
    try:
        yield made
    finally:
        await made.clean_up()


def _plan(org: dict[str, Any]) -> tuple[Any, ...]:
    """What the setup is meant to leave: tier, seats, credits, switched on."""
    plan = org["plan"] or {}
    return plan.get("tier"), plan.get("seats"), org["balance"], org["access_enabled"]


WHOLE = ("BUSINESS", 3, 5000, True)
BARE = (None, None, 0, True)


async def test_a_buyer_set_up_before_signing_up_invites_a_colleague_at_once(
    shop: Shop,
) -> None:
    """The whole flow, with no admin step after the first."""
    buyer = shop.buyer()

    saved = await shop.saved(buyer)
    await shop.sign_in(buyer)
    default = await shop.send(buyer, "GET", "/api/orgs/default")
    created = await shop.create_org(buyer)
    org_id = created.json()["id"]
    invited = await shop.send(
        buyer,
        "POST",
        f"/api/orgs/{org_id}/invitations",
        org_id,
        json={"email": f"colleague-{buyer}@example.com"},
    )
    after = await shop.send(buyer, "GET", "/api/orgs/default")

    assert saved["pending"]["state"] == "no_account"
    assert default.json()["can_create_organization"] is True
    assert default.json()["team_plan_waiting"] is True
    assert created.status_code == 200, created.text
    assert invited.status_code == 200, invited.text
    assert after.json()["covering_org_id"] == org_id
    assert after.json()["team_plan_waiting"] is False
    (org,) = await shop.orgs(buyer)
    assert _plan(org) == WHOLE
    assert (org["members"], org["pending_invitations"]) == (1, 1)
    assert await shop.waiting(buyer) is None


async def test_a_named_organization_is_ready_at_the_first_sign_in(shop: Shop) -> None:
    buyer = shop.buyer()

    await shop.saved(buyer, organization_name="Zażółć Ltd")
    await shop.sign_in(buyer)
    await shop.sign_in(buyer)

    (org,) = await shop.orgs(buyer)
    assert (org["name"], _plan(org)) == ("Zażółć Ltd", WHOLE)
    default = await shop.send(buyer, "GET", "/api/orgs/default")
    assert default.json()["covering_org_id"] == org["org_id"]


async def test_an_existing_account_is_set_up_at_once(shop: Shop) -> None:
    buyer = shop.buyer()
    await shop.sign_in(buyer)

    result = await shop.saved(buyer, organization_name="東京商事")

    assert result["organization_created"] is True
    assert _plan(result["organization"]) == WHOLE
    assert await shop.waiting(buyer) is None


async def test_an_address_is_matched_whatever_its_case(shop: Shop) -> None:
    buyer = shop.buyer()
    shouted = f"  {buyer.upper()}@Example.com "

    saved = await shop.saved(buyer, email=shouted, organization_name="Acme")
    again = await shop.set_up(buyer)
    await shop.sign_in(buyer)

    assert saved["pending"]["email"] == f"{buyer}@example.com"
    assert again.status_code == 409
    assert "already waiting" in again.json()["detail"]
    assert again.json()["code"] == "setup_already_waiting"
    assert len(await shop.orgs(buyer)) == 1


@pytest.mark.parametrize("name", [None, "Acme"])
async def test_an_unproven_address_gets_nothing_until_it_is_proved(
    shop: Shop, name: str | None
) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer, organization_name=name)

    await shop.sign_in(buyer, proven=False)

    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "email_not_verified"
    assert await shop.can_create(buyer) is False
    assert (await shop.create_org(buyer)).status_code == 403
    assert await shop.orgs(buyer) == []

    await shop.sign_in(buyer, proven=True)
    if name is None:
        assert (await shop.create_org(buyer)).status_code == 200
    (org,) = await shop.orgs(buyer)
    assert _plan(org) == WHOLE


async def test_an_unproven_account_with_access_already_takes_no_setup(
    shop: Shop,
) -> None:
    """Creating an organization asks for the proof too, not only signing in."""
    buyer = shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer, proven=False)
    granted = await shop.send(
        shop.staff, "PUT", f"/api/admin/org-access/users/{buyer}", json={}
    )
    assert granted.status_code == 200, granted.text

    assert (await shop.create_org(buyer)).status_code == 200

    (org,) = await shop.orgs(buyer)
    assert _plan(org) == BARE
    # Proving it fills the organization they were left with.
    await shop.sign_in(buyer, proven=True)
    (org,) = await shop.orgs(buyer)
    assert _plan(org) == WHOLE


async def _signed_in_with_anothers_address(shop: Shop, buyer: str) -> str:
    """An account that proved its own address, and whose stored copy of it is
    *buyer*'s."""
    other = shop.buyer()
    await shop.sign_in(other)
    await prisma.user.update(
        where={"id": other}, data={"email": f"{buyer}@example.com"}
    )
    return other


@pytest.mark.parametrize("name", [None, "Acme"])
async def test_a_setup_applies_only_to_the_address_the_account_signs_in_with(
    shop: Shop, name: str | None
) -> None:
    buyer = shop.buyer()
    other = await _signed_in_with_anothers_address(shop, buyer)

    saved = await shop.saved(buyer, organization_name=name)
    await shop.sign_in(other)

    assert saved["pending"]["state"] == "no_account"
    assert await shop.can_create(other) is False
    assert await shop.orgs(other) == []
    assert await shop.waiting(buyer) is not None


async def test_creating_an_organization_asks_for_the_same_address_too(
    shop: Shop,
) -> None:
    buyer = shop.buyer()
    other = await _signed_in_with_anothers_address(shop, buyer)
    await shop.send(shop.staff, "PUT", f"/api/admin/org-access/users/{other}", json={})
    await prisma.orgcustomersetup.create(
        data={
            "email": f"{buyer}@example.com",
            "planTier": "BUSINESS",
            "seats": 3,
            "setByUserId": shop.staff,
        }
    )

    assert (await shop.create_org(other)).status_code == 200

    assert [_plan(org) for org in await shop.orgs(other)] == [BARE]
    assert await shop.waiting(buyer) is not None


async def _together(*sides: Coroutine[Any, Any, Any]) -> list[Any]:
    """Both sides of a race at once. One that fails stops the other, so neither
    runs on into the next test."""
    tasks = [asyncio.create_task(side) for side in sides]
    try:
        return await asyncio.gather(*tasks)
    finally:
        await cancel_left_running(*tasks)


async def _one_then_other(
    first: Coroutine[Any, Any, Any],
    reached: asyncio.Event,
    second: Callable[[], Coroutine[Any, Any, Any]],
    others: list[asyncio.Task[Any]],
) -> list[Any]:
    """Start *first*, and *second* once *first* has *reached* its point; the
    task of the second is put in *others*, for the first to watch."""
    tasks = [asyncio.create_task(first)]
    try:
        await asyncio.wait_for(reached.wait(), WAIT_S)
        others.append(asyncio.create_task(second()))
        tasks.append(others[0])
        return await asyncio.gather(*tasks)
    finally:
        await cancel_left_running(*tasks)


async def _until(tx: Any, reached: Callable[[], bool]) -> str | None:
    """Wait for the other side of a race to reach its point, or to be held back
    on the way there by a lock *tx* holds; which lock, if so (:func:`_lock`). A
    race that gets to neither fails its test."""
    (holder,) = await tx.query_raw("SELECT pg_backend_pid() AS pid")
    async with asyncio.timeout(WAIT_S):
        while not reached():
            waiting = await prisma.query_raw(
                "SELECT locktype, "
                "((classid::bigint << 32) | objid::bigint)::text AS key "
                "FROM pg_locks WHERE NOT granted "
                "AND $1::int = ANY(pg_blocking_pids(pid))",
                holder["pid"],
            )
            if waiting:
                kind, key = waiting[0]["locktype"], waiting[0]["key"]
                return f"advisory {key}" if kind == "advisory" else kind
            await asyncio.sleep(0.05)
    return None


async def _lock(name: str) -> str:
    """How :func:`_until` calls the advisory lock of this name."""
    (row,) = await prisma.query_raw("SELECT hashtextextended($1, 0)::text AS key", name)
    return f"advisory {row['key']}"


async def _account_lock(user_id: str) -> str:
    """``lock_account_orgs``."""
    return await _lock(f"org-memberships:{user_id}")


async def _plan_lock(org_id: str) -> str:
    """``lock_org_plan``."""
    return await _lock(f"org-plan:{org_id}")


def _race_for_the_setup(monkeypatch: pytest.MonkeyPatch, sign_ins: int) -> list[str]:
    """Two takers of one account race for its setup: the first, holding it,
    goes on only once the second has found it too, or a lock keeps it from
    looking. The locks that did are returned, for a test to say it was the
    account's: rows both would write part them as well, but only later. All
    *sign_ins* first look outside their transactions, together."""
    looked = asyncio.Barrier(max(sign_ins, 1))
    found: list[str] = []
    held_by: list[str] = []
    look, lock = customer_setup.setup_to_take, customer_setup.lock_setup

    async def look_together(user_id: str) -> Any:
        setup = await look(user_id)
        await asyncio.wait_for(looked.wait(), WAIT_S)
        return setup

    async def find_together(tx: Any, user_id: str) -> Any:
        setup = await lock(tx, user_id)
        found.append(user_id)
        if held := await _until(tx, lambda: len(found) > 1):
            held_by.append(held)
        return setup

    monkeypatch.setattr(customer_setup, "setup_to_take", look_together)
    for module in (customer_setup_creation, customer_setup):
        monkeypatch.setattr(module, "lock_setup", find_together)
    return held_by


async def test_a_change_waits_for_the_setup_being_applied(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An admin's change can't be accepted while the old terms are applied."""
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    held = asyncio.Event()
    changes: list[asyncio.Task[httpx.Response]] = []
    lock = customer_setup_creation.lock_setup

    async def hold(tx: Any, user_id: str) -> Any:
        found = await lock(tx, user_id)
        if not held.is_set():
            held.set()
            await _until(tx, lambda: bool(changes) and changes[0].done())
        return found

    monkeypatch.setattr(customer_setup_creation, "lock_setup", hold)
    created, changed = await _one_then_other(
        shop.create_org(buyer),
        held,
        lambda: shop.change(setup, tier="MAX", seats=8),
        changes,
    )

    assert (created.status_code, changed.status_code) == (200, 404)
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def test_two_tabs_creating_organizations_apply_it_once(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer)
    held_by = _race_for_the_setup(monkeypatch, sign_ins=0)

    tabs = await _together(
        shop.create_org(buyer, "First"), shop.create_org(buyer, "Second")
    )

    assert held_by == [await _account_lock(buyer)]
    assert [tab.status_code for tab in tabs] == [200, 200]
    plans = [_plan(org) for org in await shop.orgs(buyer)]
    assert sorted(plans, key=str) == sorted([WHOLE, BARE], key=str)


async def test_two_sign_ins_at_once_make_one_named_organization(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    # The account exists, so the two only race for the setup.
    await shop.sign_in(buyer, proven=False)
    await shop.saved(buyer, organization_name="Acme")
    held_by = _race_for_the_setup(monkeypatch, sign_ins=2)

    await _together(shop.sign_in(buyer), shop.sign_in(buyer))

    assert held_by == [await _account_lock(buyer)]
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


@pytest.mark.parametrize("name", [None, "Acme"])
async def test_creating_one_while_signing_in_applies_it_once(
    shop: Shop, monkeypatch: pytest.MonkeyPatch, name: str | None
) -> None:
    """One tab creates an organization as another signs in, which would create
    the named one: only the locks part the two."""
    buyer = await _team_owner(shop)
    await shop.sign_in(buyer, proven=False)
    await shop.saved(buyer, organization_name=name)
    await prisma.authuser.update(where={"id": buyer}, data={"emailVerified": True})
    held_by = _race_for_the_setup(monkeypatch, sign_ins=1)

    created, _ = await _together(
        shop.create_org(buyer, "Their own"), shop.sign_in(buyer)
    )

    assert held_by == [await _account_lock(buyer)]
    assert created.status_code == 200, created.text
    plans = {org["name"]: _plan(org) for org in await shop.orgs(buyer)}
    if name is None:
        assert plans == {"Their own": WHOLE}
    else:
        assert plans == {"Their own": BARE, "Acme": WHOLE}


async def _stuck_buyer_with_a_setup(shop: Shop) -> tuple[str, str]:
    """A buyer whose organization has no plan, and a setup for it that their
    next sign-in applies; with the organization's id."""
    buyer = await _team_owner(shop, "Acme")
    (org,) = await shop.orgs(buyer)
    await shop.saved_not_applied(buyer)
    return buyer, org["org_id"]


async def _set_plan_by_hand(shop: Shop, org_id: str) -> None:
    answer = await shop.send(
        shop.staff,
        "PUT",
        f"/api/admin/org-plans/orgs/{org_id}",
        json={"tier": "PRO", "seats": 9},
    )
    assert answer.status_code == 200, answer.text


async def test_a_plan_being_set_by_hand_is_not_overwritten(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The admin's plan is written, not yet committed, as the buyer signs in."""
    buyer, org_id = await _stuck_buyer_with_a_setup(shop)
    write, written = org_plan_admin.write_org_plan, asyncio.Event()
    signing_in: list[asyncio.Task[None]] = []
    held_by: list[str | None] = []

    async def write_then_hold(tx: Any, *args: Any) -> None:
        await write(tx, *args)
        written.set()
        held_by.append(
            await _until(tx, lambda: bool(signing_in) and signing_in[0].done())
        )

    monkeypatch.setattr(org_plan_admin, "write_org_plan", write_then_hold)
    await _one_then_other(
        _set_plan_by_hand(shop, org_id),
        written,
        lambda: shop.sign_in(buyer),
        signing_in,
    )

    assert [_plan(org) for org in await shop.orgs(buyer)] == [("PRO", 9, 0, True)]
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "organization_unavailable"
    assert held_by == [await _plan_lock(org_id)]


async def test_a_plan_set_by_hand_waits_for_the_setup_being_applied(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setup found the organization without a plan and is about to write
    its own: the admin's comes after it, and stands."""
    buyer, org_id = await _stuck_buyer_with_a_setup(shop)
    claim, chosen = customer_setup.claim_setup, asyncio.Event()
    setting: list[asyncio.Task[None]] = []
    held_by: list[str | None] = []

    async def hold_then_claim(tx: Any, *args: Any) -> bool:
        chosen.set()
        held_by.append(await _until(tx, lambda: bool(setting) and setting[0].done()))
        return await claim(tx, *args)

    monkeypatch.setattr(customer_setup, "claim_setup", hold_then_claim)
    await _one_then_other(
        shop.sign_in(buyer),
        chosen,
        lambda: _set_plan_by_hand(shop, org_id),
        setting,
    )

    assert [_plan(org) for org in await shop.orgs(buyer)] == [("PRO", 9, 5000, True)]
    assert await shop.waiting(buyer) is None
    assert held_by == [await _plan_lock(org_id)]


async def test_a_failure_leaves_the_setup_whole_and_never_fails_the_sign_in(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer, organization_name="Acme")

    async def fails(*_: Any, **__: Any) -> None:
        raise RuntimeError("the credits couldn't be added")

    with monkeypatch.context() as broken:
        broken.setattr("backend.data.org_customer_setup.add_org_credits", fails)
        await shop.sign_in(buyer)

    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "next_sign_in"
    assert await shop.orgs(buyer) == []
    assert await shop.can_create(buyer) is False
    await shop.sign_in(buyer)
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def test_a_failed_creation_keeps_the_setup_for_the_next(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer)

    async def fails(*_: Any, **__: Any) -> None:
        raise ValueError("the credits couldn't be added")

    with monkeypatch.context() as broken:
        broken.setattr("backend.data.org_customer_setup.add_org_credits", fails)
        refused = await shop.create_org(buyer)

    assert refused.status_code == 400
    assert await shop.orgs(buyer) == []
    assert (await shop.create_org(buyer)).status_code == 200
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def test_converting_a_personal_organization_starts_the_plan_too(
    shop: Shop,
) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer)
    personal = await prisma.organization.find_first_or_raise(
        where={"bootstrapUserId": buyer, "isPersonal": True}
    )

    await org_db.convert_personal_org(personal.id, buyer)

    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def _link_google(user_id: str) -> None:
    await prisma.authaccount.create(
        data={
            "id": str(uuid.uuid4()),
            "accountId": f"google-{user_id}",
            "providerId": "google",
            "userId": user_id,
        }
    )


@pytest.mark.parametrize("name", [None, "Acme"])
async def test_a_linked_google_account_is_no_proof_of_the_sign_in_address(
    shop: Shop, name: str | None
) -> None:
    """Only the sign-in's own verified mark is, which a Google sign-up sets."""
    buyer = shop.buyer()
    await shop.saved(buyer, organization_name=name)
    await shop.sign_in(buyer, proven=False)
    await _link_google(buyer)

    await shop.sign_in(buyer, proven=False)

    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "email_not_verified"
    assert await shop.can_create(buyer) is False
    assert await shop.orgs(buyer) == []

    google = shop.buyer()
    await shop.saved(google, organization_name="Acme")
    await prisma.authuser.create(
        data={
            "id": google,
            "name": google,
            "email": f"{google}@example.com",
            "emailVerified": True,
        }
    )
    await _link_google(google)
    await shop.sign_in(google)
    assert [_plan(org) for org in await shop.orgs(google)] == [WHOLE]


async def test_a_name_taken_since_waits_for_an_admin(shop: Shop) -> None:
    """Their organization of that name got a plan by hand after the save."""
    buyer = await _team_owner(shop)
    await shop.sign_in(buyer, proven=False)
    setup = (await shop.saved(buyer, organization_name="Acme"))["pending"]
    assert (await shop.create_org(buyer, "ACME")).status_code == 200
    (org,) = await shop.orgs(buyer)
    await shop.send(
        shop.staff,
        "PUT",
        f"/api/admin/org-plans/orgs/{org['org_id']}",
        json={"tier": "PRO", "seats": 2},
    )

    await shop.sign_in(buyer)

    assert [_plan(org) for org in await shop.orgs(buyer)] == [("PRO", 2, 0, True)]
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "name_taken"
    renamed = await shop.change(
        setup, **{"tier": "BUSINESS", "seats": 3, "organization_name": "Acme Labs"}
    )
    assert renamed.json()["organization_created"] is True


@pytest.mark.parametrize("planned", [True, False])
async def test_a_setup_waiting_for_their_organization_can_be_edited(
    shop: Shop, planned: bool
) -> None:
    """Whatever else they came to own since: it waits for one they create."""
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    handed_over = await _handed_over_to(shop, buyer, "Globex")
    if planned:
        await shop.send(
            shop.staff,
            "PUT",
            f"/api/admin/org-plans/orgs/{handed_over}",
            json={"tier": "PRO", "seats": 2},
        )

    changed = await shop.confirmed(
        "PUT", f"{SETUPS}/{setup['id']}", {"tier": "MAX", "seats": 8}
    )

    assert changed.status_code == 200, changed.text
    assert (changed.json()["pending"]["seats"], changed.json()["pending"]["state"]) == (
        8,
        "organization",
    )


async def test_the_buyer_is_told_the_name_the_plan_waits_for(shop: Shop) -> None:
    """Named after they claimed it, and not applied yet: their next step has
    to use that name, or the plan stays behind."""
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    unnamed = (await shop.send(buyer, "GET", "/api/orgs/default")).json()
    await prisma.orgcustomersetup.update(
        where={"id": setup["id"]}, data={"organizationName": "Acme"}
    )

    named = (await shop.send(buyer, "GET", "/api/orgs/default")).json()

    assert unnamed["team_plan_waiting"] is named["team_plan_waiting"] is True
    assert unnamed["team_plan_organization_name"] is None
    assert named["team_plan_organization_name"] == "Acme"
    await shop.create_org(buyer, named["team_plan_organization_name"])
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def test_a_setup_of_a_tier_this_server_does_not_know_waits(
    shop: Shop, caplog: pytest.LogCaptureFixture
) -> None:
    buyer, newer = shop.buyer(), shop.buyer()
    await shop.saved(buyer)
    setup = (await shop.saved(newer))["pending"]
    await prisma.orgcustomersetup.update(
        where={"id": setup["id"]}, data={"planTier": "PLATINUM"}
    )

    # Nor does it stop the buyer, whom a server that knows it sets up later.
    caplog.clear()
    await shop.sign_in(newer)
    await prisma.orgaccessgrant.create(
        data={"userId": newer, "grantedByUserId": shop.staff}
    )
    forget_org_access(newer)
    assert (await shop.create_org(newer)).status_code == 200
    assert [_plan(org) for org in await shop.orgs(newer)] == [BARE]
    logged = [r.getMessage() for r in caplog.records if setup["id"] in r.getMessage()]
    assert logged and not any("@" in line for line in logged)

    known, unknown = await shop.waiting(buyer), await shop.waiting(newer)

    assert known and known["tier"] == "BUSINESS"
    assert unknown and (unknown["tier"], unknown["state"]) == (None, "tier_unknown")
    await prisma.orgcustomersetup.update(
        where={"id": setup["id"]}, data={"planTier": "BUSINESS"}
    )
    await shop.sign_in(newer)
    assert [_plan(org) for org in await shop.orgs(newer)] == [WHOLE]


async def test_changing_a_setup_asks_for_the_same_choice(shop: Shop) -> None:
    buyer = await _team_owner(shop, "Acme")
    setup = await shop.saved_not_applied(buyer)

    asked = await shop.change(setup, organization_name="Acme Inc")

    assert asked.json()["choice"]["named"] == "Acme Inc"
    assert [o["name"] for o in asked.json()["choice"]["without_plan"]] == ["Acme"]
    assert await shop.waiting(buyer) == setup


async def _two_stuck_organizations(shop: Shop) -> tuple[str, str, str]:
    """A buyer who created two that have no plan; with both ids."""
    buyer = await _team_owner(shop, "Acme", "Beta")
    acme, beta = await shop.orgs(buyer)
    return buyer, acme["org_id"], beta["org_id"]


async def _plans_by_id(shop: Shop, buyer: str) -> dict[str, tuple[Any, ...]]:
    return {org["org_id"]: _plan(org) for org in await shop.orgs(buyer)}


async def test_a_setup_goes_on_the_very_organization_the_admin_chose(
    shop: Shop,
) -> None:
    """Whatever the two are called by the time it is applied."""
    buyer, acme, beta = await _two_stuck_organizations(shop)
    saved = await shop.saved_not_applied(buyer, organization_id=beta)
    assert (saved["organization_id"], saved["organization_name"]) == (beta, "Beta")
    await prisma.organization.update(where={"id": beta}, data={"name": "Gamma"})
    await prisma.organization.update(where={"id": acme}, data={"name": "Beta"})

    await shop.sign_in(buyer)

    assert await _plans_by_id(shop, buyer) == {acme: BARE, beta: WHOLE}


@pytest.mark.parametrize("why", ["has a plan", "handed over", "deleted"])
async def test_a_setup_whose_organization_is_gone_never_goes_on_another(
    shop: Shop, why: str
) -> None:
    buyer, acme, beta = await _two_stuck_organizations(shop)
    setup = await shop.saved_not_applied(buyer, organization_id=acme)
    if why == "has a plan":
        await _set_plan_by_hand(shop, acme)
    elif why == "handed over":
        await prisma.orgmember.update_many(
            where={"orgId": acme, "userId": buyer}, data={"isOwner": False}
        )
    else:
        await prisma.organization.update(
            where={"id": acme}, data={"deletedAt": datetime.now(timezone.utc)}
        )
    before = await _plans_by_id(shop, buyer)

    await shop.sign_in(buyer)
    created = await shop.create_org(buyer, "Acme")

    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "organization_unavailable"
    after = await _plans_by_id(shop, buyer)
    assert after.pop(created.json()["id"]) == BARE
    assert after == before
    # More seats don't move it; choosing again does.
    seats = await shop.change(setup, seats=5, organization_id=acme)
    assert seats.json()["pending"]["state"] == "organization_unavailable"
    again = await shop.change(setup, organization_id=beta)
    assert again.json()["organization"]["org_id"] == beta


async def test_a_new_organization_never_becomes_one_they_have(shop: Shop) -> None:
    """The admin chose a new one, and they created one of that name since."""
    buyer = await _team_owner(shop, "Acme")
    await shop.sign_in(buyer, proven=False)
    await shop.saved(buyer, organization_name="Acme Inc", create_another=True)
    assert (await shop.create_org(buyer, "Acme Inc")).status_code == 200

    await shop.sign_in(buyer)

    assert [_plan(org) for org in await shop.orgs(buyer)] == [BARE, BARE]
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "name_taken"


async def test_only_an_organization_they_can_have_is_chosen(shop: Shop) -> None:
    buyer = await _team_owner(shop, "Acme")
    stranger = await _team_owner(shop, "Globex")
    (theirs,), (other,) = await shop.orgs(buyer), await shop.orgs(stranger)

    anothers = await shop.set_up(buyer, organization_id=other["org_id"])
    no_account = await shop.set_up(shop.buyer(), organization_id=other["org_id"])
    both = await shop.set_up(
        buyer, organization_id=theirs["org_id"], organization_name="Acme"
    )

    assert [r.status_code for r in (anothers, no_account, both)] == [409, 409, 422]
    assert await _plans_by_id(shop, stranger) == {other["org_id"]: BARE}


@pytest.mark.parametrize("claimed", [True, False])
async def test_taking_access_back_stops_the_setup_until_it_is_saved_again(
    shop: Shop, claimed: bool
) -> None:
    buyer = shop.buyer()
    if claimed:
        setup = (await shop.saved(buyer))["pending"]
        await shop.sign_in(buyer)
    else:
        await shop.sign_in(buyer)
        setup = await shop.saved_not_applied(buyer)
    await shop.switch_access(buyer, on=False)

    await shop.sign_in(buyer)

    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "access_revoked"
    assert await shop.can_create(buyer) is False
    # Access given by hand is only that.
    await shop.switch_access(buyer, on=True)
    assert (await shop.create_org(buyer, "Bare")).status_code == 200
    await shop.sign_in(buyer)
    assert [_plan(org) for org in await shop.orgs(buyer)] == [BARE]
    await shop.switch_access(buyer, on=False)

    saved = await shop.change(setup, organization_name="Acme", create_another=True)

    assert saved.json()["organization_created"] is True
    assert await shop.can_create(buyer) is True
    assert _plan((await shop.orgs(buyer))[1])[:2] == ("BUSINESS", 3)


async def test_saving_a_stopped_setup_again_gives_the_access_back(shop: Shop) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    await shop.switch_access(buyer, on=False)

    saved = (await shop.change(setup)).json()["pending"]

    assert (saved["state"], saved["gave_access"]) == ("organization", True)
    assert await shop.can_create(buyer) is True
    await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")
    assert await shop.can_create(buyer) is False


async def test_a_setup_canceled_as_they_create_leaves_no_bare_organization(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Canceled after the request was let in and before it writes anything."""
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    ask = org_routes.require_org_creation

    async def ask_then_cancel(user_id: str) -> bool:
        needs_grant = await ask(user_id)
        await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")
        return needs_grant

    monkeypatch.setattr(org_routes, "require_org_creation", ask_then_cancel)
    refused = await shop.create_org(buyer)

    assert refused.status_code == 403
    assert "not enabled for this account" in refused.json()["detail"]
    assert await shop.orgs(buyer) == []


@pytest.mark.parametrize("why", ["ended", "renamed", "canceled"])
async def test_the_guided_flow_creates_nothing_without_the_plan(
    shop: Shop, why: str
) -> None:
    buyer = await _team_owner(shop)
    setup = (await shop.saved(buyer))["pending"]
    if why == "ended":
        await _setup_past_its_last_day(shop, buyer)
    elif why == "renamed":
        await prisma.orgcustomersetup.update(
            where={"id": setup["id"]}, data={"organizationName": "Other"}
        )
    else:
        await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")

    refused = await shop.create_org(buyer, for_team_plan=True)

    assert refused.status_code == 409
    assert "Reload the page" in refused.json()["detail"]
    assert refused.json()["code"] == "team_plan_not_ready"
    assert await shop.orgs(buyer) == []
    assert (await shop.create_org(buyer)).status_code == 200


async def test_the_guided_flow_starts_the_plan(shop: Shop) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer)

    assert (await shop.create_org(buyer, for_team_plan=True)).status_code == 200

    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


_LAST_DAY = (datetime.now(timezone.utc) + timedelta(days=90)).replace(microsecond=0)


@pytest.mark.parametrize("guided", [True, False])
@pytest.mark.parametrize(
    "term, changed",
    [
        ("tier", "ENTERPRISE"),
        ("seats", 4),
        ("credits", 4999),
        ("ends_at", (_LAST_DAY + timedelta(days=1)).isoformat()),
        ("ends_at", None),
    ],
)
async def test_a_plan_starts_only_on_the_terms_that_were_shown(
    shop: Shop, term: str, changed: Any, guided: bool
) -> None:
    buyer, terms = shop.buyer(), {
        "credits": 5000,
        "credit_reference": f"INV-{uuid.uuid4().hex}",
        "ends_at": _LAST_DAY.isoformat(),
    }
    setup = (await shop.saved(buyer, **terms))["pending"]
    await shop.sign_in(buyer)
    asked = {
        "for_team_plan": guided,
        "team_plan_version": await _version_shown(shop, buyer),
    }
    answer = await shop.change(setup, **{**terms, term: changed})
    assert answer.status_code == 200, answer.text

    refused = await shop.create_org(buyer, **asked)

    assert (refused.status_code, refused.json()["code"]) == (409, "team_plan_changed")
    assert "Reload the page" in refused.json()["detail"]
    assert await shop.orgs(buyer) == []
    # Nothing is used up: they see the new ones, and it starts on those.
    asked["team_plan_version"] = await _version_shown(shop, buyer)
    assert (await shop.create_org(buyer, **asked)).status_code == 200
    assert len(await shop.orgs(buyer)) == 1


async def test_what_is_no_term_keeps_the_version(shop: Shop) -> None:
    """Staff's own note, the text about the company, and a save that changes nothing."""
    buyer = shop.buyer()
    terms = {"credits": 5000, "credit_reference": f"INV-{buyer}"}
    setup = (await shop.saved(buyer, **terms))["pending"]
    await shop.sign_in(buyer)
    shown = await _version_shown(shop, buyer)

    for more in ({}, {"note": "Paid by card."}, {"about": "Makes anvils."}):
        answer = await shop.change(setup, **terms, **more)
        assert answer.status_code == 200, answer.text
        assert await _version_shown(shop, buyer) == shown

    started = await shop.create_org(buyer, for_team_plan=True, team_plan_version=shown)
    assert started.status_code == 200, started.text


async def test_with_no_plan_waiting_a_version_stops_nothing(shop: Shop) -> None:
    """Outside the guided flow: they create an organization, and none waits."""
    buyer = await _team_owner(shop)

    created = await shop.create_org(buyer, team_plan_version="gone")

    assert created.status_code == 200, created.text


@pytest.mark.parametrize("why", ["another name", "one they own", "ended"])
async def test_a_version_stops_no_organization_the_plan_is_not_for(
    shop: Shop, why: str
) -> None:
    """Its terms aren't about this one, whatever they were when it was opened."""
    buyer = await _team_owner(shop)
    before = 0
    if why == "one they own":
        acme = (await shop.create_org(buyer)).json()["id"]
        await shop.saved_not_applied(buyer, organization_id=acme)
        before = 1
    else:
        setup = (await shop.saved(buyer))["pending"]
        if why == "ended":
            await _setup_past_its_last_day(shop, buyer)
        else:
            await prisma.orgcustomersetup.update(
                where={"id": setup["id"]}, data={"organizationName": "Other"}
            )

    created = await shop.create_org(buyer, "Beta", team_plan_version="old")

    assert created.status_code == 200, created.text
    orgs = await shop.orgs(buyer)
    assert len(orgs) == before + 1
    assert _plan(orgs[-1]) != WHOLE


async def test_a_change_saved_while_it_starts_is_seen(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Staff hold the setup as the person confirms, who then waits and finds the new
    terms."""
    buyer = shop.buyer()
    terms = {"credits": 5000, "credit_reference": f"INV-{buyer}"}
    setup = (await shop.saved(buyer, **terms))["pending"]
    await shop.sign_in(buyer)
    shown = await _version_shown(shop, buyer)
    held, others = asyncio.Event(), list[asyncio.Task[Any]]()
    hold = customer_setup_admin.hold_setup
    waited_for: list[str | None] = []

    async def hold_until_they_wait(tx: Any, setup_id: str) -> Any:
        found = await hold(tx, setup_id)
        held.set()
        waited_for.append(await _until(tx, lambda: bool(others and others[0].done())))
        return found

    monkeypatch.setattr(customer_setup_admin, "hold_setup", hold_until_they_wait)

    saved, refused = await _one_then_other(
        shop.change(setup, **{**terms, "seats": 9}),
        held,
        lambda: shop.create_org(buyer, for_team_plan=True, team_plan_version=shown),
        others,
    )

    assert saved.status_code == 200, saved.text
    assert waited_for == [await _account_lock(buyer)]
    assert (refused.status_code, refused.json()["code"]) == (409, "team_plan_changed")
    assert await shop.orgs(buyer) == []


async def _version_shown(shop: Shop, buyer: str) -> str:
    told = await shop.send(buyer, "GET", "/api/orgs/default")
    assert told.status_code == 200, told.text
    return told.json()["team_plan_terms"]["version"]


async def test_a_claimed_setup_stays_theirs_without_the_proof(shop: Shop) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer)
    await prisma.authuser.update(where={"id": buyer}, data={"emailVerified": False})

    assert (await shop.create_org(buyer)).status_code == 200

    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def test_someone_their_own_plan_lets_in_is_not_sent_to_create_one(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer)
    monkeypatch.setattr(org_routes, "is_user_paywalled", AsyncMock(return_value=False))

    default = (await shop.send(buyer, "GET", "/api/orgs/default")).json()

    assert default["can_create_organization"] is True
    assert default["team_plan_waiting"] is False
    assert default["team_plan_ready"] is True


async def test_access_a_creation_gave_counts_at_once(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setup is taken by creating an organization, not by a sign-in, so
    the refusal cached before it has to go then."""
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    assert await shop.can_create(buyer) is False
    await prisma.orgcustomersetup.create(
        data={
            "email": f"{buyer}@example.com",
            "planTier": "BUSINESS",
            "seats": 3,
            "setByUserId": shop.staff,
        }
    )
    with monkeypatch.context() as rollout:
        rollout.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
        assert (await shop.create_org(buyer)).status_code == 200

    assert await shop.can_create(buyer) is True


async def test_a_sign_in_says_when_the_credits_were_there_already(shop: Shop) -> None:
    buyer = await _team_owner(shop, "Acme")
    (org,) = await shop.orgs(buyer)
    reference = f"INV-{buyer}"
    await shop.saved_not_applied(buyer)
    # By hand is refused while the setup waits; an older server didn't ask.
    async with transaction() as tx:
        await org_plan_admin.add_org_credits(
            tx, org["org_id"], shop.staff, 5000, reference, None
        )

    applied = await customer_setup.apply_customer_setup(buyer)

    assert applied and (applied.created, applied.credits_skipped) == (False, True)


class Door:
    """The three ways a waiting setup can be taken: they sign in, an admin
    saves it, or they create one more organization."""

    async def sign_in(self, shop: Shop, buyer: str, setup: dict[str, Any]) -> None:
        await shop.sign_in(buyer)

    async def save(self, shop: Shop, buyer: str, setup: dict[str, Any]) -> None:
        place = {
            key: setup[key]
            for key in ("organization_id", "organization_name")
            if setup[key] and not (setup["organization_id"] and key.endswith("name"))
        }
        await shop.change(setup, **place)

    async def create(self, shop: Shop, buyer: str, setup: dict[str, Any]) -> None:
        name = setup["organization_name"] or "One more"
        assert (await shop.create_org(buyer, name)).status_code == 200


@pytest.mark.parametrize("door", ["sign_in", "save", "create"])
@pytest.mark.parametrize(
    "why", ["choice_needed", "name_taken", "organization_unavailable"]
)
async def test_a_setup_that_waits_for_an_admin_waits_at_every_door(
    shop: Shop, why: str, door: str
) -> None:
    buyer = await _team_owner(shop)
    if why == "organization_unavailable":
        assert (await shop.create_org(buyer, "Acme")).status_code == 200
    named = {"organization_name": "Acme"} if why != "choice_needed" else {}
    setup = await shop.saved_not_applied(buyer, **named)
    if why == "organization_unavailable":
        await _set_plan_by_hand(shop, setup["organization_id"])
    else:
        # Theirs since. Not taken as they create them: they show no proof yet.
        await shop.sign_in(buyer, proven=False)
        names = ("Acme", "Beta") if why == "choice_needed" else ("ACME",)
        for name in names:
            assert (await shop.create_org(buyer, name)).status_code == 200
    await prisma.authuser.update(where={"id": buyer}, data={"emailVerified": True})
    before = await _plans_by_id(shop, buyer)

    await getattr(Door(), door)(shop, buyer, setup)

    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == why
    after = await _plans_by_id(shop, buyer)
    assert {org_id: after.pop(org_id) for org_id in before} == before
    assert list(after.values()) == ([BARE] if door == "create" else [])
    default = (await shop.send(buyer, "GET", "/api/orgs/default")).json()
    assert default["team_plan_waiting"] is default["team_plan_ready"] is False


@pytest.mark.parametrize(
    "why", ["choice_needed", "name_taken", "organization_unavailable", None]
)
async def test_they_are_asked_to_create_one_only_when_the_plan_would_start_there(
    shop: Shop, why: str | None
) -> None:
    """Claimed already, so the page would ask them if that were all it took."""
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    where = {"id": setup["id"]}
    await prisma.orgcustomersetup.update(
        where=where, data={"organizationName": "Elsewhere"}
    )
    for name in ("Acme", "Beta"):
        assert (await shop.create_org(buyer, name)).status_code == 200
    place = {
        "choice_needed": {"organizationName": None},
        "name_taken": {"organizationName": "acme"},
        "organization_unavailable": {"organizationName": None, "organizationId": "x"},
        None: {"organizationName": "Elsewhere"},
    }[why]
    await prisma.orgcustomersetup.update(where=where, data=place)

    default = (await shop.send(buyer, "GET", "/api/orgs/default")).json()

    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == (why or "next_sign_in")
    assert default["can_create_organization"] is True
    assert default["team_plan_waiting"] is (why is None)
    assert default["team_plan_ready"] is (why is None)


@pytest.mark.parametrize("door", ["sign_in", "save", "create"])
async def test_the_only_organization_they_could_mean_gets_it_at_every_door(
    shop: Shop, door: str
) -> None:
    """One more organization doesn't use it up either: it is still for the
    first, which gets it at the next sign-in."""
    buyer = await _team_owner(shop)
    await shop.sign_in(buyer, proven=False)
    setup = (await shop.saved(buyer))["pending"]
    first = (await shop.create_org(buyer, "Acme")).json()["id"]
    await prisma.authuser.update(where={"id": buyer}, data={"emailVerified": True})

    await getattr(Door(), door)(shop, buyer, setup)

    plans = await _plans_by_id(shop, buyer)
    if door == "create":
        assert list(plans.values()) == [BARE, BARE]
    else:
        assert plans == {first: (*WHOLE[:2], 5000 if door == "sign_in" else 0, True)}


@pytest.mark.parametrize("erased_first", [True, False])
async def test_no_setup_outlives_the_erasure_it_was_saved_during(
    shop: Shop, monkeypatch: pytest.MonkeyPatch, erased_first: bool
) -> None:
    buyer = str(uuid.uuid4())
    shop.accounts._user_ids.append(buyer)
    await _signed_up_without_a_sign_in(buyer, proven=True)
    await prisma.accountdeletionrequest.create(
        data={
            "userId": buyer,
            "source": "SETTINGS",
            "eraseAfter": datetime.now(timezone.utc) - timedelta(minutes=1),
        }
    )
    subject = await load_subject(buyer)
    reached, others = asyncio.Event(), list[asyncio.Task[Any]]()
    held_by: list[str | None] = []

    async def hold(tx: Any) -> None:
        reached.set()
        held_by.append(await _until(tx, lambda: bool(others) and others[0].done()))

    async def erase() -> None:
        assert await claim_request(buyer) is not None
        await database.delete_rows(subject, dry_run=False)

    try:
        if erased_first:
            scrub = database.scrub_ledger

            async def scrub_then_hold(user_id: str, *, client: Any) -> int:
                await hold(client)
                return await scrub(user_id, client=client)

            monkeypatch.setattr(database, "scrub_ledger", scrub_then_hold)
            _, saved = await _one_then_other(
                erase(), reached, lambda: shop.set_up(buyer), others
            )
            assert saved.status_code == 409
            assert "being erased" in saved.json()["detail"]
            assert saved.json()["code"] == "account_being_erased"
        else:
            audit = customer_setup_admin.audit

            async def audit_then_hold(tx: Any, *args: Any) -> None:
                await audit(tx, *args)
                await hold(tx)

            monkeypatch.setattr(customer_setup_admin, "audit", audit_then_hold)
            saved, _ = await _one_then_other(shop.set_up(buyer), reached, erase, others)
    finally:
        await prisma.accountdeletionrequest.delete_many(where={"userId": buyer})
        forget_refusal(buyer)

    assert held_by == [await _account_lock(buyer)]
    assert await prisma.authuser.find_unique(where={"id": buyer}) is None
    assert await shop.waiting(buyer) is None


async def test_a_closed_account_gets_no_access_back(shop: Shop) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    await shop.switch_access(buyer, on=False)
    await prisma.accountdeletionrequest.create(
        data={
            "userId": buyer,
            "source": "SETTINGS",
            "eraseAfter": datetime.now(timezone.utc) + timedelta(days=14),
        }
    )
    forget_refusal(buyer)
    try:
        saved = (await shop.change(setup, seats=5)).json()["pending"]
        grants = await prisma.orgaccessgrant.count(where={"userId": buyer})
    finally:
        await prisma.accountdeletionrequest.delete_many(where={"userId": buyer})
        forget_refusal(buyer)

    assert (saved["state"], saved["seats"]) == ("account_unavailable", 5)
    assert (grants, saved["gave_access"]) == (0, False)
    # They kept the account: an admin still has to save it again.
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "access_revoked"


async def test_an_account_closed_since_it_was_checked_gets_nothing(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check that came first still said it was open."""
    stopped, buyer = shop.buyer(), shop.buyer()
    setup = (await shop.saved(stopped))["pending"]
    await shop.sign_in(stopped)
    switched_off = await shop.switch_access(stopped, on=False)
    assert switched_off["setup_keeps_waiting"] is False
    await shop.sign_in(buyer)
    await shop.saved_not_applied(buyer, organization_name="Acme")
    for module in (customer_setup, customer_setup_admin):
        monkeypatch.setattr(module, "is_user_refused", AsyncMock(return_value=False))
    closed = [stopped, buyer]
    for user_id in closed:
        await prisma.accountdeletionrequest.create(
            data={
                "userId": user_id,
                "source": "SETTINGS",
                "eraseAfter": datetime.now(timezone.utc) + timedelta(days=14),
            }
        )
    try:
        assert (await shop.change(setup, seats=5)).is_success
        applied = await customer_setup.apply_customer_setup(buyer)
        grants = await prisma.orgaccessgrant.count(where={"userId": {"in": closed}})
    finally:
        await prisma.accountdeletionrequest.delete_many(
            where={"userId": {"in": closed}}
        )

    assert (applied, grants) == (None, 0)
    assert await shop.orgs(buyer) == []
    assert await shop.waiting(buyer) is not None


async def test_a_waiting_plan_that_cannot_be_read_is_not_said_to_be_gone(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer)
    failing = AsyncMock(side_effect=OSError("database away"))
    monkeypatch.setattr(org_routes, "setup_awaiting_creation", failing)

    default = await shop.send(buyer, "GET", "/api/orgs/default")

    assert default.status_code == 200
    assert default.json()["team_plan_waiting"] is None
    assert default.json()["team_plan_ready"] is None


async def test_a_buyer_whose_organization_is_gone_carries_on(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Their claimed setup was moved to an organization they then deleted. They
    are asked for nothing that can't work, and staff see that it needs them."""
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    await shop.switch_access(buyer, on=False)
    await shop.switch_access(buyer, on=True)
    acme = (await shop.create_org(buyer, "Acme")).json()["id"]
    with monkeypatch.context() as broken:
        broken.setattr(
            customer_setup_admin, "apply_customer_setup", AsyncMock(side_effect=OSError)
        )
        moved = await shop.change(setup, organization_id=acme)
    assert moved.json()["pending"]["state"] == "next_sign_in"
    assert (await shop.send(buyer, "DELETE", f"/api/orgs/{acme}", acme)).is_success

    await shop.sign_in(buyer)
    default = (await shop.send(buyer, "GET", "/api/orgs/default")).json()
    created = await shop.create_org(buyer, "Beta")

    # The ordinary paywall and plans, and the ordinary way to create one.
    assert default["team_plan_waiting"] is False
    assert created.status_code == 200
    assert [_plan(org) for org in await shop.orgs(buyer)] == [BARE]
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "organization_unavailable"
    fixed = await shop.change(setup, organization_id=created.json()["id"])
    assert fixed.json()["organization"]["name"] == "Beta"


async def test_converting_one_that_has_a_plan_leaves_the_plan(shop: Shop) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer)
    personal = await prisma.organization.find_first_or_raise(
        where={"bootstrapUserId": buyer, "isPersonal": True}
    )
    await prisma.organizationsubscription.upsert(
        where={"organizationId": personal.id},
        data={
            "create": {"organizationId": personal.id, "planTier": "PRO", "seats": 9},
            "update": {"planTier": "PRO", "seats": 9},
        },
    )

    await org_db.convert_personal_org(personal.id, buyer)

    (org,) = await shop.orgs(buyer)
    assert _plan(org)[:3] == ("PRO", 9, 0)
    assert await shop.waiting(buyer) is not None


async def test_an_account_without_the_proof_settles_and_stops_nothing(
    shop: Shop,
) -> None:
    """It signs in with the address, and isn't the customer. They sign up once
    it has moved on, and get what was saved for them."""
    buyer, other = shop.buyer(), await _team_owner(shop, "Not theirs")
    (org,) = await shop.orgs(other)

    async def move_to(address: str, proven: bool) -> None:
        await prisma.authuser.update(
            where={"id": other}, data={"email": address, "emailVerified": proven}
        )
        await prisma.user.update(where={"id": other}, data={"email": address})

    await move_to(f"{buyer}@example.com", proven=False)
    chosen = await shop.set_up(buyer, organization_id=org["org_id"])
    pending = (await shop.saved(buyer))["pending"]
    switched_off = await shop.switch_access(other, on=False)
    waiting = await shop.waiting(buyer)
    await move_to(f"{other}@example.com", proven=True)
    await shop.sign_in(buyer)

    # Staff are told, as they may have meant to stop it too.
    assert switched_off["setup_keeps_waiting"] is True
    assert chosen.status_code == 409
    assert chosen.json()["code"] == "organization_unavailable"
    assert (pending["organization_id"], pending["organization_name"]) == (None, None)
    assert waiting and waiting["state"] == "email_not_verified"
    assert (await shop.create_org(buyer)).status_code == 200
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]
    assert _plan((await shop.orgs(other))[0])[:3] == BARE[:3]


async def test_access_given_back_counts_at_once(shop: Shop) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    await shop.switch_access(buyer, on=False)
    assert await shop.can_create(buyer) is False

    await shop.change(setup)

    assert await shop.can_create(buyer) is True


async def _setup_past_its_last_day(shop: Shop, buyer: str, days: int = 1) -> None:
    changed = await prisma.orgcustomersetup.update_many(
        where={"email": f"{buyer}@example.com"},
        data={"endsAt": datetime.now(timezone.utc) - timedelta(days=days)},
    )
    assert changed == 1


@pytest.mark.parametrize("claimed", [True, False])
@pytest.mark.parametrize("how", ["create", "convert"])
async def test_a_setup_past_its_last_day_gives_a_new_organization_nothing(
    shop: Shop, how: str, claimed: bool
) -> None:
    if claimed:
        buyer = shop.buyer()
        await shop.saved(buyer)
        await shop.sign_in(buyer)
    else:
        buyer = await _team_owner(shop)
        await shop.sign_in(buyer, proven=False)
        await shop.saved(buyer)
        await prisma.authuser.update(where={"id": buyer}, data={"emailVerified": True})
    await _setup_past_its_last_day(shop, buyer)

    if how == "create":
        assert (await shop.create_org(buyer)).status_code == 200
    else:
        personal = await prisma.organization.find_first_or_raise(
            where={"bootstrapUserId": buyer, "isPersonal": True}
        )
        await org_db.convert_personal_org(personal.id, buyer)

    assert [_plan(org) for org in await shop.orgs(buyer)] == [BARE]
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "ended"


async def test_a_setup_ends_when_its_plan_would_grace_days_included(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(org_plan.settings.config, "org_plan_grace_days", 3)
    within, past = shop.buyer(), shop.buyer()
    for buyer, days in ((within, 1), (past, 4)):
        await shop.saved(buyer)
        await shop.sign_in(buyer)
        await _setup_past_its_last_day(shop, buyer, days)
        assert (await shop.create_org(buyer)).status_code == 200

    assert [_plan(org) for org in await shop.orgs(within)] == [WHOLE]
    assert [_plan(org) for org in await shop.orgs(past)] == [BARE]


async def _handed_over_to(shop: Shop, buyer: str, name: str) -> str:
    """*name*, which someone else created without a plan, now *buyer*'s own."""
    creator = await _team_owner(shop, name)
    member = await prisma.orgmember.find_first_or_raise(
        where={"userId": creator, "Org": {"isPersonal": False}}
    )
    await prisma.orgmember.update(where={"id": member.id}, data={"isOwner": False})
    await prisma.orgmember.create(
        data={
            "orgId": member.orgId,
            "userId": buyer,
            "isOwner": True,
            "isAdmin": True,
            "status": "ACTIVE",
        }
    )
    return member.orgId


async def test_only_an_organization_they_created_gets_the_setup(shop: Shop) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer, proven=False)
    handed_over = await _handed_over_to(shop, buyer, "Globex")

    await shop.sign_in(buyer)

    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "organization"
    assert (await shop.create_org(buyer)).status_code == 200
    plans = {org["org_id"]: _plan(org) for org in await shop.orgs(buyer)}
    assert plans.pop(handed_over)[:3] == (None, None, 0)
    assert list(plans.values()) == [WHOLE]


async def test_an_admin_is_told_when_someone_else_created_their_organization(
    shop: Shop,
) -> None:
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    handed_over = await _handed_over_to(shop, buyer, "Globex")

    unnamed = await shop.set_up(buyer)
    same_name = await shop.set_up(buyer, organization_name="globex")
    another = await shop.saved(buyer, organization_name="Acme")

    assert (unnamed.status_code, same_name.status_code) == (409, 409)
    assert "someone else created. Open its record to set its plan" in (
        unnamed.json()["detail"]
    )
    assert "Open its record to set its plan" in same_name.json()["detail"]
    assert [refused.json()["code"] for refused in (unnamed, same_name)] == [
        "owns_one_somebody_else_created",
        "owns_that_name",
    ]
    assert another["organization_created"] is True
    plans = {org["org_id"]: _plan(org) for org in await shop.orgs(buyer)}
    assert plans.pop(handed_over)[:3] == (None, None, 0)
    assert list(plans.values()) == [WHOLE]


async def test_an_admin_who_names_another_organization_chooses(shop: Shop) -> None:
    buyer = await _team_owner(shop, "Acme")

    asked = await shop.saved(buyer, organization_name="Acme Inc")

    (org,) = await shop.orgs(buyer)
    option = {"id": org["org_id"], "name": "Acme"}
    assert asked["choice"] == {
        "without_plan": [option],
        "named": "Acme Inc",
        "account": None,
    }
    assert (asked["organization"], asked["pending"]) == (None, None)
    assert await shop.waiting(buyer) is None
    assert [_plan(org) for org in await shop.orgs(buyer)] == [BARE]

    theirs = await shop.saved(buyer, organization_name="ACME")
    assert theirs["organization_created"] is False
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def test_an_admin_can_choose_a_new_organization_beside_theirs(
    shop: Shop,
) -> None:
    buyer = await _team_owner(shop, "Acme")

    result = await shop.saved(buyer, organization_name="Acme Inc", create_another=True)

    assert result["organization_created"] is True
    assert {org["name"]: _plan(org) for org in await shop.orgs(buyer)} == {
        "Acme": BARE,
        "Acme Inc": WHOLE,
    }


async def test_a_named_setup_never_goes_on_an_organization_of_another_name(
    shop: Shop,
) -> None:
    """They made one between the save and the sign-in, when no admin is there
    to choose."""
    buyer = await _team_owner(shop)
    await shop.sign_in(buyer, proven=False)
    await shop.saved(buyer, organization_name="Acme")
    await prisma.authuser.update(where={"id": buyer}, data={"emailVerified": True})

    assert (await shop.create_org(buyer, "Their own")).status_code == 200
    assert [_plan(org) for org in await shop.orgs(buyer)] == [BARE]
    await shop.sign_in(buyer)

    assert {org["name"]: _plan(org) for org in await shop.orgs(buyer)} == {
        "Their own": BARE,
        "Acme": WHOLE,
    }


async def _team_owner(shop: Shop, *names: str) -> str:
    """An account an admin turned organizations on for by hand, with a team
    organization of each name and no plan: today's half-set-up buyer."""
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    await shop.send(shop.staff, "PUT", f"/api/admin/org-access/users/{buyer}", json={})
    for name in names:
        assert (await shop.create_org(buyer, name)).status_code == 200
    return buyer


@pytest.mark.parametrize("name", [None, "Acme", " ACME "])
async def test_an_organization_left_without_a_plan_gets_it(
    shop: Shop, name: str | None
) -> None:
    buyer = await _team_owner(shop, "Acme")

    result = await shop.saved(buyer, organization_name=name)

    assert result["organization_created"] is False
    (org,) = await shop.orgs(buyer)
    assert (org["name"], _plan(org)) == ("Acme", WHOLE)


async def test_an_existing_plan_is_never_overwritten(shop: Shop) -> None:
    buyer = await _team_owner(shop, "Acme")
    (org,) = await shop.orgs(buyer)
    plan = {
        "tier": "PRO",
        "seats": 9,
        "ends_at": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
    }
    await shop.send(
        shop.staff, "PUT", f"/api/admin/org-plans/orgs/{org['org_id']}", json=plan
    )

    unnamed = await shop.set_up(buyer)
    same_name = await shop.set_up(buyer, organization_name="ACME")
    another = await shop.saved(buyer, organization_name="Acme Labs")

    assert (unnamed.status_code, same_name.status_code) == (409, 409)
    assert "already has a plan. Open its record to change that plan" in (
        unnamed.json()["detail"]
    )
    assert "Open its record to change its plan" in same_name.json()["detail"]
    assert [refused.json()["code"] for refused in (unnamed, same_name)] == [
        "owns_one_with_a_plan",
        "owns_that_name",
    ]
    assert another["organization_created"] is True
    first, second = await shop.orgs(buyer)
    assert _plan(first) == ("PRO", 9, 0, True)
    assert (second["name"], _plan(second)) == ("Acme Labs", WHOLE)


async def test_an_admin_picks_between_several_organizations_without_a_plan(
    shop: Shop,
) -> None:
    buyer = await _team_owner(shop, "Acme", "Beta")

    asked = await shop.saved(buyer)
    # Nothing to create without a name, so there is only the choice.
    again = await shop.saved(buyer, create_another=True)

    options = [(o["id"], o["name"]) for o in asked["choice"]["without_plan"]]
    assert options == [(o["org_id"], o["name"]) for o in await shop.orgs(buyer)]
    assert [name for _, name in options] == ["Acme", "Beta"]
    assert again["choice"] == asked["choice"]
    assert await shop.waiting(buyer) is None
    assert [_plan(org) for org in await shop.orgs(buyer)] == [BARE, BARE]

    picked = await shop.saved(buyer, organization_id=options[1][0])
    assert (picked["organization"]["name"], picked["organization_created"]) == (
        "Beta",
        False,
    )
    assert [_plan(org) for org in await shop.orgs(buyer)] == [BARE, WHOLE]


async def test_a_plan_of_an_unknown_tier_counts_as_a_plan(shop: Shop) -> None:
    buyer = await _team_owner(shop, "Acme")
    (org,) = await shop.orgs(buyer)
    await prisma.organizationsubscription.upsert(
        where={"organizationId": org["org_id"]},
        data={
            "create": {"organizationId": org["org_id"], "planTier": "PLATINUM"},
            "update": {"planTier": "PLATINUM"},
        },
    )

    refused = await shop.set_up(buyer)
    await shop.saved(buyer, organization_name="Acme Labs")

    assert refused.status_code == 409
    kept = await prisma.organizationsubscription.find_unique_or_raise(
        where={"organizationId": org["org_id"]}
    )
    assert kept.planTier == "PLATINUM"


async def test_an_account_stored_with_capitals_is_found_in_the_list(
    shop: Shop,
) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer)
    await _signed_up_without_a_sign_in(buyer, proven=True)
    await prisma.user.update(
        where={"id": buyer}, data={"email": f"{buyer.title()}@Example.com"}
    )

    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "next_sign_in"
    await shop.sign_in(buyer)
    assert (await shop.create_org(buyer)).status_code == 200
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def test_a_sign_in_stored_with_capitals_is_the_same_address(shop: Shop) -> None:
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    shouted = f"{buyer.upper()}@Example.com"
    await prisma.authuser.update(where={"id": buyer}, data={"email": shouted})
    await prisma.user.update(where={"id": buyer}, data={"email": shouted})

    saved = await shop.saved(buyer, organization_name="Acme")

    assert _plan(saved["organization"]) == WHOLE


async def test_the_list_has_pages(shop: Shop) -> None:
    buyers = [shop.buyer() for _ in range(3)]
    for buyer in buyers:
        await shop.saved(buyer)

    async def page(**params: Any) -> tuple[list[str], int]:
        listed = (await shop.send(shop.staff, "GET", SETUPS, params=params)).json()
        return [setup["email"] for setup in listed["setups"]], listed["total"]

    first, total = await page(page_size=2)
    second, _ = await page(page_size=2, page=2)
    assert first == [f"{buyers[2]}@example.com", f"{buyers[1]}@example.com"]
    assert second[0] == f"{buyers[0]}@example.com"
    assert total >= 3


async def test_a_closed_accounts_setup_says_so_and_is_not_applied(shop: Shop) -> None:
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    await prisma.accountdeletionrequest.create(
        data={
            "userId": buyer,
            "source": "SETTINGS",
            "eraseAfter": datetime.now(timezone.utc) + timedelta(days=14),
        }
    )
    forget_refusal(buyer)
    try:
        saved = await shop.saved(buyer, organization_name="Acme")
    finally:
        await prisma.accountdeletionrequest.delete_many(where={"userId": buyer})
        forget_refusal(buyer)

    assert saved["pending"]["state"] == "account_unavailable"
    assert await shop.orgs(buyer) == []


async def test_the_answer_is_about_the_setup_just_saved(shop: Shop) -> None:
    """An account that still holds one saved under an address it had before."""
    buyer = shop.buyer()
    older = (await shop.saved(buyer, credit_reference=f"INV-older-{buyer}"))["pending"]
    await shop.sign_in(buyer)
    await prisma.orgcustomersetup.update(
        where={"id": older["id"]},
        data={"email": f"old-{buyer}@example.com", "organizationName": "Older"},
    )

    saved = await shop.saved(buyer, organization_name="Newer")

    assert saved["organization"] is None
    assert saved["pending"]["organization_name"] == "Newer"
    await shop.sign_in(buyer)
    assert {org["name"] for org in await shop.orgs(buyer)} == {"Older", "Newer"}


async def test_a_sign_in_that_applies_it_first_still_answers_the_admin(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    apply = customer_setup_admin.apply_customer_setup

    async def they_sign_in_first(user_id: str) -> Any:
        await shop.sign_in(buyer)
        return await apply(user_id)

    monkeypatch.setattr(
        customer_setup_admin, "apply_customer_setup", they_sign_in_first
    )
    saved = await shop.saved(buyer, organization_name="Acme")

    assert saved["organization_created"] is True
    assert _plan(saved["organization"]) == WHOLE


async def _add_credits(shop: Shop, org_id: str, reference: str) -> httpx.Response:
    return await shop.send(
        shop.staff,
        "POST",
        f"/api/admin/org-plans/orgs/{org_id}/credits",
        json={"amount": 5000, "reference": reference},
    )


async def test_a_payment_reference_adds_its_credits_once_whoever_it_is_for(
    shop: Shop,
) -> None:
    buyer, other = shop.buyer(), await _team_owner(shop, "Globex")
    await shop.sign_in(buyer)
    reference = {"credit_reference": f"INV-{buyer}"}
    await shop.saved(buyer, organization_name="Acme")
    (acme,), (globex,) = await shop.orgs(buyer), await shop.orgs(other)

    again = await shop.set_up(buyer, organization_name="Beta")
    for_another = await shop.set_up(other, **reference)
    by_hand = await _add_credits(shop, globex["org_id"], f"INV-{buyer}")
    repeated = await _add_credits(shop, acme["org_id"], f"INV-{buyer}")

    for refused in (again, for_another, by_hand):
        assert refused.status_code == 409
        assert "went to Acme" in refused.json()["detail"]
        assert refused.json()["code"] == "invoice_used"
    assert repeated.json()["granted"] is False
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]
    assert [_plan(org) for org in await shop.orgs(other)] == [BARE]


@pytest.mark.parametrize(
    "respell",
    [
        str.lower,
        lambda typed: typed.replace("-", " - "),
        # Zero-width space, soft hyphen, joiner, filler, two variation selectors.
        lambda typed: f"\u00ad{typed}\u200b\u034f\u3164\ufe0f\U000e0100",
        lambda typed: typed.replace("INV", "\uff29\uff2e\uff36"),
    ],
    ids=["capitals", "spaces inside", "unseen characters", "full width"],
)
async def test_a_payment_reference_is_the_same_however_it_is_typed(
    shop: Shop, respell: Callable[[str], str]
) -> None:
    waiting_for, buyer = shop.buyer(), await _team_owner(shop, "Acme")
    other = await _team_owner(shop, "Globex")
    (acme,), (globex,) = await shop.orgs(buyer), await shop.orgs(other)
    used, held = f"INV-{buyer}", f"INV-{waiting_for}"
    await _add_credits(shop, acme["org_id"], used)
    await shop.saved(waiting_for)

    refusals = [
        await shop.set_up(other, credit_reference=respell(used)),
        await shop.set_up(other, credit_reference=respell(held)),
        await _add_credits(shop, globex["org_id"], respell(used)),
        await _add_credits(shop, globex["org_id"], respell(held)),
    ]
    repeated = await _add_credits(shop, acme["org_id"], respell(used))

    assert [refused.status_code for refused in refusals] == [409] * 4
    assert repeated.json()["granted"] is False
    assert [_plan(org) for org in await shop.orgs(other)] == [BARE]
    # Kept as it was typed.
    typed = f"{respell(f'INV-{other}')} No. 1"
    kept = await _add_credits(shop, globex["org_id"], typed)
    assert (kept.json()["granted"], kept.json()["reference"]) == (True, typed)


async def test_a_payment_reference_with_nothing_to_see_is_refused(shop: Shop) -> None:
    buyer = await _team_owner(shop, "Acme")
    (org,) = await shop.orgs(buyer)

    by_hand = await _add_credits(shop, org["org_id"], " \u200b")
    saved = await shop.set_up(buyer, credit_reference="\u200b")

    assert (by_hand.status_code, saved.status_code) == (422, 422)


async def test_the_same_save_again_waits_for_the_sign_in_that_applies_it(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sent before the account existed, so it holds no lock of the account's:
    the two meet at the setup's row and its payment reference."""
    buyer = shop.buyer()
    await shop.saved(buyer, organization_name="Acme")
    used, reached = org_plan_admin.credited_org, asyncio.Event()
    others: list[asyncio.Task[Any]] = []
    held_by: list[str | None] = []

    async def hold_then_ask(tx: Any, reference: str) -> Any:
        reached.set()
        held_by.append(await _until(tx, lambda: bool(others) and others[0].done()))
        return await used(tx, reference)

    monkeypatch.setattr(org_plan_admin, "credited_org", hold_then_ask)
    for name in ("account_signing_in_with", "refuse_another_account"):
        monkeypatch.setattr(customer_setup_admin, name, AsyncMock(return_value=None))
    _, again = await _one_then_other(
        shop.sign_in(buyer),
        reached,
        lambda: shop.set_up(buyer, organization_name="Acme"),
        others,
    )

    assert held_by == ["transactionid"]
    assert again.status_code == 409
    assert "went to Acme" in again.json()["detail"]
    assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]


async def test_an_organization_says_whether_a_setup_was_put_on_it(shop: Shop) -> None:
    buyer, by_hand = shop.buyer(), await _team_owner(shop, "Globex")
    [globex] = await shop.orgs(by_hand)
    await _set_plan_by_hand(shop, globex["org_id"])
    await shop.sign_in(buyer)
    await shop.saved(buyer, organization_name="Acme")

    [acme] = await shop.orgs(buyer)
    [globex] = await shop.orgs(by_hand)
    assert (acme["from_setup"], globex["from_setup"]) == (True, False)

    # Whatever staff change afterwards.
    await _set_plan_by_hand(shop, acme["org_id"])
    [acme] = await shop.orgs(buyer)
    assert acme["from_setup"] is True


async def test_a_payment_reference_of_a_waiting_setup_is_taken(shop: Shop) -> None:
    first, second, third = shop.buyer(), shop.buyer(), shop.buyer()
    other = await _team_owner(shop, "Globex")
    (globex,) = await shop.orgs(other)
    setup = (await shop.saved(first))["pending"]
    reference = {"credits": 5000, "credit_reference": f"INV-{first}"}

    saved = await shop.set_up(second, **reference)
    changing = (await shop.saved(third))["pending"]
    changed = await shop.change(changing, **reference)
    itself = await shop.change(setup, seats=9, **reference)
    by_hand = await _add_credits(shop, globex["org_id"], f" INV-{first} ")

    for refused in (saved, changed, by_hand):
        assert refused.status_code == 409
        assert f"waiting for {first}@example.com" in refused.json()["detail"]
        assert refused.json()["code"] == "invoice_on_a_setup"
    assert itself.json()["pending"]["seats"] == 9
    assert [_plan(org) for org in await shop.orgs(other)] == [BARE]
    # Canceled, the reference is free again.
    await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")
    freed = await _add_credits(shop, globex["org_id"], f"INV-{first}")
    assert freed.json()["granted"] is True


async def test_two_saves_at_once_with_one_payment_reference_leave_one(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first has checked the reference and not written its setup yet."""
    one, two = shop.buyer(), shop.buyer()
    reference = f"INV-SHARED-{one}"
    check, checked = customer_setup_admin.credited_org, asyncio.Event()
    others: list[asyncio.Task[Any]] = []
    held_by: list[str | None] = []

    async def check_then_hold(tx: Any, asked: str) -> Any:
        used = await check(tx, asked)
        if not checked.is_set():
            checked.set()
            held_by.append(await _until(tx, lambda: bool(others) and others[0].done()))
        return used

    monkeypatch.setattr(customer_setup_admin, "credited_org", check_then_hold)
    answers = await _one_then_other(
        shop.set_up(one, credit_reference=reference),
        checked,
        lambda: shop.set_up(two, credit_reference=reference),
        others,
    )

    assert [answer.status_code for answer in answers] == [200, 409]
    assert held_by == [await _lock(f"credit-reference:{reference_key(reference)}")]
    assert await shop.waiting(two) is None


async def _sign_in_methods(user_id: str, *providers: str) -> None:
    for provider in providers:
        await prisma.authaccount.create(
            data={
                "id": str(uuid.uuid4()),
                "accountId": f"{provider}-{user_id}",
                "providerId": provider,
                "userId": user_id,
            }
        )


async def _ask(shop: Shop, buyer: str, **more: Any) -> dict[str, Any]:
    """A save as the form first sends it, with no confirmation of its own."""
    body = {"email": f"{buyer}@example.com", "tier": "BUSINESS", "seats": 3, **more}
    answer = await shop.send(shop.staff, "POST", SETUPS, json=body)
    assert answer.status_code == 200, answer.text
    return answer.json()


@pytest.mark.parametrize(
    "methods, proven",
    [
        (["credential"], True),
        (["credential"], False),
        (["google"], True),
        (["microsoft"], True),
        (["apple"], True),
        (["credential", "google"], True),
        ([], True),
    ],
)
async def test_an_account_is_confirmed_first_whatever_it_signs_in_with(
    shop: Shop, methods: list[str], proven: bool
) -> None:
    buyer = shop.buyer()
    await shop.sign_in(buyer, proven=proven)
    await _sign_in_methods(buyer, *methods)
    seen = datetime(2026, 11, 5, 9, tzinfo=timezone.utc)
    # A sign-up is no sign-in, however late.
    for kind, at in (("SIGN_IN", seen), ("SIGN_UP", seen + timedelta(days=1))):
        await prisma.authipevent.create(
            data={
                "userId": buyer,
                "kind": kind,
                "ipAddress": "192.0.2.1",
                "createdAt": at,
            }
        )
    named = {
        "organization_name": "Acme",
        "credits": 5000,
        "credit_reference": f"INV-{buyer}",
    }

    asked = await _ask(shop, buyer, **named)
    # Another account's id is no confirmation of this one.
    wrong = await _ask(shop, buyer, **named, confirmed_account_id=shop.staff)

    account = asked["choice"]["account"]
    assert (account["id"], account["sign_in_methods"]) == (buyer, methods)
    # The address that was typed: nothing to say about it.
    assert account["email_now"] is None
    assert datetime.fromisoformat(account["last_signed_in_at"]) == seen
    assert account["created_at"]
    assert wrong["choice"] == asked["choice"]
    assert (asked["organization"], asked["pending"]) == (None, None)
    assert await shop.waiting(buyer) is None
    await shop.sign_in(buyer, proven=proven)
    assert await shop.orgs(buyer) == []
    assert await prisma.orgaccessgrant.find_unique(where={"userId": buyer}) is None

    confirmed = await _ask(shop, buyer, **named, confirmed_account_id=buyer)

    if proven:
        assert confirmed["organization_created"] is True
        assert [_plan(org) for org in await shop.orgs(buyer)] == [WHOLE]
        return
    assert confirmed["pending"]["state"] == "email_not_verified"
    # A change of one nobody claimed asks as well, and changes nothing.
    url = f"{SETUPS}/{confirmed['pending']['id']}"
    terms = {"tier": "MAX", "seats": 8}
    changed = await shop.send(shop.staff, "PUT", url, json=terms)
    assert changed.json()["choice"]["account"]["id"] == buyer
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["seats"] == 3


@pytest.mark.parametrize("changing", [False, True])
async def test_another_account_on_the_address_by_the_save_is_asked_about(
    shop: Shop, monkeypatch: pytest.MonkeyPatch, changing: bool
) -> None:
    """The admin confirmed one account, and another has the address by the time
    the setup is saved: nothing is, and the next save asks about that one."""
    buyer, other = shop.buyer(), shop.buyer()
    for user_id in (buyer, other):
        await shop.sign_in(user_id, proven=False)
    await _sign_in_methods(buyer, "credential")
    await _sign_in_methods(other, "google")
    url, method = SETUPS, "POST"
    if changing:
        setup = (await shop.saved(buyer))["pending"]
        url, method = f"{SETUPS}/{setup['id']}", "PUT"
    settle = customer_setup_admin.settle

    async def settle_then_it_moves(*args: Any, **kwargs: Any) -> Any:
        place = await settle(*args, **kwargs)
        for user_id, name in ((buyer, f"{buyer}-old"), (other, buyer)):
            await prisma.authuser.update(
                where={"id": user_id}, data={"email": f"{name}@example.com"}
            )
        return place

    body = {
        **({} if changing else {"email": f"{buyer}@example.com"}),
        "tier": "MAX",
        "seats": 8,
        "confirmed_account_id": buyer,
    }
    with monkeypatch.context() as moving:
        moving.setattr(customer_setup_admin, "settle", settle_then_it_moves)
        refused = await shop.send(shop.staff, method, url, json=body)
    again = await shop.send(shop.staff, method, url, json=body)

    assert refused.status_code == 409
    assert "changed meanwhile" in refused.json()["detail"]
    assert refused.json()["code"] == "account_changed"
    assert again.json()["choice"]["account"]["id"] == other
    waiting = await shop.waiting(buyer)
    assert (waiting and waiting["seats"]) == (3 if changing else None)
    body["confirmed_account_id"] = other
    saved = await shop.send(shop.staff, method, url, json=body)
    assert saved.json()["pending"]["seats"] == 8


async def test_an_account_stored_with_capitals_is_asked_about_too(shop: Shop) -> None:
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    await _sign_in_methods(buyer, "google")
    await prisma.authuser.update(
        where={"id": buyer}, data={"email": f"{buyer.upper()}@Example.com"}
    )

    for email in (f"{buyer}@example.com", f"{buyer.upper()}@EXAMPLE.com"):
        asked = await _ask(shop, buyer, email=email, organization_name="Acme")
        assert asked["choice"]["account"]["id"] == buyer
    assert await shop.waiting(buyer) is None
    assert await shop.orgs(buyer) == []


@pytest.mark.parametrize("stopped", [False, True])
async def test_the_account_that_claimed_a_setup_is_asked_about_too(
    shop: Shop, stopped: bool
) -> None:
    """Changing it, or giving it again after their access was taken back. Its address
    is another's by then: the question is about the account that has the setup."""
    buyer, other = shop.buyer(), shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    await _sign_in_methods(buyer, "google")
    if stopped:
        await shop.switch_access(buyer, on=False)
    await shop.sign_in(other)
    for user_id, name in ((buyer, f"{buyer}-old"), (other, buyer)):
        await prisma.authuser.update(
            where={"id": user_id}, data={"email": f"{name}@example.com"}
        )
    url = f"{SETUPS}/{setup['id']}"
    named = {"tier": "MAX", "seats": 8, "organization_name": "Acme"}

    for wrong in (None, other):
        body = {**named, "confirmed_account_id": wrong}
        asked = (await shop.send(shop.staff, "PUT", url, json=body)).json()
        account = asked["choice"]["account"]
        assert (account["id"], account["email_now"]) == (
            buyer,
            f"{buyer}-old@example.com",
        )
    row = await prisma.orgcustomersetup.find_unique_or_raise(where={"id": setup["id"]})
    assert (row.seats, row.accessRevoked) == (3, stopped)
    grant = await prisma.orgaccessgrant.find_unique(where={"userId": buyer})
    assert (grant is None) is stopped
    assert await shop.orgs(buyer) == []

    body = {**named, "confirmed_account_id": buyer}
    given = await shop.send(shop.staff, "PUT", url, json=body)
    assert given.json()["organization_created"] is True
    assert [_plan(org) for org in await shop.orgs(buyer)] == [("MAX", 8, 0, True)]
    assert await shop.orgs(other) == []


async def test_an_account_that_takes_the_address_later_has_to_prove_it(
    shop: Shop,
) -> None:
    """Nobody had it when it was saved, so nobody was asked. An older account
    that changes to it gets nothing until it has opened the link sent there."""
    buyer, older = shop.buyer(), shop.buyer()
    await shop.sign_in(older)
    await _sign_in_methods(older, "credential")
    await shop.saved(buyer, organization_name="Acme")

    async def moves_to_the_address(proven: bool) -> None:
        address = f"{buyer}@example.com"
        await prisma.authuser.update(
            where={"id": older}, data={"email": address, "emailVerified": proven}
        )
        await prisma.user.update(where={"id": older}, data={"email": address})
        await customer_setup.apply_customer_setup(older)

    await moves_to_the_address(proven=False)
    assert await shop.orgs(older) == []
    assert await shop.waiting(buyer) is not None
    await moves_to_the_address(proven=True)
    assert [_plan(org) for org in await shop.orgs(older)] == [WHOLE]


async def test_two_accounts_on_one_address_are_refused(shop: Shop) -> None:
    buyer, twin = shop.buyer(), shop.buyer()
    for user_id, email in (
        (buyer, f"{buyer}@example.com"),
        (twin, f"{buyer}@EXAMPLE.com"),
    ):
        await shop.sign_in(user_id)
        await prisma.authuser.update(where={"id": user_id}, data={"email": email})

    refused = await shop.set_up(buyer)

    assert refused.status_code == 409
    assert "More than one account" in refused.json()["detail"]
    assert refused.json()["code"] == "several_accounts"
    assert await shop.waiting(buyer) is None


async def test_an_organization_deleted_as_the_setup_goes_on_it_keeps_the_setup(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The delete is under way as the buyer signs in: they wait for it, and
    find the organization gone."""
    buyer, org_id = await _stuck_buyer_with_a_setup(shop)
    lock, locked = org_db._lock_authorized_org_action, asyncio.Event()
    others: list[asyncio.Task[Any]] = []
    held_by: list[str | None] = []

    async def lock_then_hold(tx: Any, *args: Any) -> Any:
        actor = await lock(tx, *args)
        locked.set()
        held_by.append(await _until(tx, lambda: bool(others) and others[0].done()))
        return actor

    monkeypatch.setattr(org_db, "_lock_authorized_org_action", lock_then_hold)
    deleted, _ = await _one_then_other(
        shop.send(buyer, "DELETE", f"/api/orgs/{org_id}", org_id),
        locked,
        lambda: shop.sign_in(buyer),
        others,
    )

    assert deleted.status_code == 204
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "organization_unavailable"
    assert held_by == [await _lock(f"tenancy:org:{org_id}")]
    balance = await prisma.orgbalance.find_unique(where={"orgId": org_id})
    assert balance is None or balance.balance == 0


async def test_a_delete_waits_for_the_setup_going_on_the_organization(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer, org_id = await _stuck_buyer_with_a_setup(shop)
    claim, chosen = customer_setup.claim_setup, asyncio.Event()
    others: list[asyncio.Task[Any]] = []
    held_by: list[str | None] = []

    async def hold_then_claim(tx: Any, *args: Any) -> bool:
        chosen.set()
        held_by.append(await _until(tx, lambda: bool(others) and others[0].done()))
        return await claim(tx, *args)

    monkeypatch.setattr(customer_setup, "claim_setup", hold_then_claim)
    _, deleted = await _one_then_other(
        shop.sign_in(buyer),
        chosen,
        lambda: shop.send(buyer, "DELETE", f"/api/orgs/{org_id}", org_id),
        others,
    )

    assert deleted.status_code == 204
    assert held_by == [await _lock(f"tenancy:org:{org_id}")]


async def test_a_role_change_elsewhere_and_a_named_setup_both_go_through(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner of another organization changes the buyer's role there as their
    sign-in creates the named one and gives them their access."""
    host = await _team_owner(shop, "Host")
    (hosting,) = await shop.orgs(host)
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    await prisma.orgmember.create(
        data={"orgId": hosting["org_id"], "userId": buyer, "status": "ACTIVE"}
    )
    await shop.saved_not_applied(buyer, organization_name="Acme")
    count, counting = customer_setup.check_membership_count, asyncio.Event()
    claim = customer_setup.claim_setup
    others: list[asyncio.Task[Any]] = []

    async def hold(tx: Any) -> None:
        counting.set()
        await _until(tx, lambda: bool(others) and others[0].done())

    async def hold_then_count(tx: Any, user_id: str) -> None:
        await hold(tx)
        await count(tx, user_id)

    async def claim_then_hold(tx: Any, *args: Any) -> bool:
        claimed = await claim(tx, *args)
        await hold(tx)
        return claimed

    monkeypatch.setattr(customer_setup, "check_membership_count", hold_then_count)
    monkeypatch.setattr(customer_setup, "claim_setup", claim_then_hold)
    _, changed = await _one_then_other(
        shop.sign_in(buyer),
        counting,
        lambda: shop.send(
            host,
            "PATCH",
            f"/api/orgs/{hosting['org_id']}/members/{buyer}",
            hosting["org_id"],
            json={"is_admin": True},
        ),
        others,
    )

    assert changed.status_code == 200, changed.text
    mine = [o for o in await shop.orgs(buyer) if o["org_id"] != hosting["org_id"]]
    assert [_plan(org) for org in mine] == [WHOLE]


async def test_the_note_stays_with_the_plan(shop: Shop) -> None:
    buyer = await _team_owner(shop, "Acme")
    (org,) = await shop.orgs(buyer)

    await shop.saved(buyer, note="Typed for Maya")

    (entry,) = await prisma.orgcredittransaction.find_many(
        where={"orgId": org["org_id"]}
    )
    assert "Typed" not in str(entry.metadata)
    (org,) = await shop.orgs(buyer)
    assert org["plan"]["note"] == "Typed for Maya"


async def test_refusals_keep_the_email_and_names_out_of_the_log(
    shop: Shop, caplog: pytest.LogCaptureFixture
) -> None:
    waiting, owner = shop.buyer(), await _team_owner(shop, "Zanzibar Holdings")
    (org,) = await shop.orgs(owner)
    await shop.send(
        shop.staff,
        "PUT",
        f"/api/admin/org-plans/orgs/{org['org_id']}",
        json={"tier": "PRO", "seats": 2},
    )
    await shop.saved(waiting)
    caplog.clear()

    with caplog.at_level("DEBUG"):
        twice = await shop.set_up(waiting)
        planned = await shop.set_up(owner)
        same_name = await shop.set_up(owner, organization_name="Zanzibar Holdings")
        invalid = await shop.set_up(waiting, email=f"{waiting}@example.com\u200b")

    answers = [twice, planned, same_name, invalid]
    assert [answer.status_code for answer in answers] == [409, 409, 409, 422]
    logged = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name.startswith("backend")
    )
    assert "org-customer-setups" in logged
    assert f"{waiting}@" not in logged
    assert "Zanzibar" not in logged


async def test_an_installation_without_organizations_creates_none(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer, organization_name="Acme")
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")

    await shop.sign_in(buyer)

    assert await shop.orgs(buyer) == []
    assert await shop.waiting(buyer) is not None


async def test_changing_a_waiting_setup(shop: Shop) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "organization"
    url = f"{SETUPS}/{setup['id']}"

    more_seats = await shop.confirmed("PUT", url, {"tier": "MAX", "seats": 8})
    named = await shop.confirmed(
        "PUT", url, {"tier": "MAX", "seats": 8, "organization_name": "Acme"}
    )
    too_late = await shop.send(shop.staff, "PUT", url, json={"tier": "PRO", "seats": 1})

    assert more_seats.json()["pending"]["seats"] == 8
    # Naming it creates it: they have proved the address already.
    assert named.json()["organization_created"] is True
    assert (too_late.status_code, too_late.json()["code"]) == (404, "setup_gone")
    assert [_plan(org) for org in await shop.orgs(buyer)] == [("MAX", 8, 0, True)]


async def test_canceling_leaves_nobody_able_to_create_without_a_plan(
    shop: Shop,
) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    assert await shop.can_create(buyer) is True

    canceled = await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")

    assert canceled.status_code == 204
    assert await shop.waiting(buyer) is None
    assert await shop.can_create(buyer) is False
    await shop.sign_in(buyer)
    assert await shop.can_create(buyer) is False


async def test_canceling_keeps_access_given_some_other_way(shop: Shop) -> None:
    buyer = await _team_owner(shop)
    setup = (await shop.saved(buyer))["pending"]

    await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")

    assert await shop.can_create(buyer) is True


async def test_canceling_turns_off_what_the_setup_turned_on_but_one_with_a_plan(
    shop: Shop,
) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    # Not the one the plan was for, so the setup still waits.
    await prisma.orgcustomersetup.update(
        where={"id": setup["id"]}, data={"organizationName": "Later"}
    )
    for name in ("Bare", "Planned", "By staff"):
        assert (await shop.create_org(buyer, name)).status_code == 200
    bare, planned, by_staff = await shop.orgs(buyer)
    await _set_plan_by_hand(shop, planned["org_id"])
    # Switched on for its own sake, not through the account.
    switch = f"/api/admin/org-access/orgs/{by_staff['org_id']}"
    for method, body in (("DELETE", {}), ("PUT", {"json": {}})):
        assert (await shop.send(shop.staff, method, switch, **body)).is_success

    await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")

    assert await shop.can_create(buyer) is False
    assert await _plans_by_id(shop, buyer) == {
        bare["org_id"]: (None, None, 0, False),
        planned["org_id"]: ("PRO", 9, 0, True),
        by_staff["org_id"]: BARE,
    }


async def test_canceling_keeps_access_an_admin_gave_since(shop: Shop) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    await shop.send(shop.staff, "PUT", f"/api/admin/org-access/users/{buyer}", json={})

    await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")

    assert await shop.can_create(buyer) is True


async def test_canceling_as_the_customer_signs_in_says_so(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    read = customer_setup_admin.waiting_setup

    async def read_then_they_sign_in(setup_id: str) -> Any:
        found = await read(setup_id)
        await shop.sign_in(buyer)
        return found

    monkeypatch.setattr(customer_setup_admin, "waiting_setup", read_then_they_sign_in)
    canceled = await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")

    assert (canceled.status_code, canceled.json()["code"]) == (409, "setup_changed")
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "organization"


async def test_a_setup_whose_last_day_passed_waits_for_an_admin(shop: Shop) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer, organization_name="Acme"))["pending"]
    past = datetime.now(timezone.utc) - timedelta(days=1)
    await prisma.orgcustomersetup.update(
        where={"id": setup["id"]}, data={"endsAt": past}
    )

    refused = await shop.set_up(shop.buyer(), ends_at=past.isoformat())
    await shop.sign_in(buyer)

    assert (refused.status_code, refused.json()["code"]) == (400, "last_day_passed")
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "ended"
    assert await shop.orgs(buyer) == []
    renewed = await shop.change(
        setup, **{"tier": "PRO", "seats": 2, "organization_name": "Acme"}
    )
    assert renewed.json()["organization_created"] is True


async def _signed_up_without_a_sign_in(user_id: str, *, proven: bool) -> None:
    email = f"{user_id}@example.com"
    await prisma.user.create(data={"id": user_id, "email": email})
    await prisma.authuser.create(
        data={"id": user_id, "name": user_id, "email": email, "emailVerified": proven}
    )


async def _erase_setups_of(user_id: str) -> None:
    subject = await load_subject(user_id)
    (deletion,) = [
        planned
        for planned in database.planned_deletions(subject)
        if planned.table == "OrgCustomerSetup"
    ]
    await execute_raw_with_schema(
        f'DELETE FROM {{schema_prefix}}"OrgCustomerSetup" WHERE {deletion.condition}',
        *deletion.args,
    )


@pytest.mark.parametrize("applied", [True, False])
async def test_no_record_keeps_what_the_admin_typed_after_an_erasure(
    shop: Shop, applied: bool
) -> None:
    buyer = str(uuid.uuid4())  # As the erasure asks of an account's id.
    shop.accounts._user_ids.append(buyer)
    terms = {
        "note": "Typed for Maya",
        "credit_reference": "Typed INV-9",
        "about": "Typed: Maya's bakery",
    }
    setup = (await shop.saved(buyer, **terms))["pending"]
    named = {**terms, "organization_name": "Typed Ltd"} if applied else terms
    if not applied:
        await shop.sign_in(buyer)
    await shop.confirmed(
        "PUT",
        f"{SETUPS}/{setup['id']}",
        {"tier": "MAX", "seats": 4, "credits": 700, **named},
    )
    await shop.sign_in(buyer)
    assert len(await shop.orgs(buyer)) == int(applied)

    await database.delete_rows(await load_subject(buyer), dry_run=False)

    assert await prisma.user.find_unique(where={"id": buyer}) is None
    records = await prisma.auditlog.find_many(where={"actorUserId": shop.staff})
    kept = {record.action: record.afterJson for record in records}
    assert "Typed" not in str([(r.beforeJson, r.afterJson) for r in records])
    assert kept["org_customer_setup.change"] == {
        "tier": "MAX",
        "seats": 4,
        "ends_at": None,
        "credits": 700,
        "note_set": True,
        "about_set": True,
        "organization_named": applied,
        "organization_id": None,
        # Nobody has signed in yet when it is applied later.
        "confirmed_account_id": None if applied else buyer,
    }
    assert await prisma.orgcustomersetup.find_unique(where={"id": setup["id"]}) is None


async def test_a_full_erasure_takes_an_unclaimed_setup_of_the_proved_address(
    shop: Shop,
) -> None:
    """It is found by the account and its sign-in, which go in the same run."""
    gone, kept = (str(uuid.uuid4()) for _ in range(2))
    shop.accounts._user_ids.extend((gone, kept))
    await shop.saved(gone)
    await shop.saved(kept)
    for buyer in (gone, kept):
        await _signed_up_without_a_sign_in(buyer, proven=True)

    await database.delete_rows(await load_subject(gone), dry_run=False)

    assert await prisma.authuser.find_unique(where={"id": gone}) is None
    assert await shop.waiting(gone) is None
    assert await shop.waiting(kept) is not None


async def test_erasing_an_account_keeps_a_setup_another_account_claimed(
    shop: Shop,
) -> None:
    """The address moved on after its first owner took the setup up."""
    buyer, later = shop.buyer(), shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer)
    await _signed_up_without_a_sign_in(later, proven=True)
    await prisma.orgcustomersetup.update_many(
        where={"claimedByUserId": buyer}, data={"email": f"{later}@example.com"}
    )

    await _erase_setups_of(later)

    assert await prisma.orgcustomersetup.count(where={"claimedByUserId": buyer}) == 1


async def test_erasing_an_account_keeps_a_setup_for_an_address_it_never_proved(
    shop: Shop,
) -> None:
    buyer, stored = shop.buyer(), shop.buyer()
    await shop.saved(buyer)
    await _signed_up_without_a_sign_in(buyer, proven=False)
    other = await _signed_in_with_anothers_address(shop, stored)
    await shop.saved(stored)

    await _erase_setups_of(buyer)
    await _erase_setups_of(other)

    assert await shop.waiting(buyer) is not None
    assert await shop.waiting(stored) is not None


async def test_erasing_an_account_removes_the_setup_and_no_record_keeps_the_email(
    shop: Shop,
) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    await prisma.orgcustomersetup.update(
        where={"id": setup["id"]}, data={"email": f"old-{buyer}@example.com"}
    )
    other = shop.buyer()
    await shop.saved(other)
    # Proved since it was saved, and not taken up yet.
    await _signed_up_without_a_sign_in(other, proven=True)
    for user_id in (buyer, other):
        await _erase_setups_of(user_id)

    assert await prisma.orgcustomersetup.count(where={"setByUserId": shop.staff}) == 0
    records = await prisma.auditlog.find_many(where={"actorUserId": shop.staff})
    assert {record.action for record in records} >= {
        "org_customer_setup.create",
        "org_customer_setup.claim",
        "org_access.grant",
    }
    assert "@" not in str([record.afterJson for record in records])


async def test_a_last_day_without_a_time_zone_is_utc(shop: Shop) -> None:
    buyer = shop.buyer()

    saved = await shop.saved(buyer, ends_at="2099-01-01T00:00:00")
    past = await shop.set_up(shop.buyer(), ends_at="2020-01-01T00:00:00")

    ends_at = datetime.fromisoformat(saved["pending"]["ends_at"])
    assert ends_at == datetime(2099, 1, 1, tzinfo=timezone.utc)
    assert past.status_code == 400


async def test_only_admins_reach_setups(shop: Shop) -> None:
    buyer = shop.buyer()

    assert (await shop.send(buyer, "GET", SETUPS)).status_code == 403
    assert (await shop.send(buyer, "POST", SETUPS, json={})).status_code == 403


@pytest.mark.parametrize(
    "terms",
    [
        {"credits": 100, "credit_reference": None},
        {"credits": None, "credit_reference": "INV-1"},
        {"tier": "NO_TIER"},
        {"seats": 0},
        {"email": "a@example.com, b@example.com"},
        {"email": "buyer\u200b@example.com"},
        {"email": "\ufeffbuyer@example.com"},
        {"email": "buyer@ex\u0430mple.com"},
    ],
)
async def test_an_incomplete_setup_is_refused(
    shop: Shop, terms: dict[str, Any]
) -> None:
    assert (await shop.set_up(shop.buyer(), **terms)).status_code == 422


ABOUT = "We bake bread for forty cafes in Leeds."


async def _about(shop: Shop, buyer: str, org_id: str) -> str | None:
    answer = await shop.send(buyer, "GET", f"/api/orgs/{org_id}", org_id)
    assert answer.status_code == 200, answer.text
    return answer.json()["description"]


async def _about_records(org_id: str) -> list[tuple[str, int, int]]:
    """Who changed the text, and its length before and after, sorted: two
    changes in one transaction can carry the same time."""
    records = await prisma.auditlog.find_many(
        where={"organizationId": org_id, "action": "ORGANIZATION_ABOUT_CHANGED"},
    )
    return sorted(
        (
            record.actorUserId,
            _characters(record.beforeJson),
            _characters(record.afterJson),
        )
        for record in records
    )


def _characters(side: Any) -> int:
    assert set(side) == {"characters"}
    return side["characters"]


async def test_what_staff_wrote_is_there_at_the_buyers_first_sign_in(
    shop: Shop,
) -> None:
    buyer = shop.buyer()

    saved = await shop.saved(buyer, organization_name="Acme", about=f"  {ABOUT}\n")
    await shop.sign_in(buyer)

    assert saved["pending"]["about"] == ABOUT
    (org,) = await shop.orgs(buyer)
    assert await _about(shop, buyer, org["org_id"]) == ABOUT
    # The buyer goes on from it, or without it.
    for theirs, kept in (("We bake cakes.", "We bake cakes."), ("", None)):
        changed = await shop.send(
            buyer,
            "PATCH",
            f"/api/orgs/{org['org_id']}",
            org["org_id"],
            json={"description": theirs},
        )
        assert changed.status_code == 200, changed.text
        assert await _about(shop, buyer, org["org_id"]) == kept
    # Each write names who made it, and no text.
    assert await _about_records(org["org_id"]) == sorted(
        [
            (shop.staff, 0, len(ABOUT)),
            (buyer, len(ABOUT), 14),
            (buyer, 14, 0),
        ]
    )


@pytest.mark.parametrize(
    ("sent", "kept"),
    [
        ({}, ABOUT),
        ({"description": None}, ABOUT),
        ({"description": "We bake cakes."}, "We bake cakes."),
        ({"description": ""}, None),
    ],
)
async def test_the_buyer_who_creates_it_has_the_last_word_on_the_text(
    shop: Shop, sent: dict[str, Any], kept: str | None
) -> None:
    """Left out, as by a form that didn't show it, it is what staff wrote."""
    buyer = shop.buyer()
    await shop.saved(buyer, about=ABOUT)
    await shop.sign_in(buyer)
    default = await shop.send(buyer, "GET", "/api/orgs/default")

    created = await shop.create_org(buyer, **sent)

    assert default.json()["team_plan_about"] == ABOUT
    assert created.status_code == 200, created.text
    assert created.json()["description"] == kept
    assert await _about(shop, buyer, created.json()["id"]) == kept
    # Whose text it was, and only that.
    records = await _about_records(created.json()["id"])
    writer = shop.staff if kept == ABOUT else buyer
    assert records == ([(writer, 0, len(kept))] if kept else [])


async def test_an_organization_that_says_what_it_does_keeps_its_own_words(
    shop: Shop,
) -> None:
    """The setup goes on one they made before it, without a plan."""
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    await shop.switch_access(buyer, True)
    created = await shop.create_org(buyer, description="Ours.")

    await shop.saved(buyer, about=ABOUT)

    (org,) = await shop.orgs(buyer)
    assert (org["org_id"], _plan(org)[0]) == (created.json()["id"], "BUSINESS")
    assert await _about(shop, buyer, org["org_id"]) == "Ours."


async def test_a_converted_organization_starts_from_what_staff_wrote(
    shop: Shop,
) -> None:
    """What one person wrote about their own space isn't the company's."""
    buyer = shop.buyer()
    await shop.saved(buyer, about=ABOUT)
    await shop.sign_in(buyer)
    default = await shop.send(buyer, "GET", "/api/orgs/default")
    org_id = default.json()["id"]
    await prisma.organization.update(
        where={"id": org_id}, data={"description": "My own notes"}
    )

    await org_db.convert_personal_org(org_id, buyer)

    assert await _about(shop, buyer, org_id) == ABOUT
    assert await _about_records(org_id) == sorted(
        [(buyer, len("My own notes"), 0), (shop.staff, 0, len(ABOUT))]
    )
