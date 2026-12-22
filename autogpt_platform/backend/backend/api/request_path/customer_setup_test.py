"""Setting up a customer in one step, through the real app against Postgres
and Redis: the admin's form, the buyer's sign-up, their new organization and
the first invitation, with payments on.

Only the token is stubbed (``conftest.py``); an account named ``staff-…`` signs
in as an admin. Races are forced: both sides reach the same point before
either writes.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from typing import Any

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth.dependencies import get_unbanned_jwt_payload
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.orgs import customer_setup, customer_setup_admin
from backend.api.features.orgs import db as org_db
from backend.api.request_path.conftest import USER_HEADER, Accounts
from backend.api.rest_api import app
from backend.data import org_customer_setup
from backend.data.account_erasure import database
from backend.data.account_erasure.models import Subject
from backend.data.db import execute_raw_with_schema, prisma
from backend.data.user import forget_user_email_verification

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.real_org_access,
]

SETUPS = "/api/admin/org-customer-setups"
WAIT_S = 30
# How long a taker waits for one the locks hold back.
LOCKED_OUT_S = 2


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
        return await self.send(self.staff, "POST", SETUPS, json=body)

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

    async def create_org(self, buyer: str, name: str = "Acme") -> httpx.Response:
        slug = f"setup-{uuid.uuid4().hex[:10]}"
        return await self.send(
            buyer, "POST", "/api/orgs", json={"name": name, "slug": slug}
        )

    async def orgs(self, buyer: str) -> list[dict[str, Any]]:
        """The buyer's team organizations as the admin page shows them, by
        when they were made."""
        members = await prisma.orgmember.find_many(
            where={"userId": buyer, "Org": {"isPersonal": False}},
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
        listed = await self.send(self.staff, "GET", SETUPS)
        assert listed.status_code == 200, listed.text
        email = f"{buyer}@example.com"
        return next((s for s in listed.json() if s["email"] == email), None)

    async def can_create(self, buyer: str) -> bool:
        answer = await self.send(buyer, "GET", "/api/orgs/default")
        return answer.json()["can_create_organization"]

    async def clean_up(self) -> None:
        users = self.accounts._user_ids
        await prisma.orgcustomersetup.delete_many(where={"setByUserId": self.staff})
        members = await prisma.orgmember.find_many(where={"userId": {"in": users}})
        self.accounts._org_ids.extend(member.orgId for member in members)
        # The ledger outlives an organization, so it would block its delete.
        await prisma.orgcredittransaction.delete_many(
            where={"orgId": {"in": self.accounts._org_ids}}
        )
        await prisma.auditlog.delete_many(where={"actorUserId": self.staff})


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


def _race_for_the_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two takers each find the setup before either takes it. Both look for it
    outside their transactions first; inside, each then waits for the other to
    have found it too. The locks keep the second from looking until the first
    is done, so the first waits alone and goes on after ``LOCKED_OUT_S``."""
    looked, found = asyncio.Barrier(2), asyncio.Barrier(2)
    look, lock = org_customer_setup.setup_to_take, org_customer_setup.lock_setup

    async def look_together(user_id: str) -> Any:
        setup = await look(user_id)
        await asyncio.wait_for(looked.wait(), WAIT_S)
        return setup

    async def find_together(tx: Any, user_id: str) -> Any:
        setup = await lock(tx, user_id)
        try:
            await asyncio.wait_for(found.wait(), LOCKED_OUT_S)
        except (TimeoutError, asyncio.BrokenBarrierError):
            pass
        return setup

    for module in (org_db, customer_setup):
        monkeypatch.setattr(module, "setup_to_take", look_together)
    for module in (org_customer_setup, customer_setup):
        monkeypatch.setattr(module, "lock_setup", find_together)


async def test_two_tabs_creating_organizations_apply_it_once(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    await shop.saved(buyer)
    await shop.sign_in(buyer)
    _race_for_the_setup(monkeypatch)

    tabs = await asyncio.gather(
        shop.create_org(buyer, "First"), shop.create_org(buyer, "Second")
    )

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
    _race_for_the_setup(monkeypatch)

    await asyncio.gather(shop.sign_in(buyer), shop.sign_in(buyer))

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
    forget_user_email_verification(buyer)
    _race_for_the_setup(monkeypatch)

    created, _ = await asyncio.gather(
        shop.create_org(buyer, "Their own"), shop.sign_in(buyer)
    )

    assert created.status_code == 200, created.text
    plans = [_plan(org) for org in await shop.orgs(buyer)]
    assert plans.count(WHOLE) == 1
    assert len(plans) == 1 or (name, plans.count(BARE)) == ("Acme", 1)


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


async def _team_owner(shop: Shop, *names: str) -> str:
    """An account an admin turned organizations on for by hand, with a team
    organization of each name and no plan: today's half-set-up buyer."""
    buyer = shop.buyer()
    await shop.sign_in(buyer)
    await shop.send(shop.staff, "PUT", f"/api/admin/org-access/users/{buyer}", json={})
    for name in names:
        assert (await shop.create_org(buyer, name)).status_code == 200
    return buyer


@pytest.mark.parametrize("name", [None, "Acme Inc"])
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
    assert "already has a plan" in unnamed.json()["detail"]
    assert another["organization_created"] is True
    first, second = await shop.orgs(buyer)
    assert _plan(first) == ("PRO", 9, 0, True)
    assert (second["name"], _plan(second)) == ("Acme Labs", WHOLE)


async def test_an_admin_picks_between_several_organizations_without_a_plan(
    shop: Shop,
) -> None:
    buyer = await _team_owner(shop, "Acme", "Beta")

    refused = await shop.set_up(buyer)

    assert refused.status_code == 409
    assert "Acme, Beta" in refused.json()["detail"]
    assert await shop.waiting(buyer) is None
    assert [_plan(org) for org in await shop.orgs(buyer)] == [BARE, BARE]


async def test_changing_a_waiting_setup(shop: Shop) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    await shop.sign_in(buyer)
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "organization"
    url = f"{SETUPS}/{setup['id']}"

    more_seats = await shop.send(
        shop.staff, "PUT", url, json={"tier": "MAX", "seats": 8}
    )
    named = await shop.send(
        shop.staff,
        "PUT",
        url,
        json={"tier": "MAX", "seats": 8, "organization_name": "Acme"},
    )
    too_late = await shop.send(shop.staff, "PUT", url, json={"tier": "PRO", "seats": 1})

    assert more_seats.json()["pending"]["seats"] == 8
    # Naming it creates it: they have proved the address already.
    assert named.json()["organization_created"] is True
    assert too_late.status_code == 404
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


async def test_canceling_as_the_customer_signs_in_says_so(
    shop: Shop, monkeypatch: pytest.MonkeyPatch
) -> None:
    buyer = shop.buyer()
    setup = (await shop.saved(buyer))["pending"]
    read = customer_setup_admin._waiting

    async def read_then_they_sign_in(setup_id: str) -> Any:
        found = await read(setup_id)
        await shop.sign_in(buyer)
        return found

    monkeypatch.setattr(customer_setup_admin, "_waiting", read_then_they_sign_in)
    canceled = await shop.send(shop.staff, "DELETE", f"{SETUPS}/{setup['id']}")

    assert canceled.status_code == 409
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

    assert refused.status_code == 400
    waiting = await shop.waiting(buyer)
    assert waiting and waiting["state"] == "ended"
    assert await shop.orgs(buyer) == []
    renewed = await shop.send(
        shop.staff,
        "PUT",
        f"{SETUPS}/{setup['id']}",
        json={"tier": "PRO", "seats": 2, "organization_name": "Acme"},
    )
    assert renewed.json()["organization_created"] is True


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
    for user_id in (buyer, other):
        subject = Subject.model_construct(
            user_id=user_id, email=f"{user_id.upper()}@example.com", sole_org_ids=[]
        )
        (deletion,) = [
            planned
            for planned in database.planned_deletions(subject)
            if planned.table == "OrgCustomerSetup"
        ]
        await execute_raw_with_schema(
            f'DELETE FROM {{schema_prefix}}"OrgCustomerSetup" WHERE {deletion.condition}',
            *deletion.args,
        )

    assert await prisma.orgcustomersetup.count(where={"setByUserId": shop.staff}) == 0
    records = await prisma.auditlog.find_many(where={"actorUserId": shop.staff})
    assert {record.action for record in records} >= {
        "org_customer_setup.create",
        "org_customer_setup.claim",
        "org_access.grant",
    }
    assert "@" not in str([record.afterJson for record in records])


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
    ],
)
async def test_an_incomplete_setup_is_refused(
    shop: Shop, terms: dict[str, Any]
) -> None:
    assert (await shop.set_up(shop.buyer(), **terms)).status_code == 422
