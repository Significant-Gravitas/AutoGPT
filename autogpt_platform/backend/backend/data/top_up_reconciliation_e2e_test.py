"""A paid top-up whose credits were never activated, end to end.

An off-session top-up writes its transaction inactive, charges the card at
Stripe, then activates the transaction. Here the activation fails for good:
the database refuses it, through a trigger the test puts on that user's rows,
the way a database in trouble refuses every try. Stripe is a fake on
localhost (`top_up_reconciliation_e2e_test_support`); everything else is the
platform's own: the REST app, the database, Redis for the webhook's dedup.

What the platform owes such a payment, test by test:

1. It is reported once, naming its transaction and its payment and nothing
   about the card or the person; the reconciliation job then activates it
   exactly once, with one charge; a second run changes nothing.
2. Through every dispute its credits follow the money, as Stripe has the
   dispute when its event arrives: a chargeback for all of it closes the
   top-up without credits, one for part of it takes that part, and an inquiry
   or a won chargeback leaves the credits; nothing is ever contested, and an
   event that arrives late is ruled on as the dispute stands.
3. A chargeback landing while the job is activating it still closes it
   without credits.
4. A refund of it activates it and takes the refund back, as for any top-up.
5. The job leaves alone everything it must not activate.
6. The job finishes one whose dispute left the payment with us, with no
   webhook.
7. Older unpaid top-ups can't keep a paid one waiting.
8. A later top-up in the same run, under the same key, is finished with its
   own payment, whatever became of the first.
9. A refund or lost dispute whose delivery stopped part-way is finished by
   its redelivery, once, and the refunds team is told once.
10. A write for one payment that lands late never touches a later top-up
    that took its key.
11. An activation that stopped after claiming its top-up is finished by the
    next run, a refund or a chargeback.
12. A run out of time stops inside a customer's work; the next run goes on.
13. Newer customers that use up every run can't keep an older paid top-up
    waiting.

The stand-ins for the platform's own code are what it sends to people: the
Discord post (delivery is a gateway login with no API base to point a fake
at) and the refunds team's notice, recorded where they are sent instead.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import httpx
import pytest
import stripe
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.enums import CreditTransactionType
from prisma.models import CreditTransaction, Organization, OrgMember, User, UserBalance
from pydantic import BaseModel

from backend.api import org_rollout
from backend.api.features.billing.subscriptions import routes as webhook_routes
from backend.api.rest_api import app
from backend.data import credit, db, top_up_payment, top_up_reconciliation_run
from backend.data.credit import UsageTransactionMetadata, UserCredit, set_auto_top_up
from backend.data.model import AutoTopUpConfig, TopUpType
from backend.data.redis_client import get_redis_async
from backend.data.top_up_reconciliation import reconcile_paid_top_ups
from backend.data.top_up_reconciliation_e2e_test_support import STRIPE_KEY, FakeStripe
from backend.data.top_up_reconciliation_report import TopUpReconciliationSummary
from backend.data.user import get_or_create_user_with_status, get_user_by_id
from backend.util.json import SafeJson
from backend.util.metrics import DiscordChannel

TOP_UP = 1000
COST = 100
WEBHOOK_SECRET = "whsec_paid_top_ups_test_only"  # pragma: allowlist secret
ALERTING_LOGGER = top_up_payment.__name__


class Account(BaseModel):
    id: str
    email: str
    name: str
    customer: str


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def fake_stripe(
    server, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[FakeStripe]:
    """Stripe, faked at its API base, with credits on."""
    fake = FakeStripe()
    fake.open()
    monkeypatch.setattr(stripe, "api_key", STRIPE_KEY)
    monkeypatch.setattr(stripe, "api_base", fake.url)
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)
    monkeypatch.setattr(
        webhook_routes.settings.secrets, "stripe_webhook_secret", WEBHOOK_SECRET
    )
    try:
        yield fake
    finally:
        fake.close()


@pytest.fixture
def discord(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What the platform posts to Discord, recorded instead of sent."""
    posted: list[str] = []

    async def post(content: str, channel: DiscordChannel = DiscordChannel.PLATFORM):
        posted.append(content)
        return "Message sent"

    monkeypatch.setattr(top_up_payment, "discord_send_alert", post)
    return posted


@pytest.fixture
def refund_notices(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """The notices the refunds team is sent, as (kind, refund or dispute id),
    recorded instead of queued."""
    queued: list[tuple[str, str]] = []

    async def queue(event: Any) -> None:
        queued.append((event.data.kind, event.data.refund_request_id))

    monkeypatch.setattr(credit, "queue_notification_async", queue)
    return queued


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """The REST app, as deployed. Its overrides are put back afterwards: the
    session's test server keeps one of its own on this app."""
    previous = dict(app.dependency_overrides)
    org_rollout.install_org_rollout_boundary(app)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


# ---------------------------------------------------------------------------
# 1. Reported once, activated once
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "entry", ["saving auto top-up settings", "an automatic top-up after a spend"]
)
async def test_a_paid_top_up_left_inactive_is_reported_once_and_activated_once(
    entry: str,
    fake_stripe: FakeStripe,
    discord: list[str],
    client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.INFO, logger=ALERTING_LOGGER)
    account = await _an_account()
    try:
        if entry == "saving auto top-up settings":
            before = 0
            async with _activation_refused(account.id):
                response = await _as(
                    client,
                    account,
                    "POST",
                    "/api/credits/auto-top-up",
                    json={"threshold": 500, "amount": TOP_UP},
                )
            answered = response.status_code
        else:
            await _ready_for_an_automatic_top_up(account)
            async with _activation_refused(account.id):
                answered = await _spend(account)
            before = TOP_UP - COST
        [payment_id] = fake_stripe.payments_charged(account.customer)
        [top_up] = await _top_ups(account.id)
        failed = {
            "answered": answered,
            "charges": len(fake_stripe.charges(account.customer)),
            "the charge names": _named_by(fake_stripe, account, top_up),
            "top-up": _state(top_up, payment_id),
            "balance": await UserCredit().get_credits(account.id),
            "reports": _reports(caplog, discord, top_up.transactionKey, payment_id),
            "personal data in them": _personal_data(caplog, discord, account),
        }

        await _past_the_grace(account.id)
        mark = fake_stripe.mark()
        await reconcile_paid_top_ups()
        [reconciled] = await _top_ups(account.id)
        finished = {
            "top-up": _state(reconciled, payment_id),
            "payment stored": _stored_payment(reconciled),
            "balance": await UserCredit().get_credits(account.id),
            "balance shown": (await _as(client, account, "GET", "/api/credits")).json(),
            "charges": len(fake_stripe.charges(account.customer)),
            "written at Stripe": fake_stripe.writes_since(mark),
            "run alerts naming it": _alerts_naming(discord, top_up.transactionKey),
        }

        ledger = await _ledger(account.id)
        mark = fake_stripe.mark()
        alerts_before = len(discord)
        await reconcile_paid_top_ups()
        again = {
            "ledger unchanged": await _ledger(account.id) == ledger,
            "written at Stripe": fake_stripe.writes_since(mark),
            "new alerts naming it": _alerts_naming(
                discord[alerts_before:], top_up.transactionKey
            ),
        }
    finally:
        await _delete(account)

    assert failed == {
        "answered": 500 if entry == "saving auto top-up settings" else before,
        "charges": 1,
        "the charge names": (top_up.transactionKey, account.id, "its attempt"),
        "top-up": "inactive, keyed as the top-up",
        "balance": before,
        "reports": {"logged": ["CRITICAL"], "posted": 1, "name the payment": True},
        "personal data in them": [],
    }
    assert finished == {
        "top-up": "active, keyed by its payment",
        "payment stored": payment_id,
        "balance": before + TOP_UP,
        "balance shown": {"credits": before + TOP_UP},
        "charges": 1,
        "written at Stripe": [],
        "run alerts naming it": [payment_id],
    }
    assert again == {
        "ledger unchanged": True,
        "written at Stripe": [],
        "new alerts naming it": [],
    }


# ---------------------------------------------------------------------------
# 2. Disputes
# ---------------------------------------------------------------------------


class DisputeCase(BaseModel):
    """A dispute of a paid-but-inactive top-up, as its two events carry it."""

    created: str
    amount: int
    closed: str
    # What the account holds before the spend that starts the top-up.
    granted: int = TOP_UP
    # Stripe's status when the created event arrives, if not the event's own.
    at_stripe: str | None = None
    # The created event is delivered again, as a new event, once accepted.
    delivered_again: bool = False


DISPUTE_CASES = {
    "full chargeback": DisputeCase(
        created="needs_response", amount=TOP_UP, closed="lost", delivered_again=True
    ),
    # Nothing left after the spend, so the dispute handling's own take would
    # be refused by its balance floor and answered with evidence instead.
    "partial chargeback": DisputeCase(
        created="needs_response", amount=600, closed="lost", granted=COST
    ),
    "inquiry, closed": DisputeCase(
        created="warning_needs_response", amount=TOP_UP, closed="warning_closed"
    ),
    "inquiry, lost": DisputeCase(
        created="warning_needs_response", amount=TOP_UP, closed="lost"
    ),
    "answered by hand, won": DisputeCase(
        created="under_review", amount=TOP_UP, closed="won"
    ),
    "answered by hand, lost": DisputeCase(
        created="under_review", amount=TOP_UP, closed="lost"
    ),
    "created delivered after it was won": DisputeCase(
        created="needs_response", amount=TOP_UP, closed="won", at_stripe="won"
    ),
}


async def test_a_disputed_top_up_left_inactive_keeps_the_credits_its_payment_kept(
    fake_stripe: FakeStripe, discord: list[str], client: httpx.AsyncClient
):
    """Each dispute, end to end: its created event, a job run, its closed
    event, a job run. Where each top-up stands after every step: the credits
    follow the money. A chargeback for all of it closes the top-up without
    credits, one for part of it takes that part, and an inquiry or a won
    chargeback leaves them; nothing is ever contested. The fake holds each
    dispute as Stripe has it, and each event what its delivery carries: one
    that arrives after the dispute moved on is ruled on as it stands."""
    accounts = {case: await _an_account() for case in DISPUTE_CASES}
    try:
        payments = await _paid_but_left_inactive(
            fake_stripe, accounts, {c: d.granted for c, d in DISPUTE_CASES.items()}
        )
        disputes = {
            case: fake_stripe.dispute(payments[case], d.created, d.amount)
            for case, d in DISPUTE_CASES.items()
        }
        steps = await _dispute_steps(fake_stripe, client, accounts, payments, disputes)
    finally:
        for account in accounts.values():
            await _delete(account)

    full, part = TOP_UP - COST, COST - COST
    closed, active = "closed without credits", "active, keyed by its payment"
    inactive = "inactive, keyed as the top-up"
    accepted = {case: [f"/v1/disputes/{disputes[case]}/close"] for case in disputes}
    assert steps == {
        "full chargeback": {
            "created": (200, full, closed, []),
            "created again": (200, full, closed, []),
            "job": (full, closed, []),
            "closed": (200, full, closed, []),
            "job again": (full, closed, []),
            "at Stripe": accepted["full chargeback"],
        },
        "partial chargeback": {
            "created": (200, part + TOP_UP - 600, active, [-600]),
            "job": (part + TOP_UP - 600, active, [-600]),
            "closed": (200, part + TOP_UP - 600, active, [-600]),
            "job again": (part + TOP_UP - 600, active, [-600]),
            "at Stripe": accepted["partial chargeback"],
        },
        "inquiry, closed": {
            "created": (200, full + TOP_UP, active, []),
            "job": (full + TOP_UP, active, []),
            "closed": (200, full + TOP_UP, active, []),
            "job again": (full + TOP_UP, active, []),
            "at Stripe": accepted["inquiry, closed"],
        },
        "inquiry, lost": {
            "created": (200, full + TOP_UP, active, []),
            "job": (full + TOP_UP, active, []),
            "closed": (200, full, active, [-TOP_UP]),
            "job again": (full, active, [-TOP_UP]),
            "at Stripe": accepted["inquiry, lost"],
        },
        "answered by hand, won": {
            "created": (200, full, inactive, []),
            "job": (full, inactive, []),
            "closed": (200, full + TOP_UP, active, []),
            "job again": (full + TOP_UP, active, []),
            "at Stripe": [],
        },
        "answered by hand, lost": {
            "created": (200, full, inactive, []),
            "job": (full, inactive, []),
            "closed": (200, full, closed, []),
            "job again": (full, closed, []),
            "at Stripe": [],
        },
        "created delivered after it was won": {
            "created": (200, full + TOP_UP, active, []),
            "job": (full + TOP_UP, active, []),
            "closed": (200, full + TOP_UP, active, []),
            "job again": (full + TOP_UP, active, []),
            "at Stripe": [],
        },
    }


# ---------------------------------------------------------------------------
# 3. A dispute while the job activates
# ---------------------------------------------------------------------------


async def test_a_dispute_landing_while_the_job_activates_still_closes_it_without_credits(
    fake_stripe: FakeStripe, discord: list[str], client: httpx.AsyncClient
):
    """The order is forced: the job has read the payment as succeeded and asks
    for its charge, which the fake holds; the dispute lands and is handled;
    only then does the job hear the charge was clean, and goes on to activate."""
    account = await _an_account()
    try:
        payment_id = await _one_paid_but_left_inactive(fake_stripe, account)
        await _past_the_grace(account.id)
        fake_stripe.hold_charge_reads()
        job = asyncio.create_task(reconcile_paid_top_ups())
        try:
            held = await asyncio.to_thread(fake_stripe.wait_until_a_read_is_held)
            dispute_id = fake_stripe.dispute(payment_id)
            disputed = await _stripe_event(
                client, "charge.dispute.created", _dispute(dispute_id, payment_id)
            )
        finally:
            fake_stripe.release()
            await asyncio.wait_for(job, 120)
        outcome = {
            "the job was held at the charge": held,
            "answered": disputed.status_code,
            "dispute accepted": _dispute_writes(fake_stripe, dispute_id),
            "balance": await UserCredit().get_credits(account.id),
            "top-ups": [_state(t, payment_id) for t in await _top_ups(account.id)],
        }
    finally:
        await _delete(account)

    assert outcome == {
        "the job was held at the charge": True,
        "answered": 200,
        "dispute accepted": [f"/v1/disputes/{dispute_id}/close"],
        "balance": TOP_UP - COST,
        "top-ups": ["closed without credits"],
    }


# ---------------------------------------------------------------------------
# 4. A refund
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("refunded", [400, TOP_UP], ids=["partial", "full"])
async def test_a_refund_of_a_paid_top_up_left_inactive_activates_it_and_takes_the_refund(
    refunded: int,
    fake_stripe: FakeStripe,
    discord: list[str],
    client: httpx.AsyncClient,
):
    account = await _an_account()
    try:
        payment_id = await _one_paid_but_left_inactive(fake_stripe, account)
        refund_id = fake_stripe.refund(payment_id, refunded)
        first = await _stripe_event(
            client, "refund.created", _refund(refund_id, payment_id, refunded)
        )
        settled = {
            "answered": first.status_code,
            "balance": await UserCredit().get_credits(account.id),
            "top-ups": [_state(t, payment_id) for t in await _top_ups(account.id)],
            "refunds": await _refunds(account.id),
        }
        ledger = await _ledger(account.id)
        again = await _stripe_event(
            client, "refund.created", _refund(refund_id, payment_id, refunded)
        )
        await _past_the_grace(account.id)
        await reconcile_paid_top_ups()
        repeated = {
            "answered": again.status_code,
            "ledger unchanged": await _ledger(account.id) == ledger,
            "charges": len(fake_stripe.charges(account.customer)),
        }
    finally:
        await _delete(account)

    assert settled == {
        "answered": 200,
        "balance": TOP_UP - COST + TOP_UP - refunded,
        "top-ups": ["active, keyed by its payment"],
        "refunds": [(refund_id, -refunded)],
    }
    assert repeated == {"answered": 200, "ledger unchanged": True, "charges": 1}


# ---------------------------------------------------------------------------
# 5. What the job leaves alone
# ---------------------------------------------------------------------------


async def test_the_job_leaves_alone_every_top_up_it_must_not_activate(
    fake_stripe: FakeStripe, discord: list[str]
):
    """One account per case, each with an inactive top-up the job must not
    activate: nothing it does may add credits or write at Stripe."""
    cases = [
        "its card was declined",
        "still inside the grace",
        "its charge was refunded, no webhook yet",
        "its charge was disputed, no webhook yet",
        "its chargeback was lost, no webhook",
        "its charge reads disputed, no dispute listed",
        "its payment names another user",
        "a Checkout top-up",
    ]
    accounts = {case: await _an_account() for case in cases}
    try:
        fake_stripe.decline(accounts["its card was declined"].customer)
        payment = await _paid_but_left_inactive(
            fake_stripe,
            {c: a for c, a in accounts.items() if c != "a Checkout top-up"},
        )
        fake_stripe.refund(payment["its charge was refunded, no webhook yet"], TOP_UP)
        fake_stripe.dispute(payment["its charge was disputed, no webhook yet"])
        fake_stripe.dispute(payment["its chargeback was lost, no webhook"], "lost")
        fake_stripe.dispute(
            payment["its charge reads disputed, no dispute listed"], listed=False
        )
        fake_stripe.name_another_payer(
            payment["its payment names another user"], str(uuid4())
        )
        await _a_checkout_top_up_with_a_tagged_payment(
            fake_stripe, accounts["a Checkout top-up"]
        )
        for case, account in accounts.items():
            if case != "still inside the grace":
                await _past_the_grace(account.id)
        ledgers = {case: await _ledger(a.id) for case, a in accounts.items()}
        mark = fake_stripe.mark()
        await reconcile_paid_top_ups()
        changed = [
            case
            for case, account in accounts.items()
            if await _ledger(account.id) != ledgers[case]
        ]
        written = fake_stripe.writes_since(mark)
    finally:
        for account in accounts.values():
            await _delete(account)

    assert {"changed": changed, "written at Stripe": written} == {
        "changed": [],
        "written at Stripe": [],
    }


# ---------------------------------------------------------------------------
# 6. A dispute that left the money with us, with no webhook
# ---------------------------------------------------------------------------


async def test_the_job_finishes_a_top_up_whose_dispute_left_the_payment_with_us(
    fake_stripe: FakeStripe, discord: list[str]
):
    """A chargeback we won, a closed inquiry and an open one: the payment is
    ours, so the job activates each top-up although no webhook ever came."""
    statuses = ["won", "warning_closed", "warning_needs_response"]
    accounts = {status: await _an_account() for status in statuses}
    try:
        payments = await _paid_but_left_inactive(fake_stripe, accounts)
        for status, account in accounts.items():
            fake_stripe.dispute(payments[status], status)
            await _past_the_grace(account.id)
        mark = fake_stripe.mark()
        await reconcile_paid_top_ups()
        outcome = {
            status: (
                await UserCredit().get_credits(account.id),
                [_state(t, payments[status]) for t in await _top_ups(account.id)],
            )
            for status, account in accounts.items()
        }
        written = fake_stripe.writes_since(mark)
    finally:
        for account in accounts.values():
            await _delete(account)

    assert {"outcome": outcome, "written at Stripe": written} == {
        "outcome": {
            status: (TOP_UP - COST + TOP_UP, ["active, keyed by its payment"])
            for status in statuses
        },
        "written at Stripe": [],
    }


# ---------------------------------------------------------------------------
# 7. Old unpaid top-ups can't keep a paid one waiting
# ---------------------------------------------------------------------------


async def test_older_unpaid_top_ups_cannot_keep_a_paid_one_waiting(
    fake_stripe: FakeStripe, discord: list[str]
):
    """1,001 unpaid top-ups two days old on one account, and a newer paid one
    on another: one run of the job activates the paid one."""
    crowd, payer = await _an_account(), await _an_account()
    try:
        payment_id = await _one_paid_but_left_inactive(fake_stripe, payer)
        await _past_the_grace(payer.id)
        await _unpaid_top_ups(crowd, 1001, timedelta(days=2))
        await reconcile_paid_top_ups()
        outcome = (
            await UserCredit().get_credits(payer.id),
            [_state(t, payment_id) for t in await _top_ups(payer.id)],
        )
    finally:
        await _delete(crowd)
        await _delete(payer)

    assert outcome == (TOP_UP - COST + TOP_UP, ["active, keyed by its payment"])


# ---------------------------------------------------------------------------
# 8. A later top-up in the same run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("first", ["activated", "closed without credits"])
async def test_a_later_top_up_in_the_same_run_is_finished_whatever_became_of_the_first(
    first: str,
    fake_stripe: FakeStripe,
    discord: list[str],
    client: httpx.AsyncClient,
):
    """A run's two top-ups share their key: the first frees it once it is
    activated, or closed by a chargeback for all of it. The second is paid
    and left inactive. An event about the first payment leaves the second
    alone, and the job finishes the second with its own payment, once."""
    account = await _an_account()
    run = f"run-{uuid4()}"
    key = f"AUTO-TOP-UP-{account.id}-{run}"
    try:
        await _ready_for_an_automatic_top_up(account)
        first_payment, dispute_id = await _first_top_up(
            fake_stripe, client, account, run, first
        )
        async with _activation_refused(account.id):
            await _spend(account, TOP_UP if first == "activated" else COST, run)
        second_payment = fake_stripe.payments_charged(account.customer)[1]
        answered = await _later_event(fake_stripe, client, first_payment, dispute_id)
        [second] = await CreditTransaction.prisma().find_many(
            where={"userId": account.id, "transactionKey": key}
        )
        left_alone = (second.isActive, _attempt_of(second) is not None)
        before = await UserCredit().get_credits(account.id)
        await _past_the_grace(account.id)
        summary = await reconcile_paid_top_ups()
        ledger = await _ledger(account.id)
        await reconcile_paid_top_ups()
        outcome = {
            "later event answered": answered,
            "second left alone (active, attempt kept)": left_alone,
            "credited by the job": await UserCredit().get_credits(account.id) - before,
            "top-ups": sorted(
                _state(t, p)
                for t in await _top_ups(account.id)
                for p in (first_payment, second_payment)
                if t.transactionKey.endswith(p)
            ),
            "charges name": _charges_name(fake_stripe, account),
            "run alert names": _alerts_naming(discord, key),
            "needing attention": [
                n.payment_intent_ids
                for n in summary.needs_attention
                if n.transaction_key == key
            ],
            "second run changed": await _ledger(account.id) != ledger,
        }
    finally:
        await _delete(account)

    first_state = (
        "active, keyed by its payment"
        if first == "activated"
        else "closed without credits"
    )
    assert outcome == {
        "later event answered": 200,
        "second left alone (active, attempt kept)": (False, True),
        "credited by the job": TOP_UP,
        "top-ups": sorted([first_state, "active, keyed by its payment"]),
        "charges name": {"keys": [key, key], "attempts": 2},
        "run alert names": [second_payment],
        "needing attention": [],
        "second run changed": False,
    }


# ---------------------------------------------------------------------------
# 9. A settlement that stopped part-way
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("event", ["refund", "dispute closed"])
async def test_a_settlement_that_stopped_part_way_is_finished_by_its_redelivery(
    event: str,
    fake_stripe: FakeStripe,
    discord: list[str],
    refund_notices: list[tuple[str, str]],
    client: httpx.AsyncClient,
):
    """The first delivery activates the top-up and stops before the debit,
    keeping its claim, as a stopped process would. The same event delivered
    again finishes the debit, once, and the refunds team is told once; a
    third delivery and a job run change nothing and tell nobody again."""
    account = await _an_account()
    event_id = f"evt_{uuid4().hex}"
    try:
        payment_id = await _one_paid_but_left_inactive(fake_stripe, account)
        mark = fake_stripe.mark()
        if event == "refund":
            taken_by = fake_stripe.refund(payment_id, 400)
            kind, data = "refund.created", _refund(taken_by, payment_id, 400)
        else:
            taken_by = fake_stripe.dispute(payment_id, "lost", 400)
            kind, data = "charge.dispute.closed", _dispute(
                taken_by, payment_id, "lost", 400
            )
        async with _refunds_refused(account.id):
            stopped = await _stripe_event(client, kind, data, event_id)
        half = await _standing(account, payment_id, taken_by)
        told_when_stopped = list(refund_notices)
        # The one stand-in: a stopped process keeps its claim, while the 500
        # above released it.
        redis = await get_redis_async()
        await redis.set(webhook_routes._stripe_event_dedup_key(event_id), "1")
        again = await _stripe_event(client, kind, data, event_id)
        finished = await _standing(account, payment_id, taken_by)
        told_when_finished = list(refund_notices)
        ledger = await _ledger(account.id)
        third = await _stripe_event(client, kind, data, event_id)
        await _past_the_grace(account.id)
        await reconcile_paid_top_ups()
        outcome = {
            "stopped": (stopped.status_code, *half),
            "told when stopped": told_when_stopped,
            "delivered again": (again.status_code, *finished),
            "told when finished": told_when_finished,
            "delivered a third time": third.status_code,
            "then unchanged": await _ledger(account.id) == ledger,
            "told in all": list(refund_notices),
            "written at Stripe": fake_stripe.writes_since(mark),
        }
    finally:
        await (await get_redis_async()).delete(
            webhook_routes._stripe_event_dedup_key(event_id)
        )
        await _delete(account)

    active = "active, keyed by its payment"
    assert outcome == {
        "stopped": (500, TOP_UP - COST + TOP_UP, active, []),
        "told when stopped": [],
        "delivered again": (200, TOP_UP - COST + TOP_UP - 400, active, [-400]),
        "told when finished": [("processed", taken_by)],
        "delivered a third time": 200,
        "then unchanged": True,
        "told in all": [("processed", taken_by)],
        "written at Stripe": [],
    }


# ---------------------------------------------------------------------------
# 10. A late write for one payment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("late", ["the job's activation", "a dispute's close"])
async def test_a_late_write_for_one_payment_never_touches_the_top_up_that_took_its_key(
    late: str,
    fake_stripe: FakeStripe,
    discord: list[str],
    client: httpx.AsyncClient,
):
    """A run's first top-up is paid and left inactive. A write for its payment
    is held at Stripe while the first top-up is settled another way and the
    run's next top-up takes its key, paid and left inactive too. The held
    write lands and leaves the second top-up alone; the job then finishes the
    second with its own payment, once."""
    account = await _an_account()
    run = f"run-{uuid4()}"
    key = f"AUTO-TOP-UP-{account.id}-{run}"
    try:
        await _ready_for_an_automatic_top_up(account)
        async with _activation_refused(account.id):
            await _spend(account, run=run)
        [first] = fake_stripe.payments_charged(account.customer)
        await _past_the_grace(account.id)
        force = (
            _a_chargeback_while_the_job_is_held
            if late == "the job's activation"
            else _a_refund_while_a_close_is_held
        )
        landed = await force(fake_stripe, client, account, run, first)
        landed["second top-up left alone"] = await _left_alone(
            fake_stripe, account, key
        )
        landed["first top-up"] = [
            _state(t, first)
            for t in await _top_ups(account.id)
            if t.transactionKey.endswith(first)
        ]
        landed["taken back"] = sorted(c for _, c in await _refunds(account.id))
        second = fake_stripe.payments_charged(account.customer)[1]
        before = await UserCredit().get_credits(account.id)
        await _past_the_grace(account.id)
        await reconcile_paid_top_ups()
        outcome = {
            "when the late write landed": landed,
            "keyed by the second payment at the end": [
                (_state(t, second), _stored_payment(t))
                for t in await _top_ups(account.id)
                if t.transactionKey == second
            ],
            "credited by the job": await UserCredit().get_credits(account.id) - before,
            "charges name": _charges_name(fake_stripe, account),
        }
    finally:
        await _delete(account)

    if late == "the job's activation":
        first_end, answered, taken = "closed without credits", [200], []
    else:
        first_end, answered = "active, keyed by its payment", [200, 200]
        taken = [-TOP_UP, -400]
    assert outcome == {
        "when the late write landed": {
            "held": True,
            "events answered": answered,
            "second top-up left alone": (True, True),
            "first top-up": [first_end],
            "taken back": taken,
        },
        "keyed by the second payment at the end": [
            ("active, keyed by its payment", second)
        ],
        "credited by the job": TOP_UP,
        "charges name": {"keys": [key, key], "attempts": 2},
    }


# ---------------------------------------------------------------------------
# 11. An activation that stopped after its claim
# ---------------------------------------------------------------------------


FINISHERS = ["the next run", "a refund", "a full chargeback"]


async def test_an_activation_that_stopped_after_its_claim_is_finished(
    fake_stripe: FakeStripe, discord: list[str], client: httpx.AsyncClient
):
    """The job claims each paid top-up for its payment, and the database then
    refuses the activation: each is left inactive, keyed by its payment. The
    next run, a refund or a chargeback for all of it finishes it, once; a
    run after that changes nothing."""
    accounts = {finisher: await _an_account() for finisher in FINISHERS}
    try:
        payments = await _paid_but_left_inactive(fake_stripe, accounts)
        keys = {
            f: (await _top_ups(a.id))[0].transactionKey for f, a in accounts.items()
        }
        for account in accounts.values():
            await _past_the_grace(account.id)
        before = {f: await UserCredit().get_credits(a.id) for f, a in accounts.items()}
        async with _activation_refused(*(a.id for a in accounts.values())):
            cut = await reconcile_paid_top_ups()
        left = {
            f: [_state(t, payments[f]) for t in await _top_ups(a.id)]
            for f, a in accounts.items()
        }
        refund_id = fake_stripe.refund(payments["a refund"], 400)
        dispute_id = fake_stripe.dispute(payments["a full chargeback"])
        answered = [
            (await _stripe_event(client, kind, data)).status_code
            for kind, data in [
                ("refund.created", _refund(refund_id, payments["a refund"], 400)),
                (
                    "charge.dispute.created",
                    _dispute(dispute_id, payments["a full chargeback"]),
                ),
            ]
        ]
        posted = len(discord)
        await reconcile_paid_top_ups()
        finished = {
            f: (
                await UserCredit().get_credits(a.id) - before[f],
                [_state(t, payments[f]) for t in await _top_ups(a.id)],
                await _refunds(a.id),
            )
            for f, a in accounts.items()
        }
        ledgers = {f: await _ledger(a.id) for f, a in accounts.items()}
        await reconcile_paid_top_ups()
        outcome = {
            "the cut run had errors": cut.errors >= len(FINISHERS),
            "left": left,
            "events answered": answered,
            "finished": finished,
            "run alert names": _alerts_naming(discord[posted:], keys["the next run"]),
            "dispute accepted": _dispute_writes(fake_stripe, dispute_id),
            "changed by another run": [
                f for f, a in accounts.items() if await _ledger(a.id) != ledgers[f]
            ],
        }
    finally:
        for account in accounts.values():
            await _delete(account)

    active = "active, keyed by its payment"
    assert outcome == {
        "the cut run had errors": True,
        "left": {f: ["inactive, claimed by its payment"] for f in FINISHERS},
        "events answered": [200, 200],
        "finished": {
            "the next run": (TOP_UP, [active], []),
            "a refund": (TOP_UP - 400, [active], [(refund_id, -400)]),
            "a full chargeback": (0, ["closed without credits"], []),
        },
        "run alert names": [payments["the next run"]],
        "dispute accepted": [f"/v1/disputes/{dispute_id}/close"],
        "changed by another run": [],
    }


# ---------------------------------------------------------------------------
# 12. A run out of time
# ---------------------------------------------------------------------------


async def test_a_run_out_of_time_stops_inside_a_customer_and_the_next_run_goes_on(
    fake_stripe: FakeStripe, discord: list[str]
):
    """One account with two paid top-ups left inactive, from two runs. With
    no time to spare, a run of the job does one unit of work: the run that
    reaches the account finishes one top-up, stops before the other without
    calling it an error, and says the account was not reached; a later run
    finishes the other, once."""
    account = await _an_account()
    try:
        await _ready_for_an_automatic_top_up(account)
        async with _activation_refused(account.id):
            await _spend(account)
            await _spend(account)
        payments = fake_stripe.payments_charged(account.customer)
        await _past_the_grace(account.id)
        before = await UserCredit().get_credits(account.id)
        cut = (await _runs_with_no_time(account.id, active=1))[-1]
        at_the_cut = await _states(account.id, payments)
        said = discord[-1] if discord else ""
        await _runs_with_no_time(account.id, active=2)
        outcome = {
            "at the cut": at_the_cut,
            "the cut run": {
                "left some unreached": cut.not_reached >= 1,
                "errors": cut.errors,
                "said so": "not reached this run" in said,
            },
            "at the end": await _states(account.id, payments),
            "credited": await UserCredit().get_credits(account.id) - before,
            "charges": len(fake_stripe.charges(account.customer)),
        }
    finally:
        await _delete(account)
        await _forget_where_the_job_stopped()

    assert outcome == {
        "at the cut": ["active, keyed by its payment", "inactive, keyed as the top-up"],
        "the cut run": {"left some unreached": True, "errors": 0, "said so": True},
        "at the end": ["active, keyed by its payment"] * 2,
        "credited": 2 * TOP_UP,
        "charges": 2,
    }


# ---------------------------------------------------------------------------
# 13. Newer customers can't keep an older paid top-up waiting
# ---------------------------------------------------------------------------


async def test_newer_customers_using_up_every_run_cannot_keep_an_older_paid_top_up_waiting(
    fake_stripe: FakeStripe, discord: list[str]
):
    """A newer customer has two top-ups that stay candidates on every run,
    never paid; an older one has a paid top-up left inactive. With no time to
    spare, each run stops inside the newer customer's work, and the next one
    starts past it: the older paid top-up is finished, once."""
    crowd, payer = await _an_account(), await _an_account()
    try:
        payment_id = await _one_paid_but_left_inactive(fake_stripe, payer)
        await _past_the_grace(payer.id)
        await _past_the_grace(payer.id)
        await _unpaid_top_ups(crowd, 2, timedelta(hours=1))
        crowd_ledger = await _ledger(crowd.id)
        before = await UserCredit().get_credits(payer.id)
        mark = fake_stripe.mark()
        await _runs_with_no_time(payer.id, active=1)
        outcome = {
            "payer": (
                [_state(t, payment_id) for t in await _top_ups(payer.id)],
                await UserCredit().get_credits(payer.id) - before,
            ),
            "crowd unchanged": await _ledger(crowd.id) == crowd_ledger,
            "written at Stripe": fake_stripe.writes_since(mark),
        }
    finally:
        await _delete(crowd)
        await _delete(payer)
        await _forget_where_the_job_stopped()

    assert outcome == {
        "payer": (["active, keyed by its payment"], TOP_UP),
        "crowd unchanged": True,
        "written at Stripe": [],
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _an_account() -> Account:
    """A signed-up account with a Stripe customer."""
    user_id = str(uuid4())
    email = f"paid-top-up-{user_id[:8]}@example.com"
    name = f"Payer {user_id[:6]}"
    await get_or_create_user_with_status(
        {"sub": user_id, "email": email, "user_metadata": {"name": name}}
    )
    customer = f"cus_{user_id.replace('-', '')[:24]}"
    await User.prisma().update(
        where={"id": user_id}, data={"stripeCustomerId": customer}
    )
    get_user_by_id.cache_delete(user_id)
    return Account(id=user_id, email=email, name=name, customer=customer)


async def _ready_for_an_automatic_top_up(
    account: Account, granted: int = TOP_UP
) -> None:
    """*granted* credits to spend, and an automatic top-up of `TOP_UP` that a
    spend of `COST` starts."""
    await UserCredit().grant_credits(account.id, granted, "Credits to spend")
    await set_auto_top_up(account.id, AutoTopUpConfig(threshold=TOP_UP, amount=TOP_UP))


async def _spend(account: Account, cost: int = COST, run: str | None = None) -> int:
    """A spend in a run (a new one unless *run* names it), as the executor
    makes it; what it came to."""
    return await UserCredit().spend_credits(
        account.id,
        cost,
        UsageTransactionMetadata(
            graph_exec_id=run or f"run-{uuid4()}", graph_id="graph", reason="A spend"
        ),
    )


async def _paid_but_left_inactive(
    fake: FakeStripe,
    accounts: dict[str, Account],
    granted: dict[str, int] | None = None,
) -> dict[str, str]:
    """For each account, an automatic top-up whose card was charged and whose
    activation the database refused, all at once; the database is then back.
    Each account's payment, by the same key."""
    for key, account in accounts.items():
        await _ready_for_an_automatic_top_up(account, (granted or {}).get(key, TOP_UP))
    async with _activation_refused(*(a.id for a in accounts.values())):
        await asyncio.gather(*(_spend(a) for a in accounts.values()))
    return {key: fake.payments_charged(a.customer)[0] for key, a in accounts.items()}


async def _first_top_up(
    fake: FakeStripe,
    client: httpx.AsyncClient,
    account: Account,
    run: str,
    first: str,
) -> tuple[str, str | None]:
    """The run's first top-up: "activated" as usual, or paid, left inactive
    and closed without credits by a chargeback for all of it. Its payment, and
    that chargeback."""
    if first == "activated":
        await _spend(account, run=run)
    else:
        async with _activation_refused(account.id):
            await _spend(account, run=run)
    [payment_id] = fake.payments_charged(account.customer)
    if first == "activated":
        return payment_id, None
    dispute_id = fake.dispute(payment_id)
    await _stripe_event(
        client, "charge.dispute.created", _dispute(dispute_id, payment_id)
    )
    return payment_id, dispute_id


async def _later_event(
    fake: FakeStripe, client: httpx.AsyncClient, payment_id: str, dispute_id: str | None
) -> int:
    """An event about the run's first payment, after the second top-up: a
    refund of part of an activated one, or the chargeback's loss."""
    if dispute_id is None:
        refund_id = fake.refund(payment_id, 400)
        data = _refund(refund_id, payment_id, 400)
        return (await _stripe_event(client, "refund.created", data)).status_code
    fake.set_dispute_status(dispute_id, "lost")
    data = _dispute(dispute_id, payment_id, "lost")
    return (await _stripe_event(client, "charge.dispute.closed", data)).status_code


def _charges_name(fake: FakeStripe, account: Account) -> dict[str, Any]:
    """The keys *account*'s charges name, and how many attempts they name."""
    charges = fake.charges(account.customer)
    return {
        "keys": [c.fields.get("metadata[credit_transaction_key]") for c in charges],
        "attempts": len({c.fields.get("metadata[top_up_attempt_id]") for c in charges}),
    }


async def _one_paid_but_left_inactive(fake: FakeStripe, account: Account) -> str:
    return (await _paid_but_left_inactive(fake, {account.id: account}))[account.id]


async def _unpaid_top_ups(account: Account, count: int, age: timedelta) -> None:
    """*count* automatic top-ups of *account*, *age* old, that never got paid:
    inactive, as a declined card leaves each."""
    created = datetime.now(timezone.utc) - age
    await CreditTransaction.prisma().create_many(
        data=[
            {
                "transactionKey": f"AUTO-TOP-UP-{account.id}-run-{run}",
                "userId": account.id,
                "amount": TOP_UP,
                "type": CreditTransactionType.TOP_UP,
                "isActive": False,
                "runningBalance": 0,
                "createdAt": created,
                "metadata": SafeJson({"reason": "Auto top up"}),
            }
            for run in range(count)
        ]
    )


async def _a_chargeback_while_the_job_is_held(
    fake: FakeStripe,
    client: httpx.AsyncClient,
    account: Account,
    run: str,
    payment_id: str,
) -> dict[str, Any]:
    """The job reads *payment_id* as succeeded and is held at its charge
    read. Meanwhile a chargeback for all of it closes the run's first top-up,
    and the run's next spend starts a second top-up, paid and left inactive.
    Then the job goes on to its activation."""
    fake.hold_charge_reads()
    job = asyncio.create_task(reconcile_paid_top_ups())
    try:
        held = await asyncio.to_thread(fake.wait_until_a_read_is_held)
        dispute_id = fake.dispute(payment_id)
        answered = await _stripe_event(
            client, "charge.dispute.created", _dispute(dispute_id, payment_id)
        )
        async with _activation_refused(account.id):
            await _spend(account, run=run)
    finally:
        fake.release()
        await asyncio.wait_for(job, 120)
    return {"held": held, "events answered": [answered.status_code]}


async def _a_refund_while_a_close_is_held(
    fake: FakeStripe,
    client: httpx.AsyncClient,
    account: Account,
    run: str,
    payment_id: str,
) -> dict[str, Any]:
    """A lost chargeback for all of *payment_id* reads the run's first
    top-up, still inactive, and is held at its read of the dispute. Meanwhile
    a refund activates that top-up, and the run's next spend starts a second
    top-up, paid and left inactive. Then the chargeback's event goes on."""
    dispute_id = fake.dispute(payment_id, "lost")
    fake.hold_dispute_reads()
    late = asyncio.create_task(
        _stripe_event(
            client, "charge.dispute.closed", _dispute(dispute_id, payment_id, "lost")
        )
    )
    try:
        held = await asyncio.to_thread(fake.wait_until_a_read_is_held)
        refund_id = fake.refund(payment_id, 400)
        refunded = await _stripe_event(
            client, "refund.created", _refund(refund_id, payment_id, 400)
        )
        # From 1,500 to under the threshold: the run's next top-up starts.
        async with _activation_refused(account.id):
            await _spend(account, TOP_UP - 400, run)
    finally:
        fake.release()
        landed = await asyncio.wait_for(late, 120)
    return {
        "held": held,
        "events answered": [refunded.status_code, landed.status_code],
    }


async def _left_alone(
    fake: FakeStripe, account: Account, key: str
) -> tuple[bool, bool]:
    """Whether the top-up under *key* is still inactive there, and whether it
    is the one the account's second charge paid for (by its attempt)."""
    top_up = await CreditTransaction.prisma().find_first(
        where={"userId": account.id, "transactionKey": key}
    )
    charge = fake.charges(account.customer)[1]
    attempt = charge.fields.get("metadata[top_up_attempt_id]")
    return (
        top_up is not None and not top_up.isActive,
        top_up is not None and _attempt_of(top_up) == attempt,
    )


async def _runs_with_no_time(
    user_id: str, active: int
) -> list[TopUpReconciliationSummary]:
    """Runs of the job with no time to spare, so each does one unit of work,
    until *user_id* has *active* active top-ups: at most two more than the
    first run left unreached, within which every customer is reached."""
    runs = [await reconcile_paid_top_ups(budget_seconds=0)]
    while len(runs) < runs[0].not_reached + 2 and (
        len([t for t in await _top_ups(user_id) if t.isActive]) < active
    ):
        runs.append(await reconcile_paid_top_ups(budget_seconds=0))
    return runs


async def _states(user_id: str, payments: list[str]) -> list[str]:
    """Each of *user_id*'s top-ups' state, against the payment it is keyed
    by, if any."""
    return sorted(
        _state(t, next((p for p in payments if t.transactionKey.endswith(p)), ""))
        for t in await _top_ups(user_id)
    )


async def _forget_where_the_job_stopped() -> None:
    """A run cut short leaves where it stopped for the next run; the tests
    after this one start from the top."""
    await (await get_redis_async()).delete(top_up_reconciliation_run.RESUME_KEY)


async def _dispute_steps(
    fake: FakeStripe,
    client: httpx.AsyncClient,
    accounts: dict[str, Account],
    payments: dict[str, str],
    disputes: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Each case's dispute (`DISPUTE_CASES`) step by step, and where its
    top-up stands after each step: answered, balance, top-up, credits taken.
    Stripe has each dispute as the case says before each event arrives."""
    steps: dict[str, dict[str, Any]] = {case: {} for case in DISPUTE_CASES}

    async def event(case: str, kind: str, status: str) -> tuple[Any, ...]:
        data = _dispute(
            disputes[case], payments[case], status, DISPUTE_CASES[case].amount
        )
        answer = await _stripe_event(client, kind, data)
        return (answer.status_code, *await stand(case))

    async def stand(case: str) -> tuple[Any, ...]:
        return await _standing(accounts[case], payments[case], disputes[case])

    for case, dispute in DISPUTE_CASES.items():
        fake.set_dispute_status(disputes[case], dispute.at_stripe or dispute.created)
        steps[case]["created"] = await event(
            case, "charge.dispute.created", dispute.created
        )
        if dispute.delivered_again:
            steps[case]["created again"] = await event(
                case, "charge.dispute.created", dispute.created
            )
    for account in accounts.values():
        await _past_the_grace(account.id)
    await reconcile_paid_top_ups()
    for case in DISPUTE_CASES:
        steps[case]["job"] = await stand(case)
    for case, dispute in DISPUTE_CASES.items():
        fake.set_dispute_status(disputes[case], dispute.closed)
        steps[case]["closed"] = await event(
            case, "charge.dispute.closed", dispute.closed
        )
    await reconcile_paid_top_ups()
    for case in DISPUTE_CASES:
        steps[case]["job again"] = await stand(case)
        steps[case]["at Stripe"] = _dispute_writes(fake, disputes[case])
    return steps


async def _standing(
    account: Account, payment_id: str, dispute_id: str
) -> tuple[int, str, list[Any]]:
    """The balance, the top-up's state, and the credits taken back: by the
    dispute (its amount), or under any other key (named)."""
    [top_up] = await _top_ups(account.id)
    refunds = await CreditTransaction.prisma().find_many(
        where={"userId": account.id, "type": CreditTransactionType.REFUND}
    )
    return (
        await UserCredit().get_credits(account.id),
        _state(top_up, payment_id),
        [
            (
                r.amount
                if r.transactionKey == dispute_id
                else f"{r.transactionKey}: {r.amount}"
            )
            for r in refunds
        ],
    )


async def _a_checkout_top_up_with_a_tagged_payment(
    fake: FakeStripe, account: Account
) -> None:
    """A Checkout top-up as `top_up_intent` writes it, keyed by its session,
    and a succeeded payment whose metadata names it, attempt and all: only the
    exclusion of Checkout top-ups keeps the job from activating it."""
    key, attempt = f"cs_test_{uuid4().hex}", str(uuid4())
    await CreditTransaction.prisma().create(
        data={
            "transactionKey": key,
            "userId": account.id,
            "amount": TOP_UP,
            "type": CreditTransactionType.TOP_UP,
            "isActive": False,
            "runningBalance": 0,
            "metadata": SafeJson(
                {
                    "reason": "Checkout",
                    top_up_payment.ATTEMPT_ID_METADATA: attempt,
                }
            ),
        }
    )
    fake.add_payment(
        account.customer,
        TOP_UP,
        top_up_payment.top_up_payment_metadata(
            key, account.id, TopUpType.UNCATEGORIZED, attempt
        ),
    )


def _activation_refused(*user_ids: str):
    """The database refuses to activate any transaction of *user_ids*, as one
    in trouble refuses every try; on leaving, it is back."""
    return _database_refuses(
        "UPDATE", 'NEW."isActive" AND NOT OLD."isActive"', user_ids
    )


def _refunds_refused(*user_ids: str):
    """The database refuses to write any REFUND transaction of *user_ids*: a
    delivery stops between a top-up's activation and its debit."""
    return _database_refuses("INSERT", "NEW.\"type\" = 'REFUND'", user_ids)


@asynccontextmanager
async def _database_refuses(
    statement: str, condition: str, user_ids: tuple[str, ...]
) -> AsyncIterator[None]:
    """A trigger refusing *statement* on *user_ids*' transactions where
    *condition* holds. It and its function are named for this use alone, so
    tests running at once don't replace each other's."""
    name = f"refuse_{statement.lower()}_{uuid4().hex[:12]}"
    users = ", ".join(f"'{user_id}'" for user_id in user_ids)
    await db.execute_raw_with_schema(
        f'CREATE FUNCTION {{schema_prefix}}"{name}"() RETURNS trigger'
        " LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION"
        " 'the database refused the write'; END $$"
    )
    try:
        await db.execute_raw_with_schema(
            f'CREATE TRIGGER "{name}" BEFORE {statement} ON'
            ' {schema_prefix}"CreditTransaction" FOR EACH ROW WHEN'
            f' ({condition} AND NEW."userId" IN ({users}))'
            f' EXECUTE FUNCTION {{schema_prefix}}"{name}"()'
        )
        yield
    finally:
        await db.execute_raw_with_schema(
            f'DROP TRIGGER IF EXISTS "{name}" ON {{schema_prefix}}"CreditTransaction"'
        )
        await db.execute_raw_with_schema(
            f'DROP FUNCTION IF EXISTS {{schema_prefix}}"{name}"()'
        )


async def _past_the_grace(user_id: str) -> None:
    """An hour passes for *user_id*'s inactive transactions."""
    await db.execute_raw_with_schema(
        'UPDATE {schema_prefix}"CreditTransaction"'
        ' SET "createdAt" = "createdAt" - interval \'1 hour\''
        ' WHERE "userId" = $1 AND "isActive" = false',
        user_id,
    )


async def _as(
    client: httpx.AsyncClient, account: Account, method: str, url: str, **kwargs: Any
) -> httpx.Response:
    """A request signed in as *account*."""
    payload = {"sub": account.id, "role": "user", "email": account.email}
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_user_id] = lambda: account.id
    return await client.request(method, url, **kwargs)


async def _stripe_event(
    client: httpx.AsyncClient,
    event_type: str,
    data_object: dict[str, Any],
    event_id: str | None = None,
) -> httpx.Response:
    """A Stripe event, signed as Stripe signs it, to the platform's webhook: a
    new one, unless *event_id* names one delivered before."""
    payload = json.dumps(
        {
            "id": event_id or f"evt_{uuid4().hex}",
            "object": "event",
            "type": event_type,
            "data": {"object": data_object},
        }
    )
    timestamp = int(time.time())
    signature = hmac.new(
        WEBHOOK_SECRET.encode(), f"{timestamp}.{payload}".encode(), hashlib.sha256
    ).hexdigest()
    return await client.post(
        "/api/credits/stripe_webhook",
        content=payload,
        headers={"stripe-signature": f"t={timestamp},v1={signature}"},
    )


def _dispute(
    dispute_id: str,
    payment_id: str,
    status: str = "needs_response",
    amount: int = TOP_UP,
) -> dict[str, Any]:
    return {
        "id": dispute_id,
        "object": "dispute",
        "amount": amount,
        "currency": "usd",
        "status": status,
        "reason": "product_not_received",
        "payment_intent": payment_id,
    }


def _refund(refund_id: str, payment_id: str, cents: int) -> dict[str, Any]:
    return {
        "id": refund_id,
        "object": "refund",
        "amount": cents,
        "currency": "usd",
        "status": "succeeded",
        "reason": "requested_by_customer",
        "payment_intent": payment_id,
    }


def _dispute_writes(fake: FakeStripe, dispute_id: str) -> list[str]:
    return [
        r.path
        for r in fake.writes_since(0)
        if r.path.startswith(f"/v1/disputes/{dispute_id}")
    ]


def _named_by(
    fake: FakeStripe, account: Account, top_up: CreditTransaction
) -> tuple[str | None, str | None, str]:
    """The transaction, the user and the attempt the charge's metadata names:
    "its attempt" when the id is the one *top_up* was written with."""
    [charge] = fake.charges(account.customer)
    attempt = charge.fields.get("metadata[top_up_attempt_id]")
    return (
        charge.fields.get("metadata[credit_transaction_key]"),
        charge.fields.get("metadata[user_id]"),
        "its attempt" if attempt and attempt == _attempt_of(top_up) else f"{attempt}",
    )


def _attempt_of(top_up: CreditTransaction) -> str | None:
    """The attempt id *top_up* was written with, while it is inactive."""
    metadata = top_up.metadata if isinstance(top_up.metadata, dict) else {}
    attempt = metadata.get(top_up_payment.ATTEMPT_ID_METADATA)
    return attempt if isinstance(attempt, str) else None


def _state(top_up: CreditTransaction, payment_id: str) -> str:
    if top_up.isActive and top_up.transactionKey == payment_id:
        return "active, keyed by its payment"
    if not top_up.isActive and top_up.transactionKey == payment_id:
        return "inactive, claimed by its payment"
    if not top_up.isActive and top_up.transactionKey == (
        top_up_payment.never_activated_key(payment_id)
    ):
        return "closed without credits"
    if not top_up.isActive and top_up.transactionKey != payment_id:
        return "inactive, keyed as the top-up"
    return f"active: {top_up.isActive}, keyed {top_up.transactionKey}"


def _stored_payment(top_up: CreditTransaction) -> str | None:
    """The id of the payment an activation stored with *top_up*, if any."""
    metadata = top_up.metadata if isinstance(top_up.metadata, dict) else {}
    payment = metadata.get("payment_intent")
    return payment.get("id") if isinstance(payment, dict) else None


def _reports(
    caplog: pytest.LogCaptureFixture, discord: list[str], key: str, payment_id: str
) -> dict[str, Any]:
    """The reports naming the transaction *key*: logged and posted."""
    logged = [
        r for r in caplog.records if r.name == ALERTING_LOGGER and key in r.getMessage()
    ]
    posted = [m for m in discord if key in m]
    return {
        "logged": [r.levelname for r in logged],
        "posted": len(posted),
        "name the payment": all(
            payment_id in text for text in [*(r.getMessage() for r in logged), *posted]
        ),
    }


def _personal_data(
    caplog: pytest.LogCaptureFixture, discord: list[str], account: Account
) -> list[str]:
    """Anything about the person or the card found in what was reported."""
    reported = [r.getMessage() for r in caplog.records if r.name == ALERTING_LOGGER]
    reported += discord
    return [
        marker
        for marker in (account.email, account.name, account.customer, "pm_", "4242")
        if any(marker in text for text in reported)
    ]


def _alerts_naming(posted: list[str], key: str) -> list[str]:
    """The payments named beside *key* in the run alerts posted."""
    return [
        line.split("paid by `")[1].split("`")[0]
        for message in posted
        for line in message.splitlines()
        if f"`{key}` paid by" in line
    ]


async def _top_ups(user_id: str) -> list[CreditTransaction]:
    return await CreditTransaction.prisma().find_many(
        where={"userId": user_id, "type": CreditTransactionType.TOP_UP},
        order={"createdAt": "asc"},
    )


async def _refunds(user_id: str) -> list[tuple[str, int]]:
    return [
        (r.transactionKey, r.amount)
        for r in await CreditTransaction.prisma().find_many(
            where={"userId": user_id, "type": CreditTransactionType.REFUND}
        )
    ]


async def _ledger(user_id: str) -> list[tuple[str, int, bool]]:
    """*user_id*'s transactions, in a fixed order: a top-up closed without
    credits is named by its key, the others by their type and key."""
    rows = await CreditTransaction.prisma().find_many(where={"userId": user_id})
    return sorted(
        (
            (
                f"TOP_UP closed: {r.transactionKey}"
                if r.transactionKey.startswith(
                    top_up_payment.NEVER_ACTIVATED_KEY_PREFIX
                )
                else str(r.type)
            ),
            r.amount,
            r.isActive,
        )
        for r in rows
    )


async def _delete(account: Account) -> None:
    """The account, with its transactions, balance and organizations."""
    orgs = [
        member.orgId
        for member in await OrgMember.prisma().find_many(where={"userId": account.id})
    ]
    await CreditTransaction.prisma().delete_many(where={"userId": account.id})
    await UserBalance.prisma().delete_many(where={"userId": account.id})
    await User.prisma().delete_many(where={"id": account.id})
    await Organization.prisma().delete_many(where={"id": {"in": orgs}})
