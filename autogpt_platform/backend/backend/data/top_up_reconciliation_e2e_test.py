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
   or a won chargeback leaves the credits; nothing is ever contested, an
   event that arrives late is ruled on as the dispute stands, and the refunds
   team is told once of each dispute that took credits. One won after its
   credits were taken is reported for a person.
3. A chargeback landing while the job is activating it still closes it
   without credits.
4. A refund of it activates it and takes the refund back, as for any top-up.
5. The job leaves alone everything it must not activate, a Checkout top-up
   beside a paid one it finishes included, and names for a person each
   top-up whose payment it can't settle on its own.
6. The job finishes one whose dispute left the payment with us, with no
   webhook.
7. Older unpaid top-ups can't keep a paid one waiting.
8. A later top-up in the same run, under the same key, is finished with its
   own payment, whatever became of the first.
9. A refund or lost dispute whose delivery stopped part-way, or whose notice
   failed, is finished by its redelivery, once, and the refunds team is told
   once.
10. A write for one payment that lands late never touches a later top-up
    that took its key.
11. Nor does the top-up's own activation, when Stripe's answer to its charge
    comes late.
12. A run out of time stops inside a customer's work, says which top-ups a
    person must see to, and the next run goes on.
13. Newer customers that use up every run can't keep an older paid top-up
    waiting, and a run that only ran out of time is a warning.
14. A run that runs out of time while listing a customer's payments leaves
    that customer's top-ups to the next run.
15. A customer's payments are judged only once every page of them is listed.
16. A refund or chargeback of an erased account's paid top-up closes it
    without credits.
17. A chargeback for part of a payment takes nothing once a close won.
18. A run whose first customer's last page of payments ends late still
    finishes one top-up, and hands the others on.
19. A partial chargeback's take that lands after its won close is reported
    for a person.
20. A top-up that charged nothing (its card declined, or no card) is no work
    for the job, nor is one written before top-ups carried an attempt id: a
    dead card's declines can't keep a paid top-up waiting, and nothing is
    listed for them again. One whose charge was still processing when it gave
    up is finished once the charge goes through.
21. A top-up the job can't settle on its own (its customer has more payments
    than a run lists, or two payments name it) is named for a person once,
    which is no failure; later runs leave it to that person, listing nothing
    and alerting nothing about it.
22. A run cut short whose stopping place Redis won't keep doesn't promise
    that the next run starts there.
23. A run with a backlog alerts in one message Discord takes: what needs a
    person first, and how many more lines the log holds.

The stand-ins for the platform's own code are what it sends to people: the
Discord post (delivery is a gateway login with no API base to point a fake
at) and the refunds team's notice, recorded where they are sent instead, in
every test. Test 22 also has Redis refuse one write, answered as a full Redis
answers it. The Redis keys a test's events leave are removed when it ends.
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
from prisma.errors import DataError
from prisma.models import CreditTransaction, Organization, OrgMember, User, UserBalance
from pydantic import BaseModel
from redis.exceptions import ResponseError as RedisResponseError

from backend.api import org_rollout
from backend.api.features.billing.subscriptions import routes as webhook_routes
from backend.api.rest_api import app
from backend.data import (
    credit,
    db,
    refund_notice,
    top_up_payment,
    top_up_reconciliation_run,
)
from backend.data.account_erasure.database import delete_rows
from backend.data.account_erasure.preflight import load_subject
from backend.data.credit import UsageTransactionMetadata, UserCredit, set_auto_top_up
from backend.data.model import AutoTopUpConfig, TopUpType
from backend.data.redis_client import get_redis_async
from backend.data.top_up_candidates import (
    GRACE_MINUTES,
    WINDOW_DAYS,
    Window,
    users_newest_first,
)
from backend.data.top_up_reconciliation import (
    reconcile_paid_top_ups,
    run_top_up_reconciliation,
)
from backend.data.top_up_reconciliation_e2e_test_support import (
    STRIPE_KEY,
    FakeStripe,
    RefundNotices,
)
from backend.data.top_up_reconciliation_report import TopUpReconciliationSummary
from backend.data.user import get_or_create_user_with_status, get_user_by_id
from backend.util.json import SafeJson
from backend.util.metrics import DiscordChannel

TOP_UP = 1000
COST = 100
WEBHOOK_SECRET = "whsec_paid_top_ups_test_only"  # pragma: allowlist secret
ALERTING_LOGGER = top_up_payment.__name__
JOB_LOGGER = "backend.data.top_up_reconciliation"
REPORT_LOGGER = "backend.data.top_up_reconciliation_report"
CREDIT_LOGGER = credit.__name__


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


@pytest.fixture(autouse=True)
def refund_notices(monkeypatch: pytest.MonkeyPatch) -> RefundNotices:
    """The notices the refunds team is sent, recorded instead of queued, in
    every test, so none reaches the session's real queue."""
    notices = RefundNotices()
    monkeypatch.setattr(credit, "queue_notification_async", notices.queue)
    return notices


# What each test's Stripe events leave in Redis, removed when it ends: the
# webhook's claim of each event, and the refunds team's notice marker of each
# refund or dispute.
_EVENTS_SENT: list[str] = []
_REQUESTS_SETTLED: list[str] = []


@pytest.fixture(autouse=True)
async def leaves_no_redis_keys() -> AsyncIterator[None]:
    yield
    keys = [webhook_routes._stripe_event_dedup_key(e) for e in _EVENTS_SENT] + [
        refund_notice.NOTICE_KEY.format(request_id=r) for r in _REQUESTS_SETTLED
    ]
    _EVENTS_SENT.clear()
    _REQUESTS_SETTLED.clear()
    if keys:
        await (await get_redis_async()).delete(*keys)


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
            "personal data in them": _personal_data(
                caplog, discord, account, payment_id, top_up.transactionKey
            ),
        }

        await _past_the_grace(account.id)
        mark = fake_stripe.mark()
        # As the scheduler starts it: no budget in, no summary out.
        ran = await run_top_up_reconciliation()
        [reconciled] = await _top_ups(account.id)
        finished = {
            "the scheduler's call returned": ran,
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
        "the scheduler's call returned": None,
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
    # Where Stripe moves the dispute once the platform has read it once.
    moves_after: str | None = None
    # The closed event is delivered again, as a new event.
    closed_again: bool = False


DISPUTE_CASES = {
    "full chargeback": DisputeCase(
        created="needs_response", amount=TOP_UP, closed="lost", delivered_again=True
    ),
    # Nothing left after the spend, so the dispute handling's own take would
    # be refused by its balance floor and answered with evidence instead.
    "partial chargeback": DisputeCase(
        created="needs_response",
        amount=600,
        closed="lost",
        granted=COST,
        closed_again=True,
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
    "an inquiry closed between our two reads": DisputeCase(
        created="warning_needs_response",
        amount=TOP_UP,
        closed="warning_closed",
        moves_after="warning_closed",
    ),
    # Answered by hand in the moment between the two reads, then won.
    "a partial chargeback answered between our reads, then won": DisputeCase(
        created="needs_response", amount=600, closed="won", moves_after="under_review"
    ),
}


async def test_a_disputed_top_up_left_inactive_keeps_the_credits_its_payment_kept(
    fake_stripe: FakeStripe,
    discord: list[str],
    refund_notices: RefundNotices,
    client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
):
    """Each dispute, end to end: its created event, a job run, its closed
    event, a job run. Where each top-up stands after every step: the credits
    follow the money. A chargeback for all of it closes the top-up without
    credits, one for part of it takes that part, and an inquiry or a won
    chargeback leaves them; nothing is ever contested. The fake holds each
    dispute as Stripe has it, and each event what its delivery carries: one
    that arrives after the dispute moved on is ruled on as it stands. The
    refunds team is told once of each dispute that took credits, at its close.
    One won after its credits were taken is reported for a person to return
    them."""
    caplog.set_level(logging.ERROR, logger=CREDIT_LOGGER)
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
        told = {
            case: [n for n in refund_notices.sent if n[1] == disputes[case]]
            for case in DISPUTE_CASES
        }
        for_a_person = {
            case: _reported_for_a_person(caplog, disputes[case])
            for case in DISPUTE_CASES
        }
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
            "closed again": (200, part + TOP_UP - 600, active, [-600]),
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
        "an inquiry closed between our two reads": {
            "created": (200, full + TOP_UP, active, []),
            "job": (full + TOP_UP, active, []),
            "closed": (200, full + TOP_UP, active, []),
            "job again": (full + TOP_UP, active, []),
            "at Stripe": [],
        },
        "a partial chargeback answered between our reads, then won": {
            "created": (200, full + TOP_UP - 600, active, [-600]),
            "job": (full + TOP_UP - 600, active, [-600]),
            "closed": (200, full + TOP_UP - 600, active, [-600]),
            "job again": (full + TOP_UP - 600, active, [-600]),
            "at Stripe": [],
        },
    }
    took_credits = {"partial chargeback", "inquiry, lost"}
    assert told == {
        case: [("processed", disputes[case])] if case in took_credits else []
        for case in DISPUTE_CASES
    }
    won_after_take = "a partial chargeback answered between our reads, then won"
    assert for_a_person == {
        case: ["ERROR"] if case == won_after_take else [] for case in DISPUTE_CASES
    }


# ---------------------------------------------------------------------------
# 3. A dispute while the job activates
# ---------------------------------------------------------------------------


async def test_a_dispute_landing_while_the_job_activates_still_closes_it_without_credits(
    fake_stripe: FakeStripe,
    discord: list[str],
    client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
):
    """The order is forced: the job has read the payment as succeeded and asks
    for its charge, which the fake holds; the dispute lands and is handled;
    only then does the job hear the charge was clean, and goes on to activate.
    It got its answer: a held read that timed out would log a failure."""
    caplog.set_level(logging.ERROR, logger=JOB_LOGGER)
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
            "the job failed for it": _job_failed_for(caplog, account),
            "answered": disputed.status_code,
            "dispute accepted": _dispute_writes(fake_stripe, dispute_id),
            "balance": await UserCredit().get_credits(account.id),
            "top-ups": [_state(t, payment_id) for t in await _top_ups(account.id)],
        }
    finally:
        await _delete(account)

    assert outcome == {
        "the job was held at the charge": True,
        "the job failed for it": False,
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
    fake_stripe: FakeStripe,
    discord: list[str],
    caplog: pytest.LogCaptureFixture,
):
    """One account per case, each with an inactive top-up the job must not
    activate: nothing it does may add credits or write at Stripe. Those whose
    payment it can't settle on its own (two payments naming one top-up, one
    for another amount or in another currency, one with no charge to read)
    are named for a person, each with its reason. The account with a Checkout
    top-up also has a paid top-up left inactive, so the job reaches its
    top-ups: it finishes that one and leaves the Checkout one, whose payment
    names it, attempt and all."""
    caplog.set_level(logging.ERROR, logger=JOB_LOGGER)
    cases = [
        "its card was declined",
        "still inside the grace",
        "its charge was refunded, no webhook yet",
        "its charge was refunded in part, no webhook yet",
        "its charge was disputed, no webhook yet",
        "its chargeback was lost, no webhook",
        "its charge reads disputed, no dispute listed",
        "its payment names another user",
    ]
    for_a_person = {
        "two payments name it": ("more than one payment names it", {"payments": 2}),
        "its payment is for another amount": (
            "its payment's amount differs",
            {"amount": TOP_UP - 1},
        ),
        "its payment is in another currency": (
            "its payment is not in dollars",
            {"currency": "eur"},
        ),
        "its payment has no charge to read": (
            "its payment has no charge to check",
            {"charged": False},
        ),
    }
    paid = {case: await _an_account() for case in cases}
    accounts = {**paid, **{case: await _an_account() for case in for_a_person}}
    checkout = await _an_account()
    try:
        fake_stripe.decline(paid["its card was declined"].customer)
        payment = await _paid_but_left_inactive(
            fake_stripe, {**paid, "beside a Checkout top-up": checkout}
        )
        keys = {
            case: await _a_top_up_paid_by(fake_stripe, accounts[case], **shape)
            for case, (_, shape) in for_a_person.items()
        }
        fake_stripe.refund(payment["its charge was refunded, no webhook yet"], TOP_UP)
        fake_stripe.refund(
            payment["its charge was refunded in part, no webhook yet"], 400
        )
        fake_stripe.dispute(payment["its charge was disputed, no webhook yet"])
        fake_stripe.dispute(payment["its chargeback was lost, no webhook"], "lost")
        fake_stripe.dispute(
            payment["its charge reads disputed, no dispute listed"], listed=False
        )
        fake_stripe.name_another_payer(
            payment["its payment names another user"], str(uuid4())
        )
        await _a_checkout_top_up_with_a_tagged_payment(fake_stripe, checkout)
        for case, account in [*accounts.items(), ("", checkout)]:
            if case != "still inside the grace":
                await _past_the_grace(account.id)
        ledgers = {case: await _ledger(a.id) for case, a in accounts.items()}
        mark = fake_stripe.mark()
        summary = await reconcile_paid_top_ups()
        changed = [
            case
            for case, account in accounts.items()
            if await _ledger(account.id) != ledgers[case]
        ]
        named = {
            case: [
                n.reason for n in summary.needs_attention if n.transaction_key == key
            ]
            for case, key in keys.items()
        }
        beside_checkout = {
            "top-ups": sorted(
                _state(t, payment["beside a Checkout top-up"])
                for t in await _top_ups(checkout.id)
            ),
            "balance": await UserCredit().get_credits(checkout.id),
            "the job failed for it": _job_failed_for(caplog, checkout),
        }
        written = fake_stripe.writes_since(mark)
    finally:
        for account in [*accounts.values(), checkout]:
            await _delete(account)

    assert {
        "changed": changed,
        "named for a person": named,
        "beside a Checkout top-up": beside_checkout,
        "written at Stripe": written,
    } == {
        "changed": [],
        "named for a person": {
            case: [reason] for case, (reason, _) in for_a_person.items()
        },
        "beside a Checkout top-up": {
            "top-ups": [
                "active, keyed by its payment",
                "inactive, keyed as the top-up",
            ],
            "balance": TOP_UP - COST + TOP_UP,
            "the job failed for it": False,
        },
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
    refund_notices: RefundNotices,
    client: httpx.AsyncClient,
):
    """The first delivery activates the top-up and stops before the debit,
    keeping its claim, as a stopped process would. The next takes the debit
    and fails to tell the refunds team. The one after tells them, once; a
    fourth delivery and a job run change nothing and tell nobody again."""
    account = await _an_account()
    event_id = f"evt_{uuid4().hex}"
    redis = await get_redis_async()

    async def redelivered() -> httpx.Response:
        # The one stand-in: a stopped process keeps its claim, while a 500
        # released it.
        await redis.set(webhook_routes._stripe_event_dedup_key(event_id), "1")
        return await _stripe_event(client, kind, data, event_id)

    async def standing(answer: httpx.Response) -> tuple[Any, ...]:
        state = await _standing(account, payment_id, taken_by)
        return (answer.status_code, *state, list(refund_notices.sent))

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
            debit_refused = await standing(
                await _stripe_event(client, kind, data, event_id)
            )
        refund_notices.refuse_next()
        notice_refused = await standing(await redelivered())
        finished = await standing(await redelivered())
        ledger = await _ledger(account.id)
        fourth = await redelivered()
        await _past_the_grace(account.id)
        await reconcile_paid_top_ups()
        outcome = {
            "debit refused": debit_refused,
            "notice refused": notice_refused,
            "delivered again": finished,
            "delivered a fourth time": fourth.status_code,
            "then unchanged": await _ledger(account.id) == ledger,
            "told in all": list(refund_notices.sent),
            "written at Stripe": fake_stripe.writes_since(mark),
        }
    finally:
        await redis.delete(webhook_routes._stripe_event_dedup_key(event_id))
        await _delete(account)

    active, told = "active, keyed by its payment", [("processed", taken_by)]
    assert outcome == {
        "debit refused": (500, TOP_UP - COST + TOP_UP, active, [], []),
        "notice refused": (500, TOP_UP - COST + TOP_UP - 400, active, [-400], []),
        "delivered again": (200, TOP_UP - COST + TOP_UP - 400, active, [-400], told),
        "delivered a fourth time": 200,
        "then unchanged": True,
        "told in all": told,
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
    caplog: pytest.LogCaptureFixture,
):
    """A run's first top-up is paid and left inactive. A write for its payment
    is held at Stripe while the first top-up is settled another way and the
    run's next top-up takes its key, paid and left inactive too. The held
    write lands (it got its answer: a held read that timed out would log a
    failure) and leaves the second top-up alone; the job then finishes the
    second with its own payment, once."""
    caplog.set_level(logging.ERROR, logger=JOB_LOGGER)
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
        landed["the job failed for it"] = _job_failed_for(caplog, account)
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
            "the job failed for it": False,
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
# 11. A top-up's own activation, late
# ---------------------------------------------------------------------------


async def test_a_top_ups_own_late_activation_never_touches_the_top_up_that_took_its_key(
    fake_stripe: FakeStripe,
    discord: list[str],
    client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
):
    """Stripe's answer to a run's first charge is held, so its top-up waits
    for its own activation. Meanwhile a chargeback for all of it closes that
    top-up, and a second one for the run is charged under the freed key,
    its answer held too. The first answer then comes and its activation goes
    on: it leaves the second alone, which its own answer activates, once.
    Neither answer timed out, which would log a failed top-up."""
    caplog.set_level(logging.ERROR)
    account = await _an_account()
    run = f"run-{uuid4()}"
    key = f"AUTO-TOP-UP-{account.id}-{run}"
    spends: list[asyncio.Task[int]] = []
    try:
        await _ready_for_an_automatic_top_up(account)
        fake_stripe.hold_charges()
        spends.append(asyncio.create_task(_spend(account, run=run)))
        held = [await asyncio.to_thread(fake_stripe.wait_until_charges_held, 1)]
        [first] = fake_stripe.payments_charged(account.customer)
        dispute_id = fake_stripe.dispute(first)
        answered = await _stripe_event(
            client, "charge.dispute.created", _dispute(dispute_id, first)
        )
        chargeback = {
            "answered": answered.status_code,
            "top-ups": [_state(t, first) for t in await _top_ups(account.id)],
            "at Stripe": _dispute_writes(fake_stripe, dispute_id),
        }
        spends.append(asyncio.create_task(_charged_for_a_run(account, run=run)))
        held.append(await asyncio.to_thread(fake_stripe.wait_until_charges_held, 2))
        second = fake_stripe.payments_charged(account.customer)[-1]
        fake_stripe.release_charge(first)
        await asyncio.wait_for(spends[0], 120)
        first_landed = {
            "second top-up left alone": await _left_alone(fake_stripe, account, key),
            "balance": await UserCredit().get_credits(account.id),
        }
        fake_stripe.release_charge(second)
        await asyncio.wait_for(spends[1], 120)
        top_ups = await _top_ups(account.id)
        outcome = {
            "both answers held": held,
            "chargeback": chargeback,
            "when the first answer landed": first_landed,
            "top-ups by payment": {
                name: [
                    (_state(t, payment), _stored_payment(t))
                    for t in top_ups
                    if t.transactionKey.endswith(payment)
                ]
                for name, payment in (("first", first), ("second", second))
            },
            "balance": await UserCredit().get_credits(account.id),
            "charges name": _charges_name(fake_stripe, account),
            "critical": [
                r.getMessage() for r in caplog.records if r.levelno >= logging.CRITICAL
            ],
            "top-ups failed": [
                r.getMessage()
                for r in caplog.records
                if f"Auto top-up failed for user {account.id}" in r.getMessage()
            ],
        }
    finally:
        for payment_id in fake_stripe.payments_charged(account.customer):
            fake_stripe.release_charge(payment_id)
        await asyncio.gather(*spends, return_exceptions=True)
        await _delete(account)

    assert outcome == {
        "both answers held": [True, True],
        "chargeback": {
            "answered": 200,
            "top-ups": ["closed without credits"],
            "at Stripe": [f"/v1/disputes/{dispute_id}/close"],
        },
        "when the first answer landed": {
            "second top-up left alone": (True, True),
            "balance": TOP_UP - 2 * COST,
        },
        "top-ups by payment": {
            "first": [("closed without credits", None)],
            "second": [("active, keyed by its payment", second)],
        },
        "balance": TOP_UP - 2 * COST + TOP_UP,
        "charges name": {"keys": [key, key], "attempts": 2},
        "critical": [],
        "top-ups failed": [],
    }


# ---------------------------------------------------------------------------
# 12. A run out of time
# ---------------------------------------------------------------------------


async def test_a_run_out_of_time_stops_inside_a_customer_and_the_next_run_goes_on(
    fake_stripe: FakeStripe,
    discord: list[str],
    caplog: pytest.LogCaptureFixture,
):
    """One account with two paid top-ups left inactive, from two runs. With
    no time to spare, a run of the job does one unit of work. The run that
    reaches the account begins with it, finishes one top-up and stops before
    the other. The account had that whole run, so the run's alert names the
    other top-up for a person, at ERROR, without counting it an error; a
    later run finishes it, once."""
    caplog.set_level(logging.WARNING, logger=ALERTING_LOGGER)
    account = await _an_account()
    try:
        await _ready_for_an_automatic_top_up(account)
        async with _activation_refused(account.id):
            await _charged_for_a_run(account)
            await _charged_for_a_run(account)
        payments = fake_stripe.payments_charged(account.customer)
        await _past_the_grace(account.id)
        before = await UserCredit().get_credits(account.id)
        since = len(caplog.records)
        runs = await _runs_with_no_time(account.id, active=1)
        cut = runs[-1]
        at_the_cut = await _states(account.id, payments)
        left = [t.transactionKey for t in await _top_ups(account.id) if not t.isActive]
        level, said = _last_run_alert(caplog)
        await _runs_with_no_time(account.id, active=2)
        outcome = {
            "at the cut": at_the_cut,
            "the cut run": {
                "left some unreached": cut.not_reached >= 1,
                "failures not logged for a user": _failures_not_logged(
                    runs, caplog, since
                ),
                "the job failed for it": _job_failed_for(caplog, account),
                "said so": "not reached this run" in said,
                "not checked": [k for k in _not_checked(said) if account.id in k],
                "for a person": "need a person" in said,
                "level": level,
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
        "the cut run": {
            "left some unreached": True,
            "failures not logged for a user": 0,
            "the job failed for it": False,
            "said so": True,
            "not checked": left,
            "for a person": True,
            "level": "ERROR",
        },
        "at the end": ["active, keyed by its payment"] * 2,
        "credited": 2 * TOP_UP,
        "charges": 2,
    }


# ---------------------------------------------------------------------------
# 13. Newer customers can't keep an older paid top-up waiting
# ---------------------------------------------------------------------------


async def test_newer_customers_using_up_every_run_cannot_keep_an_older_paid_top_up_waiting(
    fake_stripe: FakeStripe,
    discord: list[str],
    caplog: pytest.LogCaptureFixture,
):
    """A newer customer has two top-ups that stay candidates on every run,
    never paid; an older one has a paid top-up left inactive. With no time to
    spare, each run stops inside the newer customer's work, and the next one
    starts past it: the older paid top-up is finished, once. The run that
    finishes it only ran out of time before its next customer, which is no
    one's to see to: its alert says the next run starts there, at WARNING."""
    caplog.set_level(logging.WARNING, logger=ALERTING_LOGGER)
    crowd, payer = await _an_account(), await _an_account()
    try:
        payment_id = await _one_paid_but_left_inactive(fake_stripe, payer)
        [key] = [t.transactionKey for t in await _top_ups(payer.id)]
        await _past_the_grace(payer.id)
        await _past_the_grace(payer.id)
        await _unpaid_top_ups(crowd, 2, timedelta(hours=1))
        crowd_ledger = await _ledger(crowd.id)
        before = await UserCredit().get_credits(payer.id)
        mark = fake_stripe.mark()
        finished = (await _runs_with_no_time(payer.id, active=1))[-1]
        level, said = _last_run_alert(caplog)
        outcome = {
            "payer": (
                [_state(t, payment_id) for t in await _top_ups(payer.id)],
                await UserCredit().get_credits(payer.id) - before,
            ),
            "crowd unchanged": await _ledger(crowd.id) == crowd_ledger,
            "written at Stripe": fake_stripe.writes_since(mark),
            "the run that finished it": {
                "names it": _alerts_naming([said], key),
                "says the next run starts with the rest": (
                    "not reached this run; the next run starts with them" in said
                ),
                "names either for a person": any(
                    account.id in k
                    for k in [
                        *(n.transaction_key for n in finished.needs_attention),
                        *finished.unchecked,
                    ]
                    for account in (crowd, payer)
                ),
                "its alert is as its findings call for": _the_alert_fits(
                    finished, level, said
                ),
            },
        }
    finally:
        await _delete(crowd)
        await _delete(payer)
        await _forget_where_the_job_stopped()

    assert outcome == {
        "payer": (["active, keyed by its payment"], TOP_UP),
        "crowd unchanged": True,
        "written at Stripe": [],
        "the run that finished it": {
            "names it": [payment_id],
            "says the next run starts with the rest": True,
            "names either for a person": False,
            "its alert is as its findings call for": True,
        },
    }


# ---------------------------------------------------------------------------
# 14. A run out of time while listing a customer's payments
# ---------------------------------------------------------------------------


async def test_a_run_out_of_time_while_listing_a_customers_payments_leaves_its_top_ups_to_the_next_run(
    fake_stripe: FakeStripe,
    discord: list[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    """Two customers each have a paid top-up left inactive; the newer one's
    is a run's first. The older one's payment list is held while the run's
    clock moves past its budget, then given in full: the run stops before
    that customer's top-up, without calling it a failure or a person's, and
    the next run finishes it, once."""
    caplog.set_level(logging.ERROR, logger=JOB_LOGGER)
    caplog.set_level(logging.WARNING, logger=ALERTING_LOGGER)
    older, newer = await _an_account(), await _an_account()
    try:
        paid_by_older = await _one_paid_but_left_inactive(fake_stripe, older)
        paid_by_newer = await _one_paid_but_left_inactive(fake_stripe, newer)
        await _past_the_grace(older.id)
        await _past_the_grace(older.id)
        await _past_the_grace(newer.id)
        await _forget_where_the_job_stopped()
        older_ledger = await _ledger(older.id)
        ahead = _a_clock_the_test_moves(monkeypatch)
        fake_stripe.hold_payment_lists(older.customer)
        run = asyncio.create_task(reconcile_paid_top_ups(budget_seconds=60))
        try:
            held = await asyncio.to_thread(fake_stripe.wait_until_a_read_is_held)
            ahead[0] = 61  # Past the run's budget, whenever the run began.
        finally:
            fake_stripe.release()
            summary = await asyncio.wait_for(run, 120)
        level, said = _last_run_alert(caplog)
        cut = {
            "held": held,
            "newer": [_state(t, paid_by_newer) for t in await _top_ups(newer.id)],
            "older untouched": await _ledger(older.id) == older_ledger,
            "the job failed for older": _job_failed_for(caplog, older),
            "says the next run starts with the rest": (
                "not reached this run; the next run starts with them" in said
            ),
            "names either for a person": any(
                account.id in k
                for k in [
                    *(n.transaction_key for n in summary.needs_attention),
                    *summary.unchecked,
                ]
                for account in (older, newer)
            ),
            "its alert is as its findings call for": _the_alert_fits(
                summary, level, said
            ),
        }
        before = await UserCredit().get_credits(older.id)
        await reconcile_paid_top_ups()
        next_run = {
            "older": [_state(t, paid_by_older) for t in await _top_ups(older.id)],
            "credited": await UserCredit().get_credits(older.id) - before,
        }
    finally:
        await _delete(older)
        await _delete(newer)
        await _forget_where_the_job_stopped()

    assert cut == {
        "held": True,
        "newer": ["active, keyed by its payment"],
        "older untouched": True,
        "the job failed for older": False,
        "says the next run starts with the rest": True,
        "names either for a person": False,
        "its alert is as its findings call for": True,
    }
    assert next_run == {"older": ["active, keyed by its payment"], "credited": TOP_UP}


# ---------------------------------------------------------------------------
# 15. A customer whose payments take two pages
# ---------------------------------------------------------------------------


async def test_a_customers_payments_on_two_pages_are_judged_only_once_both_are_listed(
    fake_stripe: FakeStripe, discord: list[str]
):
    """A paid top-up left inactive, then 100 newer payments of the same
    customer that are not top-ups: its payment is on the second page of the
    customer's payments, newest first. With no time to spare, the run that
    begins with the customer lists the first page and stops before the
    second, judging nothing on a list in part, and names the top-up for a
    person. A run with time lists both pages and finishes it, once."""
    account = await _an_account()
    try:
        payment_id = await _one_paid_but_left_inactive(fake_stripe, account)
        [key] = [t.transactionKey for t in await _top_ups(account.id)]
        for _ in range(100):
            fake_stripe.add_payment(account.customer, COST, {})
        await _past_the_grace(account.id)
        ledger = await _ledger(account.id)
        cut = await _a_run_with_no_time_that_lists(fake_stripe, account)
        at_the_cut = {
            "pages listed": fake_stripe.pages_listed(account.customer),
            "ledger unchanged": await _ledger(account.id) == ledger,
            "named for a person": cut.unchecked,
        }
        listed = len(fake_stripe.pages_listed(account.customer))
        before = await UserCredit().get_credits(account.id)
        await reconcile_paid_top_ups()
        outcome = {
            "at the cut": at_the_cut,
            "pages listed with time": fake_stripe.pages_listed(account.customer)[
                listed:
            ],
            "top-up": [_state(t, payment_id) for t in await _top_ups(account.id)],
            "credited": await UserCredit().get_credits(account.id) - before,
        }
    finally:
        await _delete(account)
        await _forget_where_the_job_stopped()

    assert outcome == {
        "at the cut": {
            "pages listed": ["first"],
            "ledger unchanged": True,
            "named for a person": [key],
        },
        "pages listed with time": ["first", "next"],
        "top-up": ["active, keyed by its payment"],
        "credited": TOP_UP,
    }


# ---------------------------------------------------------------------------
# 16. An erased account
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("event", ["full chargeback", "partial chargeback", "refund"])
async def test_a_paid_top_up_of_an_erased_account_is_closed_without_credits(
    event: str,
    fake_stripe: FakeStripe,
    discord: list[str],
    client: httpx.AsyncClient,
):
    """A paid top-up left inactive, then the account is erased: its ledger
    scrubbed and its rows deleted, by the erasure's own database step. A
    refund or chargeback of the payment still finds the top-up, by the
    attempt its payment names, and closes it without credits, for nobody is
    left to credit; a chargeback is accepted. Delivered again, it changes
    nothing."""
    account = await _an_account()
    try:
        payment_id = await _one_paid_but_left_inactive(fake_stripe, account)
        await delete_rows(await load_subject(account.id), dry_run=False)
        kind, data = _a_settlement(fake_stripe, event, payment_id)
        mark = fake_stripe.mark()
        first = await _stripe_event(client, kind, data)
        settled = {
            "answered": first.status_code,
            "top-ups": [_state(t, payment_id) for t in await _top_ups(account.id)],
            "taken back": await _refunds(account.id),
            "written at Stripe": [r.path for r in fake_stripe.writes_since(mark)],
        }
        ledger = await _ledger(account.id)
        mark = fake_stripe.mark()
        again = await _stripe_event(client, kind, data)
        repeated = {
            "answered": again.status_code,
            "ledger unchanged": await _ledger(account.id) == ledger,
            "written at Stripe": fake_stripe.writes_since(mark),
        }
    finally:
        await _delete(account)

    accepted = [] if event == "refund" else [f"/v1/disputes/{data['id']}/close"]
    assert settled == {
        "answered": 200,
        "top-ups": ["closed without credits"],
        "taken back": [],
        "written at Stripe": accepted,
    }
    assert repeated == {
        "answered": 200,
        "ledger unchanged": True,
        "written at Stripe": [],
    }


# ---------------------------------------------------------------------------
# 17. A chargeback for part of a payment, settled while its account is erased
# ---------------------------------------------------------------------------


async def test_a_partial_chargeback_settled_while_its_account_is_erased_takes_nothing(
    fake_stripe: FakeStripe,
    discord: list[str],
    client: httpx.AsyncClient,
):
    """A paid top-up left inactive, and a chargeback for part of it. Its
    created event finds the top-up, its account still there, and is held at
    its read of the dispute. Meanwhile the account is erased, and a refund of
    the payment closes the top-up without credits. The chargeback's delivery
    then goes on: the credits were never added, so it takes nothing, and the
    dispute is accepted as for any top-up closed that way."""
    account = await _an_account()
    try:
        payment_id = await _one_paid_but_left_inactive(fake_stripe, account)
        dispute_id = fake_stripe.dispute(payment_id, amount=600)
        fake_stripe.hold_dispute_reads(dispute_id)
        disputed = asyncio.create_task(
            _stripe_event(
                client,
                "charge.dispute.created",
                _dispute(dispute_id, payment_id, amount=600),
            )
        )
        try:
            held = await asyncio.to_thread(fake_stripe.wait_until_a_read_is_held)
            await delete_rows(await load_subject(account.id), dry_run=False)
            refund_id = fake_stripe.refund(payment_id, 400)
            refunded = await _stripe_event(
                client, "refund.created", _refund(refund_id, payment_id, 400)
            )
        finally:
            fake_stripe.release()
            answered = await asyncio.wait_for(disputed, 120)
        outcome = {
            "held": held,
            "refund answered": refunded.status_code,
            "chargeback answered": answered.status_code,
            "top-ups": [_state(t, payment_id) for t in await _top_ups(account.id)],
            "taken back": await _refunds(account.id),
            "at Stripe": _dispute_writes(fake_stripe, dispute_id),
        }
    finally:
        await _delete(account)

    assert outcome == {
        "held": True,
        "refund answered": 200,
        "chargeback answered": 200,
        "top-ups": ["closed without credits"],
        "taken back": [],
        "at Stripe": [f"/v1/disputes/{dispute_id}/close"],
    }


# ---------------------------------------------------------------------------
# 18. The run's first customer, whose last page of payments ends late
# ---------------------------------------------------------------------------


async def test_a_run_whose_first_customers_last_page_ends_late_still_finishes_one_top_up(
    fake_stripe: FakeStripe,
    discord: list[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    """A customer with two paid top-ups left inactive, from two runs, and 100
    newer payments that are not top-ups: both top-ups' payments are on the
    second page. A run begins with the customer; its second page is held
    while the run's clock moves past the budget. The run's very first
    candidate still runs, so the run makes progress; the other top-up is
    named for a person, and a later run finishes it, once."""
    caplog.set_level(logging.WARNING, logger=ALERTING_LOGGER)
    account = await _an_account()
    try:
        await _ready_for_an_automatic_top_up(account)
        async with _activation_refused(account.id):
            await _charged_for_a_run(account)
            await _charged_for_a_run(account)
        payments = fake_stripe.payments_charged(account.customer)
        for _ in range(100):
            fake_stripe.add_payment(account.customer, COST, {})
        await _past_the_grace(account.id)
        before = await UserCredit().get_credits(account.id)
        await _start_the_next_run_with(account)
        ahead = _a_clock_the_test_moves(monkeypatch)
        fake_stripe.hold_later_pages(account.customer)
        since = len(caplog.records)
        run = asyncio.create_task(reconcile_paid_top_ups(budget_seconds=60))
        try:
            held = await asyncio.to_thread(fake_stripe.wait_until_a_read_is_held)
            ahead[0] = 61  # Past the run's budget, the last page still out.
        finally:
            fake_stripe.release()
            cut = await asyncio.wait_for(run, 120)
        at_the_cut = await _states(account.id, payments)
        left = [t.transactionKey for t in await _top_ups(account.id) if not t.isActive]
        level, said = _last_run_alert(caplog)
        await reconcile_paid_top_ups()
        outcome = {
            "held": held,
            "at the cut": at_the_cut,
            "the cut run": {
                "pages listed": fake_stripe.pages_listed(account.customer)[:2],
                "failures not logged for a user": _failures_not_logged(
                    [cut], caplog, since
                ),
                "the job failed for it": _job_failed_for(caplog, account),
                "not checked": [k for k in _not_checked(said) if account.id in k],
                "level": level,
            },
            "at the end": await _states(account.id, payments),
            "credited": await UserCredit().get_credits(account.id) - before,
            "charges": len(fake_stripe.charges(account.customer)),
        }
    finally:
        await _delete(account)
        await _forget_where_the_job_stopped()

    assert outcome == {
        "held": True,
        "at the cut": ["active, keyed by its payment", "inactive, keyed as the top-up"],
        "the cut run": {
            "pages listed": ["first", "next"],
            "failures not logged for a user": 0,
            "the job failed for it": False,
            "not checked": left,
            "level": "ERROR",
        },
        "at the end": ["active, keyed by its payment"] * 2,
        "credited": 2 * TOP_UP,
        "charges": 2,
    }


# ---------------------------------------------------------------------------
# 19. A partial chargeback's late take, after its won close
# ---------------------------------------------------------------------------


async def test_a_partial_chargebacks_take_after_its_won_close_is_reported_for_a_person(
    fake_stripe: FakeStripe,
    discord: list[str],
    refund_notices: RefundNotices,
    client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
):
    """A paid top-up left inactive, and a chargeback for part of it. Its
    created event reads the dispute open, and is held there. Meanwhile the
    dispute is won, and its closing event activates the top-up with nothing
    taken yet, so it has nothing to report. The created event then goes on
    with what it read and takes the disputed credits; its own read of the
    dispute finds it won, so it reports the take for a person to return. A
    won dispute sends the refunds team nothing."""
    caplog.set_level(logging.ERROR, logger=CREDIT_LOGGER)
    account = await _an_account()
    try:
        payment_id = await _one_paid_but_left_inactive(fake_stripe, account)
        dispute_id = fake_stripe.dispute(payment_id, amount=600)
        fake_stripe.hold_dispute_reads(dispute_id, times=1)
        created = asyncio.create_task(
            _stripe_event(
                client,
                "charge.dispute.created",
                _dispute(dispute_id, payment_id, amount=600),
            )
        )
        try:
            held = await asyncio.to_thread(fake_stripe.wait_until_a_read_is_held)
            fake_stripe.set_dispute_status(dispute_id, "won")
            closed = await _stripe_event(
                client,
                "charge.dispute.closed",
                _dispute(dispute_id, payment_id, "won", 600),
            )
            at_the_close = {
                "answered": closed.status_code,
                "standing": await _standing(account, payment_id, dispute_id),
                "for a person": _reported_for_a_person(caplog, dispute_id),
            }
        finally:
            fake_stripe.release()
            answered = await asyncio.wait_for(created, 120)
        outcome = {
            "held": held,
            "at the close": at_the_close,
            "created answered": answered.status_code,
            "standing": await _standing(account, payment_id, dispute_id),
            "at Stripe": _dispute_writes(fake_stripe, dispute_id),
            "for a person": _reported_for_a_person(caplog, dispute_id),
            "told": list(refund_notices.sent),
        }
    finally:
        await _delete(account)

    active = "active, keyed by its payment"
    assert outcome == {
        "held": True,
        "at the close": {
            "answered": 200,
            "standing": (TOP_UP - COST + TOP_UP, active, []),
            "for a person": [],
        },
        "created answered": 200,
        "standing": (TOP_UP - COST + TOP_UP - 600, active, [-600]),
        "at Stripe": [],
        "for a person": ["ERROR"],
        "told": [],
    }


# ---------------------------------------------------------------------------
# 20. A top-up that charged nothing is no work for the job
# ---------------------------------------------------------------------------


async def test_a_top_up_that_charged_nothing_is_no_work_for_the_job(
    fake_stripe: FakeStripe, discord: list[str], caplog: pytest.LogCaptureFixture
):
    """A card dead for days: two automatic top-ups declined, as the platform
    makes them, then more declined charges than a run lists, and before all
    that, top-ups declined before they carried an attempt id. Then a new card
    pays for a top-up whose activation fails. Beside it, an account with no
    card, and one whose charge was still processing when its top-up gave up,
    and went through later. One run activates the paid top-up and the
    processed one, with no error and one page of payments listed for each;
    the next lists no payments at all."""
    caplog.set_level(logging.ERROR, logger=JOB_LOGGER)
    # Last: the level capture keeps, which the run's alert must pass.
    caplog.set_level(logging.INFO, logger=ALERTING_LOGGER)
    dead, cardless, processing = [await _an_account() for _ in range(3)]
    accounts = {"dead card": dead, "no card": cardless, "processing": processing}
    try:
        await _ready_for_an_automatic_top_up(dead)
        fake_stripe.decline(dead.customer)
        await _spend(dead)
        await _spend(dead)
        await _made_ago(fake_stripe, dead, timedelta(days=2))
        await _unpaid_top_ups(dead, 2, timedelta(days=3), attempt_ids=False)
        fake_stripe.add_declined_payments(
            dead.customer,
            TOP_UP,
            _declined_tags(dead, top_up_payment.MAX_PAYMENTS_LISTED + 1),
            int(time.time() - timedelta(days=1).total_seconds()),
        )
        fake_stripe.stop_declining(dead.customer)
        async with _activation_refused(dead.id):
            await _spend(dead)
        await _ready_for_an_automatic_top_up(cardless)
        fake_stripe.remove_card(cardless.customer)
        await _spend(cardless)
        await _ready_for_an_automatic_top_up(processing)
        fake_stripe.leave_processing(processing.customer)
        await _spend(processing)
        fake_stripe.settle(fake_stripe.payments_charged(processing.customer)[0])
        paid = {
            name: fake_stripe.payments_charged(a.customer)[-1:]
            for name, a in accounts.items()
        }
        for account in accounts.values():
            await _past_the_grace(account.id)

        summary = await reconcile_paid_top_ups()
        first = {
            "balances": {
                name: await UserCredit().get_credits(a.id)
                for name, a in accounts.items()
            },
            "top-ups": {
                name: await _states(a.id, paid[name]) for name, a in accounts.items()
            },
            "pages listed": {
                name: fake_stripe.pages_listed(a.customer)
                for name, a in accounts.items()
            },
            "named for a person": [
                n.transaction_key
                for n in summary.needs_attention
                if any(a.id in n.transaction_key for a in accounts.values())
            ],
            "the job failed for them": [
                name for name, a in accounts.items() if _job_failed_for(caplog, a)
            ],
            "its alert is as its findings call for": _the_alert_fits(
                summary, *_last_run_alert(caplog)
            ),
        }
        listed = {
            n: len(fake_stripe.pages_listed(a.customer)) for n, a in accounts.items()
        }
        ledgers = {name: await _ledger(a.id) for name, a in accounts.items()}
        await reconcile_paid_top_ups()
        second = {
            "pages listed": {
                name: len(fake_stripe.pages_listed(a.customer)) - listed[name]
                for name, a in accounts.items()
            },
            "ledgers unchanged": all(
                [await _ledger(a.id) == ledgers[n] for n, a in accounts.items()]
            ),
        }
    finally:
        for account in accounts.values():
            await _delete(account)

    inactive = "inactive, keyed as the top-up"
    assert first == {
        "balances": {
            "dead card": TOP_UP - 3 * COST + TOP_UP,
            "no card": TOP_UP - COST,
            "processing": TOP_UP - COST + TOP_UP,
        },
        "top-ups": {
            "dead card": ["active, keyed by its payment", *[inactive] * 4],
            "no card": [inactive],
            "processing": ["active, keyed by its payment"],
        },
        "pages listed": {
            "dead card": ["first"],
            "no card": [],
            "processing": ["first"],
        },
        "named for a person": [],
        "the job failed for them": [],
        "its alert is as its findings call for": True,
    }
    assert second == {
        "pages listed": {"dead card": 0, "no card": 0, "processing": 0},
        "ledgers unchanged": True,
    }


# ---------------------------------------------------------------------------
# 21. A top-up needing a person: named once
# ---------------------------------------------------------------------------

# Each way a top-up gets stuck, and the reason it is named for a person with.
STUCK = {
    "its customer has more payments than a run lists": (
        "its customer has more than 2,000 payments to look through"
    ),
    "two payments name it": "more than one payment names it",
}


@pytest.mark.parametrize("stuck", list(STUCK))
async def test_a_top_up_needing_a_person_is_named_once(
    stuck: str,
    fake_stripe: FakeStripe,
    discord: list[str],
    caplog: pytest.LogCaptureFixture,
):
    """A top-up the job can't settle on its own: a paid one left inactive,
    then more declined charges of its customer's card than a run lists; or one
    two payments name. The first run names it for a person, with its reason,
    which is no failure; the next leaves it to that person, listing no payment
    and alerting nothing about it. A later top-up of the same customer, stuck
    the same way, is named in turn, alone."""
    caplog.set_level(logging.ERROR, logger=JOB_LOGGER)
    account = await _an_account()
    try:
        first_key = await _a_stuck_top_up(fake_stripe, account, stuck)
        await _past_the_grace(account.id)
        runs = [await _a_run_about(fake_stripe, account, caplog) for _ in range(2)]
        second_key = await _a_stuck_top_up(fake_stripe, account, stuck, later=True)
        await _past_the_grace(account.id)
        runs.append(await _a_run_about(fake_stripe, account, caplog))
        run_alerts = [m for m in discord if "Paid top-ups reconciled" in m]
        posted = {
            "first": len([m for m in run_alerts if first_key in m]),
            "second": len([m for m in run_alerts if second_key in m]),
        }
        activated = [t.transactionKey for t in await _top_ups(account.id) if t.isActive]
    finally:
        await _delete(account)

    reason = STUCK[stuck]
    assert runs == [
        {
            "named": [(first_key, reason)],
            "listed its payments": True,
            "left to a person": 1,
            "failed": False,
        },
        {
            "named": [],
            "listed its payments": False,
            "left to a person": 1,
            "failed": False,
        },
        {
            "named": [(second_key, reason)],
            "listed its payments": True,
            "left to a person": 2,
            "failed": False,
        },
    ]
    assert {"run alerts naming each": posted, "activated": activated} == {
        "run alerts naming each": {"first": 1, "second": 1},
        "activated": [],
    }


# ---------------------------------------------------------------------------
# 22. A stopping place Redis won't keep is not promised
# ---------------------------------------------------------------------------


async def test_a_run_whose_stopping_place_is_not_kept_does_not_promise_it(
    fake_stripe: FakeStripe,
    discord: list[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    """Two customers each with a paid top-up left inactive, and a run with no
    time to spare: it finishes one and stops before the other. Redis refuses
    to keep where it stopped, as a full Redis refuses a write, so the alert
    says the next run may start from the top, not that it starts there. The
    next run finishes the other."""
    caplog.set_level(logging.INFO, logger=ALERTING_LOGGER)
    accounts = {"one": await _an_account(), "other": await _an_account()}
    try:
        await _paid_but_left_inactive(fake_stripe, accounts)
        for account in accounts.values():
            await _past_the_grace(account.id)
        await _redis_refuses(top_up_reconciliation_run.RESUME_KEY, monkeypatch)
        cut = await reconcile_paid_top_ups(budget_seconds=0)
        level, said = _last_run_alert(caplog)
        await reconcile_paid_top_ups()
        balances = [await UserCredit().get_credits(a.id) for a in accounts.values()]
    finally:
        await _forget_where_the_job_stopped()
        for account in accounts.values():
            await _delete(account)

    ours = [
        a
        for a in cut.activated
        if any(account.id in a.transaction_key for account in accounts.values())
    ]
    assert {
        "the cut run": (len(ours), cut.not_reached > 0, cut.resume_saved),
        "its alert is as its findings call for": _the_alert_fits(cut, level, said),
        "says the next run may start from the top": (
            "where it stopped could not be saved, so the next run may start from"
            " the top" in said
        ),
        "promises where it starts": "the next run starts with them" in said,
        "balances": balances,
    } == {
        "the cut run": (1, True, False),
        "its alert is as its findings call for": True,
        "says the next run may start from the top": True,
        "promises where it starts": False,
        "balances": [TOP_UP - COST + TOP_UP] * 2,
    }


# ---------------------------------------------------------------------------
# 23. A backlog's alert fits one Discord message
# ---------------------------------------------------------------------------


async def test_a_run_with_a_backlog_alerts_in_one_message_discord_takes(
    fake_stripe: FakeStripe, discord: list[str], caplog: pytest.LogCaptureFixture
):
    """Forty paid top-ups left inactive, each on its own account, and five
    that two payments name: one run activates the forty and names the five.
    Its alert names the five before any activation and fits one Discord
    message (under 2,000 characters), saying after the lines it shows how many
    more there are, which the log holds."""
    caplog.set_level(logging.INFO, logger=REPORT_LOGGER)
    paid = {f"paid {n}": await _an_account() for n in range(40)}
    stuck = [await _an_account() for _ in range(5)]
    try:
        await _paid_but_left_inactive(fake_stripe, paid)
        named = [await _a_top_up_paid_by(fake_stripe, a, payments=2) for a in stuck]
        for account in [*paid.values(), *stuck]:
            await _past_the_grace(account.id)
        posted_before = len(discord)
        summary = await reconcile_paid_top_ups()
        [alert] = [m for m in discord[posted_before:] if "Paid top-ups reconciled" in m]
        logged = "\n".join(
            r.getMessage()
            for r in caplog.records
            if r.name == REPORT_LOGGER and "the alert's other lines" in r.getMessage()
        )
        balances = {await UserCredit().get_credits(a.id) for a in paid.values()}
    finally:
        for account in [*paid.values(), *stuck]:
            await _delete(account)

    # The alert's lines after its title: one per top-up shown, then how many
    # more, then any lines about the run as a whole.
    lines = alert.splitlines()[1:]
    shown = [n for n, line in enumerate(lines) if line.startswith("- `")]
    more = [
        n
        for n, line in enumerate(lines)
        if line.startswith("- and ")
        and line.endswith(" more; see the logs for reconcile_paid_top_ups")
    ]
    activations = [n for n, line in enumerate(lines) if " paid by `" in line]
    ours_named = [
        next((n for n, line in enumerate(lines) if key in line), len(lines))
        for key in named
    ]
    counted = len(shown) + int(lines[more[0]].split()[2]) if len(more) == 1 else None
    found = (
        len(summary.activated) + len(summary.needs_attention) + len(summary.unchecked)
    )
    assert {
        "under Discord's limit": len(alert) < 2000,
        "says how many more, after the lines it shows": len(more) == 1
        and more[0] > max(shown, default=-1),
        "names the five before any activation": max(ours_named)
        < min(activations, default=len(lines)),
        "shown and counted": counted == found,
        "each activated one in the alert or the log": all(
            a.transaction_key in alert or a.transaction_key in logged
            for a in summary.activated
        ),
        "balances": balances,
    } == {
        "under Discord's limit": True,
        "says how many more, after the lines it shows": True,
        "names the five before any activation": True,
        "shown and counted": True,
        "each activated one in the alert or the log": True,
        "balances": {TOP_UP - COST + TOP_UP},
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


async def _charged_for_a_run(account: Account, run: str | None = None) -> int:
    """A spend in a run, and its top-up charged there and then. A spend on its
    own leaves the card alone while an earlier charge isn't confirmed, so this
    is how an account comes to have two such charges, as older ones may."""
    run = run or f"run-{uuid4()}"
    await set_auto_top_up(account.id, AutoTopUpConfig(threshold=0, amount=0))
    left = await _spend(account, run=run)
    await set_auto_top_up(account.id, AutoTopUpConfig(threshold=TOP_UP, amount=TOP_UP))
    try:
        await UserCredit()._top_up_credits(
            account.id,
            TOP_UP,
            key=f"AUTO-TOP-UP-{account.id}-{run}",
            ceiling_balance=TOP_UP,
            top_up_type=TopUpType.AUTO,
        )
    except DataError:
        pass  # The test has the database refuse its activation.
    return left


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


async def _unpaid_top_ups(
    account: Account, count: int, age: timedelta, attempt_ids: bool = True
) -> None:
    """*count* automatic top-ups of *account*, *age* old, that never got paid:
    inactive, as a charge whose answer never came leaves each; or, without
    *attempt_ids*, as a declined card left each before top-ups carried an
    attempt id."""
    created = datetime.now(timezone.utc) - age
    await CreditTransaction.prisma().create_many(
        data=[
            {
                "transactionKey": f"AUTO-TOP-UP-{account.id}-run-{uuid4()}",
                "userId": account.id,
                "amount": TOP_UP,
                "type": CreditTransactionType.TOP_UP,
                "isActive": False,
                "runningBalance": 0,
                "createdAt": created,
                "metadata": SafeJson(
                    {
                        "reason": "Auto top up",
                        **(
                            {top_up_payment.ATTEMPT_ID_METADATA: str(uuid4())}
                            if attempt_ids
                            else {}
                        ),
                    }
                ),
            }
            for _ in range(count)
        ]
    )


async def _made_ago(fake: FakeStripe, account: Account, age: timedelta) -> None:
    """*account*'s inactive top-ups so far, and the payments its charges
    made, moved *age* back, as made then."""
    await db.execute_raw_with_schema(
        'UPDATE {schema_prefix}"CreditTransaction"'
        ' SET "createdAt" = "createdAt" - make_interval(secs => $2)'
        ' WHERE "userId" = $1 AND "isActive" = false',
        account.id,
        age.total_seconds(),
    )
    fake.date_payments(
        fake.payments_charged(account.customer), int(time.time() - age.total_seconds())
    )


async def _a_stuck_top_up(
    fake: FakeStripe, account: Account, stuck: str, later: bool = False
) -> str:
    """A top-up of *account* the job can't settle on its own, as *stuck*
    says (`STUCK`), and its key. More payments than a run lists: a paid one
    left inactive, then the card's declined charges past the cap (a *later*
    one: paid and left inactive, the declines standing). Or one two
    payments name."""
    if stuck == "two payments name it":
        return await _a_top_up_paid_by(fake, account, payments=2)
    before = {t.transactionKey for t in await _top_ups(account.id)}
    if later:
        async with _activation_refused(account.id):
            await _spend(account)
    else:
        await _one_paid_but_left_inactive(fake, account)
        fake.add_declined_payments(
            account.customer,
            TOP_UP,
            _declined_tags(account, top_up_payment.MAX_PAYMENTS_LISTED + 1),
            int(time.time()),
        )
    [key] = [
        t.transactionKey
        for t in await _top_ups(account.id)
        if t.transactionKey not in before
    ]
    return key


async def _redis_refuses(key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redis refuses to write *key* for the rest of the test, answering as a
    full Redis answers a write."""
    client = await get_redis_async()
    write = client.set

    async def refusing(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == key:
            raise RedisResponseError(
                "OOM command not allowed when used memory > 'maxmemory'."
            )
        return await write(name, *args, **kwargs)

    monkeypatch.setattr(client, "set", refusing)


def _declined_tags(account: Account, count: int) -> list[dict[str, str]]:
    """The metadata of *count* charges of *account*'s automatic top-ups, each
    its own top-up and attempt."""
    return [
        top_up_payment.top_up_payment_metadata(
            f"AUTO-TOP-UP-{account.id}-run-{uuid4()}",
            account.id,
            TopUpType.AUTO,
            str(uuid4()),
        )
        for _ in range(count)
    ]


async def _a_run_about(
    fake: FakeStripe, account: Account, caplog: pytest.LogCaptureFixture
) -> dict[str, Any]:
    """A run of the job, and what it did about *account*: the top-ups it
    named for a person and why, whether it listed its payments, how many of
    its top-ups are now left to a person, and whether it failed."""
    listed = len(fake.pages_listed(account.customer))
    summary = await reconcile_paid_top_ups()
    keys = {t.transactionKey for t in await _top_ups(account.id)}
    return {
        "named": [
            (n.transaction_key, n.reason)
            for n in summary.needs_attention
            if n.transaction_key in keys
        ],
        "listed its payments": len(fake.pages_listed(account.customer)) > listed,
        "left to a person": len(
            await top_up_reconciliation_run.named_before(account.id)
        ),
        "failed": _job_failed_for(caplog, account),
    }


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


async def _a_run_with_no_time_that_lists(
    fake: FakeStripe, account: Account
) -> TopUpReconciliationSummary:
    """Runs of the job with no time to spare until one lists *account*'s
    payments, which only a run that begins with it does: that run. At most
    two more than the first run left unreached."""
    runs = [await reconcile_paid_top_ups(budget_seconds=0)]
    while not fake.pages_listed(account.customer) and (
        len(runs) < runs[0].not_reached + 2
    ):
        runs.append(await reconcile_paid_top_ups(budget_seconds=0))
    return runs[-1]


def _a_clock_the_test_moves(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The clock a run's deadline reads, as it binds it in its own module,
    stopped: it moves only by however far ahead the test sets it (`[0]`), so
    no pause of the runner can spend a run's budget."""
    stopped_at = time.monotonic()
    ahead = [0.0]
    monkeypatch.setattr(
        top_up_reconciliation_run, "monotonic", lambda: stopped_at + ahead[0]
    )
    return ahead


async def _start_the_next_run_with(account: Account) -> None:
    """Where a run cut short before *account*'s customer leaves the next run:
    starting with it."""
    now = datetime.now(timezone.utc)
    window = Window(
        since=now - timedelta(days=WINDOW_DAYS),
        until=now - timedelta(minutes=GRACE_MINUTES),
    )
    [position] = [
        c for c in await users_newest_first(window) if c.user_id == account.id
    ]
    await top_up_reconciliation_run.save_resume_position(position, timedelta(days=1))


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
        if dispute.moves_after:
            fake.dispute_moves_after(disputes[case], 1, dispute.moves_after)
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
        if dispute.closed_again:
            steps[case]["closed again"] = await event(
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


async def _a_top_up_paid_by(
    fake: FakeStripe,
    account: Account,
    payments: int = 1,
    amount: int = TOP_UP,
    currency: str = "usd",
    charged: bool = True,
) -> str:
    """An automatic top-up left inactive, written as a top-up writes it, and
    *payments* succeeded payments whose metadata names it, attempt and all:
    each of *amount* in *currency*, with a charge to read unless not
    *charged*. Its key."""
    key, attempt = f"AUTO-TOP-UP-{account.id}-run-{uuid4()}", str(uuid4())
    await CreditTransaction.prisma().create(
        data={
            "transactionKey": key,
            "userId": account.id,
            "amount": TOP_UP,
            "type": CreditTransactionType.TOP_UP,
            "isActive": False,
            "runningBalance": 0,
            "metadata": SafeJson(
                {"reason": "Auto top up", top_up_payment.ATTEMPT_ID_METADATA: attempt}
            ),
        }
    )
    metadata = top_up_payment.top_up_payment_metadata(
        key, account.id, TopUpType.AUTO, attempt
    )
    for _ in range(payments):
        fake.add_payment(account.customer, amount, metadata, currency, charged)
    return key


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
    event_id = event_id or f"evt_{uuid4().hex}"
    _EVENTS_SENT.append(event_id)
    _REQUESTS_SETTLED.append(str(data_object["id"]))
    payload = json.dumps(
        {
            "id": event_id,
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


def _a_settlement(
    fake: FakeStripe, event: str, payment_id: str
) -> tuple[str, dict[str, Any]]:
    """The Stripe event for *event* of *payment_id*, the refund or dispute it
    carries made at Stripe first: a refund of 400, or a chargeback for all of
    the payment or for 600 of it."""
    if event == "refund":
        refund_id = fake.refund(payment_id, 400)
        return "refund.created", _refund(refund_id, payment_id, 400)
    amount = TOP_UP if event == "full chargeback" else 600
    dispute_id = fake.dispute(payment_id, amount=amount)
    return "charge.dispute.created", _dispute(dispute_id, payment_id, amount=amount)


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
    if not top_up.isActive and top_up.transactionKey == (
        top_up_payment.never_activated_key(payment_id)
    ):
        return "closed without credits"
    if not top_up.isActive and top_up.transactionKey != payment_id:
        return "inactive, keyed as the top-up"
    return f"active: {top_up.isActive}, keyed {top_up.transactionKey}"


def _job_failed_for(caplog: pytest.LogCaptureFixture, account: Account) -> bool:
    """Whether the job logged a failure for *account*'s customer, as a read it
    gave up on does."""
    failed = f"reconcile_paid_top_ups: failed for user {account.id[:8]}"
    return any(failed in r.getMessage() for r in caplog.records)


def _the_alert_fits(summary: TopUpReconciliationSummary, level: str, said: str) -> bool:
    """Whether a run's alert, at *level* and saying *said*, is as its whole
    run's findings call for: at ERROR, saying some need a person, exactly
    when something does (a failure, a top-up named for a person, one not
    checked). Other tests' customers can't make this false."""
    needs_a_person = bool(
        summary.needs_attention or summary.errors or summary.unchecked
    )
    return (level, "need a person" in said) == (
        "ERROR" if needs_a_person else "WARNING",
        needs_a_person,
    )


def _failures_not_logged(
    runs: list[TopUpReconciliationSummary],
    caplog: pytest.LogCaptureFixture,
    since: int,
) -> int:
    """How many of the failures *runs* counted were not logged for a user
    (`caplog.records` from *since* on): a run out of time is no failure, so
    none."""
    logged = [
        r
        for r in caplog.records[since:]
        if "reconcile_paid_top_ups: failed for user" in r.getMessage()
    ]
    return sum(run.errors for run in runs) - len(logged)


def _last_run_alert(caplog: pytest.LogCaptureFixture) -> tuple[str, str]:
    """The last run alert logged, as posted: its level and its text."""
    alerts = [
        r
        for r in caplog.records
        if r.name == ALERTING_LOGGER and "Paid top-ups reconciled" in r.getMessage()
    ]
    return (alerts[-1].levelname, alerts[-1].getMessage()) if alerts else ("", "")


def _reported_for_a_person(
    caplog: pytest.LogCaptureFixture, dispute_id: str
) -> list[str]:
    """The levels of the records asking a person to return *dispute_id*'s
    credits: a dispute won after its credits were taken."""
    return [
        r.levelname
        for r in caplog.records
        if dispute_id in r.getMessage() and "return them by hand" in r.getMessage()
    ]


def _not_checked(alert: str) -> list[str]:
    """The top-ups *alert* names as not checked, for a person."""
    return [
        line.split("`")[1] for line in alert.splitlines() if "`: not checked;" in line
    ]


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
    caplog: pytest.LogCaptureFixture,
    discord: list[str],
    account: Account,
    *named: str,
) -> list[str]:
    """Anything about the person or the card found in what was reported,
    besides the ids it must name (*named*), which can hold any digits."""
    reported = [r.getMessage() for r in caplog.records if r.name == ALERTING_LOGGER]
    reported += discord
    for name in named:
        reported = [text.replace(name, "") for text in reported]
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
    """The account, with its transactions, balance and organizations, and
    the top-ups of it the job named for a person."""
    orgs = [
        member.orgId
        for member in await OrgMember.prisma().find_many(where={"userId": account.id})
    ]
    await (await get_redis_async()).delete(
        top_up_reconciliation_run.NAMED_KEY.format(user_id=account.id)
    )
    await CreditTransaction.prisma().delete_many(where={"userId": account.id})
    await UserBalance.prisma().delete_many(where={"userId": account.id})
    await User.prisma().delete_many(where={"id": account.id})
    await Organization.prisma().delete_many(where={"id": {"in": orgs}})
