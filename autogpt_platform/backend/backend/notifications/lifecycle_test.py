"""The billing emails fire on exactly one signal each.

The failure modes these guard against are the classic ones: greeting a
returning customer like a stranger, emailing on every Stripe retry, sending the
cancellation confirmation weeks late off `subscription.deleted`, and treating
every `subscription.updated` as a cancellation.
"""

import logging
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest
import stripe
from prisma.enums import NotificationType, SubscriptionTier

from backend.data.credit import REPLACED_PLAN_CANCELLATION_COMMENT
from backend.data.notifications import (
    AudienceAction,
    NotificationResult,
    SubscriptionPlan,
)
from backend.notifications import lifecycle, lifecycle_plan, subscriber_fields
from backend.notifications.lifecycle_plan import card_from_invoice

CUSTOMER = "cus_1"
OPTED_OUT = datetime(2026, 10, 2, tzinfo=timezone.utc)
PLAN_PATCH = "backend.notifications.lifecycle.plan_from_subscription"
INVOICE_PLAN_PATCH = "backend.notifications.lifecycle.plan_from_invoice"


class _User:
    """Shaped like `BillingEmailRecipient`, which is what the RPC returns."""

    def __init__(self, welcome_sent_at=None, opted_out_at=None, timezone=None):
        self.id = "user-1"
        self.email = "sam@example.com"
        self.name = "Sam Carter"
        self.welcome_email_sent_at = welcome_sent_at
        self.marketing_opt_out_at = opted_out_at
        self.timezone = timezone


def _subscription(**over) -> dict:
    sub = {
        "id": "sub_1",
        "customer": CUSTOMER,
        "current_period_end": 1789200000,
        "cancel_at_period_end": False,
        "ended_at": 1789200000,
        "items": {
            "data": [
                {
                    "price": {
                        "id": "price_1",
                        "unit_amount": 5000,
                        "currency": "usd",
                        "recurring": {"interval": "month"},
                    }
                }
            ]
        },
    }
    sub.update(over)
    return sub


def _invoice(**over) -> dict:
    invoice = {
        "id": "in_1",
        "customer": CUSTOMER,
        "amount_due": 5000,
        "currency": "usd",
        "attempt_count": 1,
        "next_payment_attempt": 1789200000,
        "period_end": 1789200000,
        "lines": {
            "data": [
                {
                    "price": {
                        "id": "price_1",
                        "unit_amount": 5000,
                        "currency": "usd",
                        "recurring": {"interval": "month"},
                    }
                }
            ]
        },
    }
    invoice.update(over)
    return invoice


def _context(user, claim=True, audience_ok=True):

    plan = SubscriptionPlan(
        name="Pro",
        cycle="monthly",
        cycle_noun="month",
        label="Pro — monthly",
        price_display="$50.00 / month",
    )
    return [
        patch(
            "backend.notifications.lifecycle._user_for", AsyncMock(return_value=user)
        ),
        patch(PLAN_PATCH, AsyncMock(return_value=plan)),
        patch(INVOICE_PLAN_PATCH, AsyncMock(return_value=plan)),
        patch(
            "backend.notifications.lifecycle.claim_once",
            AsyncMock(return_value=claim),
        ),
        patch("backend.notifications.lifecycle.queue_notification_async", AsyncMock()),
        patch(
            "backend.notifications.lifecycle.queue_audience_change",
            AsyncMock(
                return_value=NotificationResult(success=audience_ok, message="test")
            ),
        ),
        patch(
            "backend.notifications.lifecycle.tier_and_cycle_from_subscription",
            AsyncMock(return_value=("PRO", "monthly")),
        ),
        patch("backend.notifications.lifecycle.track_subscription_ended"),
        patch("backend.notifications.lifecycle.track_renewal_failed", AsyncMock()),
    ]


async def _run(coro_factory, user, claim=True, audience_ok=True):
    patches = _context(user, claim, audience_ok)
    started = [p.start() for p in patches]
    try:
        await coro_factory()
        return {
            "notify": started[4],
            "audience": started[5],
            "claim": started[3],
            "ended": started[7],
            "renewal_failed": started[8],
        }
    finally:
        for p in patches:
            p.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,greeted",
    # The second is what email sign-up stores: the address's local part.
    [("Sam Carter", "Sam"), ("sam", "there")],
)
async def test_first_subscription_gets_the_welcome_and_the_tour(name, greeted):
    user = _User(welcome_sent_at=None)
    user.name = name
    with patch(
        "backend.notifications.lifecycle._claim_welcome",
        AsyncMock(return_value=True),
    ):
        calls = await _run(
            lambda: lifecycle.on_checkout_completed(
                {"customer": CUSTOMER}, _subscription()
            ),
            user,
        )
    queued = calls["notify"].await_args.args[0]
    assert queued.type is NotificationType.SUBSCRIPTION_WELCOME
    assert queued.data.user_name == greeted
    calls["audience"].assert_awaited_once()
    assert calls["audience"].await_args.args[0].action.value == "enroll_tour"


@pytest.mark.asyncio
async def test_a_returning_customer_is_not_greeted_like_a_stranger():
    user = _User(welcome_sent_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    calls = await _run(
        lambda: lifecycle.on_checkout_completed(
            {"customer": CUSTOMER}, _subscription()
        ),
        user,
    )
    calls["notify"].assert_not_awaited()
    assert calls["audience"].await_args.args[0].action.value == "add_changelog"


@pytest.mark.asyncio
async def test_only_the_first_failed_charge_emails():
    calls = await _run(
        lambda: lifecycle.on_payment_failed(_invoice(attempt_count=1)), _User()
    )
    assert calls["notify"].await_args.args[0].type is NotificationType.PAYMENT_FAILED

    calls = await _run(
        lambda: lifecycle.on_payment_failed(_invoice(attempt_count=3)), _User()
    )
    calls["notify"].assert_not_awaited()


@pytest.mark.asyncio
async def test_no_retries_left_is_the_final_notice_not_another_heads_up():
    with patch(
        "backend.notifications.lifecycle.stripe_call",
        AsyncMock(return_value={"status": "unpaid"}),
    ):
        calls = await _run(
            lambda: lifecycle.on_payment_failed(
                _invoice(subscription="sub_1", next_payment_attempt=None)
            ),
            _User(),
        )
    queued = calls["notify"].await_args.args[0]
    assert queued.type is NotificationType.PAYMENT_FINAL_NOTICE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "attempt_count, next_payment_attempt, sends",
    [
        (1, 1789200000, NotificationType.PAYMENT_FAILED),
        # A charge Stripe will not retry: the first attempt is also the last.
        (1, None, NotificationType.PAYMENT_FINAL_NOTICE),
        (3, 1789200000, None),
        (4, None, NotificationType.PAYMENT_FINAL_NOTICE),
    ],
)
async def test_only_the_first_failed_charge_tells_posthog(
    attempt_count, next_payment_attempt, sends
):
    invoice = _invoice(
        subscription="sub_1",
        attempt_count=attempt_count,
        next_payment_attempt=next_payment_attempt,
    )
    with patch(
        "backend.notifications.lifecycle.stripe_call",
        AsyncMock(return_value={"status": "unpaid"}),
    ):
        calls = await _run(lambda: lifecycle.on_payment_failed(invoice), _User())
    if sends is None:
        calls["notify"].assert_not_awaited()
    else:
        assert calls["notify"].await_args.args[0].type is sends
    if attempt_count == 1:
        calls["renewal_failed"].assert_awaited_once_with("user-1", invoice)
    else:
        calls["renewal_failed"].assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("next_payment_attempt", [1789200000, None])
async def test_a_replayed_webhook_does_not_send_twice(next_payment_attempt):
    with patch(
        "backend.notifications.lifecycle.stripe_call",
        AsyncMock(return_value={"status": "unpaid"}),
    ):
        calls = await _run(
            lambda: lifecycle.on_payment_failed(
                _invoice(
                    subscription="sub_1", next_payment_attempt=next_payment_attempt
                )
            ),
            _User(),
            claim=False,
        )
    calls["notify"].assert_not_awaited()
    calls["renewal_failed"].assert_not_awaited()


@pytest.mark.asyncio
async def test_cancellation_fires_on_the_flip_not_on_every_update():
    calls = await _run(
        lambda: lifecycle.on_subscription_updated(
            _subscription(cancel_at_period_end=True),
            {"cancel_at_period_end": False},
        ),
        _User(),
    )
    queued = calls["notify"].await_args.args[0]
    assert queued.type is NotificationType.SUBSCRIPTION_CANCELLED

    # An unrelated update carries no cancel_at_period_end in previous_attributes.
    calls = await _run(
        lambda: lifecycle.on_subscription_updated(
            _subscription(), {"default_payment_method": "pm_old"}
        ),
        _User(),
    )
    calls["notify"].assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_tour_enrolment_still_welcomes_the_customer(caplog):
    """The publish helper swallows its own errors and returns a result, so an
    unchecked call drops the enrolment in silence. The welcome is already out
    and the claim is durable, so this cannot undo it — Stripe would retry and
    take the returning-customer branch. It gets reported instead."""
    user = _User(welcome_sent_at=None)
    with patch(
        "backend.notifications.lifecycle._claim_welcome",
        AsyncMock(return_value=True),
    ), caplog.at_level(logging.ERROR):
        calls = await _run(
            lambda: lifecycle.on_checkout_completed(
                {"customer": CUSTOMER}, _subscription()
            ),
            user,
            audience_ok=False,
        )

    assert (
        calls["notify"].await_args.args[0].type is NotificationType.SUBSCRIPTION_WELCOME
    )
    assert "onboarding tour" in caplog.text


@pytest.mark.asyncio
async def test_a_second_cancellation_in_one_period_is_its_own_email():
    """Cancel → resume → cancel inside one billing period is two real
    cancellations. Keying the claim on the period alone swallows the second
    confirmation, so the customer cancels and hears nothing back."""
    episodes = (
        (
            _subscription(cancel_at_period_end=True, canceled_at=1789100000),
            {"cancel_at_period_end": False},
        ),
        (
            _subscription(cancel_at_period_end=False),
            {"cancel_at_period_end": True, "canceled_at": 1789100000},
        ),
        (
            _subscription(cancel_at_period_end=True, canceled_at=1789150000),
            {"cancel_at_period_end": False},
        ),
    )
    keys = []
    for sub, previous in episodes:
        calls = await _run(
            lambda s=sub, p=previous: lifecycle.on_subscription_updated(s, p),
            _User(),
        )
        keys.append(calls["claim"].await_args.args[0])

    assert keys[0].startswith("cancelled:") and keys[1].startswith("resumed:")
    assert keys[0] != keys[2], f"each cancellation needs its own key: {keys}"


@pytest.mark.asyncio
async def test_resuming_closes_the_loop_on_the_cancellation_email():
    calls = await _run(
        lambda: lifecycle.on_subscription_updated(
            _subscription(cancel_at_period_end=False),
            {"cancel_at_period_end": True},
        ),
        _User(),
    )
    assert (
        calls["notify"].await_args.args[0].type is NotificationType.SUBSCRIPTION_RESUMED
    )


@pytest.mark.asyncio
async def test_the_ended_email_branches_on_which_road_they_took():
    calls = await _run(
        lambda: lifecycle.on_subscription_deleted(
            _subscription(cancellation_details={"reason": "payment_failed"})
        ),
        _User(),
    )
    queued = calls["notify"].await_args.args[0]
    assert queued.type is NotificationType.SUBSCRIPTION_ENDED
    assert queued.data.due_to_payment is True
    # Churned users get win-back only, never the monthly update.
    assert calls["audience"].await_args.args[0].action.value == "remove_changelog"

    calls = await _run(
        lambda: lifecycle.on_subscription_deleted(
            _subscription(cancellation_details={"reason": "cancellation_requested"})
        ),
        _User(),
    )
    assert calls["notify"].await_args.args[0].data.due_to_payment is False


@pytest.mark.asyncio
async def test_an_old_plan_ended_because_another_replaced_it_is_not_churn():
    calls = await _run(
        lambda: lifecycle.on_subscription_deleted(
            _subscription(
                cancellation_details={
                    "reason": "cancellation_requested",
                    "comment": REPLACED_PLAN_CANCELLATION_COMMENT,
                }
            )
        ),
        _User(),
    )
    calls["notify"].assert_not_awaited()
    calls["ended"].assert_not_called()
    calls["audience"].assert_not_awaited()


@pytest.mark.asyncio
async def test_a_subscription_end_is_sent_to_analytics_once():
    calls = await _run(
        lambda: lifecycle.on_subscription_deleted(
            _subscription(cancellation_details={"reason": "payment_failed"})
        ),
        _User(),
    )
    calls["ended"].assert_called_once_with(
        user_id="user-1",
        subscription_tier="PRO",
        billing_cycle="monthly",
        reason="payment_failed",
    )

    # A Stripe replay finds the claim spent: no second churn.
    replay = await _run(
        lambda: lifecycle.on_subscription_deleted(_subscription()),
        _User(),
        claim=False,
    )
    replay["ended"].assert_not_called()


@pytest.mark.asyncio
async def test_a_failed_ended_email_sends_no_analytics_event():
    patches = _context(_User())
    started = [p.start() for p in patches]
    started[4].return_value = NotificationResult(success=False, message="down")
    with patch("backend.notifications.lifecycle.release_claim", AsyncMock()):
        try:
            with pytest.raises(RuntimeError):
                await lifecycle.on_subscription_deleted(_subscription())
            started[7].assert_not_called()
        finally:
            for p in patches:
                p.stop()


@pytest.mark.asyncio
async def test_tier_and_cycle_come_from_the_subscription_price():
    with patch.object(
        lifecycle_plan,
        "build_price_to_tier_map",
        AsyncMock(return_value={"price_1": SubscriptionTier.MAX}),
    ):
        yearly = _subscription()
        yearly["items"]["data"][0]["price"]["recurring"] = {"interval": "year"}
        assert await lifecycle_plan.tier_and_cycle_from_subscription(yearly) == (
            "MAX",
            "yearly",
        )

    with patch.object(
        lifecycle_plan,
        "build_price_to_tier_map",
        AsyncMock(side_effect=RuntimeError("LD down")),
    ):
        assert await lifecycle_plan.tier_and_cycle_from_subscription(
            _subscription()
        ) == (None, "monthly")


def test_the_platform_does_not_listen_for_trials():
    assert not hasattr(lifecycle, "on_trial_will_end")
    assert not any(name.endswith("TRIAL_ENDING") for name in dir(NotificationType))


# ── the shape Stripe actually delivers ──────────────────────────────────
#
# Webhook payloads do not expand nested objects: `payment_intent` and
# `default_payment_method` arrive as ID *strings*, not dicts. The fixtures
# above omit both keys entirely, so `None or {}` masks it.


def test_card_details_survive_an_unexpanded_webhook_invoice():
    card = card_from_invoice(
        {"id": "in_1", "payment_intent": "pi_3ABC", "default_payment_method": "pm_1XYZ"}
    )
    assert card.brand == "Card"
    assert card.last4 == "••••"


@pytest.mark.asyncio
async def test_the_payment_failed_email_still_sends_for_a_real_invoice():
    """The crash lands *after* `claim_once` has already taken the key, so
    Stripe's retry is deduped away and the email never sends at all."""
    calls = await _run(
        lambda: lifecycle.on_payment_failed(
            _invoice(payment_intent="pi_3ABC", default_payment_method="pm_1XYZ")
        ),
        _User(),
    )
    queued = calls["notify"].await_args.args[0]
    assert queued.type is NotificationType.PAYMENT_FAILED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "next_payment_attempt, claim_key",
    [(1789200000, "payment_failed:in_1"), (None, "final_notice:in_1")],
)
async def test_a_failed_publish_gives_the_claim_back(next_payment_attempt, claim_key):
    """The claim is taken before the send so a Stripe replay cannot
    double-send. If the send then fails and the key stays spent, every retry is
    deduped away and the customer never learns their payment failed — the same
    permanent loss the unexpanded-invoice crash used to cause.
    """
    plan = SubscriptionPlan(
        name="Pro",
        cycle="monthly",
        cycle_noun="month",
        label="Pro — monthly",
        price_display="$50.00 / month",
    )
    with patch(
        "backend.notifications.lifecycle._user_for", AsyncMock(return_value=_User())
    ), patch(INVOICE_PLAN_PATCH, AsyncMock(return_value=plan)), patch(
        "backend.notifications.lifecycle.claim_once", AsyncMock(return_value=True)
    ), patch(
        "backend.notifications.lifecycle.queue_notification_async",
        AsyncMock(
            return_value=NotificationResult(success=False, message="broker down")
        ),
    ), patch(
        "backend.notifications.lifecycle.release_claim", AsyncMock()
    ) as released, patch(
        "backend.notifications.lifecycle.track_renewal_failed", AsyncMock()
    ) as renewal_failed, patch(
        "backend.notifications.lifecycle.stripe_call",
        AsyncMock(return_value={"status": "unpaid"}),
    ):
        # Raises so the webhook dispatcher releases its own event claim and
        # returns 5xx, which is what makes Stripe retry at all.
        with pytest.raises(RuntimeError):
            await lifecycle.on_payment_failed(
                _invoice(
                    subscription="sub_1", next_payment_attempt=next_payment_attempt
                )
            )

    released.assert_awaited_once_with(claim_key)
    # Stripe's retry sends the event along with the email.
    renewal_failed.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_successful_publish_keeps_the_claim():
    plan = SubscriptionPlan(
        name="Pro",
        cycle="monthly",
        cycle_noun="month",
        label="Pro — monthly",
        price_display="$50.00 / month",
    )
    with patch(
        "backend.notifications.lifecycle._user_for", AsyncMock(return_value=_User())
    ), patch(INVOICE_PLAN_PATCH, AsyncMock(return_value=plan)), patch(
        "backend.notifications.lifecycle.claim_once", AsyncMock(return_value=True)
    ), patch(
        "backend.notifications.lifecycle.queue_notification_async",
        AsyncMock(return_value=NotificationResult(success=True)),
    ), patch(
        "backend.notifications.lifecycle.release_claim", AsyncMock()
    ) as released, patch(
        "backend.notifications.lifecycle.track_renewal_failed", AsyncMock()
    ):
        await lifecycle.on_payment_failed(_invoice())

    released.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_welcome_publish_gives_the_claim_back():
    """`welcomeEmailSentAt` is a database flag, not a key with a TTL.

    Marking it before the publish is what stops a Stripe replay double-sending.
    If the publish then fails and the flag stays set, this customer is marked
    welcomed forever: every retry takes the returning-customer branch and they
    are never greeted at all.
    """
    user = _User(welcome_sent_at=None)
    plan = SubscriptionPlan(
        name="Pro",
        cycle="monthly",
        cycle_noun="month",
        label="Pro — monthly",
        price_display="$50.00 / month",
    )
    with patch(
        "backend.notifications.lifecycle._user_for", AsyncMock(return_value=user)
    ), patch(PLAN_PATCH, AsyncMock(return_value=plan)), patch(
        "backend.notifications.lifecycle._claim_welcome", AsyncMock(return_value=True)
    ), patch(
        "backend.notifications.lifecycle.queue_notification_async",
        AsyncMock(
            return_value=NotificationResult(success=False, message="broker down")
        ),
    ), patch(
        "backend.notifications.lifecycle.queue_audience_change", AsyncMock()
    ) as audience, patch(
        "backend.notifications.lifecycle._release_welcome", AsyncMock()
    ) as released:
        with pytest.raises(RuntimeError):
            await lifecycle.on_checkout_completed(
                {"customer": CUSTOMER, "mode": "subscription"}, _subscription()
            )

    released.assert_awaited_once_with(user)
    # The tour enrolment must not run for a welcome that never went out.
    audience.assert_not_awaited()


# ── subscriber fields ──────────────────────────────────────────────────────
#
# The status and dates are not written from these events: the lifecycle sync
# each subscription webhook triggers writes them, by PostHog's rules
# (`lifecycle_audience.py`), so a 100% coupon checkout is not `subscribed`.


@pytest.fixture
def fields_on(monkeypatch):
    queued = AsyncMock(return_value=NotificationResult(success=True))
    monkeypatch.setattr(subscriber_fields, "queue_audience_change", queued)
    return queued


@pytest.mark.asyncio
@pytest.mark.parametrize("welcomed", [False, True])
async def test_a_checkout_joins_its_group_without_a_status(
    fields_on, lifecycle_resync, welcomed
):
    user = _User(welcome_sent_at=datetime(2026, 1, 1) if welcomed else None)
    with patch(
        "backend.notifications.lifecycle._claim_welcome",
        AsyncMock(return_value=True),
    ):
        calls = await _run(
            lambda: lifecycle.on_checkout_completed(
                {"customer": CUSTOMER}, _subscription(start_date=1788000000)
            ),
            user,
        )
    event = calls["audience"].await_args.args[0]
    assert event.action in (AudienceAction.ENROLL_TOUR, AudienceAction.ADD_CHANGELOG)
    assert event.fields == {}
    # The join may create the subscriber, so the status follows it.
    lifecycle_resync.assert_awaited_once_with(user.id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "subscription, previous",
    [
        (
            {"cancel_at_period_end": True, "canceled_at": 1789100000},
            {"cancel_at_period_end": False},
        ),
        (
            {"cancel_at_period_end": False},
            {"cancel_at_period_end": True, "canceled_at": 1789100000},
        ),
    ],
)
async def test_a_cancel_or_resume_writes_no_fields(fields_on, subscription, previous):
    calls = await _run(
        lambda: lifecycle.on_subscription_updated(
            _subscription(**subscription), previous
        ),
        _User(),
    )
    calls["notify"].assert_awaited_once()
    fields_on.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_ended_subscription_leaves_the_changelog_without_a_status(
    fields_on, lifecycle_resync
):
    calls = await _run(
        lambda: lifecycle.on_subscription_deleted(_subscription(ended_at=1789200000)),
        _User(),
    )
    event = calls["audience"].await_args.args[0]
    assert event.action is AudienceAction.REMOVE_CHANGELOG
    assert event.fields == {}
    # A removal never creates a subscriber: no extra sync.
    lifecycle_resync.assert_not_awaited()


async def test_welcome_includes_experts_without_a_rollout_lookup():
    patches = _context(_User())
    patches.append(
        patch.object(lifecycle, "_claim_welcome", AsyncMock(return_value=True))
    )
    for item in patches:
        item.start()
    try:
        with patch.object(lifecycle, "_release_welcome", AsyncMock()) as released:
            await lifecycle.on_checkout_completed(
                {"customer": CUSTOMER}, _subscription()
            )
            event = lifecycle.queue_notification_async.call_args.args[0]
            assert event.data.experts_enabled is True
            released.assert_not_awaited()
            lifecycle.queue_audience_change.assert_awaited_once()
    finally:
        for item in reversed(patches):
            item.stop()


# ── opted out of marketing ─────────────────────────────────────────────────
#
# Every billing email still goes out; MailerLite never hears of them.


@pytest.mark.asyncio
async def test_an_opted_out_first_subscription_is_welcomed_but_not_enrolled():
    user = _User(welcome_sent_at=None, opted_out_at=OPTED_OUT)
    with patch(
        "backend.notifications.lifecycle._claim_welcome",
        AsyncMock(return_value=True),
    ) as claimed:
        calls = await _run(
            lambda: lifecycle.on_checkout_completed(
                {"customer": CUSTOMER}, _subscription()
            ),
            user,
        )
    claimed.assert_awaited_once_with(user)
    queued = calls["notify"].await_args.args[0]
    assert queued.type is NotificationType.SUBSCRIPTION_WELCOME
    calls["audience"].assert_not_called()


@pytest.mark.asyncio
async def test_an_opted_out_returning_customer_is_not_added_to_the_changelog():
    user = _User(
        welcome_sent_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        opted_out_at=OPTED_OUT,
    )
    calls = await _run(
        lambda: lifecycle.on_checkout_completed(
            {"customer": CUSTOMER}, _subscription()
        ),
        user,
    )
    calls["notify"].assert_not_awaited()
    calls["audience"].assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "subscription, previous, sent",
    [
        (
            _subscription(cancel_at_period_end=True, canceled_at=1789100000),
            {"cancel_at_period_end": False},
            NotificationType.SUBSCRIPTION_CANCELLED,
        ),
        (
            _subscription(cancel_at_period_end=False),
            {"cancel_at_period_end": True, "canceled_at": 1789100000},
            NotificationType.SUBSCRIPTION_RESUMED,
        ),
    ],
    ids=["cancelled", "resumed"],
)
async def test_an_opted_out_cancel_or_resume_emails_but_writes_no_fields(
    fields_on, subscription, previous, sent
):
    calls = await _run(
        lambda: lifecycle.on_subscription_updated(subscription, previous),
        _User(opted_out_at=OPTED_OUT),
    )
    assert calls["notify"].await_args.args[0].type is sent
    fields_on.assert_not_called()


@pytest.mark.asyncio
async def test_an_opted_out_churn_emails_but_leaves_mailerlite_alone():
    calls = await _run(
        lambda: lifecycle.on_subscription_deleted(_subscription()),
        _User(opted_out_at=OPTED_OUT),
    )
    queued = calls["notify"].await_args.args[0]
    assert queued.type is NotificationType.SUBSCRIPTION_ENDED
    calls["audience"].assert_not_called()


# ── placed in Iran or Russia ───────────────────────────────────────────────
#
# Every billing email still goes out; MailerLite never hears of them.


@pytest.mark.asyncio
@pytest.mark.parametrize("welcomed", [False, True], ids=["first", "returning"])
async def test_a_checkout_billed_to_russia_is_welcomed_but_not_enrolled(welcomed):
    user = _User(
        welcome_sent_at=datetime(2026, 1, 1, tzinfo=timezone.utc) if welcomed else None
    )
    session = {
        "customer": CUSTOMER,
        "customer_details": {"address": {"country": "RU"}},
    }
    with patch(
        "backend.notifications.lifecycle._claim_welcome",
        AsyncMock(return_value=True),
    ):
        calls = await _run(
            lambda: lifecycle.on_checkout_completed(session, _subscription()),
            user,
        )
    if not welcomed:
        queued = calls["notify"].await_args.args[0]
        assert queued.type is NotificationType.SUBSCRIPTION_WELCOME
    calls["audience"].assert_not_called()


@pytest.mark.asyncio
async def test_a_churn_in_tehran_emails_but_leaves_mailerlite_alone():
    calls = await _run(
        lambda: lifecycle.on_subscription_deleted(_subscription()),
        _User(timezone="Asia/Tehran"),
    )
    queued = calls["notify"].await_args.args[0]
    assert queued.type is NotificationType.SUBSCRIPTION_ENDED
    calls["audience"].assert_not_called()


def _with_period_on_the_item() -> dict:
    """The subscription as Stripe API 2025-03-31.basil and later shape it."""
    subscription = _subscription()
    [item] = subscription["items"]["data"]
    item["current_period_end"] = subscription.pop("current_period_end")
    return subscription


@pytest.mark.asyncio
@pytest.mark.parametrize("subscription", [_subscription(), _with_period_on_the_item()])
async def test_the_dates_in_the_emails_are_read_from_either_api_shape(subscription):
    with patch(
        "backend.notifications.lifecycle._claim_welcome", AsyncMock(return_value=True)
    ):
        welcome = await _run(
            lambda: lifecycle.on_checkout_completed(
                {"customer": CUSTOMER}, subscription
            ),
            _User(),
        )
    cancelled = await _run(
        lambda: lifecycle.on_subscription_updated(
            {**subscription, "cancel_at_period_end": True},
            {"cancel_at_period_end": False},
        ),
        _User(),
    )

    assert welcome["notify"].await_args.args[0].data.renews_label == "12 Sep 2026"
    assert (
        cancelled["notify"].await_args.args[0].data.access_until_label == "12 Sep 2026"
    )


@pytest.mark.asyncio
async def test_the_invoice_s_plan_is_read_from_either_api_shape(monkeypatch):
    """From basil an invoice line carries only its price's id, so the price is
    read from Stripe; the payment emails say the same either way."""
    invoice = _invoice()
    price = invoice["lines"]["data"][0]["price"]
    line = {"pricing": {"type": "price_details", "price_details": {"price": "price_1"}}}
    basil = _invoice(lines={"data": [line]})
    retrieve = AsyncMock(return_value=stripe.Price.construct_from(price, "k"))
    monkeypatch.setattr(stripe.Price, "retrieve_async", retrieve)
    monkeypatch.setattr(
        lifecycle_plan,
        "build_price_to_tier_map",
        AsyncMock(return_value={"price_1": SubscriptionTier.PRO}),
    )

    plan = await lifecycle_plan.plan_from_invoice(invoice)
    retrieve.assert_not_awaited()

    assert await lifecycle_plan.plan_from_invoice(basil) == plan
    assert (plan.label, plan.price_display) == ("Pro · monthly", "$50.00 / month")
    retrieve.assert_awaited_once_with("price_1")
