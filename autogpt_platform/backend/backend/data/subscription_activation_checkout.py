"""Explicit trial conversion, durable confirmation, and read-only payment recovery."""

import logging
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from prisma.models import User

from backend.data import credit
from backend.data.stripe_client import stripe_call, stripe_list_items
from backend.data.subscription_activation import reconcile_paid_activation
from backend.data.subscription_activation_attempt import (
    get_attempt,
    save_confirmation,
    save_quote,
)
from backend.data.subscription_activation_models import (
    ActivationAttempt,
    ActivationConfirmRequest,
    ActivationNotFound,
    ActivationPlan,
    ActivationResponse,
    ActivationUnavailable,
    BillingInvoice,
)
from backend.data.subscription_activation_return import activation_return_to
from backend.data.subscription_activation_stripe import (
    BillingSubscription,
    conversion_trial,
    invoice_payment_intent,
    is_paid_activation_subscription,
    matches_trial_source,
    owned_subscription,
    quote_terms,
    subscription_item_update,
)
from backend.data.subscription_checkout import subscription_checkout_lock
from backend.data.subscription_trial_conversion import PENDING_UPDATE_API_VERSION

if TYPE_CHECKING:
    import stripe
else:
    from backend.data._lazy_stripe import stripe

logger = logging.getLogger(__name__)


async def preview_activation(
    user_id: str, return_to: str, plan: ActivationPlan | None = None
) -> ActivationResponse:
    async with subscription_checkout_lock(user_id):
        existing = await get_attempt(user_id)
        if existing and existing.confirmed_at:
            return await activation_status(existing)
        trial, sub = await conversion_trial(user_id)
        terms = await quote_terms(trial, sub, plan)
        attempt = await save_quote(user_id, sub.id, sub.customer, terms, return_to)
        return attempt.response("confirmation_required")


async def confirm_activation(
    user_id: str,
    attempt_id: str,
    body: ActivationConfirmRequest,
) -> ActivationResponse:
    async with subscription_checkout_lock(user_id):
        attempt = await _require_attempt(user_id, attempt_id)
        if body.terms_token != attempt.terms.token:
            raise ActivationUnavailable("The terms changed. Review a fresh preview.")
        if attempt.confirmed_at is None:
            sub = await owned_subscription(user_id, attempt.subscription_id)
            if sub.status != "trialing":
                return await activation_status(attempt)
            attempt = await _confirm_terms(attempt)
        return await _submit_confirmed(attempt)


async def get_activation(user_id: str, attempt_id: str) -> ActivationResponse:
    return await activation_status(await _require_attempt(user_id, attempt_id))


async def current_activation(user_id: str) -> ActivationResponse:
    attempt = await get_attempt(user_id)
    previous = None
    if attempt:
        previous = await activation_status(attempt)
        if previous.error_code == "plan_changed" or previous.status not in (
            "failed",
            "not_applicable",
        ):
            return previous
    user = await User.prisma().find_unique_or_raise(where={"id": user_id})
    if not user.stripeCustomerId:
        raise ActivationNotFound("No activation is available")
    subscriptions = await stripe_call(
        stripe.Subscription.list_async,
        customer=user.stripeCustomerId,
        status="all",
        limit=100,
    )
    async for subscription in stripe_list_items(subscriptions):
        if subscription.status in ("active", "incomplete", "past_due"):
            sub = await owned_subscription(user_id, subscription.id)
            response = ActivationResponse(status="processing", retry_after_seconds=3)
            response.return_to = await activation_return_to(sub)
            result = await _payment_status(user_id, sub, response)
            if result.status != "not_applicable":
                return result
            if previous is None or previous.status == "failed":
                previous = result
    if previous:
        return previous
    raise ActivationNotFound("No activation is available")


async def activation_status(attempt: ActivationAttempt) -> ActivationResponse:
    response = attempt.response("processing", retry_after_seconds=3)
    try:
        sub = await owned_subscription(attempt.user_id, attempt.subscription_id)
        if sub.customer != attempt.customer_id:
            raise ActivationUnavailable("Subscription ownership changed")
        return await _payment_status(
            attempt.user_id,
            sub,
            response,
            unconfirmed_trial=attempt.confirmed_at is None,
        )
    except Exception:
        logger.exception(
            "Activation status is pending reconciliation for %s", attempt.id
        )
        return response.model_copy(
            update={
                "status": "processing",
                "retry_after_seconds": 3,
                "hosted_invoice_url": None,
            }
        )


async def _confirm_terms(attempt: ActivationAttempt) -> ActivationAttempt:
    if attempt.terms.expires_at <= datetime.now(UTC):
        raise ActivationUnavailable("The preview expired. Review a fresh preview.")
    trial, sub = await conversion_trial(attempt.user_id)
    if sub.id != attempt.subscription_id:
        raise ActivationUnavailable("The trial subscription changed")
    if not attempt.terms.same_charge_as(
        await quote_terms(
            trial, sub, attempt.terms.plan, accepted_price_id=attempt.terms.price_id
        )
    ):
        raise ActivationUnavailable("The charge changed. Review a fresh preview.")
    return await save_confirmation(attempt)


async def _submit_confirmed(attempt: ActivationAttempt) -> ActivationResponse:
    # Persist intent before Stripe; even an unknown network outcome retains the
    # same operation. Only this explicitly confirmed POST can initiate payment.
    try:
        sub = await owned_subscription(attempt.user_id, attempt.subscription_id)
        if sub.status == "trialing":
            if not attempt.confirmed_at or (
                datetime.now(UTC) - attempt.confirmed_at >= timedelta(hours=23)
            ):
                return attempt.response("processing", error_code="recovery_required")
            if (
                sub.trial_end is None
                or sub.trial_end <= datetime.now(UTC).timestamp() + 300
            ):
                return attempt.response(
                    "processing",
                    retry_after_seconds=3,
                    error_code=(
                        "trial_ending"
                        if sub.items.data[0].price.id != attempt.terms.price_id
                        else None
                    ),
                )
            trial, sub = await conversion_trial(attempt.user_id)
            if not attempt.terms.same_charge_as(
                await quote_terms(
                    trial,
                    sub,
                    attempt.terms.plan,
                    accepted_price_id=attempt.terms.price_id,
                )
            ):
                return attempt.response("processing", error_code="terms_changed")
            try:
                # Stripe applies a pending update only once its invoice is
                # paid, so a declined card or an unfinished bank check leaves
                # the trial running, and the invoice page takes another card.
                # allow_incomplete ended the trial before the charge went
                # through. The pending update's metadata needs the newer API.
                await stripe_call(
                    stripe.Subscription.modify_async,
                    attempt.subscription_id,
                    trial_end="now",
                    proration_behavior="none",
                    payment_behavior="pending_if_incomplete",
                    metadata={"pro_activation_attempt_id": attempt.id},
                    idempotency_key=f"pro-activation:{attempt.id}",
                    stripe_version=PENDING_UPDATE_API_VERSION,
                    **subscription_item_update(sub, attempt.terms.price_id),
                )
            finally:
                await credit.invalidate_billing_lookups(attempt.customer_id)
        return await activation_status(attempt)
    except Exception:
        logger.exception("Confirmed activation needs recovery for %s", attempt.id)
        return attempt.response("processing", retry_after_seconds=3)


async def _payment_status(
    user_id: str,
    sub: BillingSubscription,
    response: ActivationResponse,
    *,
    unconfirmed_trial: bool = False,
) -> ActivationResponse:
    invoice = sub.latest_invoice
    if invoice:
        response.invoice_id = invoice.id
    if sub.status in ("canceled", "incomplete_expired") or (
        invoice and invoice.status in ("void", "uncollectible")
    ):
        response.status = "failed"
        response.error_code = "payment_canceled"
        response.retry_after_seconds = None
        return response
    if sub.pending_update and invoice and invoice.status == "open":
        # The trial runs on until this invoice is paid.
        return await _open_invoice_status(sub, invoice, response)
    if (
        sub.status == "trialing"
        and response.terms
        and await matches_trial_source(user_id, sub, response.terms)
        and sub.items.data[0].price.id != response.terms.price_id
    ):
        response.status = "confirmation_required" if unconfirmed_trial else "processing"
        response.retry_after_seconds = None if unconfirmed_trial else 3
        return response
    paid_plan = await is_paid_activation_subscription(
        user_id, sub, response.terms.price_id if response.terms else None
    )
    if paid_plan is not True:
        response.status = "not_applicable" if paid_plan is False else "processing"
        response.error_code = (
            "not_paid_activation_subscription"
            if paid_plan is False
            else "plan_unavailable"
        )
        response.retry_after_seconds = None if paid_plan is False else 3
        return response
    if (
        sub.status != "trialing"
        and response.terms
        and sub.items.data[0].price.id != response.terms.price_id
    ):
        response.status = "not_applicable"
        response.error_code = "plan_changed"
        response.retry_after_seconds = None
        return response
    if sub.status == "trialing" and (
        unconfirmed_trial
        or (response.terms and sub.items.data[0].price.id != response.terms.price_id)
    ):
        if (
            response.terms is None
            or sub.items.data[0].price.id != response.terms.price_id
        ):
            response.error_code = "terms_changed"
            return response
        response.status = "confirmation_required"
        response.retry_after_seconds = None
        return response
    if invoice and invoice.status == "paid":
        result = await reconcile_paid_activation(
            user_id,
            sub.id,
            expected_price_id=response.terms.price_id if response.terms else None,
        )
        if result is not None:
            response.status = "ready"
            response.retry_after_seconds = None
            response.invoice_id = result.invoice_id
            response.usage_reset = result.usage_reset
            response.activation_id = result.activation_id
        return response
    if invoice and invoice.status == "open":
        return await _open_invoice_status(sub, invoice, response)
    return response


async def _open_invoice_status(
    sub: BillingSubscription, invoice: BillingInvoice, response: ActivationResponse
) -> ActivationResponse:
    response.hosted_invoice_url = invoice.hosted_invoice_url
    response.status = "payment_required"
    response.retry_after_seconds = None
    payment_intent_id = await invoice_payment_intent(invoice)
    if payment_intent_id:
        intent = await stripe_call(
            stripe.PaymentIntent.retrieve_async,
            payment_intent_id,
        )
        if intent.customer != sub.customer:
            raise ActivationUnavailable("Payment ownership could not be established")
        if intent.status == "requires_action":
            response.status = "action_required"
        elif intent.status in ("processing", "succeeded"):
            response.status = "processing"
            response.retry_after_seconds = 3
    return response


async def _require_attempt(user_id: str, attempt_id: str) -> ActivationAttempt:
    attempt = await get_attempt(user_id, attempt_id)
    if attempt is None:
        raise ActivationNotFound("Activation was not found")
    return attempt
