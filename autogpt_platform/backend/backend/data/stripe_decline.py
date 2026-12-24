"""Why a card was declined, in our words.

Stripe writes some decline messages for the merchant, not the cardholder ("If
the customer is off session, ask them to return to your application…", "You can
try to charge this card again after 24 hours"), so its text is never shown."""

import stripe

_DECLINED = "Your card was declined."
# By Stripe's decline code, or its error code when it sends no decline code.
# A lost, stolen or suspicious card is only "declined": Stripe asks merchants
# not to say more.
_REASONS = {
    "insufficient_funds": "Your card has insufficient funds.",
    "expired_card": "Your card has expired.",
    "card_velocity_exceeded": "Your card is over its spending limit.",
    "withdrawal_count_limit_exceeded": "Your card is over its spending limit.",
    "card_not_supported": "Your card doesn't support this kind of payment.",
    "currency_not_supported": "Your card doesn't support payments in US dollars.",
    "card_decline_rate_limit_exceeded": (
        "Your card has been declined too many times in the last day."
    ),
}


def decline_reason(error: stripe.CardError) -> str:
    decline_code = error.error.decline_code if error.error else None
    return (
        _REASONS.get(decline_code or "") or _REASONS.get(error.code or "") or _DECLINED
    )
