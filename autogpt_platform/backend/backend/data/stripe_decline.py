"""Why a card was declined, in our words.

Stripe writes some decline messages for the merchant, not the cardholder ("If
the customer is off session, ask them to return to your application…", "You can
try to charge this card again after 24 hours"), so its text is never shown."""

import stripe

_DECLINED = "Your card was declined."
_WRONG_NUMBER = "Your card number is wrong."
_WRONG_CVC = "Your card's security code is wrong."
_WRONG_EXPIRY = "Your card's expiry date is wrong."
_WRONG_ADDRESS = "Your card's billing address is wrong."
# By Stripe's decline code, or its error code when it sends no decline code.
# A lost, stolen or suspicious card is only "declined": Stripe asks merchants
# not to say more.
_REASONS = {
    "incorrect_number": _WRONG_NUMBER,
    "invalid_number": _WRONG_NUMBER,
    "incorrect_cvc": _WRONG_CVC,
    "invalid_cvc": _WRONG_CVC,
    "invalid_expiry_month": _WRONG_EXPIRY,
    "invalid_expiry_year": _WRONG_EXPIRY,
    "incorrect_address": _WRONG_ADDRESS,
    "incorrect_zip": _WRONG_ADDRESS,
    "incorrect_postal_code": _WRONG_ADDRESS,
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


# The bank or Stripe had trouble, not the card: Stripe says to try again.
_TEMPORARY = frozenset(
    {
        "approve_with_id",
        "issuer_not_available",
        "processing_error",
        "reenter_transaction",
        "try_again_later",
    }
)


def is_temporary(error: stripe.CardError) -> bool:
    return any(code in _TEMPORARY for code in _codes(error))


def decline_reason(error: stripe.CardError) -> str:
    if is_temporary(error):
        return "Your bank couldn't process the payment right now."
    known = (_REASONS[code] for code in _codes(error) if code in _REASONS)
    return next(known, _DECLINED)


def _codes(error: stripe.CardError) -> tuple[str | None, str | None]:
    return error.error.decline_code if error.error else None, error.code
