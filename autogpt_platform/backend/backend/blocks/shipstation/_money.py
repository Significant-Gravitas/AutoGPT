"""ShipStation's money amounts: a decimal number and a currency code.

https://docs.shipstation.com/rate-shopping#about-the-response
"""

from decimal import Decimal

from ._records import Record

_CENT = Decimal("0.01")


class Money(Record):
    amount: Decimal = Decimal(0)
    currency: str = ""


def add(*amounts: Money | None) -> Money | None:
    """The sum, or None for amounts in several currencies, which have none. An
    amount of zero counts for nothing, whatever its currency."""
    known = [amount for amount in amounts if amount]
    counted = [amount for amount in known if amount.amount] or known[:1]
    currencies = {amount.currency.upper() for amount in counted}
    if len(currencies) != 1:
        return None
    return Money(
        amount=sum((amount.amount for amount in counted), Decimal(0)),
        currency=currencies.pop(),
    )


def show(amount: Decimal) -> str:
    """At least two decimals, and more only when there are more: 9.4 is "9.40"."""
    rounded = amount.quantize(_CENT)
    return f"{rounded if rounded == amount else amount.normalize():f}"


def show_money(money: Money | None) -> str:
    return show(money.amount) if money else ""
