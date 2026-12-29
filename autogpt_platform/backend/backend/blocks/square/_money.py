"""Square's money amounts, which are whole numbers of a currency's smallest unit.

https://developer.squareup.com/docs/build-basics/working-with-monetary-amounts
Blocks take and return ordinary amounts such as "12.50", worked out with
Decimal and integers only.
"""

from decimal import Decimal

from pydantic import BaseModel

# ISO 4217 minor units, for the currencies that do not have two.
_ZERO_DECIMAL = (
    "BIF CLP DJF GNF ISK JPY KMF KRW PYG RWF UGX UYI VND VUV XAF XOF XPF".split()
)
_THREE_DECIMAL = "BHD IQD JOD KWD LYD OMR TND".split()
_DECIMALS = {
    **dict.fromkeys(_ZERO_DECIMAL, 0),
    **dict.fromkeys(_THREE_DECIMAL, 3),
    "CLF": 4,
}


class Money(BaseModel):
    amount: int | None = None
    currency: str | None = None

    @property
    def units(self) -> int:
        return self.amount or 0


def show(units: int, currency: str) -> str:
    """1250 USD is "12.50"; 1250 JPY is "1250"."""
    return f"{Decimal(units).scaleb(-_decimals(currency)):f}"


def show_money(money: Money | None) -> str:
    return show(money.units, money.currency or "") if money else ""


def units(money: Money | None) -> int:
    return money.units if money else 0


def to_units(amount: Decimal, currency: str) -> int:
    scaled = amount.scaleb(_decimals(currency))
    if scaled != scaled.to_integral_value():
        raise ValueError(
            f"{amount} is not an amount in {currency}, which has "
            f"{_decimals(currency) or 'no'} decimal places."
        )
    return int(scaled)


def _decimals(currency: str) -> int:
    return _DECIMALS.get(currency, 2)
