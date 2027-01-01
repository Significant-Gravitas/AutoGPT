"""Clover's money amounts, which are whole numbers of a currency's smallest unit.

https://docs.clover.com/dev/reference/ordergetorders
Blocks return ordinary amounts such as "12.50", worked out without floats.
"""

from decimal import Decimal

# ISO 4217 gives these no decimal places.
_ZERO_DECIMAL = set("CLP ISK JPY KRW PYG UGX VND XAF XOF XPF".split())


def show(units: int, currency: str) -> str:
    """1250 USD is "12.50"; 1250 JPY is "1250"."""
    decimals = 0 if currency in _ZERO_DECIMAL else 2
    return f"{Decimal(units).scaleb(-decimals):f}"
