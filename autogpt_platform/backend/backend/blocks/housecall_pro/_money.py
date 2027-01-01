"""Housecall Pro's amounts, which are whole cents.

Blocks take and return ordinary amounts such as "12.50", worked out with
Decimal and integers only.
"""

from decimal import Decimal
from typing import Annotated

from pydantic import Field

Price = Annotated[Decimal, Field(ge=0, max_digits=11, decimal_places=2)]


def dollars(cents: int | None) -> str | None:
    """1250 is "12.50"; an amount Housecall Pro leaves out stays unknown."""
    return None if cents is None else f"{Decimal(cents).scaleb(-2):f}"


def to_cents(amount: Decimal) -> int:
    return int(amount.scaleb(2))
