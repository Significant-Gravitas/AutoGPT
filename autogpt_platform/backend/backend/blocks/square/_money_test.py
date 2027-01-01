"""Amounts in Square's smallest units, in and out."""

from decimal import Decimal

import pytest

from backend.blocks.square._money import Money, show, show_money, to_units

CASES = [
    ("USD", 1250, "12.50"),
    ("USD", 5, "0.05"),
    ("USD", -34, "-0.34"),
    ("JPY", 1250, "1250"),
    ("KWD", 1250, "1.250"),
    ("USD", 0, "0.00"),
    ("USD", 123456789012345678, "1234567890123456.78"),
]


@pytest.mark.parametrize("currency, units, amount", CASES)
def test_an_amount_is_the_same_going_out_and_coming_in(currency, units, amount):
    assert show(units, currency) == amount
    assert to_units(Decimal(amount), currency) == units


@pytest.mark.parametrize("currency, amount", [("JPY", "10.5"), ("USD", "10.005")])
def test_an_amount_finer_than_the_currency_is_refused_not_rounded(currency, amount):
    with pytest.raises(ValueError, match="decimal places"):
        to_units(Decimal(amount), currency)


def test_a_missing_amount_is_blank_but_a_null_one_is_zero():
    assert show_money(None) == ""
    assert show_money(Money(amount=None, currency="USD")) == "0.00"
