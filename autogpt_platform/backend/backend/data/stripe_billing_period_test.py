import pytest

from backend.data.stripe_billing_period import BillingPeriod, billing_period

PERIOD = {"current_period_start": 100, "current_period_end": 200}


@pytest.mark.parametrize(
    "subscription",
    [
        {**PERIOD, "items": {"data": [{"id": "si_1"}]}},
        {"items": {"data": [{"id": "si_1", **PERIOD}]}},
    ],
    ids=["acacia", "basil"],
)
def test_the_period_is_read_from_either_shape(subscription):
    assert billing_period(subscription) == BillingPeriod(start=100, end=200)


@pytest.mark.parametrize("subscription", [{}, {"items": {"data": []}}, {"items": None}])
def test_a_subscription_that_names_no_period_has_none(subscription):
    assert billing_period(subscription) == BillingPeriod()
