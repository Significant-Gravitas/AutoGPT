"""A customer's own coupon, which a subscription list can't expand."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
import stripe

from backend.data.stripe_customer_coupon import facts_with_customer_coupons

COUPON = {"id": "free", "object": "coupon", "percent_off": 100.0, "amount_off": None}


def _discount(coupon: str | dict) -> dict:
    return {
        "object": "discount",
        "id": "di_1",
        "source": {"type": "coupon", "coupon": coupon},
        "start": 1,
        "end": None,
    }


def _subscription(sub_id: str, customer: dict | str, discounts: list | None = None):
    return stripe.Subscription.construct_from(
        {
            "id": sub_id,
            "object": "subscription",
            "status": "active",
            "customer": customer,
            "discounts": discounts or [],
            "metadata": {},
        },
        "test-key",
    )


async def _listed(*subscriptions) -> AsyncIterator[stripe.Subscription]:
    for subscription in subscriptions:
        yield subscription


@pytest.fixture
def retrieve(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    async def customer(customer_id: str, **_):
        return stripe.Customer.construct_from(
            {"id": customer_id, "discount": _discount(COUPON)}, "test-key"
        )

    mock = AsyncMock(side_effect=customer)
    monkeypatch.setattr(stripe.Customer, "retrieve_async", mock)
    return mock


@pytest.mark.asyncio
async def test_each_customer_coupon_is_read_once(retrieve):
    facts = await facts_with_customer_coupons(
        _listed(
            *[
                _subscription(
                    f"sub_{n}", {"id": f"cus_{n}", "discount": _discount("free")}
                )
                for n in (1, 2)
            ]
        )
    )

    assert [
        f.customer_discount.percent_off if f.customer_discount else None for f in facts
    ] == [100, 100]
    retrieve.assert_awaited_once_with("cus_1", expand=["discount.source.coupon"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "subscription",
    [
        _subscription("sub_1", {"id": "cus_1", "discount": None}),
        _subscription("sub_1", "cus_1"),
        _subscription(
            "sub_1",
            {"id": "cus_1", "discount": _discount("free")},
            [_discount({**COUPON, "percent_off": 20.0})],
        ),
    ],
    ids=["no-discount", "customer-not-expanded", "own-discount-applies-instead"],
)
async def test_a_coupon_that_does_not_apply_is_not_read(retrieve, subscription):
    [facts] = await facts_with_customer_coupons(_listed(subscription))

    assert facts.customer == "cus_1"
    retrieve.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "now, percent_off",
    [(_discount({**COUPON, "id": "other"}), 100), (None, None)],
    ids=["replaced", "removed"],
)
async def test_a_discount_changed_since_the_list_is_read_as_it_is_now(
    retrieve, now, percent_off
):
    """Kept as the listed id, a plan that is still free would read as paid."""
    retrieve.side_effect = None
    retrieve.return_value = stripe.Customer.construct_from(
        {"id": "cus_1", "discount": now}, "test-key"
    )

    [facts] = await facts_with_customer_coupons(
        _listed(_subscription("sub_1", {"id": "cus_1", "discount": _discount("free")}))
    )

    discount = facts.customer_discount
    assert (discount and discount.percent_off) == percent_off


@pytest.mark.asyncio
async def test_a_coupon_stripe_does_not_answer_for_fails_the_read(retrieve):
    """Read as no discount, a free plan would be reported as a paid one."""
    retrieve.side_effect = stripe.APIConnectionError("down")

    with pytest.raises(stripe.APIConnectionError):
        await facts_with_customer_coupons(
            _listed(
                _subscription("sub_1", {"id": "cus_1", "discount": _discount("free")})
            )
        )
