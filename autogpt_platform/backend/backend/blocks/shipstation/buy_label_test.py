import asyncio
from unittest.mock import patch

import pytest

from backend.blocks.shipstation._claim import HOLD_SECONDS, SETTLE_SECONDS
from backend.blocks.shipstation._fake_shipstation_test import (
    SANDBOX_KEY,
    fake_shipstation,
    page,
    refusal,
    reply,
    run,
    usd,
)
from backend.blocks.shipstation._labels import TEST_LABEL_REPLY
from backend.blocks.shipstation.buy_label import ShipStationBuyLabelBlock
from backend.blocks.shipstation.rates_test import rate, rates_reply
from backend.util.exceptions import BlockExecutionError, BlockUnknownError

SHIPMENT = "GET /shipments/se-9"
LABELS = "GET /labels"
RATES = "POST /rates"
BUY = "POST /labels/rates/se-55"
RATE = rate("ups_ground", 17.58, rate_id="se-55", rate_type="shipment")
ORDER = {
    "shipment_id": "se-9",
    "carrier_id": "se-1",
    "service_code": "ups_ground",
    "max_price": 17.58,
}


@pytest.fixture
def fake():
    with fake_shipstation() as shipstation:
        shipstation.on(SHIPMENT, {"shipment_id": "se-9", "shipment_status": "pending"})
        shipstation.on(LABELS, page("labels", [], 1, 0))
        shipstation.on(RATES, rates_reply(RATE))
        shipstation.on(BUY, TEST_LABEL_REPLY)
        yield shipstation


async def buy(**changes):
    return await run(ShipStationBuyLabelBlock(), **{**ORDER, **changes})


async def test_a_label_at_exactly_the_maximum_is_bought_once(fake):
    out = await buy(label_size="letter")
    assert fake.routes == [SHIPMENT, SHIPMENT, LABELS, RATES, BUY]
    assert fake.sent(RATES)[0]["json"] == {
        "shipment_id": "se-9",
        "rate_options": {"carrier_ids": ["se-1"], "service_codes": ["ups_ground"]},
    }
    assert fake.sent(BUY)[0]["json"] == {
        "label_format": "pdf",
        "label_layout": "letter",
        "label_download_type": "url",
    }
    assert (out["price_paid"], out["currency"]) == ("17.58", "USD")
    assert out["label_id"] == "se-396884371"
    assert out["tracking_number"] == "1ZYF85760394283643"
    assert out["label_url"].endswith(".pdf")
    assert out["is_test"] is False
    assert out["warnings"] == []


@pytest.mark.parametrize(
    "extra", ["insurance_amount", "confirmation_amount", "other_amount", "tax_amount"]
)
async def test_every_charge_counts_towards_the_maximum(fake, extra):
    fake.on(RATES, rates_reply({**RATE, extra: usd(0.01)}))
    with pytest.raises(BlockExecutionError, match="17.59 USD, over the limit of 17.58"):
        await buy()
    assert BUY not in fake.routes


@pytest.mark.parametrize(
    ("price", "says"),
    [
        ({"shipping_amount": {"currency": "gbp", "amount": 1}}, "1.00 GBP, but max"),
        ({"tax_amount": {"currency": "cad", "amount": 1}}, "one clear price"),
    ],
)
async def test_a_price_that_cannot_be_compared_buys_nothing(fake, price, says):
    fake.on(RATES, rates_reply({**RATE, **price}))
    with pytest.raises(BlockExecutionError, match=says):
        await buy()
    assert BUY not in fake.routes


async def test_the_maximum_can_be_in_another_currency(fake):
    fake.on(
        RATES,
        rates_reply({**RATE, "shipping_amount": {"currency": "gbp", "amount": 9}}),
    )
    await buy(currency="gbp")
    assert BUY in fake.routes


@pytest.mark.parametrize("status", ["completed", "processing"])
async def test_a_repeated_run_does_not_buy_a_second_label(fake, status):
    label = {**TEST_LABEL_REPLY, "status": status}
    fake.on(LABELS, page("labels", [label]))
    with pytest.raises(BlockExecutionError, match="already has label se-396884371"):
        await buy()
    assert fake.sent(LABELS)[0]["params"]["shipment_id"] == "se-9"
    assert BUY not in fake.routes


async def test_two_runs_at_once_buy_one_label(fake):
    """The first is held at its label check until the second has been refused, or
    has got as far as the check too, where it would find no label either."""
    go_on = asyncio.Event()

    async def no_labels_yet() -> dict:
        if fake.routes.count(LABELS) == 2:
            go_on.set()
        await go_on.wait()
        return page("labels", [], 1, 0)

    async def buy_and_let_go():
        try:
            return await buy()
        finally:
            go_on.set()

    fake.on(LABELS, no_labels_yet)
    async with asyncio.timeout(30):
        bought, refused = await asyncio.gather(
            buy_and_let_go(), buy_and_let_go(), return_exceptions=True
        )
    assert isinstance(bought, dict) and bought["label_id"] == "se-396884371"
    assert "Another run is buying" in str(refused)
    assert (fake.routes.count(LABELS), fake.routes.count(BUY)) == (1, 1)


async def test_a_label_voided_just_after_it_was_bought_says_how_long_to_wait(fake):
    await buy()
    with pytest.raises(
        BlockExecutionError, match="just voided.*2 minutes.*30 minutes after"
    ):
        await buy()


async def test_a_new_key_for_the_account_does_not_get_around_the_claim(fake):
    fake.on(BUY, TimeoutError())
    with pytest.raises(Exception, match="may have been bought"):
        await buy()
    with pytest.raises(BlockExecutionError, match="Another run is buying"):
        await buy(key="another-live-key")
    assert fake.routes.count(BUY) == 1


async def test_someone_without_the_shipment_cannot_claim_it(fake):
    fake.on(SHIPMENT, refusal("not_found", status=404))
    with pytest.raises(BlockExecutionError, match="no such record"):
        await buy()
    assert fake.redis.seconds_left == {}


async def test_other_shipments_and_the_sandbox_are_not_held_up(fake):
    await buy()
    fake.on("GET /shipments/se-10", {"shipment_id": "se-10"})
    await buy(shipment_id="se-10")
    await buy(key=SANDBOX_KEY)
    assert fake.routes.count(BUY) == 3


@pytest.mark.parametrize(
    "route, answer", [(LABELS, reply({}, 503)), (BUY, refusal("insufficient_funds"))]
)
async def test_a_run_that_bought_nothing_can_be_repeated(fake, route, answer):
    fake.on(route, answer)
    with pytest.raises(Exception):
        await buy()
    assert fake.redis.seconds_left == {}


async def test_a_purchase_without_a_clear_answer_is_not_repeated_blind(fake):
    fake.on(BUY, TimeoutError())
    with pytest.raises(Exception, match="may have been bought"):
        await buy()
    with pytest.raises(BlockExecutionError, match="tried to buy one a short while ago"):
        await buy()
    assert list(fake.redis.seconds_left.values()) == [HOLD_SECONDS]
    assert fake.routes.count(BUY) == 1


async def test_slow_checks_leave_the_purchase_its_full_time(fake):
    async def never(*args):
        await asyncio.Event().wait()

    with (
        patch("backend.blocks.shipstation.buy_label.CHECK_SECONDS", 0),
        patch("backend.blocks.shipstation.buy_label.current_price", never),
        pytest.raises(BlockUnknownError, match="nothing was bought"),
    ):
        await buy()
    assert BUY not in fake.routes
    assert fake.redis.seconds_left == {}


async def test_a_bought_label_frees_the_shipment_once_it_can_be_listed(fake):
    await buy()
    assert list(fake.redis.seconds_left.values()) == [SETTLE_SECONDS]


async def test_nothing_is_bought_when_the_claim_cannot_be_made(fake):
    fake.redis.down = True
    with pytest.raises(BlockUnknownError, match="nothing was bought"):
        await buy()
    assert fake.routes == [SHIPMENT]


@pytest.mark.parametrize(
    "changes",
    [{"voided": True}, {"status": "voided"}, {"is_return_label": True}],
)
async def test_a_voided_or_return_label_does_not_block_a_new_one(fake, changes):
    fake.on(SHIPMENT, {"shipment_id": "se-9", "shipment_status": "label_purchased"})
    fake.on(LABELS, page("labels", [{**TEST_LABEL_REPLY, **changes}]))
    await buy()
    assert BUY in fake.routes


async def test_more_labels_than_were_read_may_hold_one_in_use(fake):
    voided = {**TEST_LABEL_REPLY, "voided": True}
    fake.on(LABELS, page("labels", [voided] * 100, pages=2))
    with pytest.raises(BlockExecutionError, match="may still be in use"):
        await buy()
    assert BUY not in fake.routes


@pytest.mark.parametrize("status", ["cancelled", "processing", "label_purchased"])
async def test_a_shipment_that_needs_no_label_gets_none(fake, status):
    fake.on(SHIPMENT, {"shipment_id": "se-9", "shipment_status": status})
    with pytest.raises(BlockExecutionError, match="Nothing was bought"):
        await buy()
    assert BUY not in fake.routes


async def test_only_the_chosen_carrier_and_service_are_bought(fake):
    fake.on(
        RATES,
        rates_reply(
            rate("ups_saver", 1, rate_id="se-1"),
            {**RATE, "carrier_id": "se-2", "rate_id": "se-2"},
            RATE,
        ),
    )
    await buy()
    assert fake.routes[-1] == BUY


async def test_a_service_with_no_price_says_why(fake):
    refused = {**RATE, "error_messages": ["Weight is over the limit"]}
    fake.on(RATES, rates_reply(invalid_rates=[refused]))
    with pytest.raises(BlockExecutionError, match="Weight is over the limit"):
        await buy()
    assert BUY not in fake.routes


async def test_several_package_types_are_never_guessed(fake):
    box = {**RATE, "package_type": "medium_flat_rate_box", "rate_id": "se-56"}
    letter = {**RATE, "package_type": "flat_rate_envelope"}
    fake.on(RATES, rates_reply(box, letter))
    with pytest.raises(
        BlockExecutionError, match="flat_rate_envelope, medium_flat_rate_box"
    ):
        await buy()
    assert BUY not in fake.routes
    await buy(package_type="flat_rate_envelope")
    options = fake.sent(RATES)[-1]["json"]["rate_options"]
    assert options["package_types"] == ["flat_rate_envelope"]
    assert fake.routes[-1] == BUY


@pytest.mark.parametrize("answer", [TimeoutError(), reply(b"", 504), reply(b"{}")])
async def test_a_purchase_with_no_clear_answer_says_where_to_look(fake, answer):
    fake.on(BUY, answer)
    with pytest.raises(Exception, match="may have been bought.*se-9 before trying"):
        await buy()
    assert fake.routes.count(BUY) == 1


async def test_too_little_balance_passes_on_what_shipstation_did(fake):
    fake.on(BUY, refusal("insufficient_funds", "The label could not be voided.", 402))
    with pytest.raises(BlockExecutionError, match="Add funds.*could not be voided"):
        await buy()


async def test_a_label_made_with_an_error_is_not_a_success(fake):
    fake.on(BUY, {**TEST_LABEL_REPLY, "status": "error"})
    with pytest.raises(BlockExecutionError, match="se-396884371.*reports an error"):
        await buy()


async def test_a_label_that_cost_more_than_quoted_says_so(fake):
    fake.on(BUY, {**TEST_LABEL_REPLY, "insurance_cost": usd(2)})
    out = await buy()
    assert out["price_paid"] == "19.58"
    assert "19.58 USD, over the limit of 17.58" in out["warnings"][0]


@pytest.mark.parametrize(
    "cost",
    [{"shipment_cost": None}, {"insurance_cost": {"currency": "cad", "amount": 2}}],
    ids=["none given", "two currencies"],
)
async def test_a_label_without_a_clear_cost_is_not_said_to_be_too_dear(fake, cost):
    fake.on(BUY, {**TEST_LABEL_REPLY, **cost})
    out = await buy()
    assert out["price_paid"] == ""
    (warning,) = out["warnings"]
    assert "gave no clear cost" in warning
    assert "void" not in warning.lower()


async def test_what_the_carrier_warned_about_is_passed_on(fake):
    fake.on(RATES, rates_reply({**RATE, "warning_messages": ["Home surcharge"]}))
    fake.on(BUY, {**TEST_LABEL_REPLY, "status": "processing", "label_download": None})
    out = await buy()
    assert out["warnings"][0] == "Home surcharge"
    assert "still making this label" in out["warnings"][1]
    assert out["label_url"] == ""


async def test_a_sandbox_purchase_is_marked_as_a_test(fake):
    out = await buy(key=SANDBOX_KEY)
    assert out["is_test"] is True and out["label"]["is_test"] is True


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf"), None])
async def test_a_purchase_needs_a_real_maximum(fake, limit):
    with pytest.raises(ValueError):
        await buy(max_price=limit)
    assert fake.calls == []
