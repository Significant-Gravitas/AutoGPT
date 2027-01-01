from datetime import datetime, timezone

import pytest

from backend.blocks.shipstation._fake_shipstation_test import (
    SANDBOX_KEY,
    fake_shipstation,
    page,
    reply,
    run,
    usd,
)
from backend.blocks.shipstation.rates import (
    ShipStationCompareRatesBlock,
    ShipStationEstimateRatesBlock,
)
from backend.util.exceptions import BlockExecutionError, BlockInputError

CARRIERS = "GET /carriers"
RATES = "POST /rates"
ESTIMATE = "POST /rates/estimate"
PARCEL = {
    "from_city": "Austin",
    "from_state": "TX",
    "from_postal_code": "78756",
    "to_city": "San Jose",
    "to_state": "CA",
    "to_postal_code": "95128",
    "weight": 9.6,
}


def rate(service: str, shipping: float, **changes) -> dict:
    return {
        "rate_id": None,
        "rate_type": "quick",
        "carrier_id": "se-1",
        "carrier_friendly_name": "UPS",
        "service_code": service,
        "service_type": service.title(),
        "package_type": None,
        "shipping_amount": usd(shipping),
        "insurance_amount": usd(0),
        "confirmation_amount": usd(0),
        "other_amount": usd(0),
        "delivery_days": None,
        "estimated_delivery_date": None,
        "guaranteed_service": False,
        "trackable": True,
        "validation_status": "valid",
        "warning_messages": [],
        "error_messages": [],
        **changes,
    }


def rates_reply(*rates: dict, **more) -> dict:
    return {"rate_response": {"rates": list(rates), "status": "completed", **more}}


async def compare(**inputs):
    return await run(ShipStationCompareRatesBlock(), shipment_id="se-9", **inputs)


async def test_rates_are_added_up_and_sorted_cheapest_first():
    with fake_shipstation() as fake:
        fake.on(CARRIERS, page("carriers", [{"carrier_id": "se-1"}]))
        fake.on(
            RATES,
            rates_reply(
                rate("ground", 10.1, other_amount=usd(1.52), insurance_amount=usd(1)),
                rate("saver", 9.4),
            ),
        )
        out = await compare()
    assert [(one["service_code"], one["total"]) for one in out["rates"]] == [
        ("saver", "9.40"),
        ("ground", "12.62"),
    ]
    assert out["rates"][0]["currency"] == "USD"


async def test_comparing_saves_nothing_in_the_account():
    with fake_shipstation() as fake:
        fake.on(RATES, rates_reply(rate("ground", 10)))
        await compare(carrier_ids=["se-1"])
    assert fake.sent(RATES)[0]["json"] == {
        "shipment_id": "se-9",
        "rate_options": {"carrier_ids": ["se-1"], "rate_type": "quick"},
    }
    assert fake.routes == [RATES]


async def test_every_page_of_usable_carriers_is_asked():
    with fake_shipstation() as fake:
        fake.on(
            CARRIERS,
            page(
                "carriers",
                [
                    {"carrier_id": "se-1", "connection_status": None},
                    {"carrier_id": "se-2", "disabled_by_billing_plan": True},
                ],
                1,
                2,
            ),
            page(
                "carriers",
                [
                    {"carrier_id": "se-3", "connection_status": "pending_approval"},
                    {"carrier_id": "se-4", "connection_status": "approved"},
                ],
                2,
                2,
            ),
        )
        fake.on(RATES, rates_reply())
        await compare()
    asked = fake.sent(RATES)[0]["json"]["rate_options"]["carrier_ids"]
    assert asked == ["se-1", "se-4"]


async def test_an_account_without_carriers_is_told_so():
    with fake_shipstation() as fake:
        fake.on(CARRIERS, page("carriers", [], 1, 0))
        with pytest.raises(BlockExecutionError, match="no carrier it can use"):
            await compare()


async def test_carriers_that_gave_no_price_are_named_not_hidden():
    with fake_shipstation() as fake:
        fake.on(
            RATES,
            rates_reply(
                rate("ground", 10),
                rate("air", 0, validation_status="invalid", error_messages=["Too big"]),
                rate("mixed", 5, other_amount={"currency": "cad", "amount": 1}),
                invalid_rates=[rate("sea", 0, error_messages=["No customs data"])],
                errors=[{"message": "FedEx is down", "error_code": "unspecified"}],
                status="working",
            ),
        )
        out = await compare(carrier_ids=["se-1"])
    assert [one["service_code"] for one in out["rates"]] == ["ground"]
    assert out["problems"] == [
        "UPS Air: Too big",
        "UPS Mixed: gave no usable price",
        "UPS Sea: No customs data",
        "FedEx is down",
        "Some carriers had not answered yet, so prices are missing.",
    ]


async def test_prices_in_two_currencies_are_not_ranked_against_each_other():
    pounds = {"currency": "gbp", "amount": 20}
    with fake_shipstation() as fake:
        fake.on(
            RATES,
            rates_reply(rate("dollars", 9), rate("pounds", 0, shipping_amount=pounds)),
        )
        out = await compare(carrier_ids=["se-1"])
    assert [one["currency"] for one in out["rates"]] == ["GBP", "USD"]


async def test_duties_are_shown_apart_from_the_total():
    with fake_shipstation() as fake:
        fake.on(RATES, rates_reply(rate("abroad", 20, tax_amount=usd(5))))
        out = await compare(carrier_ids=["se-1"])
    assert out["rates"][0]["total"] == "20.00"
    assert out["rates"][0]["duties_and_taxes"] == "5.00"


async def test_sandbox_prices_are_marked():
    with fake_shipstation() as fake:
        fake.on(RATES, rates_reply())
        assert (await compare(carrier_ids=["se-1"]))["is_test"] is False
        sandbox = await compare(carrier_ids=["se-1"], key=SANDBOX_KEY)
    assert sandbox["is_test"] is True


async def test_an_estimate_sends_the_parcel_as_described(mocker):
    now = datetime(2026, 11, 2, 15, tzinfo=timezone.utc)
    mocker.patch("backend.blocks.shipstation.rates.utc_now", return_value=now)
    with fake_shipstation() as fake:
        fake.on(ESTIMATE, reply([rate("ground", 8.5)]))
        out = await run(
            ShipStationEstimateRatesBlock(),
            **PARCEL,
            weight_unit="kilogram",
            length=30,
            width=20,
            height=10,
            size_unit="centimeter",
            from_country="ca",
            to_home="yes",
            carrier_ids=["se-1"],
        )
    assert fake.sent(ESTIMATE)[0]["json"] == {
        "carrier_ids": ["se-1"],
        "ship_date": "2026-11-02T15:00:00.000Z",
        "from_city_locality": "Austin",
        "from_state_province": "TX",
        "from_postal_code": "78756",
        "from_country_code": "CA",
        "to_city_locality": "San Jose",
        "to_state_province": "CA",
        "to_postal_code": "95128",
        "to_country_code": "US",
        "address_residential_indicator": "yes",
        "weight": {"value": 9.6, "unit": "kilogram"},
        "dimensions": {"unit": "centimeter", "length": 30, "width": 20, "height": 10},
    }
    assert out["rates"][0]["total"] == "8.50"


async def test_a_parcel_without_a_size_sends_none():
    with fake_shipstation() as fake:
        fake.on(ESTIMATE, reply([]))
        await run(ShipStationEstimateRatesBlock(), **PARCEL, carrier_ids=["se-1"])
    assert "dimensions" not in fake.sent(ESTIMATE)[0]["json"]


@pytest.mark.parametrize(
    "wrong",
    [
        {"weight": 0},
        {"weight": float("nan")},
        {"weight": float("inf")},
        {"length": 5},
        {"length": 5, "width": 5, "height": 0},
        {"to_country": "USA"},
        {"to_city": ""},
    ],
)
async def test_a_parcel_that_makes_no_sense_is_never_priced(wrong):
    with fake_shipstation() as fake:
        with pytest.raises((BlockInputError, ValueError)):
            await run(ShipStationEstimateRatesBlock(), **{**PARCEL, **wrong})
    assert fake.calls == []
