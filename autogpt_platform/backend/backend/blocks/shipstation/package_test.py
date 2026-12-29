"""Tracking a package and voiding its label."""

import pytest

from backend.blocks.shipstation._fake_shipstation_test import (
    SANDBOX_KEY,
    fake_shipstation,
    page,
    run,
)
from backend.blocks.shipstation.tracking import ShipStationTrackPackageBlock
from backend.blocks.shipstation.void_label import ShipStationVoidLabelBlock
from backend.util.exceptions import BlockExecutionError

LABELS = "GET /labels"
VOID = "PUT /labels/se-1/void"
TRACKING = {
    "tracking_number": "1Z9",
    "status_code": "IT",
    "status_description": "In Transit",
    "carrier_status_description": None,
    "ship_date": None,
    "estimated_delivery_date": "2026-11-05T23:59:00Z",
    "actual_delivery_date": None,
    "exception_description": None,
    "events": [
        {
            "occurred_at": "2026-11-03T12:32:00Z",
            "description": "Arrived",
            "city_locality": "OCEANSIDE",
            "state_province": "CA",
            "postal_code": "92056",
            "country_code": "",
            "company_name": "",
        }
    ],
}


async def test_a_package_is_followed_by_its_label():
    with fake_shipstation() as fake:
        fake.on("GET /labels/se-1/track", TRACKING)
        out = await run(ShipStationTrackPackageBlock(), label_id="se-1")
    assert (out["status"], out["description"]) == ("in_transit", "In Transit")
    assert (out["expected_on"], out["delivered_at"]) == ("2026-11-05", "")
    assert out["events"] == [
        {
            "time": "2026-11-03T12:32:00+00:00",
            "description": "Arrived",
            "place": "OCEANSIDE, CA 92056",
        }
    ]
    assert out["is_test"] is False


async def test_a_tracking_number_leads_to_the_newest_label_still_in_use():
    found = [
        {"label_id": "se-1", "created_at": "2026-11-01T00:00:00Z"},
        {"label_id": "se-2", "created_at": "2026-11-02T00:00:00Z"},
        {"label_id": "se-3", "created_at": "2026-11-03T00:00:00Z", "voided": True},
    ]
    with fake_shipstation() as fake:
        fake.on(LABELS, page("labels", found))
        fake.on("GET /labels/se-2/track", TRACKING)
        out = await run(ShipStationTrackPackageBlock(), tracking_number=" 1Z9 ")
    assert fake.sent(LABELS)[0]["params"]["tracking_number"] == "1Z9"
    assert out["label_id"] == "se-2"


async def test_times_can_be_shown_in_the_shops_own_zone():
    delivered = {**TRACKING, "actual_delivery_date": "2026-11-05T01:30:00Z"}
    with fake_shipstation() as fake:
        fake.on("GET /labels/se-1/track", delivered)
        out = await run(
            ShipStationTrackPackageBlock(), label_id="se-1", time_zone="America/Chicago"
        )
    assert out["delivered_at"] == "2026-11-04T19:30:00-06:00"
    assert out["events"][0]["time"] == "2026-11-03T06:32:00-06:00"
    # A day without a time stays the day it was sent as.
    assert out["expected_on"] == "2026-11-05"


async def test_an_unknown_time_zone_asks_nothing():
    with fake_shipstation() as fake:
        with pytest.raises(BlockExecutionError, match="not a time zone"):
            await run(
                ShipStationTrackPackageBlock(), label_id="se-1", time_zone="Texas"
            )
    assert fake.calls == []


async def test_a_label_id_that_would_change_the_path_is_not_followed():
    with fake_shipstation() as fake:
        fake.on(LABELS, page("labels", [{"label_id": "../shipments"}]))
        with pytest.raises(BlockExecutionError, match="not a ShipStation label ID"):
            await run(ShipStationTrackPackageBlock(), tracking_number="1Z9")
    assert fake.routes == [LABELS]


async def test_a_number_from_elsewhere_is_explained():
    with fake_shipstation() as fake:
        fake.on(LABELS, page("labels", []))
        with pytest.raises(BlockExecutionError, match="bought in ShipStation"):
            await run(ShipStationTrackPackageBlock(), tracking_number="1Z9")


@pytest.mark.parametrize("inputs", [{}, {"label_id": "se-1", "tracking_number": "1"}])
async def test_a_package_is_named_one_way(inputs):
    with fake_shipstation() as fake:
        with pytest.raises(BlockExecutionError, match="either a tracking number"):
            await run(ShipStationTrackPackageBlock(), **inputs)
    assert fake.calls == []


async def test_a_sandbox_label_is_marked_whatever_the_key():
    with fake_shipstation() as fake:
        fake.on("GET /labels/se-test-2128728/track", {"status_code": "IT"})
        out = await run(ShipStationTrackPackageBlock(), label_id="se-test-2128728")
    assert out["is_test"] is True


async def test_a_sandbox_package_is_marked_and_a_new_status_is_unknown():
    with fake_shipstation() as fake:
        fake.on("GET /labels/se-1/track", {**TRACKING, "status_code": "ZZ"})
        out = await run(
            ShipStationTrackPackageBlock(), key=SANDBOX_KEY, label_id="se-1"
        )
    assert (out["is_test"], out["status"]) == (True, "unknown")


@pytest.mark.parametrize(
    ("answer", "voided", "says"),
    [
        ({"approved": True, "message": "Refund\n submitted."}, True, "Refund submit"),
        (
            {
                "approved": False,
                "message": "No.",
                "reason_code": "label_already_used",
            },
            False,
            "already scanned it. No.",
        ),
        (
            {
                "approved": False,
                "message": "No.",
                "reason_code": "label_already_voided",
            },
            True,
            "voided before",
        ),
        ({"approved": False, "message": None}, False, ""),
    ],
)
async def test_voiding_reports_what_the_carrier_decided(answer, voided, says):
    with fake_shipstation() as fake:
        fake.on(VOID, answer)
        out = await run(ShipStationVoidLabelBlock(), label_id=" se-1 ")
    assert fake.routes == [VOID]
    assert fake.sent(VOID)[0]["json"] is None
    assert out["voided"] is voided
    assert says in out["message"]
    assert out["label_id"] == "se-1"
