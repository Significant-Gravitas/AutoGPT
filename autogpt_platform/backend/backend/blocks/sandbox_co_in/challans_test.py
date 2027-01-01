"""Checking a challan, against the replies in Sandbox's API reference."""

import pytest

from backend.blocks.sandbox_co_in._fake_sandbox_test import (
    envelope,
    fake_sandbox,
    refusal,
    reply,
    run,
)
from backend.blocks.sandbox_co_in.challans import GetIndiaTaxChallanStatusBlock

STATUS = "POST /it/compliance/portal/public/tax-payment/challan/payment-status"
ENTITY = "in.co.sandbox.it.compliance.tax_payment.challan.payment_status"
ASKED = {
    "crn": "26091000054321",
    "pan_or_tan": "abcps1234k",
    "taxpayer_consented": True,
    "reason": "Confirm advance tax payment for TY 2026-27",
}


async def check(**inputs: object) -> dict:
    return await run(GetIndiaTaxChallanStatusBlock(), **{**ASKED, **inputs})


async def test_a_paid_challan_says_the_day_in_india():
    # Sandbox's "Paid" example: 1789151400000 is midnight on 12 September 2026 in
    # India, still 11 September in UTC.
    paid = {
        "@entity": f"{ENTITY}.response",
        "crn": "26091000054321",
        "pan": "ABCPS1234K",
        "status": "paid",
        "paid_date_epoch": 1789151400000,
    }
    with fake_sandbox() as sandbox:
        sandbox.on(STATUS, envelope(paid))
        outputs = await check()
    assert sandbox.only(STATUS)["json"] == {
        "@entity": f"{ENTITY}.request",
        "crn": "26091000054321",
        "pan": "ABCPS1234K",
        "consent": "Y",
        "reason": "Confirm advance tax payment for TY 2026-27",
    }
    assert outputs == {"status": "paid", "paid": True, "paid_on": "2026-09-12"}


@pytest.mark.parametrize(
    "status", ["payment_not_initiated", "payment_failed", "expired", "a_new_one"]
)
async def test_an_unpaid_challan_has_no_paid_day(status: str):
    with fake_sandbox() as sandbox:
        sandbox.on(STATUS, envelope({"crn": "26110300012345", "status": status}))
        outputs = await check(crn="26110300012345")
    assert outputs == {"status": status, "paid": False, "paid_on": ""}


@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"crn": "26091000054321", "status": ""},
        {"crn": "26091000054321", "status": None},
    ],
)
async def test_a_reply_without_a_status_is_not_read_as_any_status(answer: dict):
    with fake_sandbox() as sandbox:
        sandbox.on(STATUS, envelope(answer))
        with pytest.raises(Exception, match="could not be read"):
            await check()


async def test_a_tan_is_sent_as_a_tan():
    with fake_sandbox() as sandbox:
        sandbox.on(
            STATUS, envelope({"status": "paid", "paid_date_epoch": 1789151400000})
        )
        await check(pan_or_tan="AHMA12345A")
    sent = sandbox.only(STATUS)["json"]
    assert sent["tan"] == "AHMA12345A" and "pan" not in sent


async def test_an_unknown_crn_is_refused_with_sandboxs_reason():
    with fake_sandbox() as sandbox:
        sandbox.on(STATUS, reply(refusal(400, "Invalid CRN"), 400))
        with pytest.raises(ValueError, match=r"\(Sandbox said: Invalid CRN\)"):
            await check(crn="26110399999999")


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        ({"taxpayer_consented": False}, "needs the taxpayer's consent"),
        ({"crn": "2611"}, "14 digits"),
        ({"pan_or_tan": "AB12"}, "neither a PAN"),
        ({"reason": "advance tax"}, "at least 20 characters"),
    ],
)
async def test_nothing_is_sent_until_the_check_can_be_made(changes: dict, says: str):
    with fake_sandbox() as sandbox:
        with pytest.raises(ValueError, match=says):
            await check(**changes)
    assert sandbox.calls == []
