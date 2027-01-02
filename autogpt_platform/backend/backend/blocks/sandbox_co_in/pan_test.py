"""Verifying a PAN, against the replies in Sandbox's API reference."""

import pytest

from backend.blocks.sandbox_co_in._fake_sandbox_test import (
    envelope,
    fake_sandbox,
    run,
    service_fault,
)
from backend.blocks.sandbox_co_in.pan import VerifyIndiaPANBlock

VERIFY = "POST /kyc/pan/verify"
ASKED = {
    "pan": " xxxpx1234h ",
    "name": "  Tony   Duck ",
    "date_of_birth": "1999-11-10",
    "holder_consented": True,
    "reason": "Checking a new supplier before paying them",
}


def verified(**changes: object) -> dict:
    """Sandbox's "200 - Success Individual 2" example, changed where a test says."""
    return {
        "@entity": "in.co.sandbox.kyc.pan_verification.response",
        "pan": "XXXPX1234H",
        "category": "individual",
        "status": "valid",
        "status_code": "ED",
        "status_description": "Existing and Valid but event marked as Death in ITD database",
        "remarks": "Holder is Deceased",
        "name_as_per_pan_match": True,
        "date_of_birth_match": True,
        "aadhaar_seeding_status": "n",
        **changes,
    }


async def verify(**inputs: object) -> dict:
    return await run(VerifyIndiaPANBlock(), **{**ASKED, **inputs})


async def test_the_check_goes_as_sandbox_asks_and_comes_back_in_plain_words():
    with fake_sandbox() as sandbox:
        sandbox.on(VERIFY, envelope(verified()))
        outputs = await verify()
    assert sandbox.only(VERIFY)["json"] == {
        "@entity": "in.co.sandbox.kyc.pan_verification.request",
        "pan": "XXXPX1234H",
        "name_as_per_pan": "Tony Duck",
        "date_of_birth": "10/11/1999",
        "consent": "Y",
        "reason": "Checking a new supplier before paying them",
    }
    assert outputs == {
        "valid": True,
        "event_marked": True,
        "status": "Existing and Valid but event marked as Death in ITD database",
        "category": "individual",
        "name_matches": True,
        "date_of_birth_matches": True,
        "aadhaar_linked": "no",
        "remarks": "Holder is Deceased",
    }


@pytest.mark.parametrize(
    ("seeding", "linked"),
    [
        ("y", "yes"),
        ("n", "no"),
        ("na", "not_applicable"),
        ("Y", "yes"),
        # Text reads a capital NA as a blank; Sandbox sends a small na.
        ("NA", "unknown"),
        (None, "unknown"),
    ],
)
async def test_the_aadhaar_link_is_named(seeding: str | None, linked: str):
    with fake_sandbox() as sandbox:
        sandbox.on(VERIFY, envelope(verified(aadhaar_seeding_status=seeding)))
        outputs = await verify()
    assert outputs["aadhaar_linked"] == linked


@pytest.mark.parametrize(
    ("changes", "marked"),
    [
        ({"status_code": "E", "remarks": None}, False),
        ({"status_code": "ED", "remarks": "Holder is Deceased"}, True),
        ({"status_code": "EL", "remarks": "Liquidated"}, True),
        ({"status_code": "EM", "remarks": "Merger"}, True),
        ({"status_code": None, "remarks": "Holder is Deceased"}, True),
        ({"status": "invalid", "status_code": "X", "remarks": "Deactivated"}, False),
    ],
    ids=["normal", "died", "liquidated", "merged", "remark alone", "not valid"],
)
async def test_a_valid_pan_with_an_event_on_it_is_marked(changes: dict, marked: bool):
    # A PAN whose holder has died is still "valid", which alone must not read
    # as safe to pay.
    with fake_sandbox() as sandbox:
        sandbox.on(VERIFY, envelope(verified(**changes)))
        outputs = await verify()
    assert outputs["event_marked"] is marked


@pytest.mark.parametrize("answer", [{}, verified(status=""), verified(status=None)])
async def test_a_reply_without_a_status_is_not_read_as_an_invalid_pan(answer: dict):
    with fake_sandbox() as sandbox:
        sandbox.on(VERIFY, envelope(answer))
        with service_fault(502, "could not be read"):
            await verify()


async def test_a_pan_that_is_not_valid_says_so():
    with fake_sandbox() as sandbox:
        sandbox.on(
            VERIFY,
            envelope(
                verified(status="invalid", status_description="Fake PAN", remarks=None)
            ),
        )
        outputs = await verify()
    assert (outputs["valid"], outputs["status"], outputs["remarks"]) == (
        False,
        "Fake PAN",
        "",
    )


@pytest.mark.parametrize(
    ("changes", "says"),
    [
        ({"holder_consented": False}, "consent.*then turn on Holder Consented"),
        ({"reason": "vendor check"}, "at least 20 characters"),
        ({"name": " "}, "Give the name as it is on the PAN card"),
        ({"date_of_birth": "10th Nov 1999"}, "is not a date"),
        ({"pan": "XXXPX123EE"}, "is not a PAN"),
    ],
)
async def test_nothing_is_sent_until_the_check_can_be_made(changes: dict, says: str):
    with fake_sandbox() as sandbox:
        with pytest.raises(ValueError, match=says):
            await verify(**changes)
    assert sandbox.calls == []
