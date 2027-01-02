"""Tracking GST returns, against the replies in Sandbox's API reference."""

from datetime import datetime
from unittest.mock import patch

import pytest

from backend.blocks.sandbox_co_in._fake_sandbox_test import (
    envelope,
    fake_sandbox,
    run,
    service_fault,
)
from backend.blocks.sandbox_co_in.gst_returns import TrackIndiaGSTReturnsBlock

TRACK = "POST /gst/compliance/public/gstrs/track"


def filing(kind: str, period: str, filed: str, arn: str) -> dict:
    return {
        "arn": arn,
        "dof": filed,
        "mof": "GSP",
        "ret_prd": period,
        "rtntype": kind,
        "status": "Filed",
        "valid": "Y",
    }


# Part of Sandbox's "200 Filed returns" example, plus a GSTR-3B of the same shape.
FILED = {
    "data": {
        "EFiledlist": [
            filing("GSTR1", "022022", "30-01-2023", "AA3302220002629"),
            filing("GSTR1", "032022", "30-01-2023", "AA3303220002437"),
            filing("GSTR3B", "022022", "15-03-2022", "AB3302220009999"),
        ]
    },
    "status_cd": "1",
}


async def track(**inputs: object) -> dict:
    return await run(
        TrackIndiaGSTReturnsBlock(), **{"gstin": "33ABKCS2033B1ZW", **inputs}
    )


async def test_returns_come_back_latest_first_with_the_latest_of_each():
    with fake_sandbox() as sandbox:
        sandbox.on(TRACK, envelope(FILED))
        outputs = await track(financial_year="2021-22")
    sent = sandbox.only(TRACK)
    assert sent["json"] == {"gstin": "33ABKCS2033B1ZW"}
    assert sent["params"] == {"financial_year": "FY 2021-22"}
    assert [(r["return_type"], r["period"]) for r in outputs["returns"]] == [
        ("GSTR-1", "2022-03"),
        ("GSTR-3B", "2022-02"),
        ("GSTR-1", "2022-02"),
    ]
    assert outputs["returns"][0] == {
        "return_type": "GSTR-1",
        "period": "2022-03",
        "filed_on": "2023-01-30",
        "status": "Filed",
        "arn": "AA3303220002437",
        "filed_through": "GSP",
        "valid": True,
    }
    assert outputs["latest"] == {"GSTR-1": "2022-03", "GSTR-3B": "2022-02"}
    assert outputs["financial_year"] == "FY 2021-22"


@pytest.mark.parametrize("asked", ["GSTR-3B", "gstr 3b", "GSTR3B"])
async def test_one_return_can_be_picked_however_it_is_written(asked: str):
    with fake_sandbox() as sandbox:
        sandbox.on(TRACK, envelope(FILED))
        outputs = await track(financial_year="2021-22", return_type=asked)
    assert [r["arn"] for r in outputs["returns"]] == ["AB3302220009999"]
    assert outputs["latest"] == {"GSTR-3B": "2022-02"}


async def test_a_period_that_cannot_be_read_is_listed_but_never_latest():
    odd = filing("GSTR1", "Q4FY22", "30-04-2022", "AA33Q4220000001")
    with fake_sandbox() as sandbox:
        sandbox.on(TRACK, envelope({"status_cd": "1", "data": {"EFiledlist": [odd]}}))
        outputs = await track(financial_year="2021-22")
    assert [r["period"] for r in outputs["returns"]] == ["Q4FY22"]
    assert outputs["latest"] == {}


async def test_no_returns_filed_is_an_empty_list():
    no_record = {
        "error": {"error_code": "RET13510", "message": "No Record found"},
        "status_cd": "0",
    }
    with fake_sandbox() as sandbox:
        sandbox.on(TRACK, envelope(no_record))
        outputs = await track(financial_year="2021-22")
    assert (outputs["returns"], outputs["latest"]) == ([], {})


@pytest.mark.parametrize(
    "gstn",
    [
        {"status_cd": "1"},
        {"status_cd": "1", "data": {}},
        {"status_cd": "1", "data": {"EFiledlist": None}},
    ],
    ids=["no data", "no list of filings", "a null list of filings"],
)
async def test_a_reply_that_says_nothing_about_filings_is_not_read_as_none(
    gstn: dict,
):
    with fake_sandbox() as sandbox:
        sandbox.on(TRACK, envelope(gstn))
        with service_fault(502, "could not be read"):
            await track(financial_year="2021-22")


async def test_an_empty_list_of_filings_is_no_returns():
    with fake_sandbox() as sandbox:
        sandbox.on(TRACK, envelope({"status_cd": "1", "data": {"EFiledlist": []}}))
        outputs = await track(financial_year="2021-22")
    assert (outputs["returns"], outputs["latest"]) == ([], {})


async def test_a_year_the_gst_network_refuses_is_passed_on():
    bad_year = {
        "error": {
            "error_code": "RTN_22",
            "message": "Please select a valid financial year",
        },
        "status_cd": "0",
    }
    with fake_sandbox() as sandbox:
        sandbox.on(TRACK, envelope(bad_year))
        with pytest.raises(ValueError, match=r"valid financial year \(RTN_22\)"):
            await track(financial_year="2021-22")


async def test_an_empty_year_is_the_current_one_in_india():
    with (
        fake_sandbox() as sandbox,
        patch("backend.blocks.sandbox_co_in._inputs.datetime", wraps=datetime) as clock,
    ):
        clock.now.return_value = datetime(2027, 1, 1, 9, 0)
        sandbox.on(TRACK, envelope(FILED))
        outputs = await track()
    assert sandbox.only(TRACK)["params"] == {"financial_year": "FY 2026-27"}
    assert outputs["financial_year"] == "FY 2026-27"


async def test_a_year_before_gst_is_refused_without_a_request():
    with fake_sandbox() as sandbox:
        with pytest.raises(ValueError, match="GST returns exist for financial years"):
            await track(financial_year="2015-16")
    assert sandbox.calls == []
