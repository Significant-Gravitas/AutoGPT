"""Identifiers are tidied, and a typo is caught before a call spends anything."""

from datetime import date

import pytest

from backend.blocks.sandbox_co_in import _inputs


@pytest.mark.parametrize(
    ("typed", "sent"),
    [
        ("29AFSPB9500E1ZY", "29AFSPB9500E1ZY"),
        (" 29afspb9500e1zy ", "29AFSPB9500E1ZY"),
        ("29 AFSPB 9500E 1ZY", "29AFSPB9500E1ZY"),
        # A non-resident's GSTIN has another layout, still 15 characters.
        ("9917SGP29002OSR", "9917SGP29002OSR"),
    ],
)
def test_a_gstin_is_tidied(typed: str, sent: str):
    assert _inputs.gstin(typed) == sent


@pytest.mark.parametrize(
    "typed", ["", "29AFSPB9500E1Z", "29AFSPB9500E1ZYX", "29-AFSPB9500E1Z"]
)
def test_a_gstin_that_cannot_be_one_is_refused(typed: str):
    with pytest.raises(ValueError, match="is not a GSTIN"):
        _inputs.gstin(typed)


def test_a_pan_is_tidied_and_checked():
    assert _inputs.pan(" xxxpx1234a ") == "XXXPX1234A"
    with pytest.raises(ValueError, match="is not a PAN"):
        _inputs.pan("XXXPX123EE")


@pytest.mark.parametrize(
    ("typed", "field"),
    [("ABCPS1234K", {"pan": "ABCPS1234K"}), ("ahma12345a", {"tan": "AHMA12345A"})],
)
def test_a_challan_is_asked_about_by_pan_or_tan(typed: str, field: dict):
    assert _inputs.pan_or_tan(typed) == field


def test_something_that_is_neither_pan_nor_tan_is_refused():
    with pytest.raises(ValueError, match="neither a PAN"):
        _inputs.pan_or_tan("AB12")


def test_a_crn_has_fourteen_digits():
    assert _inputs.crn("2609 1000 0543 21") == "26091000054321"
    with pytest.raises(ValueError, match="14 digits"):
        _inputs.crn("2609100005432")


@pytest.mark.parametrize(("typed", "sent"), [("27", "27"), ("7", "07"), (" 07 ", "07")])
def test_a_state_code_has_two_digits(typed: str, sent: str):
    assert _inputs.state_code(typed) == sent


@pytest.mark.parametrize(
    "code",
    ["96", "97", "99"],
    ids=["other country", "other territory", "centre jurisdiction"],
)
def test_the_special_gst_state_codes_are_accepted(code: str):
    assert _inputs.state_code(code) == code


@pytest.mark.parametrize("typed", ["Maharashtra", "0", "39", "95", "98", "270"])
def test_a_state_that_is_not_a_code_is_refused(typed: str):
    with pytest.raises(ValueError, match="not a GST state code"):
        _inputs.state_code(typed)


JANUARY_2027 = date(2027, 1, 1)


@pytest.mark.parametrize(
    ("typed", "today", "sent"),
    [
        ("", JANUARY_2027, "FY 2026-27"),
        ("", date(2026, 4, 1), "FY 2026-27"),
        ("", date(2026, 3, 31), "FY 2025-26"),
        ("2025-26", JANUARY_2027, "FY 2025-26"),
        ("FY 2025-26", JANUARY_2027, "FY 2025-26"),
        ("fy2025-2026", JANUARY_2027, "FY 2025-26"),
        ("2017", JANUARY_2027, "FY 2017-18"),
        ("2099-00", date(2099, 6, 1), "FY 2099-00"),
        ("2099-2100", date(2099, 6, 1), "FY 2099-00"),
    ],
)
def test_a_financial_year_is_written_the_way_sandbox_takes_it(
    typed: str, today: date, sent: str
):
    assert _inputs.financial_year(typed, today) == sent


@pytest.mark.parametrize(
    ("typed", "says"),
    [
        ("2025-27", "is not a financial year"),
        # Four digits have to be the very next year, not just end like it.
        ("2025-2126", "is not a financial year"),
        ("2025-1926", "is not a financial year"),
        ("25-26", "is not a financial year"),
        ("last year", "is not a financial year"),
        ("2016-17", "GST returns exist for financial years 2017-18 to 2026-27"),
        ("2027-28", "GST returns exist for financial years 2017-18 to 2026-27"),
    ],
)
def test_a_year_with_no_gst_returns_is_refused(typed: str, says: str):
    with pytest.raises(ValueError, match=says):
        _inputs.financial_year(typed, JANUARY_2027)


@pytest.mark.parametrize("typed", ["2001-11-11", "11/11/2001", "11-11-2001"])
def test_a_date_of_birth_goes_as_on_the_pan_card(typed: str):
    assert _inputs.date_of_birth(typed) == "11/11/2001"


@pytest.mark.parametrize("typed", ["2001-13-01", "11/31/2001", "yesterday"])
def test_a_date_that_is_not_one_is_refused(typed: str):
    with pytest.raises(ValueError, match="is not a date"):
        _inputs.date_of_birth(typed)


def test_a_lookup_about_a_person_needs_their_consent_and_a_reason():
    holder = {"whose": "the PAN holder's", "field": "Holder Consented"}
    with pytest.raises(
        ValueError,
        match="needs the PAN holder's consent.*then turn on Holder Consented",
    ):
        _inputs.reason_with_consent(False, "Checking a new supplier", **holder)
    with pytest.raises(ValueError, match="at least 20 characters"):
        _inputs.reason_with_consent(True, "  vendor   check  ", **holder)
    assert (
        _inputs.reason_with_consent(True, " Checking a  new supplier ", **holder)
        == "Checking a new supplier"
    )
