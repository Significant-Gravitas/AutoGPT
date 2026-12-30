"""Which short forms a task card's words may not carry (pure)."""

import pytest

from backend.copilot.tasks.short_forms import short_forms


@pytest.mark.parametrize(
    "text, found",
    [
        ("Draft the PM brief", ["PM"]),
        ("Read the PM's notes", ["PM"]),
        ("Ask QA to check the release", ["QA"]),
        ("Set the KPIs and OKRs for March", ["KPIs", "OKRs"]),
        ("Write the ROI section", ["ROI"]),
        ("Send it at 5:00 PM", []),
        ("Send it at 5 PM", []),
        ("Yes, every Friday at 8:00 AM", []),
        ("Update the CRM and SEO notes", []),
        ("Write the FAQ for the CEO as a PDF", []),
        ("Move the files to AWS", []),
        ("Draft the brief", []),
        ("Review the Q3 PM plan", ["PM"]),
        ("Plan the v2 PM handover", ["PM"]),
        ("Send it at 10:30 AM", []),
    ],
    ids=[
        "PM",
        "PM's",
        "QA",
        "plurals",
        "ROI",
        "a clock with minutes",
        "a clock without minutes",
        "the cards' own repeat button",
        "CRM and SEO read as words",
        "FAQ, CEO and PDF read as words",
        "an app or company name",
        "no short form",
        "a quarter is not a clock",
        "a version is not a clock",
        "a clock with two-digit hours",
    ],
)
def test_short_forms_finds_jargon_but_not_a_clock_or_a_name(text, found):
    """Step names and a next step's words carry no short form a customer may
    not know ("PM" for a product manager). PM after a time is the clock, and
    names and initialisms customers read as words pass, since a false refusal
    makes the Expert rewrite a good line."""
    assert short_forms(text) == found
