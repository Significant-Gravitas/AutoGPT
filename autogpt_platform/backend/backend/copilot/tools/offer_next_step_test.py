"""What ``offer_next_step`` keeps of the result the Expert gives with the
step, without a database: its conclusion leads, its points are findings, and
at most one caveat goes last."""

import pytest

from backend.copilot.tools.offer_next_step import OfferNextStepTool, _found

# What a comparison of social scheduling tools came back with: two caveats
# around one finding, the caveat first.
CAVEAT_FIRST = [
    "Prices come from each vendor's own page, not review sites",
    "Buffer covers all six networks you use",
    "Reviews and reliability were not checked",
]


@pytest.mark.parametrize("said", ["**My pick is Buffer.**", "_My pick is Buffer._"])
def test_a_marked_conclusion_is_kept_without_its_marks(said):
    """The reply showed the pick in bold; the card shows the same sentence,
    plain, rather than leaving it out."""
    found = _found({"found": said})

    assert (found.found, found.left_out) == ("My pick is Buffer.", [])


@pytest.mark.parametrize(
    "points, kept",
    [
        (
            CAVEAT_FIRST,
            [
                "Buffer covers all six networks you use",
                "Prices come from each vendor's own page, not review sites",
            ],
        ),
        (
            [
                "Prices come from each vendor's own page, not review sites",
                "Reviews and reliability were not checked",
                "Prices may change, so check before you buy",
            ],
            ["Prices come from each vendor's own page, not review sites"],
        ),
        (
            [
                "Note: prices are as of this week",
                "Buffer covers all six networks you use",
                "Later is best for Instagram",
            ],
            [
                "Buffer covers all six networks you use",
                "Later is best for Instagram",
                "Note: prices are as of this week",
            ],
        ),
        (
            ["**Buffer** covers all six networks you use"],
            ["Buffer covers all six networks you use"],
        ),
    ],
)
def test_findings_come_first_and_one_caveat_goes_last(points, kept):
    assert _found({"points": points}).points == kept


@pytest.mark.parametrize(
    "points",
    [
        [
            "Sales and refunds both match the ledger",
            "No total needed a fix",
            "The report is ready to share",
        ],
        [
            "Buffer does not support TikTok",
            "Hootsuite has the best analytics",
            "Later is best for Instagram",
        ],
        [
            "Buffer is based on a per-channel price",
            "Later came from a fork of an older tool",
            "Hootsuite has not changed its price since 2023",
        ],
        [
            "Pricing as of December 2026: $6",
            "Buffer has the lowest price for six networks",
        ],
    ],
)
def test_findings_stay_findings_in_the_order_given(points):
    """A finding that holds a "not", says where a thing itself came from or
    what it is based on, or gives a date is no caveat: none is moved or
    left out."""
    assert _found({"points": points}).points == points


def test_the_expert_is_asked_for_its_conclusion_and_findings_with_one_caveat_last():
    """Nothing asked for findings, so the Expert gave caveats as its points;
    the tool's own words now ask for the conclusion and the findings that
    back it up."""
    properties = OfferNextStepTool().parameters["properties"]

    assert "conclusion" in properties["found"]["description"].lower()
    points = properties["points"]["description"].lower()
    assert "finding" in points and "caveat" in points


def test_the_question_is_asked_plain_and_under_15_words():
    """The tool refuses a longer question or one with a short form, so its
    own words say so before the first try."""
    ask = OfferNextStepTool().parameters["properties"]["ask"]["description"]

    assert "under 15 words" in ask
    assert "short form" in ask


def test_a_caveat_past_the_first_is_not_named_as_left_out():
    """The Expert is told only of what a card may not show: a second
    caveat is dropped by the order, not refused."""
    found = _found(
        {
            "points": [
                "Prices come from each vendor's own page, not review sites",
                "Reviews and reliability were not checked",
            ]
        }
    )

    assert (found.points, found.left_out) == (
        ["Prices come from each vendor's own page, not review sites"],
        [],
    )
