"""The Expert's conclusion, read from the reply that finished a task (pure):
the sentence that states the result, the plain line a card may lead with,
and points that keep findings first with at most one caveat, last."""

import time

import pytest

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    call_row,
    tool_row,
    user_row,
)
from backend.copilot.tasks.conclusion import (
    FOUND_MAX_CHARS,
    MAX_POINTS,
    POINT_MAX_CHARS,
    found_line,
    ordered_points,
    reply_conclusion,
)

# The finishing reply of a comparison of social scheduling tools: what was
# done, a table, the pick in bold, then two caveats as a list.
COMPARISON = (
    "I compared Buffer, Hootsuite and Later and saved the comparison in "
    "scheduling-tools.md.\n\n"
    "| Tool | Price |\n|---|---|\n| Buffer | $6 |\n\n"
    "**My pick is Buffer.** It is the cheapest plan that covers every network "
    "you use.\n\n"
    "- Prices come from each vendor's own page, not review sites\n"
    "- Reviews and reliability were not checked"
)


def _turn(*replies: str) -> list[ChatMessage]:
    """A turn after the customer's message: each reply an assistant row."""
    return [
        user_row(1, "Go on and finish it."),
        *(assistant_row(2 + n, reply) for n, reply in enumerate(replies)),
    ]


def test_the_limits_are_the_card_s():
    assert (FOUND_MAX_CHARS, POINT_MAX_CHARS, MAX_POINTS) == (140, 100, 3)


@pytest.mark.parametrize(
    "replies, conclusion",
    [
        pytest.param(
            ("Here is my plan.", COMPARISON), "My pick is Buffer.", id="the pick"
        ),
        pytest.param(
            (
                "## Recommendation\n\n**Bottom line:** go with Later if Instagram "
                "is your main channel.",
            ),
            "Bottom line: go with Later if Instagram is your main channel.",
            id="a bottom line",
        ),
        pytest.param(
            (
                "I'd recommend Hootsuite for a team of five, since it has "
                "approvals built in.",
            ),
            "I'd recommend Hootsuite for a team of five, since it has approvals "
            "built in.",
            id="a recommendation, not bold",
        ),
        pytest.param(
            ("**Buffer is the best fit for a two-person team.**",),
            "Buffer is the best fit for a two-person team.",
            id="a whole bold line",
        ),
        pytest.param(
            ("My pick is Buffer (see https://buffer.com/pricing).",),
            "My pick is Buffer.",
            id="an address in brackets is dropped",
        ),
        pytest.param(
            ("My pick is [Buffer](https://buffer.com).",),
            "My pick is Buffer.",
            id="a link keeps its words",
        ),
        pytest.param(
            ("**My pick is Buffer.**", "If you only post photos, go with Later."),
            "My pick is Buffer.",
            id="a bold pick before a plain one",
        ),
        pytest.param(
            ("My pick is Later.", "On a second look, my pick is Buffer."),
            "On a second look, my pick is Buffer.",
            id="the newest of two alike",
        ),
        pytest.param(
            ("The weekly report is in report.md, with every total checked.",),
            None,
            id="a report with no conclusion",
        ),
        pytest.param(("All done! I saved the file.",), None, id="only done"),
        pytest.param(("```\nMy pick is Buffer.\n```",), None, id="inside a code block"),
        pytest.param(
            ("My pick is buffer.com for you.",), None, id="an address in the line"
        ),
        pytest.param(
            ("My pick is the Buffer job.",), None, id="a word a card never shows"
        ),
    ],
)
def test_the_sentence_that_states_the_result(replies, conclusion):
    assert reply_conclusion(_turn(*replies), after_sequence=0) == conclusion


def test_only_this_turn_s_replies_are_read():
    rows = [
        user_row(1, "My pick is Later. What is yours?"),
        assistant_row(2, "**My pick is Hootsuite.**"),
        user_row(3, "Go on and finish it."),
        call_row(4, "c-1", "web_search", {"query": "scheduling tools"}),
        tool_row(5, "c-1", {"type": "web_search", "message": "My pick is Later."}),
        assistant_row(6, "All three are compared."),
    ]

    assert reply_conclusion(rows, after_sequence=2) is None


def test_a_sentence_naming_a_tool_the_turn_called_is_not_taken():
    rows = [
        user_row(1, "Go on."),
        call_row(2, "c-1", "TodoWrite", {"todos": []}),
        tool_row(3, "c-1", "Todos have been modified successfully."),
        assistant_row(4, "My pick is TodoWrite for this."),
    ]

    assert reply_conclusion(rows, after_sequence=0) is None


@pytest.mark.parametrize(
    "reply",
    [
        "word " * 5_000 + "**My pick is Buffer.**",
        "**" * 10_000,
        "a_" * 10_000,
        "My pick is " + "very " * 5_000 + "good.",
    ],
)
def test_a_long_reply_is_read_in_bounded_time(reply):
    """Only the first 20,000 characters of a reply are read, so a pick past
    them is not seen, and no reply makes the read take long."""
    started = time.monotonic()

    assert reply_conclusion(_turn(reply), after_sequence=0) is None
    assert time.monotonic() - started < 10


@pytest.mark.parametrize(
    "said, line",
    [
        ("My pick is Buffer.", "My pick is Buffer."),
        ("**My pick is Buffer.**", "My pick is Buffer."),
        ("_My pick is Buffer._", "My pick is Buffer."),
        ("My pick is https://buffer.com", None),
        ("My pick is buffer.com", None),
        ("Use plan 3f2a9c1e-7b4d-4c1a-9e2f-0a1b2c3d4e5f.", None),
        ("Saved as scheduling_tools.md", None),
        ("My pick is the Buffer job.", None),
        ("My pick is Buffer, password: hunter2secret", None),
        ("Pay with card 4242 4242 4242 4242 for Buffer.", None),
        ("My pick is Buffer. " + "It is cheap. " * 12, None),
        ("My pick is Buffer.\nIt is cheap.", None),
    ],
)
def test_a_found_line_is_one_plain_sentence_a_card_may_show(said, line):
    assert found_line(said) == line


@pytest.mark.parametrize(
    "points, kept",
    [
        pytest.param(
            [
                "Prices come from each vendor's own page, not review sites",
                "Buffer covers all six networks you use",
                "Reviews and reliability were not checked",
            ],
            [
                "Buffer covers all six networks you use",
                "Prices come from each vendor's own page, not review sites",
            ],
            id="caveat, finding, caveat",
        ),
        pytest.param(
            [
                "Prices come from each vendor's own page, not review sites",
                "Reviews and reliability were not checked",
                "Prices may change, so check before you buy",
            ],
            ["Prices come from each vendor's own page, not review sites"],
            id="three caveats",
        ),
        pytest.param(
            [
                "Sales and refunds both match the ledger",
                "No total needed a fix",
                "The report is ready to share",
            ],
            [
                "Sales and refunds both match the ledger",
                "No total needed a fix",
                "The report is ready to share",
            ],
            id="findings alone",
        ),
        pytest.param(
            [
                "Buffer does not support TikTok",
                "Hootsuite has the best analytics",
                "Later is best for Instagram",
            ],
            [
                "Buffer does not support TikTok",
                "Hootsuite has the best analytics",
                "Later is best for Instagram",
            ],
            id="findings that hold a no",
        ),
        pytest.param(
            [
                "Keep in mind prices are based on monthly billing",
                "**Buffer** covers all six networks you use",
                "See https://buffer.com/pricing",
                "Later is best for Instagram",
            ],
            [
                "Buffer covers all six networks you use",
                "Later is best for Instagram",
                "Keep in mind prices are based on monthly billing",
            ],
            id="marks off, a link left out, the caveat last",
        ),
    ],
)
def test_points_keep_findings_first_and_at_most_one_caveat_last(points, kept):
    assert ordered_points(points) == kept
