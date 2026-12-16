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
            (
                "My pick is Buffer.\n\nIf Instagram matters most, I'd recommend "
                "Later instead.",
            ),
            "My pick is Buffer.",
            id="a pick before a conditional alternative",
        ),
        pytest.param(
            (
                "My pick is Buffer.\n\nFor photos alone, I'd recommend Later "
                "instead.",
            ),
            "My pick is Buffer.",
            id="a stated pick before a softer word for another",
        ),
        pytest.param(
            ("**I'd recommend Later for photos.**\n\nMy pick is Buffer " "overall.",),
            "My pick is Buffer overall.",
            id="a stated pick before a bold softer one",
        ),
        pytest.param(
            (
                "When it comes to price, my pick is Buffer.\n\nI can find the "
                "best value plan for you next.",
            ),
            "When it comes to price, my pick is Buffer.",
            id="a pick before an offer",
        ),
        pytest.param(
            ("Instead of Hootsuite, my pick is Buffer.",),
            "Instead of Hootsuite, my pick is Buffer.",
            id="a pick over another",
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
        pytest.param("word " * 5_000 + "**My pick is Buffer.**", id="a late pick"),
        pytest.param("**" * 10_000, id="bold marks"),
        pytest.param("a_" * 10_000, id="underscores"),
        pytest.param("My pick is " + "very " * 5_000 + "good.", id="a long pick"),
        pytest.param(
            "[" * 19_990 + "\n**My pick is Buffer.**", id="a line of brackets"
        ),
        pytest.param("[a" * 9_995 + "\n**My pick is Buffer.**", id="a line of links"),
        pytest.param(
            "Buffer is cheap. " * 150 + "**My pick is Buffer.**",
            id="a pick at the end of a long line",
        ),
    ],
)
def test_a_long_reply_is_read_in_bounded_time(reply):
    """Only whole lines in the first 20,000 characters of a reply are read,
    and no line longer than 2,000 characters, so a pick past them is not
    seen, and no reply makes the read take long."""
    started = time.monotonic()

    assert reply_conclusion(_turn(reply), after_sequence=0) is None
    assert time.monotonic() - started < 10


@pytest.mark.parametrize(
    "line",
    [
        pytest.param("[" * 1_990, id="unclosed brackets"),
        pytest.param("[a" * 995, id="unclosed links"),
    ],
)
def test_no_line_makes_the_read_take_long(line):
    """The most a turn's reply is read: three replies of whole lines, each
    line just under the length a paragraph may have. Every pattern goes
    over a line once, so reading it all takes a few milliseconds; a link
    pattern that went back over the line once per bracket took about a
    second."""
    reply = "\n".join([line] * (20_000 // (len(line) + 1)))
    rows = _turn(reply, reply, reply)
    # The work is this thread's own, so its time is counted, not the
    # runner's wall clock.
    started = time.thread_time()

    reply_conclusion(rows, after_sequence=0)

    assert time.thread_time() - started < 0.3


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
                "Buffer is based on a per-channel price",
                "Later came from a fork of an older tool",
                "Pricing as of December 2026: $6",
            ],
            [
                "Buffer is based on a per-channel price",
                "Later came from a fork of an older tool",
                "Pricing as of December 2026: $6",
            ],
            id="findings on where a thing came from or a date",
        ),
        pytest.param(
            [
                "Totals are based on the export you sent",
                "All figures came from the vendors' own pages",
                "Buffer covers all six networks you use",
            ],
            [
                "Buffer covers all six networks you use",
                "Totals are based on the export you sent",
            ],
            id="where the figures come from is a caveat",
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


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param("## My pick", id="a heading"),
        pytest.param(
            "**My recommendation**\n\nBuffer is the cheapest.", id="a bold label"
        ),
        pytest.param("Want me to go with Buffer?", id="a question"),
        pytest.param("Tell me which one to go with.", id="go with mid-sentence"),
        pytest.param("| Buffer | best value |\n|---|---|", id="a table row"),
        pytest.param("> My pick is Later.", id="a quote"),
        pytest.param("**Summary**\n\nAll three are compared.", id="a bold heading"),
        pytest.param("**All done.**", id="a short bold line"),
        pytest.param(
            "If Instagram matters most, I'd recommend Later instead.",
            id="a conditional alternative",
        ),
        pytest.param(
            "Should you post mostly video, the best fit is Later.",
            id="an alternative on a condition",
        ),
        pytest.param(
            "All three steps are done. If you tell me your budget, I can find "
            "the best option for you.",
            id="an offer",
        ),
        pytest.param(
            "I can find the best value plan for you next.", id="an offer with I can"
        ),
        pytest.param("Let me know and I'd recommend a plan.", id="an offer that asks"),
        pytest.param(
            "I'll go with Buffer for now and set it up tomorrow.",
            id="a plan for what comes next",
        ),
        pytest.param(
            "Instead, I'd recommend Later for photos.", id="another way instead"
        ),
    ],
)
def test_a_line_that_states_no_conclusion_is_not_taken(reply):
    assert reply_conclusion(_turn(reply), after_sequence=0) is None


@pytest.mark.parametrize(
    "replies",
    [
        pytest.param(
            ("My pick is Later.", "On a second look, my pick is buffer.com."),
            id="an older pick behind a newer one with an address",
        ),
        pytest.param(
            ("I'd go with Later for photos.", "**My pick is the Buffer job.**"),
            id="a weaker sentence behind a bold pick a card may not show",
        ),
    ],
)
def test_when_the_best_sentence_cannot_be_shown_no_other_is_taken(replies):
    """Only the best sentence is tried: a weaker or older one may name
    another pick, so the card says the task finished instead."""
    assert reply_conclusion(_turn(*replies), after_sequence=0) is None


def test_a_third_finding_comes_before_a_caveat():
    points = [
        "Reviews and reliability were not checked",
        "Buffer covers all six networks you use",
        "Hootsuite has the best analytics",
        "Later is best for Instagram",
    ]

    assert ordered_points(points) == points[1:]
