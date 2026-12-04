"""The words a card shows when no model wrote them, and the check every
line a model writes must pass."""

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.keeper_fixtures import steps
from backend.copilot.tasks.words import (
    RESULT_MAX_CHARS,
    TITLE_MAX_CHARS,
    card_line,
    claims_done,
    fallback_result,
    fallback_standing,
    fallback_title,
)
from backend.data.expert_task_models import ExpertTaskFile, ExpertTaskResult

S = ExpertTaskStatus


def test_the_fallback_title_is_the_first_step_else_the_ask():
    assert fallback_title(steps(("Book the hotel", "todo")), "Plan my trip") == (
        "Book the hotel"
    )
    assert fallback_title([], "Plan my trip to Lisbon in March") == (
        "Plan my trip to Lisbon in March"
    )
    assert len(fallback_title([], "word " * 50)) <= TITLE_MAX_CHARS


def test_the_fallback_standing_is_the_current_step_or_what_it_waits_on():
    current = steps(("Find", "done"), ("Draft the emails", "doing"), ("Send", "todo"))
    next_up = steps(("Find", "done"), ("Send", "todo"))

    assert fallback_standing(current, S.WORKING, None) == "Draft the emails"
    assert fallback_standing(next_up, S.WORKING, None) == "Send"
    assert (
        fallback_standing(current, S.NEEDS_YOU, "Your OK on 1 action")
        == "Waiting on you: Your OK on 1 action"
    )
    assert fallback_standing([], S.WORKING, None) is None


def test_the_fallback_result_is_finished_with_the_file_names():
    files = [
        ExpertTaskFile(id="f1", name="report.md"),
        ExpertTaskFile(id="f2", name="data.csv"),
    ]
    many = [ExpertTaskFile(id=str(n), name=f"file-{n}.txt") for n in range(80)]

    assert fallback_result(None) == "Finished"
    assert fallback_result(ExpertTaskResult(files=files)) == (
        "Finished: report.md, data.csv"
    )
    assert len(fallback_result(ExpertTaskResult(files=many))) <= RESULT_MAX_CHARS


@pytest.mark.parametrize(
    "line",
    [
        "",
        "   ",
        "x" * 41,
        "Sent the first two\nand the third",
        "**Sending** the emails",
        "# Venue emails",
        "See https://example.com",
        "The agent is sending them",
        "Your workflow graph ran",
        "Copilot sent it",
        "Job done",
    ],
)
def test_a_line_off_the_card_rules_is_refused(line):
    assert card_line(line, 40) is None


@pytest.mark.parametrize(
    "line",
    ["Trip\x00plan", "Trip \ud83d plan", "Trip\u202eplan", "Trip\x07plan"],
)
def test_a_line_with_a_control_format_or_broken_character_is_refused(line):
    assert card_line(line, 40) is None


@pytest.mark.parametrize(
    "line",
    [
        "Confirm refund at refunds-desk.example.com today",
        "Go to www.example.com now",
        "Reply to refunds@example.co.uk",
        "Visit Example.COM.",
    ],
)
def test_a_line_with_a_web_or_mail_address_is_refused(line):
    assert card_line(line, 60) is None


@pytest.mark.parametrize(
    "line",
    ["Saved trip-plan.pdf and notes.md", "Booked for 7 p.m. on the 12th", "Up 2.5%"],
)
def test_file_names_and_abbreviations_are_not_addresses(line):
    assert card_line(line, 60) == line


def test_a_plain_line_is_kept_on_one_line():
    assert card_line("  Drafts ready,  sending next ", 40) == (
        "Drafts ready, sending next"
    )


@pytest.mark.parametrize(
    "line, done",
    [
        ("All done, the task is complete", True),
        ("Everything is finished", True),
        ("The work has been completed", True),
        ("All steps completed", True),
        ("Finished: emailed all three venues", True),
        ("Done, all three venues emailed", True),
        ("Completed every step", True),
        ("Everything's sent", True),
        ("The invoices are all sent and the task is wrapped up", True),
        ("Done: flights booked", True),
        ("All three venue emails sent", True),
        ("Drafts done, sending next", False),
        ("Step 2 is complete", False),
        ("Sent 2 of 3 emails, waiting on the last", False),
        ("Waiting on your OK to send", False),
    ],
)
def test_a_line_that_calls_the_whole_task_done_is_spotted(line, done):
    assert claims_done(line) is done


def test_the_fallbacks_drop_control_characters_a_text_column_refuses():
    named = steps(("Find\x00 flights \ud83d", "doing"))

    assert fallback_standing(named, S.WORKING, None) == "Find flights"
    assert fallback_title(named, "") == "Find flights"
