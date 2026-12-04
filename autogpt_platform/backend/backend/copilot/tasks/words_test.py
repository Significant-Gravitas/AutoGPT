"""The words a card shows when no model wrote them, and the check every
line a model writes must pass."""

import pytest
from prisma.enums import ExpertTaskStatus
from publicsuffixlist import PublicSuffixList

from backend.copilot.tasks.keeper_fixtures import steps
from backend.copilot.tasks.words import (
    FILE_EXTENSIONS,
    RESULT_MAX_CHARS,
    TITLE_MAX_CHARS,
    card_line,
    fallback_result,
    fallback_standing,
    fallback_title,
    standing_line,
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
        "Confirm at refunds-desk.zip today",
        "Confirm at refunds.mov today",
        "Open refunds.md for the form",
        "Pay at refunds.py",
        "Go to 192.168.0.1 to reset",
        "Visit refunds\uff0ecom today",
        "Visit \uff52\uff45\uff46\uff55\uff4e\uff44\uff53.com today",
    ],
)
def test_a_line_with_a_web_or_mail_address_is_refused(line):
    assert card_line(line, 60) is None


@pytest.mark.parametrize(
    "line",
    ["Saved trip-plan.pdf and notes.txt", "Booked for 7 p.m. on the 12th", "Up 2.5%"],
)
def test_file_names_and_abbreviations_are_not_addresses(line):
    assert card_line(line, 60) == line


def test_no_file_name_ending_let_through_is_a_top_level_domain():
    suffixes = PublicSuffixList(accept_unknown=False)

    assert [end for end in FILE_EXTENSIONS if suffixes.is_public(end)] == []


def test_a_plain_line_is_kept_on_one_line():
    assert card_line("  Drafts ready,  sending next ", 40) == (
        "Drafts ready, sending next"
    )


@pytest.mark.parametrize(
    "line",
    [
        "Drafting the venue emails",
        "Waiting on your OK to send 3 emails",
        "Comparing hotels near the venue for March 3 to 5",
        "Sending the last two emails",
    ],
)
def test_a_standing_line_says_what_is_being_done_or_waited_on(line):
    assert standing_line(line) == line


@pytest.mark.parametrize(
    "line",
    [
        "All done, the task is complete",
        "Everything is finished",
        "All three venue emails sent",
        "Done: flights booked",
        "Emails sent to all three venues",
        "Your flights are booked",
        "Flights booked",
        "Request delivered",
        "Nothing left to do",
        "Nothing more to do",
        "Flights booked, all set",
        "Your trip is ready",
        "Venues have the emails now",
        "Sent 2 of 3 emails, waiting on the last",
        "Booking is in place",
        "Booking's fine",
        "Waiting on nothing, flights booked",
        "Wrapping up, everything sent",
        "Finishing up, all set",
        "Checking out: the hotel is paid",
        "Waiting on you, the emails went out",
        "Waiting on you, flights \uff42\uff4f\uff4f\uff4b\uff45\uff44",
    ],
)
def test_a_standing_line_that_reports_anything_done_is_refused(line):
    assert standing_line(line) is None


def test_a_standing_line_keeps_the_card_rules():
    assert standing_line("Sending the emails to www.example.com") is None
    assert standing_line("The agent is sending them") is None


def test_the_fallbacks_drop_control_characters_a_text_column_refuses():
    named = steps(("Find\x00 flights \ud83d", "doing"))

    assert fallback_standing(named, S.WORKING, None) == "Find flights"
    assert fallback_title(named, "") == "Find flights"
