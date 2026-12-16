"""The words a card shows when no model wrote them, and the check every
line a model writes must pass."""

import pytest
from prisma.enums import ExpertTaskStatus
from publicsuffixlist import PublicSuffixList

from backend.copilot.tasks import words
from backend.copilot.tasks.keeper_fixtures import steps
from backend.copilot.tasks.words import (
    FILE_EXTENSIONS,
    RESULT_MAX_CHARS,
    SIGN_IN,
    TITLE_MAX_CHARS,
    approvals_line,
    card_line,
    count_in,
    fallback_result,
    fallback_standing,
    fallback_title,
    lower_first,
    unconfirmed_line,
)
from backend.data.expert_task_models import ExpertTaskFile, ExpertTaskResult

S = ExpertTaskStatus


def test_the_fallback_title_is_the_ask_else_the_first_step():
    assert fallback_title(steps(("Book the hotel", "todo")), "Plan my trip") == (
        "Plan my trip"
    )
    assert fallback_title(steps(("Book the hotel", "todo")), "  ") == "Book the hotel"
    assert fallback_title([], "Write this week's report.") == "Write this week's report"
    assert fallback_title([], "Can you find 20 studios?") == "Can you find 20 studios?"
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
        == "Waiting on your OK on 1 action"
    )
    assert fallback_standing(current, S.NEEDS_YOU, SIGN_IN) == (
        "Waiting on you to connect an account"
    )
    assert fallback_standing(
        current, S.NEEDS_YOU, "Can't confirm 1. Please check."
    ) == ("Waiting on you: Can't confirm 1. Please check.")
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
        "Ran three subtasks",
        "Opened a sub-session",
        "Set up the sandbox",
        "Two sandboxes ran",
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
        "Visit refunds-desk\u3002com today",
        "Visit refunds-desk\uff61com today",
        "Visit REFUNDS-DESK\u3002COM today",
        "Visit refunds\u3002desk\u3002co\u3002uk",
        "Visit refunds-desk\ufe12com today",
        "Visit refunds-desk\u3002xn--p1ai today",
        "Go to 192\u3002168\u30020\u30021 to reset",
    ],
)
def test_a_line_with_a_web_or_mail_address_is_refused(line):
    assert card_line(line, 60) is None


@pytest.mark.parametrize("stop", [".", "\u3002"])
@pytest.mark.parametrize(
    "host",
    [
        "caf\u00e9{}com",
        "refunds-desk\u00e9{}com",
        "refunds-desk{}\u0440\u0444",
        "\u4f8b\u3048{}jp",
        "refunds-desk{}\u4e2d\u56fd",
        "refunds-desk\u0301{}com",
        "refunds-desk\u0308{}com",
        "\u0909\u0926\u093e\u0939\u0930\u0923{}\u092d\u093e\u0930\u0924",
        "refunds-desk{}\u092d\u093e\u0930\u0924",
    ],
)
def test_an_address_with_a_letter_outside_ascii_is_refused(host, stop):
    """A host name may hold any letter or mark, and its top-level domain may
    be one of the many outside ASCII; with either full stop it is refused."""
    assert card_line(f"Visit {host.format(stop)} today", 60) is None


@pytest.mark.parametrize("stop", [".", "\u3002", "\uff61"])
@pytest.mark.parametrize(
    "line",
    [
        "サイトはrefunds-desk{}comです",
        "予約はrefunds-desk{}comでお願いします",
        "请访问refunds-desk{}com获取退款",
        "Visit refunds-desk{}com今日",
        "Visit refunds-desk{}comです",
        "詳しくはcafé{}comで確認",
        "返金はrefunds-desk{}中国で",
    ],
)
def test_an_address_with_words_straight_after_it_is_refused(line, stop):
    """Japanese and Chinese put no space after an address in a sentence, so
    the words that follow its top-level domain do not hide it."""
    assert card_line(line.format(stop), 60) is None


@pytest.mark.parametrize(
    "line",
    [
        "送信しました。次は確認します",
        "送信しました\uff61次は確認します",
        "Sent 3。次は確認します",
        "資料はPDF。Excelは後で送ります",
        "已发送给ABC。DEF已确认",
        "送ったのはA。Bはまだです",
        "調べました。世界の動向をまとめます",
        "サーバー。中国では確認中です",
        "送信数は3。中国では確認中です",
    ],
)
def test_an_ideographic_full_stop_in_prose_is_not_an_address(line):
    assert card_line(line, 60) == line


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


def test_the_fallbacks_drop_control_characters_a_text_column_refuses():
    named = steps(("Find\x00 flights \ud83d", "doing"))

    assert fallback_standing(named, S.WORKING, None) == "Find flights"
    assert fallback_title(named, "") == "Find flights"


@pytest.mark.parametrize("count", [1, 2, 12])
def test_a_counted_waiting_line_reads_back_its_count(count):
    assert count_in(approvals_line(count), approvals_line) == count
    assert count_in(unconfirmed_line(count), unconfirmed_line) == count


@pytest.mark.parametrize(
    "line, write",
    [
        (None, approvals_line),
        ("Your answer", approvals_line),
        (approvals_line(2, new=True), approvals_line),
        (unconfirmed_line(2), approvals_line),
        (approvals_line(2), unconfirmed_line),
        ("Paused: 3 runs left today.", unconfirmed_line),
    ],
)
def test_any_other_line_has_no_count(line, write):
    assert count_in(line, write) is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Write this report every week", "write this report every week"),
        ("LinkedIn post every Monday", "LinkedIn post every Monday"),
        ("YouTube recap weekly", "YouTube recap weekly"),
        ("AI notes for the team", "AI notes for the team"),
        ("Plan next week too", "plan next week too"),
    ],
)
def test_lower_first_keeps_a_name_or_an_acronym_as_it_is(text, expected):
    """One rule for the middle of a sentence, used by Home's asks and the
    email: a first word with a capital after its first letter is a name."""
    assert lower_first(text) == expected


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
    ],
)
def test_short_forms_finds_jargon_but_not_a_clock_or_a_name(text, found):
    """Step names and a next step's words carry no short form a customer may
    not know ("PM" for a product manager). PM after a time is the clock, and
    names and initialisms customers read as words pass, since a false refusal
    makes the Expert rewrite a good line."""
    assert words.short_forms(text) == found


def test_the_card_line_check_keeps_a_short_form():
    """``card_line`` also words approval cards and onboarding's idea asks,
    which must not change: the short-form rule lives beside it, not in it."""
    assert card_line("Draft the PM brief", 80) == "Draft the PM brief"
