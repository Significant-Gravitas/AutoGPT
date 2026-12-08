"""The words on Home cards: the Expert asks in first person. Pure."""

import re
from datetime import datetime, timezone

import pytest

from backend.copilot.gate.headline import gated_tools, headline_for
from backend.copilot.gate.reads import read_headline
from backend.copilot.tasks.level1 import PAUSED
from backend.copilot.tasks.words import fallback_title, lower_first
from backend.copilot.turn_pause import TurnPause
from backend.data.expert_task_models import ExpertTaskStep

from .answered import TaskAnswered
from .card_copy import WHY_NOW, answered_line, approvals_ask, idea_ask
from .feed_fixtures import NOW, S, compose, task_row
from .models import ApprovalPart


def test_idea_asks_in_first_person():
    assert (
        idea_ask("Find 20 design agencies in Berlin")
        == "Want me to find 20 design agencies in Berlin?"
    )
    assert idea_ask("LinkedIn posts for the week.") == (
        "Want me to start “LinkedIn posts for the week”?"
    )
    assert idea_ask("A digest of yesterday's orders") == (
        "Want me to start “A digest of yesterday's orders”?"
    )


def test_stuck_names_the_step_that_failed():
    task = task_row(
        "t",
        S.STUCK,
        steps=[
            ExpertTaskStep(name="List them", state="done"),
            ExpertTaskStep(name="Export the invoices", state="failed"),
        ],
    )
    card = compose([task]).cards[0]
    assert card.kind == "stuck"
    assert "Export the invoices" in card.ask


def test_a_task_paused_for_budget_asks_to_carry_on():
    daily = TurnPause(reason="daily").summary
    feed = compose(
        [
            task_row("budget", S.NEEDS_YOU, waiting_on=daily, age_hours=3),
            task_row("plain", S.NEEDS_YOU, waiting_on=PAUSED, age_hours=2),
        ]
    )
    cards = {card.task.id: card for card in feed.cards}
    assert cards["budget"].ask == (
        "I paused to stay within today's budget. Want me to carry on?"
    )
    assert cards["plain"].ask == "I paused. Want me to carry on?"
    for card in cards.values():
        assert card.why_now != WHY_NOW["question"]
        assert card.why_now.startswith("Nothing more runs")


def _parts(count: int) -> list[ApprovalPart]:
    at = datetime(2026, 12, 1, tzinfo=timezone.utc)
    return [
        ApprovalPart(review_id=f"r{n}", tool_call_id=f"c{n}", created_at=at)
        for n in range(count)
    ]


@pytest.mark.parametrize(
    "ask, count, line",
    [
        ("Create library folder", 10, "OK to create these 10 library folders?"),
        ("Post a message", 2, "OK to post these 2 messages?"),
        ("Delete a schedule", 3, "OK to delete these 3 schedules?"),
        ("Set up the trigger", 2, "OK to set up these 2 triggers?"),
        ("Give a teammate a workflow", 3, "OK to give a teammate a workflow, all 3?"),
        ("Forget memories", 3, "OK to forget memories, all 3?"),
        ("Let Max read", 3, "OK to let Max read, all 3?"),
        ("Reply to inquiry", 4, "OK to reply to inquiry, all 4?"),
        ("Approve", 5, "OK to approve, all 5?"),
    ],
)
def test_a_grouped_ask_names_what_the_approvals_are(ask, count, line):
    assert approvals_ask(ask, _parts(count)) == line


def test_a_group_of_one_thing_asks_for_it_by_name():
    parts = _parts(3)
    for part in parts:
        part.headline = "Run “Gmail Send”"

    assert approvals_ask("Run", parts) == "OK to run “Gmail Send”, all 3?"


_ARTICLE_AFTER_COUNT = re.compile(
    r"these \d+ (a|an|the|another|this|these|your|my|our|up)\b"
)


def _grouped_lines() -> list[tuple[str, str]]:
    asks = [headline_for(tool, {}).ask for tool in sorted(gated_tools())]
    reads = [
        read_headline(tool, args, "Max").ask
        for tool in ("web_fetch", "read_workspace_file", "unknown_tool")
        for args in ({}, {"url": "https://example.com/a"})
    ]
    return [(ask, approvals_ask(ask, _parts(3))) for ask in asks + reads]


@pytest.mark.parametrize("ask, line", _grouped_lines())
def test_every_gated_ask_reads_right_as_a_group(ask, line):
    """Every ask the gate can make, grouped: either it names the things
    ("these 3 schedules") or it keeps its own words and counts them."""
    assert line.startswith("OK to ") and line.endswith("?")
    assert not _ARTICLE_AFTER_COUNT.search(line), line
    assert not re.search(r"these \d+ .*\b(a|an|another)\b", line), line
    for word in ask.split():
        if word.endswith("s"):
            assert f"{word}es" not in line, line
    assert not re.search(r"\b\w+eds\b", line), line
    if "these 3" not in line:
        assert line == f"OK to {lower_first(ask)}, all 3?", line


def test_one_approval_asks_its_own_headline():
    [part] = _parts(1)
    part.headline = "Create library folder “Client notes”"

    assert approvals_ask("Create library folder", [part]) == (
        "OK to create library folder “Client notes”?"
    )


_LONG_ASK = "Make a folder for each of my ten clients and put last month invoices in it"


@pytest.mark.parametrize(
    "title, ask",
    [
        ("Write the weekly report", "I finished “Write the weekly report”."),
        ("Write the report.", "I finished “Write the report”."),
        ("Can you find 20 agencies?", "I finished “Can you find 20 agencies?”"),
        ("Hello!", "I finished “Hello!”"),
        (
            fallback_title([], _LONG_ASK),
            "I finished “Make a folder for each of my ten clients and put last…”",
        ),
    ],
)
def test_a_finished_title_is_quoted_with_one_closing_mark(title, ask):
    """A title that ends a sentence of its own ("?", "!", or "…" where it was
    cut) closes the line; any other gets a full stop after the quote."""
    done = task_row("t", S.DONE, finished_at=NOW, title=title)

    [card] = compose([], finished=[done]).cards

    assert card.ask == ask


@pytest.mark.parametrize(
    "approved, declined, question, name, line",
    [
        (3, 2, False, "Nadia", "3 approved. Nadia is on it."),
        (1, 0, False, "Nadia", "1 approved. Nadia is on it."),
        (0, 5, False, "Nadia", "None approved. Nadia is carrying on without them."),
        (0, 1, False, "Nadia", "None approved. Nadia is carrying on without it."),
        (0, 0, True, "Nadia", "Nadia has your answer."),
        (3, 2, False, "", "3 approved."),
        (0, 2, False, "", "None approved."),
        (0, 0, True, "", "Your answer is in."),
    ],
)
def test_an_answer_in_flight_says_what_was_answered_and_who_carries_on(
    approved, declined, question, name, line
):
    answered = TaskAnswered(
        approved=approved, declined=declined, question=question, at=NOW
    )

    assert answered_line(answered, name) == line
