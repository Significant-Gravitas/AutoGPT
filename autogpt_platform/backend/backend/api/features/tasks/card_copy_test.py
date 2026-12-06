"""The words on Home cards: the Expert asks in first person. Pure."""

from backend.copilot.tasks.level1 import PAUSED
from backend.copilot.turn_pause import TurnPause
from backend.data.expert_task_models import ExpertTaskStep

from datetime import datetime, timezone

import pytest

from .card_copy import WHY_NOW, approvals_ask, idea_ask
from .feed_fixtures import S, compose, task_row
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
        ("Post an update", 2, "OK to post these 2 updates?"),
        ("Send email to the client", 3, "OK to send these 3 emails to the client?"),
        ("Reply to inquiry", 4, "OK to reply to inquiry, all 4?"),
        ("Approve", 5, "OK to approve, all 5?"),
        ("Book a hotel stay", 2, "OK to book these 2 hotel stays?"),
        ("Run this batch", 2, "OK to run these 2 batches?"),
    ],
)
def test_a_grouped_ask_names_what_the_approvals_are(ask, count, line):
    assert approvals_ask(ask, _parts(count)) == line


def test_one_approval_asks_its_own_headline():
    [part] = _parts(1)
    part.headline = "Create library folder “Client notes”"

    assert approvals_ask("Create library folder", [part]) == (
        "OK to create library folder “Client notes”?"
    )
