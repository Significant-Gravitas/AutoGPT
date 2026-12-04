"""The words on Home cards: the Expert asks in first person. Pure."""

from backend.copilot.tasks.level1 import PAUSED
from backend.copilot.turn_pause import TurnPause
from backend.data.expert_task_models import ExpertTaskStep

from .card_copy import WHY_NOW, idea_ask
from .feed_fixtures import S, compose, task_row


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
