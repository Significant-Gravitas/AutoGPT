"""When level 1 logs a task that needs the person in its event log (pure):
``needs_you`` as it starts to, and again whenever what it waits on changes
in words, naming the kind of ask. Kept for analytics; Otto's task email
reads only the entry of an ask it knows by its words."""

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.level1 import derive, task_changes
from backend.copilot.tasks.level1_test import NOW, _facts
from backend.data.expert_task_models import (
    APPROVAL_ASK,
    QUESTION_ASK,
    WORDS_ASKS,
    ExpertTaskResult,
)

S = ExpertTaskStatus
ONE = "Your OK on 1 action"
TWO = "Your OK on 2 actions"
ANSWER = "Your answer"


def _events(**facts):
    task_facts = _facts(**facts)
    decision = derive(task_facts)
    assert decision is not None
    return task_changes(task_facts, decision, turn_id="t", last_sequence=5, now=NOW)


@pytest.mark.parametrize(
    "before, facts, waiting_on, ask",
    [
        (ONE, {"waiting_approvals": 2}, TWO, APPROVAL_ASK),
        (TWO, {"waiting_approvals": 1}, ONE, APPROVAL_ASK),
        (ONE, {"question_open": True}, ANSWER, QUESTION_ASK),
        (ANSWER, {"waiting_approvals": 1}, ONE, APPROVAL_ASK),
        (
            ONE,
            {"rows": {"sign_in_needed": True}},
            "You to connect an account",
            "sign_in",
        ),
    ],
)
def test_new_words_while_the_task_needs_you_are_logged(before, facts, waiting_on, ask):
    changes, events = _events(status=S.NEEDS_YOU, waiting_on=before, **facts)

    assert (changes.status, changes.waiting_on) == (None, waiting_on)
    assert [e.kind for e in events] == ["needs_you", "keeper_decision"]
    assert events[0].data == {"waiting_on": waiting_on, "ask": ask}


@pytest.mark.parametrize(
    "before, facts",
    [
        (ONE, {"waiting_approvals": 1}),
        (ANSWER, {"question_open": True}),
        (ANSWER, {"question_open": True, "waiting_approvals": 1}),
    ],
)
def test_the_same_words_are_not_logged_again(before, facts):
    """Whatever changed behind them (another card for an answered one, a new
    question for an answered one), the same words log nothing."""
    _, events = _events(status=S.NEEDS_YOU, waiting_on=before, **facts)

    assert "needs_you" not in [e.kind for e in events]


@pytest.mark.parametrize(
    "facts, ask",
    [
        ({"waiting_approvals": 1}, APPROVAL_ASK),
        ({"question_open": True}, QUESTION_ASK),
        ({"rows": {"sign_in_needed": True}}, "sign_in"),
        ({"paused": True}, "paused"),
        ({"result": ExpertTaskResult(to_check=1)}, "unconfirmed"),
    ],
)
def test_each_needs_you_entry_names_its_kind_of_ask(facts, ask):
    """Otto's task email knows an approval or a question by itself, and any
    other ask by its words and the entry that names it one of WORDS_ASKS."""
    _, events = _events(**facts)

    [asked] = [e for e in events if e.kind == "needs_you"]
    assert asked.data["ask"] == ask
    assert (ask in WORDS_ASKS) == (ask not in (APPROVAL_ASK, QUESTION_ASK))
