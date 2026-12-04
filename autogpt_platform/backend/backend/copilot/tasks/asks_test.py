"""When level 1 logs a task that still needs the person as asked something
new, the date Otto's task email tells each ask from (pure)."""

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


@pytest.mark.parametrize(
    "facts, waiting_on",
    [
        ({"waiting_approvals": 2, "new_approvals": 1}, "Your OK on 2 actions"),
        ({"question_open": True}, "Your answer"),
        ({"rows": {"sign_in_needed": True}}, "You to connect an account"),
    ],
)
def test_a_new_ask_while_the_task_needs_you_is_logged_as_needing_you(facts, waiting_on):
    """Something new is asked with no new status (another approval parked, a
    question that now comes before the approvals, another kind of ask): the
    needs_you event dates the new ask, so Otto's email tells it after its own
    quiet period."""
    task_facts = _facts(status=S.NEEDS_YOU, waiting_on=ONE, **facts)
    decision = derive(task_facts)
    assert decision is not None

    changes, events = task_changes(
        task_facts, decision, turn_id="t", last_sequence=5, now=NOW
    )

    assert (changes.status, changes.waiting_on) == (None, waiting_on)
    assert [e.kind for e in events] == ["needs_you", "keeper_decision"]
    assert events[0].data["waiting_on"] == waiting_on


@pytest.mark.parametrize(
    "before, facts",
    [
        (ONE, {"waiting_approvals": 1, "new_approvals": 1}),
        ("Your answer", {"question_open": True, "rows": {"question_asked": True}}),
    ],
)
def test_the_same_ask_made_anew_in_one_turn_is_logged_again(before, facts):
    """An approval answered and another parked, or a question answered and
    another asked, in one turn: the words are the same, the ask is new."""
    task_facts = _facts(status=S.NEEDS_YOU, waiting_on=before, **facts)
    decision = derive(task_facts)
    assert decision is not None

    changes, events = task_changes(
        task_facts, decision, turn_id="t", last_sequence=5, now=NOW
    )

    assert changes.waiting_on is None
    assert [e.kind for e in events] == ["needs_you", "keeper_decision"]
    assert events[0].data["waiting_on"] == before


@pytest.mark.parametrize(
    "before, facts",
    [
        (ONE, {"waiting_approvals": 1}),
        ("Your OK on 2 actions", {"waiting_approvals": 1}),
        ("Your answer", {"question_open": True}),
        ("Your answer", {"question_open": True, "waiting_approvals": 1}),
    ],
)
def test_the_same_or_a_smaller_ask_is_not_logged_again(before, facts):
    """Nothing new to ask: the same ask still open (a card waiting behind the
    open question included), or fewer approvals left to answer. The person
    was told all of it already."""
    task_facts = _facts(status=S.NEEDS_YOU, waiting_on=before, **facts)
    decision = derive(task_facts)
    assert decision is not None

    _, events = task_changes(
        task_facts, decision, turn_id="t", last_sequence=5, now=NOW
    )

    assert "needs_you" not in [e.kind for e in events]


def test_cards_the_question_hid_are_asked_anew_once_it_is_answered():
    """The open question comes first, so cards parked with it wait behind it;
    once it is answered they are the ask, saved with every card it shows."""
    task_facts = _facts(
        status=S.NEEDS_YOU,
        waiting_on="Your answer",
        waiting_approvals=2,
        waiting_review_ids=["r1", "r2"],
    )
    decision = derive(task_facts)
    assert decision is not None

    changes, events = task_changes(
        task_facts, decision, turn_id="t", last_sequence=5, now=NOW
    )

    assert changes.waiting_on == "Your OK on 2 actions"
    assert [e.kind for e in events] == ["needs_you", "keeper_decision"]
    assert events[0].data == {
        "waiting_on": "Your OK on 2 actions",
        "ask": "approval",
        "review_ids": ["r1", "r2"],
    }


@pytest.mark.parametrize("before", [S.WORKING, S.NEEDS_YOU])
def test_an_approval_ask_is_saved_with_every_card_it_shows(before):
    """A card parked while an older one waits: the ask names both, so the
    email knows which cards it told, whichever ask comes between."""
    task_facts = _facts(
        status=before,
        waiting_on=ONE if before == S.NEEDS_YOU else None,
        waiting_approvals=2,
        new_approvals=1,
        waiting_review_ids=["r1", "r2"],
    )
    decision = derive(task_facts)
    assert decision is not None

    _, events = task_changes(
        task_facts, decision, turn_id="t", last_sequence=5, now=NOW
    )

    [asked] = [e for e in events if e.kind == "needs_you"]
    assert asked.data["review_ids"] == ["r1", "r2"]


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
    task_facts = _facts(**facts)
    decision = derive(task_facts)
    assert decision is not None

    _, events = task_changes(
        task_facts, decision, turn_id="t", last_sequence=5, now=NOW
    )

    [asked] = [e for e in events if e.kind == "needs_you"]
    assert asked.data["ask"] == ask
    assert (ask in WORDS_ASKS) == (ask not in (APPROVAL_ASK, QUESTION_ASK))
