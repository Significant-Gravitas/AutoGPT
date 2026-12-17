"""When level 1 logs a task that needs the person in its event log (pure):
``needs_you`` as it starts to, again whenever what it waits on changes in
words, and again when it waits on a new item in the same words (a new
question, or a sign-in or a result to check asked again after the person
wrote), naming the kind of ask and the item. Otto's task email tells a
question or a wait in words by the item its latest entry names."""

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.level1 import derive, task_changes
from backend.copilot.tasks.level1_test import NOW, _facts, _held
from backend.data.expert_task_asks import TaskAsks, wait_item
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
SIGN_IN = "You to connect an account"
WROTE = "2026-12-04 09:00:00"
WROTE_AGAIN = "2026-12-04 10:00:00"
TWO_UNCONFIRMED = "Can't confirm 2. Please check."
ONE_UNCONFIRMED = "Can't confirm 1. Please check."
# The person wrote, then an approved action that may have run came back.
CHECK_AFTER_WRITING = {
    "result": ExpertTaskResult(unconfirmed=1, to_check=1),
    "rows": {"customer_wrote_at": 3, "held": [_held("unknown", sequence=5)]},
}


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
    assert events[0].data["waiting_on"] == waiting_on
    assert events[0].data["ask"] == ask


@pytest.mark.parametrize(
    "facts, item",
    [
        (
            {"question_open": True, "asks": TaskAsks(question="question:q2")},
            "question:q2",
        ),
        (
            {"rows": {"sign_in_needed": True}, "asks": TaskAsks(wrote_at=WROTE)},
            wait_item(SIGN_IN, WROTE),
        ),
    ],
)
def test_entering_needs_you_logs_the_item_it_waits_on(facts, item):
    _, events = _events(**facts)

    [asked] = [e for e in events if e.kind == "needs_you"]
    assert asked.data["item"] == item


@pytest.mark.parametrize(
    "before, facts, item",
    [
        (
            ANSWER,
            {"question_open": True, "asks": TaskAsks(question="q:2", logged="q:1")},
            "q:2",
        ),
        (
            SIGN_IN,
            {
                "rows": {"sign_in_needed": True},
                "asks": TaskAsks(wrote_at=WROTE, logged=wait_item(SIGN_IN, None)),
            },
            wait_item(SIGN_IN, WROTE),
        ),
        (
            ONE_UNCONFIRMED,
            CHECK_AFTER_WRITING
            | {
                "asks": TaskAsks(
                    wrote_at=WROTE_AGAIN, logged=wait_item(ONE_UNCONFIRMED, WROTE)
                )
            },
            wait_item(ONE_UNCONFIRMED, WROTE_AGAIN),
        ),
        (
            ONE_UNCONFIRMED,
            CHECK_AFTER_WRITING | {"asks": TaskAsks(wrote_at=WROTE_AGAIN, logged=None)},
            wait_item(ONE_UNCONFIRMED, WROTE_AGAIN),
        ),
        (
            ONE_UNCONFIRMED,
            {
                "result": ExpertTaskResult(unconfirmed=1, to_check=1),
                "asks": TaskAsks(
                    wrote_at=WROTE_AGAIN, logged=wait_item(ONE_UNCONFIRMED, WROTE)
                ),
            },
            wait_item(ONE_UNCONFIRMED, WROTE_AGAIN),
        ),
    ],
    ids=[
        "question",
        "sign-in",
        "result to check",
        "result to check, the entry before named no item",
        "result to check, the run the person wrote in read no item",
    ],
)
def test_a_new_item_in_the_same_words_is_logged(before, facts, item):
    """A new question, a sign-in asked again after the person wrote, or a
    result to check that came back after they wrote: as many as before, but
    each of them new, so the wait starts again. That holds when the entry
    before named no item (its run could not read what the chat asks), and
    when the run the person wrote in could not read it, so the entry comes
    a run later."""
    _, events = _events(status=S.NEEDS_YOU, waiting_on=before, **facts)

    [asked] = [e for e in events if e.kind == "needs_you"]
    assert asked.data == {
        "waiting_on": before,
        "ask": asked.data["ask"],
        "item": item,
        "new_ask": True,
    }


@pytest.mark.parametrize(
    "before, facts",
    [
        (
            ANSWER,
            {"question_open": True, "asks": TaskAsks(question="q:1", logged="q:1")},
        ),
        (
            SIGN_IN,
            {
                "rows": {"sign_in_needed": True},
                "asks": TaskAsks(wrote_at=WROTE, logged=wait_item(SIGN_IN, WROTE)),
            },
        ),
        (ONE, {"waiting_approvals": 1, "asks": TaskAsks(wrote_at=WROTE)}),
    ],
)
def test_the_same_item_in_the_same_words_is_not_logged_again(before, facts):
    _, events = _events(status=S.NEEDS_YOU, waiting_on=before, **facts)

    assert "needs_you" not in [e.kind for e in events]


def test_a_result_to_check_named_late_is_no_new_ask():
    """The entry before named no item, because its run could not read what
    the chat asks, and the person has not written since: the entry naming
    the item now tells the email what it waits on, but nothing was asked
    again."""
    _, events = _events(
        status=S.NEEDS_YOU,
        waiting_on=ONE_UNCONFIRMED,
        result=ExpertTaskResult(unconfirmed=1, to_check=1),
        asks=TaskAsks(wrote_at=WROTE, logged=None),
    )

    [asked] = [e for e in events if e.kind == "needs_you"]
    assert asked.data["item"] == wait_item(ONE_UNCONFIRMED, WROTE)
    assert asked.data["new_ask"] is False


def test_an_approval_entry_names_no_item():
    """Each card is an item of its own, known by its link."""
    _, events = _events(waiting_approvals=1, asks=TaskAsks(wrote_at=WROTE))

    [asked] = [e for e in events if e.kind == "needs_you"]
    assert "item" not in asked.data


@pytest.mark.parametrize(
    "before, facts",
    [
        (ONE, {"waiting_approvals": 1}),
        (ANSWER, {"question_open": True}),
        (ANSWER, {"question_open": True, "waiting_approvals": 1}),
    ],
)
def test_the_same_words_are_not_logged_again(before, facts):
    """Whatever changed behind them (another card for an answered one, a
    question the chat's item read did not reach), the same words log
    nothing."""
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


@pytest.mark.parametrize(
    "before, facts",
    [
        (TWO, {"waiting_approvals": 1}),
        (TWO_UNCONFIRMED, {"result": ExpertTaskResult(unconfirmed=2, to_check=1)}),
        (
            TWO_UNCONFIRMED,
            {
                "result": ExpertTaskResult(unconfirmed=2, to_check=1),
                "asks": TaskAsks(
                    wrote_at=WROTE, logged=wait_item(TWO_UNCONFIRMED, WROTE)
                ),
            },
        ),
        (
            TWO,
            {
                "waiting_approvals": 1,
                "asks": TaskAsks(wrote_at=WROTE_AGAIN, logged=None),
            },
        ),
    ],
)
def test_fewer_of_the_same_ask_is_logged_as_no_new_ask(before, facts):
    """One of two approvals answered, or one of two results checked: the
    email reads the new words, but nothing new was asked. New words make a
    new item for the email, which alone is no new ask, and the person
    writing in the chat does not ask the cards still waiting again."""
    _, events = _events(status=S.NEEDS_YOU, waiting_on=before, **facts)

    [asked] = [e for e in events if e.kind == "needs_you"]
    assert asked.data["new_ask"] is False


@pytest.mark.parametrize(
    "before, facts",
    [
        (ONE, {"waiting_approvals": 2}),
        (ONE_UNCONFIRMED, {"result": ExpertTaskResult(unconfirmed=2, to_check=2)}),
        (ONE, {"question_open": True}),
        (ANSWER, {"waiting_approvals": 2}),
        (ONE_UNCONFIRMED, {"waiting_approvals": 1}),
        (ONE, {"rows": {"sign_in_needed": True}}),
        (
            ANSWER,
            {"question_open": True, "asks": TaskAsks(question="q:2", logged="q:1")},
        ),
        (
            TWO_UNCONFIRMED,
            CHECK_AFTER_WRITING
            | {
                "result": ExpertTaskResult(unconfirmed=2, to_check=2),
                "asks": TaskAsks(
                    wrote_at=WROTE_AGAIN, logged=wait_item(TWO_UNCONFIRMED, WROTE)
                ),
            },
        ),
    ],
)
def test_more_of_an_ask_another_kind_or_a_new_item_is_a_new_ask(before, facts):
    """A card or a result to check added, another kind of ask, a new
    question while the task already waited, or results to check that came
    back after the person wrote: writing cleared the ones before, so even
    fewer than before are all new."""
    _, events = _events(status=S.NEEDS_YOU, waiting_on=before, **facts)

    [asked] = [e for e in events if e.kind == "needs_you"]
    assert asked.data["new_ask"] is True


def test_entering_needs_you_carries_no_new_ask_mark():
    """Entering is the start of a wait; its status change says so."""
    _, events = _events(waiting_approvals=2)

    [asked] = [e for e in events if e.kind == "needs_you"]
    assert "new_ask" not in asked.data
