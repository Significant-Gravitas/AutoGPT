"""Level 1 closing a task when its answers settle it, what a task closed
with nothing to show leaves for Home and Otto's email, and the placeholder
title of an Expert's opening question (pure)."""

from datetime import UTC, datetime

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.facts import RowFacts, TaskFacts
from backend.copilot.tasks.level1 import derive, task_changes
from backend.copilot.tasks.words import QUESTION
from backend.data.expert_task_models import (
    ExpertTaskFile,
    ExpertTaskResult,
    ExpertTaskStep,
)

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
S = ExpertTaskStatus


def _steps(*pairs: tuple[str, str]) -> list[ExpertTaskStep]:
    return [ExpertTaskStep.model_validate({"name": n, "state": s}) for n, s in pairs]


def _waited_on_its_question(**changes) -> TaskFacts:
    """A task with no to-do list that waited on the person's answer, which
    came in this run; the turn that took it completed."""
    rows = {"customer_wrote_at": 3} | changes.pop("rows", {})
    base = {
        "outcome": "completed",
        "paused": False,
        "archived": False,
        "question_open": False,
        "waiting_approvals": 0,
        "scheduled": False,
        "status": S.NEEDS_YOU,
        "steps": [],
        "result": None,
        "waiting_on": QUESTION,
        "standing": "Waiting on your answer",
        "rows": RowFacts(fresh=True, **rows),
    }
    return TaskFacts.model_validate(base | changes)


def _written(facts: TaskFacts):
    decision = derive(facts)
    assert decision is not None
    changes, _ = task_changes(facts, decision, turn_id="t", last_sequence=9, now=NOW)
    return decision, changes


def test_a_question_answered_by_a_reply_that_starts_nothing_settles_the_task():
    """The person answered (the opening question's card, or a question in
    the chat) and the Expert's reply left nothing open: no to-do list, no
    card, no schedule. Nothing is left to do, so the task is done."""
    decision = derive(_waited_on_its_question())

    assert decision is not None
    assert (decision.status, decision.reason) == (S.DONE, "answers_settled")


@pytest.mark.parametrize(
    "changes, status",
    [
        ({"question_open": True}, S.NEEDS_YOU),
        ({"rows": {"card_open": True}}, S.NEEDS_YOU),
        ({"waiting_approvals": 1}, S.NEEDS_YOU),
        ({"scheduled": True}, S.SCHEDULED),
        ({"outcome": "cancelled"}, S.WORKING),
        ({"outcome": "failed"}, S.STUCK),
        ({"rows": {"latest_todo": _steps(("Draft the digest", "doing"))}}, S.WORKING),
        ({"rows": {"customer_wrote_at": None}}, S.WORKING),
        ({"status": S.WORKING, "waiting_on": None}, S.WORKING),
    ],
    ids=[
        "another question",
        "the card again",
        "an approval",
        "a schedule",
        "stopped",
        "failed",
        "a to-do list",
        "no answer",
        "it never waited on one",
    ],
)
def test_an_answer_settles_nothing_while_anything_is_left(changes, status):
    decision = derive(_waited_on_its_question(**changes))

    assert decision is not None
    assert decision.status == status
    assert decision.reason != "answers_settled"


def test_a_task_closed_with_nothing_to_show_is_seen_as_it_closes():
    """No file, no count, no step done and no next step: a result card or
    an email would only say it finished, so it is marked seen with the
    write that closes it, at the same moment as its finish."""
    _, changes = _written(_waited_on_its_question())

    assert (changes.status, changes.finished_at, changes.seen_at) == (S.DONE, NOW, NOW)


@pytest.mark.parametrize(
    "changes",
    [
        {"rows": {"files": [ExpertTaskFile(id="f", name="report.md")]}},
        {"result": ExpertTaskResult(sent=1, verb="sent")},
        {"result": ExpertTaskResult(not_sent=1, verb="sent")},
        {"steps": _steps(("Draft the digest", "done"))},
        {"next_step_offered": True},
    ],
    ids=["a file", "a count", "a decline", "a step done", "a next step"],
)
def test_a_task_closed_with_something_to_show_stays_new(changes):
    decision, written = _written(_waited_on_its_question(**changes))

    assert decision.status == S.DONE
    assert written.seen_at is None


def test_the_opening_question_settled_with_nothing_started_closes_quietly():
    """An Expert's opening question ("Getting started") that the person
    skipped, or answered with a reply that starts nothing, was never work:
    it closes as cancelled with its own reason, with no result and nothing
    marked seen, so it is not counted, listed or emailed as finished."""
    decision, changes = _written(_waited_on_its_question(placeholder_title=True))

    assert (decision.status, decision.reason) == (S.CANCELLED, "setup_closed")
    assert (changes.status, changes.seen_at, changes.result) == (
        S.CANCELLED,
        None,
        None,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"rows": {"files": [ExpertTaskFile(id="f", name="report.md")]}},
        {"next_step_offered": True},
        {"result": ExpertTaskResult(sent=1, verb="sent")},
    ],
    ids=["a file", "a next step", "a count"],
)
def test_the_opening_question_with_something_to_show_still_closes_done(changes):
    decision, written = _written(
        _waited_on_its_question(placeholder_title=True, **changes)
    )

    assert decision.status == S.DONE
    assert written.seen_at is None


def test_a_task_that_stays_open_is_not_seen():
    _, changes = _written(_waited_on_its_question(question_open=True))

    assert changes.seen_at is None


def test_the_placeholder_title_gives_way_to_the_first_to_do_item():
    """The opening question's task has no ask to name it ("Getting
    started"); the Expert's first to-do list after the answer names it."""
    plan = _steps(("Set up the weekly digest", "doing"), ("Send it", "todo"))
    facts = _waited_on_its_question(placeholder_title=True, rows={"latest_todo": plan})

    _, changes = _written(facts)

    assert changes.title == "Set up the weekly digest"


@pytest.mark.parametrize("placeholder", [False, True], ids=["named", "no list"])
def test_a_named_task_or_one_with_no_list_keeps_its_title(placeholder):
    plan = _steps(("Set up the weekly digest", "doing"))
    rows = {} if placeholder else {"latest_todo": plan}
    facts = _waited_on_its_question(placeholder_title=placeholder, rows=rows)

    _, changes = _written(facts)

    assert changes.title is None


def _a_reply_saved_a_file(**changes) -> TaskFacts:
    """A task a reply that saved a file started, in that reply's run."""
    report = ExpertTaskFile(id="f", name="report.md")
    return _waited_on_its_question(
        **{
            "status": S.WORKING,
            "waiting_on": None,
            "standing": None,
            "file_reply": True,
            "rows": {"files": [report], "customer_wrote_at": None},
        }
        | changes
    )


def test_a_reply_that_saved_a_file_finishes_its_task_with_the_file():
    decision, changes = _written(_a_reply_saved_a_file())

    assert (decision.status, decision.reason) == (S.DONE, "file_saved")
    assert changes.result is not None
    assert changes.result.summary == "Finished: report.md"
    assert changes.seen_at is None


@pytest.mark.parametrize(
    "changes, status",
    [
        ({"outcome": "cancelled"}, S.WORKING),
        ({"question_open": True}, S.NEEDS_YOU),
        ({"steps": _steps(("Check the numbers", "doing"))}, S.WORKING),
        ({"file_reply": False}, S.WORKING),
    ],
    ids=["stopped", "a question", "a step open", "not a file's task"],
)
def test_a_file_finishes_nothing_while_anything_is_left(changes, status):
    decision = derive(_a_reply_saved_a_file(**changes))

    assert decision is not None
    assert decision.status == status
