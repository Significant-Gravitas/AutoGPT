"""Answers no keeper run has read yet: which tasks carry one, and for how
long. Pure: no database, no clock."""

from datetime import timedelta

import pytest

from backend.copilot.tasks.words import QUESTION, approvals_line, unconfirmed_line
from backend.data.expert_task_reads import GateAnswerRow

from .answered import ANSWER_GRACE, answers_in_flight
from .feed_fixtures import (
    NOW,
    S,
    answered_card,
    approval_link,
    chat_row,
    task_row,
    waiting_card,
)

_AT = NOW - timedelta(seconds=10)
_READ_TO = 10
"""The last row of the chat the keeper read for the task."""


def _in_flight(
    *,
    status=S.NEEDS_YOU,
    waiting_on: str | None = approvals_line(2),
    reviews=None,
    waiting=(),
    chat_status="idle",
    updated_at=_AT,
    now=NOW,
    read_at=NOW - timedelta(hours=1),
    read_to=_READ_TO,
    gate_rows=(),
    **chat_fields,
):
    task = task_row(
        "t", status, waiting_on=waiting_on, last_turn_at=read_at, last_sequence=read_to
    )
    links = [approval_link("t", "r1"), approval_link("t", "r2")]
    if reviews is None:
        reviews = [
            answered_card("r1", approved=True, at=_AT),
            answered_card("r2", approved=False, at=_AT),
        ]
    chat = chat_row(task.session_id, chat_status, updated_at=updated_at, **chat_fields)
    return answers_in_flight(
        task,
        links,
        [link for link in links if link.ref_id in waiting],
        {review.node_exec_id: review for review in reviews},
        chat,
        now,
        gate_rows,
    )


def _result(
    review_id: str,
    outcome: str,
    at=_AT,
    call: str | None = None,
    sequence: int = _READ_TO + 1,
):
    """The result row the gate wrote once the answer's turn ran the call."""
    return GateAnswerRow(
        session_id="chat-t",
        sequence=sequence,
        created_at=at,
        review_id=review_id,
        tool_call_id=call or f"call-{review_id}",
        outcome=outcome,
    )


def _wake(at=_AT, sequence: int = _READ_TO + 1):
    """The row the gate wrote to start the turn that carries the answers."""
    return GateAnswerRow(session_id="chat-t", sequence=sequence, created_at=at)


def test_answered_approvals_are_counted_with_when_they_came():
    answered = _in_flight()

    assert answered is not None
    assert (answered.approved, answered.declined, answered.question) == (1, 1, False)
    assert answered.at == _AT


def test_a_card_answered_for_another_call_is_not_this_links_answer():
    """Review ids repeat across parks: an answer to the same review id
    parked for another call is not the answer to this link's call."""
    other = answered_card("r1", approved=True, at=_AT)
    other = other.model_copy(
        update={"payload": {**other.payload, "tool_call_id": "call-another"}}
    )

    assert _in_flight(reviews=[other]) is None


def test_a_link_still_waiting_on_its_card_means_no_answer_is_in_flight():
    reviews = [answered_card("r1", approved=True, at=_AT), waiting_card("r2")]

    assert _in_flight(reviews=reviews, waiting={"r2"}) is None


@pytest.mark.parametrize(
    "status, waiting_on",
    [
        (S.WORKING, approvals_line(2)),
        (S.STUCK, approvals_line(2)),
        (S.NEEDS_YOU, unconfirmed_line(2)),
        (S.NEEDS_YOU, "The client's reply"),
    ],
    ids=["working", "stuck", "unconfirmed", "words"],
)
def test_only_a_task_waiting_on_approvals_or_an_answer_carries_one(status, waiting_on):
    assert _in_flight(status=status, waiting_on=waiting_on) is None


def test_an_open_question_or_an_archived_chat_carries_no_answer():
    assert _in_flight(question="Which one?", question_asked_at=_AT) is None
    assert _in_flight(archived=True) is None


def test_an_answer_with_no_time_is_bounded_by_the_chats_last_change():
    """A row with no answer time counts from the chat's last status change
    alone; with neither known, only a running chat carries it."""
    undated = [answered_card("r1", approved=True, at=None)]

    assert _in_flight(reviews=undated) is not None
    assert _in_flight(reviews=undated, updated_at=NOW - timedelta(minutes=3)) is None
    assert _in_flight(reviews=undated, updated_at=None) is None
    assert _in_flight(reviews=undated, updated_at=None, chat_status="running")


def test_the_grace_runs_from_the_later_of_the_answer_and_the_chats_last_change():
    edge = NOW - ANSWER_GRACE
    late = NOW - ANSWER_GRACE - timedelta(microseconds=1)
    answered = [answered_card("r1", approved=True, at=edge)]
    old = [answered_card("r1", approved=True, at=late)]

    assert _in_flight(reviews=answered, updated_at=late) is not None
    assert _in_flight(reviews=old, updated_at=late) is None
    assert _in_flight(reviews=old, updated_at=edge) is not None
    assert _in_flight(reviews=old, updated_at=late, chat_status="queued")


def test_a_question_answered_since_the_keeper_read_is_in_flight():
    answered = _in_flight(waiting_on=QUESTION, reviews=[])

    assert answered is not None and answered.question
    assert (answered.approved, answered.declined) == (0, 0)
    assert _in_flight(waiting_on=QUESTION, reviews=[], updated_at=None) is None


def test_a_wait_on_an_answer_with_no_change_since_the_keeper_read_carries_none():
    """An Expert's opening question card leaves no question open on the
    chat, so a chat with none cannot tell an answer came: the chat changed
    since the keeper read it (the answer, the turn it started) or nothing
    was answered. Approvals are read from their cards and need no change."""
    for read_at in (_AT, _AT + timedelta(seconds=1)):
        assert _in_flight(waiting_on=QUESTION, reviews=[], read_at=read_at) is None
    later = _in_flight(waiting_on=QUESTION, reviews=[], read_at=_AT - timedelta(1))
    assert later is not None and later.question
    assert _in_flight(read_at=_AT + timedelta(seconds=1)) is not None


def test_approvals_whose_cards_the_answers_turn_spent_are_read_from_their_results():
    """Running an approved call spends its card, long before the keeper reads
    the reply: the result rows the gate wrote say how each was answered."""
    answered = _in_flight(
        reviews=[],
        chat_status="running",
        gate_rows=[_wake(), _result("r1", "approved"), _result("r2", "rejected")],
    )

    assert answered is not None
    assert (answered.approved, answered.declined, answered.question) == (1, 1, False)
    assert answered.at == _AT


def test_a_card_still_standing_and_a_spent_one_count_together():
    answered = _in_flight(
        reviews=[answered_card("r2", approved=True, at=_AT)],
        chat_status="running",
        gate_rows=[_result("r1", "unknown")],
    )

    assert answered is not None
    assert (answered.approved, answered.declined) == (2, 0)


def test_a_result_for_another_call_or_from_before_the_keepers_read_is_no_answer():
    another = [_result("r1", "approved", call="call-another")]
    before_read = [_result("r1", "approved", sequence=_READ_TO)]
    lapsed = [_result("r1", "expired"), _result("r2", "closed")]

    for rows in (another, before_read, lapsed):
        assert _in_flight(reviews=[], chat_status="running", gate_rows=rows) is None


def test_while_the_answers_turn_runs_a_spent_call_before_its_result_the_wake_says_so():
    """Between the turn spending a card and the call's result row there is
    only the wake: the Expert has the answer, nothing counted yet."""
    answered = _in_flight(reviews=[], chat_status="running", gate_rows=[_wake()])

    assert answered is not None
    assert (answered.approved, answered.declined, answered.question) == (0, 0, False)
    assert answered.at == _AT
    old_wake = [_wake(sequence=_READ_TO)]
    assert _in_flight(reviews=[], chat_status="running", gate_rows=old_wake) is None
    assert _in_flight(reviews=[], chat_status="running") is None


def test_rows_after_the_keepers_read_point_count_however_late_its_write_landed():
    """The keeper reads the chat up to the turn's end and stamps its write
    (``last_turn_at``) only after its levels ran: an answer given in between
    wrote its rows after the read point but before that stamp."""
    written = _AT + timedelta(seconds=5)
    results = [_wake(), _result("r1", "approved"), _result("r2", "rejected")]

    answered = _in_flight(
        reviews=[], chat_status="running", read_at=written, gate_rows=results
    )
    woken = _in_flight(
        reviews=[], chat_status="running", read_at=written, gate_rows=[_wake()]
    )

    assert answered is not None
    assert (answered.approved, answered.declined) == (1, 1)
    assert woken is not None and woken.at == _AT


def test_a_task_the_keeper_has_read_nothing_for_counts_its_chats_rows_from_the_first():
    first = [_wake(sequence=0)]

    answered = _in_flight(reviews=[], chat_status="running", read_to=0, gate_rows=first)

    assert answered is not None
    assert (answered.approved, answered.declined, answered.question) == (0, 0, False)
