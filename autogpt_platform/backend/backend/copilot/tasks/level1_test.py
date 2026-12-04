"""Level 1 of the keeper: a task's status from saved facts alone (pure)."""

from datetime import UTC, datetime

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.facts import HeldAnswer, RowFacts, TaskFacts
from backend.copilot.tasks.level1 import derive, link_states, task_changes
from backend.data.expert_task_models import (
    ExpertTaskFile,
    ExpertTaskResult,
    ExpertTaskStep,
)

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
S = ExpertTaskStatus


def _steps(*pairs: tuple[str, str]) -> list[ExpertTaskStep]:
    return [ExpertTaskStep.model_validate({"name": n, "state": s}) for n, s in pairs]


def _held(
    outcome: str, succeeded: bool | None = None, n: int = 1, sequence: int = 0
) -> HeldAnswer:
    return HeldAnswer(
        review_id=f"review-{n}",
        tool_call_id=f"call-{n}",
        tool_name="send_email",
        outcome=outcome,
        succeeded=succeeded,
        sequence=sequence,
    )


def _facts(**changes) -> TaskFacts:
    rows = changes.pop("rows", {})
    base = {
        "outcome": "completed",
        "paused": False,
        "archived": False,
        "question_open": False,
        "waiting_approvals": 0,
        "scheduled": False,
        "status": S.WORKING,
        "steps": _steps(("Find flights", "doing"), ("Book the hotel", "todo")),
        "result": None,
        "waiting_on": None,
        "standing": "Find flights",
        "rows": RowFacts(fresh=True, **rows),
    }
    return TaskFacts.model_validate(base | changes)


ALL_DONE = _steps(("Find flights", "done"), ("Book the hotel", "done"))

# facts -> (status, waiting on), first rule that matches wins.
TABLE = {
    "working": ({}, S.WORKING, None),
    "archived": ({"archived": True}, S.CANCELLED, None),
    "approval waiting": ({"waiting_approvals": 2}, S.NEEDS_YOU, "Your OK on 2 actions"),
    "one approval": ({"waiting_approvals": 1}, S.NEEDS_YOU, "Your OK on 1 action"),
    "question open": ({"question_open": True}, S.NEEDS_YOU, "Your answer"),
    "sign-in": (
        {"rows": {"sign_in_needed": True}},
        S.NEEDS_YOU,
        "You to connect an account",
    ),
    "may have run": (
        {"rows": {"held": [_held("unknown")]}},
        S.NEEDS_YOU,
        "Can't confirm 1. Please check.",
    ),
    "turn failed": ({"outcome": "failed"}, S.STUCK, None),
    "approved but failed": (
        {"rows": {"held": [_held("approved", succeeded=False)]}},
        S.STUCK,
        None,
    ),
    "stopped by the customer": ({"outcome": "cancelled"}, S.WORKING, None),
    "paused": (
        {"paused": True, "rows": {"pause": "Paused: out of today's budget."}},
        S.NEEDS_YOU,
        "Paused: out of today's budget.",
    ),
    "paused, no marker": ({"paused": True}, S.NEEDS_YOU, "Paused. Pick it up in chat."),
    "scheduled": ({"scheduled": True}, S.SCHEDULED, None),
    "all steps done": ({"steps": ALL_DONE}, S.DONE, None),
    "done but scheduled": ({"steps": ALL_DONE, "scheduled": True}, S.SCHEDULED, None),
    "done but waiting": (
        {"steps": ALL_DONE, "waiting_approvals": 1},
        S.NEEDS_YOU,
        "Your OK on 1 action",
    ),
    "done but may have run": (
        {"steps": ALL_DONE, "rows": {"held": [_held("unknown")]}},
        S.NEEDS_YOU,
        "Can't confirm 1. Please check.",
    ),
    "no steps": ({"steps": []}, S.WORKING, None),
    "schedule unknown, was scheduled": (
        {"scheduled": None, "status": S.SCHEDULED, "steps": ALL_DONE},
        S.SCHEDULED,
        None,
    ),
    "schedule unknown": ({"scheduled": None, "steps": ALL_DONE}, S.WORKING, None),
    "may have run in an earlier turn": (
        {"steps": ALL_DONE, "result": ExpertTaskResult(unconfirmed=1, to_check=1)},
        S.NEEDS_YOU,
        "Can't confirm 1. Please check.",
    ),
    "checked in an earlier turn": (
        {"steps": ALL_DONE, "result": ExpertTaskResult(unconfirmed=1)},
        S.DONE,
        None,
    ),
    "the to-do list ticks the rest": (
        {"rows": {"latest_todo": ALL_DONE}},
        S.DONE,
        None,
    ),
    "waiting beats failed": (
        {"waiting_approvals": 1, "outcome": "failed"},
        S.NEEDS_YOU,
        "Your OK on 1 action",
    ),
    "archived beats everything": (
        {"archived": True, "waiting_approvals": 3, "outcome": "failed"},
        S.CANCELLED,
        None,
    ),
}


@pytest.mark.parametrize("case", sorted(TABLE))
def test_facts_decide_the_status(case):
    facts, status, waiting_on = TABLE[case]

    decision = derive(_facts(**facts))

    assert decision is not None
    assert (decision.status, decision.waiting_on) == (status, waiting_on)


def test_nothing_new_in_the_chat_changes_nothing():
    facts = _facts(status=S.NEEDS_YOU, waiting_on="You to connect an account")
    facts.rows.fresh = False

    assert derive(facts) is None


def test_an_archived_chat_cancels_even_with_nothing_new():
    facts = _facts(archived=True)
    facts.rows.fresh = False

    decision = derive(facts)

    assert decision is not None and decision.status == S.CANCELLED


def test_a_failed_turn_fails_the_step_in_progress():
    decision = derive(_facts(outcome="failed"))

    assert decision is not None
    assert decision.steps == _steps(
        ("Find flights", "failed"), ("Book the hotel", "todo")
    )


def test_ticks_from_the_to_do_list_only_move_forward():
    decision = derive(
        _facts(
            steps=_steps(("Find flights", "done"), ("Book the hotel", "doing")),
            rows={
                "latest_todo": _steps(
                    ("Find flights", "todo"),
                    ("Book the hotel", "done"),
                    ("Pack", "todo"),
                )
            },
        )
    )

    assert decision is not None
    assert decision.steps == _steps(
        ("Find flights", "done"), ("Book the hotel", "done"), ("Pack", "todo")
    )


def test_answers_and_files_add_up_on_the_result():
    before = ExpertTaskResult(sent=2, files=[ExpertTaskFile(id="f-1", name="a.pdf")])
    decision = derive(
        _facts(
            result=before,
            rows={
                "held": [
                    _held("approved", n=1),
                    _held("approved", succeeded=True, n=2),
                    _held("rejected", n=3),
                    _held("approved", succeeded=False, n=4),
                    _held("unknown", n=5),
                    _held("expired", n=6),
                    _held("closed", n=7),
                ],
                "files": [
                    ExpertTaskFile(id="f-1", name="a.pdf"),
                    ExpertTaskFile(id="f-2", name="b.csv"),
                ],
            },
        )
    )

    assert decision is not None and decision.result is not None
    assert (
        decision.result.sent,
        decision.result.not_sent,
        decision.result.failed,
        decision.result.unconfirmed,
    ) == (4, 1, 1, 1)
    assert [f.id for f in decision.result.files] == ["f-1", "f-2"]


def test_each_answer_sets_its_approval_links_state():
    decision = derive(
        _facts(
            rows={
                "held": [
                    _held("approved", n=1),
                    _held("approved", succeeded=False, n=2),
                    _held("rejected", n=3),
                    _held("unknown", n=4),
                    _held("expired", n=5),
                ]
            }
        )
    )

    assert decision is not None
    assert [(s.review_id, s.tool_call_id, s.state) for s in link_states(decision)] == [
        ("review-1", "call-1", "approved"),
        ("review-2", "call-2", "failed"),
        ("review-3", "call-3", "rejected"),
        ("review-4", "call-4", "unknown"),
        ("review-5", "call-5", "expired"),
    ]


def test_a_new_status_writes_its_events_and_the_reading_point():
    facts = _facts(waiting_approvals=1)
    decision = derive(facts)
    assert decision is not None

    changes, events = task_changes(
        facts, decision, turn_id="turn-1", last_sequence=40, now=NOW
    )

    assert (changes.status, changes.waiting_on, changes.last_sequence) == (
        S.NEEDS_YOU,
        "Your OK on 1 action",
        40,
    )
    assert changes.last_turn_at == NOW
    assert [e.kind for e in events] == [
        "status_changed",
        "needs_you",
        "keeper_decision",
    ]
    assert {e.level for e in events if e.kind == "keeper_decision"} == {1}
    assert {e.turn_id for e in events} == {"turn-1"}


def test_finishing_closes_the_task_and_clears_what_it_waited_on():
    facts = _facts(status=S.NEEDS_YOU, waiting_on="Your answer", steps=ALL_DONE)
    decision = derive(facts)
    assert decision is not None

    changes, events = task_changes(
        facts, decision, turn_id="t", last_sequence=9, now=NOW
    )

    assert (changes.status, changes.finished_at) == (S.DONE, NOW)
    assert "waiting_on" in changes.clear
    assert [e.kind for e in events] == ["status_changed", "finished", "keeper_decision"]


@pytest.mark.parametrize(
    "facts, kind",
    [
        ({"outcome": "failed"}, "stuck"),
        ({"archived": True}, "cancelled"),
    ],
)
def test_each_closing_status_names_itself_in_the_log(facts, kind):
    task_facts = _facts(**facts)
    decision = derive(task_facts)
    assert decision is not None

    _, events = task_changes(
        task_facts, decision, turn_id="t", last_sequence=1, now=NOW
    )

    assert kind in [e.kind for e in events]


def test_a_run_that_changes_nothing_only_moves_the_reading_point():
    facts = _facts()
    decision = derive(facts)
    assert decision is not None

    changes, events = task_changes(
        facts, decision, turn_id="t", last_sequence=12, now=NOW
    )

    assert changes.model_dump(exclude_defaults=True) == {
        "last_sequence": 12,
        "last_turn_at": NOW,
    }
    assert events == []


def test_answers_and_step_moves_are_logged():
    facts = _facts(
        rows={
            "held": [_held("rejected")],
            "latest_todo": _steps(
                ("Find flights", "done"), ("Book the hotel", "doing")
            ),
        }
    )
    decision = derive(facts)
    assert decision is not None

    _, events = task_changes(facts, decision, turn_id="t", last_sequence=3, now=NOW)

    kinds = [e.kind for e in events]
    assert "answered" in kinds and "step_changed" in kinds
    [answered] = [e for e in events if e.kind == "answered"]
    assert answered.data == {"outcome": "rejected", "tool": "send_email"}


def test_what_may_have_run_behind_an_approval_shows_once_that_is_answered():
    """Turn 2 parks one action that may have run while another waits for an
    OK; turn 3 answers that OK and ticks every step. Never DONE by a guess."""
    first = derive(_facts(waiting_approvals=1, rows={"held": [_held("unknown", n=1)]}))
    assert first is not None
    assert (first.status, first.waiting_on) == (S.NEEDS_YOU, "Your OK on 1 action")

    second = derive(
        _facts(
            status=first.status,
            waiting_on=first.waiting_on,
            steps=first.steps,
            result=first.result,
            rows={
                "held": [_held("approved", succeeded=True, n=2)],
                "latest_todo": ALL_DONE,
            },
        )
    )

    assert second is not None
    assert (second.status, second.waiting_on) == (
        S.NEEDS_YOU,
        "Can't confirm 1. Please check.",
    )
    assert second.result is not None
    assert (second.result.sent, second.result.unconfirmed) == (1, 1)


def test_the_customer_writing_in_the_chat_lets_the_task_finish():
    facts = _facts(
        status=S.NEEDS_YOU,
        waiting_on="Can't confirm 1. Please check.",
        steps=ALL_DONE,
        result=ExpertTaskResult(unconfirmed=1, to_check=1),
        rows={"customer_wrote_at": 7},
    )

    decision = derive(facts)

    assert decision is not None and decision.status == S.DONE
    assert decision.result == ExpertTaskResult(unconfirmed=1, to_check=0)


@pytest.mark.parametrize("wrote_at, to_check", [(None, 1), (4, 1), (6, 0)])
def test_only_what_may_have_run_since_the_customer_last_wrote_waits_on_them(
    wrote_at, to_check
):
    decision = derive(
        _facts(
            rows={
                "held": [_held("unknown", sequence=5)],
                "customer_wrote_at": wrote_at,
            }
        )
    )

    assert decision is not None and decision.result is not None
    assert (decision.result.unconfirmed, decision.result.to_check) == (1, to_check)
    assert (decision.status == S.NEEDS_YOU) is bool(to_check)


@pytest.mark.parametrize(
    "facts, standing",
    [
        (
            {
                "rows": {
                    "latest_todo": _steps(
                        ("Find flights", "done"), ("Book the hotel", "doing")
                    )
                }
            },
            "Book the hotel",
        ),
        ({"waiting_approvals": 1}, "Waiting on you: Your OK on 1 action"),
        ({"outcome": "failed"}, "Find flights"),
    ],
)
def test_a_task_that_moved_gets_the_plain_standing_line(facts, standing):
    task_facts = _facts(**({"standing": "A line from before"} | facts))
    decision = derive(task_facts)
    assert decision is not None

    changes, _ = task_changes(
        task_facts, decision, turn_id="t", last_sequence=3, now=NOW
    )

    assert changes.standing == standing
    assert "standing" not in changes.clear


def test_an_open_task_with_no_standing_line_gets_the_plain_one_on_its_first_turn():
    """A new task's steps came with it, so its first turn moves nothing; it
    still gets the line, as every open task has one."""
    task_facts = _facts(standing=None)
    decision = derive(task_facts)
    assert decision is not None and decision.steps == task_facts.steps

    changes, _ = task_changes(
        task_facts, decision, turn_id="t", last_sequence=3, now=NOW
    )

    assert changes.standing == "Find flights"


@pytest.mark.parametrize(
    "facts",
    [{"steps": ALL_DONE}, {"archived": True}],
)
def test_a_task_that_closed_keeps_no_standing_line(facts):
    task_facts = _facts(**facts)
    decision = derive(task_facts)
    assert decision is not None

    changes, _ = task_changes(
        task_facts, decision, turn_id="t", last_sequence=3, now=NOW
    )

    assert changes.standing is None
    assert "standing" in changes.clear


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
    question an approval hid until now, another kind of ask): the needs_you
    event dates the new ask, so Otto's email tells it after its own quiet
    period."""
    task_facts = _facts(status=S.NEEDS_YOU, waiting_on="Your OK on 1 action", **facts)
    decision = derive(task_facts)
    assert decision is not None

    changes, events = task_changes(
        task_facts, decision, turn_id="t", last_sequence=5, now=NOW
    )

    assert (changes.status, changes.waiting_on) == (None, waiting_on)
    assert [e.kind for e in events] == ["needs_you", "keeper_decision"]
    assert events[0].data == {"waiting_on": waiting_on}


@pytest.mark.parametrize(
    "before, facts",
    [
        ("Your OK on 1 action", {"waiting_approvals": 1, "new_approvals": 1}),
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
    assert events[0].data == {"waiting_on": before}


@pytest.mark.parametrize(
    "before, facts",
    [
        ("Your OK on 1 action", {"waiting_approvals": 1}),
        ("Your OK on 2 actions", {"waiting_approvals": 1}),
        ("Your answer", {"question_open": True}),
    ],
)
def test_the_same_or_a_smaller_ask_is_not_logged_again(before, facts):
    """Nothing new to ask: the same ask still open, or fewer approvals left
    to answer. The person was told all of it already."""
    task_facts = _facts(status=S.NEEDS_YOU, waiting_on=before, **facts)
    decision = derive(task_facts)
    assert decision is not None

    _, events = task_changes(
        task_facts, decision, turn_id="t", last_sequence=5, now=NOW
    )

    assert "needs_you" not in [e.kind for e in events]
