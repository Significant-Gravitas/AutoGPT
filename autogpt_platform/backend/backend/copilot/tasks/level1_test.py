"""Level 1 of the keeper: a task's status from saved facts alone (pure)."""

from datetime import UTC, datetime

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, todo_call, user_row
from backend.copilot.tasks.facts import HeldAnswer, RowFacts, TaskFacts, row_facts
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
    "opening question card": (
        {"rows": {"card_open": True}},
        S.NEEDS_YOU,
        "Your answer",
    ),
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
    "done without the sign-in": (
        {"steps": ALL_DONE, "rows": {"sign_in_needed": True}},
        S.DONE,
        None,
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
        ({"waiting_approvals": 1}, "Waiting on your OK on 1 action"),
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


def _answered_questions(facts: TaskFacts) -> list[dict]:
    decision = derive(facts)
    assert decision is not None
    _, events = task_changes(facts, decision, turn_id="t", last_sequence=9, now=NOW)
    return [e.data for e in events if e.kind == "answered" and "outcome" not in e.data]


def test_the_customer_writing_back_answers_the_question_the_task_waited_on():
    facts = _facts(
        status=S.NEEDS_YOU, waiting_on="Your answer", rows={"customer_wrote_at": 7}
    )

    assert _answered_questions(facts) == [{"kind": "question"}]


def test_a_question_answered_and_a_new_one_asked_logs_both():
    facts = _facts(
        status=S.NEEDS_YOU,
        waiting_on="Your answer",
        question_open=True,
        rows={"customer_wrote_at": 7},
    )
    decision = derive(facts)
    assert decision is not None

    _, events = task_changes(facts, decision, turn_id="t", last_sequence=9, now=NOW)

    assert [e.data for e in events if e.kind == "answered"] == [{"kind": "question"}]


@pytest.mark.parametrize(
    "facts",
    [
        # Still waiting on its question, and the customer has not written.
        {"status": S.NEEDS_YOU, "waiting_on": "Your answer", "question_open": True},
        # Writing in the chat while the task waits on something else.
        {
            "status": S.NEEDS_YOU,
            "waiting_on": "Your OK on 1 action",
            "rows": {"customer_wrote_at": 7},
        },
        # Writing in the chat while the task was not waiting at all.
        {"rows": {"customer_wrote_at": 7}},
    ],
)
def test_no_question_answered_without_a_reply_to_one(facts):
    assert _answered_questions(_facts(**facts)) == []


# Five folders, two declined (the hands-on test of Dec 8): the Expert's wake
# turn ticks what ran and leaves the declined parts open, one renamed, since
# its to-do list has no "not done" state.
FOLDERS_PLANNED = _steps(
    ("Plan the folders", "doing"),
    *((f"Create folder Test {n}", "todo") for n in range(1, 6)),
)
FOLDERS_AFTER_DECLINES = _steps(
    ("Plan the folders", "done"),
    ("Create folder Test 1", "done"),
    ("Create folder Test 2 (you declined, not created)", "doing"),
    ("Create folder Test 3", "done"),
    ("Create folder Test 4", "todo"),
    ("Create folder Test 5", "done"),
)
DECLINED_EARLIER = ExpertTaskResult(sent=3, not_sent=2, verb="created")


def _folder(outcome: str, n: int, succeeded: bool | None = None) -> HeldAnswer:
    return _held(outcome, succeeded, n=n).model_copy(
        update={"tool_name": "create_folder"}
    )


THREE_MADE_TWO_DECLINED = [
    _folder("approved", 1, succeeded=True),
    _folder("rejected", 2),
    _folder("approved", 3, succeeded=True),
    _folder("rejected", 4),
    _folder("approved", 5, succeeded=True),
]


def _declined_parts(**changes) -> TaskFacts:
    """The wake turn after three folders were approved and two declined."""
    rows = {"held": THREE_MADE_TWO_DECLINED, "latest_todo": FOLDERS_AFTER_DECLINES}
    base = {
        "status": S.NEEDS_YOU,
        "waiting_on": "Your OK on 5 actions",
        "standing": "Waiting on your OK on 5 actions",
        "steps": FOLDERS_PLANNED,
        "rows": rows | changes.pop("rows", {}),
    }
    return _facts(**(base | changes))


def test_declined_parts_close_the_task():
    decision = derive(_declined_parts())

    assert decision is not None
    assert (decision.status, decision.reason) == (S.DONE, "declined_parts_closed")
    assert [step.name for step in decision.steps if step.state == "doing"] == []
    assert decision.result is not None
    assert (decision.result.sent, decision.result.not_sent) == (3, 2)
    assert decision.result.verb == "created"


def test_the_open_parts_of_a_task_closed_on_declines_stay_to_do():
    decision = derive(_declined_parts())

    assert decision is not None
    assert [(step.name, step.state) for step in decision.steps] == [
        ("Plan the folders", "done"),
        ("Create folder Test 1", "done"),
        ("Create folder Test 2 (you declined, not created)", "todo"),
        ("Create folder Test 3", "done"),
        ("Create folder Test 4", "todo"),
        ("Create folder Test 5", "done"),
    ]


def test_more_open_steps_than_declines_keeps_the_task_working():
    steps = FOLDERS_AFTER_DECLINES[:-1] + _steps(("Create folder Test 5", "doing"))

    decision = derive(_declined_parts(rows={"latest_todo": steps}))

    assert decision is not None
    assert (decision.status, decision.reason) == (S.WORKING, "working")


def test_declines_from_an_earlier_round_close_the_task_on_the_next_answer():
    decision = derive(
        _facts(
            steps=FOLDERS_AFTER_DECLINES,
            result=DECLINED_EARLIER,
            rows={"held": [_folder("approved", 6, succeeded=True)]},
        )
    )

    assert decision is not None
    assert (decision.status, decision.reason) == (S.DONE, "declined_parts_closed")
    assert decision.result is not None
    assert (decision.result.sent, decision.result.not_sent) == (4, 2)


def test_a_later_turn_with_no_answers_never_closes_open_steps():
    decision = derive(
        _facts(
            steps=FOLDERS_AFTER_DECLINES,
            result=DECLINED_EARLIER,
            rows={"customer_wrote_at": 9},
        )
    )

    assert decision is not None
    assert (decision.status, decision.reason) == (S.WORKING, "working")


@pytest.mark.parametrize(
    "outcome, status", [("failed", S.STUCK), ("cancelled", S.WORKING)]
)
def test_a_turn_that_did_not_complete_after_declines_does_not_close_the_task(
    outcome, status
):
    decision = derive(_declined_parts(outcome=outcome))

    assert decision is not None and decision.status == status


@pytest.mark.parametrize(
    "facts",
    [
        {"waiting_approvals": 1},
        {"question_open": True},
        {"scheduled": True},
        {"scheduled": None},
        {"paused": True},
    ],
)
def test_anything_open_or_unsure_beats_declined_parts(facts):
    decision = derive(_declined_parts(**facts))

    assert decision is not None and decision.status != S.DONE


def test_a_waiting_approval_beats_declined_parts():
    decision = derive(_declined_parts(waiting_approvals=1))

    assert decision is not None
    assert (decision.status, decision.waiting_on) == (
        S.NEEDS_YOU,
        "Your OK on 1 action",
    )


def test_a_card_that_expired_is_no_answer_that_closes_parts():
    """An expired or closed card ran nothing, and the person decided nothing."""
    decision = derive(
        _facts(
            steps=FOLDERS_AFTER_DECLINES,
            result=DECLINED_EARLIER,
            rows={"held": [_folder("expired", 6), _folder("closed", 7)]},
        )
    )

    assert decision is not None and decision.status == S.WORKING


def test_closing_on_declines_finishes_and_clears_the_waiting_lines():
    facts = _declined_parts()
    decision = derive(facts)
    assert decision is not None

    changes, events = task_changes(
        facts, decision, turn_id="t", last_sequence=20, now=NOW
    )

    kinds = [e.kind for e in events]
    assert "status_changed" in kinds and "finished" in kinds
    [changed] = [e for e in events if e.kind == "keeper_decision"]
    assert changed.data == {"status": "DONE", "reason": "declined_parts_closed"}
    assert (changes.status, changes.finished_at) == (S.DONE, NOW)
    assert {"standing", "waiting_on"} <= changes.clear
    assert changes.result is not None and changes.result.summary


@pytest.mark.parametrize(
    "held, status, reason",
    [
        ([_held("approved", succeeded=True)], S.DONE, "answers_settled"),
        ([_held("rejected")], S.DONE, "answers_settled"),
        ([], S.WORKING, "working"),
        ([_held("expired")], S.WORKING, "working"),
    ],
)
def test_a_task_with_no_steps_settles_on_the_answers_it_took(held, status, reason):
    decision = derive(_facts(steps=[], rows={"held": held}))

    assert decision is not None
    assert (decision.status, decision.reason) == (status, reason)


@pytest.mark.parametrize(
    "facts",
    [
        {"waiting_approvals": 1},
        {"question_open": True},
        {"scheduled": True},
        {"outcome": "cancelled"},
    ],
)
def test_a_task_with_no_steps_waits_on_anything_open_over_settling(facts):
    rows = {"held": [_held("approved", succeeded=True)]}

    decision = derive(_facts(steps=[], rows=rows, **facts))

    assert decision is not None and decision.status != S.DONE


def test_a_failed_step_is_never_closed_on_declines():
    """As rule 7 and level 2 keep a task with a failed step open."""
    steps = _steps(
        ("Plan the folders", "done"),
        ("Create folder Test 1", "failed"),
        ("Create folder Test 2", "todo"),
    )

    decision = derive(
        _facts(
            steps=steps,
            result=DECLINED_EARLIER,
            rows={"held": [_folder("approved", 6, succeeded=True)]},
        )
    )

    assert decision is not None
    assert (decision.status, decision.reason) == (S.WORKING, "working")


@pytest.mark.parametrize(
    "steps",
    [[], ALL_DONE],
    ids=["no steps", "every step done"],
)
def test_work_a_teammate_was_given_is_done_once_its_turn_completes(steps):
    """A delegated thread reports in its final message, so the work given to
    a teammate is done when that turn completes with nothing left open."""
    decision = derive(_facts(given_work=True, steps=steps))

    assert decision is not None
    expected = "delegation_answered" if not steps else "all_steps_done"
    assert (decision.status, decision.reason) == (S.DONE, expected)


@pytest.mark.parametrize(
    "facts, status",
    [
        ({"steps": _steps(("Read the sheet", "done"), ("Check it", "doing"))}, None),
        ({"waiting_approvals": 1}, S.NEEDS_YOU),
        ({"question_open": True}, S.NEEDS_YOU),
        ({"rows": {"sign_in_needed": True}}, S.NEEDS_YOU),
        ({"scheduled": True}, S.SCHEDULED),
        ({"outcome": "failed"}, S.STUCK),
        ({"outcome": "cancelled"}, None),
        ({"scheduled": None}, None),
    ],
    ids=[
        "a step open",
        "an approval waits",
        "a question waits",
        "a sign-in waits",
        "scheduled",
        "the turn failed",
        "the turn was stopped",
        "the schedule check failed",
    ],
)
def test_work_a_teammate_was_given_stays_open_while_anything_is(facts, status):
    decision = derive(_facts(given_work=True, **({"steps": []} | facts)))

    assert decision is not None
    assert decision.status == (status or S.WORKING)
    assert decision.reason != "delegation_answered"


def test_a_task_nobody_gave_is_not_done_just_because_its_turn_completed():
    decision = derive(_facts(steps=[]))

    assert decision is not None
    assert (decision.status, decision.reason) == (S.WORKING, "working")


_FOUND = ExpertTaskResult(
    found="Three venues are free that day.",
    points=["The Harbour Room holds 80 people", "Two want a deposit by Friday"],
)


@pytest.mark.parametrize(
    "rows, summary",
    [
        ({}, "Finished"),
        (
            {
                "held": [_held("approved", n=1)],
                "files": [ExpertTaskFile(id="f-1", name="venues.md")],
            },
            "Finished: venues.md",
        ),
    ],
)
def test_closing_a_task_keeps_what_the_expert_found(rows, summary):
    """The reply stored what was found and its points with the next step;
    the write that closes the task, counts its answers and files and gives
    it the plain result line keeps them."""
    facts = _facts(steps=ALL_DONE, result=_FOUND, rows=rows)
    decision = derive(facts)
    assert decision is not None

    changes, _ = task_changes(facts, decision, turn_id="t", last_sequence=9, now=NOW)

    assert changes.status == S.DONE and changes.result is not None
    assert changes.result.summary == summary
    assert (changes.result.found, changes.result.points) == (
        _FOUND.found,
        _FOUND.points,
    )


# The finishing reply of a comparison: the pick in bold after what was done.
PICK_REPLY = (
    "I compared Buffer, Hootsuite and Later and saved the comparison.\n\n"
    "**My pick is Buffer.** It is the cheapest plan that covers every network "
    "you use."
)
FINDING = "Buffer covers all six networks you use"


def _closed_by(
    rows: list[ChatMessage],
    *,
    after_sequence: int = 0,
    result: ExpertTaskResult | None = None,
):
    """The write that closes a task with every step done, after a turn whose
    saved *rows* past *after_sequence* the keeper reads."""
    read = row_facts(rows, after_sequence=after_sequence)
    facts = _facts(
        steps=ALL_DONE, result=result, rows=read.model_dump(exclude={"fresh"})
    )
    decision = derive(facts)
    assert decision is not None and decision.status == S.DONE
    return task_changes(facts, decision, turn_id="t", last_sequence=9, now=NOW)


def test_closing_a_task_leads_with_the_pick_in_its_finishing_reply():
    """Nobody wrote what was found: the sentence in the finishing reply that
    states the result leads, and the log says where it came from."""
    changes, events = _closed_by(
        [
            user_row(1, "Go on and finish it."),
            assistant_row(2, "Here is my plan."),
            assistant_row(3, PICK_REPLY),
        ],
        result=ExpertTaskResult(points=[FINDING]),
    )

    assert changes.result is not None
    assert (changes.result.found, changes.result.points) == (
        "My pick is Buffer.",
        [FINDING],
    )
    decided = [event for event in events if event.kind == "keeper_decision"]
    assert [event.data.get("found") for event in decided] == ["reply"]


@pytest.mark.parametrize(
    "rows, after_sequence",
    [
        pytest.param(
            [user_row(1, "Go on."), assistant_row(2, "All done! I saved the file.")],
            0,
            id="no conclusion in the reply",
        ),
        pytest.param(
            [user_row(1, "My pick is Later. Is yours?"), assistant_row(2, "Done.")],
            0,
            id="the customer's own words",
        ),
        pytest.param(
            [
                assistant_row(1, "**My pick is Later.**"),
                user_row(2, "Go on."),
                assistant_row(3, "All done."),
            ],
            1,
            id="before the reading point",
        ),
        pytest.param(
            [user_row(1, "Go on."), assistant_row(2, "My pick is buffer.com today.")],
            0,
            id="an address",
        ),
        pytest.param(
            [
                user_row(1, "Go on."),
                assistant_row(
                    2, "My pick is plan 3f2a9c1e-7b4d-4c1a-9e2f-0a1b2c3d4e5f."
                ),
            ],
            0,
            id="an id",
        ),
        pytest.param(
            [user_row(1, "Go on."), assistant_row(2, "My pick is the Buffer job.")],
            0,
            id="an off-copy word",
        ),
        pytest.param(
            [
                user_row(1, "Go on."),
                *todo_call(
                    2,
                    "t",
                    ("Find flights", "completed"),
                    ("Book the hotel", "completed"),
                ),
                assistant_row(4, "My pick is TodoWrite for this."),
            ],
            0,
            id="a tool the turn called",
        ),
        pytest.param(
            [
                user_row(1, "Go on."),
                assistant_row(
                    2, "If Instagram matters most, I'd recommend Later instead."
                ),
            ],
            0,
            id="a conditional alternative",
        ),
        pytest.param(
            [
                user_row(1, "Go on."),
                assistant_row(
                    2,
                    "All three steps are done. If you tell me your budget, I can "
                    "find the best option for you.",
                ),
            ],
            0,
            id="an offer of more work",
        ),
    ],
)
def test_no_sentence_a_card_may_not_lead_with_is_taken(rows, after_sequence):
    changes, _ = _closed_by(rows, after_sequence=after_sequence)

    assert changes.result is not None
    assert changes.result.found == ""


def test_the_expert_s_own_conclusion_wins_over_the_reply():
    own = ExpertTaskResult(found="Three venues are free that day.")

    changes, _ = _closed_by(
        [user_row(1, "Go on."), assistant_row(2, PICK_REPLY)], result=own
    )

    assert changes.result is not None
    assert changes.result.found == own.found


def test_the_log_names_the_model_when_level_3_wrote_the_conclusion():
    facts = _facts(steps=ALL_DONE, rows={"conclusion": "My pick is Later."})
    decision = derive(facts)
    assert decision is not None
    written = ExpertTaskResult(summary="Compared three tools", found="Buffer wins.")
    decision = decision.model_copy(update={"result": written})

    changes, events = task_changes(
        facts, decision, turn_id="t", last_sequence=9, now=NOW
    )

    assert changes.result is not None and changes.result.found == "Buffer wins."
    decided = [event for event in events if event.kind == "keeper_decision"]
    assert [event.data.get("found") for event in decided] == ["model"]


# What the start during the reply stores when a sign-in shows (``early.py``).
_ASKED_IN_THE_REPLY = "You to connect GitHub"


def test_a_sign_in_the_work_finished_without_closes():
    """Every step is ticked though the sign-in was never made: the Expert
    did the work another way, so the task is Done and the ask is closed.
    It never waits beside a full set of ticked steps."""
    facts = _facts(
        steps=ALL_DONE,
        given_work=True,
        waiting_on=_ASKED_IN_THE_REPLY,
        rows={"sign_in_needed": True, "sign_in_app": "GitHub"},
    )

    decision = derive(facts)

    assert decision is not None
    assert (decision.status, decision.reason, decision.waiting_on) == (
        S.DONE,
        "all_steps_done",
        None,
    )
    changes, _ = task_changes(facts, decision, turn_id="t", last_sequence=9, now=NOW)
    assert changes.status == S.DONE
    assert "waiting_on" in changes.clear


@pytest.mark.parametrize(
    "facts, reason",
    [
        ({"given_work": True}, "delegation_answered"),
        ({"file_reply": True}, "file_saved"),
    ],
    ids=["work a teammate was given", "a reply that saved a file"],
)
def test_a_task_with_no_steps_that_saved_a_file_after_the_sign_in_is_done(
    facts, reason
):
    decision = derive(
        _facts(
            steps=[],
            rows={"sign_in_needed": True, "filed_after_sign_in": True},
            **facts,
        )
    )

    assert decision is not None
    assert (decision.status, decision.reason) == (S.DONE, reason)


@pytest.mark.parametrize(
    "facts",
    [
        {"rows": {"sign_in_needed": True, "filed_after_sign_in": True}},
        {"steps": [], "rows": {"sign_in_needed": True}},
        {
            "steps": [],
            "outcome": "cancelled",
            "rows": {"sign_in_needed": True, "filed_after_sign_in": True},
        },
    ],
    ids=[
        "a step still open",
        "no steps and no file after it",
        "no steps and the turn was stopped",
    ],
)
def test_a_sign_in_still_waits_while_the_work_is_not_finished(facts):
    decision = derive(_facts(given_work=True, **facts))

    assert decision is not None
    assert (decision.status, decision.reason) == (S.NEEDS_YOU, "sign_in")


def test_a_sign_in_names_its_app():
    facts = _facts(rows={"sign_in_needed": True, "sign_in_app": "GitHub"})

    decision = derive(facts)

    assert decision is not None
    assert (decision.status, decision.waiting_on) == (
        S.NEEDS_YOU,
        "You to connect GitHub",
    )
    changes, _ = task_changes(facts, decision, turn_id="t", last_sequence=9, now=NOW)
    assert changes.standing == "Waiting on you to connect GitHub"


def _answered_then_filed_without_the_sign_in(**changes) -> TaskFacts:
    """A task with no to-do list whose reply to the person's typed message
    asked for a GitHub sign-in, which the start during the reply wrote on it
    (stored Working with the sign-in words), then saved a file without it."""
    rows = {
        "customer_wrote_at": 4,
        "sign_in_needed": True,
        "sign_in_app": "GitHub",
        "filed_after_sign_in": True,
        "files": [ExpertTaskFile(id="f-1", name="plan.md")],
    }
    base = {
        "steps": [],
        "waiting_on": _ASKED_IN_THE_REPLY,
        "standing": None,
        "rows": rows,
    }
    return _facts(**(base | changes))


@pytest.mark.parametrize(
    "placeholder", [False, True], ids=["a question in the chat", "opening question"]
)
def test_a_question_a_sign_in_reopened_during_the_reply_settles_with_its_file(
    placeholder,
):
    """The task waited on its question; the person answered, and the reply
    asked for a sign-in, which took the task back to Working during the
    reply (``early_writes.sign_in_write``). The work finished without it
    and saved a file: the answer settles the task as it would have with no
    sign-in asked, Done with the file. That write logged the answer, so
    level 1 does not log it again."""
    facts = _answered_then_filed_without_the_sign_in(
        reopened_from_question=True, placeholder_title=placeholder
    )

    decision = derive(facts)

    assert decision is not None
    assert (decision.status, decision.reason, decision.waiting_on) == (
        S.DONE,
        "answers_settled",
        None,
    )
    changes, events = task_changes(
        facts, decision, turn_id="t", last_sequence=9, now=NOW
    )
    assert changes.result is not None
    assert [file.name for file in changes.result.files] == ["plan.md"]
    assert "waiting_on" in changes.clear
    assert [event.data for event in events if event.kind == "answered"] == []


def test_a_sign_in_written_on_a_working_task_settles_no_question():
    """The person wrote while the task was not waiting on a question: the
    sign-in the reply asked for took nothing back to Working, so nothing
    was answered and the task stays open, as with no sign-in asked."""
    decision = derive(_answered_then_filed_without_the_sign_in())

    assert decision is not None
    assert (decision.status, decision.reason) == (S.WORKING, "working")
