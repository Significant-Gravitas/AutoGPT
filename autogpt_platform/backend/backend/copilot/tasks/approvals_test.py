"""Approvals and their task (pure): every case a task card must handle, the
line it shows for what the answers came to, and how Home groups approvals."""

from datetime import UTC, datetime

import pytest
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.copilot.gate.headline import Headline
from backend.copilot.gate.review import HELD_GENERATION, GateReviewPayload, Subject
from backend.copilot.tasks.approvals import (
    ApprovalCard,
    ParkContext,
    approval_group_key,
    card_of,
    past_verb,
    result_line,
)
from backend.copilot.tasks.facts import HeldAnswer, RowFacts, TaskFacts
from backend.copilot.tasks.level1 import derive, link_states
from backend.copilot.tasks.signals import TaskSignal
from backend.data.expert_task_models import (
    ExpertTaskLink,
    ExpertTaskLinkDraft,
    ExpertTaskResult,
    ExpertTaskStep,
)

S = ExpertTaskStatus
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


def _steps(*pairs: tuple[str, str]) -> list[ExpertTaskStep]:
    return [ExpertTaskStep.model_validate({"name": n, "state": s}) for n, s in pairs]


def _answers(**counts: int) -> list[HeldAnswer]:
    """Answered approvals by kind: sent, declined, failed, lost, expired."""
    kinds = {
        "sent": ("approved", True),
        "declined": ("rejected", None),
        "failed": ("approved", False),
        "lost": ("unknown", None),
        "expired": ("expired", None),
    }
    answers = []
    for kind, count in counts.items():
        outcome, succeeded = kinds[kind]
        answers += [
            HeldAnswer(
                review_id=f"review-{kind}-{n}",
                tool_call_id=f"call-{kind}-{n}",
                tool_name="send_email",
                outcome=outcome,
                succeeded=succeeded,
                sequence=10 + len(answers),
            )
            for n in range(count)
        ]
    return answers


def _facts(**changes) -> TaskFacts:
    rows = changes.pop("rows", {})
    base = {
        "outcome": "completed",
        "paused": False,
        "archived": False,
        "question_open": False,
        "waiting_approvals": 0,
        "scheduled": False,
        "status": S.NEEDS_YOU,
        "steps": _steps(("Send the invoices", "doing"), ("File the receipts", "todo")),
        "result": None,
        "waiting_on": "Your OK on 10 actions",
        "rows": RowFacts(fresh=True, **rows),
    }
    return TaskFacts.model_validate(base | changes)


NEXT_STEP = _steps(("Send the invoices", "done"), ("File the receipts", "doing"))
ALL_DONE = _steps(("Send the invoices", "done"), ("File the receipts", "done"))

# Each row of the approvals table: facts -> (status, waiting on, card line).
CASES = {
    "all sent: the step is done and the next starts": (
        {"rows": {"held": _answers(sent=10), "latest_todo": NEXT_STEP}},
        S.WORKING,
        None,
        "10 sent",
    ),
    "some unticked, no more steps open than declined: done": (
        {"rows": {"held": _answers(sent=8, declined=2)}},
        S.DONE,
        None,
        "8 sent, 2 not sent",
    ),
    "one unticked, more steps open than declined: working": (
        {"rows": {"held": _answers(sent=9, declined=1)}},
        S.WORKING,
        None,
        "9 sent, 1 not sent",
    ),
    "one fails: stuck, never done": (
        {"rows": {"held": _answers(sent=9, failed=1), "latest_todo": ALL_DONE}},
        S.STUCK,
        None,
        "9 sent, 1 failed",
    ),
    "result lost: never done by a guess": (
        {"rows": {"held": _answers(sent=9, lost=1), "latest_todo": ALL_DONE}},
        S.NEEDS_YOU,
        "Can't confirm 1. Please check.",
        "9 sent, can't confirm 1",
    ),
    "not used within an hour: nothing ran, the new card waits": (
        {"waiting_approvals": 1, "rows": {"held": _answers(expired=1)}},
        S.NEEDS_YOU,
        "Your OK on 1 action",
        "",
    ),
    "an open question: the approvals wait behind it": (
        {"question_open": True, "waiting_approvals": 2},
        S.NEEDS_YOU,
        "Your answer",
        "",
    ),
    "answered while the Expert works: it runs when the turn ends": (
        {"rows": {}},
        S.WORKING,
        None,
        "",
    ),
    "chat archived or Expert reset": (
        {"archived": True, "waiting_approvals": 10},
        S.CANCELLED,
        None,
        "",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_each_approval_case_sets_the_record_and_the_card_line(case):
    facts, status, waiting_on, line = CASES[case]

    decision = derive(_facts(**facts))

    assert decision is not None
    assert (decision.status, decision.waiting_on) == (status, waiting_on)
    assert result_line(decision.result) == line


def test_a_failed_action_says_so_apart_from_a_failed_turn():
    failed_action = derive(_facts(rows={"held": _answers(sent=9, failed=1)}))
    failed_turn = derive(_facts(outcome="failed"))

    assert failed_action is not None and failed_action.reason == "action_failed"
    assert failed_turn is not None and failed_turn.reason == "failed"


def test_each_answer_leaves_its_approval_link_in_its_state():
    decision = derive(
        _facts(rows={"held": _answers(sent=1, declined=1, failed=1, expired=1)})
    )

    assert decision is not None
    assert sorted(link.state for link in link_states(decision)) == [
        "approved",
        "expired",
        "failed",
        "rejected",
    ]


@pytest.mark.parametrize(
    "result, line",
    [
        (None, ""),
        (ExpertTaskResult(), ""),
        (ExpertTaskResult(sent=10), "10 sent"),
        (ExpertTaskResult(sent=8, not_sent=2), "8 sent, 2 not sent"),
        (ExpertTaskResult(sent=9, failed=1), "9 sent, 1 failed"),
        (ExpertTaskResult(unconfirmed=1), "Can't confirm 1"),
        (
            ExpertTaskResult(sent=7, not_sent=1, failed=1, unconfirmed=1),
            "7 sent, 1 not sent, 1 failed, can't confirm 1",
        ),
        (
            ExpertTaskResult(verb="created", sent=7, not_sent=2, failed=1),
            "7 created, 2 not created, 1 failed",
        ),
        (ExpertTaskResult(verb="done", sent=1), "1 done"),
    ],
)
def test_the_card_line_says_what_the_answers_came_to(result, line):
    assert result_line(result) == line


def _link(link_id: str, **data: str) -> ExpertTaskLink:
    return ExpertTaskLink(
        id=link_id,
        task_id="task-1",
        kind="approval",
        ref_id=f"review-{link_id}",
        tool_call_id=f"call-{link_id}",
        state="waiting",
        data=data,
        created_at=NOW,
        updated_at=NOW,
    )


def test_approvals_of_one_kind_from_one_park_share_a_group():
    first = _link("1", subject_key="gmail:send", tool="send_email", turn="turn-a")
    second = _link("2", subject_key="gmail:send", tool="send_email", turn="turn-a")

    assert approval_group_key("task-1", first) == approval_group_key("task-1", second)


@pytest.mark.parametrize(
    "other_task, other",
    [
        ("task-1", {"subject_key": "gmail:send", "turn": "turn-b"}),
        ("task-1", {"subject_key": "slack:post", "turn": "turn-a"}),
        ("task-2", {"subject_key": "gmail:send", "turn": "turn-a"}),
    ],
    ids=["a later turn", "another subject", "another task"],
)
def test_an_approval_never_joins_a_group_it_does_not_belong_to(other_task, other):
    older = _link("1", subject_key="gmail:send", turn="turn-a")

    assert approval_group_key(other_task, _link("2", **other)) != approval_group_key(
        "task-1", older
    )


def test_a_link_without_its_park_turn_is_a_group_of_its_own():
    assert approval_group_key("task-1", _link("1", tool="send_email")) != (
        approval_group_key("task-1", _link("2", tool="send_email"))
    )


def test_the_tool_groups_approvals_when_the_card_named_no_subject():
    assert approval_group_key("task-1", _link("1", tool="x", turn="t")) == (
        approval_group_key("task-1", _link("2", tool="x", turn="t"))
    )


def _approval_signal(sequence: int, call_id: str = "call-1") -> TaskSignal:
    return TaskSignal(
        origin=ExpertTaskOrigin.WAITING,
        origin_ref=call_id,
        sequence=sequence,
        link=ExpertTaskLinkDraft(
            kind="approval",
            ref_id="review-1",
            tool_call_id=call_id,
            state="waiting",
            data={"tool": "send_email", "headline": "Send an email"},
        ),
    )


CARD = ApprovalCard(
    review_id="review-1",
    tool_call_id="call-1",
    subject_key="gmail:send",
    headline="Send an email “Invoice 4”",
    generation="gen-1",
)


def test_a_link_records_its_cards_subject_headline_and_park_turn():
    parks = ParkContext(turn_id="turn-7", turn_from=20, cards={"review-1": CARD})

    tied = parks.tie(_approval_signal(21))

    assert tied.link is not None
    assert tied.link.data == {
        "tool": "send_email",
        "headline": "Send an email “Invoice 4”",
        "subject_key": "gmail:send",
        "generation": "gen-1",
        "turn": "turn-7",
    }


def test_a_card_from_another_park_under_the_same_id_is_not_read():
    parks = ParkContext(turn_id="turn-7", turn_from=20, cards={"review-1": CARD})

    tied = parks.tie(_approval_signal(21, call_id="call-9"))

    assert tied.link is not None
    assert tied.link.data["subject_key"] == "send_email"
    assert tied.link.data["headline"] == "Send an email"
    assert "generation" not in tied.link.data


def test_a_card_parked_before_this_turn_never_joins_this_turns_group():
    parks = ParkContext(turn_id="turn-7", turn_from=20)

    tied = parks.tie(_approval_signal(12))

    assert tied.link is not None and tied.link.data["turn"] == "row:12"


def test_signals_that_are_not_approvals_pass_through():
    signal = TaskSignal(
        origin=ExpertTaskOrigin.TODO_LIST, origin_ref="call-2", sequence=21
    )

    assert ParkContext(turn_id="turn-7", turn_from=0).tie(signal) == signal


def test_a_gate_cards_payload_gives_its_subject_and_headline():
    payload = GateReviewPayload(
        tool="send_email",
        arguments={"subject": "Invoice 4"},
        tool_call_id="call-1",
        subject=Subject(key="gmail:send", name="Gmail", effect="send"),
        headline=Headline(ask="Send an email", object="Invoice 4"),
    ).model_dump() | {HELD_GENERATION: "gen-1"}

    assert card_of("review-1", payload) == CARD
    assert card_of("review-2", {"not": "a gate card"}) is None


@pytest.mark.parametrize(
    "tool, verb",
    [
        ("create_folder", "created"),
        ("delete_workspace_file", "deleted"),
        ("post_to_chat_platform", "posted"),
        ("gmail_send", "sent"),
        ("GMAIL_SEND_EMAIL", "sent"),
        ("send_email", "sent"),
        ("confirm_expert_change", "done"),
        ("", "done"),
    ],
)
def test_a_held_call_is_counted_in_the_past_form_of_what_it_does(tool, verb):
    assert past_verb(tool) == verb


def test_answers_keep_the_verb_they_share_and_say_done_when_they_differ():
    folders = [
        answer.model_copy(update={"tool_name": "create_folder"})
        for answer in _answers(sent=2, declined=1)
    ]
    mixed = [*folders, *_answers(sent=1)]

    made = derive(_facts(rows={"held": folders, "latest_todo": ALL_DONE}))
    both = derive(_facts(rows={"held": mixed, "latest_todo": ALL_DONE}))

    assert made is not None and result_line(made.result) == "2 created, 1 not created"
    assert both is not None and result_line(both.result) == "3 done, 1 not done"
