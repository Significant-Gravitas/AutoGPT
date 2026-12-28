"""What starts a task, read from saved chat rows (pure, no database)."""

import pytest
from prisma.enums import ExpertTaskOrigin

from backend.copilot.gate.held import is_answer_row
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    call_row,
    held_result,
    kickoff_row,
    onboarding_card,
    todo_call,
    tool_row,
    user_row,
)
from backend.copilot.tasks.rows import tool_calls
from backend.copilot.tasks.signals import (
    ask_text,
    detect_signals,
    handoff_ref,
    is_typed_by_customer,
    latest_todo,
    merge_steps,
    signal_of,
    start_message,
)
from backend.data.expert_task_models import ExpertTaskStep


def _steps(*pairs: tuple[str, str]) -> list[ExpertTaskStep]:
    return [ExpertTaskStep.model_validate({"name": n, "state": s}) for n, s in pairs]


def test_a_to_do_list_starts_a_task_with_its_items_as_steps():
    rows = [
        user_row(0, "Plan my trip"),
        *todo_call(
            1,
            "call-todo",
            ("Find flights", "completed"),
            ("Book the hotel", "in_progress"),
            ("Send the plan", "pending"),
        ),
    ]

    [signal] = detect_signals(rows, question_open=False)

    assert (signal.origin, signal.origin_ref, signal.sequence) == (
        ExpertTaskOrigin.TODO_LIST,
        "call-todo",
        1,
    )
    assert signal.steps == _steps(
        ("Find flights", "done"), ("Book the hotel", "doing"), ("Send the plan", "todo")
    )


def test_the_sdk_engines_plain_text_answer_counts_as_a_to_do_list():
    rows = [
        call_row(
            1,
            "call-todo",
            "TodoWrite",
            {"todos": [{"content": "Draft", "status": "pending"}]},
        ),
        tool_row(2, "call-todo", "Todos have been modified successfully."),
    ]

    [signal] = detect_signals(rows, question_open=False)

    assert signal.steps == _steps(("Draft", "todo"))


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {"type": "error", "message": "bad input"},
        "<tool_use_error>InputValidationError</tool_use_error>",
    ],
    ids=["no-answer", "error-response", "cli-error"],
)
def test_a_to_do_list_that_did_not_go_through_starts_nothing(answer):
    rows = [call_row(1, "call-todo", "TodoWrite", {"todos": []})]
    if answer is not None:
        rows.append(tool_row(2, "call-todo", answer))

    assert detect_signals(rows, question_open=False) == []


def test_a_routine_switched_on_starts_a_scheduled_task_linked_to_it():
    rows = [
        call_row(1, "call-r", "schedule_routine", {"title": "Daily brief"}),
        tool_row(
            2,
            "call-r",
            {
                "type": "routine",
                "expert_id": "expert-1",
                "routine": {"id": "routine-1", "enabled": True},
            },
        ),
    ]

    [signal] = detect_signals(rows, question_open=False)

    assert signal.origin == ExpertTaskOrigin.SCHEDULE
    assert signal.link is not None
    assert (signal.link.kind, signal.link.ref_id) == ("routine", "routine-1")
    assert signal.link.data == {"expert_id": "expert-1"}


def test_a_routine_a_teams_expert_switched_on_is_no_repeat():
    """A team's routine runs in a new chat for each run, on whoever is
    responsible at the time: no task of the person's can follow it."""
    rows = [
        call_row(1, "call-r", "schedule_routine", {"title": "Weekly report"}),
        tool_row(
            2,
            "call-r",
            {
                "type": "routine",
                "expert_id": "team-expert-1",
                "routine": {"id": "routine-1", "enabled": True},
            },
        ),
    ]

    assert detect_signals(rows, question_open=False, team_expert=True) == []
    [call] = tool_calls(rows)
    assert signal_of(call, False, team_expert=True) is None


@pytest.mark.parametrize(
    "tool, answer",
    [
        (
            "bash_exec",
            {"type": "routine", "routine": {"id": "someone-elses", "enabled": True}},
        ),
        ("web_fetch", {"type": "schedule_created", "schedule_id": "job-9"}),
        (
            "list_routines",
            {"type": "routine", "routine": {"id": "routine-1", "enabled": True}},
        ),
        ("schedule_routine", {"type": "schedule_created", "schedule_id": "job-9"}),
    ],
)
def test_only_the_scheduling_tools_start_a_scheduled_task(tool, answer):
    """Any tool can print JSON of that shape; only the tool that schedules
    proves something was scheduled."""
    rows = [call_row(1, "call-x", tool, {}), tool_row(2, "call-x", answer)]

    assert detect_signals(rows, question_open=False) == []


def test_a_routine_switched_off_starts_nothing():
    rows = [
        call_row(1, "call-r", "schedule_routine", {"title": "Daily brief"}),
        tool_row(
            2,
            "call-r",
            {"type": "routine", "routine": {"id": "routine-1", "enabled": False}},
        ),
    ]

    assert detect_signals(rows, question_open=False) == []


def test_a_follow_up_starts_a_scheduled_task_linked_to_its_schedule():
    rows = [
        call_row(1, "call-f", "schedule_followup", {"message": "check"}),
        tool_row(2, "call-f", {"type": "schedule_created", "schedule_id": "job-7"}),
    ]

    [signal] = detect_signals(rows, question_open=False)

    assert signal.origin == ExpertTaskOrigin.SCHEDULE
    assert signal.link is not None
    assert (signal.link.kind, signal.link.ref_id) == ("followup", "job-7")


def test_an_approval_waiting_starts_a_task_linked_to_the_card_and_its_call():
    rows = [
        call_row(1, "call-send", "send_email", {"to": "a@example.invalid"}),
        tool_row(
            2,
            "call-send",
            {
                "type": "approval_required",
                "tool_name": "send_email",
                "reason": "asks first",
                "review_id": "review-1",
                "ask": "Send",
                "object": "the intro",
            },
        ),
    ]

    [signal] = detect_signals(rows, question_open=False)

    assert signal.origin == ExpertTaskOrigin.WAITING
    assert signal.link is not None
    assert (
        signal.link.kind,
        signal.link.ref_id,
        signal.link.tool_call_id,
        signal.link.state,
    ) == ("approval", "review-1", "call-send", "waiting")
    assert signal.link.data == {
        "tool": "send_email",
        "headline": "Send the intro",
        "sequence": 1,
    }


def test_an_approval_with_no_card_starts_nothing():
    rows = [
        call_row(1, "call-send", "send_email", {}),
        tool_row(
            2,
            "call-send",
            {"type": "approval_required", "tool_name": "send_email", "reason": "no"},
        ),
    ]

    assert detect_signals(rows, question_open=False) == []


@pytest.mark.parametrize("question_open, expected", [(True, 1), (False, 0)])
def test_a_question_starts_a_task_only_while_it_is_still_open(question_open, expected):
    rows = [
        call_row(1, "call-q", "ask_question", {"questions": [{"question": "Who?"}]}),
        tool_row(
            2, "call-q", {"type": "agent_builder_clarification_needed", "questions": []}
        ),
    ]

    signals = detect_signals(rows, question_open=question_open)

    assert len(signals) == expected
    assert all(s.origin == ExpertTaskOrigin.WAITING for s in signals)


@pytest.mark.parametrize("kind", ["need_login", "setup_requirements"])
def test_a_sign_in_the_expert_waits_for_starts_a_task(kind):
    rows = [
        call_row(1, "call-run", "run_agent", {}),
        tool_row(2, "call-run", {"type": kind, "message": "connect"}),
    ]

    [signal] = detect_signals(rows, question_open=False)

    assert (signal.origin, signal.origin_ref) == (ExpertTaskOrigin.WAITING, "call-run")


def test_an_experts_opening_question_card_starts_a_task_that_waits_on_the_person():
    """A new hire's first turn opens its onboarding card ("Which outcome
    should I start with?"), which waits on the person's answer like a
    question, though it leaves no open question on the chat."""
    rows = [kickoff_row(0), *onboarding_card(1, "call-o")]

    [signal] = detect_signals(rows, question_open=False)

    assert (signal.origin, signal.origin_ref) == (ExpertTaskOrigin.WAITING, "call-o")
    assert signal.link is None
    assert start_message(rows, signal.sequence) is None


def test_an_opening_question_card_the_tool_refused_starts_nothing():
    rows = [*onboarding_card(1, "call-o", refused=True)]

    assert detect_signals(rows, question_open=False) == []


def test_a_handoff_names_the_chat_that_now_holds_the_work():
    rows = [
        call_row(
            1,
            "call-h",
            "handoff_to_expert",
            {"expert_id": "expert-b", "prompt": "Write the weekly report"},
        ),
        tool_row(
            2,
            "call-h",
            {
                "type": "mcp_tool_output",
                "status": "transferred",
                "sub_session_id": "child-1",
            },
        ),
    ]

    [signal] = detect_signals(rows, question_open=False)

    assert signal.origin == ExpertTaskOrigin.HANDOFF
    assert (signal.child_session_id, signal.prompt, signal.link) == (
        "child-1",
        "Write the weekly report",
        None,
    )


def test_a_refused_handoff_starts_nothing():
    rows = [
        call_row(1, "call-h", "handoff_to_expert", {"prompt": "x"}),
        tool_row(2, "call-h", {"type": "error", "message": "Only an expert"}),
    ]

    assert detect_signals(rows, question_open=False) == []


def _delegation(status: str, **args: str) -> list:
    return [
        call_row(
            1,
            "call-d",
            "delegate_to_expert",
            {"prompt": "Check the numbers", **args},
        ),
        tool_row(
            2,
            "call-d",
            {"type": "mcp_tool_output", "status": status, "sub_session_id": "c-2"},
        ),
    ]


def test_a_delegation_starts_the_task_in_the_teammates_thread():
    """The work lives in the teammate's thread, as a handoff's does; the
    asking chat shows a pointer to it, not a task of its own."""
    [signal] = detect_signals(_delegation("running"), question_open=False)

    assert signal.origin == ExpertTaskOrigin.HANDOFF
    assert (signal.child_session_id, signal.prompt, signal.link) == (
        "c-2",
        "Check the numbers",
        None,
    )


@pytest.mark.parametrize("status", ["running", "queued", "unconfirmed", "completed"])
def test_work_given_to_a_teammate_starts_a_task_however_far_it_got(status):
    """A delegation the teammate finished within the wait is work done for
    the person too: it is a task, finished, with its result."""
    [signal] = detect_signals(_delegation(status), question_open=False)

    assert signal.child_session_id == "c-2"


@pytest.mark.parametrize("status", ["error", "cancelled"])
def test_a_delegation_that_did_not_run_starts_nothing(status):
    assert detect_signals(_delegation(status), question_open=False) == []


def test_a_continued_delegation_leaves_its_task_to_the_teammates_thread():
    """Only the thread knows which of its rows the new work is, so the
    asking chat starts nothing for work sent to a thread it opened before."""
    rows = _delegation("running", delegated_session_id="c-2")

    assert detect_signals(rows, question_open=False) == []


def test_later_work_in_a_thread_is_keyed_by_the_row_that_brought_it():
    """The first work a chat gives a thread is keyed by that chat alone, so
    the asking chat and the thread find the same task; later work sent to
    the same thread is keyed by its own row."""
    assert handoff_ref("chat-a") == "handoff:chat-a"
    assert handoff_ref("chat-a", at=6) == "handoff:chat-a:6"


def test_a_plain_chat_starts_nothing():
    rows = [
        user_row(0, "What's the capital of France?"),
        assistant_row(1, "Paris."),
        call_row(2, "call-s", "web_search", {"query": "France"}),
        tool_row(3, "call-s", {"type": "web_search", "results": []}),
    ]

    assert detect_signals(rows, question_open=False) == []


def test_signals_come_in_the_order_they_happened():
    rows = [
        call_row(1, "call-f", "schedule_followup", {}),
        tool_row(2, "call-f", {"type": "schedule_created", "schedule_id": "j"}),
        *todo_call(3, "call-todo", ("A", "pending")),
    ]

    assert [s.origin_ref for s in detect_signals(rows, question_open=False)] == [
        "call-f",
        "call-todo",
    ]


def test_the_start_message_is_the_newest_typed_row_at_or_before_the_signal():
    rows = [
        user_row(0, "First ask"),
        assistant_row(1, "On it"),
        user_row(2, "Actually, plan the trip"),
        user_row(3, "I answered", held_calls_answered=True),
        held_result(4, review_id="r", tool_call_id="c", outcome="approved"),
        *todo_call(5, "call-todo", ("A", "pending")),
        user_row(7, "a later message"),
    ]

    start = start_message(rows, at_sequence=5)

    assert start is not None and start.sequence == 2


def test_a_chat_with_no_typed_row_before_the_signal_has_no_start_message():
    rows = [user_row(0, "hidden", hidden_from_model=True), *todo_call(1, "c")]

    assert start_message(rows, at_sequence=1) is None


@pytest.mark.parametrize(
    "row",
    [
        user_row(1, "x", held_calls_answered=True),
        held_result(1, review_id="r", tool_call_id="c", outcome="rejected"),
        user_row(1, "x", background_task_stage="followup"),
    ],
    ids=["wake", "held-result", "background-followup"],
)
def test_rows_the_gate_writes_are_never_the_customers(row):
    assert is_answer_row(row) is True
    assert is_typed_by_customer(row) is False


def test_the_ask_drops_the_context_the_server_put_in_front():
    row = user_row(0, "<user_context>\nplan: pro\n</user_context>\n\nPlan my trip")

    assert ask_text(row) == "Plan my trip"


def test_the_newest_to_do_list_wins():
    rows = [
        *todo_call(1, "a", ("Old", "pending")),
        *todo_call(3, "b", ("New", "in_progress")),
    ]

    assert latest_todo(tool_calls(rows)) == _steps(("New", "doing"))


def test_a_new_list_replaces_the_names_and_keeps_ticks_that_match():
    current = _steps(("Find flights", "done"), ("Book the hotel", "doing"))
    latest = _steps(
        ("Find flights", "todo"), ("Book the hotel", "done"), ("Pack", "todo")
    )

    assert merge_steps(current, latest) == _steps(
        ("Find flights", "done"), ("Book the hotel", "done"), ("Pack", "todo")
    )


@pytest.mark.parametrize(
    "before, after, expected",
    [
        ("done", "todo", "done"),
        ("doing", "todo", "doing"),
        ("todo", "doing", "doing"),
        ("failed", "doing", "doing"),
        ("failed", "todo", "failed"),
        ("doing", "done", "done"),
    ],
)
def test_ticks_only_move_forward(before, after, expected):
    merged = merge_steps(_steps(("Step", before)), _steps(("Step", after)))

    assert merged == _steps(("Step", expected))
