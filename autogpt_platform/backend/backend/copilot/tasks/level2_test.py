"""Level 2 of the keeper: Jev's typed checks after a turn (Jev stubbed).

Sure answers change the task within what the saved facts allow; unsure,
slow, failing or missing Jev changes nothing."""

import asyncio
from typing import Any

import pytest
from annotated_types import Le
from prisma.enums import ExpertTaskStatus
from typesafe_sdk._core.json import serialize

from backend.blocks.typesafe._budget import prepare_state
from backend.copilot.config import ChatConfig
from backend.copilot.tasks import level2, levels
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, user_row
from backend.copilot.tasks.keeper_fixtures import (
    LIMITS,
    choice,
    jev_result,
    make_decision,
    make_facts,
    make_task,
    many_steps,
    steps,
)
from backend.copilot.tasks.level1 import Level1Decision
from backend.copilot.tasks.packet import build_packet
from backend.data.expert_task_models import ExpertTaskStep

S = ExpertTaskStatus


async def _check(
    answers: dict[str, Any] | None = None,
    *,
    decision: Level1Decision | None = None,
    jev=None,
    **facts: Any,
) -> level2.Level2Outcome | None:
    decision = decision or make_decision()
    if jev is not None and answers is not None:
        jev.return_value = jev_result(answers)
    task = make_task(steps=decision.steps, status=decision.status)
    packet = build_packet(task, [user_row(1, "Email the venues")], LIMITS)
    checked = await level2.check_task(packet)
    if checked is None:
        return None
    return level2.apply(decision, make_facts(**facts), checked, turn_id="turn-1")


async def test_a_sure_finished_closes_a_task_the_facts_allow(jev):
    outcome = await _check({"turn": choice("finished", 0.9)}, jev=jev)

    assert outcome is not None
    assert (outcome.decision.status, outcome.decision.reason) == (
        S.DONE,
        "jev_finished",
    )
    [event] = outcome.events
    assert (event.kind, event.level, event.turn_id) == ("keeper_decision", 2, "turn-1")
    assert event.data == {
        "question": "turn",
        "answer": "finished",
        "probability": 0.9,
        "sure": True,
        "applied": True,
    }
    assert not outcome.settle


@pytest.mark.parametrize(
    "decision, facts, refused",
    [
        (
            make_decision(status=S.NEEDS_YOU, waiting_on="Your OK on 1 action"),
            {"waiting_approvals": 1},
            "the task is NEEDS_YOU",
        ),
        (make_decision(status=S.STUCK), {"outcome": "failed"}, "the task is STUCK"),
        (
            make_decision(reason="schedule_unknown"),
            {"scheduled": None},
            "its schedule could not be checked",
        ),
        (
            make_decision(status=S.SCHEDULED),
            {"scheduled": True},
            "the task is SCHEDULED",
        ),
        (make_decision(), {"outcome": "cancelled"}, "the turn was cancelled"),
        (
            make_decision(steps=steps(("Send", "failed"), ("Log", "todo"))),
            {},
            "a step failed",
        ),
    ],
)
async def test_finished_never_closes_what_the_facts_hold_open(
    jev, decision, facts, refused
):
    outcome = await _check(
        {"turn": choice("finished", 0.95)}, decision=decision, jev=jev, **facts
    )

    assert outcome is not None
    assert outcome.decision.status == decision.status
    [event] = outcome.events
    assert (event.data["applied"], event.data["refused"]) == (False, refused)


async def test_finished_is_refused_while_an_approval_is_open(jev):
    decision = make_decision(status=S.NEEDS_YOU, waiting_on="Your OK on 1 action")

    outcome = await _check(
        {"turn": choice("finished", 0.99)},
        decision=decision,
        jev=jev,
        waiting_approvals=1,
    )

    assert outcome is not None and outcome.decision == decision


async def test_unsure_changes_nothing_and_asks_level_3_to_settle(jev):
    decision = make_decision()

    outcome = await _check(
        {"turn": choice("finished", 0.5)}, decision=decision, jev=jev
    )

    assert outcome is not None and outcome.decision == decision
    assert outcome.settle
    [event] = outcome.events
    assert (event.data["sure"], event.data["applied"]) == (False, False)


async def test_an_unsure_lean_other_than_finished_settles_nothing(jev):
    outcome = await _check({"turn": choice("advanced", 0.4)}, jev=jev)

    assert outcome is not None and not outcome.settle


async def test_a_jev_that_hangs_changes_nothing(jev, mocker):
    async def hang(*_args, **_kwargs):
        await asyncio.Event().wait()

    jev.side_effect = hang
    mocker.patch.object(level2.config, "task_keeper_jev_timeout_s", 0.01)

    async with asyncio.timeout(10):
        assert await _check() is None


@pytest.mark.parametrize(
    "outcome",
    [
        RuntimeError("wire capture failed"),
        jev_result({}, error="Jev API request failed (HTTP 429)."),
        jev_result({"turn": choice("finished", 0.9)}, truncated=True),
    ],
)
async def test_a_jev_that_fails_changes_nothing(jev, outcome):
    if isinstance(outcome, Exception):
        jev.side_effect = outcome
    else:
        jev.return_value = outcome

    assert await _check() is None


async def test_without_a_key_jev_is_never_called(mocker):
    call = mocker.patch.object(level2, "call_jev")
    mocker.patch.object(level2, "_api_key", "")

    assert not level2.enabled()
    assert await _check() is None
    call.assert_not_called()


def test_the_switch_turns_level_2_off(mocker):
    mocker.patch.object(level2, "_api_key", "test-key")
    mocker.patch.object(level2.config, "task_keeper_jev_enabled", False)

    assert not level2.enabled()


async def test_started_writes_a_hint_and_starts_nothing(jev):
    decision = make_decision()

    outcome = await _check({"turn": choice("started", 0.8)}, decision=decision, jev=jev)

    assert outcome is not None and outcome.decision == decision
    hint = next(e for e in outcome.events if e.kind == "hint")
    assert (hint.level, hint.data) == (2, {"said": "started", "probability": 0.8})


async def test_steps_move_forward_only(jev):
    decision = make_decision(
        steps=steps(
            ("Find the venues", "done"),
            ("Draft the emails", "doing"),
            ("Send them", "todo"),
            ("Log the replies", "todo"),
        )
    )
    answers = {
        "turn": choice("advanced", 0.9),
        "step_2": choice("done", 0.9),
        "step_3": choice("not_done", 0.9),
        "step_4": choice("done", 0.4),
    }

    outcome = await _check(answers, decision=decision, jev=jev)

    assert outcome is not None
    assert [s.state for s in outcome.decision.steps] == ["done", "done", "todo", "todo"]
    ticks = [e.data for e in outcome.events if e.data.get("question") == "step"]
    assert ticks == [
        {
            "question": "step",
            "step": 2,
            "name": "Draft the emails",
            "answer": "done",
            "probability": 0.9,
            "sure": True,
            "applied": True,
        },
        {
            "question": "step",
            "step": 3,
            "name": "Send them",
            "answer": "not_done",
            "probability": 0.9,
            "sure": True,
            "applied": False,
        },
        {
            "question": "step",
            "step": 4,
            "name": "Log the replies",
            "answer": "done",
            "probability": 0.4,
            "sure": False,
            "applied": False,
        },
    ]


def test_a_done_step_is_never_reopened_nor_a_failed_one_ticked():
    decision = make_decision(steps=steps(("Find", "done"), ("Send", "failed")))
    answers = level2.Level2Answers(
        steps={
            1: level2.JevPick(answer="not_done", probability=0.99, sure=True),
            2: level2.JevPick(answer="done", probability=0.99, sure=True),
        }
    )

    outcome = level2.apply(decision, make_facts(), answers, turn_id="t")

    assert outcome.decision.steps == decision.steps
    assert outcome.events == []


async def test_ticking_the_last_open_steps_finishes_a_task_the_facts_allow(jev):
    decision = make_decision(steps=steps(("Find", "done"), ("Send", "doing")))

    outcome = await _check(
        {"turn": choice("advanced", 0.9), "step_2": choice("done", 0.9)},
        decision=decision,
        jev=jev,
    )

    assert outcome is not None
    assert (outcome.decision.status, outcome.decision.reason) == (
        S.DONE,
        "jev_steps_done",
    )


async def test_ticking_the_last_steps_never_closes_a_task_whose_schedule_is_unknown(
    jev,
):
    """Level 1 keeps a task open when the schedule check failed (it may still
    be set to run); Jev's ticks move the steps but never close it."""
    decision = make_decision(
        reason="schedule_unknown", steps=steps(("Find", "done"), ("Send", "doing"))
    )

    outcome = await _check(
        {"turn": choice("advanced", 0.9), "step_2": choice("done", 0.9)},
        decision=decision,
        jev=jev,
        scheduled=None,
    )

    assert outcome is not None
    assert outcome.decision.status == S.WORKING
    assert [step.state for step in outcome.decision.steps] == ["done", "done"]


async def test_an_unsure_finished_on_a_task_the_ticks_closed_asks_nothing_more(jev):
    decision = make_decision(steps=steps(("Find", "done"), ("Send", "doing")))

    outcome = await _check(
        {"turn": choice("finished", 0.5), "step_2": choice("done", 0.9)},
        decision=decision,
        jev=jev,
    )

    assert outcome is not None
    assert (outcome.decision.status, outcome.decision.reason) == (
        S.DONE,
        "jev_steps_done",
    )
    assert not outcome.settle


async def test_a_sure_finished_is_refused_while_jev_is_sure_a_step_is_not_done(jev):
    decision = make_decision(steps=steps(("Find", "doing"), ("Send", "todo")))

    outcome = await _check(
        {
            "turn": choice("finished", 0.9),
            "step_1": choice("done", 0.9),
            "step_2": choice("not_done", 0.95),
        },
        decision=decision,
        jev=jev,
    )

    assert outcome is not None
    assert outcome.decision.status == S.WORKING
    assert [s.state for s in outcome.decision.steps] == ["done", "todo"]
    turn = next(e for e in outcome.events if e.data.get("question") == "turn")
    assert (turn.data["applied"], turn.data["refused"]) == (
        False,
        "step 2 is not done",
    )
    assert not outcome.settle


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "choice", "choice": "finished"},
        {"type": "choice", "choice": "maybe", "probabilities": {"maybe": 0.99}},
        {"type": "choice", "choice": 3, "probabilities": {"3": 0.99}},
        {"type": "noul", "noul": 0.9},
        {"type": "choice", "choice": None, "probabilities": {"finished": 0.9}},
        {"type": "choice", "probabilities": {"finished": 0.9}},
    ],
)
async def test_an_answer_off_the_list_or_malformed_reads_as_unsure(jev, answer):
    decision = make_decision()

    outcome = await _check({"turn": answer}, decision=decision, jev=jev)

    assert outcome is not None and outcome.decision == decision
    assert not outcome.settle


async def test_the_floor_reads_the_choices_probability_not_its_confidence(jev):
    answer = {
        "type": "choice",
        "choice": "finished",
        "probabilities": {"finished": 0.55, "advanced": 0.45},
        "confidence": 0.95,
    }

    outcome = await _check({"turn": answer}, jev=jev)

    assert outcome is not None and outcome.decision.status == S.WORKING


async def test_one_call_asks_the_turn_and_each_open_window_step(jev):
    decision = make_decision(steps=many_steps(30, done=12))

    await _check({"turn": choice("none", 0.9)}, decision=decision, jev=jev)

    [call] = jev.await_args_list
    _key, state, questions = call.args
    assert set(questions) == {"turn"} | {f"step_{n}" for n in range(13, 20)}
    assert "Steps: 12 of 30 done" in state["task"]
    assert call.kwargs["timeout"] == level2.config.task_keeper_jev_timeout_s


def _upper(name: str) -> int:
    """The largest value the chat config takes for *name*."""
    field = ChatConfig.model_fields[name]
    [bound] = [rule.le for rule in field.metadata if isinstance(rule, Le)]
    return int(bound)


def test_at_the_largest_settings_jev_s_request_is_never_cut():
    """Quotes and backslashes cost Jev's request up to four bytes each, as the
    state is encoded twice: the packet is made smaller until it fits."""
    limits = LIMITS.model_copy(
        update={
            "max_bytes": _upper("task_keeper_packet_max_bytes"),
            "step_window": _upper("task_keeper_step_window"),
            "message_max_chars": _upper("task_keeper_message_max_chars"),
            "action_max_chars": _upper("task_keeper_action_max_chars"),
        }
    )
    named = [
        ExpertTaskStep(name='"\U0001f600' * 100, state="doing" if n == 1 else "todo")
        for n in range(1, 301)
    ]
    task = make_task(title='"' * 400, standing="\\" * 400, steps=named)
    rows = [assistant_row(n, '" \\ ' * 8_000) for n in range(1, 6)]

    packet = levels.jev_packet(task, rows, limits)

    assert packet is not None
    questions = level2.task_questions(packet)
    assert {"turn", "step_1"} <= set(questions)
    assert not prepare_state(level2.task_state(packet), questions).truncated
    assert packet.turn.messages[-1].text.startswith('"')


def test_the_questions_follow_the_copy_rules():
    packet = build_packet(make_task(steps=many_steps(3, done=0)), [], LIMITS)
    questions = serialize(level2.task_questions(packet)).decode()
    text = questions + level2.task_state(packet)["rubric"]

    for word in ("agent", "graph", "copilot", "autopilot", " job"):
        assert word not in text.lower()
