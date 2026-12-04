"""Level 3 of the keeper: a small model writes a task's words (model stubbed).

A reply that is too long, empty or off-format gives way to the plain
fallbacks in ``words.py``; a model that cannot be asked changes nothing."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.copilot import usage_activation_fixtures
from backend.copilot.inference.complete import StructuredCompletion
from backend.copilot.inference.context import (
    InferenceError,
    InferenceUsage,
    RouteDecision,
)
from backend.copilot.model import ChatSessionInfo
from backend.copilot.tasks import level2, level3, levels
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    assistant_row,
    call_row,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper_fixtures import (
    make_decision,
    make_facts,
    make_task,
    steps,
)
from backend.copilot.tasks.level2_test import choice, jev_result
from backend.copilot.tasks.start import ChatRead
from backend.copilot.tasks.words import (
    RESULT_MAX_CHARS,
    STANDING_MAX_CHARS,
    TITLE_MAX_CHARS,
    fallback_result,
    fallback_standing,
    fallback_title,
)
from backend.data.expert_task_models import ExpertTaskFile, ExpertTaskResult

S = ExpertTaskStatus
usage_snapshot = usage_activation_fixtures.usage_snapshot
USAGE = InferenceUsage(
    model="aux-model", input_tokens=900, output_tokens=40, payer="platform_allowance"
)


@pytest.fixture(autouse=True)
def cost_log(mocker):
    return mocker.patch(
        "backend.copilot.inference.record.persist_and_record_usage", AsyncMock()
    )


@pytest.fixture(autouse=True)
def model_on(mocker):
    """Level 3 on, on a fixed aux route, with the allowance open."""
    mocker.patch.object(level3.config, "task_keeper_llm_enabled", True)
    route = RouteDecision(
        engine="provider_sync",
        auth_provider="platform",
        provider="open_router",
        model="aux-model",
        payer="platform_allowance",
        execution_path="sync_baseline",
        cost_log_provider="open_router",
        reason="test",
    )
    mocker.patch.object(level3, "resolve_route", return_value=route)
    return mocker.patch.object(
        level3, "platform_spend_refusal", AsyncMock(return_value=None)
    )


def model_says(mocker, **words: str):
    reply = StructuredCompletion[level3.KeeperWords](
        value=level3.KeeperWords(**words), usage=USAGE
    )
    return mocker.patch.object(
        level3, "structured_complete", AsyncMock(return_value=reply)
    )


def _read() -> ChatRead:
    rows = [
        user_row(1, "Email the three venues about the 12th"),
        call_row(2, "send-1", "send_email", {}),
        tool_row(3, "send-1", {"type": "email_sent", "message": "Sent to 3"}),
        assistant_row(4, "All three are sent."),
    ]
    return ChatRead(session=_session(), rows=rows, fresh_from=2, last_sequence=4)


def _session() -> ChatSessionInfo:
    return ChatSessionInfo.model_validate(
        {
            "session_id": "chat-1",
            "user_id": "user-1",
            "usage": [],
            "started_at": BASE_TIME,
            "updated_at": BASE_TIME,
        }
    )


async def _run(
    *, task: Any = None, decision: Any = None, facts: Any = None, focus=None
) -> levels.LevelsResult:
    task = task or make_task(
        steps=steps(("Find the venues", "doing"), ("Email them", "todo")),
        last_sequence=1,
        last_turn_at=BASE_TIME,
    )
    return await levels.run_levels(
        turn_id="turn-1",
        read=_read(),
        task=task,
        facts=facts or make_facts(),
        decision=decision
        or make_decision(
            steps=steps(("Find the venues", "done"), ("Email them", "doing"))
        ),
        focus=focus,
    )


# --- the fallbacks -------------------------------------------------------


def test_the_fallback_title_is_the_first_step_else_the_ask():
    assert fallback_title(steps(("Book the hotel", "todo")), "Plan my trip") == (
        "Book the hotel"
    )
    assert fallback_title([], "Plan my trip to Lisbon in March") == (
        "Plan my trip to Lisbon in March"
    )
    assert len(fallback_title([], "word " * 50)) <= TITLE_MAX_CHARS


def test_the_fallback_standing_is_the_current_step_or_what_it_waits_on():
    current = steps(("Find", "done"), ("Draft the emails", "doing"), ("Send", "todo"))

    assert fallback_standing(current, S.WORKING, None) == "Draft the emails"
    assert (
        fallback_standing(steps(("Find", "done"), ("Send", "todo")), S.WORKING, None)
        == "Send"
    )
    assert (
        fallback_standing(current, S.NEEDS_YOU, "Your OK on 1 action")
        == "Waiting on you: Your OK on 1 action"
    )
    assert fallback_standing([], S.WORKING, None) is None


def test_the_fallback_result_is_finished_with_the_file_names():
    files = [
        ExpertTaskFile(id="f1", name="report.md"),
        ExpertTaskFile(id="f2", name="data.csv"),
    ]

    assert fallback_result(None) == "Finished"
    assert fallback_result(ExpertTaskResult(files=files)) == (
        "Finished: report.md, data.csv"
    )
    many = [ExpertTaskFile(id=str(n), name=f"file-{n}.txt") for n in range(80)]
    assert len(fallback_result(ExpertTaskResult(files=many))) <= RESULT_MAX_CHARS


# --- what the model writes ------------------------------------------------


async def test_the_model_writes_the_title_when_a_task_starts(mocker):
    model_says(mocker, title="Venue emails for the 12th", standing="Emails going out")
    task = make_task(steps=steps(("Find the venues", "doing")), last_turn_at=None)

    result = await _run(task=task)

    assert result.title == "Venue emails for the 12th"
    assert result.standing == "Emails going out"


async def test_a_starter_task_keeps_the_title_the_person_picked(mocker):
    model_says(mocker, title="Something else", standing="Started")
    task = make_task(origin=ExpertTaskOrigin.STARTER, last_turn_at=None)

    result = await _run(task=task)

    assert result.title is None
    asks = level3.structured_complete.await_args.args[1][1]["content"]
    assert "- title:" not in asks


async def test_after_a_turn_that_changed_nothing_no_model_is_asked(mocker):
    call = model_says(mocker, standing="Still going")
    same = steps(("Find the venues", "doing"), ("Email them", "todo"))

    result = await _run(
        decision=make_decision(steps=same), facts=make_facts(steps=same)
    )

    call.assert_not_called()
    assert result.standing is None


async def test_the_result_line_is_written_when_the_task_finishes(mocker, cost_log):
    call = model_says(mocker, standing="x", result="Emailed all three venues")
    done = make_decision(
        status=S.DONE, reason="all_steps_done", steps=steps(("Send", "done"))
    )

    result = await _run(decision=done)

    assert result.decision is not None
    assert result.decision.result is not None
    assert result.decision.result.summary == "Emailed all three venues"
    assert result.standing is None
    kwargs = call.await_args.kwargs
    assert kwargs["max_output_tokens"] <= 300
    ctx = call.await_args.args[0]
    assert (ctx.job.kind, ctx.job.tier) == ("task_keeper", "aux")
    assert cost_log.await_args.kwargs["block_name_override"] == "copilot:task_keeper"


@pytest.mark.parametrize(
    "field, reply",
    [
        ("standing", ""),
        ("standing", "x" * (STANDING_MAX_CHARS + 1)),
        ("standing", "Sent the first two\nand the third"),
        ("standing", "**Sending** the emails"),
        ("standing", "The agent is sending the emails"),
        ("standing", "All done, the task is complete"),
        ("result", ""),
        ("result", "y" * (RESULT_MAX_CHARS + 1)),
        ("result", "Your workflow graph ran"),
        ("title", "t" * (TITLE_MAX_CHARS + 1)),
        ("title", "# Venue emails"),
    ],
)
async def test_a_reply_too_long_empty_or_off_format_gives_way_to_the_fallback(
    mocker, field, reply
):
    words = {"title": "Venue emails", "standing": "Emails going out", "result": "Sent"}
    model_says(mocker, **(words | {field: reply}))
    task = make_task(
        steps=steps(("Find the venues", "doing")),
        last_turn_at=None,
        title="Find the venues",
    )
    decision = make_decision(
        steps=steps(("Find the venues", "done"), ("Email them", "doing"))
    )
    if field == "result":
        decision = make_decision(
            status=S.DONE, reason="r", steps=steps(("Send", "done"))
        )

    result = await _run(task=task, decision=decision)

    assert result.decision is not None
    if field == "title":
        assert result.title is None
    elif field == "standing":
        assert result.standing == "Email them"
    else:
        assert result.decision.result is not None
        assert result.decision.result.summary == "Finished"


async def test_an_answer_that_is_not_json_gives_the_fallbacks_and_is_billed(
    mocker, cost_log
):
    mocker.patch.object(
        level3,
        "structured_complete",
        AsyncMock(
            side_effect=InferenceError("not json", USAGE, code="non_json_content")
        ),
    )

    result = await _run()

    assert result.standing == "Email them"
    cost_log.assert_awaited_once()


@pytest.mark.parametrize(
    "failure",
    ["no key", "refused", "call failed", "hang", "switched off"],
)
async def test_a_model_that_cannot_answer_changes_nothing(mocker, model_on, failure):
    call = model_says(mocker, standing="Emails going out")
    if failure == "no key":
        mocker.patch.object(
            level3, "resolve_route", side_effect=InferenceError("no key")
        )
    elif failure == "refused":
        model_on.return_value = "Your plan has no usage allowance for this right now."
    elif failure == "call failed":
        call.side_effect = InferenceError("HTTP 500")
    elif failure == "hang":

        async def hang(*_args, **_kwargs):
            await asyncio.Event().wait()

        call.side_effect = hang
        mocker.patch.object(level3.config, "task_keeper_llm_timeout_s", 0.01)
    else:
        mocker.patch.object(level3.config, "task_keeper_llm_enabled", False)
    decision = make_decision(
        steps=steps(("Find the venues", "done"), ("Email them", "doing"))
    )

    async with asyncio.timeout(10):
        result = await _run(decision=decision)

    assert result == levels.LevelsResult(decision=decision)


# --- settling an unsure "finished?" ---------------------------------------


@pytest.fixture
def jev_unsure(mocker):
    """Jev leans "finished" but below the floor."""
    mocker.patch.object(level2, "_api_key", "test-key")
    mocker.patch.object(level2.config, "task_keeper_jev_enabled", True)
    return mocker.patch.object(
        level2,
        "call_jev",
        AsyncMock(return_value=jev_result({"turn": choice("finished", 0.5)})),
    )


@pytest.mark.parametrize(
    "answer, status",
    [
        ("yes", S.DONE),
        ("no", S.WORKING),
        ("cannot_tell", S.WORKING),
        ("probably", S.WORKING),
    ],
)
async def test_the_model_settles_what_jev_was_unsure_of(
    mocker, jev_unsure, answer, status
):
    model_says(
        mocker,
        standing="Emails sent",
        result="Emailed all three venues",
        finished=answer,
    )
    task = make_task(
        steps=steps(("Send", "doing")), last_sequence=1, last_turn_at=BASE_TIME
    )

    result = await _run(
        task=task, decision=make_decision(steps=steps(("Send", "doing"))), focus=task.id
    )

    assert result.decision is not None and result.decision.status == status
    settled = [e for e in result.events if e.level == 3]
    assert [e.data["answer"] for e in settled] == [
        answer if answer in ("yes", "no", "cannot_tell") else "cannot_tell"
    ]
    if status == S.DONE:
        assert result.decision.reason == "llm_finished"
        assert result.decision.result is not None
        assert result.decision.result.summary == "Emailed all three venues"


async def test_a_settled_finish_is_refused_while_an_approval_is_open(mocker):
    model_says(mocker, standing="Waiting", finished="yes")
    decision = make_decision(status=S.NEEDS_YOU, waiting_on="Your OK on 1 action")
    needed = level3.WordsNeeded(standing=True, settle=True)

    outcome = level3.apply(
        make_task(),
        make_facts(waiting_approvals=1),
        decision,
        level3.KeeperWords(standing="Waiting", finished="yes"),
        needed,
        turn_id="t",
    )

    assert outcome.decision.status == S.NEEDS_YOU
    [event] = outcome.events
    assert (event.level, event.data["applied"]) == (3, False)


def test_the_instructions_follow_the_copy_rules():
    needed = level3.WordsNeeded(title=True, standing=True, result=True, settle=True)
    text = level3.SYSTEM_PROMPT + level3.asks(needed)

    for word in ("agent", "graph", "copilot", "autopilot", " job"):
        assert word not in text.lower()
    assert "does not show that it is" in text


async def test_the_model_saying_finished_unasked_changes_no_status(mocker):
    """With Jev not unsure, "finished?" is not asked; an answer the model
    gives anyway, and a result line, are ignored."""
    model_says(mocker, standing="Emails sent", result="All sent", finished="yes")
    decision = make_decision(
        steps=steps(("Find the venues", "done"), ("Email them", "doing"))
    )

    result = await _run(decision=decision)

    assert result.decision is not None
    assert (result.decision.status, result.decision.result) == (S.WORKING, None)
    assert result.events == []
    asks = level3.structured_complete.await_args.args[1][1]["content"]
    assert "- finished:" not in asks and "- result:" not in asks
