"""Level 3 of the keeper: a small model writes a task's words (model stubbed).

A reply that is too long, empty or off-format gives way to the plain
fallbacks in ``words.py``; a model that cannot be asked changes nothing."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.copilot.inference.context import InferenceError
from backend.copilot.tasks import level2, level3, levels
from backend.copilot.tasks.chat_rows_fixtures import BASE_TIME
from backend.copilot.tasks.keeper_fixtures import (
    DONE_CLAIMS,
    USAGE,
    choice,
    jev_result,
    make_decision,
    make_facts,
    make_task,
    run_levels_on,
    steps,
    words_reply,
)
from backend.copilot.tasks.level1 import task_changes
from backend.copilot.tasks.words import (
    RESULT_MAX_CHARS,
    TITLE_MAX_CHARS,
    fallback_standing,
)

S = ExpertTaskStatus
MOVED = steps(("Find the venues", "done"), ("Email them", "doing"))
STARTING = make_task(steps=steps(("Find the venues", "doing")), last_turn_at=None)


def _asked(small_model: AsyncMock) -> str:
    return small_model.await_args.args[1][1]["content"]


async def test_the_model_writes_the_title_when_a_task_starts(small_model):
    small_model.return_value = words_reply(title="Venue emails for the 12th")

    result = await run_levels_on(task=STARTING)

    assert result.title == "Venue emails for the 12th"
    assert "<task_packet>" in _asked(small_model)
    assert "called send_email -&gt; ok: Sent to 3" in _asked(small_model)
    system = small_model.await_args.args[1][0]["content"]
    assert "standing" not in system and "- standing:" not in _asked(small_model)


async def test_a_starter_task_keeps_the_title_the_person_picked(small_model):
    small_model.return_value = words_reply(title="Something else")
    task = make_task(origin=ExpertTaskOrigin.STARTER, last_turn_at=None)

    result = await run_levels_on(task=task)

    assert result.title is None
    small_model.assert_not_called()


async def test_after_a_turn_that_changed_nothing_no_model_is_asked(small_model):
    same = steps(("Find the venues", "doing"), ("Email them", "todo"))

    await run_levels_on(
        decision=make_decision(steps=same), facts=make_facts(steps=same)
    )

    small_model.assert_not_called()


async def test_an_open_task_whose_title_is_set_asks_no_model(small_model):
    decision = make_decision(steps=MOVED)

    result = await run_levels_on(decision=decision)

    small_model.assert_not_called()
    assert result == levels.LevelsResult(decision=decision)


@pytest.mark.parametrize("asked", ["title", "finished"])
@pytest.mark.parametrize("claim", DONE_CLAIMS)
async def test_an_open_task_s_standing_line_is_never_the_model_s(
    jev, small_model, claim, asked
):
    """Whatever the model writes, an open task's record carries level 1's
    plain line, worded from its steps, and none of the model's text."""
    jev.return_value = jev_result({"turn": choice("finished", 0.5)})
    small_model.return_value = words_reply(
        title="Venue emails", standing=claim, result=claim, finished="no"
    )
    task = STARTING
    if asked == "finished":
        task = make_task(last_sequence=1, last_turn_at=BASE_TIME)
    facts, decision = make_facts(), make_decision(steps=MOVED)

    result = await run_levels_on(
        task=task,
        facts=facts,
        decision=decision,
        focus=task.id if asked == "finished" else None,
    )

    small_model.assert_awaited_once()
    assert result.decision.status == S.WORKING
    changes, events = result.amend(
        *task_changes(
            facts, result.decision, turn_id="t", last_sequence=4, now=BASE_TIME
        )
    )
    assert changes.standing == fallback_standing(MOVED, S.WORKING, None)
    assert claim not in str([changes.model_dump(), [e.data for e in events]])


async def test_the_result_line_is_written_when_the_task_finishes(small_model, mocker):
    cost_log = mocker.patch(
        "backend.copilot.inference.record.persist_and_record_usage", AsyncMock()
    )
    small_model.return_value = words_reply(result="Emailed all three venues")
    done = make_decision(
        status=S.DONE, reason="all_steps_done", steps=steps(("Send", "done"))
    )

    result = await run_levels_on(decision=done)

    assert result.decision is not None and result.decision.result is not None
    assert result.decision.result.summary == "Emailed all three venues"
    assert small_model.await_args.kwargs["max_output_tokens"] <= 300
    ctx = small_model.await_args.args[0]
    assert (ctx.job.kind, ctx.job.tier) == ("task_keeper", "aux")
    assert cost_log.await_args.kwargs["block_name_override"] == "copilot:task_keeper"


@pytest.mark.parametrize(
    "field, reply",
    [
        ("result", ""),
        ("result", "y" * (RESULT_MAX_CHARS + 1)),
        ("result", "**Sent**"),
        ("result", "Sent the first two\nand the third"),
        ("title", ""),
        ("title", "t" * (TITLE_MAX_CHARS + 1)),
        ("title", "# Venue emails"),
        ("title", "The agent is sending the emails"),
    ],
)
async def test_a_reply_too_long_empty_or_off_format_gives_way_to_the_fallback(
    small_model, field, reply
):
    words = {"title": "Venue emails", "result": "Sent"}
    small_model.return_value = words_reply(**(words | {field: reply}))
    decision = make_decision(steps=MOVED)
    if field == "result":
        decision = make_decision(status=S.DONE, reason="r", steps=steps(("A", "done")))

    result = await run_levels_on(task=STARTING, decision=decision)

    assert result.decision is not None
    if field == "title":
        assert result.title is None
    else:
        assert result.decision.result is not None
        assert result.decision.result.summary == "Finished"


async def test_an_answer_that_is_not_json_gives_the_fallbacks_and_is_billed(
    small_model, mocker
):
    cost_log = mocker.patch(
        "backend.copilot.inference.record.persist_and_record_usage", AsyncMock()
    )
    small_model.side_effect = InferenceError("not json", USAGE, code="non_json_content")

    result = await run_levels_on(task=STARTING)

    assert result.title is None
    cost_log.assert_awaited_once()


async def _hang(*_args, **_kwargs):
    await asyncio.Event().wait()


@pytest.mark.parametrize(
    "failure",
    ["no key", "refused", "lookup failed", "call failed", "hang", "switched off"],
)
async def test_a_model_that_cannot_answer_changes_nothing(small_model, mocker, failure):
    small_model.return_value = words_reply(title="Venue emails")
    if failure == "no key":
        no_key = InferenceError("no key")
        mocker.patch.object(level3, "resolve_route", side_effect=no_key)
    elif failure == "refused":
        refusal = AsyncMock(return_value="No usage allowance for this right now.")
        mocker.patch.object(level3, "platform_spend_refusal", refusal)
    elif failure == "lookup failed":
        mocker.patch(
            "backend.copilot.trial_cost_context.get_ready_usage_state",
            AsyncMock(side_effect=RuntimeError("database down")),
        )
    elif failure == "call failed":
        small_model.side_effect = InferenceError("HTTP 500")
    elif failure == "hang":
        small_model.side_effect = _hang
        mocker.patch.object(level3.config, "task_keeper_llm_timeout_s", 0.01)
    else:
        mocker.patch.object(level3.config, "task_keeper_llm_enabled", False)
    decision = make_decision(steps=MOVED)

    async with asyncio.timeout(10):
        result = await run_levels_on(task=STARTING, decision=decision)

    assert result == levels.LevelsResult(decision=decision)


def test_the_instructions_follow_the_copy_rules():
    needed = level3.WordsNeeded(title=True, result=True, settle=True)
    text = level3.SYSTEM_PROMPT + level3.asks(needed)

    for word in ("agent", "graph", "copilot", "autopilot", " job"):
        assert word not in text.lower()
    assert "does not show that it is" in text


@pytest.mark.parametrize("broken", ["level 2", "level 3"])
async def test_an_error_inside_one_level_never_costs_the_others(
    jev, small_model, mocker, broken
):
    jev.return_value = jev_result({"turn": choice("advanced", 0.9)})
    small_model.return_value = words_reply(title="Venue emails")
    if broken == "level 2":
        mocker.patch.object(level2, "apply", side_effect=KeyError("a bug"))
    else:
        mocker.patch.object(level3, "apply", side_effect=KeyError("a bug"))
    task = make_task(steps=steps(("Send", "doing")), last_sequence=1)
    decision = make_decision(steps=steps(("Send", "doing")))

    result = await run_levels_on(task=task, decision=decision, focus=task.id)

    assert result.decision == decision
    if broken == "level 2":
        assert result.title == "Venue emails"
        assert all(event.level != 2 for event in result.events)
    else:
        assert result.title is None
        assert {event.level for event in result.events} == {2}


@pytest.mark.parametrize("reply", ["...", ".", " . "])
async def test_a_title_of_only_full_stops_gives_way_to_the_fallback(small_model, reply):
    small_model.return_value = words_reply(title=reply)

    result = await run_levels_on(task=STARTING)

    assert result.title is None


async def test_with_no_platform_key_level_3_reads_and_asks_nothing(small_model, mocker):
    mocker.patch.object(level3, "has_platform_key", return_value=False)

    result = await run_levels_on(task=STARTING)

    assert not level3.enabled()
    level3.platform_spend_refusal.assert_not_called()
    small_model.assert_not_called()
    assert result.title is None


async def test_a_route_that_cannot_resolve_is_found_before_the_allowance_is_read(
    small_model, mocker
):
    mocker.patch.object(level3, "resolve_route", side_effect=InferenceError("no key"))

    await run_levels_on(task=STARTING)

    level3.platform_spend_refusal.assert_not_called()
    small_model.assert_not_called()
