"""Level 3 of the keeper: a small model writes a task's words (model stubbed).

A reply that is too long, empty or off-format gives way to the plain
fallbacks in ``words.py``; a model that cannot be asked changes nothing."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.copilot.inference.context import InferenceError
from backend.copilot.tasks import level2, level3, levels, titles
from backend.copilot.tasks.chat_rows_fixtures import BASE_TIME
from backend.copilot.tasks.keeper_fixtures import (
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
from backend.copilot.tasks.words import RESULT_MAX_CHARS, TITLE_MAX_CHARS
from backend.data.expert_task_models import ExpertTaskNextStep, ExpertTaskResult

S = ExpertTaskStatus
MOVED = steps(("Find the venues", "done"), ("Email them", "doing"))
# On its first turn, still titled with what the customer asked (the plain
# title ``words.fallback_title`` gave it), in the read ``run_levels_on`` uses.
STARTING = make_task(
    title="Email the three venues about the 12th",
    steps=steps(("Find the venues", "doing")),
    last_turn_at=None,
)
# The same task once a title was written for it (the chat's, or a short one).
NAMED = STARTING.model_copy(update={"title": "Venue emails"})
# Level 1 closed the task: every step done.
CLOSED = make_decision(
    status=S.DONE, reason="all_steps_done", steps=steps(("Find the venues", "done"))
)


def _asked(small_model: AsyncMock) -> str:
    return small_model.await_args.args[1][1]["content"]


async def test_a_task_closed_on_its_first_turn_gets_the_model_s_title_and_result(
    small_model,
):
    small_model.return_value = words_reply(
        title="Venue emails for the 12th", result="Emailed all three venues"
    )

    result = await run_levels_on(task=STARTING, decision=CLOSED)

    assert result.title == "Venue emails for the 12th"
    assert result.decision.result is not None
    assert result.decision.result.summary == "Emailed all three venues"
    assert "<task_packet>" in _asked(small_model)
    assert "called send_email -&gt; ok: Sent to 3" in _asked(small_model)
    assert "- title:" in _asked(small_model) and "- finished:" not in _asked(
        small_model
    )
    system = small_model.await_args.args[1][0]["content"]
    assert "standing" not in system and "- standing:" not in _asked(small_model)


async def test_an_open_task_on_its_first_turn_whose_title_was_written_asks_nothing(
    small_model,
):
    small_model.return_value = words_reply(title="Venue emails for the 12th")
    decision = make_decision(steps=MOVED)

    result = await run_levels_on(task=NAMED, decision=decision)

    small_model.assert_not_called()
    assert result == levels.LevelsResult(decision=decision)


async def test_an_open_task_still_on_its_plain_title_is_named_on_its_first_turn(
    small_model,
):
    """The safety net when neither the chat's title nor a short title
    reached the task: its title only, never a result or a standing line."""
    small_model.return_value = words_reply(
        title="Venue emails for the 12th", result="Emailed all three venues"
    )
    decision = make_decision(steps=MOVED)

    result = await run_levels_on(task=STARTING, decision=decision)

    assert result.title == "Venue emails for the 12th"
    assert result.decision == decision
    asked = _asked(small_model)
    assert "- title:" in asked and "- result:" not in asked


async def test_a_closed_task_whose_title_was_written_keeps_it(small_model):
    small_model.return_value = words_reply(title="Something else", result="Sent")

    result = await run_levels_on(task=NAMED, decision=CLOSED)

    assert result.title is None
    assert "- title:" not in _asked(small_model)
    assert "- result:" in _asked(small_model)


async def test_the_plain_title_is_named_on_the_first_turn_only(small_model):
    later = STARTING.model_copy(update={"last_turn_at": BASE_TIME, "last_sequence": 1})

    await run_levels_on(task=later, decision=make_decision(steps=MOVED))

    small_model.assert_not_called()


async def test_a_short_title_on_its_way_is_not_written_twice(small_model, mocker):
    mocker.patch.object(titles, "short_title_pending", return_value=True)

    await run_levels_on(task=STARTING, decision=make_decision(steps=MOVED))

    small_model.assert_not_called()


async def test_a_starter_task_keeps_the_title_the_person_picked(small_model):
    small_model.return_value = words_reply(title="Something else", result="Sent")
    task = make_task(origin=ExpertTaskOrigin.STARTER, last_turn_at=None)

    result = await run_levels_on(task=task, decision=CLOSED)

    assert result.title is None
    assert "- title:" not in _asked(small_model)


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

    result = await run_levels_on(task=STARTING, decision=CLOSED)

    assert result.decision.result is not None
    if field == "title":
        assert (result.title, result.decision.result.summary) == (None, "Sent")
    else:
        assert (result.title, result.decision.result.summary) == (
            "Venue emails",
            "Finished",
        )


async def test_an_answer_that_is_not_json_gives_the_fallbacks_and_is_billed(
    small_model, mocker
):
    cost_log = mocker.patch(
        "backend.copilot.inference.record.persist_and_record_usage", AsyncMock()
    )
    small_model.side_effect = InferenceError("not json", USAGE, code="non_json_content")

    result = await run_levels_on(task=STARTING, decision=CLOSED)

    assert result.title is None
    assert result.decision.result is not None
    assert result.decision.result.summary == "Finished"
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

    async with asyncio.timeout(10):
        result = await run_levels_on(task=STARTING, decision=CLOSED)

    assert result == levels.LevelsResult(decision=CLOSED)


def test_the_step_words_are_asked_plain_under_15_words_and_without_short_forms():
    asked = level3.asks(level3.WordsNeeded(next_step=True))

    assert "under 15 words" in asked
    assert "short forms such as PM" in asked


def test_the_instructions_follow_the_copy_rules():
    needed = level3.WordsNeeded(title=True, result=True, settle=True, next_step=True)
    text = level3.SYSTEM_PROMPT + level3.asks(needed)

    for word in ("agent", "graph", "copilot", "autopilot", " job"):
        assert word not in text.lower()
    assert "does not show that it is" in text


async def test_an_error_inside_level_2_still_leaves_level_3_its_turn(
    jev, small_model, mocker
):
    jev.return_value = jev_result({"turn": choice("finished", 0.9)})
    mocker.patch.object(level2, "apply", side_effect=KeyError("a bug"))
    asked = mocker.spy(level3, "words_needed")
    task = make_task(steps=steps(("Send", "doing")), last_sequence=1)
    decision = make_decision(steps=steps(("Send", "doing")))

    result = await run_levels_on(task=task, decision=decision, focus=task.id)

    assert result.decision == decision
    assert all(event.level != 2 for event in result.events)
    asked.assert_called_once()
    small_model.assert_not_called()


async def test_an_error_inside_level_3_never_costs_level_2(jev, small_model, mocker):
    jev.return_value = jev_result({"turn": choice("finished", 0.9)})
    small_model.return_value = words_reply(title="Venue emails", result="Sent")
    mocker.patch.object(level3, "apply", side_effect=KeyError("a bug"))
    task = make_task(steps=steps(("Send", "doing")), last_sequence=1)
    decision = make_decision(steps=steps(("Send", "doing")))

    result = await run_levels_on(task=task, decision=decision, focus=task.id)

    assert (result.decision.status, result.decision.reason) == (
        S.DONE,
        "jev_finished",
    )
    small_model.assert_awaited_once()
    assert result.title is None
    assert {event.level for event in result.events} == {2}


@pytest.mark.parametrize("reply", ["...", ".", " . "])
async def test_a_title_of_only_full_stops_gives_way_to_the_fallback(small_model, reply):
    small_model.return_value = words_reply(title=reply)

    result = await run_levels_on(task=STARTING, decision=CLOSED)

    assert result.title is None


async def test_with_no_platform_key_level_3_reads_and_asks_nothing(small_model, mocker):
    mocker.patch.object(level3, "has_platform_key", return_value=False)

    result = await run_levels_on(task=STARTING, decision=CLOSED)

    assert not level3.enabled()
    level3.platform_spend_refusal.assert_not_called()
    small_model.assert_not_called()
    assert result.title is None


async def test_a_route_that_cannot_resolve_is_found_before_the_allowance_is_read(
    small_model, mocker
):
    mocker.patch.object(level3, "resolve_route", side_effect=InferenceError("no key"))

    await run_levels_on(task=STARTING, decision=CLOSED)

    level3.platform_spend_refusal.assert_not_called()
    small_model.assert_not_called()


async def test_the_model_s_result_line_keeps_what_the_expert_found(small_model):
    """The keeper's result line sits beside the Expert's own sentence on what
    was found and its points; writing one never drops the other."""
    small_model.return_value = words_reply(result="Emailed all three venues")
    found = ExpertTaskResult(found="All three venues replied.", points=["One is full"])
    done = make_decision(
        status=S.DONE,
        reason="all_steps_done",
        steps=steps(("Send", "done")),
        result=found,
    )

    result = await run_levels_on(decision=done)

    assert result.decision is not None and result.decision.result is not None
    kept = result.decision.result
    assert kept.summary == "Emailed all three venues"
    assert (kept.found, kept.points) == (found.found, found.points)


# A one-time next step the small model may write for a task closed with none.
STEP_WORDS = {
    "next_ask": "Want me to draft a reply to each venue?",
    "next_button": "Yes, draft the replies",
    "next_title": "Replies to the venues",
}


def _offered(result: levels.LevelsResult) -> list:
    return [event for event in result.events if event.kind == "next_step_offered"]


async def test_a_task_closed_with_no_step_gets_a_one_time_step_from_the_words_call(
    small_model,
):
    """Every finished task offers one next step: when the Expert offered
    none, the words call that writes the result line also writes one, whose
    yes only sends the button's words to the chat."""
    small_model.return_value = words_reply(
        result="Emailed all three venues", **STEP_WORDS
    )

    result = await run_levels_on(task=NAMED, decision=CLOSED)

    small_model.assert_awaited_once()
    assert "- next_step:" in _asked(small_model)
    assert result.next_step == ExpertTaskNextStep(
        ask="Want me to draft a reply to each venue?",
        button="Yes, draft the replies",
        title="Replies to the venues",
        prompt="Yes, draft the replies",
        cron=None,
        state="offered",
    )
    [event] = _offered(result)
    assert (event.level, event.turn_id) == (3, "turn-1")
    assert event.data == {"repeats": False, "by": "keeper"}


@pytest.mark.parametrize(
    "words",
    [
        {"next_button": "Yes, every Monday"},
        {"next_button": "Yes, weekly"},
        {"next_ask": "Want me to check the venues each morning?"},
        {"next_title": "Daily venue check"},
    ],
)
async def test_level_3_never_writes_a_cron_or_a_step_that_names_a_repeat(
    small_model, words
):
    """Only the Expert's own call sets up a repeat, with the server's words
    for its cron; a yes to level 3's step only sends its button's words, so a
    step that promises a repeat is left out."""
    small_model.return_value = words_reply(result="Sent", **(STEP_WORDS | words))

    result = await run_levels_on(task=NAMED, decision=CLOSED)

    assert "cron" not in _asked(small_model) + level3.SYSTEM_PROMPT
    assert "cron" not in level3.KeeperWords.model_fields
    assert result.next_step is None
    assert _offered(result) == []


@pytest.mark.parametrize(
    "words",
    [
        {"next_ask": ""},
        {"next_button": ""},
        {"next_title": ""},
        {"next_ask": "Want me to read https://example.com for each venue?"},
        {"next_button": "Yes, draft the replies for each one of the three venues"},
        {"next_ask": "**Want** me to draft the replies?"},
        {"next_title": "Replies to\nthe venues"},
        {"next_ask": "Want the agent to draft the replies?"},
        {
            "next_ask": "Want me to run a review-mining pass across the top three "
            "tools to see what real users complain about?"
        },
        {"next_title": "The PM brief"},
        {"next_button": "Yes, send them to QA"},
    ],
)
async def test_step_words_a_card_may_not_show_leave_no_step(small_model, words):
    """A question of 15 words or more, or a short form such as PM, leaves no
    step this run, and the model is not asked again: the levels share a
    deadline kept for level 1's write."""
    small_model.return_value = words_reply(result="Sent", **(STEP_WORDS | words))

    result = await run_levels_on(task=NAMED, decision=CLOSED)

    small_model.assert_awaited_once()
    assert result.decision.result is not None
    assert result.decision.result.summary == "Sent"
    assert result.next_step is None
    assert _offered(result) == []


async def test_a_task_that_already_offered_a_step_asks_for_none(small_model):
    small_model.return_value = words_reply(result="Sent", **STEP_WORDS)
    offered = ExpertTaskNextStep(
        ask="Want me to do this every week?",
        button="Yes, every Monday at 9:00 AM",
        title="Venue emails",
        prompt="Email the venues",
        cron="0 9 * * 1",
    )

    result = await run_levels_on(
        task=NAMED.model_copy(update={"next_step": offered}), decision=CLOSED
    )

    assert "- next_step:" not in _asked(small_model)
    assert result.next_step is None
    assert _offered(result) == []


async def test_an_open_task_asks_for_no_step(small_model):
    small_model.return_value = words_reply(title="Venue emails", **STEP_WORDS)

    result = await run_levels_on(task=STARTING, decision=make_decision(steps=MOVED))

    assert "- next_step:" not in _asked(small_model)
    assert result.next_step is None


async def test_a_turn_nobody_watched_asks_for_no_step(small_model):
    """As ``offer_next_step`` refuses an unattended turn: its words come
    from pages nobody saw it read."""
    small_model.return_value = words_reply(result="Sent", **STEP_WORDS)

    result = await run_levels_on(task=NAMED, decision=CLOSED, unattended=True)

    assert "- next_step:" not in _asked(small_model)
    assert result.next_step is None


async def test_a_task_only_the_model_s_own_finished_closed_gets_no_step(
    jev, small_model
):
    """Like its result line: no line the model writes reaches a task that
    the saved facts or Jev did not close."""
    jev.return_value = jev_result({"turn": choice("finished", 0.5)})
    small_model.return_value = words_reply(finished="yes", **STEP_WORDS)
    task = make_task(steps=steps(("Send", "doing")), last_sequence=1)
    decision = make_decision(steps=steps(("Send", "doing")))

    result = await run_levels_on(task=task, decision=decision, focus=task.id)

    assert result.decision.status == S.DONE
    assert "- next_step:" not in _asked(small_model)
    assert result.next_step is None


@pytest.mark.parametrize("failure", ["switched off", "call failed", "no answer"])
async def test_with_level_3_off_or_failing_no_step_is_written(
    small_model, mocker, failure
):
    small_model.return_value = words_reply(result="Sent", **STEP_WORDS)
    if failure == "switched off":
        mocker.patch.object(level3.config, "task_keeper_llm_enabled", False)
    elif failure == "call failed":
        small_model.side_effect = InferenceError("HTTP 500")
    else:
        small_model.side_effect = InferenceError("not json", USAGE, code="non_json")

    result = await run_levels_on(task=NAMED, decision=CLOSED)

    assert result.next_step is None
    assert _offered(result) == []


async def test_a_closed_task_with_no_conclusion_asks_the_model_for_it(small_model):
    """Nobody wrote what was found: the words call that writes the result
    line also asks for the Expert's conclusion, read from the finishing
    reply, which it is given."""
    small_model.return_value = words_reply(
        result="Emailed all three venues", found="All three venues have the 12th free."
    )

    result = await run_levels_on(task=NAMED, decision=CLOSED)

    assert result.decision.result is not None
    assert result.decision.result.found == "All three venues have the 12th free."
    asked = _asked(small_model)
    assert "- found:" in asked
    assert "<last_reply>" in asked and "All three are sent." in asked


async def test_the_expert_s_own_conclusion_is_not_asked_again(small_model):
    small_model.return_value = words_reply(
        result="Emailed all three venues", found="Something else."
    )
    own = ExpertTaskResult(found="All three venues replied.")
    done = CLOSED.model_copy(update={"result": own})

    result = await run_levels_on(task=NAMED, decision=done)

    assert "- found:" not in _asked(small_model)
    assert result.decision.result is not None
    assert result.decision.result.found == own.found


@pytest.mark.parametrize(
    "said, kept",
    [
        (
            "**All three venues have the 12th free.**",
            "All three venues have the 12th free.",
        ),
        ("My pick is https://venues.example.com", ""),
        ("Book plan 3f2a9c1e-7b4d-4c1a-9e2f-0a1b2c3d4e5f.", ""),
        ("f" * 141, ""),
    ],
)
async def test_the_model_s_conclusion_is_one_plain_line_a_card_may_show(
    small_model, said, kept
):
    small_model.return_value = words_reply(
        result="Emailed all three venues", found=said
    )

    result = await run_levels_on(task=NAMED, decision=CLOSED)

    assert result.decision.result is not None
    assert result.decision.result.found == kept
    assert result.decision.result.summary == "Emailed all three venues"


async def test_a_task_that_does_not_hold_the_chat_s_reply_is_not_asked_for_it(
    small_model,
):
    """With two open tasks in a chat, the reply is the one the turn's
    signals tie to: another task closed in the same turn gets its result
    line, never a conclusion read from a reply about other work."""
    small_model.return_value = words_reply(
        result="Emailed all three venues", found="My pick is Buffer."
    )

    result = await run_levels_on(
        task=NAMED, decision=CLOSED, facts=make_facts(holds_chat_facts=False)
    )

    asked = _asked(small_model)
    assert "- result:" in asked
    assert "- found:" not in asked and "<last_reply>" not in asked
    assert result.decision.result is not None
    assert result.decision.result.found == ""


async def test_a_reply_that_cannot_be_read_still_gets_the_result_line(
    small_model, mocker
):
    mocker.patch.object(levels, "last_reply", side_effect=RuntimeError)
    small_model.return_value = words_reply(
        result="Emailed all three venues", found="My pick is Buffer."
    )

    result = await run_levels_on(task=NAMED, decision=CLOSED)

    assert "- found:" not in _asked(small_model)
    assert result.decision.result is not None
    assert (result.decision.result.summary, result.decision.result.found) == (
        "Emailed all three venues",
        "",
    )
