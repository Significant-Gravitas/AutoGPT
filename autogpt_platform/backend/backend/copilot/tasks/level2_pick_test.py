"""Which open task level 2 judges in a run (Jev stubbed): the only one, or
the one Jev is sure the turn was about."""

import asyncio

import pytest
from typesafe_sdk import Choice

from backend.copilot.tasks import level2, levels
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, user_row
from backend.copilot.tasks.keeper_fixtures import (
    choice,
    jev_result,
    levels_run,
    make_decision,
    make_facts,
    make_read,
    make_task,
)

READ = make_read([user_row(1, "Book the hotel"), assistant_row(2, "Booked.")])
TRIP = make_task(id="task-a", title="Email the venues")
HOTEL = make_task(id="task-b", title="Book the hotel")


async def _focus(open_tasks, **changes) -> levels.LevelsRun:
    return await levels.focus_task(levels_run(read=READ, **changes), open_tasks)


async def test_with_one_open_task_jev_is_not_asked_which(jev):
    assert (await _focus([TRIP])).focus == "task-a"
    jev.assert_not_called()


async def test_with_several_open_jev_picks_by_title(jev):
    jev.return_value = jev_result({"task": choice("task_2", 0.8)})

    assert (await _focus([TRIP, HOTEL])).focus == "task-b"

    [call] = jev.await_args_list
    question = call.args[2]["task"]
    assert isinstance(question, Choice)
    assert question.criteria == {
        "task_1": "Email the venues",
        "task_2": "Book the hotel",
        "none": "none of them, or it cannot be told",
    }
    assert "customer: Book the hotel" in call.args[1]["turn"]


async def test_a_secret_in_a_title_never_reaches_jev(jev):
    key = "sk-proj-" + "AbCdEf0123456789" * 2
    leaky = make_task(id="task-c", title=f"Use key {key}")
    jev.return_value = jev_result({"task": choice("none", 0.9)})

    await _focus([leaky, HOTEL])

    [call] = jev.await_args_list
    criteria = call.args[2]["task"].criteria
    assert key not in str(criteria)
    assert criteria["task_1"] == "[withheld]"


@pytest.mark.parametrize(
    "answer", [choice("none", 0.9), choice("task_1", 0.3), choice("task_9", 0.9)]
)
async def test_no_sure_pick_means_level_2_judges_none(jev, answer):
    jev.return_value = jev_result({"task": answer})

    assert (await _focus([TRIP, HOTEL])).focus is None


async def test_with_level_2_off_no_task_is_judged(jev, mocker):
    mocker.patch.object(level2.config, "task_keeper_jev_enabled", False)

    assert (await _focus([TRIP, HOTEL])).focus is None
    assert (await _focus([TRIP])).focus is None
    jev.assert_not_called()


async def test_with_too_little_time_left_jev_is_not_asked_which(jev):
    now = asyncio.get_running_loop().time()

    run = await _focus([TRIP, HOTEL], deadline=now + 1.0)

    assert run.focus is None
    jev.assert_not_called()


@pytest.mark.parametrize(
    "task, answer, applied",
    [(HOTEL, "this", True), (TRIP, "another", False)],
)
async def test_the_pick_is_logged_on_each_task_with_its_probability(
    jev, task, answer, applied
):
    jev.return_value = jev_result({"task": choice("task_2", 0.8)})
    run = await _focus([TRIP, HOTEL])

    result = await levels.run_levels(run, task, make_facts(), make_decision())

    [pick] = [e for e in result.events if e.data.get("question") == "task"]
    assert (pick.kind, pick.level) == ("keeper_decision", 2)
    assert pick.data == {
        "question": "task",
        "answer": answer,
        "probability": 0.8,
        "sure": True,
        "applied": applied,
    }
