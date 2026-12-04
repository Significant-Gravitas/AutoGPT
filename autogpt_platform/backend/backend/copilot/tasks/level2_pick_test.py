"""Which open task level 2 judges in a run (Jev stubbed): the only one, or
the one Jev is sure the turn was about."""

import pytest
from typesafe_sdk import Choice

from backend.copilot.tasks import level2, levels
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, user_row
from backend.copilot.tasks.keeper_fixtures import (
    choice,
    jev_result,
    make_read,
    make_task,
)

READ = make_read([user_row(1, "Book the hotel"), assistant_row(2, "Booked.")])
TRIP = make_task(id="task-a", title="Email the venues")
HOTEL = make_task(id="task-b", title="Book the hotel")


async def test_with_one_open_task_jev_is_not_asked_which(jev):
    assert await levels.focus_task(READ, [TRIP]) == "task-a"
    jev.assert_not_called()


async def test_with_several_open_jev_picks_by_title(jev):
    jev.return_value = jev_result({"task": choice("task_2", 0.8)})

    assert await levels.focus_task(READ, [TRIP, HOTEL]) == "task-b"

    [call] = jev.await_args_list
    question = call.args[2]["task"]
    assert isinstance(question, Choice)
    assert question.criteria == {
        "task_1": "Email the venues",
        "task_2": "Book the hotel",
        "none": "none of them, or it cannot be told",
    }
    assert "customer: Book the hotel" in call.args[1]["turn"]


@pytest.mark.parametrize(
    "answer", [choice("none", 0.9), choice("task_1", 0.3), choice("task_9", 0.9)]
)
async def test_no_sure_pick_means_level_2_judges_none(jev, answer):
    jev.return_value = jev_result({"task": answer})

    assert await levels.focus_task(READ, [TRIP, HOTEL]) is None


async def test_with_level_2_off_no_task_is_judged(jev, mocker):
    mocker.patch.object(level2.config, "task_keeper_jev_enabled", False)

    assert await levels.focus_task(READ, [TRIP, HOTEL]) is None
    assert await levels.focus_task(READ, [TRIP]) is None
    jev.assert_not_called()
