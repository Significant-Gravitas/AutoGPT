"""What the optional levels share in one keeper run: its deadline, which
level 1 never gives up time to, and how their part joins level 1's write."""

import asyncio

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks import level2, levels
from backend.copilot.tasks.keeper_fixtures import (
    make_decision,
    make_task,
    run_levels_on,
    steps,
    words_reply,
)
from backend.data.expert_task_models import ExpertTaskChanges


def test_a_title_the_levels_wrote_joins_level_1_s_write_as_it_is():
    cleared = ExpertTaskChanges(status=ExpertTaskStatus.WORKING, clear={"standing"})

    changes, _ = levels.LevelsResult(
        decision=make_decision(), title="Venue emails"
    ).amend(cleared, [])

    assert changes.title == "Venue emails"
    assert (changes.standing, changes.clear) == (None, frozenset({"standing"}))
    assert ExpertTaskChanges.model_validate(changes.model_dump()) == changes


@pytest.mark.parametrize("left, called", [(1.0, False), (60.0, True)])
async def test_level_3_asks_only_when_its_wait_fits_the_time_left(
    small_model, left, called
):
    small_model.return_value = words_reply(title="Venue emails")
    deadline = asyncio.get_running_loop().time() + left
    closed = make_decision(
        status=ExpertTaskStatus.DONE, reason="r", steps=steps(("Send", "done"))
    )

    # Still on the plain title the read's ask gave it, so a title is owed.
    task = make_task(title="Email the three venues about the 12th", last_turn_at=None)

    result = await run_levels_on(task=task, decision=closed, deadline=deadline)

    assert small_model.called is called
    assert result.title == ("Venue emails" if called else None)


async def test_a_level_still_running_at_the_deadline_is_cut_off(jev, mocker):
    async def slow(_packet):
        await asyncio.sleep(30)

    mocker.patch.object(level2, "check_task", side_effect=slow)
    mocker.patch.object(levels.config, "task_keeper_jev_timeout_s", 0.01)
    deadline = asyncio.get_running_loop().time() + 0.6
    task = make_task(steps=steps(("Send", "doing")), last_sequence=1)
    decision = make_decision(steps=steps(("Send", "doing")))

    async with asyncio.timeout(10):
        result = await run_levels_on(
            task=task, decision=decision, focus=task.id, deadline=deadline
        )

    assert result == levels.LevelsResult(decision=decision)
