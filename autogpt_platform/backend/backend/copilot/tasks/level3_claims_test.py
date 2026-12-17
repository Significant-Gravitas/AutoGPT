"""No line the small model writes reaches a task the saved facts or Jev did
not close (Jev and the model stubbed): whatever it says, an open task keeps
its plain words, and a task the model itself closed keeps the plain result
line."""

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.chat_rows_fixtures import BASE_TIME
from backend.copilot.tasks.facts import TaskFacts
from backend.copilot.tasks.keeper_fixtures import (
    DONE_CLAIMS,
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
from backend.copilot.tasks.levels import LevelsResult
from backend.copilot.tasks.words import fallback_result, fallback_standing

S = ExpertTaskStatus
MOVED = steps(("Find the venues", "done"), ("Email them", "doing"))


def _written(facts: TaskFacts, result: LevelsResult) -> str:
    """Everything the keeper's one write puts on the record and its log."""
    changes, events = result.amend(
        *task_changes(
            facts, result.decision, turn_id="t", last_sequence=4, now=BASE_TIME
        )
    )
    return str([changes.model_dump(), [event.data for event in events]])


@pytest.mark.parametrize("claim", DONE_CLAIMS)
@pytest.mark.parametrize("asked", ["first turn", "jev unsure"])
async def test_no_line_the_model_writes_reaches_an_open_task(
    jev, small_model, claim, asked
):
    jev.return_value = jev_result({"turn": choice("finished", 0.5)})
    small_model.return_value = words_reply(title=claim, result=claim, finished="no")
    first_turn = asked == "first turn"
    task = make_task(
        steps=steps(("Find the venues", "doing")),
        last_sequence=0 if first_turn else 1,
        last_turn_at=None if first_turn else BASE_TIME,
    )
    facts = make_facts()

    result = await run_levels_on(
        task=task,
        facts=facts,
        decision=make_decision(steps=MOVED),
        focus=None if first_turn else task.id,
    )

    assert result.decision.status == S.WORKING
    assert result.title is None
    assert claim not in _written(facts, result)
    assert f"'standing': '{fallback_standing(MOVED, S.WORKING, None)}'" in (
        _written(facts, result)
    )


@pytest.mark.parametrize("claim", DONE_CLAIMS)
async def test_a_task_the_model_closed_keeps_the_plain_result_line(
    jev, small_model, claim
):
    jev.return_value = jev_result({"turn": choice("finished", 0.5)})
    small_model.return_value = words_reply(
        title=claim, result=claim, found=claim, finished="yes"
    )
    task = make_task(steps=MOVED, last_sequence=1, last_turn_at=BASE_TIME)
    facts = make_facts(steps=MOVED)

    result = await run_levels_on(
        task=task, facts=facts, decision=make_decision(steps=MOVED), focus=task.id
    )

    assert (result.decision.status, result.decision.reason) == (
        S.DONE,
        "llm_finished",
    )
    assert result.decision.result is not None
    assert result.decision.result.summary == fallback_result(None)
    assert claim not in _written(facts, result)
    asked = small_model.await_args.args[1][1]["content"]
    assert "- finished:" in asked
    assert "- result:" not in asked and "- title:" not in asked
    assert "- found:" not in asked
    assert not result.decision.result.found
