"""Level 3 settling a "finished?" Jev was unsure of (both stubbed): one
question, "cannot tell" allowed, and never a close the saved facts forbid."""

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks import level3
from backend.copilot.tasks.chat_rows_fixtures import BASE_TIME
from backend.copilot.tasks.keeper_fixtures import (
    choice,
    jev_result,
    make_decision,
    make_facts,
    make_task,
    run_levels_on,
    steps,
    words_reply,
)

S = ExpertTaskStatus
SENDING = steps(("Send", "doing"))


@pytest.mark.parametrize(
    "answer, settled, status",
    [
        ("yes", "yes", S.DONE),
        ("no", "no", S.WORKING),
        ("cannot_tell", "cannot_tell", S.WORKING),
        ("probably", "cannot_tell", S.WORKING),
    ],
)
async def test_the_model_settles_what_jev_was_unsure_of(
    jev, small_model, answer, settled, status
):
    jev.return_value = jev_result({"turn": choice("finished", 0.5)})
    small_model.return_value = words_reply(
        result="Emailed all three venues", finished=answer
    )
    task = make_task(steps=SENDING, last_sequence=1, last_turn_at=BASE_TIME)

    result = await run_levels_on(
        task=task, decision=make_decision(steps=SENDING), focus=task.id
    )

    assert result.decision is not None and result.decision.status == status
    assert [e.data["answer"] for e in result.events if e.level == 3] == [settled]
    if status == S.DONE:
        assert result.decision.reason == "llm_finished"
        assert result.decision.result is not None
        assert result.decision.result.summary == "Finished"


async def test_without_an_unsure_jev_finished_is_never_asked(small_model):
    """The model saying "finished" unasked, about a task level 1 closed,
    changes no status and logs no answer."""
    small_model.return_value = words_reply(
        title="Venue emails", result="All sent", finished="no"
    )
    closed = make_decision(
        status=S.DONE, reason="all_steps_done", steps=steps(("Send", "done"))
    )

    result = await run_levels_on(task=make_task(last_turn_at=None), decision=closed)

    assert (result.decision.status, result.decision.reason) == (
        S.DONE,
        "all_steps_done",
    )
    assert result.events == []
    asked = small_model.await_args.args[1][1]["content"]
    assert "- finished:" not in asked and "- result:" in asked


def test_a_settled_finish_is_refused_while_an_approval_is_open():
    decision = make_decision(status=S.NEEDS_YOU, waiting_on="Your OK on 1 action")
    needed = level3.WordsNeeded(settle=True)

    outcome = level3.apply(
        make_task(),
        make_facts(waiting_approvals=1),
        decision,
        level3.KeeperWords(finished="yes"),
        needed,
        turn_id="t",
    )

    assert outcome.decision.status == S.NEEDS_YOU
    [event] = outcome.events
    assert (event.level, event.data["applied"], event.data["refused"]) == (
        3,
        False,
        "the task is NEEDS_YOU",
    )
