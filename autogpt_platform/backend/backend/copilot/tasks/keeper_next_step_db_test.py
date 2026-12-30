"""Every finished task offers one next step: when the Expert offered none,
the keeper's words call writes a one-time step (against the real Postgres,
the small model stubbed)."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.copilot.tasks import facts, keeper, levels
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    TURN_ENDED,
    assistant_row,
    held_result,
    save_rows,
    todo_call,
    user_row,
)
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tasks.keeper_fixtures import words_reply
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_task, task_draft, task_user
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskLinkDraft,
    ExpertTaskNextStep,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")
S = ExpertTaskStatus

STEP_WORDS = {
    "next_ask": "Want me to draft a reply to each venue?",
    "next_button": "Yes, draft the replies",
    "next_title": "Replies to the venues",
}


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    reviews = MagicMock(get_pending_reviews_for_chat_session=AsyncMock(return_value=[]))
    mocker.patch.object(keeper, "review_db", return_value=reviews)
    experts = MagicMock(get_routine=AsyncMock(return_value=None))
    mocker.patch.object(facts, "experts_db", return_value=experts)


def _turn(user_id: str, chat_id: str, **changes: Any) -> TurnEnd:
    base = {
        "user_id": user_id,
        "session_id": chat_id,
        "turn_id": "turn-1",
        "started_at": BASE_TIME,
        "ended_at": TURN_ENDED,
        "outcome": "completed",
    }
    return TurnEnd.model_validate(base | changes)


async def _closing_turn(
    user_id: str, reply: str = "All three are emailed.", title: str = "Email the venues"
) -> tuple[str, ExpertTask]:
    """An open task with one step, and a turn that ticks it and ends with
    *reply*: level 1 closes the task, so the words call writes its result
    line."""
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(
        task_draft(
            user_id,
            chat_id,
            origin_ref="tracked:0",
            origin=ExpertTaskOrigin.TRACKED,
            title=title,
            steps=("Email them",),
        )
    )
    await save_rows(
        chat_id,
        [
            user_row(1, "Keep going"),
            *todo_call(2, "t", ("Email them", "completed")),
            assistant_row(4, reply),
        ],
    )
    return chat_id, task


async def _kept(task: ExpertTask) -> ExpertTask:
    kept = await expert_tasks.get_expert_task(task.id, task.user_id)
    assert kept is not None
    return kept


async def test_a_task_closed_with_no_step_is_stored_with_the_keeper_s_step(
    user_id, small_model
):
    small_model.return_value = words_reply(result="Emailed the venues", **STEP_WORDS)
    chat_id, task = await _closing_turn(user_id)

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    kept = await _kept(task)
    assert kept.status == S.DONE
    assert kept.next_step == ExpertTaskNextStep(
        ask="Want me to draft a reply to each venue?",
        button="Yes, draft the replies",
        title="Replies to the venues",
        prompt="Yes, draft the replies",
        cron=None,
        state="offered",
    )
    events = await expert_tasks.list_task_events(task.id, user_id)
    offered = [event for event in events if event.kind == "next_step_offered"]
    assert [(event.level, event.data) for event in offered] == [
        (3, {"repeats": False, "by": "keeper"})
    ]


async def test_the_expert_s_own_step_stays_and_no_step_is_asked(user_id, small_model):
    small_model.return_value = words_reply(result="Emailed the venues", **STEP_WORDS)
    chat_id, task = await _closing_turn(user_id)
    own = ExpertTaskNextStep(
        ask="Want me to do this every week?",
        button="Yes, every Monday at 9:00 AM",
        title="Venue emails",
        prompt="Email the venues",
        cron="0 9 * * 1",
    )
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(next_step=own),
        events=[],
    )

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    kept = await _kept(task)
    assert kept.status == S.DONE
    assert kept.next_step == own
    assert "- next_step:" not in small_model.await_args.args[1][1]["content"]


async def test_a_turn_a_schedule_fired_gets_no_step(user_id, small_model):
    small_model.return_value = words_reply(result="Emailed the venues", **STEP_WORDS)
    chat_id, task = await _closing_turn(user_id)

    await keep_tasks_after_turn(_turn(user_id, chat_id, scheduled=True))

    kept = await _kept(task)
    assert kept.status == S.DONE
    assert kept.next_step is None


async def test_with_the_small_model_off_no_step_is_written(user_id):
    chat_id, task = await _closing_turn(user_id)

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    kept = await _kept(task)
    assert kept.status == S.DONE
    assert kept.next_step is None


async def test_a_step_the_expert_offers_while_the_keeper_writes_is_kept(
    user_id, small_model
):
    """The Expert's own step lands between the keeper's read and its write:
    the keeper's write loses, and its second try writes level 1 alone, so
    the Expert's step is never replaced by the keeper's."""
    chat_id, task = await _closing_turn(user_id)
    own = ExpertTaskNextStep(
        ask="Want me to do this every week?",
        button="Yes, every Monday at 9:00 AM",
        title="Venue emails",
        prompt="Email the venues",
        cron="0 9 * * 1",
    )

    async def reply(*_args, **_kwargs):
        fresh = await _kept(task)
        await expert_tasks.update_expert_task(
            task.id,
            user_id,
            expected_version=fresh.version,
            changes=ExpertTaskChanges(next_step=own),
            events=[],
        )
        return words_reply(result="Emailed the venues", **STEP_WORDS)

    small_model.side_effect = reply

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    kept = await _kept(task)
    assert small_model.await_count == 1
    assert kept.status == S.DONE
    assert kept.next_step == own


# A repeat the Expert offered as the last words of its finishing reply.
REPEAT = "Want me to email them every Friday at 8:00?"
FINISHED_WITH_A_REPEAT = f"All three are emailed.\n\n{REPEAT}"


async def test_a_repeat_offered_in_the_finishing_reply_is_the_task_s_next_step(
    user_id,
):
    """A model that writes the offer as text still gets the row every other
    next step uses: the server's button for the cron, and the question as
    it asked it. Level 3 is off, as on the journeys' stack."""
    chat_id, task = await _closing_turn(user_id, FINISHED_WITH_A_REPEAT)

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    kept = await _kept(task)
    assert kept.status == S.DONE
    assert kept.next_step is not None
    assert (
        kept.next_step.ask,
        kept.next_step.button,
        kept.next_step.cron,
        kept.next_step.state,
    ) == (REPEAT, "Yes, every Friday at 8:00 AM", "0 8 * * 5", "offered")
    events = await expert_tasks.list_task_events(task.id, user_id)
    [offered] = [event for event in events if event.kind == "next_step_offered"]
    assert (offered.data.get("repeats"), offered.data.get("by")) == (True, "keeper")


async def test_a_repeat_in_the_reply_is_the_step_and_level_3_is_not_asked_for_one(
    user_id, small_model
):
    small_model.return_value = words_reply(result="Emailed the venues", **STEP_WORDS)
    chat_id, task = await _closing_turn(user_id, FINISHED_WITH_A_REPEAT)

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    kept = await _kept(task)
    assert kept.status == S.DONE
    assert kept.next_step is not None and kept.next_step.cron == "0 8 * * 5"
    assert "- next_step:" not in small_model.await_args.args[1][1]["content"]


async def test_a_task_titled_with_the_person_s_short_form_still_gets_the_repeat(
    user_id,
):
    """The step's title is the task's own, in the person's words: a short
    form they wrote is theirs to read, so the row is not lost over it."""
    chat_id, task = await _closing_turn(
        user_id, FINISHED_WITH_A_REPEAT, title="Weekly KPI report"
    )

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    kept = await _kept(task)
    assert kept.next_step is not None
    assert (kept.next_step.title, kept.next_step.cron) == (
        "Weekly KPI report",
        "0 8 * * 5",
    )


@pytest.mark.parametrize(
    "title", ["Getting started", "New task"], ids=["opening question", "untitled"]
)
async def test_a_task_still_on_a_placeholder_title_gets_no_repeat(user_id, title):
    """A routine and a scheduled task named "Getting started" say nothing of
    the work, and stopping one later reads as an opening question closed
    quietly: no row, rather than one that names nothing."""
    chat_id, task = await _closing_turn(user_id, FINISHED_WITH_A_REPEAT, title=title)

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    kept = await _kept(task)
    assert kept.status == S.DONE
    assert kept.next_step is None
    events = await expert_tasks.list_task_events(task.id, user_id)
    assert not [event for event in events if event.kind == "next_step_offered"]


async def test_only_the_task_that_holds_the_chat_s_reply_takes_its_repeat(user_id):
    """Two tasks close in one turn: the older on the approval answered on
    its own card, the newer (the one the run's signals tie to) on its to-do
    list. The reply's repeat is the newer one's alone."""
    chat_id = await new_chat(user_id)
    older = await new_task(
        task_draft(
            user_id,
            chat_id,
            origin_ref="call-1",
            origin=ExpertTaskOrigin.WAITING,
            title="Send the invoice",
            steps=(),
        ),
        S.NEEDS_YOU,
    )
    assert await expert_tasks.link_task(
        older,
        user_id,
        ExpertTaskLinkDraft(
            kind="approval", ref_id="review-1", tool_call_id="call-1", state="waiting"
        ),
    )
    newer = await expert_tasks.create_expert_task(
        task_draft(
            user_id,
            chat_id,
            origin_ref="tracked:0",
            origin=ExpertTaskOrigin.TRACKED,
            title="Email the venues",
            steps=("Email them",),
        )
    )
    await save_rows(
        chat_id,
        [
            held_result(
                1,
                review_id="review-1",
                tool_call_id="call-1",
                outcome="approved",
                succeeded=True,
            ),
            *todo_call(2, "t", ("Email them", "completed")),
            assistant_row(4, FINISHED_WITH_A_REPEAT),
        ],
    )

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    old, new = await _task(older, user_id), await _kept(newer)
    assert (old.status, new.status) == (S.DONE, S.DONE)
    assert old.next_step is None
    assert new.next_step is not None and new.next_step.cron == "0 8 * * 5"


async def _task(task_id: str, user_id: str) -> ExpertTask:
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    return task


async def _title_owed_too_slow(*args: Any, **kwargs: Any) -> bool:
    await asyncio.sleep(3)
    return False


async def _title_owed_fails(*args: Any, **kwargs: Any) -> bool:
    raise RuntimeError("level 3 broke")


@pytest.mark.parametrize(
    "title_owed",
    [_title_owed_too_slow, _title_owed_fails],
    ids=["level 3 runs out of time", "level 3 fails"],
)
async def test_a_repeat_in_the_reply_stays_when_level_3_gives_nothing(
    user_id, small_model, mocker, title_owed
):
    """Reading the reply needs no model call, so level 3 running past the
    keeper's deadline, or failing, never costs the repeat's row."""
    small_model.return_value = words_reply(result="Emailed the venues", **STEP_WORDS)
    mocker.patch.object(keeper.config, "task_keeper_timeout_s", 4.0)
    mocker.patch.object(keeper.config, "task_keeper_level1_reserve_s", 2.0)
    mocker.patch.object(levels, "title_owed", title_owed)
    chat_id, task = await _closing_turn(user_id, FINISHED_WITH_A_REPEAT)

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    kept = await _kept(task)
    assert kept.status == S.DONE
    assert kept.next_step is not None
    assert (kept.next_step.ask, kept.next_step.cron) == (REPEAT, "0 8 * * 5")
    small_model.assert_not_awaited()
    events = await expert_tasks.list_task_events(task.id, user_id)
    [offered] = [event for event in events if event.kind == "next_step_offered"]
    assert (offered.data.get("repeats"), offered.data.get("by")) == (True, "keeper")


async def test_a_one_time_question_in_the_reply_is_not_read_as_a_step(user_id):
    """A one-time step stays level 3's to write."""
    chat_id, task = await _closing_turn(
        user_id, "All three are emailed.\n\nWant me to draft the replies?"
    )

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    kept = await _kept(task)
    assert kept.status == S.DONE
    assert kept.next_step is None


async def test_a_turn_a_schedule_fired_reads_no_repeat_from_its_reply(user_id):
    """As ``offer_next_step`` refuses a turn nobody watches: its words come
    from pages nobody saw it read."""
    chat_id, task = await _closing_turn(user_id, FINISHED_WITH_A_REPEAT)

    await keep_tasks_after_turn(_turn(user_id, chat_id, scheduled=True))

    kept = await _kept(task)
    assert kept.status == S.DONE
    assert kept.next_step is None


async def test_the_expert_s_own_step_stays_over_a_repeat_in_its_reply(user_id):
    chat_id, task = await _closing_turn(user_id, FINISHED_WITH_A_REPEAT)
    own = ExpertTaskNextStep(
        ask="Want me to do this every week?",
        button="Yes, every Monday at 9:00 AM",
        title="Venue emails",
        prompt="Email the venues",
        cron="0 9 * * 1",
    )
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(next_step=own),
        events=[],
    )

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    kept = await _kept(task)
    assert kept.status == S.DONE
    assert kept.next_step == own
