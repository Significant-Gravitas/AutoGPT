"""Task events from the event log against the real Postgres: each fires once,
after its write is in, and never for a write that did not happen."""

import asyncio
from collections.abc import AsyncIterator
from datetime import timedelta
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from prisma.actions import ExpertTaskEventActions
from prisma.enums import ExpertTaskStatus
from prisma.models import ExpertTask as ExpertTaskRow

from backend.api.features.tasks import actions
from backend.data import expert_task_analytics, expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    task_draft,
    task_user,
)
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskStep,
)
from backend.util.task_analytics_fixtures import (
    capture_events,
    sent,
    switch_tasks,
    task_events,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch) -> Mock:
    switch_tasks(monkeypatch, on=True)
    return capture_events(monkeypatch)


async def _task(user_id: str, **fields: object) -> ExpertTask:
    chat = await new_chat(user_id)
    return await expert_tasks.create_expert_task(task_draft(user_id, chat, **fields))


async def _write(
    task: ExpertTask, *events: ExpertTaskEventDraft, **changes: object
) -> ExpertTask | None:
    return await expert_tasks.update_expert_task(
        task.id,
        task.user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges.model_validate(changes),
        events=list(events),
    )


def _entered(old: ExpertTaskStatus, new: ExpertTaskStatus, reason: str):
    return ExpertTaskEventDraft(
        kind="status_changed",
        data={"from": old.value, "to": new.value, "reason": reason},
    )


async def test_a_new_task_sends_created_once(user_id, capture):
    chat = await new_chat(user_id)
    draft = task_draft(user_id, chat, origin_ref="call-created")

    task = await expert_tasks.create_expert_task(draft)
    again = await expert_tasks.create_expert_task(draft)

    assert again.id == task.id
    [created] = sent(capture, "expert_task_created")
    assert task_events(capture) == ["expert_task_created"]
    assert created["task_id"] == task.id
    assert created["origin"] == "todo_list"
    assert created["owner"] == "otto"
    assert created["tasks_group"] == "flag"
    assert created["chat_session_id"] == chat


async def test_an_experts_task_names_its_owner(user_id, capture):
    expert_id = await new_expert(user_id)
    chat = await new_chat(user_id, expert_id)

    await expert_tasks.create_expert_task(
        task_draft(user_id, chat, expert_id=expert_id)
    )

    [created] = sent(capture, "expert_task_created")
    assert created["expert_id"] == expert_id
    assert created["owner"] == "expert"


async def test_waiting_started_and_a_new_ask_while_waiting(user_id, capture):
    task = await _task(user_id)
    capture.reset_mock()
    asked = ExpertTaskEventDraft(kind="needs_you", data={"ask": "question"})

    waiting = await _write(
        task,
        _entered(ExpertTaskStatus.WORKING, ExpertTaskStatus.NEEDS_YOU, "question"),
        asked,
        status=ExpertTaskStatus.NEEDS_YOU,
    )
    assert waiting is not None
    await _write(
        waiting,
        ExpertTaskEventDraft(
            kind="needs_you", data={"ask": "sign_in", "new_ask": True}
        ),
    )

    first, second = sent(capture, "expert_task_waiting_started")
    assert (first["waiting_for"], first["new_ask"]) == ("question", False)
    assert (second["waiting_for"], second["new_ask"]) == ("sign_in", True)
    assert first["$insert_id"] != second["$insert_id"]
    assert task_events(capture) == ["expert_task_waiting_started"] * 2


async def test_the_same_wait_in_new_words_is_no_new_ask(user_id, capture):
    """One of two approvals answered: level 1 logs the new words for the
    email, but nothing new was asked, so no wait starts."""
    task = await _task(user_id)
    waiting = await _write(task, status=ExpertTaskStatus.NEEDS_YOU)
    assert waiting is not None
    capture.reset_mock()

    fewer = {"ask": "approval", "new_ask": False}
    await _write(waiting, ExpertTaskEventDraft(kind="needs_you", data=fewer))

    assert task_events(capture) == []


async def test_a_question_answered_in_the_chat(user_id, capture):
    task = await _task(user_id)
    capture.reset_mock()

    await _write(task, ExpertTaskEventDraft(kind="answered", data={"kind": "question"}))

    [answered] = sent(capture, "expert_task_answered")
    assert answered["answer_kind"] == "question"
    assert answered["surface"] == "chat"
    assert answered["decision"] == "replied"


async def test_an_approval_answer_from_the_chat_rows_is_not_sent_here(user_id, capture):
    """The review service sends it, knowing where it was given."""
    task = await _task(user_id)
    capture.reset_mock()

    await _write(
        task,
        ExpertTaskEventDraft(
            kind="answered", data={"outcome": "approved", "tool": "send_email"}
        ),
    )

    assert task_events(capture) == []


async def test_finished_with_its_time_steps_and_deciding_level(user_id, capture):
    task = await _task(user_id)
    capture.reset_mock()
    finished_at = task.created_at + timedelta(minutes=42)

    await _write(
        task,
        _entered(ExpertTaskStatus.WORKING, ExpertTaskStatus.DONE, "jev_finished"),
        ExpertTaskEventDraft(kind="finished"),
        ExpertTaskEventDraft(
            kind="keeper_decision",
            level=2,
            data={"status": "DONE", "reason": "jev_finished"},
        ),
        status=ExpertTaskStatus.DONE,
        finished_at=finished_at,
        steps=[ExpertTaskStep(name="Find flights", state="done")] * 2,
    )

    [finished] = sent(capture, "expert_task_finished")
    assert finished["seconds_from_start"] == 42 * 60
    assert (finished["steps_total"], finished["steps_done"]) == (2, 2)
    assert finished["decided_by_level"] == 2
    assert finished["reason"] == "jev_finished"
    assert finished["status"] == "done"
    assert task_events(capture) == ["expert_task_finished"]


async def test_stuck(user_id, capture):
    task = await _task(user_id)
    capture.reset_mock()

    await _write(
        task,
        _entered(ExpertTaskStatus.WORKING, ExpertTaskStatus.STUCK, "action_failed"),
        ExpertTaskEventDraft(kind="stuck"),
        status=ExpertTaskStatus.STUCK,
    )

    [stuck] = sent(capture, "expert_task_stuck")
    assert stuck["reason"] == "action_failed"


async def test_cancelled_by_an_experts_reset(user_id, capture):
    task = await _task(user_id)
    capture.reset_mock()

    assert (
        await expert_tasks.cancel_chat_tasks(user_id, [task.session_id], "expert_reset")
        == 1
    )
    assert (
        await expert_tasks.cancel_chat_tasks(user_id, [task.session_id], "expert_reset")
        == 0
    )

    [cancelled] = sent(capture, "expert_task_cancelled")
    assert cancelled["reason"] == "expert_reset"
    assert cancelled["from_status"] == "working"


async def test_cancelled_by_stop_tracking(user_id, capture):
    task = await _task(user_id)
    capture.reset_mock()

    await actions.stop_tracking(user_id, task.id)
    await actions.stop_tracking(user_id, task.id)

    [cancelled] = sent(capture, "expert_task_cancelled")
    assert cancelled["reason"] == "untracked"


async def test_cancelled_when_its_chat_was_archived(user_id, capture):
    """Level 1 names the reason in the status change, not the entry."""
    task = await _task(user_id)
    capture.reset_mock()

    await _write(
        task,
        _entered(ExpertTaskStatus.WORKING, ExpertTaskStatus.CANCELLED, "archived"),
        ExpertTaskEventDraft(kind="cancelled"),
        status=ExpertTaskStatus.CANCELLED,
    )

    [cancelled] = sent(capture, "expert_task_cancelled")
    assert (cancelled["reason"], cancelled["from_status"]) == ("archived", "working")


async def test_next_step_offered_then_accepted(user_id, capture):
    task = await _task(user_id)
    capture.reset_mock()

    offered = await _write(
        task, ExpertTaskEventDraft(kind="next_step_offered", data={"repeats": True})
    )
    assert offered is not None
    await _write(
        offered,
        ExpertTaskEventDraft(
            kind="next_step_accepted", data={"repeats": True, "surface": "home"}
        ),
    )

    [offer] = sent(capture, "expert_task_next_step_offered")
    [accept] = sent(capture, "expert_task_next_step_accepted")
    assert offer["is_recurring"] is True
    assert (accept["is_recurring"], accept["surface"]) == (True, "home")


async def test_a_write_that_lost_the_version_check_sends_nothing(user_id, capture):
    task = await _task(user_id)
    assert await _write(task, ExpertTaskEventDraft(kind="hint")) is not None
    capture.reset_mock()

    lost = await _write(
        task,
        _entered(ExpertTaskStatus.WORKING, ExpertTaskStatus.STUCK, "failed"),
        ExpertTaskEventDraft(kind="stuck"),
        status=ExpertTaskStatus.STUCK,
    )

    assert lost is None
    assert task_events(capture) == []


async def test_a_rolled_back_write_sends_nothing_and_its_redo_sends_once(
    user_id, capture, monkeypatch
):
    """The events go out only after the write commits: a write whose event
    insert fails is rolled back and sends nothing; the redo sends its own."""
    task = await _task(user_id)
    capture.reset_mock()
    insert = ExpertTaskEventActions.create_many
    failures = iter([RuntimeError("insert failed")])

    async def fails_once(self, *args, **kwargs):
        if (failure := next(failures, None)) is not None:
            raise failure
        return await insert(self, *args, **kwargs)

    monkeypatch.setattr(ExpertTaskEventActions, "create_many", fails_once)
    stuck = (
        _entered(ExpertTaskStatus.WORKING, ExpertTaskStatus.STUCK, "failed"),
        ExpertTaskEventDraft(kind="stuck"),
    )

    with pytest.raises(RuntimeError):
        await _write(task, *stuck, status=ExpertTaskStatus.STUCK)
    assert task_events(capture) == []
    stored = await ExpertTaskRow.prisma().find_unique(where={"id": task.id})
    assert stored is not None and stored.version == task.version

    assert await _write(task, *stuck, status=ExpertTaskStatus.STUCK) is not None
    assert task_events(capture) == ["expert_task_stuck"]


async def test_a_write_another_user_names_sends_nothing(user_id, capture):
    task = await _task(user_id)
    capture.reset_mock()

    assert (
        await expert_tasks.update_expert_task(
            task.id,
            "someone-else",
            expected_version=task.version,
            changes=ExpertTaskChanges(status=ExpertTaskStatus.STUCK),
            events=[ExpertTaskEventDraft(kind="stuck")],
        )
        is None
    )
    assert task_events(capture) == []


@pytest.mark.parametrize(
    "kind",
    ["status_changed", "step_changed", "keeper_decision", "hint", "skipped", "seen"],
)
async def test_other_entries_send_nothing(user_id, capture, kind):
    task = await _task(user_id)
    capture.reset_mock()

    await _write(task, ExpertTaskEventDraft(kind=kind))

    assert task_events(capture) == []


async def test_with_tasks_off_nothing_is_sent(user_id, monkeypatch):
    switch_tasks(monkeypatch, on=False)
    capture = capture_events(monkeypatch)

    task = await _task(user_id, origin_ref="call-off")
    await actions.stop_tracking(user_id, task.id)

    assert task_events(capture) == []
    stored = await ExpertTaskRow.prisma().find_unique(where={"id": task.id})
    assert stored is not None and stored.status == ExpertTaskStatus.CANCELLED


async def test_with_no_posthog_key_the_group_is_never_read(user_id, monkeypatch):
    group = AsyncMock(return_value="flag")
    monkeypatch.setattr(expert_task_analytics, "tasks_group", group)

    await _task(user_id, origin_ref="call-no-key")

    group.assert_not_awaited()


async def test_a_failing_send_never_fails_the_write(user_id, capture):
    capture.side_effect = RuntimeError("posthog down")

    task = await _task(user_id, origin_ref="call-broken")

    assert task.status == ExpertTaskStatus.WORKING


async def test_a_slow_group_read_gives_up_and_the_write_stands(
    user_id, capture, monkeypatch
):
    monkeypatch.setattr(expert_task_analytics, "_GROUP_READ_TIMEOUT_S", 0.01)

    async def never_answers(_user_id: str) -> str:
        await asyncio.Event().wait()
        return "flag"

    monkeypatch.setattr(expert_task_analytics, "tasks_group", never_answers)

    # hang-cap: generous; without the read's own limit this never returns.
    async with asyncio.timeout(10):
        task = await _task(user_id, origin_ref="call-slow")

    assert task.status == ExpertTaskStatus.WORKING
    assert task_events(capture) == []
