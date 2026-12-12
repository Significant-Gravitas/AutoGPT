"""Once the keeper gives a turn's approval cards to the chat's task, the
chat's awaiting-review alert, raised when the cards were parked, is brought in
line at once rather than at the alert engine's next pass: resolved when an
open task holds every card. A later run that parks nothing settles it too
while a card waits, since the run may have moved the card's task to need
the person. Against the real Postgres. A run with no card parked or waiting
leaves the alert alone, and a failure there never fails the run."""

import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from prisma.enums import AlertConditionStatus, ExpertTaskStatus
from prisma.models import AlertCondition, ExpertTask, PendingHumanReview

from backend.copilot.tasks import approvals, keeper
from backend.copilot.tasks.approval_links_db_test import _park
from backend.copilot.tasks.chat_rows_fixtures import save_rows, todo_call, user_row
from backend.copilot.tasks.keeper import keep_tasks_after_turn
from backend.copilot.tasks.keeper_asks_fixtures import due_at
from backend.copilot.tasks.keeper_db_test import _turn
from backend.data import expert_tasks
from backend.data.expert_task_email_fixtures import LOOKBACK, QUIET
from backend.data.expert_task_fixtures import new_chat, new_task, task_draft, task_user
from backend.data.expert_task_models import ExpertTaskLinkDraft
from backend.notifications import review_alerts
from backend.notifications.review_alert_hold import KEEPER_LINK_HOLD
from backend.notifications.review_push_fixtures import pushes_settled, stub_phone

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    mocker.patch.object(review_alerts, "tasks_enabled", return_value=True)


@pytest.fixture
def alerts(mocker) -> MagicMock:
    """The review alerts as the keeper reaches them, stubbed."""
    stub = MagicMock()
    stub.sync_chat_review_alert = AsyncMock(return_value=False)
    mocker.patch.object(approvals, "review_alerts_db", return_value=stub)
    return stub


async def _alert_status(user_id: str, chat_id: str) -> AlertConditionStatus | None:
    row = await AlertCondition.prisma().find_unique(
        where={
            "userId_causeKey": {
                "userId": user_id,
                "causeKey": f"awaiting_review:chat:{chat_id}",
            }
        }
    )
    return row.status if row else None


async def _parked_chat(user_id: str) -> str:
    """A chat whose turn parked one card, with the alert the park raised."""
    chat_id = await new_chat(user_id)
    rows = await _park(user_id, chat_id, 1, "Invoice 1")
    await save_rows(chat_id, [user_row(0, "Send the invoice"), *rows])
    await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat_id)
    assert await _alert_status(user_id, chat_id) == AlertConditionStatus.PENDING
    return chat_id


async def test_the_alert_resolves_once_the_keeper_gives_the_card_to_a_task(user_id):
    chat_id = await _parked_chat(user_id)

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.status == ExpertTaskStatus.NEEDS_YOU
    assert await _alert_status(user_id, chat_id) == AlertConditionStatus.RESOLVED


async def test_a_run_with_no_card_parked_or_waiting_leaves_the_alert_alone(
    user_id, alerts
):
    chat_id = await new_chat(user_id)
    await save_rows(
        chat_id,
        [user_row(0, "Plan the trip"), *todo_call(1, "todo-1", ("Book", "doing"))],
    )

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    assert len(await expert_tasks.list_chat_tasks(chat_id, user_id)) == 1
    alerts.sync_chat_review_alert.assert_not_awaited()


async def test_a_failed_alert_sync_is_logged_and_the_task_is_kept(
    user_id, alerts, caplog
):
    chat_id = await _parked_chat(user_id)
    alerts.sync_chat_review_alert.side_effect = RuntimeError("database manager down")

    with caplog.at_level(logging.WARNING):
        await keep_tasks_after_turn(_turn(user_id, chat_id))

    alerts.sync_chat_review_alert.assert_awaited_once_with(user_id, chat_id)
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.status == ExpertTaskStatus.NEEDS_YOU
    links = await expert_tasks.list_task_links(task.id, user_id)
    assert [link.ref_id for link in links] == ["review-Invoice 1"]
    assert "review alert" in caplog.text
    assert await _alert_status(user_id, chat_id) == AlertConditionStatus.PENDING


def _keeper_write_fails_once(mocker) -> None:
    real = expert_tasks.update_expert_task
    calls = {"n": 0}

    async def fail_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("database manager restarting")
        return await real(*args, **kwargs)

    mocker.patch.object(expert_tasks, "update_expert_task", side_effect=fail_once)


async def test_a_card_whose_task_never_asked_for_it_is_left_to_the_alert(
    user_id, mocker
):
    """The keeper gives the card to a task, then its write fails: the task
    holds the card but never asks for it, so the task email cannot tell it.
    The chat's alert is held while a later run may still write the task,
    then told."""
    chat_id = await _parked_chat(user_id)
    _keeper_write_fails_once(mocker)

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.status, task.last_sequence) == (ExpertTaskStatus.WORKING, 0)
    assert await expert_tasks.list_task_links(task.id, user_id)
    assert await _alert_status(user_id, chat_id) == AlertConditionStatus.PENDING
    assert await review_alerts.sync_chat_review_alert(user_id, chat_id) is True

    await PendingHumanReview.prisma().update_many(
        where={"chatSessionId": chat_id},
        data={"createdAt": datetime.now(UTC) - 2 * KEEPER_LINK_HOLD},
    )
    assert await review_alerts.sync_chat_review_alert(user_id, chat_id) is False
    assert await _alert_status(user_id, chat_id) == AlertConditionStatus.PENDING


async def test_a_new_card_of_a_task_that_has_long_needed_the_person_is_told(
    user_id, mocker
):
    """The task has needed the person since before the email looks back when
    a scheduled turn parks a new card in its chat (a routine pinned to the
    chat, days later). The keeper gives the card to the task, then its write
    is lost: the task still needs the person, so the chat's alert leaves the
    card to Otto's task email, and the email tells it."""
    chat_id = await new_chat(user_id)
    task_id = await new_task(
        task_draft(user_id, chat_id, last_sequence=1), ExpertTaskStatus.NEEDS_YOU
    )
    await ExpertTask.prisma().update(
        where={"id": task_id},
        data={"updatedAt": datetime.now(UTC) - LOOKBACK - timedelta(days=1)},
    )
    await save_rows(chat_id, await _park(user_id, chat_id, 2, "Invoice 2"))
    await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat_id)
    _keeper_write_fails_once(mocker)

    await keep_tasks_after_turn(_turn(user_id, chat_id, scheduled=True))

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.status, task.last_sequence) == (ExpertTaskStatus.NEEDS_YOU, 1)
    assert await expert_tasks.list_task_links(task.id, user_id)
    assert await review_alerts.sync_chat_review_alert(user_id, chat_id) is False
    assert await _alert_status(user_id, chat_id) == AlertConditionStatus.RESOLVED
    assert await due_at(user_id, datetime.now(UTC) + QUIET + timedelta(minutes=1)) == [
        task_id
    ]


async def test_a_later_run_that_asks_for_a_told_card_settles_the_alert(user_id, mocker):
    """A task holds a card without asking for it, so the chat's alert told
    the card. A later run that parks nothing moves the task to need the
    person: the sent alert drops the card at once rather than keep counting
    it, so the next card parked counts from zero and rings the phone."""
    phone = stub_phone(mocker)
    chat_id = await new_chat(user_id)
    parked = await _park(user_id, chat_id, 1, "Invoice 1")
    await save_rows(chat_id, [user_row(0, "Send the invoice"), *parked])
    task_id = await new_task(task_draft(user_id, chat_id, last_sequence=2))
    assert await expert_tasks.link_task(
        task_id,
        user_id,
        ExpertTaskLinkDraft(
            kind="approval",
            ref_id="review-Invoice 1",
            tool_call_id="call-Invoice 1",
            state="waiting",
        ),
    )
    await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat_id)
    await AlertCondition.prisma().update_many(
        where={"userId": user_id}, data={"status": AlertConditionStatus.SENT}
    )
    await save_rows(chat_id, [user_row(3, "Any news?")])

    await keep_tasks_after_turn(_turn(user_id, chat_id, turn_id="turn-2"))

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.status == ExpertTaskStatus.NEEDS_YOU
    assert await _alert_status(user_id, chat_id) == AlertConditionStatus.RESOLVED
    await save_rows(chat_id, await _park(user_id, chat_id, 4, "Invoice 2"))
    await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat_id)
    await pushes_settled()
    assert phone.await_count == 2
