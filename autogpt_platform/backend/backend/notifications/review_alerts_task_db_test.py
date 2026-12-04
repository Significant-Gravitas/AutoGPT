"""With tasks on, a chat approval that belongs to an open task is told about by
Otto's task email, so the chat's awaiting-review alert leaves it out. With
tasks off the alert is what it always was. Against the real Postgres, with the
approval links written here as the keeper will write them."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma.enums import AlertConditionStatus, ExpertTaskStatus
from prisma.models import AlertCondition, PendingHumanReview

from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_draft, task_user
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskLinkDraft
from backend.notifications import review_alerts
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


async def _waiting_review(user_id: str, chat: str, call_id: str) -> str:
    review_id = f"copilot-node-gate-send_email-{uuid4().hex[:16]}"
    await PendingHumanReview.prisma().create(
        data={
            "nodeExecId": review_id,
            "userId": user_id,
            "chatSessionId": chat,
            "payload": SafeJson({"tool": "send_email", "tool_call_id": call_id}),
        }
    )
    return review_id


async def _task_holding(
    user_id: str, chat: str, review_id: str, call_id: str, status: ExpertTaskStatus
) -> None:
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref=call_id)
    )
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(status=status),
        events=[],
    )
    assert await expert_tasks.link_task(
        task.id,
        user_id,
        ExpertTaskLinkDraft(
            kind="approval", ref_id=review_id, tool_call_id=call_id, state="waiting"
        ),
    )


async def _alert(user_id: str, chat: str) -> AlertCondition | None:
    return await AlertCondition.prisma().find_unique(
        where={
            "userId_causeKey": {
                "userId": user_id,
                "causeKey": f"awaiting_review:chat:{chat}",
            }
        }
    )


def _tasks(on: bool):
    return patch.object(review_alerts, "tasks_enabled", AsyncMock(return_value=on))


async def test_an_approval_held_by_an_open_task_raises_no_chat_alert(user_id):
    chat = await new_chat(user_id)
    review = await _waiting_review(user_id, chat, "call-1")
    await _task_holding(user_id, chat, review, "call-1", ExpertTaskStatus.NEEDS_YOU)

    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)

    assert await _alert(user_id, chat) is None


async def test_a_raised_alert_is_resolved_once_its_approval_joins_a_task(user_id):
    chat = await new_chat(user_id)
    review = await _waiting_review(user_id, chat, "call-1")
    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
        raised = await _alert(user_id, chat)
        assert raised is not None and raised.status == AlertConditionStatus.PENDING

        await _task_holding(user_id, chat, review, "call-1", ExpertTaskStatus.NEEDS_YOU)
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)

    resolved = await _alert(user_id, chat)
    assert resolved is not None and resolved.status == AlertConditionStatus.RESOLVED


async def test_the_alert_counts_only_the_approvals_no_open_task_holds(user_id):
    chat = await new_chat(user_id)
    held = await _waiting_review(user_id, chat, "call-1")
    await _task_holding(user_id, chat, held, "call-1", ExpertTaskStatus.NEEDS_YOU)
    await _waiting_review(user_id, chat, "call-2")
    closed = await _waiting_review(user_id, chat, "call-3")
    await _task_holding(user_id, chat, closed, "call-3", ExpertTaskStatus.CANCELLED)

    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)

    alert = await _alert(user_id, chat)
    assert alert is not None and alert.status == AlertConditionStatus.PENDING
    assert dict(alert.data)["count"] == 2


async def test_with_tasks_off_the_alert_is_unchanged_and_no_task_is_read(user_id):
    chat = await new_chat(user_id)
    review = await _waiting_review(user_id, chat, "call-1")
    await _task_holding(user_id, chat, review, "call-1", ExpertTaskStatus.NEEDS_YOU)
    reads = MagicMock()

    with _tasks(on=False), patch.object(review_alerts, "expert_tasks_db", reads):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)

    alert = await _alert(user_id, chat)
    assert alert is not None and alert.status == AlertConditionStatus.PENDING
    assert dict(alert.data)["count"] == 1
    reads.assert_not_called()


async def _sent_alert(user_id: str, chat: str, days_ago: int) -> None:
    """The chat's alert as the engine leaves it once emailed, *days_ago*."""
    await AlertCondition.prisma().update(
        where={
            "userId_causeKey": {
                "userId": user_id,
                "causeKey": f"awaiting_review:chat:{chat}",
            }
        },
        data={
            "status": AlertConditionStatus.SENT,
            "sentAt": datetime.now(UTC) - timedelta(days=days_ago),
        },
    )


async def test_the_keepers_sync_resolves_an_alert_whose_approvals_a_task_holds(
    user_id,
):
    chat = await new_chat(user_id)
    review = await _waiting_review(user_id, chat, "call-1")
    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
    await _sent_alert(user_id, chat, days_ago=2)

    await _task_holding(user_id, chat, review, "call-1", ExpertTaskStatus.NEEDS_YOU)
    with _tasks(on=True):
        await review_alerts.sync_chat_review_alert(user_id, chat)

    alert = await _alert(user_id, chat)
    assert alert is not None and alert.status == AlertConditionStatus.RESOLVED


async def test_the_keepers_sync_refreshes_the_count_without_raising_anew(user_id):
    """An alert emailed two days ago and still partly waiting is not raised
    again (that would email it again): only its count changes."""
    chat = await new_chat(user_id)
    held = await _waiting_review(user_id, chat, "call-1")
    await _waiting_review(user_id, chat, "call-2")
    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
    await _sent_alert(user_id, chat, days_ago=2)

    await _task_holding(user_id, chat, held, "call-1", ExpertTaskStatus.NEEDS_YOU)
    with _tasks(on=True):
        await review_alerts.sync_chat_review_alert(user_id, chat)

    alert = await _alert(user_id, chat)
    assert alert is not None and alert.status == AlertConditionStatus.SENT
    assert dict(alert.data)["count"] == 1


async def test_the_keepers_sync_raises_nothing_for_a_chat_with_no_alert(user_id):
    chat = await new_chat(user_id)
    await _waiting_review(user_id, chat, "call-1")

    with _tasks(on=True):
        await review_alerts.sync_chat_review_alert(user_id, chat)

    assert await _alert(user_id, chat) is None
