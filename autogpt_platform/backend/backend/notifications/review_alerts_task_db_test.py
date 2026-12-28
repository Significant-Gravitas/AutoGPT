"""With tasks on, a chat approval that belongs to an open task is told about by
Otto's task email, so the chat's awaiting-review alert leaves it out. With
tasks off the alert is what it always was. Against the real Postgres, with the
approval links written here as the keeper will write them."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma.enums import AlertCause, AlertConditionStatus, ExpertTaskStatus
from prisma.models import (
    AlertCondition,
    ChatMessage,
    ChatSession,
    Expert,
    PendingHumanReview,
)

from backend.data import alerts as alerts_data
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_draft, task_user
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskLinkDraft
from backend.data.tenancy import tenancy_for_new_row
from backend.notifications import alerts, review_alerts, task_review_alerts
from backend.notifications.alert_causes import AuthExpiredCause
from backend.notifications.alerts import BuiltAlert
from backend.notifications.review_alert_hold import KEEPER_LINK_HOLD
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


async def _waiting_review(user_id: str, chat: str, call_id: str) -> str:
    review_id = f"copilot-node-gate-send_email-{uuid4().hex[:16]}"
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    await PendingHumanReview.prisma().create(
        data={
            "organizationId": organization_id,
            "teamId": team_id,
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


def _engine_db() -> SimpleNamespace:
    """The DatabaseManager calls the alert engine makes, against this database."""
    return SimpleNamespace(
        get_pending_alert_conditions=alerts_data.get_pending_alert_conditions,
        count_alerts_sent_since=alerts_data.count_alerts_sent_since,
        mark_alert_conditions_deferred=alerts_data.mark_alert_conditions_deferred,
        sync_chat_review_alert=review_alerts.sync_chat_review_alert,
    )


async def _flush(user_id: str, *, tasks_on: bool = True) -> BuiltAlert | None:
    """The alert engine's minute pass for the account."""
    switch = AsyncMock(return_value=tasks_on)
    with patch.object(alerts, "_db", _engine_db), patch.object(
        task_review_alerts, "get_database_manager_async_client", _engine_db
    ), patch.object(task_review_alerts, "tasks_enabled", switch), patch.object(
        review_alerts, "tasks_enabled", switch
    ):
        return await alerts.build_alert_email(user_id, alerts_enabled=True)


async def _raised_minutes_ago(user_id: str, chat: str, minutes: int) -> None:
    await AlertCondition.prisma().update(
        where={
            "userId_causeKey": {
                "userId": user_id,
                "causeKey": f"awaiting_review:chat:{chat}",
            }
        },
        data={"createdAt": datetime.now(UTC) - timedelta(minutes=minutes)},
    )


async def _parked_minutes_ago(review_id: str, minutes: int) -> None:
    await PendingHumanReview.prisma().update(
        where={"nodeExecId": review_id},
        data={"createdAt": datetime.now(UTC) - timedelta(minutes=minutes)},
    )


async def _link(user_id: str, chat: str, review_id: str, call_id: str) -> None:
    [task] = await expert_tasks.list_chat_tasks(chat, user_id, open_only=True)
    assert await expert_tasks.link_task(
        task.id,
        user_id,
        ExpertTaskLinkDraft(
            kind="approval", ref_id=review_id, tool_call_id=call_id, state="waiting"
        ),
    )


async def test_a_card_parked_after_its_chats_alert_was_resolved_waits_for_the_keeper(
    user_id,
):
    """The alert row resolved unsent comes back with its old creation time,
    so it is past the debounce at once. Its new card is not told by the alert
    until the keeper, at its turn's end, gives it to the task, which tells it."""
    chat = await new_chat(user_id)
    first = await _waiting_review(user_id, chat, "call-1")
    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
    await _raised_minutes_ago(user_id, chat, 20)
    await _parked_minutes_ago(first, 20)
    await _task_holding(user_id, chat, first, "call-1", ExpertTaskStatus.NEEDS_YOU)
    assert await _flush(user_id) is None
    resolved = await _alert(user_id, chat)
    assert resolved is not None and resolved.status == AlertConditionStatus.RESOLVED

    second = await _waiting_review(user_id, chat, "call-2")
    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)

    assert await _flush(user_id) is None
    waiting = await _alert(user_id, chat)
    assert waiting is not None and waiting.status == AlertConditionStatus.PENDING
    assert waiting.sentAt is None

    await _link(user_id, chat, second, "call-2")
    assert await _flush(user_id) is None
    after = await _alert(user_id, chat)
    assert after is not None and after.status == AlertConditionStatus.RESOLVED
    assert after.sentAt is None


async def test_a_card_whose_turn_runs_past_the_debounce_waits_for_the_keeper(
    user_id,
):
    chat = await new_chat(user_id)
    review = await _waiting_review(user_id, chat, "call-1")
    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
    await _raised_minutes_ago(user_id, chat, 15)
    await _parked_minutes_ago(review, 15)

    assert await _flush(user_id) is None
    waiting = await _alert(user_id, chat)
    assert waiting is not None and waiting.status == AlertConditionStatus.PENDING


async def test_a_card_no_task_takes_within_the_hold_is_told_by_the_alert(user_id):
    chat = await new_chat(user_id)
    review = await _waiting_review(user_id, chat, "call-1")
    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
    minutes = int(KEEPER_LINK_HOLD.total_seconds() // 60) + 1
    await _raised_minutes_ago(user_id, chat, minutes)
    await _parked_minutes_ago(review, minutes)

    built = await _flush(user_id)

    assert built is not None and len(built.condition_ids) == 1


async def test_a_card_that_names_no_parked_call_is_not_held(user_id):
    """Only a card the gate parked (for a call, or an MCP tool's for none)
    can join a task; any other waiting approval is the alert's to tell,
    after the usual debounce."""
    chat = await new_chat(user_id)
    await _waiting_review(user_id, chat, "")
    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
    await _raised_minutes_ago(user_id, chat, 11)

    assert await _flush(user_id) is not None


async def test_with_tasks_off_a_new_card_is_told_after_the_debounce_as_before(
    user_id,
):
    chat = await new_chat(user_id)
    await _waiting_review(user_id, chat, "call-1")
    with _tasks(on=False):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
    await _raised_minutes_ago(user_id, chat, 11)

    assert await _flush(user_id, tasks_on=False) is not None


async def _chat_starting_no_task(user_id: str, kind: str) -> str:
    """A chat whose keeper gives no card to a task: a subtask thread, which
    works for the chat that started it (that chat keeps the task), or an
    archived chat."""
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    if kind == "archived":
        row = await ChatSession.prisma().create(
            data={
                "organizationId": organization_id,
                "teamId": team_id,
                "userId": user_id,
                "archivedAt": datetime.now(UTC),
            }
        )
    else:
        row = await ChatSession.prisma().create(
            data={
                "organizationId": organization_id,
                "teamId": team_id,
                "userId": user_id,
                "metadata": SafeJson(
                    {"delegated_by_session_id": await new_chat(user_id)}
                ),
            }
        )
    return row.id


async def _card_waiting(user_id: str, chat: str, call_id: str, minutes: int) -> None:
    review = await _waiting_review(user_id, chat, call_id)
    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
    await _raised_minutes_ago(user_id, chat, minutes)
    await _parked_minutes_ago(review, minutes)


@pytest.mark.parametrize("kind", ["subtask thread", "archived"])
async def test_a_card_no_keeper_gives_a_task_is_told_after_the_debounce(user_id, kind):
    """Nothing would ever give the card to a task, so holding it would only
    delay the alert: it is told after the debounce, as with tasks off."""
    chat = await _chat_starting_no_task(user_id, kind)
    await _card_waiting(user_id, chat, "call-1", minutes=11)

    built = await _flush(user_id)

    assert built is not None and len(built.condition_ids) == 1


async def test_a_card_in_a_subtask_thread_with_its_own_task_waits_for_the_keeper(
    user_id,
):
    """A thread tracked as a task gives its cards to that task."""
    chat = await _chat_starting_no_task(user_id, "subtask thread")
    await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref="tracked:1")
    )
    await _card_waiting(user_id, chat, "call-1", minutes=11)

    assert await _flush(user_id) is None


async def test_a_card_in_a_teammates_thread_waits_for_the_keeper(user_id):
    """Work another chat gave a teammate is the teammate's own task, so a
    card in its thread waits for the keeper to give it to that task, as in
    any Expert chat, and Otto's task email tells it."""
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    expert = await Expert.prisma().create(
        data={
            "organizationId": organization_id,
            "teamId": team_id,
            "ownerUserId": user_id,
            "name": "Scout",
            "role": "Research",
            "identity": "Finds things out.",
        }
    )
    row = await ChatSession.prisma().create(
        data={
            "organizationId": organization_id,
            "teamId": team_id,
            "userId": user_id,
            "expertId": expert.id,
            "metadata": SafeJson(
                {
                    "delegated_by_session_id": await new_chat(user_id),
                    "delegated_by_expert_id": None,
                }
            ),
        }
    )
    await _card_waiting(user_id, row.id, "call-1", minutes=11)

    assert await _flush(user_id) is None
    waiting = await _alert(user_id, row.id)
    assert waiting is not None and waiting.status == AlertConditionStatus.PENDING
    assert waiting.sentAt is None


@pytest.mark.parametrize("read_up_to, told", [(4, True), (3, False)])
async def test_a_card_the_keeper_read_past_without_a_task_is_told(
    user_id, read_up_to, told
):
    """No later keeper run reads a row it has read past, so a card left
    without a task there is the alert's to tell; one it has not read yet
    waits for it."""
    chat = await new_chat(user_id)
    await ChatMessage.prisma().create(
        data={
            "sessionId": chat,
            "role": "tool",
            "toolCallId": "call-1",
            "content": "{}",
            "sequence": 4,
        }
    )
    await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref="call-0", last_sequence=read_up_to)
    )
    await _card_waiting(user_id, chat, "call-1", minutes=11)

    assert (await _flush(user_id) is not None) is told


@pytest.mark.parametrize("read_up_to, told", [(4, True), (3, False)])
async def test_a_card_a_task_holds_without_asking_for_it_is_told_by_the_alert(
    user_id, read_up_to, told
):
    """A task that holds a card but does not need the person (its keeper's
    write was lost, or a scheduler read failed) is not one Otto's task email
    tells. Until the keeper has read past the card's row it may still write
    the task, so the alert waits; after that the alert tells the card."""
    chat = await new_chat(user_id)
    await ChatMessage.prisma().create(
        data={
            "sessionId": chat,
            "role": "tool",
            "toolCallId": "call-1",
            "content": "{}",
            "sequence": 4,
        }
    )
    review = await _waiting_review(user_id, chat, "call-1")
    await _task_holding(user_id, chat, review, "call-1", ExpertTaskStatus.WORKING)
    [task] = await expert_tasks.list_chat_tasks(chat, user_id)
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(last_sequence=read_up_to),
        events=[],
    )
    with _tasks(on=True):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
    await _raised_minutes_ago(user_id, chat, 11)
    await _parked_minutes_ago(review, 11)

    assert (await _flush(user_id) is not None) is told


async def _condition_raised(user_id: str, n: int) -> str:
    """A condition of another cause, raised now."""
    row = await alerts_data.raise_alert_condition(
        user_id=user_id,
        cause=AlertCause.AUTH_EXPIRED,
        cause_key=f"auth_expired:account-{n}",
        data=AuthExpiredCause(
            cta_path="/integrations/gmail/reconnect",
            agent=f"Workflow {n}",
            provider="Gmail",
            expired_at_label="9:14",
            runs_skipped=1,
            next_try_label="16:00",
        ).model_dump(mode="json"),
    )
    return row.id


async def test_conditions_raised_while_a_chat_alert_is_held_go_out_together(
    user_id,
):
    """The held alert keeps the account due on every pass, but conditions
    raised meanwhile wait out their own debounce and go out in one email,
    rather than one email each until the daily limit."""
    chat = await new_chat(user_id)
    await _card_waiting(user_id, chat, "call-1", minutes=12)
    raised = [await _condition_raised(user_id, n) for n in range(3)]

    for _ in raised:
        assert await _flush(user_id) is None

    await AlertCondition.prisma().update_many(
        where={"id": {"in": raised}},
        data={"createdAt": datetime.now(UTC) - timedelta(minutes=11)},
    )
    built = await _flush(user_id)
    assert built is not None and sorted(built.condition_ids) == sorted(raised)
