"""Keeping a chat's awaiting-review alert out of the way of Otto's task email.

The alert is raised when a card is parked, before the task keeper links the
card's approval to its task at the end of the turn, so the raise itself cannot
know the task will tell the person. Right before an alert email goes out, for
an account with tasks on, each chat's alert is re-derived: an approval an open
task holds has dropped out of it by then, and an alert left with none is
resolved rather than sent. With tasks off nothing here reads anything beyond
the switch, and only when a chat alert is pending.
"""

from prisma.enums import AlertCause

from backend.copilot.tasks.gating import tasks_enabled
from backend.data.alerts import AlertConditionDTO
from backend.util.clients import get_database_manager_async_client

CHAT_REVIEW_KEY_PREFIX = "awaiting_review:chat:"


async def without_task_held_reviews(
    user_id: str, pending: list[AlertConditionDTO]
) -> list[AlertConditionDTO]:
    """*pending*, re-read after re-deriving its chat review alerts when tasks
    are on for the account; as given otherwise."""
    chats = [chat for row in pending if (chat := _review_chat(row)) is not None]
    if not chats or not await tasks_enabled(user_id):
        return pending
    db = get_database_manager_async_client()
    for chat in chats:
        await db.sync_chat_review_alert(user_id, chat)
    return await db.get_pending_alert_conditions(user_id)


def _review_chat(row: AlertConditionDTO) -> str | None:
    if row.cause != AlertCause.AWAITING_REVIEW:
        return None
    if not row.cause_key.startswith(CHAT_REVIEW_KEY_PREFIX):
        return None
    return row.cause_key.removeprefix(CHAT_REVIEW_KEY_PREFIX) or None
