"""Keeping a chat's awaiting-review alert out of the way of Otto's task email.

The alert is raised when a card is parked, before the task keeper links the
card's approval to its task at the end of the turn, so the raise itself cannot
know the task will tell the person. Right before an alert email or a Briefing
goes out, for an account with tasks on, each chat's alert among the conditions
is re-derived (``review_alerts.sync_chat_review_alert``, which never raises an
alert anew): an approval an open task holds has dropped out of it by then, and
an alert left with none is resolved rather than told. The conditions are then
read again, without the chat alerts the keeper may still empty (a card parked
lately that no task has yet): those stay as they are, neither told nor
resolved, for a later pass. With tasks off nothing here reads anything beyond
the switch, and only when a chat alert is among the conditions.
"""

from collections.abc import Awaitable, Callable

from prisma.enums import AlertCause

from backend.copilot.tasks.gating import tasks_enabled
from backend.data.alerts import AlertConditionDTO
from backend.util.clients import get_database_manager_async_client

CHAT_REVIEW_KEY_PREFIX = "awaiting_review:chat:"

ReadConditions = Callable[[], Awaitable[list[AlertConditionDTO]]]


async def without_task_held_reviews(
    user_id: str, conditions: list[AlertConditionDTO], read_again: ReadConditions
) -> list[AlertConditionDTO]:
    """The *conditions* to tell the person now. With tasks on for the account,
    each chat review alert among them is re-derived first, the conditions are
    read again with *read_again*, and a chat alert the keeper may still empty
    is left out. With tasks off, *conditions* as they came."""
    chats = [chat for row in conditions if (chat := _review_chat(row)) is not None]
    if not chats or not await tasks_enabled(user_id):
        return conditions
    db = get_database_manager_async_client()
    held = {
        f"{CHAT_REVIEW_KEY_PREFIX}{chat}"
        for chat in chats
        if await db.sync_chat_review_alert(user_id, chat)
    }
    return [row for row in await read_again() if row.cause_key not in held]


def _review_chat(row: AlertConditionDTO) -> str | None:
    if row.cause != AlertCause.AWAITING_REVIEW:
        return None
    if not row.cause_key.startswith(CHAT_REVIEW_KEY_PREFIX):
        return None
    return row.cause_key.removeprefix(CHAT_REVIEW_KEY_PREFIX) or None
