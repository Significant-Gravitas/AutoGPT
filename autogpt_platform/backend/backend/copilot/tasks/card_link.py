"""Where a task lives in the app: its chat, opened at the task's card.

The chat card uses ``task_card_anchor(task_id)`` as its element id, so a link
ending in that fragment scrolls the chat to the card.
"""

from urllib.parse import quote

TASK_CARD_ANCHOR_PREFIX = "task-"


def task_card_anchor(task_id: str) -> str:
    """The element id of the task's card in its chat, and a link's fragment."""
    return f"{TASK_CARD_ANCHOR_PREFIX}{task_id}"


def task_card_path(session_id: str, task_id: str) -> str:
    """The app path that opens the task's chat at its card."""
    chat = quote(session_id, safe="")
    return f"/copilot?sessionId={chat}#{quote(task_card_anchor(task_id), safe='')}"
