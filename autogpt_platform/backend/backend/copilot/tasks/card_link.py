"""Where a task lives in the app: its chat, opened at the task's card, in the
chat's own organization and team (``tenancy_urls.copilot_path``).

The chat card uses ``task_card_anchor(task_id)`` as its element id, so a link
ending in that fragment scrolls the chat to the card. A link in Otto's task
email also says it came from that email (``from``, ``email``, ``link``) and
names the task in the query, since the fragment is lost through sign-in: the
app records that the email was opened (``POST /api/tasks/email-opened``) and
drops them.
"""

from typing import Literal
from urllib.parse import quote, urlencode

from backend.util.tenancy_urls import copilot_path

TASK_CARD_ANCHOR_PREFIX = "task-"
TASK_EMAIL_SOURCE = "task_email"

# Which link of a task email: its one button, or a task's own line.
TaskEmailLink = Literal["button", "task"]


def task_card_anchor(task_id: str) -> str:
    """The element id of the task's card in its chat, and a link's fragment."""
    return f"{TASK_CARD_ANCHOR_PREFIX}{task_id}"


def task_card_path(
    session_id: str,
    task_id: str,
    organization_id: str | None,
    team_id: str | None,
    *,
    email_id: str | None = None,
    link: TaskEmailLink = "button",
) -> str:
    """The app path that opens the task's chat, in the chat's *organization_id*
    and *team_id*, at its card; with *email_id*, from that task email's
    *link*."""
    path = copilot_path(session_id, organization_id, team_id)
    if email_id:
        path += f"&{_from_email(email_id, link, task_id)}"
    return f"{path}#{quote(task_card_anchor(task_id), safe='')}"


def task_email_home_path(email_id: str) -> str:
    """The app path of Home, from the button of a task email about several tasks."""
    return f"/copilot?{_from_email(email_id, 'button')}"


def _from_email(email_id: str, link: TaskEmailLink, task_id: str | None = None) -> str:
    task = {"task": task_id} if task_id else {}
    return urlencode(
        {**task, "from": TASK_EMAIL_SOURCE, "email": email_id, "link": link}
    )
