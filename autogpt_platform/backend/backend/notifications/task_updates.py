"""Otto's task email: from the tasks due an email to the payload the template
renders.

The order is the one Home uses for the person's attention: tasks that need
them before results, and within each, the longest waiting first. The payload
lists at most a few tasks and counts the rest, so a busy day is still one short
email. What a task waits on comes from its record, but words that count
approval cards count only the cards that still wait, the words of another
ask name the cards waiting behind it too, and once an earlier email told the
task the cards no email told are named as new: the email names every item it
records, and never repeats an earlier one word for word when something is
new.
"""

from datetime import UTC, datetime
from uuid import uuid4

from prisma.enums import ExpertTaskStatus, NotificationType

from backend.copilot.tasks.card_link import (
    TaskEmailLink,
    task_card_path,
    task_email_home_path,
)
from backend.copilot.tasks.sign_ins import is_sign_in, sign_in_app
from backend.copilot.tasks.words import (
    approvals_line,
    fallback_result,
    lower_first,
    trim_words,
)
from backend.data.expert_task_emails import TaskEmailDue
from backend.data.expert_task_models import APPROVAL_ASK
from backend.data.notifications import (
    NotificationEventModel,
    TaskEmailKind,
    TaskEmailTold,
    TaskUpdateData,
    TaskUpdateItem,
)

TITLE_MAX_CHARS = 80
# The record's sign-in words read on from Home's "Waiting on"; the email says
# them after a colon ("What Max needs from you:"), so it names the thing, and
# the app when the record names it ("A connected GitHub account").
SIGN_IN_WAIT = "A connected account"
WAITING_ON_MAX_CHARS = 240
SUMMARY_MAX_CHARS = 280
FILES_NAMED = 3


def build_task_update(
    due: list[TaskEmailDue],
    *,
    base_url: str,
    max_tasks: int,
    email_id: str | None = None,
    queued_at: datetime | None = None,
) -> TaskUpdateData:
    """One email for every task in *due*, most urgent first. Its links carry
    the email's id (*email_id*, else a new one), so opening the app from it
    is known (``card_link``); *queued_at* (else now) dates its sent events."""
    email_id = email_id or str(uuid4())
    ordered = sorted(due, key=_urgency)
    listed, rest = ordered[:max_tasks], ordered[max_tasks:]
    waiting = sum(1 for task in rest if _needs_you(task))
    single = len(ordered) == 1
    base = base_url.rstrip("/")
    return TaskUpdateData(
        tasks=[
            _item(task, base, email_id, "button" if single else "task")
            for task in listed
        ],
        more_needs_you=waiting,
        more_ready=len(rest) - waiting,
        task_ids=[task.task_id for task in ordered],
        email_id=email_id,
        told=[_told(task) for task in ordered],
        home_url=None if single else f"{base}{task_email_home_path(email_id)}",
        queued_at=queued_at or datetime.now(UTC),
    )


def task_update_event(
    user_id: str, data: TaskUpdateData
) -> NotificationEventModel[TaskUpdateData]:
    return NotificationEventModel[TaskUpdateData](
        user_id=user_id, type=NotificationType.TASK_UPDATE, data=data
    )


def _urgency(task: TaskEmailDue) -> tuple[bool, datetime, str]:
    return (not _needs_you(task), task.untold_at, task.task_id)


def _needs_you(task: TaskEmailDue) -> bool:
    return task.status is ExpertTaskStatus.NEEDS_YOU


def _told(task: TaskEmailDue) -> TaskEmailTold:
    return TaskEmailTold(
        task_id=task.task_id,
        expert_id=task.expert_id,
        origin=task.origin,
        kind=_kind(task),
    )


def _kind(task: TaskEmailDue) -> TaskEmailKind:
    return "needs_you" if _needs_you(task) else "ready"


def _item(
    task: TaskEmailDue, base: str, email_id: str, link: TaskEmailLink
) -> TaskUpdateItem:
    files = [file.name for file in task.result.files] if task.result else []
    summary = task.result.summary if task.result else ""
    if summary == fallback_result(task.result):
        # "Finished: report.md" says nothing the files line does not.
        summary = ""
    path = task_card_path(
        task.session_id,
        task.task_id,
        organization_id=task.organization_id,
        team_id=task.team_id,
        email_id=email_id,
        link=link,
    )
    return TaskUpdateItem(
        kind=_kind(task),
        title=trim_words(task.title, TITLE_MAX_CHARS) or task.title,
        expert=task.expert_name,
        waiting_on=_trimmed(_waiting_on(task), WAITING_ON_MAX_CHARS),
        summary=_trimmed(summary, SUMMARY_MAX_CHARS),
        files=files[:FILES_NAMED],
        more_files=max(0, len(files) - FILES_NAMED),
        # Said in the middle of Otto's sentence, cased as Home's asks are.
        next_step=_trimmed(lower_first(task.next_step or ""), TITLE_MAX_CHARS),
        url=f"{base}{path}",
    )


def _waiting_on(task: TaskEmailDue) -> str | None:
    """The record's words, with the approval cards that still wait: words
    that count cards say only those (nothing when none waits), and the words
    of another ask are followed by them. Words of no known kind of ask are
    the record's; a sign-in names the account it waits for."""
    words = (
        _sign_in_wait(task.waiting_on)
        if is_sign_in(task.waiting_on)
        else task.waiting_on
    )
    cards = _cards(task)
    if task.ask == APPROVAL_ASK:
        return cards
    if task.ask is None or cards is None:
        return words
    if not words:
        return cards
    return _and(words, cards)


def _sign_in_wait(waiting_on: str | None) -> str:
    """The account a sign-in waits for: "A connected GitHub account", or,
    for two apps, "Connected GitHub and Notion accounts"."""
    app = sign_in_app(waiting_on)
    if app is None:
        return SIGN_IN_WAIT
    if " and " in app:
        return f"Connected {app} accounts"
    return f"A connected {app} account"


def _cards(task: TaskEmailDue) -> str | None:
    """The cards that still wait, and which of them are new once an earlier
    email told the task."""
    if not task.cards:
        return None
    new = task.new_cards if task.emailed_before else 0
    if task.cards == 1 and task.card_headline:
        line = f"Your OK to {lower_first(task.card_headline)}"
        return f"{line} (new)" if new else line
    if new == task.cards:
        return approvals_line(task.cards, new=True)
    line = approvals_line(task.cards)
    return f"{line} ({new} new)" if new else line


def _and(words: str, cards: str) -> str:
    """*cards* after the words of another ask, in one line."""
    cards = cards[0].lower() + cards[1:]
    if words.endswith((".", "!", "?")):
        return f"{words} Also {cards}."
    return f"{words} and {cards}"


def _trimmed(text: str | None, limit: int) -> str | None:
    if not text:
        return None
    return trim_words(text, limit) or None
