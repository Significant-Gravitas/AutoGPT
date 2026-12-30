"""The one next step a finished task offers, checked the same way whoever
wrote it: the Expert or Otto through ``offer_next_step``, the keeper's small
model (``level3.py``) when the Expert offered none, or the keeper reading a
repeat a reply offered in text (``reply_step.py``).

A repeat's button is the server's words for its cron (``cadence.py``),
whatever was written for it, so a click never sets up a repeat the button
did not name. The words a card shows are plain: the question under 15
words, and no short form such as PM (``short_forms.py``) in the question,
the title or a button the model wrote.

The step goes on the task ``task_for_step`` picks: the chat's own, else the
work it handed out within the hour, which may still be open when the reply
about it ends.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.cadence import repeat_button
from backend.copilot.tasks.short_forms import short_forms
from backend.copilot.tasks.words import card_line
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_models import ExpertTask, ExpertTaskNextStep
from backend.util.cron import validate_cron

# Field -> the most characters it may hold.
NEXT_STEP_LIMITS = {"ask": 200, "button": 40, "title": 80, "prompt": 4_000}
# A next step's question is under 15 words.
ASK_MAX_WORDS = 14
# How long after a task finishes it still takes a next step.
JUST_FINISHED = timedelta(hours=1)


def next_step_from(
    args: dict[str, Any], *, own_title: bool = False
) -> tuple[ExpertTaskNextStep | None, str]:
    """The step from *args* (``ask``, ``button``, ``title``, ``prompt`` and
    an optional ``cron``), or None and what is wrong with them. With
    *own_title*, the title is the task's own, in the person's words ("Weekly
    KPI report"), so only its length is checked."""
    fields = {key: str(args.get(key) or "").strip() for key in NEXT_STEP_LIMITS}
    missing = [key for key, value in fields.items() if not value]
    if missing:
        return None, f"Give {', '.join(missing)}."
    too_long = [
        key for key, limit in NEXT_STEP_LIMITS.items() if len(fields[key]) > limit
    ]
    if too_long:
        return None, f"Shorten {', '.join(too_long)}."
    cron = str(args.get("cron") or "").strip() or None
    if cron is not None:
        try:
            validate_cron(cron, "UTC")
        except ValueError:
            return None, f"`cron` must be a 5-field cron expression, not {cron!r}."
    # What the card shows; a repeat's button is the server's own words.
    shown = ("ask",) if cron else ("ask", "button")
    if not own_title:
        shown = (*shown, "title")
    off = [
        key for key in shown if card_line(fields[key], NEXT_STEP_LIMITS[key]) is None
    ]
    if off:
        return None, (
            f"Write {', '.join(off)} again as one plain line the customer reads: "
            "no link, no markup, and never the words agent, job, subtask or "
            "sandbox."
        )
    unplain = _unplain(fields, shown)
    if unplain:
        return None, unplain
    return (
        ExpertTaskNextStep(
            ask=fields["ask"],
            button=repeat_button(cron) if cron else fields["button"],
            title=fields["title"],
            prompt=fields["prompt"],
            cron=cron,
        ),
        "",
    )


def plain_ask(ask: str) -> bool:
    """Whether a card may show *ask* as a next step's question, by the
    checks ``next_step_from`` makes."""
    ask = ask.strip()
    if card_line(ask, NEXT_STEP_LIMITS["ask"]) is None:
        return False
    return not _unplain({"ask": ask}, ("ask",))


async def task_for_step(user_id: str, session_id: str) -> ExpertTask | None:
    """The task a next step offered in this chat goes on: the chat's newest
    open task, else its own that finished last, within the hour; else, of
    the tasks it handed to another chat that are open and moved within the
    hour, or finished within the hour, the one handed out last. The work
    that just came back in Otto's reply is often still open while its own
    chat's keeper runs, and it is what the reply is about. Never a cancelled
    task, one that finished longer ago, or one left open that nothing has
    moved for longer (a handoff waiting on a sign-in for days): a step days
    later would land on an old card that has nothing to do with it."""
    db = expert_tasks_db()
    tasks = await db.list_chat_tasks(session_id, user_id)
    open_tasks = [task for task in tasks if task.is_open]
    if open_tasks:
        return open_tasks[-1]
    since = datetime.now(UTC) - JUST_FINISHED
    own = [task for task in tasks if _finished_since(task, since)]
    if own:
        return max(own, key=lambda task: task.finished_at or since)
    handed_out = [
        task
        for task in await db.list_pointer_tasks(session_id, user_id)
        if (task.is_open and task.updated_at >= since) or _finished_since(task, since)
    ]
    return handed_out[-1] if handed_out else None


def _unplain(fields: dict[str, str], shown: tuple[str, ...]) -> str:
    """What to write again so the words a card shows are plain: the
    question under 15 words, and no short form in any of them; "" when
    they are."""
    problems = []
    if "ask" in shown and len(fields["ask"].split()) > ASK_MAX_WORDS:
        problems.append("Write ask again as one plain question under 15 words.")
    found = {key: short_forms(fields[key]) for key in shown}
    named = [key for key in shown if found[key]]
    if named:
        forms = dict.fromkeys(form for key in named for form in found[key])
        problems.append(
            f"Write {', '.join(named)} again in everyday words, with no short "
            f"forms such as {', '.join(forms)}."
        )
    return " ".join(problems)


def _finished_since(task: ExpertTask, since: datetime) -> bool:
    return (
        task.status == ExpertTaskStatus.DONE
        and task.finished_at is not None
        and task.finished_at >= since
    )
