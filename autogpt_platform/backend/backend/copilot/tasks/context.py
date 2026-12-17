"""The open task record the Expert reads at the start of every turn.

Built fresh each turn from the saved record (never from the chat), prepended
to the turn's model input the way ``<budget_status>`` is, and never persisted,
so a compaction cannot take it away and no stale copy builds up. Every turn
gets it, including ones no person started (a schedule, an approval's wake,
"Keep going"). It says where the task stands so the Expert carries on from
the right step; it never asks the Expert to keep the status itself. When a
step still to do is named with a short form such as PM (``short_forms``), it
says so, and the Expert writes it out on its next to-do update: the stored
name is not rewritten, since ticks carry by name. A task listed and finished
in one turn gets the same note on the to-do tool's answer (``todo_note``).
"""

import logging
from collections.abc import Sequence

from prisma.enums import ExpertTaskStatus

from backend.copilot.config import ChatConfig
from backend.copilot.service import EXPERT_TASK_TAG
from backend.copilot.tasks.approvals import result_line
from backend.copilot.tasks.gating import tasks_enabled
from backend.copilot.tasks.short_forms import step_names_note
from backend.copilot.tasks.words import trim_words
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_models import ExpertTask, ExpertTaskStep

logger = logging.getLogger(__name__)
config = ChatConfig()

TASK_BLOCK_MAX_CHARS = 2_000
_TITLE_MAX_CHARS = 100
_STEP_MAX_CHARS = 80
_LINE_MAX_CHARS = 240
_FILES_SHOWN = 5
_STATUS_WORDS = {
    ExpertTaskStatus.WORKING: "working",
    ExpertTaskStatus.NEEDS_YOU: "waiting on the customer",
    ExpertTaskStatus.SCHEDULED: "scheduled",
    ExpertTaskStatus.STUCK: "stuck",
    ExpertTaskStatus.DONE: "done",
    ExpertTaskStatus.CANCELLED: "cancelled",
}
_KEPT = (
    "kept by the platform from what happened in the chat. Carry on from where it "
    "stands. Only the newest of these blocks is current."
)
_OPEN = f"<{EXPERT_TASK_TAG}>\n"
_CLOSE = f"\n</{EXPERT_TASK_TAG}>\n\n"


async def build_task_block(user_id: str | None, session_id: str) -> str:
    """The ``<expert_task>`` block for this turn, or "" while tasks are off for
    the user, when the chat has no open task, or when the read fails. Never
    raises, and reads nothing about tasks while they are off."""
    if not user_id or not await tasks_enabled(user_id):
        return ""
    try:
        tasks = await expert_tasks_db().list_chat_tasks(
            session_id, user_id, open_only=True
        )
        return render_task_block(tasks)
    except Exception:
        logger.warning("Could not build the task block; the turn goes on without it")
        return ""


def render_task_block(
    tasks: Sequence[ExpertTask], *, step_window: int | None = None
) -> str:
    """*tasks* as one block, newest first, at most ``TASK_BLOCK_MAX_CHARS``.
    Older tasks that do not fit are counted, not shown."""
    if not tasks:
        return ""
    window = config.task_keeper_step_window if step_window is None else step_window
    newest = sorted(tasks, key=lambda task: task.created_at, reverse=True)
    sections = [_section(task, window) for task in newest]
    intro = (
        f"The task open in this chat, {_KEPT}"
        if len(sections) == 1
        else f"{len(sections)} tasks are open in this chat, newest first, {_KEPT}"
    )
    room = TASK_BLOCK_MAX_CHARS - len(_OPEN) - len(_CLOSE)
    body, shown = intro, 0
    for section in sections:
        if len(body) + 2 + len(section) > room:
            break
        body, shown = f"{body}\n\n{section}", shown + 1
    if shown == 0:
        body = f"{body}\n\n{sections[0]}"[:room]
    elif shown < len(sections):
        note = f"\n\n({len(sections) - shown} older open tasks not shown.)"
        body += note if len(body) + len(note) <= room else ""
    return f"{_OPEN}{body}{_CLOSE}"


def _section(task: ExpertTask, step_window: int) -> str:
    lines = [
        f'Task: "{_clean(task.title, _TITLE_MAX_CHARS)}"',
        f"Status: {_STATUS_WORDS[task.status]}",
    ]
    if task.steps:
        lines.append(f"Steps: {_steps_line(task.steps, step_window)}")
    plain = _plain_words(task.steps)
    if plain:
        lines.append(plain)
    failed = [step.name for step in task.steps if step.state == "failed"]
    if failed:
        lines.append(f"Failed: {_clean(failed[-1], _STEP_MAX_CHARS)}")
    if task.standing:
        lines.append(f"Where it stands: {_clean(task.standing, _LINE_MAX_CHARS)}")
    if task.waiting_on:
        lines.append(f"Waiting on: {_clean(task.waiting_on, _LINE_MAX_CHARS)}")
    so_far = _so_far(task)
    if so_far:
        lines.append(f"So far: {so_far}")
    return "\n".join(lines)


def _steps_line(steps: Sequence[ExpertTaskStep], step_window: int) -> str:
    """ "12 of 30 done. Now: X. Next: A; B; and 3 more." Finished steps are
    only counted, so a long list costs the same as a short one."""
    done = sum(step.state == "done" for step in steps)
    line = f"{done} of {len(steps)} done."
    left = [step for step in steps if step.state in ("doing", "todo")]
    current = next((step for step in left if step.state == "doing"), None)
    if current is None and left:
        current = left[0]
    if current is None:
        return line
    line += f" Now: {_clean(current.name, _STEP_MAX_CHARS)}."
    after = [step for step in left if step is not current]
    if after:
        shown = "; ".join(_clean(s.name, _STEP_MAX_CHARS) for s in after[:step_window])
        more = len(after) - step_window
        line += f" Next: {shown}{f'; and {more} more' if more > 0 else ''}."
    return line


def _plain_words(steps: Sequence[ExpertTaskStep]) -> str:
    """A note naming each step still to do that uses a short form; "" with
    none."""
    return step_names_note(
        [
            (place, _clean(step.name, _STEP_MAX_CHARS))
            for place, step in enumerate(steps, start=1)
            if step.state in ("doing", "todo")
        ],
        "write each out in full the next time you update the to-do list.",
    )


def _so_far(task: ExpertTask) -> str:
    if task.result is None:
        return ""
    parts = [result_line(task.result)] if result_line(task.result) else []
    files = [_clean(file.name, _STEP_MAX_CHARS) for file in task.result.files]
    if files:
        more = len(files) - _FILES_SHOWN
        listed = ", ".join(files[:_FILES_SHOWN])
        parts.append(f"Files: {listed}{f', and {more} more' if more > 0 else ''}")
    return ". ".join(parts)


def _clean(text: str, limit: int) -> str:
    """One line, trimmed, with no angle brackets that could close the block."""
    flat = " ".join(text.replace("<", "‹").replace(">", "›").split())
    return trim_words(flat, limit)
