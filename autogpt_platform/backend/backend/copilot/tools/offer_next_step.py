"""Offer the one next step when a task finishes.

The step is stored on the chat's task, which shows it as a card under the
reply with a button that says what will happen ("Yes, every Monday at
9:00"). A repeat's button is the server's words for its cron
(``tasks.cadence``), whatever the model wrote, so a click never sets up a
repeat the button did not name. It is a card, so the reply itself still ends
without an offer. Only while tasks are on for the user; the engines declare
this tool only then. Never on a turn nobody watches (a schedule fired it, or
an automation opened the chat): such a turn reads pages nobody sees it read,
and a step it worded would become standing work at one click. Routine turns
are denied it outright (``permissions.ROUTINE_SELF_ESCALATION_TOOLS``).
"""

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from prisma.enums import ExpertTaskStatus

from backend.copilot.context import is_unattended_turn
from backend.copilot.model import ChatSession
from backend.copilot.tasks.cadence import repeat_button
from backend.copilot.tasks.gating import tasks_enabled
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskNextStep,
)
from backend.util.cron import validate_cron

from .base import BaseTool
from .models import ErrorResponse, NextStepOfferedResponse, ToolResponseBase

logger = logging.getLogger(__name__)

# Field -> the most characters it may hold.
_LIMITS = {"ask": 200, "button": 40, "title": 80, "prompt": 4_000}
# How long after a task finishes it still takes a next step.
_JUST_FINISHED = timedelta(hours=1)


class OfferNextStepTool(BaseTool):
    """Store the next step a finished task offers the user."""

    @property
    def name(self) -> str:
        return "offer_next_step"

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def description(self) -> str:
        return (
            "When a task finishes, offer the user one next step as a card with a "
            "button, instead of ending your reply with an offer. Call once per "
            'task. `button` says exactly what happens on a click ("Yes, every '
            'Monday"). Give `cron` to set it up as a repeat; leave it out for a '
            "one-time step."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "ask": {
                    "type": "string",
                    "description": "The question on the card, in your voice.",
                },
                "button": {
                    "type": "string",
                    "description": "The button: what will happen, in a few words.",
                },
                "title": {
                    "type": "string",
                    "description": "A short title for the next task.",
                },
                "prompt": {
                    "type": "string",
                    "description": "What to do when the user says yes.",
                },
                "cron": {
                    "type": "string",
                    "description": "5-field cron for a repeat, in the user's time zone.",
                },
            },
            "required": ["ask", "button", "title", "prompt"],
        }

    async def _execute(
        self, user_id: str | None, session: ChatSession, **kwargs: Any
    ) -> ToolResponseBase:
        session_id = session.session_id
        if not user_id or not await tasks_enabled(user_id):
            return ErrorResponse(message="Tasks are off.", session_id=session_id)
        if is_unattended_turn():
            return ErrorResponse(
                message=(
                    "Next steps are offered only while the user is in the chat. "
                    "End your reply without an offer."
                ),
                session_id=session_id,
            )
        step, problem = _next_step(kwargs)
        if step is None:
            return ErrorResponse(message=problem, session_id=session_id)
        task = await _task_for(user_id, session_id)
        if task is None:
            return ErrorResponse(
                message="No task in this chat to offer a next step for.",
                session_id=session_id,
            )
        if task.next_step is not None and task.next_step.state != "offered":
            return ErrorResponse(
                message="The user already answered this task's next step.",
                session_id=session_id,
            )
        if not await _store(task, step):
            return ErrorResponse(
                message="Could not save the next step. Try once more.",
                session_id=session_id,
            )
        return NextStepOfferedResponse(
            message=_offered(step),
            task_id=task.id,
            button=step.button,
            cron=step.cron,
            session_id=session_id,
        )


def _offered(step: ExpertTaskNextStep) -> str:
    """The ack: the button as stored (a repeat's is the server's words) and
    what a yes does."""
    after = (
        "A yes sets up the repeat."
        if step.cron
        else "A yes comes back as the button's words."
    )
    return (
        f'Offered: "{step.button}". The card shows under your reply; don\'t '
        f"repeat the offer in text. {after}"
    )


def _next_step(args: dict[str, Any]) -> tuple[ExpertTaskNextStep | None, str]:
    """The step from the call's arguments, or None and what is wrong."""
    fields = {key: str(args.get(key) or "").strip() for key in _LIMITS}
    missing = [key for key, value in fields.items() if not value]
    if missing:
        return None, f"Give {', '.join(missing)}."
    too_long = [key for key, limit in _LIMITS.items() if len(fields[key]) > limit]
    if too_long:
        return None, f"Shorten {', '.join(too_long)}."
    cron = str(args.get("cron") or "").strip() or None
    if cron is not None:
        try:
            validate_cron(cron, "UTC")
        except ValueError:
            return None, f"`cron` must be a 5-field cron expression, not {cron!r}."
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


async def _task_for(user_id: str, session_id: str) -> ExpertTask | None:
    """The chat's newest open task, else the one that finished last, if it
    finished within the hour: a step days later would land on an old card
    and replace the step that card offered then."""
    tasks = await expert_tasks_db().list_chat_tasks(session_id, user_id)
    open_tasks = [task for task in tasks if task.is_open]
    if open_tasks:
        return open_tasks[-1]
    since = datetime.now(UTC) - _JUST_FINISHED
    finished = [
        task
        for task in tasks
        if task.status == ExpertTaskStatus.DONE
        and task.finished_at is not None
        and task.finished_at >= since
    ]
    return max(finished, key=lambda task: task.finished_at or since, default=None)


async def _store(task: ExpertTask, step: ExpertTaskNextStep) -> bool:
    """Write the step with the version check; on a lost write, once more on
    the fresh record."""
    db = expert_tasks_db()
    for _ in range(2):
        written = await db.update_expert_task(
            task.id,
            task.user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(next_step=step),
            events=[
                ExpertTaskEventDraft(
                    kind="next_step_offered", data={"repeats": step.cron is not None}
                )
            ],
        )
        if written is not None:
            return True
        fresher = await db.get_expert_task(task.id, task.user_id)
        if fresher is None:
            return False
        task = fresher
    logger.info(f"Task {task.id[:8]}: next step lost its write twice")
    return False
