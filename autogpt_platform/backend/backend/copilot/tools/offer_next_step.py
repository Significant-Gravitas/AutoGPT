"""Offer the one next step when a task finishes.

The step is stored on the chat's task, which shows it as a card under the
reply with a button that says what will happen ("Yes, every Monday at
9:00"). A repeat's button is the server's words for its cron
(``tasks.cadence``), whatever the model wrote, so a click never sets up a
repeat the button did not name. It is a card, so the reply itself still ends
without an offer. With it the Expert may give its conclusion, in one
sentence of its own, and up to three short findings, which the task's
result keeps: Home and the chat card lead a finished task's result with
them. Bold and italic marks are taken off; the sentence is kept only as
``conclusion.found_line`` keeps it and the points as
``conclusion.ordered_points`` orders them (findings first, at most one
caveat, last). One that a card may not show is left out, and the step is
stored all the same. A call with points and no usable sentence keeps the
sentence the result already has.

A chat with no task of its own takes the step on the task it handed to
another chat last, while that task is open or within the hour after it
finished (``offered_step.task_for_step``): in Otto's chat the work that
came back is often still open while its own chat's keeper runs, so the step
waits on it and shows on its pointer card, its own card and Home once it is
Done. A refusal tells the model to end its reply without an offer, so it
never writes the offer as text instead.

Only while tasks are on for the user; the engines declare this tool only
then. Never on a turn nobody watches (a schedule fired it, or an automation
opened the chat): such a turn reads pages nobody sees it read, and a step it
worded would become standing work at one click. Routine turns are denied it
outright (``permissions.ROUTINE_SELF_ESCALATION_TOOLS``).
"""

import logging
from typing import Any

from pydantic import BaseModel

from backend.copilot.context import is_unattended_turn
from backend.copilot.model import ChatSession
from backend.copilot.tasks.conclusion import (
    FOUND_MAX_CHARS,
    MAX_POINTS,
    POINT_MAX_CHARS,
    found_line,
    ordered_points,
    point_line,
)
from backend.copilot.tasks.gating import tasks_enabled
from backend.copilot.tasks.offered_step import next_step_from, task_for_step
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskNextStep,
    ExpertTaskResult,
)

from .base import BaseTool
from .models import ErrorResponse, NextStepOfferedResponse, ToolResponseBase

logger = logging.getLogger(__name__)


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
                    "description": (
                        "The question on the card, in your voice: everyday "
                        "words, under 15 words, no short forms such as PM."
                    ),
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
                "found": {
                    "type": "string",
                    "description": (
                        "Your conclusion for the customer in one plain sentence "
                        "(your pick, recommendation or answer), under "
                        f"{FOUND_MAX_CHARS} characters."
                    ),
                },
                "points": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_POINTS,
                    "description": (
                        f"Up to {MAX_POINTS} short findings that back it up, each "
                        f"under {POINT_MAX_CHARS} characters; at most one caveat, "
                        "last; none when the sentence says it all."
                    ),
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
        step, problem = next_step_from(kwargs)
        if step is None:
            return ErrorResponse(message=problem, session_id=session_id)
        task = await task_for_step(user_id, session_id)
        if task is None:
            return ErrorResponse(
                message=(
                    "No task in this chat to offer a next step for. End your "
                    "reply without an offer."
                ),
                session_id=session_id,
            )
        if task.next_step is not None and task.next_step.state != "offered":
            return ErrorResponse(
                message="The user already answered this task's next step.",
                session_id=session_id,
            )
        found = _found(kwargs)
        if not await _store(task, step, found):
            return ErrorResponse(
                message="Could not save the next step. Try once more.",
                session_id=session_id,
            )
        return NextStepOfferedResponse(
            message=_offered(step, found),
            task_id=task.id,
            button=step.button,
            cron=step.cron,
            session_id=session_id,
        )


class _Found(BaseModel):
    """What the Expert found, as the result keeps it, and what it gave that
    a card may not show."""

    found: str = ""
    points: list[str] = []
    left_out: list[str] = []

    @property
    def given(self) -> bool:
        return bool(self.found or self.points)


def _found(args: dict[str, Any]) -> _Found:
    """The sentence and the points a card may show, without their marks:
    the sentence as ``found_line`` keeps it, the points as
    ``ordered_points`` orders them. What was left out names only what a card
    may not show, never a caveat past the first."""
    said = str(args.get("found") or "").strip()
    found = found_line(said) or ""
    raw = args.get("points")
    given = [str(point) for point in raw] if isinstance(raw, list) else []
    shown = sum(point_line(point) is not None for point in given)
    left_out = ["found"] if said and not found else []
    if shown < min(len(given), MAX_POINTS):
        left_out.append("points")
    return _Found(found=found, points=ordered_points(given), left_out=left_out)


def _offered(step: ExpertTaskNextStep, found: _Found) -> str:
    """The ack: the button as stored (a repeat's is the server's words), what
    a yes does, and what of the result was left out."""
    after = (
        "A yes sets up the repeat."
        if step.cron
        else "A yes comes back as the button's words."
    )
    left = (
        f" Left out of the result: {' and '.join(found.left_out)} (each one "
        "plain line, no links or markup, within its length)."
        if found.left_out
        else ""
    )
    return (
        f'Offered: "{step.button}". The card shows under your reply; don\'t '
        f"repeat the offer in text. {after}{left}"
    )


async def _store(task: ExpertTask, step: ExpertTaskNextStep, found: _Found) -> bool:
    """Write the step, and what was found on the task's result, with the
    version check; on a lost write, once more on the fresh record."""
    db = expert_tasks_db()
    for _ in range(2):
        written = await db.update_expert_task(
            task.id,
            task.user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(
                next_step=step, result=_with_found(task.result, found)
            ),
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


def _with_found(
    result: ExpertTaskResult | None, found: _Found
) -> ExpertTaskResult | None:
    """The task's result with what was found, its counts, files and result
    line kept; None (the column left as it is) when nothing was given. Points
    with no usable sentence keep the sentence the result has, which the
    keeper may have taken from the finishing reply."""
    if not found.given:
        return None
    kept = result.found if result is not None else ""
    return (result or ExpertTaskResult()).model_copy(
        update={"found": found.found or kept, "points": found.points}
    )
