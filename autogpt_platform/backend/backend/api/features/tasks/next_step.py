"""The answer to the one next step a finished task offered.

Yes with a cadence sets it up as a repeat: a routine for the same Expert,
switched on and pinned to this chat, granted no connected account and run
under the chat's filter, and a new scheduled task tied to it; its button
named the cadence in the server's words (``tasks.cadence``). Yes without
one starts the step now: the words of the button the customer clicked go to
the same chat as their message (a normal chat turn), and a new starter task
records it. The step's prompt is the model's own words, which the card never
showed, so it never goes out as the customer's message; the Expert reads
its own offer earlier in the chat. No records the answer. The answer is
claimed once on the task (a versioned write), so a double click starts one
thing. When starting it fails before anything runs, the claim is given back
and the step is offered again; once the routine is on or the message is on
its way, the yes took effect and the claim stays, even if saving the new
task fails.
"""

import logging
import uuid
from collections.abc import Awaitable
from typing import TypeVar

from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from pydantic import BaseModel

from backend.api.features.experts import experts_db
from backend.copilot import db as chat_db
from backend.copilot.session_permissions import resolve_session_permissions
from backend.data import expert_tasks
from backend.data.entitlement import enforce_entitlement
from backend.data.expert_task_models import (
    NEXT_STEP_REF_PREFIX,
    AnswerSurface,
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskDraft,
    ExpertTaskEventDraft,
    ExpertTaskLinkDraft,
    ExpertTaskNextStep,
)
from backend.util.exceptions import RoutineNotFoundError

from .actions import own_task, write_task
from .chat_send import send_to_chat

logger = logging.getLogger(__name__)

T = TypeVar("T")

# The step's message id is derived from the task, so a resend is the same row.
_MESSAGE_IDS = uuid.UUID("5d1f0e3a-8a49-4c35-9a4c-6b8f8e0f2a11")


class NextStepResult(BaseModel):
    task: ExpertTask
    next_task: ExpertTask | None = None
    routine_id: str | None = None
    turn_started: bool = False


async def answer_next_step(
    user_id: str,
    task_id: str,
    *,
    accept: bool,
    ctx: RequestContext,
    surface: AnswerSurface | None = None,
) -> NextStepResult:
    """*surface* is where the answer was given, for the task events alone."""
    task = await own_task(user_id, task_id)
    step = task.next_step
    if step is None:
        raise HTTPException(status_code=409, detail="This task offered no next step.")
    state = "accepted" if accept else "declined"
    task, claimed = await _claim(user_id, task_id, state, surface)
    if not claimed:
        return await _already_answered(user_id, task, accept)
    if not accept:
        return NextStepResult(task=task)
    if step.cron:
        return await _repeat(user_id, task, step)
    return await _start_now(user_id, task, step, ctx)


async def _claim(
    user_id: str, task_id: str, state: str, surface: AnswerSurface | None = None
) -> tuple[ExpertTask, bool]:
    """Record the answer if the step is still offered; whether this call did."""
    claimed = [False]

    def answer(task: ExpertTask):
        step = task.next_step
        claimed[0] = step is not None and step.state == "offered"
        if step is None or not claimed[0]:
            return None
        kind = "next_step_accepted" if state == "accepted" else "next_step_declined"
        data: dict[str, object] = {"repeats": step.cron is not None}
        if surface:
            data["surface"] = surface
        return (
            ExpertTaskChanges(next_step=step.model_copy(update={"state": state})),
            [ExpertTaskEventDraft(kind=kind, data=data)],
        )

    task = await write_task(user_id, task_id, answer)
    return task, claimed[0]


async def _already_answered(
    user_id: str, task: ExpertTask, accept: bool
) -> NextStepResult:
    """A second click with the same answer gets what the first one started."""
    state = task.next_step.state if task.next_step else None
    if state != ("accepted" if accept else "declined"):
        raise HTTPException(status_code=409, detail="This step was already answered.")
    if not accept:
        return NextStepResult(task=task)
    ref = f"{NEXT_STEP_REF_PREFIX}{task.id}"
    started = await expert_tasks.list_chat_tasks(task.session_id, user_id)
    next_task = next((t for t in started if t.origin_ref == ref), None)
    return NextStepResult(task=task, next_task=next_task)


async def _repeat(
    user_id: str, task: ExpertTask, step: ExpertTaskNextStep
) -> NextStepResult:
    """A routine for the same Expert, on and pinned to this chat, and a
    scheduled task tied to it."""
    routine_id = await _released_on_failure(
        user_id, task, _switched_on_routine(user_id, task, step)
    )
    # The routine is on: the yes took effect, so the claim stays and a second
    # click never sets up a second routine.
    next_task = None
    try:
        next_task = await expert_tasks.create_expert_task(
            _next_draft(
                task, step, ExpertTaskOrigin.SCHEDULE, ExpertTaskStatus.SCHEDULED
            )
        )
        await expert_tasks.link_task(
            next_task.id,
            user_id,
            ExpertTaskLinkDraft(kind="routine", ref_id=routine_id),
        )
    except Exception:
        logger.exception(f"Task {task.id[:8]}: the repeat's task was not saved")
    return NextStepResult(task=task, next_task=next_task, routine_id=routine_id)


async def _switched_on_routine(
    user_id: str, task: ExpertTask, step: ExpertTaskNextStep
) -> str:
    """The new routine's id, once it is on. A routine that could not be
    switched on is switched off again, so nothing of it runs.

    The model worded the step, not the owner, so the routine reaches none of
    their connected accounts until they grant it that (the routine's own
    setting), and its turns run under the chat's own filter, as a routine the
    chat's ``schedule_routine`` sets up runs under its turn's. Setting it up
    needs a plan, as a schedule does: 402 without one, judged by the plan of
    the organization the chat runs in. A team's Expert has no routines of a
    person's own, so its chat takes no repeat (409)."""
    chat = await chat_db.get_chat_session_metadata(task.session_id)
    if chat is not None and chat.metadata.team_expert:
        raise HTTPException(
            status_code=409,
            detail="A team's Expert can't set up a repeat from here.",
        )
    await enforce_entitlement(user_id, chat.organization_id if chat else None)
    try:
        routine = await experts_db.create_routine(
            user_id,
            task.expert_id,
            title=step.title,
            prompt=step.prompt,
            crons=[step.cron or ""],
            session_mode="PINNED",
            session_id=task.session_id,
            grants_credentials=False,
        )
        try:
            await experts_db.enable_routine(
                user_id,
                task.expert_id,
                routine.id,
                session_mode="PINNED",
                pinned_session_id=task.session_id,
                permissions=resolve_session_permissions(chat),
            )
        except BaseException:
            await _switch_off(user_id, task.expert_id, routine.id)
            raise
    except RoutineNotFoundError as exc:
        raise HTTPException(
            status_code=409, detail="That Expert is no longer on the team."
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return routine.id


async def _switch_off(user_id: str, expert_id: str | None, routine_id: str) -> None:
    try:
        await experts_db.disable_routine(user_id, expert_id, routine_id)
    except Exception:
        logger.warning(f"Could not switch off the unused routine {routine_id[:8]}")


async def _start_now(
    user_id: str, task: ExpertTask, step: ExpertTaskNextStep, ctx: RequestContext
) -> NextStepResult:
    message_id = str(uuid.uuid5(_MESSAGE_IDS, f"next-step:{task.id}"))
    await _released_on_failure(
        user_id,
        task,
        send_to_chat(
            user_id=user_id,
            session_id=task.session_id,
            message=step.button,
            message_id=message_id,
            ctx=ctx,
        ),
    )
    draft = _next_draft(task, step, ExpertTaskOrigin.STARTER, ExpertTaskStatus.WORKING)
    draft.start_message_id = message_id
    draft.start_sequence = await _sequence_of(task.session_id, message_id)
    try:
        next_task = await expert_tasks.create_expert_task(draft)
    except Exception:
        # The step is on its way in the chat; the keeper still sees its work.
        logger.exception(f"Task {task.id[:8]}: the next step's task was not saved")
        next_task = None
    return NextStepResult(task=task, next_task=next_task, turn_started=True)


async def _released_on_failure(user_id: str, task: ExpertTask, work: Awaitable[T]) -> T:
    """Run *work*; when it fails, offer the step again and re-raise."""
    try:
        return await work
    except BaseException:
        await _release(user_id, task.id)
        raise


async def _release(user_id: str, task_id: str) -> None:
    def offer_again(task: ExpertTask):
        step = task.next_step
        if step is None or step.state != "accepted":
            return None
        return (
            ExpertTaskChanges(next_step=step.model_copy(update={"state": "offered"})),
            [],
        )

    try:
        await write_task(user_id, task_id, offer_again)
    except Exception:
        logger.warning(f"Task {task_id[:8]}: could not offer the next step again")


def _next_draft(
    task: ExpertTask,
    step: ExpertTaskNextStep,
    origin: ExpertTaskOrigin,
    status: ExpertTaskStatus,
) -> ExpertTaskDraft:
    return ExpertTaskDraft(
        user_id=task.user_id,
        session_id=task.session_id,
        origin=origin,
        origin_ref=f"{NEXT_STEP_REF_PREFIX}{task.id}",
        title=step.title,
        expert_id=task.expert_id,
        status=status,
        # The keeper reads this chat on from where the finished task stopped.
        last_sequence=task.last_sequence,
    )


async def _sequence_of(session_id: str, message_id: str) -> int | None:
    """The saved message's place in the chat; None while it waits for a turn."""
    try:
        rows = await chat_db.get_chat_messages_by_ids(session_id, [message_id])
    except Exception:
        return None
    return rows[0].sequence if rows else None
