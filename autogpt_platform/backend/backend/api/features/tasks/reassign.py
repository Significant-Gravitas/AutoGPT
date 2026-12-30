"""Give a task to another Expert: the same as a handoff, started by a person.

The new owner gets a chat of their own, handed over from the task's chat (or
from the chat that handed it out, so that chat's pointer follows the work),
with a message saying what the task is and where it stands, sent as the
customer's. The new chat keeps the old chat's approval mode, tightened by the
new owner's own default, as a handoff does. The task continues there as a new
task with the same title and done steps; the old one is cancelled and says
where it went. A task mid-step, or one that repeats on a schedule, stays: the
old owner would go on doing it next to the new one. A task moves only within
its chat's organization (to an Expert in any of its teams the person can run
work in), and never out of a chat with a team's expert, which works for the
team, not for the person.
"""

import logging
import uuid

from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.api.features.experts import experts_db
from backend.api.features.experts.models import Expert
from backend.copilot import db as chat_db
from backend.copilot.gate import child_autopilot_mode
from backend.copilot.model import (
    ChatSession,
    create_chat_session,
    delete_chat_session,
)
from backend.copilot.tasks.signals import handoff_ref
from backend.copilot.tools.handoff_rules import OTTO_HANDOFF_SENDER
from backend.data import expert_tasks
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskDraft,
    ExpertTaskEventDraft,
    ExpertTaskStep,
)
from backend.data.tenancy import has_live_resource_access

from .actions import own_task, write_task
from .chat_send import send_to_chat

logger = logging.getLogger(__name__)

_MESSAGE_IDS = uuid.UUID("0b8e6c4e-2f1d-4b7a-9c39-3e5d7f6a1b20")
_BUSY = frozenset({"running", "queued"})
_REPEATS = frozenset({"routine", "followup"})
TEAM_EXPERTS_WORK = (
    "This task belongs to your team's Expert, so it stays with them. "
    "To have someone else do it, ask them in a new chat."
)


async def reassign_task(
    user_id: str, task_id: str, expert_id: str, ctx: RequestContext
) -> ExpertTask:
    """Hand the open task to *expert_id*; returns the task in its new chat."""
    task = await own_task(user_id, task_id)
    if not task.is_open:
        raise HTTPException(status_code=409, detail="Only an open task can move.")
    old_chat = await _movable_chat(user_id, task)
    target = await _target(user_id, expert_id, task, old_chat)
    owner = await _owner_name(user_id, task.expert_id)
    from_session_id = task.from_session_id or task.session_id
    chat_id = await _new_chat(user_id, task, target, from_session_id, old_chat)
    message_id = str(uuid.uuid5(_MESSAGE_IDS, f"reassign:{task.id}:{target.id}"))
    try:
        # The new chat is in the new owner's team, which may not be the one in
        # view: it is looked up from the organization's home, and the access
        # check is the one for the chat's own team.
        await send_to_chat(
            user_id=user_id,
            session_id=chat_id,
            message=handover_message(task, owner),
            message_id=message_id,
            ctx=ctx.at_org_home(),
        )
    except BaseException:
        await _drop_chat(user_id, chat_id)
        raise
    moved = await expert_tasks.create_expert_task(
        ExpertTaskDraft(
            user_id=user_id,
            session_id=chat_id,
            origin=ExpertTaskOrigin.HANDOFF,
            origin_ref=handoff_ref(from_session_id),
            title=task.title,
            expert_id=target.id,
            from_session_id=from_session_id,
            start_message_id=message_id,
            steps=_carried_steps(task.steps),
        )
    )
    await _close_old(user_id, task, moved)
    return moved


def handover_message(task: ExpertTask, owner: str) -> str:
    """The message to the new Expert, in paragraphs: blank lines between
    them and around the list of steps, so it does not run together."""
    paragraphs = [f"Please take over this task from {owner}: {task.title}"]
    said = {task.title, *(step.name for step in task.steps)}
    if task.standing and task.standing not in said:
        paragraphs.append(f"Where it stands: {task.standing}")
    if task.steps:
        paragraphs.append("Steps so far:")
        paragraphs.append(
            "\n".join(
                f"- {step.name}{' (done)' if step.state == 'done' else ''}"
                for step in task.steps
            )
        )
    paragraphs.append("Carry on from where it stands, and tell me when it is done.")
    return "\n\n".join(paragraphs)


async def _target(
    user_id: str, expert_id: str, task: ExpertTask, old: ChatSession
) -> Expert:
    """The person's own Expert in the task chat's organization, in any of its
    teams the person can run work in (one elsewhere, or in a team they may
    only look at, reads as missing): the new chat is made in the Expert's
    team, and the moved task's links open it there."""
    if old.organization_id is None:
        raise HTTPException(status_code=404, detail="Expert not found")
    target = await experts_db.get_expert(
        user_id, expert_id, include_workflows=False, organization_id=old.organization_id
    )
    if (
        target is None
        or target.is_archived
        or not await has_live_resource_access(
            user_id, target.organization_id, target.team_id, "execute"
        )
    ):
        raise HTTPException(status_code=404, detail="Expert not found")
    if target.id == task.expert_id:
        raise HTTPException(status_code=409, detail="The task is already theirs.")
    if target.schedules_paused_at is not None:
        raise HTTPException(
            status_code=409,
            detail=f"{target.name} is paused and cannot take a task right now.",
        )
    return target


async def _owner_name(user_id: str, expert_id: str | None) -> str:
    if expert_id is None:
        return "Otto"
    owner = await experts_db.get_expert(
        user_id, expert_id, include_workflows=False, include_archived=True
    )
    return owner.name if owner else "a teammate"


async def _movable_chat(user_id: str, task: ExpertTask) -> ChatSession:
    """The task's chat, when nothing there would keep doing the work: no step
    running now and no repeat set up for the old owner, and it is not a chat
    with a team's expert."""
    old = await chat_db.get_chat_session_metadata(task.session_id)
    if old is None or old.user_id != user_id:
        raise HTTPException(status_code=404, detail="Task not found")
    if old.metadata.team_expert:
        raise HTTPException(status_code=409, detail=TEAM_EXPERTS_WORK)
    if old.chat_status in _BUSY:
        raise HTTPException(
            status_code=409,
            detail="Wait until the current step finishes, then try again.",
        )
    links = await expert_tasks.list_task_links(task.id, user_id)
    if any(link.kind in _REPEATS for link in links):
        raise HTTPException(
            status_code=409,
            detail="This task repeats on a schedule, so it stays with its Expert.",
        )
    return ChatSession(**old.model_dump(), messages=[])


async def _new_chat(
    user_id: str,
    task: ExpertTask,
    target: Expert,
    from_session_id: str,
    old: ChatSession,
) -> str:
    chat = await create_chat_session(
        user_id,
        dry_run=old.dry_run,
        llm_auth_provider=old.metadata.llm_auth_provider,
        llm_credential_id=old.metadata.llm_credential_id,
        expert_id=target.id,
        delegated_by_expert_id=task.expert_id,
        delegated_by_session_id=from_session_id,
        handed_off_from_expert_id=task.expert_id or OTTO_HANDOFF_SENDER,
        # As a handoff: an Ask-first chat cannot hand its work to a chat that
        # runs it unasked.
        inherited_autopilot_mode=child_autopilot_mode(old, target.autopilot_mode),
    )
    return chat.session_id


def _carried_steps(steps: list[ExpertTaskStep]) -> list[ExpertTaskStep]:
    """Done steps stay done; the rest start over with the new owner."""
    return [
        step if step.state == "done" else step.model_copy(update={"state": "todo"})
        for step in steps
    ]


async def _close_old(user_id: str, task: ExpertTask, moved: ExpertTask) -> None:
    def hand_over(current: ExpertTask):
        if not current.is_open:
            return None
        moved_to = {
            "to_task_id": moved.id,
            "to_session_id": moved.session_id,
            "to_expert_id": moved.expert_id,
        }
        return (
            ExpertTaskChanges(
                status=ExpertTaskStatus.CANCELLED, finished_at=moved.created_at
            ),
            [
                ExpertTaskEventDraft(kind="reassigned", data=moved_to),
                ExpertTaskEventDraft(
                    kind="cancelled",
                    data={"reason": "reassigned", "from": current.status.value},
                ),
            ],
        )

    await write_task(user_id, task.id, hand_over)


async def _drop_chat(user_id: str, chat_id: str) -> None:
    try:
        await delete_chat_session(chat_id, user_id)
    except Exception:
        logger.warning(f"Could not remove the unused chat {chat_id[:8]}")
