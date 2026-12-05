"""Storage for what a task is tied to: an approval card, a routine, a
follow-up schedule, a background chat or a child chat.

Links are soft references (approvals are consumed and their ids reused), keyed
by ``(kind, ref_id, tool_call_id)`` so each thing belongs to one task. Every
function takes the owner's user id and matches on it through the task.
"""

from typing import Any

import prisma.models
from prisma.errors import UniqueViolationError

from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskApproval,
    ExpertTaskLink,
    ExpertTaskLinkDraft,
    ExpertTaskLinkKind,
)
from backend.util.json import SafeJson


async def link_task(task_id: str, user_id: str, link: ExpertTaskLinkDraft) -> bool:
    """Tie the task to *link*. True once the link is this task's, made now or
    before; False when the task is not the user's or the link is another
    task's."""
    task = await prisma.models.ExpertTask.prisma().find_first(
        where={"id": task_id, "userId": user_id}
    )
    if task is None:
        return False
    try:
        await prisma.models.ExpertTaskLink.prisma().create(
            data={
                "taskId": task_id,
                "kind": link.kind,
                "refId": link.ref_id,
                "toolCallId": link.tool_call_id,
                "state": link.state,
                "data": SafeJson(link.data),
            }
        )
    except UniqueViolationError:
        existing = await prisma.models.ExpertTaskLink.prisma().find_unique(
            where={
                "kind_refId_toolCallId": {
                    "kind": link.kind,
                    "refId": link.ref_id,
                    "toolCallId": link.tool_call_id,
                }
            }
        )
        return existing is not None and existing.taskId == task_id
    return True


async def update_task_link_state(
    task_id: str,
    user_id: str,
    *,
    kind: ExpertTaskLinkKind,
    ref_id: str,
    tool_call_id: str = "",
    state: str,
    data: dict[str, Any] | None = None,
) -> bool:
    """Set a link's state (and replace its data when given). False when no
    such link of the user's task exists."""
    changes: prisma.types.ExpertTaskLinkUpdateManyMutationInput = {"state": state}
    if data is not None:
        changes["data"] = SafeJson(data)
    written = await prisma.models.ExpertTaskLink.prisma().update_many(
        where={
            "taskId": task_id,
            "kind": kind,
            "refId": ref_id,
            "toolCallId": tool_call_id,
            "Task": {"is": {"userId": user_id}},
        },
        data=changes,
    )
    return written == 1


async def list_task_links(task_id: str, user_id: str) -> list[ExpertTaskLink]:
    rows = await prisma.models.ExpertTaskLink.prisma().find_many(
        where={"taskId": task_id, "Task": {"is": {"userId": user_id}}},
        order={"createdAt": "asc"},
    )
    return [ExpertTaskLink.from_db(row) for row in rows]


async def find_task_by_link(
    user_id: str, kind: ExpertTaskLinkKind, ref_id: str, tool_call_id: str = ""
) -> ExpertTask | None:
    """The user's task this thing is tied to, if any."""
    link = await prisma.models.ExpertTaskLink.prisma().find_first(
        where={
            "kind": kind,
            "refId": ref_id,
            "toolCallId": tool_call_id,
            "Task": {"is": {"userId": user_id}},
        },
        include={"Task": True},
    )
    if link is None or link.Task is None:
        return None
    return ExpertTask.from_db(link.Task)


async def find_tasks_by_approvals(
    user_id: str, cards: list[tuple[str, str]]
) -> list[ExpertTaskApproval]:
    """The user's tasks these approval cards, each a ``(review id, tool call
    id)``, are tied to, in one read. A card no task holds is left out."""
    if not cards:
        return []
    links = await prisma.models.ExpertTaskLink.prisma().find_many(
        where={
            "kind": "approval",
            "OR": [
                {"refId": review_id, "toolCallId": call_id}
                for review_id, call_id in cards
            ],
            "Task": {"is": {"userId": user_id}},
        },
        include={"Task": True},
    )
    return [
        ExpertTaskApproval(
            review_id=link.refId,
            tool_call_id=link.toolCallId,
            task=ExpertTask.from_db(link.Task),
        )
        for link in links
        if link.Task is not None
    ]
