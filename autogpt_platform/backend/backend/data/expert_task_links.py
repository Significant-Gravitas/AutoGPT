"""Storage for what a task is tied to: an approval card, a routine, a
follow-up schedule, a background chat or a child chat.

Links are soft references (approvals are consumed and their ids reused), keyed
by ``(kind, ref_id, tool_call_id)`` so each thing belongs to one task. Every
function takes the owner's user id and matches on it through the task.
"""

from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

import prisma.models
from prisma.errors import UniqueViolationError

from backend.data.db import transaction
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskLink,
    ExpertTaskLinkDraft,
    ExpertTaskLinkKind,
)
from backend.util.json import SafeJson


def holds_call(link: ExpertTaskLink, review_id: str, tool_call_id: str) -> bool:
    """Whether *link* is the approval of this review and parked call. Review
    ids repeat across parks, so a link or an answer that names a call holds
    only that call; one that names none (an older row) holds the review."""
    if link.kind != "approval" or link.ref_id != review_id:
        return False
    return not (
        link.tool_call_id and tool_call_id and link.tool_call_id != tool_call_id
    )


def waits_on_card(link: ExpertTaskLink, payload: Any) -> bool:
    """Whether *link* still waits on the WAITING card stored under its review
    id, whose payload is *payload*: the link has no answer yet, and the card
    was parked for the link's call. Home, the email and level 1 all read a
    card as waiting this way."""
    if link.state not in (None, "waiting"):
        return False
    call_id = payload.get("tool_call_id") if isinstance(payload, dict) else None
    return holds_call(link, link.ref_id, call_id if isinstance(call_id, str) else "")


def card_links(
    links: Iterable[ExpertTaskLink], payloads: Mapping[str, Any]
) -> list[ExpertTaskLink]:
    """The links of *links* that wait on a card, one per card, oldest first:
    *payloads* holds the payload of each WAITING card by review id. A card
    that names no call (an MCP tool's) is held by every link of its review
    id: the same call proposed again while it waits returns the same card,
    and each proposal is linked on its own. It is one card all the same, so
    it counts once, by its first link. Home, the email and level 1 all count
    cards this way."""
    held: dict[str, ExpertTaskLink] = {}
    for link in links:
        if link.ref_id in held or link.ref_id not in payloads:
            continue
        if waits_on_card(link, payloads[link.ref_id]):
            held[link.ref_id] = link
    return list(held.values())


async def link_task(task_id: str, user_id: str, link: ExpertTaskLinkDraft) -> bool:
    """Tie the task to *link*. True once the link is this task's, made now or
    before; False when the task is not the user's or the link is another
    task's.

    A new link marks the task changed (its ``updatedAt``, not its version):
    a card appears on its task when it is linked, and Otto's task email reads
    only tasks changed since its lookback, so a card must not depend on the
    keeper's later write of the task, which can be lost."""
    task = await prisma.models.ExpertTask.prisma().find_first(
        where={"id": task_id, "userId": user_id}
    )
    if task is None:
        return False
    try:
        async with transaction() as tx:
            await prisma.models.ExpertTaskLink.prisma(tx).create(
                data={
                    "taskId": task_id,
                    "kind": link.kind,
                    "refId": link.ref_id,
                    "toolCallId": link.tool_call_id,
                    "state": link.state,
                    "data": SafeJson(link.data),
                }
            )
            await prisma.models.ExpertTask.prisma(tx).update_many(
                where={"id": task_id, "userId": user_id},
                data={"updatedAt": datetime.now(UTC)},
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
