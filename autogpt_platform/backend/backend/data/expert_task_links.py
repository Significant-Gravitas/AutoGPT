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
import prisma.types
from prisma.enums import ReviewStatus
from prisma.errors import UniqueViolationError
from pydantic import BaseModel

from backend.data.db import transaction
from backend.data.expert_task_models import (
    OPEN_STATUSES,
    ExpertTask,
    ExpertTaskLink,
    ExpertTaskLinkDraft,
    ExpertTaskLinkKind,
)
from backend.util.json import SafeJson

_WAITING: list[prisma.types.ExpertTaskLinkWhereInput] = [
    {"state": None},
    {"state": "waiting"},
]
_OPEN = sorted(OPEN_STATUSES)


class WaitingCard(BaseModel):
    """An approval card still waiting, as the links that hold it read it."""

    payload: Any = None
    parked_at: datetime | None = None
    """When the card was parked: its review row was written."""


def holds_call(link: ExpertTaskLink, review_id: str, tool_call_id: str) -> bool:
    """Whether *link* is the approval of this review and parked call. Review
    ids repeat across parks, so a link or an answer that names a call holds
    only that call; one that names none (an older row) holds the review."""
    if link.kind != "approval" or link.ref_id != review_id:
        return False
    return not (
        link.tool_call_id and tool_call_id and link.tool_call_id != tool_call_id
    )


def answers_link(
    link: ExpertTaskLink, review_id: str, tool_call_id: str, answered_at: int
) -> bool:
    """Whether an answer to *review_id* naming *tool_call_id*, at chat
    sequence *answered_at*, answers *link*. One that names a call answers
    that call's link. One that names none answers the card its review id
    parked last before it: each link of that id still waiting whose call was
    proposed before the answer (``proposed_before``). A link of an earlier
    park was answered then; one proposed after holds the card parked again."""
    if not holds_call(link, review_id, tool_call_id):
        return False
    if tool_call_id:
        return True
    return link.state in (None, "waiting") and proposed_before(link, answered_at)


def proposed_before(
    link: ExpertTaskLink, answered_at: int, parked_at: datetime | None = None
) -> bool:
    """Whether *link*'s call was proposed before the answer at chat sequence
    *answered_at*; with no sequence on either, whether the link was made
    before its card was parked again (*parked_at*)."""
    proposed = link.data.get("sequence")
    if isinstance(proposed, int) and answered_at:
        return proposed < answered_at
    return parked_at is None or link.created_at < parked_at


def waits_on_card(link: ExpertTaskLink, payload: Any) -> bool:
    """Whether *link* still waits on the WAITING card stored under its review
    id, whose payload is *payload*: the link has no answer yet, and the card
    was parked for the link's call. Home, the email and level 1 all read a
    card as waiting this way."""
    if link.state not in (None, "waiting"):
        return False
    return holds_call(link, link.ref_id, _call_of(payload))


def card_links(
    links: Iterable[ExpertTaskLink], cards: Mapping[str, WaitingCard]
) -> list[ExpertTaskLink]:
    """The links of *links* that wait on a card, one per card: *cards* holds
    each WAITING card by review id. A card that names no call (an MCP
    tool's) is held by every link of its review id: the same call proposed
    again while it waits returns the same card, and each proposal is linked
    on its own. It is one card all the same, so it counts once, by its first
    link made since it was parked (a link made before is an earlier park's,
    answered), else its first. Home, the email and level 1 all count cards
    this way."""
    held: dict[str, list[ExpertTaskLink]] = {}
    for link in links:
        card = cards.get(link.ref_id)
        if card is not None and waits_on_card(link, card.payload):
            held.setdefault(link.ref_id, []).append(link)
    return [_first_since(found, cards[ref].parked_at) for ref, found in held.items()]


async def link_task(task_id: str, user_id: str, link: ExpertTaskLinkDraft) -> bool:
    """Tie the task to *link*. True once the link is this task's, made now or
    before; False when the task is not the user's or the link is another
    task's, or the card is: an approval naming no call that another open
    task linked since it was parked (``_held_by_another_task``).

    A new link marks the task changed (its ``updatedAt``, not its version):
    a card appears on its task when it is linked, and Otto's task email reads
    only tasks changed since its lookback, so a card must not depend on the
    keeper's later write of the task, which can be lost."""
    task = await prisma.models.ExpertTask.prisma().find_first(
        where={"id": task_id, "userId": user_id}
    )
    if task is None:
        return False
    if link.kind == "approval" and await _held_by_another_task(task, link.ref_id):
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
    answered_at: int = 0,
) -> bool:
    """Set a link's state (and replace its data when given). False when no
    such link of the user's task exists. An answer that names no call, at
    chat sequence *answered_at*, answers the card its review id parked last
    before it: each of the task's links of that id still waiting whose call
    was proposed before the answer (``answers_link``)."""
    changes: prisma.types.ExpertTaskLinkUpdateManyMutationInput = {"state": state}
    if data is not None:
        changes["data"] = SafeJson(data)
    where: prisma.types.ExpertTaskLinkWhereInput = {
        "taskId": task_id,
        "kind": kind,
        "refId": ref_id,
        "Task": {"is": {"userId": user_id}},
    }
    if kind == "approval" and not tool_call_id:
        where["id"] = {"in": await _answered(task_id, user_id, ref_id, answered_at)}
    else:
        where["toolCallId"] = tool_call_id
    written = await prisma.models.ExpertTaskLink.prisma().update_many(
        where=where, data=changes
    )
    return written > 0


async def list_task_links(task_id: str, user_id: str) -> list[ExpertTaskLink]:
    rows = await prisma.models.ExpertTaskLink.prisma().find_many(
        where={"taskId": task_id, "Task": {"is": {"userId": user_id}}},
        order={"createdAt": "asc"},
    )
    return [ExpertTaskLink.from_db(row) for row in rows]


async def find_task_by_link(
    user_id: str,
    kind: ExpertTaskLinkKind,
    ref_id: str,
    tool_call_id: str = "",
    *,
    parked_at: datetime | None = None,
) -> ExpertTask | None:
    """The user's task this thing is tied to, if any. An approval that names
    no call (an MCP tool's card, or its answer) is tied by any link of its
    review id, as ``holds_call`` reads it. Given *parked_at*, it is a card
    still waiting, parked then, and its task is the one ``card_links`` gives
    it: the first link still waiting made since it was parked, else the
    first still waiting."""
    where: prisma.types.ExpertTaskLinkWhereInput = (
        approval_where(ref_id, tool_call_id, parked_at)
        if kind == "approval"
        else {"kind": kind, "refId": ref_id, "toolCallId": tool_call_id}
    )
    where["Task"] = {"is": {"userId": user_id}}
    rows = await prisma.models.ExpertTaskLink.prisma().find_many(
        where=where, include={"Task": True}, order={"createdAt": "asc"}
    )
    if not rows:
        return None
    task = card_holder(rows, parked_at).Task
    return ExpertTask.from_db(task) if task is not None else None


def approval_where(
    review_id: str, tool_call_id: str, parked_at: datetime | None
) -> prisma.types.ExpertTaskLinkWhereInput:
    """The approval links that may hold the card of *review_id* naming
    *tool_call_id*: that call's link. A card that names none (an MCP tool's)
    may be held by any link of its review id, as ``holds_call`` reads it;
    given when it was parked (*parked_at*), by one still waiting."""
    where: prisma.types.ExpertTaskLinkWhereInput = {
        "kind": "approval",
        "refId": review_id,
    }
    if tool_call_id:
        where["toolCallId"] = tool_call_id
    elif parked_at is not None:
        where["OR"] = _WAITING
    return where


def card_holder(
    rows: list[prisma.models.ExpertTaskLink], parked_at: datetime | None
) -> prisma.models.ExpertTaskLink:
    """Of *rows*, oldest first, the links ``approval_where`` gives for one
    card, the one that holds it: the first made since the card was parked,
    else the first, as ``card_links`` counts it."""
    since = [row for row in rows if parked_at is None or row.createdAt >= parked_at]
    return (since or rows)[0]


async def _answered(
    task_id: str, user_id: str, review_id: str, answered_at: int
) -> list[str]:
    """The task's links an answer naming no call at *answered_at* answers."""
    rows = await prisma.models.ExpertTaskLink.prisma().find_many(
        where={
            "taskId": task_id,
            "kind": "approval",
            "refId": review_id,
            "OR": _WAITING,
            "Task": {"is": {"userId": user_id}},
        }
    )
    parked = await _parked_at(review_id, user_id)
    links = [ExpertTaskLink.from_db(row) for row in rows]
    return [link.id for link in links if proposed_before(link, answered_at, parked)]


def _call_of(payload: Any) -> str:
    """The parked call a card's payload names; "" when it names none."""
    call_id = payload.get("tool_call_id") if isinstance(payload, dict) else None
    return call_id if isinstance(call_id, str) else ""


def _first_since(
    links: list[ExpertTaskLink], parked_at: datetime | None
) -> ExpertTaskLink:
    since = [link for link in links if parked_at and link.created_at >= parked_at]
    return min(since or links, key=lambda link: link.created_at)


async def _parked_at(review_id: str, user_id: str) -> datetime | None:
    """When the user's card under *review_id* was parked, while it waits."""
    review = await _waiting_review(review_id, user_id)
    return review.createdAt if review is not None else None


async def _held_by_another_task(task: prisma.models.ExpertTask, review_id: str) -> bool:
    """Whether another open task of the user's holds the card waiting under
    *review_id*, one that names no call: it linked the card since it was
    parked. The same call proposed again while the card waits returns this
    card, so it stays that task's, never a second's too."""
    review = await _waiting_review(review_id, task.userId)
    if review is None or _call_of(review.payload):
        return False
    other = await prisma.models.ExpertTaskLink.prisma().find_first(
        where={
            "kind": "approval",
            "refId": review_id,
            "taskId": {"not": task.id},
            "createdAt": {"gte": review.createdAt},
            "OR": _WAITING,
            "Task": {"is": {"userId": task.userId, "status": {"in": _OPEN}}},
        }
    )
    return other is not None


async def _waiting_review(
    review_id: str, user_id: str
) -> prisma.models.PendingHumanReview | None:
    review = await prisma.models.PendingHumanReview.prisma().find_unique(
        where={"nodeExecId": review_id}
    )
    if review is None or review.userId != user_id:
        return None
    return review if review.status == ReviewStatus.WAITING else None
