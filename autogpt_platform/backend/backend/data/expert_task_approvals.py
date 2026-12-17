"""The tasks approval cards are tied to, read for the task events: which
task an answered card belongs to (``copilot/tasks/answer_analytics``).
Served from ``expert_tasks`` with the other task functions."""

import prisma.models

from backend.data.expert_task_approval_models import AnsweredCard, ExpertTaskApproval
from backend.data.expert_task_links import approval_where, card_holder
from backend.data.expert_task_models import ExpertTask


async def find_tasks_by_approvals(
    user_id: str, cards: list[AnsweredCard]
) -> list[ExpertTaskApproval]:
    """The user's tasks these answered approval cards are tied to, in one
    read, each card's as ``find_task_by_link`` finds it: a card that names a
    call by that call's link; one that names none (an MCP tool's, linked
    under the chat's call id) by the link Home and the email show it on, the
    first still waiting made since it was parked, so a task that held an
    earlier park of its review id is not counted. A card no task holds is
    left out."""
    if not cards:
        return []
    rows = await prisma.models.ExpertTaskLink.prisma().find_many(
        where={
            "OR": [
                approval_where(card.review_id, card.tool_call_id, card.parked_at)
                for card in cards
            ],
            "Task": {"is": {"userId": user_id}},
        },
        include={"Task": True},
        order={"createdAt": "asc"},
    )
    found: list[ExpertTaskApproval] = []
    for card in cards:
        held = [row for row in rows if row.refId == card.review_id]
        holder = card_holder(held, card.parked_at) if held else None
        if holder is not None and holder.Task is not None:
            found.append(
                ExpertTaskApproval(
                    review_id=card.review_id,
                    tool_call_id=card.tool_call_id,
                    link_id=holder.id,
                    task=ExpertTask.from_db(holder.Task),
                )
            )
    return found
