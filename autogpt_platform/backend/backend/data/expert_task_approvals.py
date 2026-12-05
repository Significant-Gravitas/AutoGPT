"""The tasks approval cards are tied to, read for the task events: which
task an answered card belongs to (``copilot/tasks/answer_analytics``).
Served from ``expert_tasks`` with the other task functions."""

import prisma.models

from backend.data.expert_task_models import ExpertTask, ExpertTaskApproval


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
