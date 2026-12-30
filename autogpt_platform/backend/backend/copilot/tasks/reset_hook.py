"""What an Expert reset does to its tasks."""

import prisma.models

from backend.copilot.tasks.gating import run_task_hook
from backend.data.db_accessors import expert_tasks_db


async def cancel_reset_tasks(user_id: str, expert_id: str) -> int:
    """Cancel the open tasks of the expert's archived chats, while tasks are
    on for the user. Best effort, and it never fails the reset: a reader
    treats an archived chat's open task as cancelled anyway, and the task
    keeper cancels it on the chat's next run."""

    async def cancel() -> int:
        archived = await prisma.models.ChatSession.prisma().find_many(
            where={
                "userId": user_id,
                "expertId": expert_id,
                "archivedAt": {"not": None},
            }
        )
        return await expert_tasks_db().cancel_chat_tasks(
            user_id, [chat.id for chat in archived], "expert_reset"
        )

    return await run_task_hook(user_id, cancel, default=0)
