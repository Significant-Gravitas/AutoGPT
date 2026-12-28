"""The questions behind Home's question cards, where the chat's stored ask
cannot say them: an Expert's opening question card stores none, and several
questions asked together are stored joined. Read only for those chats; a
failed read costs the headline its question, never the page."""

import logging
from collections.abc import Sequence

from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.level1 import QUESTION
from backend.data import expert_task_questions
from backend.data.expert_task_models import ExpertTask
from backend.data.expert_task_reads import TaskChat
from backend.data.expert_task_scope import TaskScope

logger = logging.getLogger(__name__)

_LOG_ID_CHARS = 12
_JOINED = "; "
"""How ``ask_question`` stores several questions as one."""


async def with_asked_questions(
    user_id: str,
    tasks: Sequence[ExpertTask],
    chats: dict[str, TaskChat],
    scope: TaskScope | None = None,
) -> dict[str, TaskChat]:
    """*chats*, with the questions each asked filled in where a task waits
    on its answer and the stored ask cannot say them (read only in *scope*,
    when given); the others as read."""
    unclear = sorted(
        {
            task.session_id
            for task in tasks
            if task.status == ExpertTaskStatus.NEEDS_YOU
            and task.waiting_on == QUESTION
            and (chat := chats.get(task.session_id)) is not None
            and (chat.question is None or _JOINED in chat.question)
        }
    )
    if not unclear:
        return chats
    try:
        asked = await expert_task_questions.get_asked_questions(user_id, unclear, scope)
    except Exception:
        logger.warning(
            f"Tasks could not load the questions asked for {user_id[:_LOG_ID_CHARS]}"
        )
        return chats
    return {
        session_id: (
            chat.model_copy(update={"questions": asked[session_id]})
            if session_id in asked
            else chat
        )
        for session_id, chat in chats.items()
    }
