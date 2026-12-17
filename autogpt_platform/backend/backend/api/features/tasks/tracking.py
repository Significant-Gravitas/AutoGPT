"""Which chat a chat tracked from the tasks API shows as handed out from: the
chat that asked to track it, or, for a chat tracked again after its tracking
was stopped, the chat it was handed out from before. There the task shows as
a pointer again."""

from fastapi import HTTPException
from prisma.enums import ExpertTaskStatus

from backend.data import expert_task_reads, expert_tasks


async def tracking_source(
    user_id: str, session_id: str, given: str | None
) -> str | None:
    """The chat *session_id* shows as handed out from once tracked. A *given*
    one must be another of the user's open chats (422 for the chat itself,
    404 for one that is not theirs or is archived), as must *session_id*."""
    if given == session_id:
        raise HTTPException(status_code=422, detail="A chat can't track itself.")
    wanted = [session_id, *([given] if given else [])]
    chats = await expert_task_reads.get_task_chats(user_id, wanted)
    if any(chats.get(chat) is None or chats[chat].archived for chat in wanted):
        raise HTTPException(status_code=404, detail="Chat not found")
    return given if given is not None else await _stopped_from(user_id, session_id)


async def _stopped_from(user_id: str, session_id: str) -> str | None:
    """The chat the chat's last task was handed out from, when the person
    stopped tracking it and that chat is still theirs and open; None when the
    chat has an open task, which tracking keeps as it is."""
    tasks = await expert_tasks.list_chat_tasks(session_id, user_id)
    if not tasks or any(task.is_open for task in tasks):
        return None
    last = max(tasks, key=lambda task: task.finished_at or task.updated_at)
    source = last.from_session_id
    if last.status != ExpertTaskStatus.CANCELLED or source is None:
        return None
    events = await expert_task_reads.list_close_events(user_id, [last.id])
    reasons = [
        event.data.get("reason")
        for event in events.get(last.id, [])
        if event.kind == "cancelled"
    ]
    if not reasons or reasons[-1] != "untracked":
        return None
    chat = (await expert_task_reads.get_task_chats(user_id, [source])).get(source)
    return source if chat is not None and not chat.archived else None
