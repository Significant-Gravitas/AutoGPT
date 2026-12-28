"""Work one chat gives another: its task lives in the chat it was given to.

A handoff (``handoff_to_expert``) hands work over for good; a delegation
(``delegate_to_expert``, and a new hire's first task) gives it to a teammate's
thread, which reports back in its final message. Either way the work is the
receiving Expert's task, in the chat that received it, with
``from_session_id`` naming the chat that gave it, so that chat shows a pointer
to it (``list_pointer_tasks``) and Home shows the Expert working.

Three writers start the same task, and the key makes them find each other
(``signals.handoff_ref``): the first work a chat gives a thread is keyed by
the giving chat alone, which the giving side knows before the thread has a
row; later work sent to the same thread is keyed by the row that brought it,
which only the thread knows.

- The delegation tool, as it sends work to a thread it opened
  (``early.start_given_work_soon``), and the giving chat's keeper and start
  during the reply, from the tool's answer (``start_given_work``).
- The receiving chat's keeper and start during the reply, from a signal whose
  start row is the work another chat sent (``given_draft``).
- The receiving chat's keeper with no signal at all: a fresh row another
  chat sent, and no task open (``start_sent_work``).

A subtask thread (``run_sub_session``) starts none of these: the chat that
started it keeps the task.
"""

from collections.abc import Sequence

from prisma.enums import ExpertTaskOrigin

from backend.copilot.model import ChatMessage, ChatSessionInfo
from backend.copilot.tasks.delegation import is_teammate_thread, works_for_another_chat
from backend.copilot.tasks.opening import first_typed_row, work_text
from backend.copilot.tasks.signals import handoff_ref
from backend.copilot.tasks.titles import create_titled
from backend.copilot.tasks.words import fallback_title
from backend.copilot.tools.expert_delegation import DELEGATED_TASK_KEY
from backend.data.db_accessors import chat_db, expert_tasks_db
from backend.data.expert_task_models import ExpertTask, ExpertTaskDraft

# The user-row metadata key naming the chat that sent the work
# (``tools.expert_delegation.sent_from_metadata``).
_SENT_FROM_KEY = "from_session_id"


async def start_given_work(
    user_id: str,
    *,
    from_session_id: str,
    child_session_id: str,
    prompt: str,
    turn_id: str | None,
) -> ExpertTask | None:
    """Start, or find, the task of the first work *from_session_id* gave
    *child_session_id*: a chat of the user's that the giving chat opened.
    Its start is the chat's first typed row, once that is saved."""
    child = await chat_db().get_chat_session_metadata(child_session_id)
    if child is None or child.user_id != user_id:
        return None
    if child.metadata.delegated_by_session_id != from_session_id:
        return None
    first = await first_typed_row(child_session_id, user_id)
    work = prompt.strip() or (work_text(first) if first else "")
    draft = ExpertTaskDraft(
        user_id=user_id,
        session_id=child_session_id,
        origin=ExpertTaskOrigin.HANDOFF,
        origin_ref=handoff_ref(from_session_id),
        title=fallback_title([], work),
        expert_id=child.expert_id,
        from_session_id=from_session_id,
        start_message_id=first.id if first else None,
        start_sequence=first.sequence if first else None,
        turn_id=turn_id,
    )
    return await create_titled(
        draft, ask=work, create=expert_tasks_db().create_expert_task
    )


async def given_draft(
    session: ChatSessionInfo, draft: ExpertTaskDraft, start: ChatMessage | None
) -> ExpertTaskDraft | None:
    """*draft*, the task a signal starts in *session*, as the work another
    chat gave it, when it is that: in a handed-over chat the first task is
    the handed-over work; in a teammate's thread, a task whose start row is
    saved work the delegating chat sent. None for any other task."""
    metadata = session.metadata
    from_id = metadata.delegated_by_session_id
    if not from_id:
        return None
    if metadata.handed_off_from_expert_id:
        first = await first_typed_row(draft.session_id, draft.user_id) or start
        given = _as_given(draft, from_id, handoff_ref(from_id), first)
        if first is None:
            return given
        # The work as sent, not the note in front of it.
        title = fallback_title(draft.steps, work_text(first))
        return given.model_copy(update={"title": title})
    if start is None or start.sequence is None or not _teammates_work(session, start):
        return None
    title = fallback_title(draft.steps, work_text(start))
    key = await _work_ref(draft, from_id, start.sequence)
    return _as_given(draft, from_id, key, start).model_copy(update={"title": title})


def work_row_unsaved(session: ChatSessionInfo, start: ChatMessage | None) -> bool:
    """Whether *start*, the row a task in *session* would start from, is
    work the delegating chat sent that is not saved yet (the turn's own
    message, during the reply): its key is unknown, so nothing starts now,
    and the keeper keys it from the saved row after the turn."""
    return (
        start is not None and start.sequence is None and _teammates_work(session, start)
    )


async def start_sent_work(
    session: ChatSessionInfo,
    fresh_rows: Sequence[ChatMessage],
    *,
    read_from: int,
    turn_id: str | None,
) -> ExpertTask | None:
    """With no signal and no open task, the task of the newest work another
    chat sent a handed-over chat or a teammate's thread in *fresh_rows*, so
    work that starts nothing else is still a task. A task of that work that
    has closed (stopped, say) is never started again."""
    from_id = session.metadata.delegated_by_session_id
    if not from_id or works_for_another_chat(session):
        return None
    sent = [row for row in fresh_rows if _given_work(session, row, from_id)]
    if not sent:
        return None
    work = sent[-1]
    draft = ExpertTaskDraft(
        user_id=session.user_id,
        session_id=session.session_id,
        origin=ExpertTaskOrigin.HANDOFF,
        origin_ref=handoff_ref(from_id),
        title=fallback_title([], work_text(work)),
        expert_id=session.expert_id,
        last_sequence=max(0, read_from - 1),
        turn_id=turn_id,
    )
    given = await given_draft(session, draft, work)
    if given is None:
        return None
    task = await create_titled(
        given, ask=work_text(work), create=expert_tasks_db().create_expert_task
    )
    return task if task.is_open else None


def sent_from(row: ChatMessage, from_session_id: str) -> bool:
    """Whether *row* is work *from_session_id* sent to this chat: the user row
    a handoff or a delegation writes, stamped with the chat it came from."""
    return (
        row.role == "user"
        and (row.metadata or {}).get(_SENT_FROM_KEY) == from_session_id
    )


def sent_from_another_chat(row: ChatMessage) -> bool:
    """Whether *row* is work another chat sent, whichever chat it was."""
    return row.role == "user" and bool((row.metadata or {}).get(_SENT_FROM_KEY))


def _teammates_work(session: ChatSessionInfo, row: ChatMessage) -> bool:
    """Whether *row* is work the delegating chat sent a teammate's thread."""
    from_id = session.metadata.delegated_by_session_id
    if not from_id:
        return False
    return is_teammate_thread(session) and _given_work(session, row, from_id)


def _given_work(session: ChatSessionInfo, row: ChatMessage, from_id: str) -> bool:
    """Whether *row* is work *from_id* gave *session*. In a teammate's thread
    only a delegation's row hands work over (``DELEGATED_TASK_KEY``); a note
    ``message_session`` sent between the chats carries the same sender but is
    no task."""
    if not sent_from(row, from_id):
        return False
    return not is_teammate_thread(session) or bool(
        (row.metadata or {}).get(DELEGATED_TASK_KEY)
    )


async def _work_ref(draft: ExpertTaskDraft, from_id: str, at: int) -> str:
    """The key of the work whose row is at *at*: the giving chat's alone for
    the thread's first typed row, the row's own for later work."""
    if at == 0:
        return handoff_ref(from_id)
    first = await first_typed_row(draft.session_id, draft.user_id)
    if first is not None and first.sequence == at:
        return handoff_ref(from_id)
    return handoff_ref(from_id, at=at)


def _as_given(
    draft: ExpertTaskDraft, from_id: str, key: str, start: ChatMessage | None
) -> ExpertTaskDraft:
    return draft.model_copy(
        update={
            "origin": ExpertTaskOrigin.HANDOFF,
            "origin_ref": key,
            "from_session_id": from_id,
            "start_message_id": start.id if start else draft.start_message_id,
            "start_sequence": start.sequence if start else draft.start_sequence,
        }
    )
