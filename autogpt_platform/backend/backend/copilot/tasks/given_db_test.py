"""Work one chat gives another starts its task in the chat it was given to,
against the real Postgres: a delegation's task lives in the teammate's thread,
with a pointer in the chat that asked."""

from collections.abc import AsyncIterator, Sequence

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatSession as PrismaChatSession

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    call_row,
    save_rows,
    todo_call,
    tool_row,
    user_row,
)
from backend.copilot.tasks.given import start_given_work
from backend.copilot.tasks.start import ChatRead, open_chat_tasks
from backend.copilot.tools.expert_delegation import DELEGATED_TASK_KEY
from backend.data import expert_tasks
from backend.data.db_accessors import chat_db
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
)
from backend.data.tenancy import tenancy_for_new_row
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


async def _read(session_id: str, rows: Sequence[ChatMessage]) -> ChatRead:
    session = await chat_db().get_chat_session_metadata(session_id)
    assert session is not None
    return ChatRead(
        session=session,
        rows=list(rows),
        fresh_from=rows[0].sequence or 0,
        last_sequence=rows[-1].sequence or 0,
    )


async def _open(session_id: str, user_id: str) -> list[ExpertTask]:
    return await expert_tasks.list_chat_tasks(session_id, user_id, open_only=True)


def _delegated(sequence: int, thread: str, status: str) -> list[ChatMessage]:
    return [
        call_row(
            sequence,
            "call-d",
            "delegate_to_expert",
            {"expert_id": "scout", "prompt": "Check the numbers"},
        ),
        tool_row(
            sequence + 1,
            "call-d",
            {"type": "mcp_tool_output", "status": status, "sub_session_id": thread},
        ),
    ]


def _sent(sequence: int, from_id: str, work: str = "Check the numbers") -> ChatMessage:
    """The row a delegation sends to the teammate's thread."""
    return user_row(
        sequence,
        "[Delegated task from Otto, a teammate on this user's team — not the "
        "user. They cannot see your thread, so report the outcome in your final "
        f"message.]\n\n{work}",
        from_session_id=from_id,
        from_expert_id=None,
        from_expert_name="Otto",
        **{DELEGATED_TASK_KEY: f"task-{sequence}"},
    )


def _noted(sequence: int, from_id: str) -> ChatMessage:
    """A note ``message_session`` sends between the chats: the same sender,
    and no delegated task."""
    return user_row(
        sequence,
        "[Message from Otto]\n\nThe numbers are in the shared sheet.",
        from_session_id=from_id,
        from_expert_id=None,
        from_expert_name="Otto",
    )


async def _teammate_thread(
    user_id: str, expert_id: str, from_id: str, *, sent: bool = True
) -> str:
    """A thread *from_id* (Otto's chat) delegated to *expert_id*, with the
    work it sent as its first row unless *sent* is False."""
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    row = await PrismaChatSession.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "expertId": expert_id,
            "metadata": SafeJson(
                {"delegated_by_session_id": from_id, "delegated_by_expert_id": None}
            ),
        }
    )
    if sent:
        await save_rows(row.id, [_sent(0, from_id)])
    return row.id


async def _close(task: ExpertTask, user_id: str, status: ExpertTaskStatus) -> None:
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(status=status),
        events=[ExpertTaskEventDraft(kind="finished")],
    )


@pytest.mark.parametrize("status", ["running", "queued", "unconfirmed", "completed"])
async def test_a_delegation_starts_the_task_in_the_teammates_thread(user_id, status):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    rows = [
        user_row(0, "Ask Scout to check the numbers"),
        *_delegated(1, thread, status),
    ]

    here = await open_chat_tasks(await _read(otto_chat, rows), [], turn_id="t")

    assert here == []
    assert await expert_tasks.list_chat_tasks(otto_chat, user_id) == []
    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert (task.origin, task.expert_id, task.from_session_id, task.title) == (
        ExpertTaskOrigin.HANDOFF,
        expert_id,
        otto_chat,
        "Check the numbers",
    )
    assert (task.origin_ref, task.start_sequence) == (f"handoff:{otto_chat}", 0)
    assert await expert_tasks.list_pointer_tasks(otto_chat, user_id) == [task]


async def test_a_delegation_to_a_thread_this_chat_did_not_open_starts_nothing(
    user_id,
):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    elsewhere = await _teammate_thread(user_id, expert_id, await new_chat(user_id))
    rows = [user_row(0, "Check it"), *_delegated(1, elsewhere, "running")]

    await open_chat_tasks(await _read(otto_chat, rows), [], turn_id="t")

    assert await expert_tasks.list_chat_tasks(elsewhere, user_id) == []


async def test_the_work_given_starts_its_task_before_the_thread_has_a_row(user_id):
    """The tool starts the task as it sends the work, before the thread saves
    the row; the thread's keeper then gives it that row as its start."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat, sent=False)

    task = await start_given_work(
        user_id,
        from_session_id=otto_chat,
        child_session_id=thread,
        prompt="Check the numbers",
        turn_id="otto-turn",
    )

    assert task is not None
    assert (task.origin, task.status, task.from_session_id, task.expert_id) == (
        ExpertTaskOrigin.HANDOFF,
        ExpertTaskStatus.WORKING,
        otto_chat,
        expert_id,
    )
    assert (task.title, task.origin_ref, task.start_message_id) == (
        "Check the numbers",
        f"handoff:{otto_chat}",
        None,
    )
    rows = [_sent(0, otto_chat), assistant_row(1, "On it.")]
    await save_rows(thread, rows)

    after = await open_chat_tasks(
        await _read(thread, rows), await _open(thread, user_id), turn_id="child"
    )

    assert [t.id for t in after] == [task.id]
    assert (after[0].start_message_id, after[0].start_sequence) == (
        f"{thread}:msg-0",
        0,
    )


async def test_the_tool_and_both_keepers_start_one_task(user_id):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    given = await start_given_work(
        user_id,
        from_session_id=otto_chat,
        child_session_id=thread,
        prompt="Check the numbers",
        turn_id="otto-turn",
    )
    assert given is not None

    in_thread = await open_chat_tasks(
        await _read(thread, [_sent(0, otto_chat), assistant_row(1, "Checked.")]),
        [],
        turn_id="child",
    )
    rows = [user_row(0, "Check it"), *_delegated(1, thread, "completed")]
    await open_chat_tasks(await _read(otto_chat, rows), [], turn_id="otto-turn")

    assert [t.id for t in in_thread] == [given.id]
    assert [t.id for t in await expert_tasks.list_chat_tasks(thread, user_id)] == [
        given.id
    ]


async def test_a_teammate_thread_with_no_task_starts_the_work_another_chat_sent(
    user_id,
):
    """The tool's start and the asking chat's keeper can both miss (a time
    limit, an error): the thread's keeper then starts the work's task, under
    the same key, even with no to-do list or question."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    rows = [_sent(0, otto_chat), assistant_row(1, "The numbers check out.")]

    [task] = await open_chat_tasks(await _read(thread, rows), [], turn_id="child")

    assert (task.origin, task.from_session_id, task.origin_ref) == (
        ExpertTaskOrigin.HANDOFF,
        otto_chat,
        f"handoff:{otto_chat}",
    )
    assert (task.title, task.start_sequence) == ("Check the numbers", 0)


async def test_a_to_do_list_in_a_teammate_thread_is_the_work_it_was_given(user_id):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    rows = [_sent(0, otto_chat), *todo_call(1, "todo-1", ("Read the sheet", "doing"))]

    [task] = await open_chat_tasks(await _read(thread, rows), [], turn_id="child")

    assert (task.origin, task.from_session_id, task.origin_ref) == (
        ExpertTaskOrigin.HANDOFF,
        otto_chat,
        f"handoff:{otto_chat}",
    )
    assert task.title == "Check the numbers"
    assert [step.name for step in task.steps] == ["Read the sheet"]


async def test_later_work_sent_to_the_thread_starts_a_task_of_its_own(user_id):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    [first] = await open_chat_tasks(
        await _read(thread, [_sent(0, otto_chat), assistant_row(1, "Done.")]),
        [],
        turn_id="child-1",
    )
    await _close(first, user_id, ExpertTaskStatus.DONE)
    later = [_sent(4, otto_chat, "Now check the totals"), assistant_row(5, "Done.")]

    [second] = await open_chat_tasks(
        await _read(thread, later), await _open(thread, user_id), turn_id="child-2"
    )

    assert second.id != first.id
    assert (second.origin_ref, second.from_session_id) == (
        f"handoff:{otto_chat}:4",
        otto_chat,
    )
    assert (second.title, second.start_sequence) == ("Now check the totals", 4)


async def test_work_whose_task_was_stopped_is_not_started_again(user_id):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    given = await start_given_work(
        user_id,
        from_session_id=otto_chat,
        child_session_id=thread,
        prompt="Check the numbers",
        turn_id="otto-turn",
    )
    assert given is not None
    await _close(given, user_id, ExpertTaskStatus.CANCELLED)
    rows = [_sent(0, otto_chat), assistant_row(1, "Checked.")]

    started = await open_chat_tasks(await _read(thread, rows), [], turn_id="child")

    assert started == []
    assert len(await expert_tasks.list_chat_tasks(thread, user_id)) == 1


async def test_work_typed_in_a_teammate_thread_is_a_task_of_its_own(user_id):
    """The person can write in the thread too: what they ask there is their
    own task, with no pointer in the chat that delegated earlier work."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    rows = [user_row(4, "Also plan the dinner"), *todo_call(5, "t", ("Book", "todo"))]

    [task] = await open_chat_tasks(await _read(thread, rows), [], turn_id="child")

    assert (task.origin, task.from_session_id, task.title) == (
        ExpertTaskOrigin.TODO_LIST,
        None,
        "Also plan the dinner",
    )


async def test_rows_sent_from_a_chat_that_did_not_open_the_thread_start_nothing(
    user_id,
):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    rows = [_sent(4, await new_chat(user_id)), assistant_row(5, "Noted.")]

    assert await open_chat_tasks(await _read(thread, rows), [], turn_id="c") == []


async def test_a_note_sent_between_the_chats_starts_no_task(user_id):
    """Only a delegation hands work over; a note from the chat that opened the
    thread is something to know, not a task of the teammate's."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat, sent=False)
    rows = [_noted(4, otto_chat), assistant_row(5, "Noted.")]

    assert await open_chat_tasks(await _read(thread, rows), [], turn_id="c") == []
    assert await expert_tasks.list_chat_tasks(thread, user_id) == []


async def test_a_to_do_list_after_a_note_is_a_task_of_its_own(user_id):
    """The list is the teammate's own work, not work the note gave."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat, sent=False)
    rows = [_noted(4, otto_chat), *todo_call(5, "t", ("Read the sheet", "doing"))]

    [task] = await open_chat_tasks(await _read(thread, rows), [], turn_id="c")

    assert (task.origin, task.from_session_id) == (ExpertTaskOrigin.TODO_LIST, None)
