"""Starting tasks from signals, against the real Postgres."""

from collections.abc import AsyncIterator, Sequence

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatMessage as PrismaChatMessage
from prisma.models import ChatSession as PrismaChatSession

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    assistant_row,
    call_row,
    todo_call,
    tool_row,
    user_row,
)
from backend.copilot.tasks.start import ChatRead, open_chat_tasks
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


def _approval(sequence: int) -> list[ChatMessage]:
    return [
        call_row(sequence, "call-send", "send_email", {}),
        tool_row(
            sequence + 1,
            "call-send",
            {
                "type": "approval_required",
                "tool_name": "send_email",
                "reason": "asks first",
                "review_id": "review-1",
            },
        ),
    ]


_SIGNALS = {
    "todo": (
        todo_call(1, "call-todo", ("Find flights", "pending")),
        ExpertTaskOrigin.TODO_LIST,
        None,
    ),
    "routine": (
        [
            call_row(1, "call-r", "schedule_routine", {}),
            tool_row(
                2,
                "call-r",
                {"type": "routine", "routine": {"id": "routine-1", "enabled": True}},
            ),
        ],
        ExpertTaskOrigin.SCHEDULE,
        ("routine", "routine-1"),
    ),
    "followup": (
        [
            call_row(1, "call-f", "schedule_followup", {}),
            tool_row(2, "call-f", {"type": "schedule_created", "schedule_id": "j-1"}),
        ],
        ExpertTaskOrigin.SCHEDULE,
        ("followup", "j-1"),
    ),
    "approval": (_approval(1), ExpertTaskOrigin.WAITING, ("approval", "review-1")),
    "sign-in": (
        [
            call_row(1, "call-run", "run_agent", {}),
            tool_row(2, "call-run", {"type": "need_login", "message": "sign in"}),
        ],
        ExpertTaskOrigin.WAITING,
        None,
    ),
}


@pytest.mark.parametrize("name", sorted(_SIGNALS))
async def test_each_signal_starts_one_task_from_the_message_that_asked(user_id, name):
    rows, origin, link = _SIGNALS[name]
    chat_id = await new_chat(user_id)
    read = await _read(chat_id, [user_row(0, "Plan my week, please"), *rows])

    [task] = await open_chat_tasks(read, [], turn_id="turn-1")

    assert (task.origin, task.status, task.start_message_id, task.start_sequence) == (
        origin,
        ExpertTaskStatus.WORKING,
        "msg-0",
        0,
    )
    assert task.title == "Plan my week, please"
    # Keyed by the turn: a start during the reply makes the same task.
    assert task.origin_ref == "turn:turn-1"
    links = await expert_tasks.list_task_links(task.id, user_id)
    assert [(item.kind, item.ref_id) for item in links] == ([link] if link else [])


async def test_a_question_starts_a_task_while_the_chat_waits_for_the_answer(
    user_id,
):
    chat_id = await new_chat(user_id)
    await chat_db().set_session_pending_question(
        chat_id, user_id, "Which city?", BASE_TIME
    )
    rows = [
        user_row(0, "Book me a table"),
        call_row(1, "call-q", "ask_question", {}),
        tool_row(2, "call-q", {"type": "agent_builder_clarification_needed"}),
    ]

    [task] = await open_chat_tasks(await _read(chat_id, rows), [], turn_id="t")

    assert task.origin == ExpertTaskOrigin.WAITING


async def test_a_plain_chat_starts_nothing(user_id):
    chat_id = await new_chat(user_id)
    rows = [user_row(0, "What's 2 + 2?"), assistant_row(1, "4.")]

    assert await open_chat_tasks(await _read(chat_id, rows), [], turn_id="t") == []
    assert await expert_tasks.list_chat_tasks(chat_id, user_id) == []


async def test_a_run_that_fires_twice_starts_the_task_once(user_id):
    chat_id = await new_chat(user_id)
    read = await _read(
        chat_id, [user_row(0, "Plan it"), *todo_call(1, "call-todo", ("A", "todo"))]
    )

    first = await open_chat_tasks(read, [], turn_id="t")
    second = await open_chat_tasks(read, [], turn_id="t")

    assert [t.id for t in first] == [t.id for t in second]
    assert len(await expert_tasks.list_chat_tasks(chat_id, user_id)) == 1


async def test_a_second_to_do_list_goes_to_the_open_task(user_id):
    chat_id = await new_chat(user_id)
    first_read = await _read(
        chat_id, [user_row(0, "Plan it"), *todo_call(1, "call-a", ("A", "todo"))]
    )
    [task] = await open_chat_tasks(first_read, [], turn_id="t1")
    later = await _read(
        chat_id, [user_row(3, "Add a step"), *todo_call(4, "call-b", ("B", "todo"))]
    )

    after = await open_chat_tasks(later, await _open(chat_id, user_id), turn_id="t2")

    assert [t.id for t in after] == [task.id]
    assert len(await expert_tasks.list_chat_tasks(chat_id, user_id)) == 1


async def test_an_approval_parked_later_joins_the_open_task(user_id):
    chat_id = await new_chat(user_id)
    [task] = await open_chat_tasks(
        await _read(chat_id, [user_row(0, "Go"), *todo_call(1, "a", ("A", "todo"))]),
        [],
        turn_id="t1",
    )

    await open_chat_tasks(
        await _read(chat_id, _approval(3)), await _open(chat_id, user_id), turn_id="t2"
    )

    [link] = await expert_tasks.list_task_links(task.id, user_id)
    assert (link.kind, link.ref_id, link.tool_call_id) == (
        "approval",
        "review-1",
        "call-send",
    )


async def test_work_after_a_finished_task_starts_a_new_one(user_id):
    chat_id = await new_chat(user_id)
    [first] = await open_chat_tasks(
        await _read(chat_id, [user_row(0, "One"), *todo_call(1, "a", ("A", "todo"))]),
        [],
        turn_id="t1",
    )
    await expert_tasks.update_expert_task(
        first.id,
        user_id,
        expected_version=first.version,
        changes=ExpertTaskChanges(status=ExpertTaskStatus.DONE),
        events=[ExpertTaskEventDraft(kind="finished")],
    )

    [second] = await open_chat_tasks(
        await _read(chat_id, [user_row(3, "Two"), *todo_call(4, "b", ("B", "todo"))]),
        await _open(chat_id, user_id),
        turn_id="t2",
    )

    assert second.id != first.id
    assert (second.title, second.start_message_id) == ("Two", "msg-3")


async def test_a_handoff_starts_the_task_in_the_chat_that_now_owns_it(user_id):
    expert_id = await new_expert(user_id)
    parent_id = await new_chat(user_id)
    child_id = await _handed_over_chat(user_id, expert_id, parent_id)
    rows = [
        user_row(0, "Get Scout to write the report"),
        call_row(1, "call-h", "handoff_to_expert", {"prompt": "Write the report"}),
        tool_row(
            2,
            "call-h",
            {
                "type": "mcp_tool_output",
                "status": "transferred",
                "sub_session_id": child_id,
            },
        ),
    ]

    here = await open_chat_tasks(await _read(parent_id, rows), [], turn_id="t")

    assert here == []
    [task] = await expert_tasks.list_chat_tasks(child_id, user_id)
    assert (task.origin, task.expert_id, task.from_session_id, task.title) == (
        ExpertTaskOrigin.HANDOFF,
        expert_id,
        parent_id,
        "Write the report",
    )
    assert task.start_sequence == 0
    assert await expert_tasks.list_pointer_tasks(parent_id, user_id) == [task]


async def test_the_child_chat_finding_its_work_first_starts_the_same_task(user_id):
    expert_id = await new_expert(user_id)
    parent_id = await new_chat(user_id)
    child_id = await _handed_over_chat(user_id, expert_id, parent_id)
    child_rows = [*todo_call(1, "call-c", ("Draft", "doing"))]

    [from_child] = await open_chat_tasks(
        await _read(child_id, child_rows), [], turn_id="child-turn"
    )
    parent_rows = [
        call_row(1, "call-h", "handoff_to_expert", {"prompt": "Write it"}),
        tool_row(
            2,
            "call-h",
            {
                "type": "mcp_tool_output",
                "status": "transferred",
                "sub_session_id": child_id,
            },
        ),
    ]
    await open_chat_tasks(await _read(parent_id, parent_rows), [], turn_id="t")

    assert from_child.origin == ExpertTaskOrigin.HANDOFF
    assert [t.id for t in await expert_tasks.list_chat_tasks(child_id, user_id)] == [
        from_child.id
    ]


@pytest.mark.parametrize("own_expert", [False, True], ids=["Otto's", "an Expert's"])
async def test_a_subtask_thread_leaves_the_task_to_the_chat_that_asked(
    user_id, own_expert
):
    """A ``run_sub_session`` thread keeps its caller's Expert: the caller's
    chat keeps the task, and the thread starts none."""
    expert_id = await new_expert(user_id) if own_expert else None
    parent_id = await new_chat(user_id, expert_id)
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    row = await PrismaChatSession.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            **({"expertId": expert_id} if expert_id else {}),
            "metadata": SafeJson(
                {
                    "delegated_by_session_id": parent_id,
                    "delegated_by_expert_id": expert_id,
                }
            ),
        }
    )
    sent = user_row(0, "Draft it", from_session_id=parent_id, from_expert_id=expert_id)
    rows = [sent, *todo_call(1, "c", ("A", "todo"))]

    started = await open_chat_tasks(await _read(row.id, rows), [], turn_id="t")

    assert started == []
    assert await expert_tasks.list_chat_tasks(row.id, user_id) == []


async def _handed_over_chat(user_id: str, expert_id: str, parent_id: str) -> str:
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    row = await PrismaChatSession.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "expertId": expert_id,
            "metadata": SafeJson(
                {
                    "delegated_by_session_id": parent_id,
                    "handed_off_from_expert_id": "otto",
                }
            ),
        }
    )
    await PrismaChatMessage.prisma().create(
        data={
            "sessionId": row.id,
            "role": "user",
            "content": "[Task handed to you by Otto]\n\nWrite the report",
            "sequence": 0,
        }
    )
    return row.id


def _routine_set_up(*, asked_for: str | None, owner: str | None) -> list[ChatMessage]:
    """The person's yes, a ``schedule_routine`` call that named *asked_for*,
    and the answer that switched on the routine of *owner* (None is the
    account's own, Otto's)."""
    return [
        user_row(0, "Yes, have them do it every Friday"),
        call_row(
            1,
            "call-r",
            "schedule_routine",
            {"expert_id": asked_for} if asked_for else {},
        ),
        tool_row(
            2,
            "call-r",
            {
                "type": "routine",
                "routine": {"id": "routine-1", "enabled": True},
                "expert_id": owner,
            },
        ),
    ]


async def test_a_routine_otto_sets_up_for_an_expert_is_that_expert_s_task(user_id):
    """A weekly summary Otto set up for a teammate showed as Otto's, with
    Otto's face on Every week: the task a routine starts belongs to the
    Expert whose routine runs it, not to the chat that set it up."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    rows = _routine_set_up(asked_for=expert_id, owner=expert_id)

    [task] = await open_chat_tasks(await _read(otto_chat, rows), [], turn_id="t")

    assert (task.origin, task.session_id, task.expert_id) == (
        ExpertTaskOrigin.SCHEDULE,
        otto_chat,
        expert_id,
    )


async def test_otto_s_own_routine_stays_otto_s(user_id):
    otto_chat = await new_chat(user_id)
    rows = _routine_set_up(asked_for=None, owner=None)

    [task] = await open_chat_tasks(await _read(otto_chat, rows), [], turn_id="t")

    assert task.expert_id is None


async def test_the_routine_s_answer_names_the_owner_not_what_the_call_asked(
    user_id,
):
    """The answer is the server's word on whose routine was switched on;
    the call's arguments are only what the model asked for."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    rows = _routine_set_up(asked_for=expert_id, owner=None)

    [task] = await open_chat_tasks(await _read(otto_chat, rows), [], turn_id="t")

    assert task.expert_id is None


@pytest.mark.parametrize("named", [True, False], ids=["named", "not named"])
async def test_a_routine_in_an_expert_s_chat_stays_that_expert_s(user_id, named):
    expert_id = await new_expert(user_id)
    chat_id = await new_chat(user_id, expert_id)
    rows = _routine_set_up(asked_for=None, owner=expert_id if named else None)

    [task] = await open_chat_tasks(await _read(chat_id, rows), [], turn_id="t")

    assert task.expert_id == expert_id
