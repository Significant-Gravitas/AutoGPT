"""``data.expert_tasks`` against the real Postgres: the task record."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus
from prisma.models import Expert, ExpertTask, ExpertTaskEvent

from backend.data import expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    task_draft,
    task_user,
)
from backend.data.expert_task_models import (
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskResult,
    ExpertTaskStep,
)
from backend.util.exceptions import NotAuthorizedError

pytestmark = pytest.mark.asyncio(loop_scope="session")

_BARRIER_TIMEOUT_SECONDS = 10


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest_asyncio.fixture(loop_scope="session")
async def other_user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest_asyncio.fixture(loop_scope="session")
async def chat_id(user_id: str) -> str:
    return await new_chat(user_id)


async def test_a_new_task_is_saved_with_its_created_event(user_id, chat_id):
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat_id, start_sequence=3, turn_id="turn-1")
    )

    assert (task.status, task.version, task.start_sequence) == (
        ExpertTaskStatus.WORKING,
        0,
        3,
    )
    assert [step.name for step in task.steps] == ["Find flights", "Book the hotel"]
    events = await expert_tasks.list_task_events(task.id, user_id)
    assert [(e.kind, e.turn_id, e.data["origin"]) for e in events] == [
        ("created", "turn-1", "TODO_LIST")
    ]


async def test_the_same_signal_twice_returns_the_one_task(user_id, chat_id):
    drafts = [task_draft(user_id, chat_id) for _ in range(8)]

    tasks = await asyncio.gather(*map(expert_tasks.create_expert_task, drafts))

    assert len({task.id for task in tasks}) == 1
    assert await ExpertTask.prisma().count(where={"sessionId": chat_id}) == 1
    assert await ExpertTaskEvent.prisma().count(where={"taskId": tasks[0].id}) == 1


async def test_a_task_in_another_users_chat_is_refused(user_id, other_user_id):
    theirs = await new_chat(other_user_id)

    with pytest.raises(NotAuthorizedError):
        await expert_tasks.create_expert_task(task_draft(user_id, theirs))
    assert await ExpertTask.prisma().count(where={"sessionId": theirs}) == 0


async def test_a_task_can_be_given_the_users_own_expert(user_id, chat_id):
    expert_id = await new_expert(user_id)

    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat_id, origin_ref="own-expert", expert_id=expert_id)
    )

    assert task.expert_id == expert_id


@pytest.mark.parametrize("owner", ["another user", "nobody (a roster template)"])
async def test_a_task_with_an_expert_that_is_not_the_users_is_refused(
    user_id, other_user_id, chat_id, owner
):
    if owner == "another user":
        expert_id = await new_expert(other_user_id)
    else:
        template = await Expert.prisma().create(
            data={
                "name": "Scout",
                "role": "Research",
                "identity": "Finds things out.",
                "isTemplate": True,
            }
        )
        expert_id = template.id
    try:
        with pytest.raises(NotAuthorizedError):
            await expert_tasks.create_expert_task(
                task_draft(user_id, chat_id, origin_ref="not-mine", expert_id=expert_id)
            )
        assert await ExpertTask.prisma().count(where={"expertId": expert_id}) == 0
    finally:
        await Expert.prisma().delete_many(where={"id": expert_id, "ownerUserId": None})


async def test_a_task_is_read_only_by_its_owner(user_id, other_user_id, chat_id):
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))

    assert (await expert_tasks.get_expert_task(task.id, user_id)) == task
    assert await expert_tasks.get_expert_task(task.id, other_user_id) is None
    assert await expert_tasks.get_expert_task("no-such-task", user_id) is None


async def test_a_users_tasks_list_newest_first_and_filters(
    user_id, other_user_id, chat_id
):
    first = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    second = await _create_closed(user_id, chat_id, "call-2", ExpertTaskStatus.DONE)
    await expert_tasks.create_expert_task(
        task_draft(other_user_id, await new_chat(other_user_id))
    )

    everything = await expert_tasks.list_expert_tasks(user_id)
    done = await expert_tasks.list_expert_tasks(
        user_id, statuses=[ExpertTaskStatus.DONE]
    )
    later = await expert_tasks.list_expert_tasks(
        user_id, since=datetime.now(UTC) + timedelta(hours=1)
    )

    assert [t.id for t in everything] == [second.id, first.id]
    assert [t.id for t in done] == [second.id]
    assert later == []
    assert len(await expert_tasks.list_expert_tasks(user_id, limit=1)) == 1


async def test_a_chats_tasks_and_its_open_ones(user_id, other_user_id, chat_id):
    working = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    done = await _create_closed(user_id, chat_id, "call-2", ExpertTaskStatus.DONE)

    every = await expert_tasks.list_chat_tasks(chat_id, user_id)
    open_only = await expert_tasks.list_chat_tasks(chat_id, user_id, open_only=True)

    assert [t.id for t in every] == [working.id, done.id]
    assert [t.id for t in open_only] == [working.id]
    assert await expert_tasks.list_chat_tasks(chat_id, other_user_id) == []


async def test_tasks_handed_out_from_a_chat(user_id, other_user_id, chat_id):
    child = await new_chat(user_id)
    handed = await expert_tasks.create_expert_task(
        task_draft(user_id, child, from_session_id=chat_id)
    )

    pointers = await expert_tasks.list_pointer_tasks(chat_id, user_id)

    assert [t.id for t in pointers] == [handed.id]
    assert await expert_tasks.list_pointer_tasks(chat_id, other_user_id) == []
    assert await expert_tasks.list_chat_tasks(chat_id, user_id) == []


async def test_the_watermark_is_the_highest_sequence_read(user_id, chat_id):
    assert await expert_tasks.chat_task_watermark(chat_id, user_id) == 0

    await expert_tasks.create_expert_task(task_draft(user_id, chat_id, last_sequence=7))
    await expert_tasks.create_expert_task(
        task_draft(user_id, chat_id, origin_ref="call-2", last_sequence=12)
    )

    assert await expert_tasks.chat_task_watermark(chat_id, user_id) == 12


async def test_an_update_writes_changes_and_events_and_bumps_the_version(
    user_id, chat_id
):
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat_id, standing="Looking at flights")
    )
    finished = datetime.now(UTC)

    updated = await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=0,
        changes=ExpertTaskChanges(
            status=ExpertTaskStatus.DONE,
            steps=[ExpertTaskStep(name="Find flights", state="done")],
            result=ExpertTaskResult(summary="Booked", sent=2),
            finished_at=finished,
            last_sequence=9,
            clear=frozenset({"standing"}),
        ),
        events=[
            ExpertTaskEventDraft(kind="status_changed", level=1, data={"to": "DONE"}),
            ExpertTaskEventDraft(kind="finished", level=1),
        ],
    )

    assert updated is not None
    assert (updated.status, updated.version, updated.last_sequence) == (
        ExpertTaskStatus.DONE,
        1,
        9,
    )
    assert updated.result == ExpertTaskResult(summary="Booked", sent=2)
    assert updated.standing is None and updated.finished_at is not None
    kinds = [e.kind for e in await expert_tasks.list_task_events(task.id, user_id)]
    assert kinds == ["created", "status_changed", "finished"]


async def test_a_stale_version_or_another_user_changes_nothing(
    user_id, other_user_id, chat_id
):
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    change = ExpertTaskChanges(title="Renamed")
    event = [ExpertTaskEventDraft(kind="hint")]

    stale = await expert_tasks.update_expert_task(
        task.id, user_id, expected_version=5, changes=change, events=event
    )
    theirs = await expert_tasks.update_expert_task(
        task.id, other_user_id, expected_version=0, changes=change, events=event
    )

    assert (stale, theirs) == (None, None)
    assert await expert_tasks.get_expert_task(task.id, user_id) == task
    assert len(await expert_tasks.list_task_events(task.id, user_id)) == 1


async def test_two_writers_of_one_version_never_lose_an_update(user_id, chat_id):
    """Both read version 0 before either writes; exactly one write lands."""
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    both_read = asyncio.Barrier(2)

    async def writer(title: str):
        read = await expert_tasks.get_expert_task(task.id, user_id)
        assert read is not None
        async with asyncio.timeout(_BARRIER_TIMEOUT_SECONDS):
            await both_read.wait()
        return await expert_tasks.update_expert_task(
            task.id,
            user_id,
            expected_version=read.version,
            changes=ExpertTaskChanges(title=title),
            events=[ExpertTaskEventDraft(kind="hint", data={"title": title})],
        )

    results = await asyncio.gather(writer("First"), writer("Second"))

    won = [r for r in results if r is not None]
    assert len(won) == 1 and won[0].version == 1
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.title == won[0].title
    hints = [
        e
        for e in await expert_tasks.list_task_events(task.id, user_id)
        if e.kind == "hint"
    ]
    assert [e.data["title"] for e in hints] == [won[0].title]


async def test_cancelling_a_chat_cancels_only_its_open_tasks(
    user_id, other_user_id, chat_id
):
    open_task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    done = await _create_closed(user_id, chat_id, "call-2", ExpertTaskStatus.DONE)
    elsewhere = await expert_tasks.create_expert_task(
        task_draft(user_id, await new_chat(user_id))
    )

    assert await expert_tasks.cancel_chat_tasks(other_user_id, [chat_id], "reset") == 0
    count = await expert_tasks.cancel_chat_tasks(user_id, [chat_id], "reset")

    assert count == 1
    after = {t.id: t for t in await expert_tasks.list_expert_tasks(user_id)}
    assert after[open_task.id].status == ExpertTaskStatus.CANCELLED
    assert after[open_task.id].finished_at is not None
    assert after[done.id] == done
    assert after[elsewhere.id].status == ExpertTaskStatus.WORKING
    events = await expert_tasks.list_task_events(open_task.id, user_id)
    assert [(e.kind, e.data.get("reason")) for e in events][-1] == (
        "cancelled",
        "reset",
    )
    assert await expert_tasks.cancel_chat_tasks(user_id, [chat_id], "reset") == 0


async def _create_closed(user_id, chat_id, origin_ref, status):
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat_id, origin_ref=origin_ref)
    )
    closed = await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(status=status, finished_at=datetime.now(UTC)),
        events=[],
    )
    assert closed is not None
    return closed
