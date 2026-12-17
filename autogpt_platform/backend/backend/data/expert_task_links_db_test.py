"""``data.expert_tasks`` against the real Postgres: links, events, and what
happens to tasks when their chat, expert or user goes."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from prisma.engine._query import AsyncQueryEngine
from prisma.models import (
    ChatSession,
    Expert,
    ExpertTask,
    ExpertTaskEvent,
    ExpertTaskLink,
    User,
)

from backend.copilot import db as chat_db
from backend.data import expert_task_links, expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    task_draft,
    task_user,
)
from backend.data.expert_task_models import (
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskLinkDraft,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")

REVIEW = ExpertTaskLinkDraft(
    kind="approval",
    ref_id="review-1",
    tool_call_id="call-9",
    state="waiting",
    data={"tool": "send_email"},
)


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


async def test_a_link_is_made_once_and_belongs_to_one_task(
    user_id, other_user_id, chat_id
):
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    other = await expert_tasks.create_expert_task(
        task_draft(user_id, chat_id, origin_ref="call-2")
    )

    assert await expert_task_links.link_task(task.id, user_id, REVIEW) is True
    assert await expert_task_links.link_task(task.id, user_id, REVIEW) is True
    assert await expert_task_links.link_task(other.id, user_id, REVIEW) is False
    assert await expert_task_links.link_task(task.id, other_user_id, REVIEW) is False

    links = await expert_task_links.list_task_links(task.id, user_id)
    assert [(link.kind, link.ref_id, link.state) for link in links] == [
        ("approval", "review-1", "waiting")
    ]
    assert await expert_task_links.list_task_links(task.id, other_user_id) == []
    assert await expert_task_links.list_task_links(other.id, user_id) == []


async def test_a_reused_review_id_with_a_new_call_is_a_new_link(user_id, chat_id):
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    later_card = REVIEW.model_copy(update={"tool_call_id": "call-10"})

    await expert_task_links.link_task(task.id, user_id, REVIEW)
    await expert_task_links.link_task(task.id, user_id, later_card)

    assert len(await expert_task_links.list_task_links(task.id, user_id)) == 2


async def test_a_new_link_marks_its_task_changed_and_a_repeat_does_not(
    user_id, chat_id
):
    """A card linked to a task appears on it at the link, so the task reads
    as changed then: Otto's task email reads only tasks changed within its
    lookback, and the keeper's own write of the task may be lost after the
    link was made."""
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    long_ago = (datetime.now(UTC) - timedelta(days=3)).replace(microsecond=0)
    await ExpertTask.prisma().update(
        where={"id": task.id}, data={"updatedAt": long_ago}
    )

    assert await expert_task_links.link_task(task.id, user_id, REVIEW)
    linked = await ExpertTask.prisma().find_unique_or_raise(where={"id": task.id})
    [link] = await expert_task_links.list_task_links(task.id, user_id)
    assert linked.updatedAt >= link.created_at > long_ago
    assert linked.version == task.version

    await ExpertTask.prisma().update(
        where={"id": task.id}, data={"updatedAt": long_ago}
    )
    assert await expert_task_links.link_task(task.id, user_id, REVIEW)
    again = await ExpertTask.prisma().find_unique_or_raise(where={"id": task.id})
    assert again.updatedAt == long_ago


async def test_a_links_state_changes_only_for_its_owner(
    user_id, other_user_id, chat_id
):
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    await expert_task_links.link_task(task.id, user_id, REVIEW)
    answer = {
        "kind": "approval",
        "ref_id": "review-1",
        "tool_call_id": "call-9",
        "state": "approved",
        "data": {"tool": "send_email", "succeeded": True},
    }

    assert not await expert_task_links.update_task_link_state(
        task.id, other_user_id, **answer
    )
    assert await expert_task_links.update_task_link_state(task.id, user_id, **answer)

    [link] = await expert_task_links.list_task_links(task.id, user_id)
    assert (link.state, link.data["succeeded"]) == ("approved", True)


async def test_a_task_is_found_by_its_link(user_id, other_user_id, chat_id):
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    await expert_task_links.link_task(task.id, user_id, REVIEW)

    found = await expert_task_links.find_task_by_link(
        user_id, "approval", "review-1", "call-9"
    )

    assert found is not None and found.id == task.id
    assert (
        await expert_task_links.find_task_by_link(
            other_user_id, "approval", "review-1", "call-9"
        )
        is None
    )
    assert (
        await expert_task_links.find_task_by_link(
            user_id, "approval", "review-1", "call-8"
        )
        is None
    )


async def test_an_approval_naming_no_call_is_found_by_any_link_of_its_review(
    user_id, chat_id
):
    """An MCP tool's card names no call, and each proposal of it while it
    waits is linked on its own: any of those links ties it to its task."""
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    await expert_task_links.link_task(task.id, user_id, REVIEW)

    found = await expert_task_links.find_task_by_link(user_id, "approval", "review-1")

    assert found is not None and found.id == task.id
    assert (
        await expert_task_links.find_task_by_link(user_id, "approval", "review-2")
        is None
    )


async def test_events_read_oldest_first_and_the_newest_when_limited(
    user_id, other_user_id, chat_id
):
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    for n in range(3):
        task = await expert_tasks.update_expert_task(
            task.id,
            user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(),
            events=[
                ExpertTaskEventDraft(kind="keeper_decision", level=2, data={"n": n})
            ],
        )
        assert task is not None

    every = await expert_tasks.list_task_events(task.id, user_id)
    newest = await expert_tasks.list_task_events(task.id, user_id, limit=2)

    assert [e.kind for e in every] == ["created"] + ["keeper_decision"] * 3
    assert [e.data["n"] for e in newest] == [1, 2]
    assert await expert_tasks.list_task_events(task.id, other_user_id) == []


async def test_deleting_a_chat_deletes_its_tasks_links_and_events(user_id, chat_id):
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    await expert_task_links.link_task(task.id, user_id, REVIEW)

    assert await chat_db.delete_chat_session(chat_id, user_id)

    assert await _rows(task.id) == (0, 0, 0)


async def test_deleting_a_user_deletes_their_tasks(user_id):
    async with task_user() as leaving:
        task = await expert_tasks.create_expert_task(
            task_draft(leaving, await new_chat(leaving))
        )
        await expert_task_links.link_task(task.id, leaving, REVIEW)
        await User.prisma().delete(where={"id": leaving})

        assert await _rows(task.id) == (0, 0, 0)


async def test_a_deleted_expert_leaves_its_task_with_no_owner(user_id, chat_id):
    expert_id = await new_expert(user_id)
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat_id, expert_id=expert_id)
    )

    await Expert.prisma().delete(where={"id": expert_id})

    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.expert_id is None


async def test_a_chat_without_a_task_has_no_rows_and_no_task_queries(
    monkeypatch, user_id
):
    queries = _record_queries(monkeypatch)

    session_id = (await chat_db.create_chat_session("s-" + user_id, user_id)).session_id
    await chat_db.add_chat_message(session_id, "user", 0, "Plan my trip")
    await chat_db.add_chat_message(session_id, "assistant", 1, "Here is a plan.")
    await chat_db.get_chat_messages_paginated(session_id, user_id=user_id)
    await chat_db.get_user_chat_sessions(user_id)
    chat_path = list(queries)

    assert await ExpertTask.prisma().count(where={"sessionId": session_id}) == 0
    assert not [q for q in chat_path if "ExpertTask" in q]
    # The recorder sees task queries when there are some.
    await expert_tasks.list_chat_tasks(session_id, user_id)
    assert [q for q in queries[len(chat_path) :] if "ExpertTask" in q]
    assert await ChatSession.prisma().count(where={"id": session_id}) == 1


def _record_queries(monkeypatch) -> list[str]:
    queries: list[str] = []
    original = AsyncQueryEngine.query

    async def recording(self, content, *, tx_id):
        queries.append(content)
        return await original(self, content, tx_id=tx_id)

    monkeypatch.setattr(AsyncQueryEngine, "query", recording)
    return queries


async def _rows(task_id: str) -> tuple[int, int, int]:
    return (
        await ExpertTask.prisma().count(where={"id": task_id}),
        await ExpertTaskLink.prisma().count(where={"taskId": task_id}),
        await ExpertTaskEvent.prisma().count(where={"taskId": task_id}),
    )
