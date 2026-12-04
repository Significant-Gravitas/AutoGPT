"""``data.expert_task_emails`` against the real Postgres: which task states are
still to be told about, when an account is due, and the record that a state
was told about."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatMessage, ChatSession, ExpertTask, ExpertTaskEvent

from backend.data import expert_task_emails, expert_tasks
from backend.data.expert_task_email_fixtures import (
    ask_again,
    enter,
    move_back,
    task_in,
    window,
)
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskResult

pytestmark = pytest.mark.asyncio(loop_scope="session")

S = ExpertTaskStatus
_NOW = datetime.now(UTC)


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


async def _task(
    user_id: str, status: ExpertTaskStatus, *, now: datetime = _NOW, **fields
) -> str:
    return await task_in(user_id, status, now=now, **fields)


async def _due(user_id: str, now: datetime = _NOW):
    return await expert_task_emails.list_due_task_emails(user_id, window(now))


async def _record(user_id: str, due) -> list:
    return await expert_task_emails.record_task_emails_sent(
        user_id, [d.sent() for d in due], window(_NOW)
    )


async def test_a_task_that_needs_you_and_a_finished_one_are_due(user_id):
    expert = await new_expert(user_id)
    needs = await _task(
        user_id,
        S.NEEDS_YOU,
        waiting_on="Your OK on the first email",
        expert_id=expert,
        entered_minutes_ago=40,
    )
    done = await _task(
        user_id,
        S.DONE,
        result=ExpertTaskResult(summary="20 agencies found"),
        entered_minutes_ago=20,
        origin_ref="call-2",
    )

    due = await _due(user_id)

    assert [(d.task_id, d.status) for d in due] == [
        (needs, S.NEEDS_YOU),
        (done, S.DONE),
    ]
    assert (due[0].expert_name, due[0].waiting_on) == (
        "Scout",
        "Your OK on the first email",
    )
    assert due[1].expert_name is None
    assert due[1].result == ExpertTaskResult(summary="20 agencies found")
    assert all(d.state_key and d.user_id == user_id for d in due)


@pytest.mark.parametrize(
    "status", [S.WORKING, S.SCHEDULED, S.STUCK, S.CANCELLED, S.DONE]
)
async def test_other_states_and_a_finish_without_a_result_are_not_due(user_id, status):
    await _task(user_id, status)

    assert await _due(user_id) == []


async def test_a_result_emptied_to_json_null_is_read_as_none(user_id):
    needs = await _task(
        user_id, S.NEEDS_YOU, result=ExpertTaskResult(summary="Half done")
    )
    done = await _task(
        user_id, S.DONE, result=ExpertTaskResult(summary="Done"), origin_ref="call-2"
    )
    for task_id in (needs, done):
        task = await expert_tasks.get_expert_task(task_id, user_id)
        assert task is not None
        await expert_tasks.update_expert_task(
            task_id,
            user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(clear=frozenset({"result"})),
            events=[],
        )

    [due] = await _due(user_id)

    assert (due.task_id, due.result) == (needs, None)


async def test_a_seen_result_is_not_due_unless_it_was_seen_before_it_came(
    user_id,
):
    task_id = await _task(user_id, S.DONE, result=ExpertTaskResult(summary="Done"))
    await ExpertTask.prisma().update(where={"id": task_id}, data={"seenAt": _NOW})
    assert await _due(user_id) == []

    earlier = _NOW - timedelta(hours=1)
    await ExpertTask.prisma().update(where={"id": task_id}, data={"seenAt": earlier})
    assert [d.task_id for d in await _due(user_id)] == [task_id]


async def test_a_task_skipped_since_it_entered_its_state_is_not_due(user_id):
    task_id = await _task(user_id, S.NEEDS_YOU, entered_minutes_ago=30)
    skipped = _NOW - timedelta(minutes=20)
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"skippedAt": skipped, "updatedAt": skipped}
    )
    assert await _due(user_id) == []

    before_it_entered = _NOW - timedelta(minutes=40)
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"skippedAt": before_it_entered}
    )
    assert [d.task_id for d in await _due(user_id)] == [task_id]


async def test_a_later_write_does_not_restart_the_quiet_period(user_id):
    """Only entering a state starts its quiet period: a seen mark, a skip of
    an earlier state or the keeper's reading point moving on does not."""
    task_id = await _task(user_id, S.NEEDS_YOU, entered_minutes_ago=30)
    await ExpertTask.prisma().update(
        where={"id": task_id},
        data={"seenAt": _NOW, "lastSequence": 40, "updatedAt": _NOW},
    )

    assert [d.task_id for d in await _due(user_id)] == [task_id]


async def test_a_task_in_an_archived_chat_is_not_due(user_id):
    chat = await new_chat(user_id)
    await _task(user_id, S.NEEDS_YOU, session_id=chat)
    await ChatSession.prisma().update(where={"id": chat}, data={"archivedAt": _NOW})

    assert await _due(user_id) == []


@pytest.mark.parametrize("minutes_ago", [5, 60 * 49])
async def test_a_state_entered_inside_the_quiet_period_or_before_the_lookback_waits(
    user_id, minutes_ago
):
    await _task(user_id, S.NEEDS_YOU, entered_minutes_ago=minutes_ago)

    assert await _due(user_id) == []


@pytest.mark.parametrize(
    "older, newer, both_due",
    [
        (15, 11, True),  # both quiet: one email with both
        (14, 6, False),  # the newer one is still settling: the account waits
        (45, 1, True),  # the older one has waited past the longest wait
    ],
)
async def test_an_account_waits_for_its_newest_task_up_to_the_longest_wait(
    user_id, older, newer, both_due
):
    first = await _task(user_id, S.NEEDS_YOU, entered_minutes_ago=older)
    second = await _task(
        user_id,
        S.DONE,
        result=ExpertTaskResult(summary="Ready"),
        entered_minutes_ago=newer,
        origin_ref="call-2",
    )

    due = [d.task_id for d in await _due(user_id)]

    assert due == ([first, second] if both_due else [])


async def test_an_emailed_state_is_not_due_until_the_task_is_asked_anew(user_id):
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="The refund amount")
    [due] = await _due(user_id)

    recorded = await _record(user_id, [due])

    assert [r.task_id for r in recorded] == [task_id]
    assert await _due(user_id) == []
    assert await _record(user_id, [due]) == []
    events = await expert_tasks.list_task_events(task_id, user_id)
    assert events[-1].kind == "email_sent"
    assert events[-1].data == {"state_key": due.state_key, "status": "NEEDS_YOU"}

    await ask_again(task_id, user_id, "The refund amount and the order")
    asked = datetime.now(UTC)

    assert await _due(user_id, asked) == []
    [again] = await _due(user_id, asked + timedelta(minutes=11))
    assert again.task_id == task_id
    assert again.state_key != due.state_key


async def test_a_state_that_changes_with_no_new_ask_is_not_told_again(user_id):
    """Fewer approvals left to answer changes the words but asks nothing new
    (level 1 logs no needs_you): the email told about this ask already."""
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="Your OK on 2 actions")
    await _record(user_id, await _due(user_id))
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(waiting_on="Your OK on 1 action"),
        events=[],
    )

    assert await _due(user_id, datetime.now(UTC) + timedelta(minutes=11)) == []


async def test_a_new_ask_waits_out_its_own_quiet_period_and_holds_the_account(
    user_id,
):
    """A told task now waiting on something else is a state entered now: it
    does not make the account due through the longest wait, and it waits for
    a task that entered its state a minute ago, then both go in one email."""
    told = await _task(
        user_id,
        S.NEEDS_YOU,
        waiting_on="Your OK on 1 action",
        entered_minutes_ago=60,
    )
    await _record(user_id, await _due(user_id))
    settling = await _task(
        user_id,
        S.NEEDS_YOU,
        waiting_on="Your answer",
        entered_minutes_ago=1,
        origin_ref="call-2",
        now=datetime.now(UTC),
    )

    await ask_again(told, user_id, "Your OK on 2 actions")
    asked = datetime.now(UTC)

    assert await _due(user_id, asked) == []
    assert await _due(user_id, asked + timedelta(minutes=5)) == []
    due = await _due(user_id, asked + timedelta(minutes=11))
    assert {d.task_id for d in due} == {told, settling}


@pytest.mark.parametrize("since", ["skipped", "before the lookback"])
async def test_a_new_ask_is_due_though_the_one_before_was_skipped_or_old(
    user_id, since
):
    """Home's skip and the lookback cover the ask they saw; a new approval or
    question on the same task is news, and only this email tells it."""
    entered = 60 if since == "skipped" else 60 * 49
    task_id = await _task(
        user_id,
        S.NEEDS_YOU,
        waiting_on="Your OK on 1 action",
        entered_minutes_ago=entered,
    )
    if since == "skipped":
        skipped = datetime.now(UTC) - timedelta(minutes=30)
        await ExpertTask.prisma().update(
            where={"id": task_id}, data={"skippedAt": skipped}
        )

    await ask_again(task_id, user_id, "Your OK on 2 actions")
    asked = datetime.now(UTC)

    assert await _due(user_id, asked) == []
    [due] = await _due(user_id, asked + timedelta(minutes=11))
    assert (due.task_id, due.waiting_on) == (task_id, "Your OK on 2 actions")


async def test_a_state_left_and_entered_again_is_due_again(user_id):
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="Your answer")
    [first] = await _due(user_id)
    await _record(user_id, [first])

    await enter(task_id, user_id, S.WORKING)
    await enter(task_id, user_id, S.NEEDS_YOU, waiting_on="Your answer")
    await move_back(task_id, _NOW - timedelta(minutes=30))

    [again] = await _due(user_id)
    assert (again.task_id, again.state_key) == (task_id, first.state_key)
    assert [r.task_id for r in await _record(user_id, [again])] == [task_id]
    assert await _due(user_id) == []


async def test_a_state_the_task_left_after_it_was_read_is_never_recorded(user_id):
    """Worker A reads the task while it needs the person and stalls; worker B
    tells the person about it; the task finishes. A must not record (and
    email) the old state, though its email_sent is older than the change."""
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="Your answer")
    [read_by_a] = await _due(user_id)
    [read_by_b] = await _due(user_id)
    assert [r.task_id for r in await _record(user_id, [read_by_b])] == [task_id]

    await enter(task_id, user_id, S.DONE, result=ExpertTaskResult(summary="ok"))
    await move_back(task_id, _NOW - timedelta(minutes=30))

    assert await _record(user_id, [read_by_a]) == []
    told = await ExpertTaskEvent.prisma().count(
        where={"taskId": task_id, "kind": "email_sent"}
    )
    assert told == 1
    [now_due] = await _due(user_id)
    assert now_due.status == S.DONE


async def test_a_state_changed_since_it_was_read_is_not_recorded(user_id):
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="A date")
    [read] = await _due(user_id)
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(waiting_on="A date and a time"),
        events=[],
    )

    assert await _record(user_id, [read]) == []


async def test_of_writers_recording_one_state_at_once_only_one_gets_it(user_id):
    await _task(user_id, S.NEEDS_YOU)
    [due] = await _due(user_id)

    results = await asyncio.gather(*(_record(user_id, [due]) for _ in range(8)))

    assert sorted(len(r) for r in results) == [0] * 7 + [1]
    events = await expert_tasks.list_task_events(due.task_id, user_id)
    assert [e.kind for e in events].count("email_sent") == 1


async def test_the_email_record_is_only_written_for_the_users_own_tasks(user_id):
    await _task(user_id, S.NEEDS_YOU)
    [due] = await _due(user_id)
    async with task_user() as other:
        assert await _record(other, [due]) == []

    assert [d.task_id for d in await _due(user_id)] == [due.task_id]


async def test_accounts_whose_email_is_due_are_listed_in_pages(user_id):
    async with task_user() as second, task_user() as idle, task_user() as settling:
        await _task(user_id, S.NEEDS_YOU)
        await _task(second, S.NEEDS_YOU)
        await _task(second, S.NEEDS_YOU, origin_ref="call-2")
        await _task(idle, S.WORKING)
        await _task(settling, S.NEEDS_YOU, entered_minutes_ago=2)
        ours = (user_id, second, idle, settling)

        listed: list[str] = []
        cursor: str | None = None
        while True:
            page = await expert_task_emails.list_task_email_users(
                window(_NOW), after_user_id=cursor, limit=1
            )
            if not page:
                break
            listed += page
            cursor = page[-1]

    assert [u for u in listed if u in ours] == sorted([user_id, second])


async def test_a_chat_message_from_the_person_marks_the_account_active(user_id):
    chat = await new_chat(user_id)
    since = datetime.now(UTC) - timedelta(minutes=10)
    assert not await expert_task_emails.sent_chat_message_since(user_id, since)

    await ChatMessage.prisma().create(
        data={"sessionId": chat, "role": "assistant", "content": "Hi", "sequence": 0}
    )
    assert not await expert_task_emails.sent_chat_message_since(user_id, since)

    await ChatMessage.prisma().create(
        data={"sessionId": chat, "role": "user", "content": "Go on", "sequence": 1}
    )
    await ChatSession.prisma().update(
        where={"id": chat}, data={"updatedAt": datetime.now(UTC)}
    )
    assert await expert_task_emails.sent_chat_message_since(user_id, since)
    assert not await expert_task_emails.sent_chat_message_since(
        user_id, datetime.now(UTC) + timedelta(minutes=1)
    )
