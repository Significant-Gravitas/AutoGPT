"""The items Otto's task email tells a task by, against the real Postgres
(``expert_task_email_sql``): an approval card that still waits for its own
call, the chat's open question known by its words and the person's last
message before it was asked, and a sign-in, a pause or a result it cannot
confirm known by its words and the entry level 1 logged it in."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus, ReviewStatus
from prisma.models import ChatMessage, ChatSession, ExpertTaskLink, PendingHumanReview
from pydantic import BaseModel

from backend.copilot.expert_kickoff import EXPERT_KICKOFF_KIND
from backend.copilot.hidden_rows import HIDDEN_FROM_MODEL_KEY
from backend.copilot.model import ChatMessage as ChatRow
from backend.copilot.tasks.chat_rows_fixtures import save_rows, user_row
from backend.copilot.tasks.signals import is_typed_by_customer
from backend.data import expert_task_emails, expert_tasks
from backend.data.db import query_raw_with_schema
from backend.data.expert_task_email_fixtures import enter, move_back, task_in, window
from backend.data.expert_task_email_sql import PERSON_WROTE
from backend.data.expert_task_fixtures import new_chat, task_draft, task_user
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

S = ExpertTaskStatus
SIGN_IN = "You to connect an account"


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


async def _due(user_id: str) -> list[str]:
    due = await expert_task_emails.list_due_task_emails(
        user_id, window(datetime.now(UTC))
    )
    return [d.task_id for d in due]


async def _tell(user_id: str) -> list[str]:
    now = datetime.now(UTC)
    due = await expert_task_emails.list_due_task_emails(user_id, window(now))
    told = await expert_task_emails.record_task_emails_sent(
        user_id, [d.sent() for d in due], window(now)
    )
    return [t.task_id for t in told]


async def _waiting(user_id: str, *, ask: str, waiting_on: str) -> tuple[str, str]:
    """A task that started needing the person half an hour ago, with no
    card, and its chat."""
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    await enter(task.id, user_id, S.NEEDS_YOU, waiting_on=waiting_on, ask=ask)
    await move_back(task.id, datetime.now(UTC) - timedelta(minutes=30))
    return task.id, chat_id


@pytest.mark.parametrize("change", ["approved", "link answered", "another call"])
async def test_a_card_counts_only_while_it_waits_for_its_own_call(user_id, change):
    """Review ids repeat across parks: a card parked by another call under
    the same review id is not this link's."""
    task_id = await task_in(user_id, S.NEEDS_YOU, now=datetime.now(UTC))
    assert await _due(user_id) == [task_id]
    [link] = await ExpertTaskLink.prisma().find_many(where={"taskId": task_id})

    if change == "link answered":
        await ExpertTaskLink.prisma().update(
            where={"id": link.id}, data={"state": "approved"}
        )
    else:
        await PendingHumanReview.prisma().update(
            where={"nodeExecId": link.refId},
            data=(
                {"status": ReviewStatus.APPROVED}
                if change == "approved"
                else {"payload": SafeJson({"tool_call_id": "another-call"})}
            ),
        )

    assert await _due(user_id) == []


async def test_a_question_is_known_by_its_words_and_the_persons_message_before(
    user_id,
):
    """Asked again in other spacing and case, after a message from another
    session, it is the question the email told; asked after the person
    wrote, it is new."""
    task_id, chat_id = await _waiting(user_id, ask="question", waiting_on="Answer")
    await _say(chat_id, 1, minutes_ago=60, text="Plan the trip")
    await _ask(chat_id, "Which dates?", minutes_ago=50)
    assert await _tell(user_id) == [task_id]

    await _say(chat_id, 2, minutes_ago=45, text="Ready.", from_session_id="other")
    await _ask(chat_id, "  which   DATES? ", minutes_ago=40)
    assert await _due(user_id) == []

    await _say(chat_id, 3, minutes_ago=30, text="Not sure yet")
    await _ask(chat_id, "Which dates?", minutes_ago=20)
    assert await _tell(user_id) == [task_id]


async def test_a_wait_in_words_is_known_by_the_entry_that_logged_it(user_id):
    """A sign-in told once stays told through any write that logs no new
    entry; logged again, in the same words, it is new. An approval entry
    with no card waiting holds nothing."""
    task_id, _ = await _waiting(user_id, ask="sign_in", waiting_on=SIGN_IN)
    await _waiting(user_id, ask="approval", waiting_on="Your OK on 1 action")
    assert await _tell(user_id) == [task_id]

    await enter(task_id, user_id, S.WORKING)
    await move_back(task_id, datetime.now(UTC) - timedelta(minutes=30))
    assert await _due(user_id) == []

    await enter(task_id, user_id, S.NEEDS_YOU, waiting_on=SIGN_IN, ask="sign_in")
    await move_back(task_id, datetime.now(UTC) - timedelta(minutes=20))
    assert await _due(user_id) == [task_id]


async def test_the_person_wrote_rule_is_the_keepers(user_id):
    """The SQL that finds the person's own messages agrees with the rule the
    keeper reads rows by: typed by the person, not sent by another session."""
    rows = [
        user_row(1, "Plan the trip"),
        user_row(2, "   "),
        user_row(3, "ok", held_call={"outcome": "approved"}),
        user_row(4, "ok", held_calls_answered=["c1"]),
        user_row(5, "done", background_task_stage="followup"),
        user_row(6, "paused", **{HIDDEN_FROM_MODEL_KEY: True}),
        user_row(7, "hello", kind=EXPERT_KICKOFF_KIND),
        user_row(8, "ready", from_session_id="other", from_expert_id=None),
        user_row(9, "Granted", from_session_id=None),
        ChatRow(id="msg-10", role="assistant", content="Hi", sequence=10),
    ]
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, rows)

    found = await query_raw_with_schema(
        f'SELECT m.sequence FROM {{schema_prefix}}"ChatMessage" m '
        f'WHERE m."sessionId" = $1 AND {PERSON_WROTE} ORDER BY m.sequence',
        chat_id,
        model=_Sequence,
    )

    assert [row.sequence for row in found] == [
        row.sequence for row in rows if _the_keepers_rule(row)
    ]
    assert [row.sequence for row in found] == [1, 9]


class _Sequence(BaseModel):
    sequence: int


def _the_keepers_rule(row: ChatRow) -> bool:
    return is_typed_by_customer(row) and not (row.metadata or {}).get("from_session_id")


async def _say(
    chat_id: str, sequence: int, *, minutes_ago: float, text: str, **metadata: Any
) -> None:
    await ChatMessage.prisma().create(
        data={
            "sessionId": chat_id,
            "role": "user",
            "content": text,
            "sequence": sequence,
            "createdAt": datetime.now(UTC) - timedelta(minutes=minutes_ago),
            **({"metadata": SafeJson(metadata)} if metadata else {}),
        }
    )


async def _ask(chat_id: str, text: str, *, minutes_ago: float) -> None:
    asked_at = datetime.now(UTC) - timedelta(minutes=minutes_ago)
    question = {"text": text, "asked_at": asked_at.isoformat()}
    await ChatSession.prisma().update(
        where={"id": chat_id},
        data={"metadata": SafeJson({"pending_question": question})},
    )
