"""When an expert was last used, read from a real database."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import prisma.models
import pytest
import pytest_asyncio
from prisma import Json

from backend.api.features.experts import idle_instructions as idle
from backend.copilot.db import append_expert_run_message
from backend.data.db import prisma as db_client
from backend.data.user import get_or_create_user

pytestmark = pytest.mark.asyncio(loop_scope="session")

NOW = datetime.now(UTC).replace(microsecond=0)
HIRED = NOW - timedelta(days=30)


@pytest_asyncio.fixture(loop_scope="session")
async def owner_and_expert():
    connected_here = not db_client.is_connected()
    if connected_here:
        await db_client.connect()
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"idle-{uuid.uuid4().hex}@example.com"}
    )
    expert = await prisma.models.Expert.prisma().create(
        data={
            "ownerUserId": user.id,
            "name": "Scout",
            "role": "Research",
            "identity": "You are Scout.",
        }
    )
    try:
        yield user.id, expert.id
    finally:
        await prisma.models.ChatSession.prisma().delete_many(
            where={"expertId": expert.id}
        )
        await prisma.models.Expert.prisma().delete(where={"id": expert.id})
        await prisma.models.User.prisma().delete(where={"id": user.id})
        if connected_here:
            await db_client.disconnect()


async def _chat(
    user_id: str,
    expert_id: str,
    *,
    hours_ago: int,
    origin: str | None = None,
    **metadata: str | bool,
) -> str:
    chat = await prisma.models.ChatSession.prisma().create(
        data={
            "userId": user_id,
            "expertId": expert_id,
            "organizationId": "org-idle",
            "metadata": Json({"origin": origin, **metadata} if origin else {}),
            "updatedAt": NOW - timedelta(hours=hours_ago),
        }
    )
    return chat.id


async def _message(
    session_id: str,
    *,
    author: str | None,
    hours_ago: int,
    sequence: int,
    sender: str | None = None,
) -> None:
    await prisma.models.ChatMessage.prisma().create(
        data={
            "sessionId": session_id,
            "role": "user",
            "content": "hello",
            "sequence": sequence,
            "authorUserId": author,
            "createdAt": NOW - timedelta(hours=hours_ago),
            **({"metadata": Json({"from_session_id": sender})} if sender else {}),
        }
    )


async def _last_used(user_id: str, expert_id: str, **kwargs) -> datetime:
    last, _ = await idle.expert_activity(
        user_id, expert_id, now=NOW, floor=HIRED, **kwargs
    )
    return last


async def test_last_use_is_a_counted_chat_or_the_owners_own_message(
    owner_and_expert,
):
    user_id, expert_id = owner_and_expert
    assert await _last_used(user_id, expert_id) == HIRED

    await _chat(user_id, expert_id, hours_ago=9)
    routine = await _chat(user_id, expert_id, hours_ago=1, origin="automation")
    # The routine's own prompt has no author, so neither it nor its chat counts.
    await _message(routine, author=None, hours_ago=2, sequence=0)

    assert await _last_used(user_id, expert_id) == NOW - timedelta(hours=9)
    assert await _last_used(
        user_id, expert_id, count_automation=True
    ) == NOW - timedelta(hours=1)
    assert await _last_used(
        user_id, expert_id, count_automation=True, exclude_session_id=routine
    ) == NOW - timedelta(hours=9)

    # The owner talking in it counts, even when its chat is left out.
    await _message(routine, author=user_id, hours_ago=3, sequence=1)

    assert await _last_used(
        user_id, expert_id, exclude_session_id=routine
    ) == NOW - timedelta(hours=3)


async def test_a_chat_that_another_chat_or_a_workflow_opened_is_not_use(
    owner_and_expert,
):
    """An idle run's subtasks and AutoPilot block chats would otherwise make
    the expert look used, and start the next billed run."""
    user_id, expert_id = owner_and_expert
    await _chat(user_id, expert_id, hours_ago=9, origin="automation")
    await _chat(
        user_id,
        expert_id,
        hours_ago=2,
        origin="automation",
        delegated_by_session_id="the-idle-runs-chat",
    )
    await _chat(user_id, expert_id, hours_ago=1, origin="automation", for_workflow=True)

    assert await _last_used(
        user_id, expert_id, count_automation=True
    ) == NOW - timedelta(hours=9)

    # A chat the owner drives counts, whatever opened it.
    await _chat(
        user_id,
        expert_id,
        hours_ago=4,
        origin="interactive",
        delegated_by_session_id="the-owners-chat",
    )

    assert await _last_used(user_id, expert_id) == NOW - timedelta(hours=4)


async def test_a_chat_last_spoken_to_by_another_session_is_not_use(
    owner_and_expert,
):
    """An idle run that writes into the owner's chat with ``message_session``
    moves the chat's ``updatedAt``, and would start the next billed run."""
    user_id, expert_id = owner_and_expert
    idle_chat = await _chat(user_id, expert_id, hours_ago=20, origin="automation")
    chat = await _chat(user_id, expert_id, hours_ago=1, origin="interactive")
    await _message(chat, author=user_id, hours_ago=9, sequence=0)
    await _message(chat, author=None, hours_ago=2, sequence=1, sender=idle_chat)
    # A later server row, such as a subtask's result, changes nothing.
    await _message(chat, author=None, hours_ago=1, sequence=2)

    assert await _last_used(user_id, expert_id) == NOW - timedelta(hours=9)

    await _message(chat, author=user_id, hours_ago=3, sequence=3)

    assert await _last_used(user_id, expert_id) == NOW - timedelta(hours=1)


async def test_a_refused_run_gives_its_claim_back(owner_and_expert):
    user_id, expert_id = owner_and_expert
    row = await idle.set_idle_instruction(
        user_id, expert_id, idle.IdleInstructionInput(prompt="Check the inbox.")
    )
    # A real clock reading has microseconds; the column keeps milliseconds.
    claimed_at = NOW.replace(microsecond=123_789)

    assert await idle.claim_idle_instruction(row.id, None, claimed_at, row.updated_at)
    assert await idle.release_idle_claim(row.id, claimed_at, None, "Busy.")

    after = await idle.get_idle_instruction(user_id, expert_id)
    assert after is not None
    assert after.last_run_at is None
    assert after.last_skip_reason == "Busy."


async def test_saving_again_updates_the_same_row(owner_and_expert):
    user_id, expert_id = owner_and_expert
    first = await idle.set_idle_instruction(
        user_id, expert_id, idle.IdleInstructionInput(prompt="Check the inbox.")
    )

    second = await idle.set_idle_instruction(
        user_id,
        expert_id,
        idle.IdleInstructionInput(prompt="Tidy.", use_connected_services=True),
    )

    assert second.id == first.id
    assert (second.prompt, second.use_connected_services) == ("Tidy.", True)
    assert second.workflow_id is None
    assert await idle.has_unpaused_idle_instruction(user_id, expert_id)
    await idle.set_idle_paused(user_id, expert_id, paused=True)
    assert not await idle.has_unpaused_idle_instruction(user_id, expert_id)


async def test_work_handed_over_from_the_owners_chat_is_use(owner_and_expert):
    """``delegate_to_expert`` and ``handoff_to_expert`` open a chat whose only
    user message is stamped with the chat that sent it."""
    user_id, expert_id = owner_and_expert
    otto = await _chat(user_id, expert_id, hours_ago=20, origin="interactive")
    idle_chat = await _chat(user_id, expert_id, hours_ago=20, origin="automation")
    handed = await _chat(user_id, expert_id, hours_ago=2, origin="interactive")
    await _message(handed, author=None, hours_ago=2, sequence=0, sender=otto)
    by_idle_run = await _chat(user_id, expert_id, hours_ago=1, origin="interactive")
    await _message(by_idle_run, author=None, hours_ago=1, sequence=0, sender=idle_chat)

    assert await _last_used(user_id, expert_id) == NOW - timedelta(hours=2)


async def test_a_server_post_into_a_chat_is_not_use(owner_and_expert):
    """Result cards and budget notices move ``updatedAt`` on their own."""
    user_id, expert_id = owner_and_expert
    chat = await _chat(user_id, expert_id, hours_ago=9, origin="interactive")
    await _message(chat, author=user_id, hours_ago=9, sequence=0)

    await append_expert_run_message(
        user_id=user_id,
        expert_id=expert_id,
        content="Your workflow finished.",
        message_id=str(uuid.uuid4()),
        organization_id="org-idle",
        team_id=None,
        session_id=chat,
    )

    assert await _last_used(user_id, expert_id) == NOW - timedelta(hours=9)


async def test_three_failed_runs_in_a_row_pause_the_instruction(owner_and_expert):
    user_id, expert_id = owner_and_expert
    row = await idle.set_idle_instruction(
        user_id, expert_id, idle.IdleInstructionInput(prompt="Check the inbox.")
    )

    for _ in range(idle.PAUSE_AFTER):
        await idle.record_idle_run_outcome(row.id, user_id, failed=True)

    after = await idle.get_idle_instruction(user_id, expert_id)
    assert after is not None
    assert (after.paused, after.last_skip_reason) == (True, idle.SKIP_FAILING)


async def test_a_second_claim_of_the_same_snapshot_loses(owner_and_expert):
    user_id, expert_id = owner_and_expert
    row = await idle.set_idle_instruction(
        user_id, expert_id, idle.IdleInstructionInput(prompt="Check the inbox.")
    )

    first, second = await asyncio.gather(
        *(
            idle.claim_idle_instruction(row.id, None, NOW, row.updated_at)
            for _ in range(2)
        )
    )

    assert sorted([first, second]) == [False, True]
