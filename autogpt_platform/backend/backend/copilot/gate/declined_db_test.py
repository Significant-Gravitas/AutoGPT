"""A rejected shell command against Postgres and Redis: what its card leaves behind, and
which later commands that holds."""

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from prisma.enums import ReviewStatus
from prisma.models import PendingHumanReview

from backend.copilot.gate import held
from backend.copilot.gate.declined_harness_test import (
    ALIKE,
    SAME,
    SHIP,
    WHY,
    Stage,
    playing,
)
from backend.copilot.model import (
    ChatSession,
    get_chat_session,
    update_session_autopilot_mode,
    upsert_chat_session,
)
from backend.copilot.pending_messages import PendingMessage
from backend.data.db_accessors import review_db


@pytest.fixture
def stage() -> Iterator[Stage]:
    fake = Stage()
    with playing(fake):
        yield fake


@pytest.mark.asyncio(loop_scope="session")
async def test_one_rejected_command_asks_again_and_the_others_run(
    setup_test_user, test_user_id, stage
):
    """The whole life of a rejection: the command is held and rejected, others run, it and
    another way to do it ask in words that are true, approving that way lets only that one
    be, and once approved itself it is a command like any other."""
    chat = await _auto_chat(test_user_id)
    upload = "./scripts/upload.sh"
    stage.alike[upload] = 0.9

    assert await _reason_held(stage, chat, SHIP) == WHY
    assert await _answered(chat, ReviewStatus.REJECTED) == "rejected"
    assert await _reason_held(stage, chat, "ls") is None

    assert await _reason_held(stage, chat, upload) == ALIKE
    assert await _answered(chat, ReviewStatus.APPROVED) == "approved"
    assert await _reason_held(stage, chat, upload) is None

    assert await _reason_held(stage, chat, SHIP) == SAME
    assert await _answered(chat, ReviewStatus.APPROVED) == "approved"
    assert stage.shell.ran == ["ls", upload, upload, SHIP]
    assert await _reason_held(stage, chat, SHIP) == WHY


async def _auto_chat(user_id: str) -> ChatSession:
    chat = await upsert_chat_session(ChatSession.new(user_id=user_id, dry_run=False))
    await update_session_autopilot_mode(chat.session_id, user_id, "auto")
    return await _reloaded(chat)


async def _reloaded(chat: ChatSession) -> ChatSession:
    found = await get_chat_session(chat.session_id, chat.user_id)
    assert found is not None
    return found


async def _reason_held(stage: Stage, chat: ChatSession, command: str) -> str | None:
    """What the command's card says; None when it ran."""
    before = len(stage.shell.ran)
    await stage.shell.execute(chat.user_id, chat, "call-1", command=command)
    cards = await review_db().get_pending_reviews_for_chat_session(
        chat.session_id, chat.user_id
    )
    if len(stage.shell.ran) > before:
        assert cards == []
        return None
    [card] = cards
    return card.payload["reason"]


async def _answered(chat: ChatSession, status: ReviewStatus) -> str:
    """The user answers the open card; what the next turn is told became of it."""
    await PendingHumanReview.prisma().update_many(
        where={"chatSessionId": chat.session_id, "status": ReviewStatus.WAITING},
        data={"status": status, "reviewedAt": datetime.now(UTC)},
    )
    told: list[PendingMessage] = []
    async for _ in held.resolve_answered(chat.user_id, chat, told.append):
        pass
    [late] = told
    outcome: dict[str, Any] = late.metadata["held_call"]
    return outcome["outcome"]
