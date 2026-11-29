"""A share token never reads an onboarding interview: each public read by
token answers as it does for a token that shares nothing."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from prisma.models import ChatSession as PrismaChatSession
from prisma.models import SharedChatFile, UserWorkspace, UserWorkspaceFile

from backend.copilot.model import ONBOARDING_INTERVIEW_KIND
from backend.copilot.sharing import db
from backend.copilot.sharing.db import (
    get_chat_session_by_share_token,
    get_shared_chat_file,
    get_shared_chat_messages_paginated,
)

TOKEN = "550e8400-e29b-41d4-a716-446655440000"
FILE_ID = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"


def _session(metadata: dict) -> PrismaChatSession:
    now = datetime.now(UTC)
    return PrismaChatSession.model_construct(
        id="sess-shared",
        createdAt=now,
        updatedAt=now,
        userId="user-1",
        credentials={},
        successfulAgentRuns={},
        successfulAgentSchedules={},
        totalPromptTokens=0,
        totalCompletionTokens=0,
        metadata=metadata,
        chatStatus="idle",
        isPinned=False,
        isShared=True,
        shareToken=TOKEN,
        sharedAt=now,
        autoShareExecutions=False,
    )


_INTERVIEW = {"kind": ONBOARDING_INTERVIEW_KIND}


@pytest.fixture
def session_lookup():
    with patch.object(PrismaChatSession, "prisma") as session_prisma:
        yield session_prisma.return_value


@pytest.mark.asyncio
async def test_a_token_on_an_interview_reads_no_session_header(session_lookup):
    session_lookup.find_first = AsyncMock(return_value=_session(_INTERVIEW))

    assert await get_chat_session_by_share_token(TOKEN) is None


@pytest.mark.asyncio
async def test_a_token_on_an_interview_reads_no_messages(session_lookup):
    session_lookup.find_first = AsyncMock(return_value=_session(_INTERVIEW))
    with patch.object(db, "get_chat_messages_paginated", AsyncMock()) as read_page:
        assert await get_shared_chat_messages_paginated(TOKEN) is None

    read_page.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_token_on_an_ordinary_chat_still_reads_its_messages(session_lookup):
    session_lookup.find_first = AsyncMock(return_value=_session({}))
    page = SimpleNamespace(messages=[], has_more=False, oldest_sequence=None)
    with patch.object(
        db, "get_chat_messages_paginated", AsyncMock(return_value=page)
    ) as read_page:
        result = await get_shared_chat_messages_paginated(TOKEN)

    assert result is not None
    read_page.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_allowlisted_file_of_an_interview_is_not_served():
    record = SimpleNamespace(
        sessionId="sess-shared",
        File=SimpleNamespace(),
        Session=_session(_INTERVIEW),
    )
    with (
        patch.object(SharedChatFile, "prisma") as file_prisma,
        patch.object(db, "_is_shareable", return_value=True),
    ):
        file_prisma.return_value.find_first = AsyncMock(return_value=record)

        assert await get_shared_chat_file(TOKEN, FILE_ID) is None

    include = file_prisma.return_value.find_first.await_args.kwargs["include"]
    assert include == {"File": True, "Session": True}


@pytest.mark.asyncio
async def test_an_allowlisted_file_of_an_ordinary_chat_is_served():
    record = SimpleNamespace(
        sessionId="sess-shared", File=SimpleNamespace(), Session=_session({})
    )
    with (
        patch.object(SharedChatFile, "prisma") as file_prisma,
        patch.object(db, "_is_shareable", return_value=True),
    ):
        file_prisma.return_value.find_first = AsyncMock(return_value=record)

        assert await get_shared_chat_file(TOKEN, FILE_ID) == "sess-shared"


@pytest.mark.asyncio
async def test_a_file_an_interview_names_is_not_found_by_rescanning_it(
    session_lookup,
):
    session_lookup.find_first = AsyncMock(return_value=_session(_INTERVIEW))
    with (
        patch.object(SharedChatFile, "prisma") as file_prisma,
        patch.object(UserWorkspace, "prisma") as workspace_prisma,
        patch.object(UserWorkspaceFile, "prisma") as workspace_file_prisma,
        patch.object(
            db, "_file_referenced_in_session", AsyncMock(return_value=True)
        ) as referenced,
    ):
        file_prisma.return_value.find_first = AsyncMock(return_value=None)
        file_prisma.return_value.create = AsyncMock()
        workspace_prisma.return_value.find_unique = AsyncMock()
        workspace_file_prisma.return_value.find_first = AsyncMock()

        assert await get_shared_chat_file(TOKEN, FILE_ID) is None

    referenced.assert_not_awaited()
    file_prisma.return_value.create.assert_not_awaited()
