"""Unit tests for copilot.db — paginated message queries."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import ResourceVisibility
from prisma.errors import UniqueViolationError
from prisma.models import ChatMessage as PrismaChatMessage
from prisma.models import ChatSession as PrismaChatSession

from backend.copilot.db import (
    MAX_LOADED_CHAT_MESSAGE_BYTES,
    ChatSessionSource,
    PaginatedMessages,
    _Fit,
    add_chat_messages_batch,
    chat_message_has_assistant_reply,
    get_chat_messages_paginated,
    get_chat_session_sources,
    get_user_chat_sessions,
    iter_chat_message_pages,
    set_turn_duration,
    update_chat_message_tool_calls,
    update_chat_session,
    update_chat_session_llm_route,
    update_chat_session_pinned,
    update_message_content_by_sequence,
)
from backend.copilot.model import ChatMessage as CopilotChatMessage
from backend.copilot.model import (
    ChatSession,
    ChatSessionInfo,
    ChatSessionSaveFields,
    get_chat_session,
    invalidate_session_cache,
    upsert_chat_session,
)
from backend.data.db import transaction
from backend.util.exceptions import NotAuthorizedError


@asynccontextmanager
async def _unlocked_session(_session_id: str):
    yield


def _make_msg(
    sequence: int,
    role: str = "assistant",
    content: str | None = "hello",
    tool_calls: Any = None,
) -> PrismaChatMessage:
    """Build a minimal PrismaChatMessage for testing."""
    return PrismaChatMessage(
        id=f"msg-{sequence}",
        createdAt=datetime.now(UTC),
        sessionId="sess-1",
        role=role,
        content=content,
        sequence=sequence,
        toolCalls=tool_calls,
        name=None,
        toolCallId=None,
        refusal=None,
        functionCall=None,
    )


def _make_session(
    session_id: str = "sess-1",
    user_id: str = "user-1",
    messages: list[PrismaChatMessage] | None = None,
) -> PrismaChatSession:
    """Build a minimal PrismaChatSession for testing."""
    now = datetime.now(UTC)
    session = PrismaChatSession.model_construct(
        id=session_id,
        createdAt=now,
        updatedAt=now,
        userId=user_id,
        credentials={},
        successfulAgentRuns={},
        successfulAgentSchedules={},
        totalPromptTokens=0,
        totalCompletionTokens=0,
        title=None,
        metadata={},
        chatStatus="idle",
        isPinned=False,
        isMultiplayer=False,
        # Sharing fields added by the chat-sharing PR — even with
        # ``model_construct`` Pydantic v2 still validates required
        # non-optional columns, so the mock needs them explicitly.
        isShared=False,
        shareToken=None,
        sharedAt=None,
        autoShareExecutions=False,
        Messages=messages or [],
        organizationId="org-1",
    )
    return session


@pytest.mark.asyncio
@pytest.mark.parametrize(("affected", "expected"), [(1, True), (0, False)])
async def test_update_chat_session_llm_route_merges_metadata_atomically(
    affected: int, expected: bool
) -> None:
    execute = AsyncMock(return_value=affected)

    with patch("backend.copilot.db.db.execute_raw_with_schema", execute):
        result = await update_chat_session_llm_route(
            "sess-1", "user-1", "codex", "cred-1"
        )

    assert result is expected
    sql, *params = execute.await_args.args
    assert "COALESCE" in sql
    assert "jsonb_build_object" in sql
    assert '"updatedAt" = NOW()' in sql
    assert params == ["sess-1", "user-1", "codex", "cred-1"]


@pytest.mark.asyncio
async def test_update_chat_session_writes_only_the_columns_it_is_given():
    """A field left as ``None`` keeps its column as it is, so a partial update
    never blanks the session's other fields."""
    with patch.object(PrismaChatSession, "prisma") as mock_prisma:
        mock_prisma.return_value.update = AsyncMock(return_value=None)

        await update_chat_session(
            "sess-1",
            title="Plans",
            organization_id="org-1",
            team_id=None,
            update_tenancy=True,
        )

    data = mock_prisma.return_value.update.await_args.kwargs["data"]
    assert set(data) == {"updatedAt", "title", "organizationId", "teamId"}
    assert (data["title"], data["organizationId"], data["teamId"]) == (
        "Plans",
        "org-1",
        None,
    )


@pytest.mark.asyncio
async def test_chat_message_has_assistant_reply_distinguishes_delivery_state():
    kickoff = _make_msg(3, role="user", content="kickoff")
    assistant = _make_msg(4, role="assistant", content="ready")
    find_first = AsyncMock(side_effect=[kickoff, assistant])

    with patch.object(
        PrismaChatMessage,
        "prisma",
        return_value=AsyncMock(find_first=find_first),
    ):
        result = await chat_message_has_assistant_reply("msg-3", "sess-1")

    assert result is True
    assert find_first.await_args_list[1].kwargs["where"] == {
        "sessionId": "sess-1",
        "role": "assistant",
        "sequence": {"gt": 3},
    }


@pytest.mark.asyncio
async def test_chat_message_has_assistant_reply_reports_missing_and_orphaned():
    missing = AsyncMock(return_value=None)
    with patch.object(
        PrismaChatMessage,
        "prisma",
        return_value=AsyncMock(find_first=missing),
    ):
        assert await chat_message_has_assistant_reply("missing", "sess-1") is None

    kickoff = _make_msg(3, role="user", content="kickoff")
    orphaned = AsyncMock(side_effect=[kickoff, None])
    with patch.object(
        PrismaChatMessage,
        "prisma",
        return_value=AsyncMock(find_first=orphaned),
    ):
        assert await chat_message_has_assistant_reply("msg-3", "sess-1") is False


SESSION_ID = "sess-1"


@pytest.fixture()
def mock_db():
    """Patch ChatSession.prisma().find_first and ChatMessage.prisma().find_many.

    find_first is used for the main query (session + included messages).
    find_many is used only for boundary expansion queries.
    The byte-budget size query reports that every row fits.
    """
    with (
        patch.object(PrismaChatSession, "prisma") as mock_session_prisma,
        patch.object(PrismaChatMessage, "prisma") as mock_msg_prisma,
        patch(
            "backend.copilot.db._newest_rows_within",
            AsyncMock(
                side_effect=lambda _session_id, limit, *_, **__: _Fit(limit, False, 0)
            ),
        ),
    ):
        find_first = AsyncMock()
        mock_session_prisma.return_value.find_first = find_first

        find_many = AsyncMock(return_value=[])
        mock_msg_prisma.return_value.find_many = find_many

        yield find_first, find_many


# ---------- Basic pagination ----------


@pytest.mark.asyncio
async def test_basic_page_returns_messages_ascending(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """Messages are returned in ascending sequence order."""
    find_first, _ = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(3), _make_msg(2), _make_msg(1)],
    )

    page = await get_chat_messages_paginated(SESSION_ID, limit=5)

    assert isinstance(page, PaginatedMessages)
    assert [m.sequence for m in page.messages] == [1, 2, 3]
    assert page.has_more is False
    assert page.oldest_sequence == 1


@pytest.mark.asyncio
async def test_has_more_when_results_exceed_limit(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """has_more is True when DB returns more than limit items."""
    find_first, _ = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(3), _make_msg(2), _make_msg(1)],
    )

    page = await get_chat_messages_paginated(SESSION_ID, limit=2)

    assert page is not None
    assert page.has_more is True
    assert len(page.messages) == 2
    assert [m.sequence for m in page.messages] == [2, 3]


@pytest.mark.asyncio
async def test_empty_session_returns_no_messages(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    find_first, _ = mock_db
    find_first.return_value = _make_session(messages=[])

    page = await get_chat_messages_paginated(SESSION_ID, limit=50)

    assert page is not None
    assert page.messages == []
    assert page.has_more is False
    assert page.oldest_sequence is None


@pytest.mark.asyncio
async def test_before_sequence_filters_correctly(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """before_sequence is passed as a where filter inside the Messages include."""
    find_first, _ = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(2), _make_msg(1)],
    )

    await get_chat_messages_paginated(SESSION_ID, limit=50, before_sequence=5)

    call_kwargs = find_first.call_args
    include = call_kwargs.kwargs.get("include") or call_kwargs[1].get("include")
    assert include["Messages"]["where"] == {"sequence": {"lt": 5}}


@pytest.mark.asyncio
async def test_no_where_on_messages_without_before_sequence(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """Without before_sequence, the Messages include has no where clause."""
    find_first, _ = mock_db
    find_first.return_value = _make_session(messages=[_make_msg(1)])

    await get_chat_messages_paginated(SESSION_ID, limit=50)

    call_kwargs = find_first.call_args
    include = call_kwargs.kwargs.get("include") or call_kwargs[1].get("include")
    assert "where" not in include["Messages"]


# ---------- Byte budget ----------


@pytest.mark.asyncio
async def test_byte_budget_lowers_limit_and_reports_has_more():
    """Rows past the byte budget are not fetched; the page says there are more."""
    size_query = AsyncMock(return_value=[{"fit": 2, "rows": 3, "size": 900}])
    with (
        patch.object(PrismaChatSession, "prisma") as mock_session_prisma,
        patch("backend.copilot.db.db.query_raw_with_schema", size_query),
    ):
        find_first = AsyncMock(
            return_value=_make_session(messages=[_make_msg(9), _make_msg(8)])
        )
        mock_session_prisma.return_value.find_first = find_first

        page = await get_chat_messages_paginated(
            SESSION_ID, limit=50, before_sequence=10
        )

    assert find_first.call_args.kwargs["include"]["Messages"]["take"] == 2
    assert page is not None
    assert [m.sequence for m in page.messages] == [8, 9]
    assert page.has_more is True
    assert page.oldest_sequence == 8
    sql, *params = size_query.call_args.args
    assert '"sequence" < $2::int' in sql
    # 51 rows sized to learn a 52nd exists, 50 of them charged to the page.
    assert params == [SESSION_ID, 10, 51, MAX_LOADED_CHAT_MESSAGE_BYTES, 50]


@pytest.mark.asyncio
async def test_byte_budget_keeps_the_limit_when_no_rows_are_stored():
    with (
        patch.object(PrismaChatSession, "prisma") as mock_session_prisma,
        patch(
            "backend.copilot.db.db.query_raw_with_schema",
            AsyncMock(return_value=[{"fit": 0, "rows": 0, "size": 0}]),
        ),
    ):
        find_first = AsyncMock(return_value=_make_session(messages=[]))
        mock_session_prisma.return_value.find_first = find_first

        await get_chat_messages_paginated(SESSION_ID, limit=50)

    assert find_first.call_args.kwargs["include"]["Messages"]["take"] == 51


@pytest.mark.asyncio
async def test_byte_budget_always_leaves_one_row():
    """A newest row larger than the whole budget is still returned, so paging
    never stalls on it."""
    with (
        patch.object(PrismaChatSession, "prisma") as mock_session_prisma,
        patch(
            "backend.copilot.db.db.query_raw_with_schema",
            AsyncMock(return_value=[{"fit": 0, "rows": 2, "size": 900}]),
        ),
    ):
        find_first = AsyncMock(return_value=_make_session(messages=[_make_msg(9)]))
        mock_session_prisma.return_value.find_first = find_first

        page = await get_chat_messages_paginated(SESSION_ID, limit=50)

    assert find_first.call_args.kwargs["include"]["Messages"]["take"] == 1
    assert page is not None
    assert [m.sequence for m in page.messages] == [9]
    assert page.has_more is True


@pytest.mark.asyncio
async def test_one_oversized_row_alone_in_the_window_reports_no_more():
    """The one-row floor can take the whole window: a single row larger than
    the budget leaves nothing older, so the page must not claim a cap hit."""
    with (
        patch.object(PrismaChatSession, "prisma") as mock_session_prisma,
        patch(
            "backend.copilot.db.db.query_raw_with_schema",
            AsyncMock(return_value=[{"fit": 0, "rows": 1, "size": 5_000_000}]),
        ),
    ):
        find_first = AsyncMock(return_value=_make_session(messages=[_make_msg(0)]))
        mock_session_prisma.return_value.find_first = find_first

        page = await get_chat_messages_paginated(SESSION_ID, limit=50)

    assert find_first.call_args.kwargs["include"]["Messages"]["take"] == 1
    assert page is not None
    assert [m.sequence for m in page.messages] == [0]
    assert page.has_more is False


@pytest.mark.asyncio(loop_scope="session")
async def test_byte_budget_bounds_whole_session_load(setup_test_user, test_user_id):
    """The eager session load stops at the byte budget, not only at the row
    cap: content and metadata both count, and the newest rows are kept."""
    session = ChatSession.new(user_id=test_user_id, dry_run=False)
    session.messages = [
        CopilotChatMessage(role="user", content="x" * 1000, metadata={"n": "y" * 1000})
        for _ in range(20)
    ]
    session = await upsert_chat_session(session)
    await invalidate_session_cache(session.session_id)

    with patch("backend.copilot.db.MAX_LOADED_CHAT_MESSAGE_BYTES", 10_000):
        loaded = await get_chat_session(session.session_id, test_user_id)
        page = await get_chat_messages_paginated(
            session.session_id, limit=3, before_sequence=10, user_id=test_user_id
        )
        window = await get_chat_messages_paginated(
            session.session_id,
            limit=20,
            user_id=test_user_id,
            after_sequence=2,
            before_sequence=12,
        )
        picked = await get_chat_messages_paginated(
            session.session_id,
            limit=20,
            user_id=test_user_id,
            message_sequences=[3, 5, 7, 9, 11, 13],
        )
        pages = [
            [row.sequence for row in rows]
            async for rows in iter_chat_message_pages(session.session_id)
        ]
    await invalidate_session_cache(session.session_id)

    # Each row stores a little over 2,000 bytes, so four fit in 10,000.
    assert loaded is not None
    assert [m.sequence for m in loaded.messages] == [16, 17, 18, 19]
    # Under the budget the row limit decides, as before.
    assert page is not None
    assert [m.sequence for m in page.messages] == [7, 8, 9]
    assert page.has_more is True
    # A range keeps its newest rows that fit.
    assert window is not None
    assert [m.sequence for m in window.messages] == [8, 9, 10, 11]
    assert window.has_more is True
    # So does a selection of exact rows.
    assert picked is not None
    assert [m.sequence for m in picked.messages] == [7, 9, 11, 13]
    assert picked.has_more is True
    # A whole-chat read sees every row, a budget's worth at a time.
    assert pages == [
        [19, 18, 17, 16],
        [15, 14, 13, 12],
        [11, 10, 9, 8],
        [7, 6, 5, 4],
        [3, 2, 1, 0],
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_the_pager_sizes_and_reads_inside_the_callers_transaction(
    setup_test_user, test_user_id
):
    """A share scans the chat under its row lock, so both of the pager's queries
    must run in that transaction: a row only it can see is sized and returned."""
    session = ChatSession.new(user_id=test_user_id, dry_run=False)
    session.messages = [CopilotChatMessage(role="user", content="x" * 1000)]
    session = await upsert_chat_session(session)
    await invalidate_session_cache(session.session_id)

    with patch("backend.copilot.db.MAX_LOADED_CHAT_MESSAGE_BYTES", 1_500):
        async with transaction() as tx:
            await PrismaChatMessage.prisma(tx).create(
                data={
                    "sessionId": session.session_id,
                    "role": "user",
                    "content": "y" * 1000,
                    "sequence": 1,
                }
            )
            pages = [
                [row.sequence for row in rows]
                async for rows in iter_chat_message_pages(session.session_id, tx=tx)
            ]

    assert pages == [[1], [0]]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_page_is_charged_only_for_the_rows_it_returns(
    setup_test_user, test_user_id
):
    """A page sizes one row past itself to learn older rows exist, then drops
    that row, so the bytes it reports cover what it returns and the expansions
    start from the budget that is really left."""
    session = ChatSession.new(user_id=test_user_id, dry_run=False)
    session.messages = [
        CopilotChatMessage(role="user", content="x" * 1000) for _ in range(8)
    ]
    session = await upsert_chat_session(session)
    await invalidate_session_cache(session.session_id)

    one = await get_chat_messages_paginated(
        session.session_id, limit=1, user_id=test_user_id
    )
    three = await get_chat_messages_paginated(
        session.session_id, limit=3, user_id=test_user_id
    )
    await invalidate_session_cache(session.session_id)

    assert one is not None and three is not None
    assert len(one.messages) == 1 and len(three.messages) == 3
    assert one.has_more is True and three.has_more is True
    # Every row stores the same bytes, so three of them weigh three times one —
    # never the probe row on top.
    assert three.loaded_bytes == 3 * one.loaded_bytes


@pytest.mark.asyncio
async def test_a_session_the_caller_cannot_see_is_not_sized():
    sized = AsyncMock()
    with (
        patch.object(PrismaChatSession, "prisma") as mock_session_prisma,
        patch("backend.copilot.db._newest_rows_within", sized),
    ):
        mock_session_prisma.return_value.find_first = AsyncMock(return_value=None)

        page = await get_chat_messages_paginated(SESSION_ID, user_id="someone-else")

    assert page is None
    sized.assert_not_awaited()


@pytest.mark.asyncio
async def test_expansions_fetch_within_what_the_page_left_of_the_budget(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """The page and each backward scan share one budget: every fetch is sized
    against what the ones before it left."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(messages=[_make_msg(5, role="tool")])
    find_many.side_effect = [[_make_msg(4, role="tool")], [_make_msg(3, role="user")]]
    sized = AsyncMock(
        side_effect=[_Fit(51, False, 3_000), _Fit(1, True, 500), _Fit(1, True, 200)]
    )

    with patch("backend.copilot.db._newest_rows_within", sized):
        page = await get_chat_messages_paginated(SESSION_ID, limit=50)

    assert [call.args[3] for call in sized.await_args_list] == [
        MAX_LOADED_CHAT_MESSAGE_BYTES,
        MAX_LOADED_CHAT_MESSAGE_BYTES - 3_000,
        MAX_LOADED_CHAT_MESSAGE_BYTES - 3_500,
    ]
    assert [call.kwargs["take"] for call in find_many.await_args_list] == [1, 1]
    assert page is not None
    assert [m.sequence for m in page.messages] == [3, 4, 5]


@pytest.mark.asyncio
async def test_a_scan_that_stops_part_way_is_charged_for_its_kept_rows(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """A batch the scan stops part-way through pays for the rows it keeps: the
    page must not be charged for the rows left behind the stopping one."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(messages=[_make_msg(9, role="tool")])
    find_many.side_effect = [
        [
            _make_msg(8, role="tool"),
            _make_msg(7, role="assistant"),
            _make_msg(6, role="user"),
        ]
    ]
    # The page, then the batch of three, then that same window bounded to the two
    # rows the scan keeps.
    sized = AsyncMock(
        side_effect=[
            _Fit(51, True, 1_000),
            _Fit(3, False, 3_000),
            _Fit(3, False, 2_000),
        ]
    )

    with patch("backend.copilot.db._newest_rows_within", sized):
        page = await get_chat_messages_paginated(SESSION_ID, limit=50)

    assert page is not None
    assert [m.sequence for m in page.messages] == [7, 8, 9]
    assert [call.kwargs.get("keep") for call in sized.await_args_list] == [50, None, 2]
    assert page.loaded_bytes == 3_000


@pytest.mark.asyncio
async def test_boundary_scan_reaches_the_owner_once_the_budget_is_spent(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """A page the byte budget cut mid-tool-group still gets its owning
    assistant. With nothing left of the budget every fetch is one row, so the
    scan has to keep going rather than stop on the first tool row it reads."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(messages=[_make_msg(9, role="tool")])
    find_many.side_effect = [
        [_make_msg(8, role="tool")],
        [_make_msg(7, role="tool")],
        [_make_msg(6, role="assistant")],
    ]

    # The page spends the whole budget, so every scan is down to its one-row
    # floor and has to read on with nothing left.
    sized = AsyncMock(
        side_effect=[
            _Fit(1, True, MAX_LOADED_CHAT_MESSAGE_BYTES),
            _Fit(1, True, 900),
            _Fit(1, True, 900),
            _Fit(1, True, 900),
        ]
    )

    with patch("backend.copilot.db._newest_rows_within", sized):
        page = await get_chat_messages_paginated(SESSION_ID, limit=50)

    assert page is not None
    assert [m.sequence for m in page.messages] == [6, 7, 8, 9]
    assert [call.kwargs["take"] for call in find_many.await_args_list] == [1, 1, 1]
    # Nothing left of the budget from the first scan on.
    assert [call.args[3] for call in sized.await_args_list] == [
        MAX_LOADED_CHAT_MESSAGE_BYTES,
        0,
        -900,
        -1_800,
    ]


@pytest.mark.asyncio
async def test_visibility_scan_reaches_a_message_once_the_budget_is_spent(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """A page of nothing but tool rows still carries a message to render, which
    the frontend needs to draw any bubble at all for the turn: the visibility
    scan keeps going a row at a time after the budget is gone."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(messages=[_make_msg(9, role="tool")])
    find_many.side_effect = [
        # The boundary scan stops on its own row limit without an owner...
        [_make_msg(8, role="tool")],
        # ...so the visibility scan walks back to the user message.
        [_make_msg(7, role="tool")],
        [_make_msg(6, role="user")],
    ]

    # The page spends the whole budget, so every scan is down to its one-row
    # floor and has to read on with nothing left.
    sized = AsyncMock(
        side_effect=[
            _Fit(1, True, MAX_LOADED_CHAT_MESSAGE_BYTES),
            _Fit(1, True, 900),
            _Fit(1, True, 900),
            _Fit(1, True, 900),
        ]
    )

    with (
        patch("backend.copilot.db._BOUNDARY_SCAN_LIMIT", 1),
        patch("backend.copilot.db._newest_rows_within", sized),
    ):
        page = await get_chat_messages_paginated(SESSION_ID, limit=50)

    assert page is not None
    assert [m.sequence for m in page.messages] == [6, 7, 8, 9]
    assert [m.role for m in page.messages][0] == "user"


# ---------- Visibility guarantee ----------


@pytest.mark.asyncio
async def test_visibility_expands_when_all_tool_messages(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """When the entire page is tool messages, expand backward to find
    at least one visible (user/assistant) message so the chat isn't blank."""
    find_first, find_many = mock_db
    # Newest 3 messages are all tool messages (DESC → reversed to ASC)
    find_first.return_value = _make_session(
        messages=[
            _make_msg(12, role="tool"),
            _make_msg(11, role="tool"),
            _make_msg(10, role="tool"),
        ],
    )
    # Boundary expansion finds the owning assistant first (boundary fix),
    # then visibility expansion finds a user message further back
    find_many.side_effect = [
        # First call: boundary fix (oldest msg is tool → find owner)
        [_make_msg(9, role="tool"), _make_msg(8, role="tool")],
        # Second call: visibility expansion (still all tool → find visible)
        [_make_msg(7, role="tool"), _make_msg(6, role="assistant")],
    ]

    page = await get_chat_messages_paginated(SESSION_ID, limit=3)

    assert page is not None
    # Should include the expanded messages + original tool messages
    roles = [m.role for m in page.messages]
    assert "assistant" in roles or "user" in roles
    assert page.has_more is True


@pytest.mark.asyncio
async def test_no_visibility_expansion_when_visible_messages_present(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """No visibility expansion needed when page already has visible messages."""
    find_first, find_many = mock_db
    # Page has an assistant message among tool messages
    find_first.return_value = _make_session(
        messages=[
            _make_msg(5, role="tool"),
            _make_msg(4, role="assistant"),
            _make_msg(3, role="user"),
        ],
    )

    page = await get_chat_messages_paginated(SESSION_ID, limit=3)

    assert page is not None
    # Boundary expansion might fire (oldest is tool), but NOT visibility
    assert [m.sequence for m in page.messages][0] <= 3


@pytest.mark.asyncio
async def test_visibility_no_expansion_when_no_earlier_messages(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """When the page is all tool messages but there are no earlier messages
    in the DB, visibility expansion returns early without changes."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(1, role="tool"), _make_msg(0, role="tool")],
    )
    # Boundary expansion: no earlier messages
    # Visibility expansion: no earlier messages
    find_many.side_effect = [[], []]

    page = await get_chat_messages_paginated(SESSION_ID, limit=2)

    assert page is not None
    assert all(m.role == "tool" for m in page.messages)


@pytest.mark.asyncio
async def test_visibility_expansion_reaches_seq_zero(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """When visibility expansion finds a visible message at sequence 0,
    has_more should be False."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(5, role="tool"), _make_msg(4, role="tool")],
    )
    find_many.side_effect = [
        # Boundary expansion
        [_make_msg(3, role="tool")],
        # Visibility expansion — finds user at seq 0
        [
            _make_msg(2, role="tool"),
            _make_msg(1, role="tool"),
            _make_msg(0, role="user"),
        ],
    ]

    page = await get_chat_messages_paginated(SESSION_ID, limit=2)

    assert page is not None
    assert page.messages[0].role == "user"
    assert page.messages[0].sequence == 0
    assert page.has_more is False


@pytest.mark.asyncio
async def test_visibility_expansion_with_user_id(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """Visibility expansion passes user_id filter to the boundary query."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(10, role="tool")],
    )
    find_many.side_effect = [
        # Boundary expansion
        [_make_msg(9, role="tool")],
        # Visibility expansion
        [_make_msg(8, role="assistant")],
    ]

    await get_chat_messages_paginated(SESSION_ID, limit=1, user_id="user-abc")

    # Both find_many calls should include the user_id session filter
    for call in find_many.call_args_list:
        where = call.kwargs.get("where") or call[1].get("where")
        assert "Session" in where
        assert where["Session"] == {"is": {"userId": "user-abc"}}


@pytest.mark.asyncio
async def test_user_id_filter_applied_to_session_where(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """user_id adds a userId filter to the session-level where clause."""
    find_first, _ = mock_db
    find_first.return_value = _make_session(messages=[_make_msg(1)])

    await get_chat_messages_paginated(SESSION_ID, limit=50, user_id="user-abc")

    call_kwargs = find_first.call_args
    where = call_kwargs.kwargs.get("where") or call_kwargs[1].get("where")
    assert where["userId"] == "user-abc"


@pytest.mark.asyncio
async def test_session_not_found_returns_none(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """Returns None when session doesn't exist or user doesn't own it."""
    find_first, _ = mock_db
    find_first.return_value = None

    page = await get_chat_messages_paginated(SESSION_ID, limit=50)

    assert page is None


@pytest.mark.asyncio
async def test_session_info_included_in_result(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """PaginatedMessages includes session metadata."""
    find_first, _ = mock_db
    find_first.return_value = _make_session(messages=[_make_msg(1)])

    page = await get_chat_messages_paginated(SESSION_ID, limit=50)

    assert page is not None
    assert page.session.session_id == SESSION_ID


# ---------- Backward boundary expansion ----------


@pytest.mark.asyncio
async def test_boundary_expansion_includes_assistant(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """When page starts with a tool message, expand backward to include
    the owning assistant message."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(5, role="tool"), _make_msg(4, role="tool")],
    )
    find_many.return_value = [_make_msg(3, role="assistant")]

    page = await get_chat_messages_paginated(SESSION_ID, limit=5)

    assert page is not None
    assert [m.sequence for m in page.messages] == [3, 4, 5]
    assert page.messages[0].role == "assistant"
    assert page.oldest_sequence == 3


@pytest.mark.asyncio
async def test_boundary_expansion_includes_multiple_tool_msgs(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """Boundary expansion scans past consecutive tool messages to find
    the owning assistant."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(7, role="tool")],
    )
    find_many.return_value = [
        _make_msg(6, role="tool"),
        _make_msg(5, role="tool"),
        _make_msg(4, role="assistant"),
    ]

    page = await get_chat_messages_paginated(SESSION_ID, limit=5)

    assert page is not None
    assert [m.sequence for m in page.messages] == [4, 5, 6, 7]
    assert page.messages[0].role == "assistant"


@pytest.mark.asyncio
async def test_boundary_expansion_sets_has_more_when_not_at_start(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """After boundary expansion, has_more=True if expanded msgs aren't at seq 0."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(3, role="tool")],
    )
    find_many.return_value = [_make_msg(2, role="assistant")]

    page = await get_chat_messages_paginated(SESSION_ID, limit=5)

    assert page is not None
    assert page.has_more is True


@pytest.mark.asyncio
async def test_boundary_expansion_no_has_more_at_conversation_start(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """has_more stays False when boundary expansion reaches seq 0."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(1, role="tool")],
    )
    find_many.return_value = [_make_msg(0, role="assistant")]

    page = await get_chat_messages_paginated(SESSION_ID, limit=5)

    assert page is not None
    assert page.has_more is False
    assert page.oldest_sequence == 0


@pytest.mark.asyncio
async def test_no_boundary_expansion_when_first_msg_not_tool(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """No boundary expansion when the first message is not a tool message."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(3, role="user"), _make_msg(2, role="assistant")],
    )

    page = await get_chat_messages_paginated(SESSION_ID, limit=5)

    assert page is not None
    assert find_many.call_count == 0
    assert [m.sequence for m in page.messages] == [2, 3]


@pytest.mark.asyncio
async def test_boundary_expansion_warns_when_no_owner_found(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    """When boundary scan doesn't find a non-tool message, a warning is logged
    and the boundary messages are still included."""
    find_first, find_many = mock_db
    find_first.return_value = _make_session(
        messages=[_make_msg(10, role="tool")],
    )
    find_many.return_value = [_make_msg(i, role="tool") for i in range(9, -1, -1)]

    with patch("backend.copilot.db.logger") as mock_logger:
        page = await get_chat_messages_paginated(SESSION_ID, limit=5)
        # Two warnings: boundary expansion + visibility expansion (all tool msgs)
        assert mock_logger.warning.call_count == 2

    assert page is not None
    assert page.messages[0].role == "tool"
    assert len(page.messages) > 1


# ---------- Turn duration (integration tests) ----------


@pytest.mark.asyncio(loop_scope="session")
async def test_set_turn_duration_updates_cache_in_place(setup_test_user, test_user_id):
    """set_turn_duration patches the cached session without invalidation.

    Verifies that after calling set_turn_duration the Redis-cached session
    reflects the updated durationMs on the last assistant message, without
    the cache having been deleted and re-populated (which could race with
    concurrent get_chat_session calls).
    """
    session = ChatSession.new(user_id=test_user_id, dry_run=False)
    session.messages = [
        CopilotChatMessage(role="user", content="hello"),
        CopilotChatMessage(role="assistant", content="hi there"),
    ]
    session = await upsert_chat_session(session)

    # Ensure the session is in cache
    cached = await get_chat_session(session.session_id, test_user_id)
    assert cached is not None
    assert cached.messages[-1].duration_ms is None

    # Update turn duration — should patch cache in-place
    await set_turn_duration(session.session_id, 1234)

    # Read from cache (not DB) — the cache should already have the update
    updated = await get_chat_session(session.session_id, test_user_id)
    assert updated is not None
    assistant_msgs = [m for m in updated.messages if m.role == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].duration_ms == 1234


@pytest.mark.asyncio(loop_scope="session")
async def test_set_turn_duration_no_assistant_message(setup_test_user, test_user_id):
    """set_turn_duration is a no-op when there are no assistant messages."""
    session = ChatSession.new(user_id=test_user_id, dry_run=False)
    session.messages = [
        CopilotChatMessage(role="user", content="hello"),
    ]
    session = await upsert_chat_session(session)

    # Should not raise
    await set_turn_duration(session.session_id, 5678)

    cached = await get_chat_session(session.session_id, test_user_id)
    assert cached is not None
    # User message should not have durationMs
    assert cached.messages[0].duration_ms is None


# ---------- Session fields saved with the rows (integration tests) ----------

_NEW_FIELDS = ChatSessionSaveFields(
    credentials={"github": {"id": "cred-1"}},
    successful_agent_runs={"graph-1": 2},
    successful_agent_schedules={"graph-2": 1},
    total_prompt_tokens=120,
    total_completion_tokens=30,
)


async def _saved_fields(session_id: str) -> ChatSessionSaveFields:
    row = await PrismaChatSession.prisma().find_unique(where={"id": session_id})
    assert row is not None
    info = ChatSessionInfo.from_db(row)
    return ChatSessionSaveFields(
        credentials=info.credentials,
        successful_agent_runs=info.successful_agent_runs,
        successful_agent_schedules=info.successful_agent_schedules,
        total_prompt_tokens=sum(u.prompt_tokens for u in info.usage),
        total_completion_tokens=sum(u.completion_tokens for u in info.usage),
    )


async def _session_with_one_message(user_id: str) -> ChatSession:
    session = ChatSession.new(user_id=user_id, dry_run=False)
    session.messages = [CopilotChatMessage(role="user", content="first")]
    return await upsert_chat_session(session)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("start_sequence", [0, 1])
async def test_a_message_batch_writes_the_session_fields_with_its_rows(
    setup_test_user, test_user_id, start_sequence: int
):
    session = await _session_with_one_message(test_user_id)

    await add_chat_messages_batch(
        session_id=session.session_id,
        messages=[{"role": "assistant", "content": "reply"}],
        start_sequence=start_sequence,
        session_fields=_NEW_FIELDS,
    )

    rows = await PrismaChatMessage.prisma().find_many(
        where={"sessionId": session.session_id}, order={"sequence": "asc"}
    )
    assert [(row.sequence, row.content) for row in rows] == [
        (0, "first"),
        (1, "reply"),
    ]
    assert await _saved_fields(session.session_id) == _NEW_FIELDS


@pytest.mark.asyncio(loop_scope="session")
async def test_a_message_batch_that_fails_writes_no_session_fields(
    setup_test_user, test_user_id
):
    """The fields commit with the rows or not at all: a repeated message id
    (how the route spots a resent message) leaves the session as it was."""
    session = await _session_with_one_message(test_user_id)
    before = await _saved_fields(session.session_id)
    saved = await PrismaChatMessage.prisma().find_first(
        where={"sessionId": session.session_id}
    )
    assert saved is not None and before != _NEW_FIELDS

    with pytest.raises(UniqueViolationError):
        await add_chat_messages_batch(
            session_id=session.session_id,
            messages=[{"id": saved.id, "role": "user", "content": "first"}],
            start_sequence=1,
            session_fields=_NEW_FIELDS,
        )

    assert await _saved_fields(session.session_id) == before


# ---------- update_message_content_by_sequence ----------


@pytest.mark.asyncio
async def test_update_message_content_by_sequence_success():
    """Returns True when update_many reports exactly one row updated."""
    with (
        patch.object(PrismaChatMessage, "prisma") as mock_prisma,
        patch("backend.copilot.db.sanitize_string", side_effect=lambda x: x),
    ):
        mock_prisma.return_value.update_many = AsyncMock(return_value=1)

        result = await update_message_content_by_sequence("sess-1", 0, "new content")

    assert result is True
    mock_prisma.return_value.update_many.assert_called_once_with(
        where={"sessionId": "sess-1", "sequence": 0},
        data={"content": "new content"},
    )


@pytest.mark.asyncio
async def test_update_message_content_by_sequence_not_found():
    """Returns False and logs a warning when no rows are updated."""
    with (
        patch.object(PrismaChatMessage, "prisma") as mock_prisma,
        patch("backend.copilot.db.logger") as mock_logger,
    ):
        mock_prisma.return_value.update_many = AsyncMock(return_value=0)

        result = await update_message_content_by_sequence("sess-1", 99, "content")

    assert result is False
    mock_logger.warning.assert_called_once()


@pytest.mark.asyncio
async def test_update_message_content_by_sequence_db_error():
    """Returns False and logs an error when the DB raises an exception."""
    with (
        patch.object(PrismaChatMessage, "prisma") as mock_prisma,
        patch("backend.copilot.db.logger") as mock_logger,
    ):
        mock_prisma.return_value.update_many = AsyncMock(
            side_effect=RuntimeError("db error")
        )

        result = await update_message_content_by_sequence("sess-1", 0, "content")

    assert result is False
    mock_logger.error.assert_called_once()


@pytest.mark.asyncio
async def test_update_message_content_by_sequence_multi_row_logs_error():
    """Returns True but logs an error when update_many touches more than one row."""
    with (
        patch.object(PrismaChatMessage, "prisma") as mock_prisma,
        patch("backend.copilot.db.logger") as mock_logger,
    ):
        mock_prisma.return_value.update_many = AsyncMock(return_value=2)

        result = await update_message_content_by_sequence("sess-1", 0, "content")

    assert result is True
    mock_logger.error.assert_called_once()


@pytest.mark.asyncio
async def test_update_message_content_by_sequence_sanitizes_content():
    """Verifies sanitize_string is applied to content before the DB write."""
    with (
        patch.object(PrismaChatMessage, "prisma") as mock_prisma,
        patch(
            "backend.copilot.db.sanitize_string", return_value="sanitized"
        ) as mock_sanitize,
    ):
        mock_prisma.return_value.update_many = AsyncMock(return_value=1)

        await update_message_content_by_sequence("sess-1", 0, "raw content")

    mock_sanitize.assert_called_once_with("raw content")
    mock_prisma.return_value.update_many.assert_called_once_with(
        where={"sessionId": "sess-1", "sequence": 0},
        data={"content": "sanitized"},
    )


# ---------- update_chat_session_pinned ----------


@pytest.mark.asyncio
async def test_update_chat_session_pinned_success():
    """Returns True and writes isPinned scoped to (session_id, user_id)."""
    update_many = AsyncMock(return_value=1)
    with patch.object(
        PrismaChatSession, "prisma", return_value=AsyncMock(update_many=update_many)
    ):
        result = await update_chat_session_pinned("sess-1", "user-abc", True)

    assert result is True
    update_many.assert_called_once_with(
        where={"id": "sess-1", "userId": "user-abc"},
        data={"isPinned": True},
    )


@pytest.mark.asyncio
async def test_update_chat_session_pinned_not_found():
    """Returns False when no row matches (session missing or wrong user)."""
    update_many = AsyncMock(return_value=0)
    with patch.object(
        PrismaChatSession, "prisma", return_value=AsyncMock(update_many=update_many)
    ):
        result = await update_chat_session_pinned("sess-1", "user-abc", False)

    assert result is False


# ---------- get_user_chat_sessions ordering ----------


@pytest.mark.asyncio
async def test_get_user_chat_sessions_orders_pinned_first():
    """Pinned sessions must be ordered ahead of unpinned, then by recency.

    The list uses raw SQL (Prisma's ``JsonFilter`` can't express the dream
    ``metadata->>'kind'`` exclusion), so the ordering lives in the ``ORDER
    BY`` clause rather than a Prisma ``order`` argument.
    """
    raw = AsyncMock(return_value=[])
    with patch("backend.copilot.db.db.query_raw_with_schema", raw):
        await get_user_chat_sessions("user-abc", limit=10, offset=0)

    query = raw.call_args.args[0]
    assert 'ORDER BY ("isPinned" AND "userId" = $1) DESC, "updatedAt" DESC' in query


# ---------- exact org-home session scope ----------

_EXACT_ORG_HOME_SCOPE_SQL = '"organizationId" = $2 AND "teamId" IS NULL'


@pytest.mark.asyncio
async def test_get_session_uses_exact_org_home_scope(
    mock_db: tuple[AsyncMock, AsyncMock],
):
    find_first, _ = mock_db
    find_first.return_value = _make_session(messages=[_make_msg(1)])

    await get_chat_messages_paginated(
        SESSION_ID, limit=50, user_id="user-abc", organization_id="shared-org"
    )

    where = find_first.call_args.kwargs["where"]
    assert where["userId"] == "user-abc"
    assert where["AND"] == [
        {"organizationId": "shared-org"},
        {"teamId": None},
    ]


@pytest.mark.asyncio
async def test_delete_uses_exact_org_home_scope():
    from backend.copilot.db import delete_chat_session

    delete_many = AsyncMock(return_value=1)
    find_first = AsyncMock(return_value=None)
    client = AsyncMock(delete_many=delete_many, find_first=find_first)
    with patch.object(PrismaChatSession, "prisma", return_value=client):
        deleted = await delete_chat_session(
            "sess-expert", user_id="user-abc", organization_id="shared-org"
        )

    assert deleted is True
    where = delete_many.call_args.kwargs["where"]
    assert where["userId"] == "user-abc"
    assert where["AND"] == [
        {"organizationId": "shared-org"},
        {"teamId": None},
    ]


@pytest.mark.asyncio
async def test_a_shared_chat_is_deleted_even_when_revoking_its_shares_fails():
    """The user asked for the delete, so a failed revoke doesn't refuse it:
    Sentry reports the shares to clean up, and a run the chat shared stops
    being served once no shared chat links it."""
    from backend.copilot.db import delete_chat_session

    session = _make_session("shared-session", "user-abc").model_copy(
        update={
            "isShared": True,
            "organizationId": "org-1",
            "teamId": "team-a",
        }
    )
    delete_many = AsyncMock(return_value=1)
    client = AsyncMock(
        delete_many=delete_many,
        find_first=AsyncMock(return_value=session),
    )
    revoke = AsyncMock(side_effect=RuntimeError("temporary failure"))

    @asynccontextmanager
    async def transaction():
        yield client

    with (
        patch.object(PrismaChatSession, "prisma", return_value=client),
        patch("backend.copilot.db.db.transaction", transaction),
        patch("backend.copilot.sharing.db.revoke_chat_session_share", revoke),
        patch("backend.copilot.db.sentry_sdk.capture_exception") as reported,
    ):
        deleted = await delete_chat_session(
            "shared-session",
            user_id="user-abc",
            organization_id="org-1",
            team_id="team-a",
        )

    assert deleted is True
    revoke.assert_awaited_once()
    reported.assert_called_once()
    where = delete_many.call_args.kwargs["where"]
    assert where["userId"] == "user-abc"
    assert where["AND"] == [{"organizationId": "org-1"}, {"teamId": "team-a"}]


@pytest.mark.asyncio
async def test_file_source_lookup_uses_the_chat_pages_org_scope():
    """A file links to its chat only where the chat page would open it: in
    the page's organization and team, and not archived. A reset expert's
    archived chat still names its expert."""
    rows = [
        PrismaChatSession.model_construct(
            id="sess-1", expertId=None, title="Plan", archivedAt=None
        ),
        PrismaChatSession.model_construct(
            id="sess-2",
            expertId="expert-1",
            title="Old plan",
            archivedAt=datetime.now(UTC),
        ),
    ]
    find_many = AsyncMock(return_value=rows)
    client = AsyncMock(find_many=find_many)
    with patch.object(PrismaChatSession, "prisma", return_value=client):
        sources = await get_chat_session_sources(
            "user-abc",
            ["sess-1", "sess-2"],
            organization_id="shared-org",
            team_id="team-a",
        )

    assert sources == {
        "sess-1": ChatSessionSource(expert_id=None, opens=True, title="Plan"),
        "sess-2": ChatSessionSource(expert_id="expert-1", opens=False, title=None),
    }
    where = find_many.call_args.kwargs["where"]
    assert where["id"] == {"in": ["sess-1", "sess-2"]}
    assert where["userId"] == "user-abc"
    assert where["AND"] == [{"organizationId": "shared-org"}, {"teamId": "team-a"}]


@pytest.mark.asyncio
async def test_list_uses_exact_org_home_scope():
    raw = AsyncMock(return_value=[])
    with patch("backend.copilot.db.db.query_raw_with_schema", raw):
        await get_user_chat_sessions(
            "user-abc", limit=10, offset=0, organization_id="shared-org"
        )

    query = raw.call_args.args[0]
    assert _EXACT_ORG_HOME_SCOPE_SQL in query


@pytest.mark.asyncio
async def test_session_count_matches_exact_org_home_scope():
    from backend.copilot.db import get_user_session_count

    raw = AsyncMock(return_value=[{"count": 0}])
    with patch("backend.copilot.db.db.query_raw_with_schema", raw):
        await get_user_session_count("user-abc", organization_id="shared-org")

    query = raw.call_args.args[0]
    assert _EXACT_ORG_HOME_SCOPE_SQL in query


@pytest.mark.asyncio
async def test_get_user_chat_sessions_can_order_by_strict_recency():
    raw = AsyncMock(return_value=[])
    with patch("backend.copilot.db.db.query_raw_with_schema", raw):
        await get_user_chat_sessions(
            "user-abc",
            limit=1,
            pinned_first=False,
        )

    query = raw.call_args.args[0]
    assert 'ORDER BY "updatedAt" DESC' in query
    assert 'ORDER BY ("isPinned"' not in query


# NOTE: previously this file had a separate suite for ``db.get_chat_session``
# (windowed eager-load). That function was removed in favour of going through
# ``get_chat_messages_paginated`` directly — see ``model._get_session_from_db``.
# Cap-hit + tool-pair boundary behaviour is now covered by the paginated tests
# above and the integration coverage in ``model_test.py``.


# ChatSession lifecycle primitives + add_chat_message.


@pytest.mark.asyncio
async def test_count_chat_sessions_by_status_filters_by_user_and_status() -> None:
    from backend.copilot.db import count_chat_sessions_by_status

    count = AsyncMock(return_value=3)
    with patch.object(PrismaChatSession, "prisma", return_value=AsyncMock(count=count)):
        result = await count_chat_sessions_by_status(user_id="u1", status="running")
    assert result == 3
    where = count.call_args.kwargs["where"]
    assert where == {"userId": "u1", "chatStatus": "running"}


@pytest.mark.asyncio
async def test_list_chat_sessions_by_status_returns_app_models_oldest_first() -> None:
    """Returns RPC-safe ``ChatSessionInfo`` rows (not raw Prisma) so the
    function can serve the dispatcher across the DatabaseManager RPC
    boundary from the CoPilotExecutor subprocess."""
    from backend.copilot.db import list_chat_sessions_by_status

    now = datetime.now(UTC)
    rows = [
        PrismaChatSession(
            id="s1",
            userId="u1",
            chatStatus="queued",
            createdAt=now,
            updatedAt=now,
            credentials="{}",
            successfulAgentRuns="{}",
            successfulAgentSchedules="{}",
            metadata="{}",
            totalPromptTokens=0,
            totalCompletionTokens=0,
            isPinned=False,
            isMultiplayer=False,
            isShared=False,
            shareToken=None,
            sharedAt=None,
            autoShareExecutions=False,
            visibility=ResourceVisibility.PRIVATE,
            organizationId="org-1",
        ),
        PrismaChatSession(
            id="s2",
            userId="u1",
            chatStatus="queued",
            createdAt=now,
            updatedAt=now,
            credentials="{}",
            successfulAgentRuns="{}",
            successfulAgentSchedules="{}",
            metadata="{}",
            totalPromptTokens=0,
            totalCompletionTokens=0,
            isPinned=False,
            isMultiplayer=False,
            isShared=False,
            shareToken=None,
            sharedAt=None,
            autoShareExecutions=False,
            visibility=ResourceVisibility.PRIVATE,
            organizationId="org-1",
        ),
    ]
    find_many = AsyncMock(return_value=rows)
    with patch.object(
        PrismaChatSession, "prisma", return_value=AsyncMock(find_many=find_many)
    ):
        result = await list_chat_sessions_by_status(user_id="u1", status="queued")
    assert [r.session_id for r in result] == ["s1", "s2"]
    assert all(r.chat_status == "queued" for r in result)
    kwargs = find_many.call_args.kwargs
    assert kwargs["where"] == {"userId": "u1", "chatStatus": "queued"}
    assert kwargs["order"] == {"updatedAt": "asc"}


@pytest.mark.asyncio
async def test_update_chat_session_status_owner_gated_returns_true_on_match() -> None:
    """User-initiated transition (cancel) gates on both ``chatStatus``
    AND ``userId`` — both guards in one atomic update."""
    from backend.copilot.db import update_chat_session_status

    update_many = AsyncMock(return_value=1)
    with patch.object(
        PrismaChatSession, "prisma", return_value=AsyncMock(update_many=update_many)
    ):
        ok = await update_chat_session_status(
            session_id="s1",
            expect_status="queued",
            status="idle",
            user_id="u1",
        )
    assert ok is True
    kwargs = update_many.call_args.kwargs
    assert kwargs["where"] == {"id": "s1", "chatStatus": "queued", "userId": "u1"}
    assert kwargs["data"] == {"chatStatus": "idle"}


@pytest.mark.asyncio
async def test_update_chat_session_status_returns_false_when_cas_fails() -> None:
    from backend.copilot.db import update_chat_session_status

    update_many = AsyncMock(return_value=0)
    with patch.object(
        PrismaChatSession, "prisma", return_value=AsyncMock(update_many=update_many)
    ):
        ok = await update_chat_session_status(
            session_id="s1", expect_status="queued", status="idle"
        )
    assert ok is False


@pytest.mark.asyncio
async def test_update_chat_session_status_dispatcher_path_omits_user_gate() -> None:
    """Dispatcher-initiated transitions (claim / restore / release) don't
    pass ``user_id`` — they act on the session regardless of owner."""
    from backend.copilot.db import update_chat_session_status

    update_many = AsyncMock(return_value=1)
    with patch.object(
        PrismaChatSession, "prisma", return_value=AsyncMock(update_many=update_many)
    ):
        await update_chat_session_status(
            session_id="s1", expect_status="queued", status="running"
        )
    where = update_many.call_args.kwargs["where"]
    assert "userId" not in where
    assert where == {"id": "s1", "chatStatus": "queued"}


@pytest.mark.asyncio
async def test_add_chat_message_serialises_metadata_via_safejson() -> None:
    from backend.copilot.db import add_chat_message

    create = AsyncMock(return_value=_make_msg(sequence=1))
    session_update = AsyncMock()
    with (
        patch.object(
            PrismaChatMessage, "prisma", return_value=AsyncMock(create=create)
        ),
        patch.object(
            PrismaChatSession, "prisma", return_value=AsyncMock(update=session_update)
        ),
    ):
        await add_chat_message(
            message_id="m1",
            session_id="s1",
            role="user",
            content="hi",
            sequence=1,
            metadata={"mode": "extended_thinking"},
        )
    data = create.call_args.kwargs["data"]
    assert data["id"] == "m1"
    metadata = data["metadata"]
    inner = getattr(metadata, "data", metadata)
    assert inner == {"mode": "extended_thinking"}


@pytest.mark.asyncio
async def test_add_chat_message_omits_metadata_when_none() -> None:
    from backend.copilot.db import add_chat_message

    create = AsyncMock(return_value=_make_msg(sequence=1))
    session_update = AsyncMock()
    with (
        patch.object(
            PrismaChatMessage, "prisma", return_value=AsyncMock(create=create)
        ),
        patch.object(
            PrismaChatSession, "prisma", return_value=AsyncMock(update=session_update)
        ),
    ):
        await add_chat_message(
            message_id="m1",
            session_id="s1",
            role="user",
            content="hi",
            sequence=1,
            metadata=None,
        )
    data = create.call_args.kwargs["data"]
    assert "metadata" not in data


# ---------- update_chat_message_tool_calls ----------

_TOOL_CALLS = [
    {
        "id": "c1",
        "type": "function",
        "function": {"name": "web_search", "arguments": "{}"},
    }
]


@pytest.mark.asyncio
async def test_update_chat_message_tool_calls_success():
    """Returns True when the unique-keyed update finds the row."""
    with patch.object(PrismaChatMessage, "prisma") as mock_prisma:
        mock_prisma.return_value.update = AsyncMock(return_value=object())

        result = await update_chat_message_tool_calls("sess-1", 7, _TOOL_CALLS)

    assert result is True
    where = mock_prisma.return_value.update.call_args.kwargs["where"]
    assert where == {"sessionId_sequence": {"sessionId": "sess-1", "sequence": 7}}
    payload = mock_prisma.return_value.update.call_args.kwargs["data"]["toolCalls"]
    assert payload.data == _TOOL_CALLS


@pytest.mark.asyncio
async def test_update_chat_message_tool_calls_not_found():
    """Returns False (so the caller's pending-save flag stays set) when no row matches."""
    with (
        patch.object(PrismaChatMessage, "prisma") as mock_prisma,
        patch("backend.copilot.db.logger") as mock_logger,
    ):
        mock_prisma.return_value.update = AsyncMock(return_value=None)

        result = await update_chat_message_tool_calls("sess-1", 99, _TOOL_CALLS)

    assert result is False
    mock_logger.warning.assert_called_once()


# ---------- Stamping columns: the Prisma persistence boundary ----------


@pytest.mark.asyncio
async def test_batch_persist_maps_stamp_columns_to_prisma_names():
    """The snake_case message fields must land on the camelCase Prisma
    columns — a mapping typo here silently stops analytics populating."""
    from backend.copilot.db import add_chat_messages_batch

    captured: dict = {}

    with (
        patch.object(PrismaChatMessage, "prisma") as mock_msg,
        patch.object(PrismaChatSession, "prisma") as mock_sess,
        patch("backend.copilot.db.db.transaction") as mock_tx,
    ):
        mock_tx.return_value.__aenter__ = AsyncMock(return_value=None)
        mock_tx.return_value.__aexit__ = AsyncMock(return_value=None)

        async def _capture(data):
            captured["rows"] = data

        mock_msg.return_value.create_many = AsyncMock(side_effect=_capture)
        mock_msg.return_value.find_first = AsyncMock(return_value=None)
        mock_sess.return_value.update = AsyncMock()

        await add_chat_messages_batch(
            session_id=SESSION_ID,
            start_sequence=0,
            messages=[
                {
                    "role": "assistant",
                    "content": "hi",
                    "model": "claude-sonnet-4-6",
                    "routing_source": "catalog",
                    "trace_id": "turn-1",
                }
            ],
        )

    (row,) = captured["rows"]
    assert row["model"] == "claude-sonnet-4-6"
    assert row["routingSource"] == "catalog"
    assert "routing_source" not in row
    assert row["traceId"] == "turn-1"
    assert "trace_id" not in row


def test_from_db_restores_stamp_columns():
    """Prisma camelCase columns come back as the snake_case message fields."""
    from backend.copilot.model import ChatMessage

    prisma_msg = PrismaChatMessage.model_construct(
        id="m-1",
        sessionId=SESSION_ID,
        sequence=1,
        role="assistant",
        content="hi",
        model="claude-sonnet-4-6",
        routingSource="catalog",
        traceId="turn-1",
        createdAt=datetime.now(UTC),
    )
    restored = ChatMessage.from_db(prisma_msg)
    assert restored.model == "claude-sonnet-4-6"
    assert restored.routing_source == "catalog"
    assert restored.trace_id == "turn-1"
    # Internal: the trace id never reaches the session payload clients get.
    assert "trace_id" not in restored.model_dump()


def test_from_db_null_stamps_stay_null():
    """Pre-feature rows (NULL columns) must not grow phantom values."""
    from backend.copilot.model import ChatMessage

    prisma_msg = PrismaChatMessage.model_construct(
        id="m-2",
        sessionId=SESSION_ID,
        sequence=2,
        role="assistant",
        content="old",
        model=None,
        routingSource=None,
        createdAt=datetime.now(UTC),
    )
    restored = ChatMessage.from_db(prisma_msg)
    assert restored.model is None
    assert restored.routing_source is None


@pytest.mark.asyncio
async def test_update_chat_message_stamps_maps_prisma_columns():
    """The stamp back-fill writes the camelCase Prisma columns."""
    from backend.copilot.db import update_chat_message_stamps

    with patch.object(PrismaChatMessage, "prisma") as mock_msg:
        update = AsyncMock(return_value=object())
        mock_msg.return_value.update = update

        ok = await update_chat_message_stamps(
            session_id=SESSION_ID,
            sequence=7,
            model="claude-sonnet-4-6",
            routing_source="fallback",
        )

    assert ok is True
    kwargs = update.call_args.kwargs
    assert kwargs["data"] == {
        "model": "claude-sonnet-4-6",
        "routingSource": "fallback",
    }
    assert kwargs["where"]["sessionId_sequence"]["sequence"] == 7


@pytest.mark.asyncio
async def test_update_chat_message_stamps_writes_the_trace_only_when_known():
    """The turn's trace back-fills with the other stamps; a row flagged for
    another stamp with no trace known never has its trace blanked."""
    from backend.copilot.db import update_chat_message_stamps

    with patch.object(PrismaChatMessage, "prisma") as mock_msg:
        update = AsyncMock(return_value=object())
        mock_msg.return_value.update = update

        await update_chat_message_stamps(
            session_id=SESSION_ID,
            sequence=7,
            model="claude-sonnet-4-6",
            routing_source="env",
            trace_id="turn-1",
        )
        with_trace = update.call_args.kwargs["data"]
        await update_chat_message_stamps(
            session_id=SESSION_ID,
            sequence=7,
            model="claude-sonnet-4-6",
            routing_source="env",
        )
        without_trace = update.call_args.kwargs["data"]

    assert with_trace["traceId"] == "turn-1"
    assert "traceId" not in without_trace


@pytest.mark.asyncio
async def test_update_chat_message_stamps_not_found_returns_false():
    """No matching row → False (the back-fill loop logs and keeps going)."""
    from backend.copilot.db import update_chat_message_stamps

    with patch.object(PrismaChatMessage, "prisma") as mock_msg:
        mock_msg.return_value.update = AsyncMock(return_value=None)
        ok = await update_chat_message_stamps(
            session_id=SESSION_ID,
            sequence=99,
            model="claude-sonnet-4-6",
            routing_source="env",
        )
    assert ok is False


# ---------- claim_chat_session ----------


@pytest.mark.asyncio
async def test_claim_chat_session_rejects_concurrent_other_user() -> None:
    from backend.copilot.db import claim_chat_session

    row = _make_session(session_id="sess-claim", user_id="other-user")
    client = AsyncMock()
    client.find_unique.return_value = row
    with (
        patch.object(PrismaChatSession, "prisma", return_value=client),
        pytest.raises(NotAuthorizedError, match="Not authorized to claim session"),
    ):
        await claim_chat_session("sess-claim", "u1")


# ---------- append_expert_run_message ----------


@pytest.mark.asyncio
async def test_append_expert_run_message_dedupes_on_message_id() -> None:
    from backend.copilot.db import append_expert_run_message

    find_unique = AsyncMock(return_value=_make_msg(sequence=1))
    add_message = AsyncMock()
    with (
        patch.object(
            PrismaChatMessage, "prisma", return_value=AsyncMock(find_unique=find_unique)
        ),
        patch("backend.copilot.db.add_chat_message", new=add_message),
    ):
        result = await append_expert_run_message(
            user_id="u1",
            expert_id="e1",
            content="done",
            message_id="m1",
            organization_id="org-1",
            team_id="team-1",
        )

    assert result is None
    add_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_append_expert_run_message_uses_latest_expert_session() -> None:
    from backend.copilot.db import append_expert_run_message

    find_unique = AsyncMock(return_value=None)
    find_first = AsyncMock(return_value=_make_session(session_id="sess-latest"))
    add_message = AsyncMock()
    create_session = AsyncMock()
    with (
        patch.object(
            PrismaChatMessage, "prisma", return_value=AsyncMock(find_unique=find_unique)
        ),
        patch.object(
            PrismaChatSession, "prisma", return_value=AsyncMock(find_first=find_first)
        ),
        patch("backend.copilot.db.add_chat_message", new=add_message),
        patch("backend.copilot.db.create_chat_session", new=create_session),
        patch("backend.copilot.db.get_next_sequence", new=AsyncMock(return_value=7)),
        patch("backend.copilot.db._get_session_lock", new=_unlocked_session),
    ):
        result = await append_expert_run_message(
            user_id="u1",
            expert_id="e1",
            content="done",
            message_id="m1",
            organization_id="org-1",
            team_id="team-1",
        )

    assert result == "sess-latest"
    create_session.assert_not_awaited()
    find_first.assert_awaited_once_with(
        where={
            "userId": "u1",
            "expertId": "e1",
            "organizationId": "org-1",
            "teamId": "team-1",
        },
        order={"updatedAt": "desc"},
    )
    call_kwargs = add_message.call_args.kwargs
    assert call_kwargs["session_id"] == "sess-latest"
    assert call_kwargs["role"] == "assistant"
    assert call_kwargs["sequence"] == 7
    assert call_kwargs["message_id"] == "m1"


@pytest.mark.asyncio
async def test_append_expert_run_message_creates_session_when_none_exists() -> None:
    from backend.copilot.db import append_expert_run_message

    find_unique = AsyncMock(return_value=None)
    find_first = AsyncMock(return_value=None)
    add_message = AsyncMock()
    created = AsyncMock()
    created_info = AsyncMock()
    created_info.session_id = "sess-new"
    created.return_value = created_info
    with (
        patch.object(
            PrismaChatMessage, "prisma", return_value=AsyncMock(find_unique=find_unique)
        ),
        patch.object(
            PrismaChatSession, "prisma", return_value=AsyncMock(find_first=find_first)
        ),
        patch("backend.copilot.db.add_chat_message", new=add_message),
        patch("backend.copilot.db.create_chat_session", new=created),
        patch("backend.copilot.db.get_next_sequence", new=AsyncMock(return_value=0)),
        patch("backend.copilot.db._get_session_lock", new=_unlocked_session),
    ):
        result = await append_expert_run_message(
            user_id="u1",
            expert_id="e1",
            content="done",
            message_id="m1",
            organization_id="org-1",
            team_id="team-1",
        )

    assert result == "sess-new"
    assert created.call_args.kwargs["expert_id"] == "e1"
    assert created.call_args.kwargs["organization_id"] == "org-1"
    assert created.call_args.kwargs["team_id"] == "team-1"
    assert add_message.call_args.kwargs["session_id"] == "sess-new"
