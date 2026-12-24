"""Tests for the bot's thin facade over PlatformLinkingManagerClient."""

import asyncio
import json
import logging
from datetime import UTC, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot import stream_registry
from backend.copilot.response_model import (
    StreamError,
    StreamFinish,
    StreamTextDelta,
    StreamToolOutputAvailable,
    StreamTurnPaused,
)
from backend.copilot.tools.models import (
    ApprovalRequiredResponse,
    SetupInfo,
    SetupRequirementsResponse,
    UserReadiness,
)
from backend.copilot.turn_pause import TurnPause
from backend.data.db_accessors import PlatformLinkLost, PlatformLinkOwnerGuard
from backend.platform_linking.models import (
    BotExpert,
    ChatTurnHandle,
    LinkTokenResponse,
    Platform,
    ResolveResponse,
    TurnDenial,
    WorkspaceUploadResult,
)
from backend.util.exceptions import (
    DuplicateChatMessageError,
    LinkAlreadyExistsError,
    NotFoundError,
)
from backend.util.testing import DroppedCancel, cancel_left_running

from .adapters.base import InboundAttachment
from .bot_backend import (
    PLATFORM_LINK_REVOKED_CANCEL_MESSAGE,
    BotBackend,
    BotStreamError,
    ChatTurnDeniedError,
    PlatformLinkRevokedError,
    _extract_clarification_needed,
    _extract_setup_requirements,
    _is_corrupted_setup_requirements,
)


@pytest.fixture
def api() -> BotBackend:
    with patch("backend.copilot.bot.bot_backend.get_platform_linking_manager_client"):
        instance = BotBackend()
    # Swap in a MagicMock whose RPC methods are AsyncMocks — simpler than
    # patching each call site.
    instance._client = MagicMock()
    instance._client.is_platform_link_owner = AsyncMock(return_value=True)
    return instance


@pytest.fixture
def checked_often(monkeypatch: pytest.MonkeyPatch) -> None:
    """The link checked every 10 ms rather than every second, so a test
    bounded at 10 s sees a loss a thousand times over."""
    monkeypatch.setattr(PlatformLinkOwnerGuard, "check_interval", 0.01)


def _subscribed(queue: asyncio.Queue):
    """The turn's stream read from *queue*."""
    return (
        patch(
            "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
            new=AsyncMock(return_value=queue),
        ),
        patch(
            "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
            new=AsyncMock(),
        ),
    )


class TestResolve:
    @pytest.mark.asyncio
    async def test_resolve_server(self, api: BotBackend):
        api._client.resolve_server_link = AsyncMock(
            return_value=ResolveResponse(linked=True)
        )
        result = await api.resolve_server("discord", "g1")
        assert result.linked is True
        api._client.resolve_server_link.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_resolve_user(self, api: BotBackend):
        api._client.resolve_user_link = AsyncMock(
            return_value=ResolveResponse(linked=False)
        )
        result = await api.resolve_user("discord", "u1")
        assert result.linked is False
        assert result.account_hint is None

    @pytest.mark.asyncio
    async def test_resolve_user_forwards_include_account(self, api: BotBackend):
        api._client.resolve_user_link = AsyncMock(
            return_value=ResolveResponse(linked=True, account_hint="b***@agpt.co")
        )
        result = await api.resolve_user("telegram", "u1", include_account=True)
        assert result.linked is True
        assert result.account_hint == "b***@agpt.co"
        assert api._client.resolve_user_link.await_args.kwargs["include_account"]


class TestListLinkedServerIds:
    @pytest.mark.asyncio
    async def test_forwards_uppercased_platform_and_returns_ids(self, api: BotBackend):
        api._client.list_user_server_ids = AsyncMock(return_value=["g1", "g2"])
        result = await api.list_linked_server_ids("discord", "user-1")
        assert result == ["g1", "g2"]
        api._client.list_user_server_ids.assert_awaited_once_with(
            platform=Platform.DISCORD, user_id="user-1"
        )

    @pytest.mark.asyncio
    async def test_empty_when_no_links(self, api: BotBackend):
        api._client.list_user_server_ids = AsyncMock(return_value=[])
        assert await api.list_linked_server_ids("discord", "user-1") == []


class TestRefreshServerName:
    @pytest.mark.asyncio
    async def test_forwards_uppercased_platform(self, api: BotBackend):
        api._client.refresh_server_link_name = AsyncMock()
        await api.refresh_server_name("discord", "g1", "AutoGPT HQ")
        api._client.refresh_server_link_name.assert_awaited_once_with(
            platform=Platform.DISCORD,
            platform_server_id="g1",
            server_name="AutoGPT HQ",
        )

    @pytest.mark.asyncio
    async def test_skips_call_when_server_name_is_empty(self, api: BotBackend):
        api._client.refresh_server_link_name = AsyncMock()
        await api.refresh_server_name("discord", "g1", "")
        api._client.refresh_server_link_name.assert_not_awaited()


class TestCreateLinkTokens:
    @pytest.mark.asyncio
    async def test_create_server_link_token(self, api: BotBackend):
        api._client.create_server_link_token = AsyncMock(
            return_value=LinkTokenResponse(
                token="abc",
                expires_at=datetime.now(timezone.utc),
                link_url="https://example.com/link/abc",
            )
        )
        result = await api.create_link_token(
            platform="discord",
            platform_server_id="g1",
            platform_user_id="u1",
            platform_username="Bently",
            server_name="Test",
        )
        assert result.token == "abc"
        assert result.link_url.endswith("/link/abc")

    @pytest.mark.asyncio
    async def test_create_server_link_token_propagates_already_exists(
        self, api: BotBackend
    ):
        api._client.create_server_link_token = AsyncMock(
            side_effect=LinkAlreadyExistsError("already linked")
        )
        with pytest.raises(LinkAlreadyExistsError):
            await api.create_link_token(
                platform="discord",
                platform_server_id="g1",
                platform_user_id="u1",
                platform_username="",
                server_name="",
            )

    @pytest.mark.asyncio
    async def test_create_user_link_token(self, api: BotBackend):
        api._client.create_user_link_token = AsyncMock(
            return_value=LinkTokenResponse(
                token="xyz",
                expires_at=datetime.now(timezone.utc),
                link_url="https://example.com/link/xyz",
            )
        )
        result = await api.create_user_link_token(
            platform="discord", platform_user_id="u1", platform_username="Bently"
        )
        assert result.token == "xyz"


class TestStreamChat:
    @pytest.mark.asyncio
    @pytest.mark.usefixtures("checked_often")
    async def test_stops_once_the_platform_link_is_revoked(self, api: BotBackend):
        """The link is checked while the stream waits for its next item,
        holding nothing: once it is no longer its owner's, the stream stops
        within a check."""
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)
        queue: asyncio.Queue = asyncio.Queue()
        await queue.put((None, StreamTextDelta(id="1", delta="first")))
        subscribe, unsubscribe = _subscribed(queue)

        with subscribe, unsubscribe as unsubscribed:
            stream = api.stream_chat(
                platform="discord",
                platform_user_id="platform-u1",
                platform_server_id="server-1",
                message="hi",
            )
            assert await anext(stream) == "first"
            api._client.is_platform_link_owner.return_value = False
            with pytest.raises(PlatformLinkRevokedError):
                async with asyncio.timeout(10):
                    await anext(stream)

        unsubscribed.assert_awaited_once()
        api._client.is_platform_link_owner.assert_awaited_with(
            platform=Platform.DISCORD,
            platform_server_id="server-1",
            platform_user_id="platform-u1",
            expected_owner_user_id="u1",
        )

    @pytest.mark.asyncio
    async def test_a_notice_goes_only_while_the_link_is_its_owners(
        self, api: BotBackend
    ):
        """The turn's notice, a one-off send before its stream, is checked the
        same way: with the link no longer its owner's, it isn't delivered."""
        handle = ChatTurnHandle(
            session_id="sess", turn_id="turn", user_id="u1", notice="Fell back."
        )
        api._client.start_chat_turn = AsyncMock(return_value=handle)
        api._client.is_platform_link_owner.return_value = False
        notices: list[str] = []

        async def capture(notice: str) -> None:
            notices.append(notice)

        subscribe, unsubscribe = _subscribed(asyncio.Queue())
        with subscribe, unsubscribe, pytest.raises(PlatformLinkRevokedError):
            async for _ in api.stream_chat(
                platform="discord",
                platform_user_id="platform-u1",
                platform_server_id="server-1",
                message="hi",
                on_notice=capture,
            ):
                pass

        assert notices == []

    @pytest.mark.asyncio
    async def test_a_notice_whose_check_gets_no_answer_is_a_failure_to_tell(
        self, api: BotBackend
    ):
        """The notice's check gets no answer: no sign the link is gone, so
        it isn't ended quietly as a lost link would be, but as a failure the
        user is told of (`BotStreamError`). The notice isn't delivered."""
        handle = ChatTurnHandle(
            session_id="sess", turn_id="turn", user_id="u1", notice="Fell back."
        )
        api._client.start_chat_turn = AsyncMock(return_value=handle)
        api._client.is_platform_link_owner = AsyncMock(
            side_effect=ConnectionError("the platform-linking service is out of reach")
        )
        notices: list[str] = []

        async def capture(notice: str) -> None:
            notices.append(notice)

        subscribe, unsubscribe = _subscribed(asyncio.Queue())
        with subscribe, unsubscribe, pytest.raises(BotStreamError) as failed:
            # Bounded, so a regression fails here rather than hanging.
            async with asyncio.timeout(10):
                async for _ in api.stream_chat(
                    platform="discord",
                    platform_user_id="platform-u1",
                    platform_server_id="server-1",
                    message="hi",
                    on_notice=capture,
                ):
                    pass

        assert (failed.value.error_kind, notices) == ("link_check_unanswered", [])

    @pytest.mark.asyncio
    async def test_a_loss_found_as_a_chunk_is_handed_over_stops_its_delivery(
        self, api: BotBackend, monkeypatch: pytest.MonkeyPatch
    ):
        """The link's watch finds it lost just as a step hands its chunk over,
        before the stream takes the chunk up, when there is no delivery yet
        for the watch to stop. The chunk isn't delivered: the stream ends as
        for any loss."""
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)
        queue: asyncio.Queue = asyncio.Queue()
        await queue.put((None, StreamTextDelta(id="1", delta="after the loss")))
        the_real_step = PlatformLinkOwnerGuard.run_step

        async def lost_as_the_step_ends(guard, action, **kwargs):
            result = await the_real_step(guard, action, **kwargs)
            # The order fixed: the watch's own checks stop here, and what it
            # found is that the link is gone, before the stream goes on.
            watch = guard._heartbeat
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)
            found = asyncio.get_running_loop().create_future()
            found.set_exception(PlatformLinkLost("platform_link_revoked"))
            guard._heartbeat = found
            return result

        monkeypatch.setattr(PlatformLinkOwnerGuard, "run_step", lost_as_the_step_ends)
        delivered: list[str] = []
        subscribe, unsubscribe = _subscribed(queue)
        with subscribe, unsubscribe, pytest.raises(PlatformLinkRevokedError):
            async with asyncio.timeout(10):
                async for chunk in api.stream_chat(
                    platform="discord",
                    platform_user_id="platform-u1",
                    platform_server_id="server-1",
                    message="hi",
                ):
                    delivered.append(chunk)

        assert delivered == []

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("checked_often")
    async def test_a_loss_during_the_final_delivery_stops_it(self, api: BotBackend):
        """The link is watched through the turn's final delivery
        (``on_finish``): lost during it, that delivery is stopped."""
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)
        queue: asyncio.Queue = asyncio.Queue()
        await queue.put((None, StreamFinish()))
        delivering = asyncio.Event()

        async def on_finish() -> None:
            delivering.set()
            await asyncio.sleep(10)

        subscribe, unsubscribe = _subscribed(queue)
        with subscribe, unsubscribe:
            stream = api.stream_chat(
                platform="discord",
                platform_user_id="platform-u1",
                platform_server_id="server-1",
                message="hi",
                on_finish=on_finish,
            )
            finish = asyncio.create_task(anext(stream))
            try:
                async with asyncio.timeout(10):
                    await delivering.wait()
                api._client.is_platform_link_owner.return_value = False
                done, _ = await asyncio.wait([finish], timeout=10)
            finally:
                await cancel_left_running(finish)

        assert finish in done
        with pytest.raises(asyncio.CancelledError) as stopped:
            finish.result()
        assert stopped.value.args == (PLATFORM_LINK_REVOKED_CANCEL_MESSAGE,)

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("checked_often")
    async def test_the_watch_ends_when_its_check_drops_the_cancel(
        self, api: BotBackend
    ):
        """The link's watch is stopped, and waited for, when the stream ends.
        A check that drops that cancel, as a service RPC opening a connection
        does, mustn't keep the watch, and so the stream, going."""
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)
        check = DroppedCancel(armed=False)
        api._client.is_platform_link_owner = check.call
        queue: asyncio.Queue = asyncio.Queue()
        await queue.put((None, StreamFinish()))

        async def on_finish() -> None:
            check.armed = True
            await check.in_flight.wait()

        subscribe, unsubscribe = _subscribed(queue)
        with subscribe, unsubscribe:
            stream = api.stream_chat(
                platform="discord",
                platform_user_id="platform-u1",
                platform_server_id="server-1",
                message="hi",
                on_finish=on_finish,
            )
            finish = asyncio.create_task(anext(stream))
            try:
                done, _ = await asyncio.wait([finish], timeout=10)
            finally:
                await cancel_left_running(finish)

        assert finish in done
        with pytest.raises(StopAsyncIteration):
            finish.result()
        assert check.dropped

    @pytest.mark.asyncio
    async def test_yields_text_deltas_and_terminates_on_finish(self, api: BotBackend):
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)

        queue: asyncio.Queue = asyncio.Queue()
        # Same block id — a continuous text stream, no separator inserted.
        await queue.put((None, StreamTextDelta(id="1", delta="Hello ")))
        await queue.put((None, StreamTextDelta(id="1", delta="world")))
        await queue.put((None, StreamFinish()))

        captured_session_ids: list[str] = []
        captured_owner_ids: list[str] = []

        async def capture(sid: str) -> None:
            captured_session_ids.append(sid)

        async def capture_owner(user_id: str) -> None:
            captured_owner_ids.append(user_id)

        with (
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
                new=AsyncMock(return_value=queue),
            ),
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
                new=AsyncMock(),
            ),
        ):
            chunks: list[str] = []
            async for chunk in api.stream_chat(
                platform="discord",
                platform_user_id="u1",
                message="hi",
                on_session_id=capture,
                on_owner_user_id=capture_owner,
            ):
                chunks.append(chunk)

        assert "".join(chunks) == "Hello world"
        assert captured_session_ids == ["sess"]
        assert captured_owner_ids == ["u1"]

    @pytest.mark.asyncio
    async def test_inserts_paragraph_break_between_text_blocks(self, api: BotBackend):
        # Otto emits text in separate blocks around tool calls / reasoning,
        # each with its own id. Concatenating them without a separator runs the
        # blocks together ("first thought.second thought"); a paragraph break
        # keeps them readable, matching the frontend's distinct-part rendering.
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)

        queue: asyncio.Queue = asyncio.Queue()
        await queue.put((None, StreamTextDelta(id="1", delta="first thought.")))
        await queue.put((None, StreamTextDelta(id="2", delta="second thought.")))
        await queue.put((None, StreamFinish()))

        with (
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
                new=AsyncMock(return_value=queue),
            ),
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
                new=AsyncMock(),
            ),
        ):
            chunks: list[str] = []
            async for chunk in api.stream_chat(
                platform="discord",
                platform_user_id="u1",
                message="hi",
            ):
                chunks.append(chunk)

        assert "".join(chunks) == "first thought.\n\nsecond thought."

    @pytest.mark.asyncio
    async def test_surfaces_stream_error(self, api: BotBackend):
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)

        queue: asyncio.Queue = asyncio.Queue()
        await queue.put(
            (None, StreamError(errorText="executor crashed", code="sdk_error"))
        )

        with (
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
                new=AsyncMock(return_value=queue),
            ),
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
                new=AsyncMock(),
            ),
            pytest.raises(BotStreamError) as excinfo,
        ):
            async for _ in api.stream_chat(
                platform="discord", platform_user_id="u1", message="hi"
            ):
                pass

        assert excinfo.value.error_kind == "backend_stream_error"
        assert excinfo.value.code == "sdk_error"
        assert "executor crashed" in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_notifies_setup_requirements_tool_output(self, api: BotBackend):
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)

        queue: asyncio.Queue = asyncio.Queue()
        await queue.put(
            (
                None,
                StreamToolOutputAvailable(
                    toolCallId="tool-1",
                    toolName="connect_integration",
                    output='{"type":"setup_requirements","message":"Connect GitHub"}',
                ),
            )
        )
        await queue.put((None, StreamTextDelta(id="1", delta="After setup")))
        await queue.put((None, StreamFinish()))

        setup_calls: list[tuple[str, dict, str | None]] = []

        async def on_setup(session_id: str, output: dict, tool_name: str | None):
            setup_calls.append((session_id, output, tool_name))

        with (
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
                new=AsyncMock(return_value=queue),
            ),
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
                new=AsyncMock(),
            ),
        ):
            chunks: list[str] = []
            async for chunk in api.stream_chat(
                platform="discord",
                platform_user_id="u1",
                message="hi",
                on_setup_required=on_setup,
            ):
                chunks.append(chunk)

        assert chunks == ["After setup"]
        assert setup_calls == [
            (
                "sess",
                {"type": "setup_requirements", "message": "Connect GitHub"},
                "connect_integration",
            )
        ]

    @pytest.mark.asyncio
    async def test_notifies_setup_dropped_on_corrupted_output(self, api: BotBackend):
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)

        queue: asyncio.Queue = asyncio.Queue()
        await queue.put(
            (
                None,
                StreamToolOutputAvailable(
                    toolCallId="tool-1",
                    toolName="connect_integration",
                    output='{"type":"setup_requirements","message":"Connect Goo',
                ),
            )
        )
        await queue.put((None, StreamFinish()))

        setup_calls: list[tuple[str, dict, str | None]] = []
        dropped_calls: list[tuple[str, str | None]] = []

        async def on_setup(session_id: str, output: dict, tool_name: str | None):
            setup_calls.append((session_id, output, tool_name))

        async def on_dropped(session_id: str, tool_name: str | None):
            dropped_calls.append((session_id, tool_name))

        with (
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
                new=AsyncMock(return_value=queue),
            ),
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
                new=AsyncMock(),
            ),
        ):
            async for _ in api.stream_chat(
                platform="discord",
                platform_user_id="u1",
                message="hi",
                on_setup_required=on_setup,
                on_setup_dropped=on_dropped,
            ):
                pass

        # The corrupted payload yields no card, so on_setup_required must not
        # fire — but the user is told the link was dropped.
        assert setup_calls == []
        assert dropped_calls == [("sess", "connect_integration")]

    @pytest.mark.asyncio
    async def test_notifies_clarification_needed_tool_output(self, api: BotBackend):
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)

        questions = [
            {
                "question": "Which region?",
                "keyword": "region",
                "options": ["US", "EU"],
            }
        ]
        queue: asyncio.Queue = asyncio.Queue()
        await queue.put(
            (
                None,
                StreamToolOutputAvailable(
                    toolCallId="tool-1",
                    toolName="ask_question",
                    output=json.dumps(
                        {
                            "type": "agent_builder_clarification_needed",
                            "message": "Which region?",
                            "questions": questions,
                        }
                    ),
                ),
            )
        )
        await queue.put((None, StreamTextDelta(id="1", delta="After question")))
        await queue.put((None, StreamFinish()))

        clarification_calls: list[tuple[str, dict, str | None]] = []

        async def on_clarification(
            session_id: str, output: dict, tool_name: str | None
        ):
            clarification_calls.append((session_id, output, tool_name))

        with (
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
                new=AsyncMock(return_value=queue),
            ),
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
                new=AsyncMock(),
            ),
        ):
            chunks: list[str] = []
            async for chunk in api.stream_chat(
                platform="discord",
                platform_user_id="u1",
                message="hi",
                on_clarification_needed=on_clarification,
            ):
                chunks.append(chunk)

        assert chunks == ["After question"]
        assert len(clarification_calls) == 1
        session_id, output, tool_name = clarification_calls[0]
        assert session_id == "sess"
        assert tool_name == "ask_question"
        assert output["questions"] == questions

    @pytest.mark.asyncio
    async def test_each_held_call_asks_for_its_card_once(self, api: BotBackend):
        """A retried held call names its card again; the channel shows it once.
        A review the gate did not raise is left to the web app."""
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)

        def held(review_id: str, tool: str = "post_to_chat_platform"):
            return StreamToolOutputAvailable(
                toolCallId=f"call-{review_id}",
                toolName=tool,
                output=ApprovalRequiredResponse(
                    message="Held.",
                    session_id="sess",
                    tool_name=tool,
                    reason="outward",
                    review_id=review_id,
                ).model_dump_json(),
                success=False,
            )

        queue: asyncio.Queue = asyncio.Queue()
        for chunk in (
            held("r1"),
            held("r1"),
            held("r2"),
            StreamToolOutputAvailable(
                toolCallId="call-x",
                toolName="run_capability",
                output=json.dumps({"type": "review_required", "review_id": "legacy"}),
            ),
            StreamFinish(),
        ):
            await queue.put((None, chunk))
        cards: list[tuple[str, str]] = []

        async def on_approval(session_id: str, review_id: str) -> None:
            cards.append((session_id, review_id))

        with (
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
                new=AsyncMock(return_value=queue),
            ),
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
                new=AsyncMock(),
            ),
        ):
            async for _ in api.stream_chat(
                platform="discord",
                platform_user_id="u1",
                message="hi",
                on_approval_needed=on_approval,
            ):
                pass

        assert cards == [("sess", "r1"), ("sess", "r2")]

    @pytest.mark.asyncio
    async def test_duplicate_message_propagates(self, api: BotBackend):
        api._client.start_chat_turn = AsyncMock(
            side_effect=DuplicateChatMessageError("in flight")
        )

        with pytest.raises(DuplicateChatMessageError):
            async for _ in api.stream_chat(
                platform="discord", platform_user_id="u1", message="hi"
            ):
                pass

    @pytest.mark.asyncio
    async def test_session_not_found_propagates(self, api: BotBackend):
        api._client.start_chat_turn = AsyncMock(
            side_effect=NotFoundError("session gone")
        )

        with pytest.raises(NotFoundError):
            async for _ in api.stream_chat(
                platform="discord",
                platform_user_id="u1",
                message="hi",
                session_id="missing",
            ):
                pass

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "unavailable",
        [stream_registry.TurnStreamGone(), stream_registry.TurnStreamTrimmed(None)],
    )
    async def test_a_turn_stream_gone_or_trimmed_raises(
        self, api: BotBackend, unavailable: Exception
    ):
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)

        with (
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
                new=AsyncMock(side_effect=unavailable),
            ),
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
                new=AsyncMock(),
            ),
            pytest.raises(BotStreamError) as excinfo,
        ):
            async for _ in api.stream_chat(
                platform="discord", platform_user_id="u1", message="hi"
            ):
                pass

        assert excinfo.value.error_kind == "subscribe_failed"


def _connected_card() -> str:
    """The "already signed in" card run_mcp_tool returns for a status probe
    (``surface_connect_card`` with a working credential)."""
    return SetupRequirementsResponse(
        message="You're connected to linear.app. Use Reconnect to swap accounts.",
        session_id="sess",
        setup_info=SetupInfo(
            agent_id="https://mcp.linear.app/mcp",
            agent_name="linear.app",
            user_readiness=UserReadiness(
                has_all_credentials=True, missing_credentials={}, ready_to_run=True
            ),
            requirements={"credentials": [], "inputs": [], "execution_modes": []},
        ),
    ).model_dump_json()


class TestConnectedCardIsNotASetupPrompt:
    """Recorded case (Discord, #AutoPwuts thread, 2026-09-15 10:48): while
    filing a Linear ticket the model checked the connection, got the
    "connected" card, and the relay posted "You're connected to linear.app.
    Use Reconnect to swap accounts. Click the button below ... finish setup"
    although nothing needed doing."""

    def test_connected_card_needs_no_user_action(self):
        assert _extract_setup_requirements(_connected_card()) is None

    def test_card_with_missing_credentials_is_still_a_prompt(self):
        payload = json.loads(_connected_card())
        payload["setup_info"]["user_readiness"] = {
            "has_all_credentials": False,
            "missing_credentials": {"credentials": {"provider": "mcp"}},
            "ready_to_run": False,
        }
        assert _extract_setup_requirements(payload) == payload

    def test_card_for_a_rejected_credential_is_still_a_prompt(self):
        payload = json.loads(_connected_card())
        payload["rejection"] = {"provider": "mcp", "detail": "expired"}
        assert _extract_setup_requirements(payload) == payload

    def test_inputs_still_to_pick_are_still_a_prompt(self):
        payload = json.loads(_connected_card())
        payload["setup_info"]["user_readiness"]["ready_to_run"] = False
        assert _extract_setup_requirements(payload) == payload

    @pytest.mark.asyncio
    async def test_connected_card_does_not_use_up_the_turns_setup_prompt(
        self, api: BotBackend
    ):
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)
        missing = '{"type":"setup_requirements","message":"Connect Sentry"}'

        queue: asyncio.Queue = asyncio.Queue()
        await queue.put(
            (
                None,
                StreamToolOutputAvailable(
                    toolCallId="tool-1",
                    toolName="run_mcp_tool",
                    output=_connected_card(),
                ),
            )
        )
        await queue.put(
            (
                None,
                StreamToolOutputAvailable(
                    toolCallId="tool-2", toolName="run_mcp_tool", output=missing
                ),
            )
        )
        await queue.put((None, StreamFinish()))

        setup_calls: list[dict] = []

        async def on_setup(session_id: str, output: dict, tool_name: str | None):
            setup_calls.append(output)

        with (
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
                new=AsyncMock(return_value=queue),
            ),
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
                new=AsyncMock(),
            ),
        ):
            async for _ in api.stream_chat(
                platform="discord",
                platform_user_id="u1",
                message="file it",
                on_setup_required=on_setup,
            ):
                pass

        assert setup_calls == [json.loads(missing)]


class TestPausedTurn:
    """A turn at its budget or step limit now pauses instead of failing
    (#15388). The web chat offers a Keep going button; a chat user has none,
    so the reply has to say how to pick the task back up."""

    async def _reply(self, api: BotBackend, *chunks) -> str:
        handle = ChatTurnHandle(session_id="sess", turn_id="turn", user_id="u1")
        api._client.start_chat_turn = AsyncMock(return_value=handle)
        queue: asyncio.Queue = asyncio.Queue()
        for chunk in (*chunks, StreamFinish()):
            await queue.put((None, chunk))

        with (
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
                new=AsyncMock(return_value=queue),
            ),
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
                new=AsyncMock(),
            ),
        ):
            return "".join(
                [
                    chunk
                    async for chunk in api.stream_chat(
                        platform="discord", platform_user_id="u1", message="hi"
                    )
                ]
            )

    @pytest.mark.asyncio
    async def test_a_step_check_in_follows_the_checkpoint_with_how_to_go_on(
        self, api: BotBackend
    ):
        reply = await self._reply(
            api,
            StreamTextDelta(id="1", delta="Done 3 of 5 files. Next: the other 2."),
            StreamTurnPaused(pause=TurnPause(reason="steps", steps=450).as_part()),
        )

        assert reply == (
            "Done 3 of 5 files. Next: the other 2.\n\n"
            'Paused: checking in after a long run. Reply "keep going" to pick it up.'
        )

    @pytest.mark.asyncio
    async def test_a_task_size_pause_says_to_keep_going(self, api: BotBackend):
        reply = await self._reply(
            api,
            StreamTurnPaused(
                pause=TurnPause(reason="task", checkpoint_saved=False).as_part()
            ),
        )

        assert reply == (
            "Paused: this task reached its size limit. "
            'Reply "keep going" to pick it up.'
        )

    @pytest.mark.asyncio
    async def test_a_budget_pause_says_when_it_can_go_on(self, api: BotBackend):
        resets_at = datetime(2026, 10, 16, 0, 0, tzinfo=UTC)

        reply = await self._reply(
            api,
            StreamTurnPaused(
                pause=TurnPause(reason="daily", resets_at=resets_at).as_part()
            ),
        )

        assert reply == (
            "Paused: this task is out of today's budget. "
            'Reply "keep going" after it resets at 00:00 UTC on Oct 16.'
        )

    @pytest.mark.asyncio
    async def test_a_trial_pause_says_to_go_on_once_there_is_allowance(
        self, api: BotBackend
    ):
        reply = await self._reply(
            api, StreamTurnPaused(pause=TurnPause(reason="trial").as_part())
        )

        assert reply == (
            "Paused: the trial allowance is used up. "
            'Reply "keep going" once your plan has allowance again.'
        )

    @pytest.mark.asyncio
    async def test_a_turn_refused_at_start_says_when_it_can_go_on(
        self, api: BotBackend
    ):
        # The executor refuses a turn the allowance can't cover (#15396).
        resets_at = datetime(2026, 10, 16, 0, 0, tzinfo=UTC)

        reply = await self._reply(
            api,
            StreamTurnPaused(
                pause=TurnPause(
                    reason="daily",
                    resets_at=resets_at,
                    checkpoint_saved=False,
                    started=False,
                ).as_part()
            ),
        )

        assert reply == (
            "Not started: out of today's budget. "
            'Reply "keep going" after it resets at 00:00 UTC on Oct 16.'
        )

    @pytest.mark.asyncio
    async def test_a_budget_that_never_resets_points_at_the_plan(self, api: BotBackend):
        # No plan behind the account: nothing refills, so no reset to wait for.
        reply = await self._reply(
            api,
            StreamTurnPaused(
                pause=TurnPause(
                    reason="weekly", checkpoint_saved=False, started=False
                ).as_part()
            ),
        )

        assert reply == (
            "Not started: out of this week's budget. "
            'Reply "keep going" once your plan has allowance again.'
        )


class TestExtractSetupRequirements:
    def test_extracts_from_json_string(self):
        payload = '{"type":"setup_requirements","message":"Connect GitHub"}'
        assert _extract_setup_requirements(payload) == {
            "type": "setup_requirements",
            "message": "Connect GitHub",
        }

    def test_truncated_setup_requirements_logs_warning(
        self, caplog: pytest.LogCaptureFixture
    ):
        """A corrupted setup_requirements payload must not be dropped silently —
        the user never receives their sign-in link, so we need telemetry."""
        truncated = '{"type":"setup_requirements","message":"Connect Goo'
        with caplog.at_level(logging.WARNING):
            assert _extract_setup_requirements(truncated) is None
        assert any("setup_requirements" in record.message for record in caplog.records)

    def test_non_setup_unparseable_output_stays_silent(
        self, caplog: pytest.LogCaptureFixture
    ):
        with caplog.at_level(logging.WARNING):
            assert _extract_setup_requirements("plain text tool result") is None
        assert not caplog.records


class TestExtractClarificationNeeded:
    def test_extracts_from_json_string(self):
        payload = json.dumps(
            {
                "type": "agent_builder_clarification_needed",
                "message": "Which region?",
                "questions": [{"question": "Which region?", "keyword": "region"}],
            }
        )
        result = _extract_clarification_needed(payload)
        assert result is not None
        assert result["questions"] == [
            {"question": "Which region?", "keyword": "region"}
        ]

    def test_extracts_from_dict(self):
        payload = {
            "type": "agent_builder_clarification_needed",
            "message": "Which region?",
            "questions": [{"question": "Which region?", "keyword": "region"}],
        }
        assert _extract_clarification_needed(payload) == payload

    def test_no_questions_returns_none(self):
        payload = json.dumps(
            {
                "type": "agent_builder_clarification_needed",
                "message": "Which region?",
                "questions": [],
            }
        )
        assert _extract_clarification_needed(payload) is None

    def test_non_list_questions_returns_none(self):
        # A truthy non-list would be passed on and then iterated by the
        # renderer, raising TypeError inside the stream callback — which the
        # user sees as the generic error, with the question lost.
        payload = json.dumps(
            {
                "type": "agent_builder_clarification_needed",
                "message": "Which region?",
                "questions": "Which region?",
            }
        )
        assert _extract_clarification_needed(payload) is None

    def test_other_tool_output_returns_none(self):
        payload = '{"type":"setup_requirements","message":"Connect GitHub"}'
        assert _extract_clarification_needed(payload) is None

    def test_truncated_clarification_logs_warning(
        self, caplog: pytest.LogCaptureFixture
    ):
        truncated = '{"type":"agent_builder_clarification_needed","message":"Which reg'
        with caplog.at_level(logging.WARNING):
            assert _extract_clarification_needed(truncated) is None
        assert any("clarification" in record.message for record in caplog.records)

    def test_non_clarification_unparseable_output_stays_silent(
        self, caplog: pytest.LogCaptureFixture
    ):
        with caplog.at_level(logging.WARNING):
            assert _extract_clarification_needed("plain text tool result") is None
        assert not caplog.records


class TestIsCorruptedSetupRequirements:
    def test_truncated_setup_requirements_is_corrupted(self):
        assert _is_corrupted_setup_requirements(
            '{"type":"setup_requirements","message":"Connect Goo'
        )

    def test_valid_setup_requirements_is_not_corrupted(self):
        assert not _is_corrupted_setup_requirements(
            '{"type":"setup_requirements","message":"Connect GitHub"}'
        )

    def test_unparseable_non_setup_output_is_not_corrupted(self):
        assert not _is_corrupted_setup_requirements('{"type":"other","x')

    def test_plain_text_and_dict_outputs_are_not_corrupted(self):
        assert not _is_corrupted_setup_requirements("plain text tool result")
        assert not _is_corrupted_setup_requirements({"type": "setup_requirements"})


class TestUploadWorkspaceFiles:
    @pytest.mark.asyncio
    async def test_forwards_each_attachment_and_returns_results(self, api: BotBackend):
        api._client.upload_workspace_file = AsyncMock(
            side_effect=[
                WorkspaceUploadResult(filename="a.png", file_id="f1"),
                WorkspaceUploadResult(filename="b.exe", error="virus_detected"),
            ]
        )

        results = await api.upload_workspace_files(
            platform="discord",
            platform_user_id="u1",
            platform_server_id="g1",
            attachments=(
                InboundAttachment(
                    filename="a.png", mime_type="image/png", content=b"x"
                ),
                InboundAttachment(
                    filename="b.exe", mime_type="application/octet-stream", content=b"y"
                ),
            ),
        )

        assert [r.file_id for r in results] == ["f1", None]
        assert results[1].error == "virus_detected"
        assert api._client.upload_workspace_file.await_count == 2
        first = api._client.upload_workspace_file.await_args_list[0].kwargs["request"]
        assert first.platform == Platform.DISCORD
        assert first.filename == "a.png"
        assert first.platform_server_id == "g1"

    @pytest.mark.asyncio
    async def test_one_upload_failure_does_not_abort_the_rest(self, api: BotBackend):
        # A transport/RPC failure on one file becomes an upload_failed result;
        # later files still upload (and the handler never crashes).
        api._client.upload_workspace_file = AsyncMock(
            side_effect=[
                RuntimeError("connection reset"),
                WorkspaceUploadResult(filename="b.png", file_id="f2"),
            ]
        )

        results = await api.upload_workspace_files(
            platform="discord",
            platform_user_id="u1",
            platform_server_id=None,
            attachments=(
                InboundAttachment(
                    filename="a.png", mime_type="image/png", content=b"x"
                ),
                InboundAttachment(
                    filename="b.png", mime_type="image/png", content=b"y"
                ),
            ),
        )

        assert results[0].error == "upload_failed"
        assert results[0].file_id is None
        assert results[1].file_id == "f2"

    @pytest.mark.asyncio
    async def test_no_attachments_makes_no_calls(self, api: BotBackend):
        api._client.upload_workspace_file = AsyncMock()
        results = await api.upload_workspace_files(
            platform="discord",
            platform_user_id="u1",
            platform_server_id=None,
            attachments=(),
        )
        assert results == []
        api._client.upload_workspace_file.assert_not_awaited()


class TestStreamChatDenial:
    @pytest.mark.asyncio
    async def test_stream_chat_raises_chat_turn_denied_on_denial(self, api: BotBackend):
        api._client.start_chat_turn = AsyncMock(
            return_value=ChatTurnHandle(
                session_id="",
                turn_id="",
                user_id="u1",
                denial=TurnDenial(reason="paywalled", message="subscription required"),
            )
        )

        with pytest.raises(ChatTurnDeniedError) as exc_info:
            async for _ in api.stream_chat(
                platform="discord", platform_user_id="pu1", message="hi"
            ):
                pass

        assert exc_info.value.denial.reason == "paywalled"


class TestStreamChatOptions:
    @pytest.mark.asyncio
    async def test_expert_and_model_reach_the_request_and_notice_goes_to_its_callback(
        self, api: BotBackend
    ):
        handle = ChatTurnHandle(
            session_id="sess", turn_id="turn", user_id="u1", notice="Fell back."
        )
        api._client.start_chat_turn = AsyncMock(return_value=handle)
        queue: asyncio.Queue = asyncio.Queue()
        await queue.put((None, StreamTextDelta(id="1", delta="Hi")))
        await queue.put((None, StreamFinish()))

        with (
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.subscribe_to_turn",
                new=AsyncMock(return_value=queue),
            ),
            patch(
                "backend.copilot.bot.bot_backend.stream_registry.unsubscribe_from_session",
                new=AsyncMock(),
            ),
        ):
            notices: list[str] = []

            async def capture(notice: str) -> None:
                notices.append(notice)

            chunks = [
                c
                async for c in api.stream_chat(
                    platform="discord",
                    platform_user_id="u1",
                    message="hi",
                    expert_id="e1",
                    model="advanced",
                    on_notice=capture,
                )
            ]

        request = api._client.start_chat_turn.await_args.kwargs["request"]
        assert request.expert_id == "e1" and request.model == "advanced"
        assert notices == ["Fell back."]
        assert "".join(chunks) == "Hi"

    @pytest.mark.asyncio
    async def test_list_user_experts_passes_through(self, api: BotBackend):
        experts = [BotExpert(id="e1", name="Bolt", role="Builder")]
        api._client.list_user_experts = AsyncMock(return_value=experts)
        assert await api.list_user_experts("telegram", "u1", None) == experts
        api._client.list_user_experts.assert_awaited_once_with(
            platform=Platform.TELEGRAM, platform_user_id="u1", platform_server_id=None
        )
