"""Tests for DiscordAdapter helpers that don't need a live gateway."""

from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from backend.copilot.bot.adapters.base import EditOutcome, FileAttachment
from backend.copilot.bot.adapters.discord.adapter import (
    CHANNEL_HISTORY_CHAR_BUDGET,
    CHANNEL_HISTORY_LIMIT,
    MAX_INBOUND_ATTACHMENTS,
    THREAD_HISTORY_CHAR_BUDGET,
    THREAD_HISTORY_LIMIT,
    DiscordAdapter,
    _mention_queries,
    _resolve_mentions,
)
from backend.copilot.bot.adapters.discord.choice_ui import _ChoiceButton
from backend.copilot.bot.adapters.discord.location import Location, location_of
from backend.copilot.bot.adapters.shared import budget_history
from backend.copilot.bot.bot_backend import BotBackend
from backend.copilot.bot.options import TurnOptions
from backend.copilot.bot.turn_stream import _clarification_message
from backend.copilot.gate.channel import card_for


def _bare_adapter(bot_id: int | None = 1000) -> tuple[DiscordAdapter, MagicMock]:
    """Build a DiscordAdapter without going through __init__ (which spins up
    discord.py internals). Returns the adapter alongside the MagicMock that
    stands in for ``_client`` — tests reach into the mock directly for
    per-method stubbing.
    """
    adapter = DiscordAdapter.__new__(DiscordAdapter)
    client = MagicMock()
    client.user = MagicMock(id=bot_id) if bot_id is not None else None
    adapter._client = cast(discord.Client, client)
    adapter._api = cast(BotBackend, MagicMock())
    adapter._on_message_callback = None
    adapter._commands_synced = False
    return adapter, client


def _mention(user_id: int, display_name: str) -> MagicMock:
    user = MagicMock()
    user.id = user_id
    user.display_name = display_name
    return user


def _message(
    content: str,
    mentions: list[MagicMock],
    guild: MagicMock | None = None,
    author: MagicMock | None = None,
) -> MagicMock:
    msg = MagicMock()
    msg.content = content
    msg.mentions = mentions
    msg.role_mentions = []
    msg.guild = guild
    msg.author = author or _mention(5000, "Asker")
    return msg


def _role(role_id: int, name: str) -> MagicMock:
    role = MagicMock()
    role.id = role_id
    role.name = name
    return role


def _guild_with(members: list[MagicMock], roles: list[MagicMock]) -> MagicMock:
    guild = MagicMock(spec=discord.Guild)
    guild.id = 777
    guild.members = members
    everyone = _role(777, "@everyone")
    everyone.is_default.return_value = True
    for role in roles:
        role.is_default.return_value = False
    guild.roles = [everyone, *roles]
    return guild


class _AsyncHistory:
    def __init__(self, messages: list[MagicMock]):
        self._messages = messages

    def __aiter__(self):
        self._iter = iter(self._messages)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


# ── _strip_mentions ────────────────────────────────────────────────────


class TestStripMentions:
    def test_strips_only_bot_mention(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        bot = _mention(1000, "AutoGPT")
        alice = _mention(2000, "Alice")
        msg = _message(
            "<@1000> please summarise what <@2000> said",
            mentions=[bot, alice],
        )

        assert adapter._strip_mentions(msg) == "please summarise what @Alice said"

    def test_handles_nickname_style_tokens(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        bot = _mention(1000, "AutoGPT")
        alice = _mention(2000, "Alice")
        msg = _message("<@!1000> ping <@!2000>", mentions=[bot, alice])

        assert adapter._strip_mentions(msg) == "ping @Alice"

    def test_no_bot_user_leaves_all_mentions_as_names(self):
        adapter, _ = _bare_adapter(bot_id=None)
        alice = _mention(2000, "Alice")
        msg = _message("hi <@2000>", mentions=[alice])

        assert adapter._strip_mentions(msg) == "hi @Alice"

    def test_message_without_mentions_is_trimmed(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("  hello world  ", mentions=[])

        assert adapter._strip_mentions(msg) == "hello world"

    @pytest.mark.parametrize(
        "content,expected",
        [
            ("<@1000>", ""),
            ("<@!1000>", ""),
            ("<@1000> hi", "hi"),
            ("hi <@1000>", "hi"),
        ],
    )
    def test_bot_only_variants(self, content: str, expected: str):
        adapter, _ = _bare_adapter(bot_id=1000)
        bot = _mention(1000, "AutoGPT")
        msg = _message(content, mentions=[bot])

        assert adapter._strip_mentions(msg) == expected


# ── _message_text (forwarded messages) ─────────────────────────────────


def _snapshot(content: str = "", filenames: tuple[str, ...] = ()) -> MagicMock:
    snapshot = MagicMock()
    snapshot.content = content
    snapshot.attachments = [MagicMock(filename=name) for name in filenames]
    return snapshot


class TestMessageText:
    def test_plain_message_without_forward(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("hello", [])
        msg.message_snapshots = []
        assert adapter._message_text(msg) == "hello"

    def test_forward_with_comment_includes_both(self):
        # The dangerous case Toran hit: a forward + comment used to arrive as
        # just the comment, losing the forwarded message entirely.
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("can you make a ticket for this?", [])
        msg.message_snapshots = [_snapshot("The original forwarded request")]
        result = adapter._message_text(msg)
        assert "can you make a ticket for this?" in result
        assert "[Forwarded message]" in result
        assert "The original forwarded request" in result

    def test_forward_without_comment_uses_forwarded_content(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("", [])
        msg.message_snapshots = [_snapshot("Just the forwarded text")]
        result = adapter._message_text(msg)
        assert result.startswith("[Forwarded message]")
        assert "Just the forwarded text" in result

    def test_a_forwarded_card_is_not_quoted(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("why this?", [])
        msg.message_snapshots = [_snapshot(_a_card("nothing").content)]

        said = adapter._message_text(msg)

        assert said == "why this?\n\n[Forwarded message]\n[an approval card]"

    def test_a_forwarded_message_that_only_starts_like_one_is(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        text = "⏸️ **Pausing** this until Monday\nDon't deploy before finance agrees."
        msg = _message("", [])
        msg.message_snapshots = [_snapshot(text)]

        assert adapter._message_text(msg) == f"[Forwarded message]\n{text}"

    def test_forward_notes_attachment_filenames(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("look at this", [])
        msg.message_snapshots = [_snapshot("", filenames=("report.pdf",))]
        result = adapter._message_text(msg)
        assert "[Attached file: report.pdf]" in result


# ── _channel_type ──────────────────────────────────────────────────────


class TestLocationFields:
    def test_dm_has_no_names(self):
        msg = MagicMock()
        msg.guild = None
        msg.channel = MagicMock(spec=discord.DMChannel)
        assert location_of(msg.guild, msg.channel) == Location()

    def test_channel_gives_names_and_its_own_id_to_post_to(self):
        msg = MagicMock()
        msg.guild = MagicMock(spec=discord.Guild)
        msg.guild.name = "Significant Gravitas"
        msg.channel = MagicMock(spec=discord.TextChannel)
        msg.channel.name = "eng-general"
        msg.channel.id = 222
        assert location_of(msg.guild, msg.channel) == Location(
            server_name="Significant Gravitas",
            channel_name="eng-general",
            public_channel_id="222",
            post_channel_id="222",
        )

    def test_thread_gives_parent_channel_and_posts_to_the_thread(self):
        msg = MagicMock()
        msg.guild = MagicMock(spec=discord.Guild)
        msg.guild.name = "SG"
        thread = MagicMock(spec=discord.Thread)
        thread.id = 333
        thread.name = "Bug triage"
        thread.parent_id = 222
        thread.parent = MagicMock(spec=discord.TextChannel)
        thread.parent.name = "eng-general"
        msg.channel = thread
        assert location_of(msg.guild, msg.channel) == Location(
            server_name="SG",
            channel_name="eng-general",
            public_channel_id="222",
            thread_name="Bug triage",
            public_thread_id="333",
            post_channel_id="333",
        )

    def test_thread_with_an_uncached_parent(self):
        msg = MagicMock()
        msg.guild = MagicMock(spec=discord.Guild)
        msg.guild.name = "SG"
        thread = MagicMock(spec=discord.Thread)
        thread.id = 333
        thread.name = "t"
        thread.parent_id = None
        thread.parent = None
        msg.channel = thread
        location = location_of(msg.guild, msg.channel)
        assert location.public_channel_id is None
        assert location.channel_name is None
        assert location.post_channel_id == "333"


class TestRepliedToBot:
    def _reply_to(self, author_id: int) -> MagicMock:
        msg = MagicMock()
        msg.message_snapshots = []
        replied = MagicMock(spec=discord.Message)
        replied.author = MagicMock(id=author_id)
        msg.reference = MagicMock(resolved=replied)
        return msg

    @pytest.mark.asyncio
    async def test_reply_to_the_bot_counts(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        assert await adapter._replied_to_bot(self._reply_to(1000)) is True

    @pytest.mark.asyncio
    async def test_reply_to_someone_else_does_not(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        assert await adapter._replied_to_bot(self._reply_to(5)) is False

    @pytest.mark.asyncio
    async def test_no_reply_does_not(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = MagicMock()
        msg.reference = None
        assert await adapter._replied_to_bot(msg) is False

    @pytest.mark.asyncio
    async def test_an_unresolved_reply_is_fetched(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = MagicMock()
        msg.message_snapshots = []
        msg.channel = MagicMock(spec=discord.TextChannel)
        replied = MagicMock(spec=discord.Message)
        replied.author = MagicMock(id=1000)
        msg.channel.fetch_message = AsyncMock(return_value=replied)
        msg.reference = MagicMock(resolved=None, message_id=77)
        assert await adapter._replied_to_bot(msg) is True
        msg.channel.fetch_message.assert_awaited_once_with(77)
        assert msg.reference.resolved is replied


class TestChannelType:
    def test_dm_has_no_guild(self):
        msg = MagicMock()
        msg.guild = None
        assert DiscordAdapter._channel_type(msg) == "dm"

    def test_thread_inside_guild(self):
        msg = MagicMock()
        msg.guild = MagicMock()
        msg.channel = MagicMock(spec=discord.Thread)
        assert DiscordAdapter._channel_type(msg) == "thread"

    def test_regular_channel_inside_guild(self):
        msg = MagicMock()
        msg.guild = MagicMock()
        msg.channel = MagicMock()
        assert DiscordAdapter._channel_type(msg) == "channel"


# ── _is_mentioned ──────────────────────────────────────────────────────


class TestShouldIgnoreMessage:
    def test_ignores_own_message(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("hi", [])
        msg.author = MagicMock(id=1000, bot=True)

        assert adapter._should_ignore_message(msg) is True

    def test_ignores_unmentioned_bot_message(self):
        # A bot that doesn't @mention us is skipped — otherwise two bots
        # sharing a thread (our own dev + prod included) loop forever.
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("hi", [])
        msg.author = MagicMock(id=2000, bot=True)
        msg.guild = MagicMock()

        assert adapter._should_ignore_message(msg) is True

    def test_allows_mentioned_bot_message(self):
        # Another bot can still reach us by explicitly @mentioning us.
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("hi", [_mention(1000, "AutoGPT")])
        msg.author = MagicMock(id=2000, bot=True)
        msg.guild = MagicMock()

        assert adapter._should_ignore_message(msg) is False

    def test_allows_human_message(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("hi", [])
        msg.author = MagicMock(id=2000, bot=False)

        assert adapter._should_ignore_message(msg) is False


class TestIsMentioned:
    def test_dm_always_counts_as_mentioned(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = MagicMock()
        msg.guild = None
        assert adapter._is_mentioned(msg) is True

    def test_guild_requires_explicit_mention(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("hi", [_mention(2000, "someone-else")])
        msg.guild = MagicMock()
        assert adapter._is_mentioned(msg) is False

    def test_guild_with_mention_passes(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("hi", [_mention(1000, "AutoGPT")])
        msg.guild = MagicMock()
        assert adapter._is_mentioned(msg) is True

    def test_no_bot_user_treats_guild_mention_as_false(self):
        adapter, _ = _bare_adapter(bot_id=None)
        msg = _message("hi", [_mention(1000, "AutoGPT")])
        msg.guild = MagicMock()
        assert adapter._is_mentioned(msg) is False

    def test_everyone_ping_alone_is_not_a_mention(self):
        # `discord.User.mentioned_in` short-circuits to True on @everyone /
        # @here, which used to make the bot reply to every server-wide ping.
        # We now check `message.mentions` so only explicit @bot counts.
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("hey @everyone heads up", [])
        msg.guild = MagicMock()
        msg.mention_everyone = True
        assert adapter._is_mentioned(msg) is False

    def test_everyone_ping_with_explicit_bot_mention_still_counts(self):
        # If they ping the bot AND @everyone, the bot is still in
        # `message.mentions` and we should reply normally.
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("@everyone and @AutoGPT", [_mention(1000, "AutoGPT")])
        msg.guild = MagicMock()
        msg.mention_everyone = True
        assert adapter._is_mentioned(msg) is True


# ── _resolve_channel ───────────────────────────────────────────────────


class TestResolveChannel:
    @pytest.mark.asyncio
    async def test_cache_hit_skips_rest_fetch(self):
        adapter, client = _bare_adapter()
        cached = MagicMock()
        client.get_channel.return_value = cached
        client.fetch_channel = AsyncMock()

        result = await adapter._resolve_channel("123")

        assert result is cached
        client.fetch_channel.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cache_miss_falls_back_to_rest(self):
        adapter, client = _bare_adapter()
        fetched = MagicMock()
        client.get_channel.return_value = None
        client.fetch_channel = AsyncMock(return_value=fetched)

        result = await adapter._resolve_channel("123")

        assert result is fetched
        client.fetch_channel.assert_awaited_once_with(123)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc",
        [
            discord.NotFound(MagicMock(status=404), "gone"),
            discord.Forbidden(MagicMock(status=403), "nope"),
            discord.HTTPException(MagicMock(status=500), "boom"),
        ],
    )
    async def test_rest_failure_returns_none(self, exc: Exception):
        adapter, client = _bare_adapter()
        client.get_channel.return_value = None
        client.fetch_channel = AsyncMock(side_effect=exc)

        assert await adapter._resolve_channel("123") is None


# ── send_message / send_reply / send_link ──────────────────────────────


class TestSendMethods:
    @pytest.mark.asyncio
    async def test_send_message_pins_tts_false(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock()
        client.get_channel.return_value = channel

        await adapter.send_message("123", "hi")

        channel.send.assert_awaited_once()
        args, kwargs = channel.send.await_args
        assert args == ("hi",)
        assert kwargs["tts"] is False
        # Default empty mentionable_users → AllowedMentions.none()
        assert isinstance(kwargs["allowed_mentions"], discord.AllowedMentions)

    @pytest.mark.asyncio
    async def test_send_message_delivers_clarification_question(self):
        """SECRT-2604: an ask_question payload must reach Discord as a plain
        text message with the numbered options intact, unmangled by the
        adapter's real send path (channel.send)."""
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock()
        client.get_channel.return_value = channel

        text = _clarification_message(
            {"questions": [{"question": "Which region?", "options": ["US", "EU"]}]}
        )
        await adapter.send_message("123", text)

        sent = channel.send.await_args.args[0]
        assert "Which region?" in sent
        assert "1. US" in sent
        assert "2. EU" in sent
        assert "Reply with a number" in sent

    @pytest.mark.asyncio
    async def test_send_choice_buttons_sends_one_button_per_option(self):
        adapter, client = _bare_adapter()
        adapter._on_message_callback = AsyncMock()
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock()
        client.get_channel.return_value = channel

        sent = await adapter.send_choice_buttons(
            "123", "❓ Which region?", ["US", "EU"], "tok"
        )

        assert sent is True
        assert adapter.supports_choice_buttons is True
        channel.send.assert_awaited_once()
        args, kwargs = channel.send.await_args
        assert args == ("❓ Which region?",)
        view = kwargs["view"]
        # Each child is a DynamicItem wrapping the Button, so the label lives
        # on `.item`; `custom_id` proxies through.
        buttons = [cast(_ChoiceButton, child) for child in view.children]
        assert [b.item.label for b in buttons] == ["US", "EU"]
        # Stateless, like the other three adapters: everything needed to
        # resolve a click rides in the custom_id, so a button posted before a
        # deploy still works after it. A random discord.py-generated id plus
        # an in-memory view would go dead on restart and on View.timeout,
        # giving "This interaction failed" while the token stays live.
        assert [b.custom_id for b in buttons] == ["qans:tok:0", "qans:tok:1"]
        assert view.timeout is None

    @pytest.mark.asyncio
    async def test_send_choice_buttons_returns_false_without_message_callback(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock()
        client.get_channel.return_value = channel

        sent = await adapter.send_choice_buttons("123", "❓ Q?", ["US"], "tok")

        assert sent is False
        channel.send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_send_message_silently_drops_when_channel_missing(self):
        adapter, client = _bare_adapter()
        client.get_channel.return_value = None
        client.fetch_channel = AsyncMock(
            side_effect=discord.NotFound(MagicMock(status=404), "gone")
        )
        # Should not raise even though there's nothing to send to.
        await adapter.send_message("123", "hi")

    @pytest.mark.asyncio
    async def test_send_link_attaches_button_and_pins_tts(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock()
        client.get_channel.return_value = channel

        await adapter.send_link("123", "click me", "Open", "https://example.com")

        assert channel.send.await_count == 1
        kwargs = channel.send.await_args.kwargs
        assert kwargs["tts"] is False
        view = kwargs["view"]
        assert any(
            getattr(c, "url", None) == "https://example.com" for c in view.children
        )

    @pytest.mark.asyncio
    async def test_send_file_attaches_bytes_with_display_name(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock()
        client.get_channel.return_value = channel

        await adapter.send_file(
            "123",
            "here's your result",
            FileAttachment(
                filename="chart.png", mime_type="image/png", content=b"\x89PNG"
            ),
        )

        channel.send.assert_awaited_once()
        args, kwargs = channel.send.await_args
        assert args == ("here's your result",)
        attached = kwargs["file"]
        assert isinstance(attached, discord.File)
        assert attached.filename == "chart.png"
        assert kwargs["tts"] is False

    @pytest.mark.asyncio
    async def test_send_file_drops_empty_caption_to_none(self):
        # discord.py rejects empty-string content alongside a file; we
        # collapse `text=""` to None so the upload still succeeds.
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock()
        client.get_channel.return_value = channel

        await adapter.send_file(
            "123",
            "",
            FileAttachment(
                filename="x.bin", mime_type="application/octet-stream", content=b"x"
            ),
        )

        args, _ = channel.send.await_args
        assert args == (None,)

    @pytest.mark.asyncio
    async def test_send_reply_falls_back_to_send_when_message_missing(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock()
        channel.fetch_message = AsyncMock(
            side_effect=discord.NotFound(MagicMock(status=404), "gone")
        )
        client.get_channel.return_value = channel

        await adapter.send_reply("123", "hello", "999")

        channel.send.assert_awaited_once()
        args, kwargs = channel.send.await_args
        assert args == ("hello",)
        assert kwargs["tts"] is False
        assert isinstance(kwargs["allowed_mentions"], discord.AllowedMentions)

    @pytest.mark.asyncio
    async def test_send_reply_falls_back_to_send_without_read_history(self):
        # fetch_message needs Read Message History; gateway delivery doesn't.
        # Forbidden must fall back to a plain send, not swallow the reply.
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock()
        channel.fetch_message = AsyncMock(
            side_effect=discord.Forbidden(MagicMock(status=403), "no read history")
        )
        client.get_channel.return_value = channel

        await adapter.send_reply("123", "hello", "999")

        channel.send.assert_awaited_once()
        assert channel.send.await_args.args == ("hello",)

    @pytest.mark.asyncio
    async def test_send_reply_does_not_retry_a_failed_reply_as_plain_send(self):
        # Only FETCH failures fall back — a failed reply() may have been
        # accepted by Discord, so retrying it as a send could double-post.
        adapter, client = _bare_adapter()
        msg = MagicMock()
        msg.reply = AsyncMock(
            side_effect=discord.HTTPException(MagicMock(status=500), "boom")
        )
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock()
        channel.fetch_message = AsyncMock(return_value=msg)
        client.get_channel.return_value = channel

        with pytest.raises(discord.HTTPException):
            await adapter.send_reply("123", "hello", "999")

        channel.send.assert_not_awaited()


class TestRenameThread:
    @pytest.mark.asyncio
    async def test_renames_resolved_thread(self):
        adapter, client = _bare_adapter()
        thread = MagicMock(spec=discord.Thread)
        thread.edit = AsyncMock()
        client.get_channel.return_value = thread

        assert await adapter.rename_thread("123", "Generated Web Title") is True

        thread.edit.assert_awaited_once_with(name="Generated Web Title")

    @pytest.mark.asyncio
    async def test_refuses_non_thread_channel(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.edit = AsyncMock()
        client.get_channel.return_value = channel

        assert await adapter.rename_thread("123", "Generated Web Title") is False

        channel.edit.assert_not_awaited()


# ── properties ─────────────────────────────────────────────────────────


def _history_channel(*, can_read: bool) -> MagicMock:
    channel = MagicMock(spec=discord.TextChannel)
    channel.permissions_for = MagicMock(
        return_value=MagicMock(view_channel=True, read_message_history=can_read)
    )
    return channel


def _a_card(sent_with: str) -> MagicMock:
    """One that waits for its answer, as the bot sent it."""
    words = {"title": "Delete it all", "does": "It deletes it.", "undo": "Never."}
    payload = {"headline": {"ask": "Run a command"}, "plain_words": words}
    card = MagicMock(spec=discord.Message)
    card.content = card_for(MagicMock(payload=payload)).text
    card.mentions, card.role_mentions, card.attachments = [], [], []
    card.author = MagicMock(bot=True, id=1000, display_name="AutoGPT")
    of_each = {
        "buttons": {"style": 1, "label": "Approve", "custom_id": "appr:a1b2:0"},
        "a link": {
            "style": 5,
            "label": "Answer in AutoGPT",
            "url": "https://x.example",
        },
    }
    said = of_each.get(sent_with)
    row = [discord.Button({"type": 2, **said})] if said else []
    card.components = [MagicMock(spec=discord.ActionRow, children=row)]
    return card


class TestThreadHistory:
    @pytest.mark.asyncio
    async def test_thread_started_from_a_post_includes_that_post_first(self):
        # Toran turns Nick's channel post into a thread and @mentions the bot.
        # Nick's post is the thread's starter message: it lives in the parent
        # channel, not in thread.history(), so it must be fetched separately.
        adapter, _ = _bare_adapter(bot_id=1000)
        bot = _mention(1000, "AutoGPT")

        starter = MagicMock(spec=discord.Message)
        starter.content = "docs should link to platform sign up"
        starter.mentions = []
        starter.role_mentions = []
        starter.author = MagicMock(bot=False, id=2000, display_name="Nick")

        channel = MagicMock(spec=discord.Thread)
        channel.id = 555
        channel.starter_message = None
        channel.parent = MagicMock(spec=discord.TextChannel)
        channel.parent.fetch_message = AsyncMock(return_value=starter)
        channel.history.return_value = _AsyncHistory([])
        message = _message("<@1000> make this happen please", [bot])
        message.channel = channel

        history = await adapter._thread_history(message)

        channel.parent.fetch_message.assert_awaited_once_with(555)
        assert [entry.username for entry in history] == ["Nick"]
        assert history[0].text == "docs should link to platform sign up"

    async def test_a_thread_opened_on_a_card_that_waits_does_not_quote_it(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        channel = MagicMock(spec=discord.Thread)
        channel.id = 555
        channel.starter_message = _a_card("buttons")
        channel.history.return_value = _AsyncHistory([])
        message = _message("<@1000> no, leave it", [_mention(1000, "AutoGPT")])
        message.channel = channel

        [entry] = await adapter._thread_history(message)

        said = "[This thread was opened on an approval card: Run a command]"
        assert entry.text == said

    async def test_thread_without_origin_message_has_no_starter_entry(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        bot = _mention(1000, "AutoGPT")
        channel = MagicMock(spec=discord.Thread)
        channel.id = 555
        channel.starter_message = None
        channel.parent = MagicMock(spec=discord.TextChannel)
        channel.parent.fetch_message = AsyncMock(
            side_effect=discord.NotFound(MagicMock(status=404), "gone")
        )
        channel.history.return_value = _AsyncHistory([])
        message = _message("<@1000> hi", [bot])
        message.channel = channel

        assert await adapter._thread_history(message) == ()

    async def test_cached_starter_is_used_even_when_the_bot_wrote_it(self):
        # A thread opened on one of the bot's own posts (a proactive report,
        # say) is about that post, and the post is not in this thread's
        # session: it was written by another one. Without it the bot answers
        # "why did this fail?" with no idea what "this" is.
        adapter, _ = _bare_adapter(bot_id=1000)
        bot = _mention(1000, "AutoGPT")
        starter = MagicMock(spec=discord.Message)
        starter.id = 555
        starter.content = "Weekly report failed: query engine not connected"
        starter.mentions = []
        starter.role_mentions = []
        starter.author = MagicMock(bot=True, id=1000, display_name="AutoGPT")
        channel = MagicMock(spec=discord.Thread)
        channel.id = 555
        channel.starter_message = starter
        channel.parent = MagicMock(spec=discord.TextChannel)
        channel.parent.fetch_message = AsyncMock()
        channel.history.return_value = _AsyncHistory([])
        message = _message("<@1000> why did this fail?", [bot])
        message.channel = channel

        history = await adapter._thread_history(message)

        channel.parent.fetch_message.assert_not_awaited()
        assert [entry.username for entry in history] == ["AutoGPT"]
        assert history[0].text == "Weekly report failed: query engine not connected"

    async def test_starter_of_a_forum_post_is_read_from_the_thread_itself(self):
        # A forum post's opening message lives inside the thread (same id as
        # the thread) and its parent, a forum, is not a messageable channel.
        adapter, _ = _bare_adapter(bot_id=1000)
        bot = _mention(1000, "AutoGPT")
        starter = MagicMock(spec=discord.Message)
        starter.id = 555
        starter.content = "Bug: the run dialog loses its inputs"
        starter.mentions = []
        starter.role_mentions = []
        starter.author = MagicMock(bot=False, id=2000, display_name="Nick")
        channel = MagicMock(spec=discord.Thread)
        channel.id = 555
        channel.starter_message = None
        channel.parent = MagicMock(spec=discord.ForumChannel)
        channel.fetch_message = AsyncMock(return_value=starter)
        channel.history.return_value = _AsyncHistory([])
        message = _message("<@1000> can you file this?", [bot])
        message.id = 999
        message.channel = channel

        history = await adapter._thread_history(message)

        channel.fetch_message.assert_awaited_once_with(555)
        assert [entry.text for entry in history] == [
            "Bug: the run dialog loses its inputs"
        ]

    async def test_message_that_opened_the_thread_is_not_its_own_context(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        bot = _mention(1000, "AutoGPT")
        channel = MagicMock(spec=discord.Thread)
        channel.id = 555
        channel.parent = MagicMock(spec=discord.ForumChannel)
        message = _message("<@1000> can you file this?", [bot])
        message.id = 555
        channel.starter_message = None
        channel.fetch_message = AsyncMock(return_value=message)
        channel.history.return_value = _AsyncHistory([])
        message.channel = channel

        assert await adapter._thread_history(message) == ()

    async def test_fetches_recent_channel_history_chronological(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        bot = _mention(1000, "AutoGPT")
        earlier = _message("the bot posts the tweet link twice", [])
        earlier.author = MagicMock(bot=False, id=2000, display_name="Toran")
        bot_msg = _message("old bot output", [])
        bot_msg.author = MagicMock(bot=True, id=1000, display_name="AutoGPT")
        latest = _message("yeah, one link is enough", [])
        latest.author = MagicMock(bot=False, id=3000, display_name="Nick")
        channel = _history_channel(can_read=True)
        channel.history.return_value = _AsyncHistory([latest, bot_msg, earlier])
        message = _message("<@1000> update the automation for that", [bot])
        message.channel = channel
        requester = MagicMock(spec=discord.Member)

        with patch(
            "backend.copilot.bot.adapters.discord.adapter.budget_history",
            wraps=budget_history,
        ) as budget:
            history = await adapter._channel_history(message, requester)

        channel.permissions_for.assert_called_once_with(requester)
        channel.history.assert_called_once_with(
            limit=CHANNEL_HISTORY_LIMIT, before=message, oldest_first=False
        )
        assert budget.call_args.kwargs["char_budget"] == CHANNEL_HISTORY_CHAR_BUDGET
        assert [entry.username for entry in history] == ["Toran", "Nick"]
        assert history[0].text == "the bot posts the tweet link twice"

    async def test_channel_history_error_returns_nothing(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        channel = _history_channel(can_read=True)
        channel.history.side_effect = discord.Forbidden(MagicMock(status=403), "no")
        message = _message("<@1000> hi", [_mention(1000, "AutoGPT")])
        message.channel = channel

        requester = MagicMock(spec=discord.Member)
        assert await adapter._channel_history(message, requester) == ()

    async def test_channel_history_is_withheld_from_a_member_who_cannot_read_it(
        self,
    ):
        # The member may post here but not read earlier messages; the bot can,
        # so reading as the bot would put that history in front of them.
        adapter, _ = _bare_adapter(bot_id=1000)
        channel = _history_channel(can_read=False)
        message = _message("<@1000> sum up the above", [_mention(1000, "AutoGPT")])
        message.channel = channel

        requester = MagicMock(spec=discord.Member)
        assert await adapter._channel_history(message, requester) == ()
        channel.history.assert_not_called()

    async def test_channel_history_without_a_requester_reads_nothing(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        channel = _history_channel(can_read=True)
        message = _message("<@1000> hi", [_mention(1000, "AutoGPT")])
        message.channel = channel

        assert await adapter._channel_history(message, None) == ()
        channel.history.assert_not_called()

    async def test_fetches_user_thread_history_chronological(self):
        # Discord returns history newest-first; the adapter reverses it back to
        # chronological order, dropping its own outputs.
        adapter, _ = _bare_adapter(bot_id=1000)
        bot = _mention(1000, "AutoGPT")

        prior_1 = _message("first idea", [])
        prior_1.author = MagicMock(bot=False, id=2000, display_name="Alice")
        prior_2 = _message("<@1000> can ignore old bot ping", [bot])
        prior_2.author = MagicMock(bot=False, id=3000, display_name="Bob")
        bot_msg = _message("old bot output", [])
        bot_msg.author = MagicMock(bot=True, id=1000, display_name="AutoGPT")

        channel = MagicMock(spec=discord.Thread)
        # newest-first as the Discord API delivers it: Bob, (bot), Alice
        channel.history.return_value = _AsyncHistory([prior_2, bot_msg, prior_1])
        message = _message("<@1000> help", [bot])
        message.channel = channel

        history = await adapter._thread_history(message)

        channel.history.assert_called_once_with(
            limit=THREAD_HISTORY_LIMIT,
            before=message,
            oldest_first=False,
        )
        assert [entry.username for entry in history] == ["Alice", "Bob"]
        assert [entry.user_id for entry in history] == ["2000", "3000"]
        assert [entry.text for entry in history] == [
            "first idea",
            "can ignore old bot ping",
        ]

    @pytest.mark.asyncio
    async def test_a_message_that_is_only_an_image_is_named_in_history(self):
        # "^" under a screenshot used to point at nothing: a message with no
        # text was left out of the history entirely.
        adapter, _ = _bare_adapter(bot_id=1000)
        shot = _message("", [])
        shot.author = MagicMock(bot=False, id=2000, display_name="Alice")
        shot.attachments = [_discord_attachment("error.png", "image/png", 10)]
        captioned = _message("this one too", [])
        captioned.author = MagicMock(bot=False, id=3000, display_name="Bob")
        captioned.attachments = [_discord_attachment("log.txt", "text/plain", 10)]
        channel = MagicMock(spec=discord.Thread)
        channel.history.return_value = _AsyncHistory([captioned, shot])
        message = _message("<@1000> ^", [_mention(1000, "AutoGPT")])
        message.channel = channel

        history = await adapter._thread_history(message)

        assert [entry.text for entry in history] == [
            "[Attached file: error.png]",
            "this one too\n[Attached file: log.txt]",
        ]

    @pytest.mark.asyncio
    async def test_drops_oldest_messages_past_the_size_budget(self):
        # A very long thread can't all fit in one copilot request. Keep the most
        # recent messages (newest-first scan, budget cut) and drop the oldest.
        adapter, _ = _bare_adapter(bot_id=1000)

        big = "x" * 5000  # 4 fit in the 24000-char budget, the 5th overflows
        newest_first = []
        for i in range(6, 0, -1):  # User6 (newest) .. User1 (oldest)
            msg = _message(big, [])
            msg.author = MagicMock(bot=False, id=i, display_name=f"User{i}")
            newest_first.append(msg)

        channel = MagicMock(spec=discord.Thread)
        channel.history.return_value = _AsyncHistory(newest_first)
        message = _message("help", [])
        message.channel = channel

        history = await adapter._thread_history(message)

        # Most-recent 4 kept, returned chronologically; oldest two dropped.
        assert [entry.username for entry in history] == [
            "User3",
            "User4",
            "User5",
            "User6",
        ]

    @pytest.mark.asyncio
    async def test_truncates_a_single_oversized_message(self):
        # If the latest message alone exceeds the budget, keep a truncated head
        # rather than drop all context or emit an oversized payload.
        adapter, _ = _bare_adapter(bot_id=1000)
        huge = "y" * (THREAD_HISTORY_CHAR_BUDGET + 6000)
        msg = _message(huge, [])
        msg.author = MagicMock(bot=False, id=2000, display_name="Alice")

        channel = MagicMock(spec=discord.Thread)
        channel.history.return_value = _AsyncHistory([msg])
        message = _message("help", [])
        message.channel = channel

        history = await adapter._thread_history(message)

        assert len(history) == 1
        assert len(history[0].text) <= THREAD_HISTORY_CHAR_BUDGET
        assert history[0].text.endswith("[message truncated]")

    @pytest.mark.asyncio
    async def test_truncated_newest_message_stops_older_messages(self):
        # Once the newest message is truncated to the budget, older messages
        # must not be appended into the whitespace the truncation freed up.
        adapter, _ = _bare_adapter(bot_id=1000)
        huge = "y" * (THREAD_HISTORY_CHAR_BUDGET + 6000)
        newest = _message(huge, [])
        newest.author = MagicMock(bot=False, id=2000, display_name="Newest")
        older = _message("older context", [])
        older.author = MagicMock(bot=False, id=3000, display_name="Older")

        channel = MagicMock(spec=discord.Thread)
        channel.history.return_value = _AsyncHistory([newest, older])  # newest-first
        message = _message("help", [])
        message.channel = channel

        history = await adapter._thread_history(message)

        assert [entry.username for entry in history] == ["Newest"]


class TestProperties:
    def test_platform_name_is_discord(self):
        adapter, _ = _bare_adapter()
        assert adapter.platform_name == "discord"

    def test_chunk_flush_at_is_under_message_limit(self):
        adapter, _ = _bare_adapter()
        assert adapter.chunk_flush_at < adapter.max_message_length


class TestResolveMentions:
    def test_empty_allowlist_returns_text_unchanged_and_no_mentions(self):
        text = "Hello @World, ping @everyone"
        rendered, allowed = _resolve_mentions(text, ())
        assert rendered == text
        assert allowed.everyone is False
        assert allowed.users is False

    def test_resolves_allowlisted_displayname_to_id_markup(self):
        rendered, allowed = _resolve_mentions(
            "Hey @Sue, did you see this?",
            (("Sue", "12345"),),
        )
        assert rendered == "Hey <@12345>, did you see this?"
        assert isinstance(allowed.users, list)
        assert [getattr(u, "id", None) for u in allowed.users] == [12345]
        assert allowed.everyone is False

    def test_leaves_unknown_handles_as_plain_text(self):
        rendered, allowed = _resolve_mentions(
            "Hey @Sue and @Random",
            (("Sue", "12345"),),
        )
        assert "<@12345>" in rendered
        assert "@Random" in rendered  # not on allowlist → stays plain
        assert isinstance(allowed.users, list)
        assert [getattr(u, "id", None) for u in allowed.users] == [12345]

    def test_longest_name_wins_when_handles_share_a_prefix(self):
        # "@John Smith" should match before "@John" so the right user pings.
        rendered, allowed = _resolve_mentions(
            "Ask @John Smith about it",
            (("John", "111"), ("John Smith", "222")),
        )
        assert "<@222>" in rendered
        assert "<@111>" not in rendered
        assert isinstance(allowed.users, list)
        assert any(getattr(u, "id", None) == 222 for u in allowed.users)

    def test_does_not_ping_everyone_or_here(self):
        rendered, allowed = _resolve_mentions(
            "Heads up @everyone and @here",
            (("everyone", "9"),),  # even if a user is named "everyone"…
        )
        # "@everyone" gets substituted to <@9> because the user is on the
        # allowlist, but AllowedMentions.everyone is False so Discord
        # won't ping the @everyone role. "@here" stays plain text.
        assert "<@9>" in rendered
        assert "@here" in rendered
        assert allowed.everyone is False
        assert allowed.roles is False

    def test_does_not_match_inside_emails_or_urls(self):
        # The whole point of word boundaries: a stray "@Sue" inside an
        # email address must stay an email, not a ping.
        rendered, allowed = _resolve_mentions(
            "Email me at hello@Sue.example.com or visit https://Sue.dev",
            (("Sue", "12345"),),
        )
        assert rendered == (
            "Email me at hello@Sue.example.com or visit https://Sue.dev"
        )
        assert allowed.everyone is False

    def test_resolves_role_to_role_markup_and_pings_the_role(self):
        rendered, allowed = _resolve_mentions(
            "Paging @Platform and @Sue",
            (("Platform", "role:42"), ("Sue", "12345")),
        )
        assert rendered == "Paging <@&42> and <@12345>"
        assert isinstance(allowed.roles, list)
        assert [getattr(r, "id", None) for r in allowed.roles] == [42]
        assert isinstance(allowed.users, list)
        assert [getattr(u, "id", None) for u in allowed.users] == [12345]
        assert allowed.everyone is False

    def test_everyone_stays_plain_when_not_allowlisted(self):
        rendered, allowed = _resolve_mentions(
            "Heads up @everyone", (("Platform", "role:42"),)
        )
        assert rendered == "Heads up @everyone"
        assert allowed.everyone is False
        assert allowed.roles is False

    def test_resolves_standalone_mention_alongside_email_in_same_message(self):
        rendered, _ = _resolve_mentions(
            "@Sue, can you check sue@Sue.com?",
            (("Sue", "12345"),),
        )
        # Leading "@Sue" resolves; the one inside the email survives intact.
        assert rendered == "<@12345>, can you check sue@Sue.com?"


class TestCollectMentionableUsers:
    def test_excludes_the_bot_itself(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message(
            "<@1000> please tell <@2000> something",
            mentions=[
                _mention(1000, "AutoGPT"),
                _mention(2000, "Sue"),
            ],
        )
        result = adapter._collect_mentionable_users(msg)
        assert result == (("Asker", "5000"), ("Sue", "2000"))

    def test_dm_lists_only_author_when_only_bot_mentioned(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message("<@1000> hi", mentions=[_mention(1000, "AutoGPT")])
        assert adapter._collect_mentionable_users(msg) == (("Asker", "5000"),)

    @pytest.mark.asyncio
    async def test_send_time_lookup_finds_members_and_roles_but_never_everyone(
        self,
    ):
        adapter, _ = _bare_adapter(bot_id=1000)
        bently = _mention(3000, "Bently")
        bently.name = "bentlybro"
        bently.bot = False
        bot_member = _mention(1000, "AutoGPT")
        bot_member.bot = True
        guild = _guild_with([], [_role(42, "Platform")])
        guild.query_members = AsyncMock(return_value=[bently, bot_member])
        channel = MagicMock(spec=discord.TextChannel)
        channel.guild = guild

        result = await adapter._mentionables_for(
            channel, "Paging @Bently and @Platform, not @everyone", (("Nick", "2"),)
        )

        guild.query_members.assert_awaited_once_with(
            query="Bently", limit=20, cache=False
        )
        assert ("Nick", "2") in result
        assert ("Bently", "3000") in result
        assert ("bentlybro", "3000") in result
        assert ("Platform", "role:42") in result
        assert not any(name == "@everyone" for name, _ in result)
        assert not any(token == "1000" for _, token in result)

    @pytest.mark.asyncio
    async def test_typed_prefix_pings_a_member_with_a_decorated_name(self):
        """The written "@Bently" must ping "Bently [SOMN]".

        Discord matches `query` as a prefix, so the member is found — but
        listing only their full display name and username meant the text the
        author actually wrote matched neither, and the mention rendered as
        plain text that pings nobody.
        """
        adapter, _ = _bare_adapter(bot_id=1000)
        member = _mention(3000, "Bently [SOMN]")
        member.name = "bentlybro"
        member.bot = False
        guild = _guild_with([], [])
        guild.query_members = AsyncMock(return_value=[member])
        channel = MagicMock(spec=discord.TextChannel)
        channel.guild = guild

        pairs = await adapter._mentionables_for(channel, "Paging @Bently", ())
        rendered, allowed = _resolve_mentions("Paging @Bently", pairs)

        assert rendered == "Paging <@3000>"
        assert [obj.id for obj in allowed.users] == [3000]

    @pytest.mark.asyncio
    async def test_an_ambiguous_prefix_stays_plain_text(self):
        # Two members share the typed prefix, so there is no way to know who
        # was meant — pinging whichever sorts first would be worse than not
        # pinging at all.
        adapter, _ = _bare_adapter(bot_id=1000)
        one = _mention(3000, "Bently [SOMN]")
        one.name = "bentlybro"
        one.bot = False
        two = _mention(4000, "Bently Two")
        two.name = "bently2"
        two.bot = False
        guild = _guild_with([], [])
        guild.query_members = AsyncMock(return_value=[one, two])
        channel = MagicMock(spec=discord.TextChannel)
        channel.guild = guild

        pairs = await adapter._mentionables_for(channel, "Paging @Bently", ())
        rendered, allowed = _resolve_mentions("Paging @Bently", pairs)

        assert rendered == "Paging @Bently"
        assert allowed.users is False

    @pytest.mark.asyncio
    async def test_the_person_talking_to_the_bot_outranks_a_role_of_their_name(
        self,
    ):
        """Live repro: the server has a "Bently" role, so "@Bently" belonged to
        a user and a role, counted as a clash, and pinged nobody, though
        Bently had just written to the bot."""
        adapter, _ = _bare_adapter(bot_id=1000)
        guild = _guild_with([], [_role(42, "Bently"), _role(43, "Platform")])
        guild.query_members = AsyncMock(return_value=[])
        channel = MagicMock(spec=discord.Thread)
        channel.guild = guild
        known = (("Bently", "353922987235213313"),)

        text = "Hi @Bently! and @Platform"
        pairs = await adapter._mentionables_for(channel, text, known)
        rendered, allowed = _resolve_mentions(text, pairs)

        assert rendered == "Hi <@353922987235213313>! and <@&43>"
        assert [obj.id for obj in allowed.users] == [353922987235213313]
        assert [obj.id for obj in allowed.roles] == [43]

    @pytest.mark.asyncio
    async def test_an_exact_member_name_outranks_a_prefix_match(self):
        """ "@Sam" with members "Sam" and "Samantha" is Sam, not a clash."""
        adapter, _ = _bare_adapter(bot_id=1000)
        sam = _mention(3000, "Sam")
        sam.name = "sam"
        sam.bot = False
        samantha = _mention(4000, "Samantha")
        samantha.name = "samantha99"
        samantha.bot = False
        guild = _guild_with([], [])
        guild.query_members = AsyncMock(return_value=[sam, samantha])
        channel = MagicMock(spec=discord.TextChannel)
        channel.guild = guild

        pairs = await adapter._mentionables_for(channel, "ping @Sam", ())
        rendered, allowed = _resolve_mentions("ping @Sam", pairs)

        assert rendered == "ping <@3000>"
        assert [obj.id for obj in allowed.users] == [3000]

    @pytest.mark.asyncio
    async def test_a_raw_id_the_model_wrote_pings_the_person_in_the_conversation(
        self,
    ):
        """Live repro: the model wrote "Hi <@353922987235213313>!" from the id
        in its prompt, and Discord rendered a mention that pinged nobody."""
        adapter, _ = _bare_adapter(bot_id=1000)
        guild = _guild_with([], [])
        guild.query_members = AsyncMock(return_value=[])
        channel = MagicMock(spec=discord.Thread)
        channel.guild = guild
        known = (("Bently", "353922987235213313"),)

        text = "Hi <@353922987235213313>!"
        pairs = await adapter._mentionables_for(channel, text, known)
        rendered, allowed = _resolve_mentions(text, pairs)

        assert rendered == text
        assert [obj.id for obj in allowed.users] == [353922987235213313]

    @pytest.mark.asyncio
    async def test_a_raw_id_for_another_server_member_pings_them(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        member = _mention(454545454545454545, "Nick")
        member.bot = False
        guild = _guild_with([], [])
        guild.query_members = AsyncMock(return_value=[])
        guild.get_member = MagicMock(return_value=member)
        channel = MagicMock(spec=discord.TextChannel)
        channel.guild = guild

        text = "cc <@454545454545454545>"
        pairs = await adapter._mentionables_for(channel, text, ())
        _, allowed = _resolve_mentions(text, pairs)

        assert [obj.id for obj in allowed.users] == [454545454545454545]

    @pytest.mark.asyncio
    async def test_a_raw_id_for_someone_outside_the_server_pings_nobody(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        guild = _guild_with([], [])
        guild.query_members = AsyncMock(return_value=[])
        guild.get_member = MagicMock(return_value=None)
        guild.fetch_member = AsyncMock(
            side_effect=discord.NotFound(MagicMock(status=404), "Unknown Member")
        )
        channel = MagicMock(spec=discord.TextChannel)
        channel.guild = guild

        text = "Hi <@999999999999999999>"
        pairs = await adapter._mentionables_for(channel, text, ())
        rendered, allowed = _resolve_mentions(text, pairs)

        assert pairs == ()
        assert rendered == text
        assert allowed.users is False

    def test_a_raw_role_token_pings_only_an_allowlisted_role(self):
        _, allowed = _resolve_mentions(
            "Heads up <@&424242424242424242> and <@&434343434343434343>",
            (("Platform", "role:424242424242424242"),),
        )
        assert [obj.id for obj in allowed.roles] == [424242424242424242]

    @pytest.mark.asyncio
    async def test_send_time_lookup_in_a_dm_keeps_only_known_users(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        channel = MagicMock(spec=discord.DMChannel)
        result = await adapter._mentionables_for(
            channel, "Hey @Bently", (("Nick", "2"),)
        )
        assert result == (("Nick", "2"),)

    @pytest.mark.asyncio
    async def test_send_time_lookup_survives_a_failed_member_query(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        guild = _guild_with([], [_role(42, "Platform")])
        guild.query_members = AsyncMock(side_effect=TimeoutError())
        channel = MagicMock(spec=discord.TextChannel)
        channel.guild = guild

        result = await adapter._mentionables_for(channel, "Hey @Ghost", ())

        assert result == (("Platform", "role:42"),)

    def test_mention_queries_strip_punctuation_and_skip_everyone(self):
        assert _mention_queries(
            "cc @Bently, @Platform. and @everyone plus x@mail.com <@123>"
        ) == ["Bently", "Platform"]

    def test_role_mentions_in_the_inbound_message_become_readable(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _message(
            "<@1000> ask <@&42> please", mentions=[_mention(1000, "AutoGPT")]
        )
        msg.role_mentions = [_role(42, "Platform")]
        assert adapter._strip_mentions(msg) == "ask @Platform please"


def _bare_adapter_with_api() -> tuple[DiscordAdapter, MagicMock, MagicMock]:
    adapter, client = _bare_adapter(bot_id=1000)
    api = MagicMock()
    api.refresh_server_name = AsyncMock()
    adapter._api = api
    return adapter, client, api


def _guild(guild_id: int, name: str | None) -> MagicMock:
    g = MagicMock()
    g.id = guild_id
    g.name = name
    return g


class TestRefreshServerNames:
    @pytest.mark.asyncio
    async def test_pushes_every_guild_to_the_backend(self):
        adapter, client, api = _bare_adapter_with_api()
        client.guilds = [_guild(1, "Server One"), _guild(2, "Server Two")]
        await adapter._refresh_known_server_names()
        assert api.refresh_server_name.await_count == 2
        api.refresh_server_name.assert_any_await(
            platform="discord", platform_server_id="1", server_name="Server One"
        )
        api.refresh_server_name.assert_any_await(
            platform="discord", platform_server_id="2", server_name="Server Two"
        )

    @pytest.mark.asyncio
    async def test_skips_guild_with_blank_name(self):
        adapter, _, api = _bare_adapter_with_api()
        await adapter._refresh_server_name(_guild(99, ""))
        api.refresh_server_name.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_swallows_backend_errors(self):
        adapter, _, api = _bare_adapter_with_api()
        api.refresh_server_name.side_effect = RuntimeError("rpc down")
        # Must not raise — refreshing names is never critical-path.
        await adapter._refresh_server_name(_guild(1, "Server One"))


# ── on_thread_remove ────────────────────────────────────────────────────


def _thread(thread_id: int) -> MagicMock:
    thread = MagicMock(spec=discord.Thread)
    thread.id = thread_id
    return thread


def _register_events_with_mocked_decorator(adapter: DiscordAdapter) -> dict:
    """Capture the @client.event handlers without actually attaching to
    discord.py. Returns a name→coroutine map for direct invocation."""
    handlers: dict = {}

    def _event(coro):
        handlers[coro.__name__] = coro
        return coro

    adapter._client.event = _event  # type: ignore[assignment]
    adapter._register_events()
    return handlers


class TestOnThreadRemove:
    @pytest.mark.asyncio
    async def test_removal_unsubscribes_thread(self):
        # We use on_thread_remove instead of on_thread_member_remove so we
        # don't need the privileged `members` intent. The trade-off is that
        # this only tells us the bot lost access — which is exactly when we
        # want to drop the subscription, so the trade-off is free.
        adapter, _ = _bare_adapter(bot_id=1000)
        handlers = _register_events_with_mocked_decorator(adapter)

        with patch(
            "backend.copilot.bot.threads.unsubscribe",
            new=AsyncMock(),
        ) as mock_unsub:
            await handlers["on_thread_remove"](_thread(555))

        mock_unsub.assert_awaited_once_with("discord", "555")

    @pytest.mark.asyncio
    async def test_swallows_redis_failures(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        handlers = _register_events_with_mocked_decorator(adapter)

        with patch(
            "backend.copilot.bot.threads.unsubscribe",
            new=AsyncMock(side_effect=RuntimeError("redis down")),
        ):
            # Must not raise — cleanup is never critical-path.
            await handlers["on_thread_remove"](_thread(555))


# ── on_message: locked threads ──────────────────────────────────────────


class TestLockedThread:
    @pytest.mark.asyncio
    async def test_locked_thread_message_is_skipped(self):
        # A locked thread rejects bot sends, so processing the message would
        # just burn a turn and error on every reply. Bail before the handler.
        adapter, _ = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)

        thread = _thread(555)
        thread.locked = True
        msg = MagicMock()
        msg.author = MagicMock(id=2000, bot=False)
        msg.channel = thread

        await handlers["on_message"](msg)

        callback.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unlocked_thread_message_is_processed(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)

        thread = _thread(555)
        thread.locked = False
        msg = MagicMock()
        msg.id = 999
        msg.author = MagicMock(id=2000, bot=False, display_name="Bently")
        msg.guild = MagicMock(id=111)
        msg.channel = thread
        msg.content = "hi"
        msg.mentions = []

        await handlers["on_message"](msg)

        callback.assert_awaited_once()

    def _channel_message(self, replied_author_id: int | None) -> MagicMock:
        channel = MagicMock(spec=discord.TextChannel)
        channel.id = 222
        channel.name = "general"
        msg = MagicMock()
        msg.id = 999
        msg.author = MagicMock(id=2000, bot=False, display_name="Bently")
        msg.guild = MagicMock(id=111)
        msg.guild.name = "SG"
        msg.channel = channel
        msg.content = "and now?"
        msg.mentions = []
        msg.attachments = []
        msg.message_snapshots = []
        if replied_author_id is None:
            msg.reference = None
        else:
            replied = MagicMock(spec=discord.Message, content="On it.")
            replied.author = MagicMock(id=replied_author_id)
            msg.reference = MagicMock(resolved=replied)
        return msg

    @pytest.mark.asyncio
    async def test_a_channel_reply_to_the_bot_is_processed(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)

        await handlers["on_message"](self._channel_message(replied_author_id=1000))

        callback.assert_awaited_once()
        assert callback.await_args.args[0].replied_to_bot is True

    @pytest.mark.asyncio
    async def test_a_channel_message_neither_mentioning_nor_replying_is_dropped(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)

        await handlers["on_message"](self._channel_message(replied_author_id=None))
        await handlers["on_message"](self._channel_message(replied_author_id=3000))

        callback.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_channel_reply_to_the_bot_carries_the_channel_history(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)
        msg = self._channel_message(replied_author_id=1000)
        msg.author = MagicMock(spec=discord.Member, id=2000, bot=False)
        history = (MagicMock(),)

        with patch.object(
            adapter, "_channel_history", new=AsyncMock(return_value=history)
        ) as fetch:
            await handlers["on_message"](msg)

        fetch.assert_awaited_once_with(msg, msg.author)
        assert callback.await_args.args[0].thread_history == history

    @pytest.mark.asyncio
    async def test_a_thread_reply_to_the_bot_carries_the_thread_history(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)
        msg = self._channel_message(replied_author_id=1000)
        thread = _thread(555)
        thread.locked = False
        msg.channel = thread
        history = (MagicMock(),)

        with patch.object(
            adapter, "_thread_history", new=AsyncMock(return_value=history)
        ) as fetch:
            await handlers["on_message"](msg)

        fetch.assert_awaited_once_with(msg, thread)
        assert callback.await_args.args[0].thread_history == history

    @pytest.mark.asyncio
    async def test_on_message_rewrites_referenced_links_in_text(self):
        # End-to-end through on_message: a channel @mention linking another
        # channel attaches that conversation and rewrites the raw link into a
        # readable #name in the forwarded text.
        adapter, client = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)

        ref = _referenced_channel(
            "general", 111, [_prior(2000, "Krz", "the decision was X")]
        )
        client.get_channel.return_value = ref

        guild = MagicMock(id=111)
        guild.get_member = MagicMock(return_value=MagicMock(spec=discord.Member))
        msg = MagicMock()
        msg.id = 999
        msg.author = MagicMock(id=2000, bot=False, display_name="Bently")
        msg.guild = guild
        msg.channel = MagicMock(id=555)  # a normal channel, not a Thread
        msg.content = "<@1000> read https://discord.com/channels/111/222/333"
        msg.mentions = [_mention(1000, "AutoGPT")]
        msg.message_snapshots = []

        await handlers["on_message"](msg)

        callback.assert_awaited_once()
        ctx = callback.await_args.args[0]
        assert len(ctx.referenced_conversations) == 1
        assert ctx.referenced_conversations[0].title == "general"
        assert "#general" in ctx.text
        assert "discord.com/channels" not in ctx.text


class TestReplyContext:
    @staticmethod
    def _replied(content: str, author_name: str = "Bently") -> MagicMock:
        replied = MagicMock(spec=discord.Message)
        replied.content = content
        replied.mentions = []
        replied.message_snapshots = []
        replied.author = MagicMock(display_name=author_name)
        return replied

    @pytest.mark.asyncio
    async def test_resolve_reply_uses_resolved_message(self):
        adapter, _ = _bare_adapter()
        replied = self._replied("fact about space")
        msg = MagicMock()
        msg.message_snapshots = []
        msg.reference = MagicMock(resolved=replied)
        assert await adapter._resolve_reply(msg) is replied

    @pytest.mark.asyncio
    async def test_no_reference_resolves_to_none(self):
        adapter, _ = _bare_adapter()
        msg = MagicMock()
        msg.reference = None
        assert await adapter._resolve_reply(msg) is None

    @pytest.mark.asyncio
    async def test_forward_is_not_treated_as_reply(self):
        # A forward also populates ``reference`` but is handled via snapshots.
        adapter, _ = _bare_adapter()
        msg = MagicMock()
        msg.message_snapshots = [MagicMock()]
        msg.reference = MagicMock(resolved=self._replied("x"))
        assert await adapter._resolve_reply(msg) is None

    @pytest.mark.asyncio
    async def test_fetches_reply_when_not_resolved(self):
        adapter, _ = _bare_adapter()
        replied = self._replied("fetched body")
        channel = MagicMock(spec=discord.TextChannel)
        channel.fetch_message = AsyncMock(return_value=replied)
        msg = MagicMock()
        msg.message_snapshots = []
        msg.reference = MagicMock(resolved=None, message_id=42)
        msg.channel = channel
        assert await adapter._resolve_reply(msg) is replied
        channel.fetch_message.assert_awaited_once_with(42)

    @pytest.mark.asyncio
    async def test_a_reply_to_a_deleted_message_is_not_fetched(self):
        # Discord marks a deleted target with ``DeletedReferencedMessage``; a
        # fetch can only 404, and it would run for every such channel reply.
        adapter, _ = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.fetch_message = AsyncMock()
        msg = MagicMock()
        msg.message_snapshots = []
        msg.reference = MagicMock(
            resolved=MagicMock(spec=discord.DeletedReferencedMessage), message_id=42
        )
        msg.channel = channel
        assert await adapter._resolve_reply(msg) is None
        channel.fetch_message.assert_not_awaited()

    def test_with_reply_context_prepends_quoted_message(self):
        adapter, _ = _bare_adapter()
        replied = self._replied("fact about space", author_name="AutoBoostBot")
        out = adapter._with_reply_context(replied, "can you tell me?")
        assert "[Replying to AutoBoostBot]" in out
        assert "fact about space" in out
        assert out.endswith("can you tell me?")

    def test_with_reply_context_names_the_replied_to_files(self):
        adapter, _ = _bare_adapter()
        replied = self._replied("", author_name="Toran")
        replied.attachments = [_discord_attachment("error.png", "image/png", 10)]
        out = adapter._with_reply_context(replied, "what does this say?")
        assert out == (
            "[Replying to Toran]\n[Attached file: error.png]\n\nwhat does this say?"
        )

    @pytest.mark.parametrize("sent_with", ["buttons", "a link", "nothing"])
    def test_a_card_that_waits_is_not_quoted(self, sent_with):
        """What it says is not the user's, who may only be saying no to it, and the
        call's own words on it are not for the model either."""
        adapter, _ = _bare_adapter()
        replied = _a_card(sent_with)
        replied.message_snapshots = []

        out = adapter._with_reply_context(replied, "no, leave it")

        assert out == "[Replying to an approval card: Run a command]\n\nno, leave it"

    def test_a_card_in_another_form_is_known_by_its_buttons(self):
        """One of ours, whose first line isn't as ``card_for`` writes it."""
        adapter, _ = _bare_adapter()
        replied = _a_card("buttons")
        replied.message_snapshots, replied.content = [], "Run a command?\nrm -rf old"

        out = adapter._with_reply_context(replied, "no")

        assert out == "[Replying to an approval card: Run a command?]\n\nno"

    def test_of_a_card_with_a_long_headline_only_its_start_is_told(self):
        adapter, _ = _bare_adapter()
        replied = _a_card("buttons")
        replied.content = f"⏸️ **Run {'x' * 900}**\nWhat it does: Delete it all."

        out = adapter._with_reply_context(replied, "")

        assert out.startswith("[Replying to an approval card: Run xxx")
        assert len(out) < 250

    def test_a_question_with_buttons_is(self):
        adapter, _ = _bare_adapter()
        replied = self._replied("Which folder?", author_name="AutoGPT")
        replied.author.id = 1000
        button = discord.Button(
            {"type": 2, "style": 2, "label": "Drafts", "custom_id": "qans:a1b2:0"}
        )
        replied.components = [MagicMock(spec=discord.ActionRow, children=[button])]

        out = adapter._with_reply_context(replied, "the first")

        assert out == "[Replying to AutoGPT]\nWhich folder?\n\nthe first"

    def test_a_person_who_writes_as_a_card_does_is_quoted(self):
        adapter, _ = _bare_adapter()
        replied = self._replied("⏸️ pausing this until Monday", author_name="Toran")
        replied.author.bot = False
        replied.components = []

        out = adapter._with_reply_context(replied, "why?")

        assert out == "[Replying to Toran]\n⏸️ pausing this until Monday\n\nwhy?"

    @pytest.mark.parametrize(
        "text, bot_id",
        [
            ("⏸️ Deployment paused\nDon't push before Monday.", 1000),
            ("⏸️ **Deployment paused**\nDon't push before Monday.", 7),
        ],
        ids=["ours in another form", "another bot's in the same form"],
    )
    def test_what_a_bot_says_that_is_no_card_of_ours_is_quoted(self, text, bot_id):
        adapter, _ = _bare_adapter(bot_id=1000)
        replied = self._replied(text, author_name="Deployer")
        replied.author.bot, replied.author.id = True, bot_id
        replied.components = []

        out = adapter._with_reply_context(replied, "why?")

        assert out == f"[Replying to Deployer]\n{text}\n\nwhy?"

    def test_nor_is_another_bots_with_a_button_like_ours_a_card(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        replied = _a_card("buttons")
        replied.message_snapshots, replied.content = [], "Ship it?"
        replied.author = MagicMock(bot=True, id=7, display_name="Deployer")

        out = adapter._with_reply_context(replied, "yes")

        assert out == "[Replying to Deployer]\nShip it?\n\nyes"

    def test_with_reply_context_noop_without_reply(self):
        adapter, _ = _bare_adapter()
        assert adapter._with_reply_context(None, "hi") == "hi"

    @pytest.mark.asyncio
    async def test_on_message_includes_replied_message(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)

        replied = self._replied("fact about space", author_name="AutoBoostBot")
        guild = MagicMock(id=111)
        guild.get_member = MagicMock(return_value=MagicMock(spec=discord.Member))
        msg = MagicMock()
        msg.id = 999
        msg.author = MagicMock(id=2000, bot=False, display_name="Bently")
        msg.guild = guild
        msg.channel = MagicMock(id=555)  # a normal channel, not a Thread
        msg.content = "<@1000> can you tell me?"
        msg.mentions = [_mention(1000, "AutoGPT")]
        msg.message_snapshots = []
        msg.reference = MagicMock(resolved=replied)

        await handlers["on_message"](msg)

        callback.assert_awaited_once()
        ctx = callback.await_args.args[0]
        assert "fact about space" in ctx.text
        assert "can you tell me?" in ctx.text

    @pytest.mark.asyncio
    async def test_on_message_attaches_the_replied_to_image(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)

        replied = self._replied("", author_name="Toran")
        replied.attachments = [_discord_attachment("error.png", "image/png", 3)]
        guild = MagicMock(id=111)
        guild.get_member = MagicMock(return_value=MagicMock(spec=discord.Member))
        msg = MagicMock()
        msg.id = 999
        msg.author = MagicMock(id=2000, bot=False, display_name="Bently")
        msg.guild = guild
        msg.channel = MagicMock(id=555)
        msg.content = "<@1000> what does this say?"
        msg.mentions = [_mention(1000, "AutoGPT")]
        msg.message_snapshots = []
        msg.attachments = []
        msg.reference = MagicMock(resolved=replied)

        await handlers["on_message"](msg)

        ctx = callback.await_args.args[0]
        assert [a.filename for a in ctx.attachments] == ["error.png"]
        assert "[Attached file: error.png]" in ctx.text

    @pytest.mark.asyncio
    async def test_options_in_a_reply_are_read_before_the_reply_context(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)

        replied = self._replied("fact about space", author_name="AutoBoostBot")
        guild = MagicMock(id=111)
        guild.get_member = MagicMock(return_value=MagicMock(spec=discord.Member))
        msg = MagicMock()
        msg.id = 999
        msg.author = MagicMock(id=2000, bot=False, display_name="Bently")
        msg.guild = guild
        msg.channel = MagicMock(id=555)
        msg.content = "<@1000> expert=Bolt mode=smart can you tell me?"
        msg.mentions = [_mention(1000, "AutoGPT")]
        msg.message_snapshots = []
        msg.reference = MagicMock(resolved=replied)

        await handlers["on_message"](msg)

        ctx = callback.await_args.args[0]
        assert ctx.options == TurnOptions(expert_name="Bolt", model="advanced")
        assert "expert=" not in ctx.text and "mode=" not in ctx.text
        assert ctx.text.endswith("can you tell me?")

    @pytest.mark.asyncio
    async def test_links_inside_replied_message_are_not_fetched(self):
        # A link that only appears in the quoted reply (not the user's own
        # message) is context, not a request — it must not trigger a fetch or
        # get rewritten. Guards against scanning the combined text.
        adapter, client = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)

        replied = self._replied(
            "see https://discord.com/channels/111/222/333", author_name="Krz"
        )
        guild = MagicMock(id=111)
        guild.get_member = MagicMock(return_value=MagicMock(spec=discord.Member))
        msg = MagicMock()
        msg.id = 999
        msg.author = MagicMock(id=2000, bot=False, display_name="Bently")
        msg.guild = guild
        msg.channel = MagicMock(id=555)
        msg.content = "<@1000> thanks!"  # no link of its own
        msg.mentions = [_mention(1000, "AutoGPT")]
        msg.message_snapshots = []
        msg.reference = MagicMock(resolved=replied)

        await handlers["on_message"](msg)

        callback.assert_awaited_once()
        ctx = callback.await_args.args[0]
        # No channel history fetched, and the quoted link is left as-is.
        client.get_channel.assert_not_called()
        assert ctx.referenced_conversations == ()
        assert "https://discord.com/channels/111/222/333" in ctx.text

    @pytest.mark.asyncio
    async def test_links_inside_forwarded_message_are_not_fetched(self):
        # A link that only appears in a forwarded message is quoted context,
        # not the user's request — it must not be fetched or rewritten.
        adapter, client = _bare_adapter(bot_id=1000)
        callback = AsyncMock()
        adapter.on_message(callback)
        handlers = _register_events_with_mocked_decorator(adapter)

        guild = MagicMock(id=111)
        guild.get_member = MagicMock(return_value=MagicMock(spec=discord.Member))
        msg = MagicMock()
        msg.id = 999
        msg.author = MagicMock(id=2000, bot=False, display_name="Bently")
        msg.guild = guild
        msg.channel = MagicMock(id=555)
        msg.content = "<@1000> look at this"  # no link of its own
        msg.mentions = [_mention(1000, "AutoGPT")]
        msg.message_snapshots = [
            _snapshot("see https://discord.com/channels/111/222/333")
        ]
        msg.reference = None

        await handlers["on_message"](msg)

        callback.assert_awaited_once()
        ctx = callback.await_args.args[0]
        client.get_channel.assert_not_called()
        assert ctx.referenced_conversations == ()
        assert "[Forwarded message]" in ctx.text
        assert "https://discord.com/channels/111/222/333" in ctx.text


# ── Proactive output (backend → platform) ──────────────────────────────


def _guild_channel(channel_id: int, name: str, can_send: bool) -> MagicMock:
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = channel_id
    channel.name = name
    perms = MagicMock()
    perms.send_messages = can_send
    channel.permissions_for = MagicMock(return_value=perms)
    return channel


def _guild_with_channels(
    guild_id: int, name: str, channels: list[MagicMock]
) -> MagicMock:
    guild = MagicMock()
    guild.id = guild_id
    guild.name = name
    guild.me = MagicMock()
    guild.text_channels = channels
    return guild


class TestProactiveOutput:
    @pytest.mark.asyncio
    async def test_list_text_channels_filters_servers_and_permissions(self):
        adapter, client = _bare_adapter()
        g1 = _guild_with_channels(
            111,
            "Guild One",
            [
                _guild_channel(10, "general", True),
                _guild_channel(11, "locked", False),
            ],
        )
        g2 = _guild_with_channels(222, "Guild Two", [_guild_channel(20, "other", True)])
        client.guilds = [g1, g2]

        result = await adapter.list_text_channels(("111",))

        assert [(c.id, c.name, c.server_id) for c in result] == [
            ("10", "general", "111")
        ]

    @pytest.mark.asyncio
    async def test_get_channel_server_id_returns_guild(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.guild = MagicMock(id=111)
        client.get_channel.return_value = channel

        assert await adapter.get_channel_server_id("10") == "111"

    @pytest.mark.asyncio
    async def test_get_channel_server_id_none_when_missing(self):
        adapter, client = _bare_adapter()
        client.get_channel.return_value = None
        client.fetch_channel = AsyncMock(
            side_effect=discord.NotFound(MagicMock(status=404), "gone")
        )
        assert await adapter.get_channel_server_id("10") is None

    @pytest.mark.asyncio
    async def test_get_channel_server_id_none_for_non_numeric_id(self):
        # A non-snowflake channel_id (a caller-chosen edit target, not
        # necessarily one that passed the numeric-ID grammar check first)
        # must resolve to None rather than raise ValueError out of int().
        adapter, client = _bare_adapter()

        assert await adapter.get_channel_server_id("not-a-snowflake") is None
        client.get_channel.assert_not_called()

    @pytest.mark.asyncio
    async def test_post_channel_message_returns_ref_with_url(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        sent = MagicMock(id=999, jump_url="https://discord.com/channels/1/2/999")
        channel.send = AsyncMock(return_value=sent)
        client.get_channel.return_value = channel

        ref = await adapter.post_channel_message("10", "hello")

        assert ref is not None
        assert ref.id == "999"
        assert ref.url == "https://discord.com/channels/1/2/999"

    @pytest.mark.asyncio
    async def test_create_channel_thread_creates_and_posts(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        thread = MagicMock(spec=discord.Thread)
        thread.id = 555
        thread.jump_url = "https://discord.com/channels/1/555"
        body = MagicMock()
        body.id = 901
        body.jump_url = "https://discord.com/channels/1/555/901"
        thread.send = AsyncMock(return_value=body)
        channel.create_thread = AsyncMock(return_value=thread)
        client.get_channel.return_value = channel

        ref = await adapter.create_channel_thread("10", "Monday update", "body")

        assert ref is not None
        # `id` addresses the body message so it can be edited; `channel_id`
        # is the thread, where the message lives and where follow-ups go.
        assert ref.id == "901"
        assert ref.channel_id == "555"
        assert ref.editable is True
        channel.create_thread.assert_awaited_once()
        thread.send.assert_awaited()

    @pytest.mark.asyncio
    async def test_create_channel_thread_rejects_non_text_channel(self):
        adapter, client = _bare_adapter()
        client.get_channel.return_value = MagicMock(spec=discord.Thread)

        assert await adapter.create_channel_thread("10", "x", "body") is None

    @pytest.mark.asyncio
    async def test_send_chunked_splits_long_text(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock(
            side_effect=lambda *a, **k: MagicMock(id=1, jump_url="u")
        )
        client.get_channel.return_value = channel

        long_text = ("word " * 1000).strip()
        ref = await adapter.post_channel_message("10", long_text)

        assert ref is not None
        # 5000 chars at ~1900/chunk → more than one send.
        assert channel.send.await_count >= 2

    @pytest.mark.asyncio
    async def test_post_message_keeps_first_chunk_on_later_failure(self):
        # First chunk posts, a later chunk 500s: the already-posted message is
        # surfaced (partial success) rather than discarded into a retry-duplicate.
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        first = MagicMock(id=111, jump_url="u1")
        channel.send = AsyncMock(
            side_effect=[first, discord.HTTPException(MagicMock(status=500), "boom")]
        )
        client.get_channel.return_value = channel

        ref = await adapter.post_channel_message("10", ("word " * 1000).strip())

        assert ref is not None
        assert ref.id == "111"
        # Prove the later (failing) chunk was actually reached, so chunk-sizing
        # changes can't quietly turn this into a single-send happy path.
        assert channel.send.await_count >= 2

    @pytest.mark.asyncio
    async def test_post_message_returns_none_when_first_chunk_fails(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.send = AsyncMock(
            side_effect=discord.HTTPException(MagicMock(status=500), "boom")
        )
        client.get_channel.return_value = channel

        assert await adapter.post_channel_message("10", "hi") is None

    @pytest.mark.asyncio
    async def test_create_thread_returns_ref_when_content_post_fails(self):
        # Thread created but posting body fails → still return the thread ref so
        # the caller doesn't retry and spawn a duplicate thread.
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        thread = MagicMock(spec=discord.Thread)
        thread.id = 777
        thread.jump_url = "https://discord.com/t/777"
        thread.send = AsyncMock(
            side_effect=discord.HTTPException(MagicMock(status=500), "boom")
        )
        channel.create_thread = AsyncMock(return_value=thread)
        client.get_channel.return_value = channel

        ref = await adapter.create_channel_thread("10", "Monday", "body")

        assert ref is not None
        # The thread exists, so its id must reach the caller (a retry would
        # duplicate it), but there is no body message to edit.
        assert ref.id == "777"
        assert ref.channel_id == "777"
        assert ref.editable is False

    @pytest.mark.asyncio
    async def test_edit_channel_message_edits_in_place(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        message = MagicMock()
        message.edit = AsyncMock()
        channel.fetch_message = AsyncMock(return_value=message)
        client.get_channel.return_value = channel

        outcome = await adapter.edit_channel_message("10", "999", "updated text")

        assert outcome == EditOutcome.OK
        message.edit.assert_awaited_once()
        assert message.edit.call_args.kwargs["content"] == "updated text"
        # An edit carries model-authored content, so it must pass the same
        # mention suppressor as a send — without it, "@everyone" in an edit
        # pings the server.
        allowed = message.edit.call_args.kwargs["allowed_mentions"]
        assert allowed.everyone is False
        assert allowed.roles is False

    @pytest.mark.asyncio
    async def test_edit_channel_message_not_found_when_message_missing(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        channel.fetch_message = AsyncMock(
            side_effect=discord.NotFound(MagicMock(status=404), "gone")
        )
        client.get_channel.return_value = channel

        outcome = await adapter.edit_channel_message("10", "999", "updated text")

        assert outcome == EditOutcome.NOT_FOUND

    @pytest.mark.asyncio
    async def test_edit_channel_message_not_found_for_bad_ref_id(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        client.get_channel.return_value = channel

        outcome = await adapter.edit_channel_message("10", "not-a-number", "x")

        assert outcome == EditOutcome.NOT_FOUND

    @pytest.mark.asyncio
    async def test_edit_channel_message_not_found_for_non_numeric_channel_id(self):
        adapter, client = _bare_adapter()

        outcome = await adapter.edit_channel_message("not-a-snowflake", "999", "x")

        assert outcome == EditOutcome.NOT_FOUND
        client.get_channel.assert_not_called()

    @pytest.mark.asyncio
    async def test_edit_channel_message_failed_when_platform_rejects(self):
        adapter, client = _bare_adapter()
        channel = MagicMock(spec=discord.TextChannel)
        message = MagicMock()
        message.edit = AsyncMock(
            side_effect=discord.HTTPException(MagicMock(status=403), "forbidden")
        )
        channel.fetch_message = AsyncMock(return_value=message)
        client.get_channel.return_value = channel

        outcome = await adapter.edit_channel_message("10", "999", "updated text")

        assert outcome == EditOutcome.FAILED

    @pytest.mark.asyncio
    async def test_edit_channel_message_not_found_for_non_messageable_channel(self):
        adapter, client = _bare_adapter()
        client.get_channel.return_value = None
        client.fetch_channel = AsyncMock(
            side_effect=discord.NotFound(MagicMock(status=404), "gone")
        )

        outcome = await adapter.edit_channel_message("10", "999", "x")

        assert outcome == EditOutcome.NOT_FOUND


# ── Referenced-conversation fetch ──────────────────────────────────────


def _referenced_channel(
    name: str, guild_id: int, priors: list[MagicMock], *, can_access: bool = True
) -> MagicMock:
    channel = MagicMock(spec=discord.TextChannel)
    channel.name = name
    channel.guild = MagicMock(id=guild_id)
    channel.history = MagicMock(return_value=_AsyncHistory(priors))
    perms = MagicMock(view_channel=can_access, read_message_history=can_access)
    channel.permissions_for = MagicMock(return_value=perms)
    return channel


def _referenced_thread(
    guild_id: int,
    priors: list[MagicMock],
    *,
    is_private: bool = True,
    is_member: bool = True,
    manage_threads: bool = False,
) -> MagicMock:
    thread = MagicMock(spec=discord.Thread)
    thread.name = "secret-thread"
    thread.guild = MagicMock(id=guild_id)
    thread.history = MagicMock(return_value=_AsyncHistory(priors))
    thread.is_private = MagicMock(return_value=is_private)
    perms = MagicMock(
        view_channel=True, read_message_history=True, manage_threads=manage_threads
    )
    thread.permissions_for = MagicMock(return_value=perms)
    if is_member:
        thread.fetch_member = AsyncMock(return_value=MagicMock())
    else:
        thread.fetch_member = AsyncMock(
            side_effect=discord.NotFound(MagicMock(status=404), "not a member")
        )
    return thread


def _prior(author_id: int, display_name: str, content: str) -> MagicMock:
    msg = MagicMock()
    msg.author = MagicMock(id=author_id, display_name=display_name)
    msg.content = content
    msg.mentions = []
    return msg


def _incoming(guild_id: int | None, channel_id: int) -> MagicMock:
    message = MagicMock()
    message.channel = MagicMock(id=channel_id)
    message.author = MagicMock(id=42)
    if guild_id is None:
        message.guild = None
    else:
        guild = MagicMock(id=guild_id)
        # By default the requester is a member of the guild; tests override
        # get_member / channel perms to exercise the access checks.
        guild.get_member = MagicMock(return_value=MagicMock(spec=discord.Member))
        message.guild = guild
    return message


class TestFetchReferencedConversations:
    @pytest.mark.asyncio
    async def test_fetches_same_guild_referenced_thread(self):
        adapter, client = _bare_adapter()
        ref = _referenced_channel(
            "Release v0.6.61", 111, [_prior(2000, "Krz", "bump the version")]
        )
        client.get_channel.return_value = ref

        result = await adapter._fetch_referenced_conversations(
            _incoming(111, 555),
            "find my mentions in https://discord.com/channels/111/222/333",
        )

        assert len(result) == 1
        assert result[0].title == "Release v0.6.61"
        assert result[0].channel_id == "222"
        assert result[0].messages[0].text == "bump the version"

    @pytest.mark.asyncio
    async def test_uses_message_author_when_member_cache_is_empty(self):
        # The bot runs without the privileged members intent, so
        # guild.get_member can return None. message.author is the authoritative
        # Member for guild messages and must be used instead.
        adapter, client = _bare_adapter()
        ref = _referenced_channel("general", 111, [_prior(1, "A", "hi there")])
        client.get_channel.return_value = ref
        message = _incoming(111, 555)
        message.guild.get_member = MagicMock(return_value=None)  # cache miss
        message.author = MagicMock(spec=discord.Member, id=42)

        result = await adapter._fetch_referenced_conversations(
            message, "https://discord.com/channels/111/222/333"
        )

        assert len(result) == 1
        assert result[0].messages[0].text == "hi there"

    @pytest.mark.asyncio
    async def test_fetches_specific_message_in_current_channel(self):
        # A permalink to a specific message in the channel the user is posting
        # in is a real "read this exact message" request, not redundant context.
        adapter, client = _bare_adapter()
        ref = _referenced_channel("autopilot", 111, [_prior(1, "A", "the answer")])
        client.get_channel.return_value = ref

        result = await adapter._fetch_referenced_conversations(
            _incoming(111, 222),  # current channel == the linked channel
            "https://discord.com/channels/111/222/333",
        )

        assert len(result) == 1
        assert result[0].messages[0].text == "the answer"

    @pytest.mark.asyncio
    async def test_skips_private_thread_when_requester_not_member(self):
        # The bot is in the private thread, but the requester isn't — its
        # content must not leak to them.
        adapter, client = _bare_adapter()
        thread = _referenced_thread(111, [_prior(1, "A", "secret")], is_member=False)
        client.get_channel.return_value = thread

        result = await adapter._fetch_referenced_conversations(
            _incoming(111, 555), "https://discord.com/channels/111/222/333"
        )

        assert result == ()

    @pytest.mark.asyncio
    async def test_reads_private_thread_when_requester_is_member(self):
        adapter, client = _bare_adapter()
        thread = _referenced_thread(111, [_prior(1, "A", "secret")], is_member=True)
        client.get_channel.return_value = thread

        result = await adapter._fetch_referenced_conversations(
            _incoming(111, 555), "https://discord.com/channels/111/222/333"
        )

        assert len(result) == 1
        assert result[0].messages[0].text == "secret"

    @pytest.mark.asyncio
    async def test_reads_private_thread_with_manage_threads(self):
        # manage_threads grants access like it does in the Discord client.
        adapter, client = _bare_adapter()
        thread = _referenced_thread(
            111, [_prior(1, "A", "secret")], is_member=False, manage_threads=True
        )
        client.get_channel.return_value = thread

        result = await adapter._fetch_referenced_conversations(
            _incoming(111, 555), "https://discord.com/channels/111/222/333"
        )

        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_skips_cross_guild_reference(self):
        adapter, client = _bare_adapter()
        ref = _referenced_channel("Other", 999, [_prior(2000, "X", "secret")])
        client.get_channel.return_value = ref

        result = await adapter._fetch_referenced_conversations(
            _incoming(111, 555), "https://discord.com/channels/999/222/333"
        )

        assert result == ()

    @pytest.mark.asyncio
    async def test_skips_channel_requester_cannot_view(self):
        # The bot's gateway can read this channel, but the requesting member
        # can't — its history must not leak to them.
        adapter, client = _bare_adapter()
        ref = _referenced_channel(
            "Private", 111, [_prior(2000, "X", "secret")], can_access=False
        )
        client.get_channel.return_value = ref

        result = await adapter._fetch_referenced_conversations(
            _incoming(111, 555), "https://discord.com/channels/111/222/333"
        )

        assert result == ()

    @pytest.mark.asyncio
    async def test_skips_when_requester_not_a_member(self):
        adapter, client = _bare_adapter()
        message = _incoming(111, 555)
        message.guild.get_member = MagicMock(return_value=None)

        result = await adapter._fetch_referenced_conversations(
            message, "https://discord.com/channels/111/222/333"
        )

        assert result == ()
        client.get_channel.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_reference_makes_no_fetch(self):
        adapter, client = _bare_adapter()
        result = await adapter._fetch_referenced_conversations(
            _incoming(111, 555), "just a normal message"
        )
        assert result == ()
        client.get_channel.assert_not_called()

    @pytest.mark.asyncio
    async def test_dm_with_no_guild_skips(self):
        adapter, client = _bare_adapter()
        result = await adapter._fetch_referenced_conversations(
            _incoming(None, 555), "<#222>"
        )
        assert result == ()
        client.get_channel.assert_not_called()

    @pytest.mark.asyncio
    async def test_skips_non_text_channel(self):
        # A reference that resolves to e.g. a voice/category channel — not
        # something we can read history from.
        adapter, client = _bare_adapter()
        client.get_channel.return_value = MagicMock()  # not a TextChannel/Thread
        result = await adapter._fetch_referenced_conversations(
            _incoming(111, 555), "https://discord.com/channels/111/222/333"
        )
        assert result == ()

    @pytest.mark.asyncio
    async def test_returns_nothing_when_history_errors(self):
        adapter, client = _bare_adapter()
        ref = _referenced_channel("Boom", 111, [])
        ref.history = MagicMock(side_effect=discord.HTTPException(MagicMock(), "boom"))
        client.get_channel.return_value = ref
        result = await adapter._fetch_referenced_conversations(
            _incoming(111, 555), "https://discord.com/channels/111/222/333"
        )
        assert result == ()

    @pytest.mark.asyncio
    async def test_skips_channel_with_no_readable_messages(self):
        adapter, client = _bare_adapter()
        ref = _referenced_channel("Empty", 111, [])
        client.get_channel.return_value = ref
        result = await adapter._fetch_referenced_conversations(
            _incoming(111, 555), "https://discord.com/channels/111/222/333"
        )
        assert result == ()


# ── Attachment extraction ──────────────────────────────────────────────


def _discord_attachment(
    filename: str, content_type: str | None, size: int, data: bytes = b"x"
) -> MagicMock:
    att = MagicMock()
    att.filename = filename
    att.content_type = content_type
    att.size = size
    att.read = AsyncMock(return_value=data)
    return att


class TestExtractAttachments:
    @pytest.mark.asyncio
    async def test_downloads_attachments_with_mime(self):
        adapter, _ = _bare_adapter()
        msg = MagicMock()
        msg.attachments = [_discord_attachment("a.png", "image/png", 10, b"png")]

        downloaded, skipped = await adapter._extract_attachments(msg)

        assert skipped == ()
        assert len(downloaded) == 1
        assert downloaded[0].filename == "a.png"
        assert downloaded[0].mime_type == "image/png"
        assert downloaded[0].content == b"png"

    @pytest.mark.asyncio
    async def test_skips_oversized_attachment(self):
        adapter, _ = _bare_adapter()
        big = adapter.max_attachment_bytes + 1
        msg = MagicMock()
        msg.attachments = [_discord_attachment("huge.bin", None, big)]

        downloaded, skipped = await adapter._extract_attachments(msg)

        assert downloaded == ()
        assert skipped == (("huge.bin", "too large"),)

    @pytest.mark.asyncio
    async def test_defaults_missing_mime_to_octet_stream(self):
        adapter, _ = _bare_adapter()
        msg = MagicMock()
        msg.attachments = [_discord_attachment("data", None, 5)]

        downloaded, _ = await adapter._extract_attachments(msg)

        assert downloaded[0].mime_type == "application/octet-stream"

    @pytest.mark.asyncio
    async def test_caps_attachment_count_and_reports_extras(self):
        adapter, _ = _bare_adapter()
        msg = MagicMock()
        msg.attachments = [
            _discord_attachment(f"f{i}.txt", "text/plain", 5)
            for i in range(MAX_INBOUND_ATTACHMENTS + 3)
        ]

        downloaded, skipped = await adapter._extract_attachments(msg)

        assert len(downloaded) == MAX_INBOUND_ATTACHMENTS
        assert downloaded[0].filename == "f0.txt"
        # The 3 over the cap are reported as skipped.
        assert len(skipped) == 3
        assert all(reason == "too many files attached" for _, reason in skipped)

    @pytest.mark.asyncio
    async def test_downloads_a_forwarded_file(self):
        # A forward used to reach the model as "[Attached file: name]" only.
        adapter, _ = _bare_adapter()
        msg = MagicMock()
        msg.attachments = []
        msg.message_snapshots = [
            MagicMock(attachments=[_discord_attachment("shot.png", "image/png", 3)])
        ]

        downloaded, skipped = await adapter._extract_attachments(msg)

        assert [a.filename for a in downloaded] == ["shot.png"]
        assert skipped == ()

    @pytest.mark.asyncio
    async def test_downloads_the_replied_to_files_after_the_users_own(self):
        adapter, _ = _bare_adapter()
        msg = MagicMock()
        msg.attachments = [_discord_attachment("mine.txt", "text/plain", 3)]
        msg.message_snapshots = []
        replied = MagicMock(spec=discord.Message)
        replied.attachments = [_discord_attachment("theirs.png", "image/png", 3)]

        downloaded, _ = await adapter._extract_attachments(msg, replied)

        assert [a.filename for a in downloaded] == ["mine.txt", "theirs.png"]

    @pytest.mark.asyncio
    async def test_the_count_cap_covers_replied_to_files_too(self):
        adapter, _ = _bare_adapter()
        msg = MagicMock()
        msg.attachments = [
            _discord_attachment(f"f{i}.txt", "text/plain", 5)
            for i in range(MAX_INBOUND_ATTACHMENTS)
        ]
        msg.message_snapshots = []
        replied = MagicMock(spec=discord.Message)
        replied.attachments = [_discord_attachment("theirs.png", "image/png", 3)]

        downloaded, skipped = await adapter._extract_attachments(msg, replied)

        assert len(downloaded) == MAX_INBOUND_ATTACHMENTS
        assert skipped == (("theirs.png", "too many files attached"),)

    @pytest.mark.asyncio
    async def test_skips_attachment_that_fails_to_download(self):
        adapter, _ = _bare_adapter()
        att = _discord_attachment("a.png", "image/png", 10)
        att.read = AsyncMock(side_effect=discord.HTTPException(MagicMock(), "boom"))
        msg = MagicMock()
        msg.attachments = [att]

        downloaded, skipped = await adapter._extract_attachments(msg)

        assert downloaded == ()
        assert skipped == (("a.png", "couldn't be downloaded"),)


# ── on_message: first turn in a fresh thread, and who a message is for ──


def _gateway_message(
    content: str,
    mentions: list[MagicMock],
    channel: MagicMock,
    *,
    role_mentions: list[MagicMock] | None = None,
    reference: MagicMock | None = None,
) -> MagicMock:
    msg = MagicMock()
    msg.id = 1551607550107984033
    msg.content = content
    msg.mentions = mentions
    msg.role_mentions = role_mentions or []
    msg.author = MagicMock(id=558340740971757568, bot=False, display_name="Ubbe")
    msg.guild = MagicMock(id=111)
    msg.channel = channel
    msg.reference = reference
    msg.message_snapshots = []
    msg.attachments = []
    return msg


def _fresh_thread(starter: MagicMock) -> MagicMock:
    thread = MagicMock(spec=discord.Thread)
    thread.id = 1551607201876021448
    thread.locked = False
    thread.starter_message = None
    thread.parent = MagicMock(spec=discord.TextChannel)
    thread.parent.fetch_message = AsyncMock(return_value=starter)
    thread.history.return_value = _AsyncHistory([])
    return thread


def _ubbes_post() -> MagicMock:
    starter = MagicMock(spec=discord.Message)
    starter.id = 1551607201876021448
    starter.content = (
        "Shouldn't `@agpt.co` accounts be free on Prod? We don't do email "
        "verification so I guess that's why ?"
    )
    starter.mentions = []
    starter.role_mentions = []
    starter.author = MagicMock(bot=False, id=558340740971757568, display_name="Ubbe")
    return starter


async def _deliver(adapter: DiscordAdapter, msg: MagicMock):
    callback = AsyncMock()
    adapter.on_message(callback)
    handlers = _register_events_with_mocked_decorator(adapter)
    await handlers["on_message"](msg)
    if not callback.await_count:
        return None
    return callback.await_args.args[0]


class TestFirstTurnInAFreshThread:
    """Recorded case (Discord, eng-general, 2026-09-21 14:54): Ubbe turned his
    post into a thread and 1.4 s later wrote "<@AutoGPT> any idea?
    <@AutoPwuts>". The model's whole input was "any idea? @AutoPwuts" — no
    starter post, no thread context — so it answered an unrelated question."""

    @pytest.mark.asyncio
    async def test_mention_in_a_thread_the_gateway_has_not_cached_yet(self):
        # discord.py hands on_message a PartialMessageable when the thread is
        # not in its cache yet. That used to be classed as a plain channel:
        # no thread history, no starter post.
        adapter, client = _bare_adapter(bot_id=1488576567486709811)
        thread = _fresh_thread(_ubbes_post())
        client.get_channel.return_value = None
        client.fetch_channel = AsyncMock(return_value=thread)
        partial = MagicMock(spec=discord.PartialMessageable)
        partial.id = thread.id
        msg = _gateway_message(
            "<@1488576567486709811> any idea? <@1546263007879761991>",
            [
                _mention(1488576567486709811, "AutoGPT"),
                _mention(1546263007879761991, "AutoPwuts"),
            ],
            partial,
        )

        ctx = await _deliver(adapter, msg)

        assert ctx is not None
        assert ctx.channel_type == "thread"
        assert ctx.channel_id == str(thread.id)
        assert [entry.text for entry in ctx.thread_history] == [_ubbes_post().content]
        client.fetch_channel.assert_awaited_once_with(thread.id)

    @pytest.mark.asyncio
    async def test_mention_in_a_cached_fresh_thread_carries_the_starter_post(self):
        adapter, _ = _bare_adapter(bot_id=1488576567486709811)
        thread = _fresh_thread(_ubbes_post())
        msg = _gateway_message(
            "<@1488576567486709811> any idea?",
            [_mention(1488576567486709811, "AutoGPT")],
            thread,
        )

        ctx = await _deliver(adapter, msg)

        assert ctx is not None
        assert ctx.channel_type == "thread"
        assert [entry.username for entry in ctx.thread_history] == ["Ubbe"]


class TestAddressedToOthers:
    @pytest.mark.asyncio
    async def test_thread_message_mentioning_only_another_bot(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _gateway_message(
            "<@2000> can you check this?",
            [_mention(2000, "AutoPwuts")],
            _fresh_thread(_ubbes_post()),
        )

        ctx = await _deliver(adapter, msg)

        assert ctx is not None
        assert ctx.bot_mentioned is False
        assert ctx.addressed_to_others is True

    @pytest.mark.asyncio
    async def test_thread_message_mentioning_only_a_role(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _gateway_message(
            "<@&3000> anyone around?",
            [],
            _fresh_thread(_ubbes_post()),
            role_mentions=[_role(3000, "Engineering")],
        )

        ctx = await _deliver(adapter, msg)

        assert ctx is not None
        assert ctx.addressed_to_others is True

    @pytest.mark.asyncio
    async def test_mentioning_us_and_another_bot_is_addressed_to_us(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _gateway_message(
            "<@1000> any idea? <@2000>",
            [_mention(1000, "AutoGPT"), _mention(2000, "AutoPwuts")],
            _fresh_thread(_ubbes_post()),
        )

        ctx = await _deliver(adapter, msg)

        assert ctx is not None
        assert ctx.bot_mentioned is True
        assert ctx.addressed_to_others is False

    @pytest.mark.asyncio
    async def test_reply_to_our_message_that_mentions_someone_is_for_us(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        ours = MagicMock(spec=discord.Message)
        ours.content = "Filed SECRT-2640."
        ours.mentions = []
        ours.role_mentions = []
        ours.message_snapshots = []
        ours.author = MagicMock(id=1000, display_name="AutoGPT")
        msg = _gateway_message(
            "thanks, loop in <@2000> too",
            [_mention(2000, "Bently")],
            _fresh_thread(_ubbes_post()),
            reference=MagicMock(resolved=ours),
        )

        ctx = await _deliver(adapter, msg)

        assert ctx is not None
        assert ctx.addressed_to_others is False

    @pytest.mark.asyncio
    async def test_plain_follow_up_is_not_addressed_to_others(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        msg = _gateway_message(
            "and correlate them to sentry bugs",
            [],
            _fresh_thread(_ubbes_post()),
        )

        ctx = await _deliver(adapter, msg)

        assert ctx is not None
        assert ctx.addressed_to_others is False

    @pytest.mark.asyncio
    async def test_dm_mentioning_someone_else_is_still_for_us(self):
        # A 1:1 DM is always addressed to us, like a Slack DM: naming a
        # teammate or a role in it must not drop the message.
        adapter, _ = _bare_adapter(bot_id=1000)
        dm = MagicMock(spec=discord.DMChannel)
        dm.id = 1551607550107984000
        msg = _gateway_message(
            "ask <@2000> and <@&3000> about the outage",
            [_mention(2000, "Bently")],
            dm,
            role_mentions=[_role(3000, "Engineering")],
        )
        msg.guild = None

        ctx = await _deliver(adapter, msg)

        assert ctx is not None
        assert ctx.channel_type == "dm"
        assert ctx.bot_mentioned is True
        assert ctx.addressed_to_others is False

    def test_mentioning_our_managed_role_counts_as_mentioning_us(self):
        # Discord's autocomplete offers the bot's own integration role next to
        # the bot; picking it must still reach the bot.
        adapter, _ = _bare_adapter(bot_id=1000)
        ours = _role(4000, "AutoGPT")
        ours.tags = MagicMock(bot_id=1000)
        msg = _message("<@&4000> any idea?", [])
        msg.guild = MagicMock()
        msg.role_mentions = [ours]

        assert adapter._is_mentioned(msg) is True

    def test_our_managed_role_is_stripped_and_other_roles_kept(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        ours = _role(4000, "AutoGPT")
        ours.tags = MagicMock(bot_id=1000)
        msg = _message("<@&4000> ask <@&3000> about it", [])
        msg.role_mentions = [ours, _role(3000, "Engineering")]

        assert adapter._strip_mentions(msg) == "ask @Engineering about it"

    @pytest.mark.asyncio
    async def test_options_after_our_managed_role_are_read(self):
        adapter, _ = _bare_adapter(bot_id=1000)
        ours = _role(4000, "AutoGPT")
        ours.tags = MagicMock(bot_id=1000)
        msg = _gateway_message(
            "<@&4000> expert=Bolt mode=smart fix it",
            [],
            _fresh_thread(_ubbes_post()),
            role_mentions=[ours],
        )

        ctx = await _deliver(adapter, msg)

        assert ctx is not None
        assert ctx.options == TurnOptions(expert_name="Bolt", model="advanced")
        assert ctx.text.endswith("fix it")
        assert "AutoGPT" not in ctx.text
