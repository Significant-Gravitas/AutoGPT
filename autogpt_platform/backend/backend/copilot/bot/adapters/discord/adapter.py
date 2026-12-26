"""Discord adapter — connects to the Discord Gateway and forwards messages.

Platform-specific machinery only: Gateway connection, message event handling,
thread creation, typing, button rendering. All platform-agnostic logic lives
in the core handler. Slash commands live in commands.py.
"""

import asyncio
import io
import logging
import re
from typing import Optional

import discord
from discord import app_commands

from backend.copilot.bot import threads
from backend.copilot.bot.adapters.shared import (
    InboundFile,
    budget_history,
    collect_attachments,
    should_ignore,
)
from backend.copilot.bot.bot_backend import BotBackend
from backend.copilot.bot.choices import QUESTION_KIND, ButtonKind
from backend.copilot.bot.config import MAX_INBOUND_ATTACHMENTS
from backend.copilot.bot.options import TurnOptions, parse_turn_options
from backend.copilot.bot.text import iter_chunks, resolve_mentions

from ..base import (
    ChannelInfo,
    ChannelType,
    EditOutcome,
    FileAttachment,
    InboundAttachment,
    MessageCallback,
    MessageContext,
    MessageHistoryEntry,
    PostedRef,
    ReferencedConversation,
    SocketAdapter,
)
from . import ask_command, choice_ui, commands, config, intro
from .location import location_of
from .references import (
    ReferenceTarget,
    extract_referenced_targets,
    replace_referenced_links,
)

logger = logging.getLogger(__name__)

# When the bot is @-ed into an existing thread it pulls the prior messages in as
# context. Read the whole thread (up to this hard cap, ~10 Discord API pages)
# rather than just the last handful — skipping older messages makes the bot act
# on a partial conversation. THREAD_HISTORY_CHAR_BUDGET then keeps the assembled
# context within the copilot request size limit, preferring the most recent
# messages when a thread is very long.
THREAD_HISTORY_LIMIT = 1000
THREAD_HISTORY_CHAR_BUDGET = 24000

# An @mention in a channel threads off that one message, so without the
# messages just before it the bot can't tell what "that" refers to. Channels
# run long and mix topics, so only the recent stretch is read.
CHANNEL_HISTORY_LIMIT = 30
CHANNEL_HISTORY_CHAR_BUDGET = 8000

# When a message links or @-mentions other threads/channels, the bot fetches
# their recent content up-front (same guild only) so the model can read it
# instead of trying to web-fetch a JS-rendered Discord page. Bounded so a
# link-heavy message can't fan out into many large reads.
MAX_REFERENCED_CONVERSATIONS = 3
REFERENCED_HISTORY_LIMIT = 200
REFERENCED_CHAR_BUDGET = 8000

# When a link names a specific message, fetch that message plus a little of the
# conversation leading up to it (rather than the channel's latest activity).
REFERENCED_MESSAGE_CONTEXT = 15

# Discord IDs are numeric snowflakes — used to tell a raw channel ID from a
# channel name in the proactive-post resolver (see ``looks_like_channel_id``).
_SNOWFLAKE = re.compile(r"^\d{15,21}$")

# Marks a role in the shared ``(name, id)`` mention allowlist; users carry a
# bare snowflake. Kept on the id so the platform-neutral resolver needs no
# knowledge of Discord's two mention markups.
ROLE_ID_PREFIX = "role:"

# Send-time member lookup: at most this many distinct @names are queried per
# message, each returning up to this many prefix matches.
MENTION_QUERY_CAP = 8
MENTION_QUERY_LIMIT = 20
# Who owns a name when several things share it, best first. See
# ``DiscordAdapter._mentionables_for``.
_RANK_CONVERSATION = 0
_RANK_MEMBER = 1
_RANK_ROLE = 2
_RANK_PREFIX = 3
# A raw Discord mention token: user ``<@id>`` / ``<@!id>`` or role ``<@&id>``.
_RAW_MENTION = re.compile(r"<@([!&]?)(\d{15,21})>")
# First word after an @ that is not inside an email, URL or existing token.
_MENTION_CANDIDATE = re.compile(r"(?<![\w@<])@([A-Za-z0-9_][\w'\-]{0,31})")


class DiscordAdapter(SocketAdapter):
    def __init__(self, api: BotBackend):
        intents = discord.Intents.default()
        intents.message_content = True
        # Otto output is untrusted w.r.t. mentions — suppress @everyone,
        # role, and user pings the LLM might produce. Client-level default
        # applies to every send() + reply() below.
        self._client = discord.Client(
            intents=intents,
            allowed_mentions=discord.AllowedMentions.none(),
        )
        self._tree = app_commands.CommandTree(self._client)
        self._api = api
        self._on_message_callback: Optional[MessageCallback] = None
        self._commands_synced = False

        self._register_events()
        commands.register(self._tree, self._api)
        ask_command.register(self._tree, self._api, self._dispatch_command)

    @property
    def platform_name(self) -> str:
        return "discord"

    @property
    def max_message_length(self) -> int:
        return config.MAX_MESSAGE_LENGTH

    @property
    def chunk_flush_at(self) -> int:
        return config.CHUNK_FLUSH_AT

    @property
    def max_attachment_bytes(self) -> int:
        return config.MAX_ATTACHMENT_BYTES

    @property
    def max_thread_name_length(self) -> int:
        return config.MAX_THREAD_NAME_LENGTH

    @property
    def typing_refresh_interval(self) -> float:
        return config.TYPING_REFRESH_SECONDS

    def looks_like_channel_id(self, ref: str) -> bool:
        return bool(_SNOWFLAKE.match(ref))

    def on_message(self, callback: MessageCallback) -> None:
        self._on_message_callback = callback
        # Choice buttons are stateless and outlive this process, so their
        # click handler is registered once here rather than per sent message.
        choice_ui.register_choice_handler(self._client, self, callback, self._api)

    async def start(self) -> None:
        await self._client.start(config.get_bot_token())

    async def stop(self) -> None:
        if not self._client.is_closed():
            await self._client.close()

    async def _resolve_channel(self, channel_id: str):
        """Return the channel for ``channel_id``, falling back to a REST fetch.

        ``Client.get_channel`` only reads the in-memory cache, so it misses
        threads the bot hasn't seen since its last restart. Fall back to
        ``fetch_channel`` (REST) so long-lived threads keep working.

        ``channel_id`` reaches here as a caller-supplied string (a model-chosen
        edit target, a raw proactive-post ID) that was never guaranteed to look
        like a snowflake, so the ``int()`` conversion is inside the guarded
        block rather than raising ``ValueError`` straight out to the RPC layer.
        """
        try:
            numeric_id = int(channel_id)
        except ValueError:
            logger.warning("Channel id %r is not a valid snowflake", channel_id)
            return None
        channel = self._client.get_channel(numeric_id)
        if channel is not None:
            return channel
        try:
            return await self._client.fetch_channel(numeric_id)
        except (discord.NotFound, discord.Forbidden, discord.HTTPException):
            logger.warning("Channel %s not found or inaccessible", channel_id)
            return None

    async def send_message(
        self,
        channel_id: str,
        text: str,
        mentionable_users: tuple[tuple[str, str], ...] = (),
    ) -> None:
        channel = await self._resolve_channel(channel_id)
        if channel and isinstance(channel, discord.abc.Messageable):
            rendered, allowed = _resolve_mentions(
                text, await self._mentionables_for(channel, text, mentionable_users)
            )
            # tts=False is the default but we pin it explicitly — Otto
            # output is untrusted and should never blast through voice.
            await channel.send(
                rendered,
                tts=False,
                allowed_mentions=allowed,
                suppress_embeds=True,
            )

    async def send_link(
        self, channel_id: str, text: str, link_label: str, link_url: str
    ) -> None:
        channel = await self._resolve_channel(channel_id)
        if channel is None or not isinstance(channel, discord.abc.Messageable):
            return
        view = discord.ui.View()
        view.add_item(
            discord.ui.Button(
                style=discord.ButtonStyle.link,
                label=link_label[:80],  # Discord button label max
                url=link_url,
            )
        )
        await channel.send(text, view=view, tts=False, suppress_embeds=True)

    @property
    def supports_choice_buttons(self) -> bool:
        return True

    async def send_choice_buttons(
        self,
        channel_id: str,
        text: str,
        options: list[str],
        token: str,
        mentionable_users: tuple[tuple[str, str], ...] = (),
        kind: ButtonKind = QUESTION_KIND,
    ) -> bool:
        channel = await self._resolve_channel(channel_id)
        if channel is None or not isinstance(channel, discord.abc.Messageable):
            return False
        if self._on_message_callback is None:
            return False
        view = choice_ui.build_choice_view(token, options, kind)
        await channel.send(text, view=view, tts=False, suppress_embeds=True)
        return True

    async def send_file(self, channel_id: str, text: str, file: FileAttachment) -> None:
        channel = await self._resolve_channel(channel_id)
        if channel is None or not isinstance(channel, discord.abc.Messageable):
            return
        # spoiler=False — Otto output is untrusted but spoilering every
        # generated file would be noisy; the workspace fetcher already
        # validated user ownership before we got bytes.
        attachment = discord.File(
            io.BytesIO(file.content),
            filename=file.filename or "file",
            spoiler=False,
        )
        await channel.send(
            text or None, file=attachment, tts=False, suppress_embeds=True
        )

    async def send_reply(
        self,
        channel_id: str,
        text: str,
        reply_to_message_id: str,
        mentionable_users: tuple[tuple[str, str], ...] = (),
    ) -> None:
        channel = await self._resolve_channel(channel_id)
        if not channel or not isinstance(channel, discord.abc.Messageable):
            return
        rendered, allowed = _resolve_mentions(
            text, await self._mentionables_for(channel, text, mentionable_users)
        )
        try:
            msg = await channel.fetch_message(int(reply_to_message_id))
        except discord.HTTPException:  # any fetch failure: NotFound, Forbidden, 5xx
            # fetch_message needs Read Message History, which gateway delivery
            # doesn't — a plain send needs neither, so don't lose the reply.
            # Only fetch failures fall back: a failed reply() must not retry as
            # a plain send, which could double-post if Discord accepted it.
            await channel.send(
                rendered,
                tts=False,
                allowed_mentions=allowed,
                suppress_embeds=True,
            )
            return
        await msg.reply(
            rendered,
            tts=False,
            allowed_mentions=allowed,
            suppress_embeds=True,
        )

    async def send_ephemeral(self, channel_id: str, user_id: str, text: str) -> None:
        # Ephemeral messages are only possible via interaction responses.
        # Fall back to a normal message for non-interaction contexts.
        await self.send_message(channel_id, text)

    async def start_typing(self, channel_id: str) -> None:
        channel = await self._resolve_channel(channel_id)
        if channel and isinstance(channel, discord.abc.Messageable):
            await channel.typing()

    async def stop_typing(self, channel_id: str) -> None:
        pass  # Discord typing auto-expires after ~10s

    async def create_thread(
        self, channel_id: str, message_id: str, name: str
    ) -> Optional[str]:
        channel = await self._resolve_channel(channel_id)
        if channel is None or not isinstance(channel, discord.TextChannel):
            logger.warning("Cannot create thread in non-text channel %s", channel_id)
            return None
        try:
            msg = await channel.fetch_message(int(message_id))
            thread = await msg.create_thread(name=name[:100])
            return str(thread.id)
        except discord.HTTPException:
            logger.exception("Failed to create thread in channel %s", channel_id)
            return None

    async def rename_thread(self, thread_id: str, name: str) -> bool:
        channel = await self._resolve_channel(thread_id)
        if channel is None or not isinstance(channel, discord.Thread):
            logger.warning("Cannot rename non-thread channel %s", thread_id)
            return False
        try:
            await channel.edit(name=name[:100])
            return True
        except discord.HTTPException:
            logger.exception("Failed to rename thread %s", thread_id)
            return False

    # -- Proactive output --

    async def list_text_channels(
        self, server_ids: tuple[str, ...]
    ) -> list[ChannelInfo]:
        wanted = set(server_ids)
        channels: list[ChannelInfo] = []
        for guild in self._client.guilds:
            if str(guild.id) not in wanted:
                continue
            me = guild.me
            for channel in guild.text_channels:
                # Only surface channels the bot can actually post in, so the
                # picker upstream never offers a target that would 403 on send.
                # If the bot member isn't cached (`me is None`) we can't check,
                # so we surface the channel and let the eventual send fail
                # loudly rather than hide everything.
                if me is not None and not channel.permissions_for(me).send_messages:
                    continue
                channels.append(
                    ChannelInfo(
                        id=str(channel.id),
                        name=channel.name,
                        server_id=str(guild.id),
                        server_name=guild.name,
                    )
                )
        return channels

    async def get_channel_server_id(self, channel_id: str) -> Optional[str]:
        channel = await self._resolve_channel(channel_id)
        # Guild channels and threads carry `.guild`; DM/group channels don't,
        # so they resolve to None (never authorized for a server post).
        if isinstance(channel, (discord.abc.GuildChannel, discord.Thread)):
            return str(channel.guild.id)
        return None

    async def open_dm_channel(self, platform_user_id: str) -> Optional[str]:
        try:
            user = self._client.get_user(
                int(platform_user_id)
            ) or await self._client.fetch_user(int(platform_user_id))
            dm = user.dm_channel or await user.create_dm()
        except (ValueError, discord.NotFound, discord.HTTPException):
            logger.warning(f"Cannot open DM with user {platform_user_id}")
            return None
        return str(dm.id)

    async def post_channel_message(
        self, channel_id: str, text: str
    ) -> Optional[PostedRef]:
        channel = await self._resolve_channel(channel_id)
        if channel is None or not isinstance(channel, discord.abc.Messageable):
            logger.warning("Cannot post to non-messageable channel %s", channel_id)
            return None
        try:
            first, sent = await self._send_chunked(channel, text)
        except discord.HTTPException:
            logger.exception("Failed to post message to channel %s", channel_id)
            return None
        if first is None:
            return None
        return PostedRef(id=str(first.id), url=first.jump_url, chunk_count=sent)

    async def create_channel_thread(
        self, channel_id: str, name: str, text: str
    ) -> Optional[PostedRef]:
        channel = await self._resolve_channel(channel_id)
        if channel is None or not isinstance(channel, discord.TextChannel):
            logger.warning("Cannot create thread in non-text channel %s", channel_id)
            return None
        try:
            thread = await channel.create_thread(
                name=name[:100],
                type=discord.ChannelType.public_thread,
            )
        except discord.HTTPException:
            logger.exception("Failed to create thread in channel %s", channel_id)
            return None
        # The thread now exists on Discord. Surface its ref even if posting the
        # body fails, so the caller reports partial success and doesn't retry
        # into a duplicate thread.
        first: Optional[discord.Message] = None
        sent = 0
        try:
            first, sent = await self._send_chunked(thread, text)
        except discord.HTTPException:
            logger.exception(
                "Thread %s created but posting its content failed", thread.id
            )
        if first is None:
            # A thread with no body: there is no message to edit, but the
            # thread id still has to reach the caller.
            return PostedRef(
                id=str(thread.id),
                url=thread.jump_url,
                channel_id=str(thread.id),
                editable=False,
            )
        # `id` is the body message so it can be edited; `channel_id` is the
        # thread, both because that is where the message lives and because
        # follow-up posts belong in the thread rather than its parent.
        return PostedRef(
            id=str(first.id),
            url=first.jump_url,
            channel_id=str(thread.id),
            chunk_count=sent,
        )

    async def edit_channel_message(
        self, channel_id: str, ref_id: str, text: str
    ) -> EditOutcome:
        channel = await self._resolve_channel(channel_id)
        if channel is None or not isinstance(channel, discord.abc.Messageable):
            return EditOutcome.NOT_FOUND
        try:
            message = await channel.fetch_message(int(ref_id))
        except ValueError:
            return EditOutcome.NOT_FOUND
        except discord.NotFound:
            return EditOutcome.NOT_FOUND
        except discord.HTTPException:
            logger.exception("Failed to fetch message %s for edit", ref_id)
            return EditOutcome.FAILED
        rendered, allowed = _resolve_mentions(
            text, await self._mentionables_for(channel, text, ())
        )
        try:
            await message.edit(content=rendered, allowed_mentions=allowed)
        except discord.HTTPException:
            # Covers both a rejected edit (message too old/foreign author) and
            # a body over Discord's cap — either way the edit did not land.
            logger.exception("Failed to edit message %s", ref_id)
            return EditOutcome.FAILED
        return EditOutcome.OK

    async def _send_chunked(
        self, channel: discord.abc.Messageable, text: str
    ) -> tuple[Optional[discord.Message], int]:
        """Send ``text`` to ``channel``, splitting at natural boundaries to stay
        under Discord's per-message cap. Returns the first message sent (the one
        callers permalink to) and how many chunks actually landed, or
        ``(None, 0)`` if there was nothing to send.

        Raises only if the *first* chunk fails — once anything is delivered, a
        later-chunk failure stops the send and keeps the partial result rather
        than discarding what already posted (a retry would duplicate it).
        """
        rendered, allowed = _resolve_mentions(
            text, await self._mentionables_for(channel, text, ())
        )
        first: Optional[discord.Message] = None
        sent = 0
        for chunk in iter_chunks(rendered, config.CHUNK_FLUSH_AT):
            try:
                msg = await channel.send(
                    chunk,
                    tts=False,
                    allowed_mentions=allowed,
                    suppress_embeds=True,
                )
            except discord.HTTPException:
                if first is None:
                    raise
                logger.exception("Dropping trailing chunk after partial send")
                break
            sent += 1
            if first is None:
                first = msg
        return first, sent

    # -- Internal --

    def _register_events(self) -> None:
        @self._client.event
        async def on_ready() -> None:
            logger.info(f"Discord bot connected as {self._client.user}")
            # Refresh display names for every guild we're currently in — keeps
            # the Bots settings page in sync with renames and backfills any
            # rows that pre-date name capture. Cheap: in-memory cache only,
            # no Discord API calls.
            await self._refresh_known_server_names()
            # Reconcile presence analytics: record every server we're currently
            # in and mark any we've left while disconnected. Drives the admin
            # server-count / sharding-prediction charts.
            self._api.sync_guilds(
                "discord",
                [(str(guild.id), guild.name) for guild in self._client.guilds],
            )
            # Sync slash commands once per process — on_ready fires on every
            # gateway reconnect, but the command tree only needs uploading once.
            if self._commands_synced:
                return
            try:
                synced = await self._tree.sync()
                self._commands_synced = True
                logger.info(f"Synced {len(synced)} slash commands")
            except Exception:
                logger.exception("Failed to sync slash commands")

        @self._client.event
        async def on_guild_join(guild: discord.Guild) -> None:
            await self._refresh_server_name(guild)
            self._api.track_guild_joined("discord", str(guild.id), guild.name)
            channel = intro.pick_intro_channel(guild)
            if channel is None:
                logger.info(
                    "No sendable channel in guild %s for intro message", guild.id
                )
                return
            try:
                await channel.send(
                    intro.intro_message(),
                    tts=False,
                    allowed_mentions=discord.AllowedMentions.none(),
                    suppress_embeds=True,
                )
            except discord.HTTPException:
                logger.exception("Failed to post intro message in guild %s", guild.id)

        @self._client.event
        async def on_guild_update(before: discord.Guild, after: discord.Guild) -> None:
            if before.name != after.name:
                await self._refresh_server_name(after)

        @self._client.event
        async def on_guild_remove(guild: discord.Guild) -> None:
            # Bot was kicked or the server was deleted — mark presence as left
            # so the live server count and sharding prediction stay accurate.
            self._api.track_guild_left("discord", str(guild.id))

        @self._client.event
        async def on_thread_remove(thread: discord.Thread) -> None:
            # Fires when a thread is removed from the client's cache — the
            # typical path is the bot being kicked or the thread being made
            # private without us in it. Drop the auto-reply subscription so a
            # subsequent re-add by @mention starts in the @-only mode again.
            # Unlike on_thread_member_remove, this event only requires the
            # default Intents.guilds and not the privileged members intent.
            try:
                await threads.unsubscribe("discord", str(thread.id))
            except Exception:
                logger.exception(
                    f"Failed to unsubscribe thread {thread.id} after removal"
                )

        @self._client.event
        async def on_message(message: discord.Message) -> None:
            if self._should_ignore_message(message):
                return
            if self._on_message_callback is None:
                return

            # A thread opened a moment ago may not be in discord.py's cache
            # yet, and then the message arrives on a bare PartialMessageable:
            # it would be taken for a plain channel and lose the thread's
            # context. Resolve the real channel before classifying it.
            channel = await self._message_channel(message)

            # A locked thread rejects bot sends — processing the message would
            # just burn a turn and error on every reply. Skip until it's
            # unlocked. (`locked` is set on archive-locked threads too.)
            if isinstance(channel, discord.Thread) and channel.locked:
                return

            channel_type = self._channel_type(message, channel)
            bot_mentioned = self._is_mentioned(message)
            replied_to_bot = await self._replied_to_bot(message)

            # Channels require an @mention or a reply to the bot; DMs and
            # threads always forward (handler checks thread subscription).
            if channel_type == "channel" and not bot_mentioned and not replied_to_bot:
                return

            thread_history = ()
            if isinstance(channel, discord.Thread) and (
                bot_mentioned or replied_to_bot
            ):
                thread_history = await self._thread_history(message, channel)
            elif channel_type == "channel":
                thread_history = await self._channel_history(
                    message, self._requester_of(message)
                )

            # Options lead the user's own text; read them before the reply
            # context is put in front of it.
            options, own_text = parse_turn_options(self._strip_mentions(message))
            # Scan ONLY the user's own typed message for references. Links inside
            # a forwarded or replied-to message are quoted context, not the
            # user's request, so they must not be auto-fetched or rewritten.
            referenced = await self._fetch_referenced_conversations(message, own_text)
            if referenced:
                # Swap the raw channel links/mentions for readable "#name"
                # tokens — the fetched content is supplied under those names, so
                # this stops the model from treating the paste as a URL it must
                # open (and then claiming it can't access Discord).
                own_text = replace_referenced_links(
                    own_text, {c.channel_id: c.title for c in referenced}
                )
            # Fold in forwarded content and the replied-to message as quoted
            # context — both verbatim, with their links left untouched.
            message_text = self._compose_message_text(message, own_text)
            replied = await self._resolve_reply(message)
            message_text = self._with_reply_context(replied, message_text)
            attachments, skipped = await self._extract_attachments(message, replied)
            location = location_of(message.guild, channel)
            ctx = MessageContext(
                platform="discord",
                channel_type=channel_type,
                server_id=str(message.guild.id) if message.guild else None,
                channel_id=str(channel.id),
                message_id=str(message.id),
                user_id=str(message.author.id),
                username=message.author.display_name,
                text=message_text,
                bot_mentioned=bot_mentioned,
                addressed_to_others=(
                    not bot_mentioned
                    and not replied_to_bot
                    and self._mentions_others(message)
                ),
                server_name=location.server_name,
                channel_name=location.channel_name,
                public_channel_id=location.public_channel_id,
                thread_name=location.thread_name,
                public_thread_id=location.public_thread_id,
                post_channel_id=location.post_channel_id,
                replied_to_bot=replied_to_bot,
                thread_history=thread_history,
                mentionable_users=self._collect_mentionable_users(message),
                referenced_conversations=referenced,
                attachments=attachments,
                skipped_attachments=skipped,
                options=options,
            )
            await self._on_message_callback(ctx, self)

    async def _message_channel(self, message: discord.Message):
        """The channel ``message`` was posted in, resolved past the cache.

        Only a guild message on a ``PartialMessageable`` needs the lookup (a
        REST fetch when the cache still misses); everything else already
        carries its real channel.
        """
        channel = message.channel
        if message.guild is None or not isinstance(channel, discord.PartialMessageable):
            return channel
        return await self._resolve_channel(str(channel.id)) or channel

    async def _dispatch_command(
        self,
        interaction: discord.Interaction,
        starter: discord.Message,
        prompt: str,
        options: TurnOptions,
    ) -> None:
        """Run a ``/autogpt`` turn as if ``starter`` were the user's message:
        a channel threads off it, a DM or thread answers in place."""
        if self._on_message_callback is None:
            return
        user = interaction.user
        location = location_of(interaction.guild, starter.channel)
        channel_type = _interaction_channel_type(interaction)
        # The starter is the bot's own post, so history before it is what the
        # thread said before the command, as an @mention would see it.
        thread_history = ()
        if channel_type == "thread":
            thread_history = await self._thread_history(starter)
        elif channel_type == "channel":
            # The starter is the bot's post, so read as the member who ran
            # the command, not as its author.
            thread_history = await self._channel_history(
                starter, user if isinstance(user, discord.Member) else None
            )
        ctx = MessageContext(
            platform="discord",
            channel_type=channel_type,
            server_id=str(interaction.guild.id) if interaction.guild else None,
            channel_id=str(starter.channel.id),
            message_id=str(starter.id),
            user_id=str(user.id),
            username=user.display_name,
            text=prompt,
            # Invoking the command is an explicit call, like an @mention.
            bot_mentioned=True,
            server_name=location.server_name,
            channel_name=location.channel_name,
            public_channel_id=location.public_channel_id,
            thread_name=location.thread_name,
            public_thread_id=location.public_thread_id,
            post_channel_id=location.post_channel_id,
            thread_history=thread_history,
            mentionable_users=((user.display_name, str(user.id)),),
            options=options,
        )
        await self._on_message_callback(ctx, self)

    async def _extract_attachments(
        self, message: discord.Message, replied: discord.Message | None = None
    ) -> tuple[tuple[InboundAttachment, ...], tuple[tuple[str, str], ...]]:
        """Download the files the message is about so the handler can upload
        them: the user's own first, then any a forward carries, then the
        replied-to message's. Without the last two, an image the user points at
        by forwarding or replying reached the model as its filename only.

        Returns ``(downloaded, skipped)`` where ``skipped`` is ``(filename,
        reason)`` for files we couldn't ingest (over the per-file cap, beyond
        the per-message count, or a failed download) so the handler can tell
        the user and the model rather than silently dropping them.
        """
        snapshots = getattr(message, "message_snapshots", [])
        sources = [
            message.attachments,
            *(snapshot.attachments for snapshot in snapshots),
            replied.attachments if replied is not None else [],
        ]
        files = [
            InboundFile(
                filename=a.filename,
                size=a.size,
                mime_type=a.content_type,
                fetch=a.read,
            )
            for attachments in sources
            for a in attachments
        ]
        return await collect_attachments(
            files,
            max_count=MAX_INBOUND_ATTACHMENTS,
            max_bytes=self.max_attachment_bytes,
        )

    async def _refresh_known_server_names(self) -> None:
        """Push current display names for every guild the bot is in."""
        for guild in self._client.guilds:
            await self._refresh_server_name(guild)

    async def _refresh_server_name(self, guild: discord.Guild) -> None:
        if not guild.name:
            return
        try:
            await self._api.refresh_server_name(
                platform="discord",
                platform_server_id=str(guild.id),
                server_name=guild.name,
            )
        except Exception:
            logger.exception("Failed to refresh display name for guild %s", guild.id)

    def _should_ignore_message(self, message: discord.Message) -> bool:
        me = self._client.user
        return should_ignore(
            is_self=me is not None and message.author.id == me.id,
            author_is_bot=message.author.bot,
            bot_mentioned=self._is_mentioned(message),
        )

    def _is_mentioned(self, message: discord.Message) -> bool:
        if message.guild is None:
            return True  # DMs always count
        bot_user = self._client.user
        if bot_user is None:
            return False
        if any(user.id == bot_user.id for user in message.mentions):
            return True
        # The bot's own integration role sits next to it in Discord's
        # autocomplete, and picking it is meant for the bot all the same.
        return any(self._is_own_role(role) for role in message.role_mentions)

    def _is_own_role(self, role: discord.Role) -> bool:
        bot_user = self._client.user
        return (
            bot_user is not None
            and role.tags is not None
            and role.tags.bot_id == bot_user.id
        )

    def _mentions_others(self, message: discord.Message) -> bool:
        """Whether ``message`` @-mentions a user, bot or role other than us.

        ``@everyone``/``@here`` are not counted: they address the room, the
        bot included.
        """
        bot_user = self._client.user
        bot_id = bot_user.id if bot_user else None
        if any(user.id != bot_id for user in message.mentions):
            return True
        return any(not self._is_own_role(role) for role in message.role_mentions)

    async def _replied_to_bot(self, message: discord.Message) -> bool:
        """The message is a reply to one of the bot's own messages, fetching
        the replied-to message when Discord didn't include it."""
        bot_user = self._client.user
        if bot_user is None:
            return False
        replied = await self._resolve_reply(message)
        return replied is not None and replied.author.id == bot_user.id

    @staticmethod
    def _channel_type(message: discord.Message, channel=None) -> ChannelType:
        if message.guild is None:
            return "dm"
        if isinstance(channel or message.channel, discord.Thread):
            return "thread"
        return "channel"

    def _message_text(self, message: discord.Message) -> str:
        """The full message body the LLM should see.

        A Discord *forward* carries the forwarded message in
        ``message.message_snapshots`` — separate from ``content``, which only
        holds the comment the user typed alongside the forward. Webhooks and
        Discord applications likewise put their useful payload in ``embeds``
        rather than ``content``. Reading ``content`` alone drops either form,
        so stitch both back into the context.
        """
        return self._compose_message_text(message, self._strip_mentions(message))

    def _compose_message_text(self, message: discord.Message, own: str) -> str:
        """Add forwarded and embedded message content to a user's own text.

        ``own`` remains separate until callers have parsed options and scanned
        only the user's typed text for Discord references. Embed and forward
        content are quoted context, not instructions to fetch more channels.
        """
        text = self._compose_with_forward(message, own)
        embedded = self._embedded_text(message)
        if not embedded:
            return text
        return f"{text}\n\n{embedded}" if text else embedded

    def _compose_with_forward(self, message: discord.Message, own: str) -> str:
        """Fold any forwarded snapshot content onto the user's own text.

        Kept separate from reference scanning so forwarded content (quoted, not
        the user's request) is never mined for channel links to auto-fetch.
        """
        forwarded = self._forwarded_text(message)
        if not forwarded:
            return own
        if own:
            return f"{own}\n\n[Forwarded message]\n{forwarded}"
        return f"[Forwarded message]\n{forwarded}"

    def _with_reply_context(
        self, replied: Optional[discord.Message], message_text: str
    ) -> str:
        """Prepend the replied-to message so the bot sees what's being answered.

        A Discord reply (``message.reference``) only carries the short reply
        text; the message it replies to holds the actual intent. It's always in
        the same channel the user is already posting in, so surfacing it leaks
        nothing they can't already see.
        """
        if replied is None:
            return message_text
        quoted = _with_attachment_names(self._message_text(replied), replied)
        if not quoted:
            return message_text
        prefix = f"[Replying to {replied.author.display_name}]\n{quoted}"
        return f"{prefix}\n\n{message_text}" if message_text else prefix

    async def _resolve_reply(
        self, message: discord.Message
    ) -> Optional[discord.Message]:
        ref = message.reference
        if ref is None:
            return None
        # Forwards also use ``reference`` but carry their body in snapshots,
        # which ``_message_text`` already stitches in — don't re-resolve those.
        if getattr(message, "message_snapshots", None):
            return None
        if isinstance(ref.resolved, discord.Message):
            return ref.resolved
        # A deleted target can only 404, and every such reply runs this check.
        if isinstance(ref.resolved, discord.DeletedReferencedMessage):
            return None
        if ref.message_id is None or not isinstance(
            message.channel, discord.abc.Messageable
        ):
            return None
        try:
            fetched = await message.channel.fetch_message(ref.message_id)
        except (discord.NotFound, discord.Forbidden, discord.HTTPException):
            return None
        # Keep it so the reply context doesn't fetch the same message again.
        ref.resolved = fetched
        return fetched

    @staticmethod
    def _forwarded_text(message: discord.Message) -> str:
        """Flatten any forwarded message snapshots into labelled text."""
        # ``message_snapshots`` is a real runtime attribute (in ``Message``'s
        # slots) but isn't in discord.py 2.6's type stubs yet; read it through
        # getattr so the type checker is happy and older builds without message
        # forwarding degrade to "no snapshots".
        snapshots = getattr(message, "message_snapshots", [])
        parts: list[str] = []
        for snapshot in snapshots:
            content = (snapshot.content or "").strip()
            if content:
                parts.append(content)
            # Name forwarded attachments so the LLM knows which files came with
            # the forward; ``_extract_attachments`` uploads the files themselves.
            for attachment in snapshot.attachments:
                parts.append(f"[Attached file: {attachment.filename}]")
        return "\n\n".join(parts).strip()

    @staticmethod
    def _embedded_text(message: discord.Message) -> str:
        """Render Discord embed payloads as compact, readable context.

        Monitoring alerts often arrive through a webhook or application with an
        empty message body and all diagnostic detail in one or more embeds. The
        standard Discord message object exposes those embeds regardless of the
        sender, so normalize their textual fields for ordinary messages,
        thread starters, replies, and history alike.
        """
        rendered: list[str] = []
        embeds = getattr(message, "embeds", ()) or ()
        for index, embed in enumerate(embeds, start=1):
            parts: list[str] = []

            def add(label: str, value: object) -> None:
                text = str(value or "").strip()
                if text:
                    parts.append(f"{label}: {text}" if label else text)

            add("", getattr(embed, "title", None))
            add("", getattr(embed, "description", None))
            author = getattr(embed, "author", None)
            add("Author", getattr(author, "name", None))
            for field in getattr(embed, "fields", ()) or ():
                name = str(getattr(field, "name", "") or "").strip()
                value = str(getattr(field, "value", "") or "").strip()
                if name and value:
                    parts.append(f"{name}: {value}")
                elif name or value:
                    parts.append(name or value)
            footer = getattr(embed, "footer", None)
            add("Footer", getattr(footer, "text", None))
            add("Source", getattr(embed, "url", None))
            if parts:
                label = "[Embed]" if len(embeds) == 1 else f"[Embed {index}]"
                rendered.append(f"{label}\n" + "\n".join(parts))
        return "\n\n".join(rendered)

    def _strip_mentions(self, message: discord.Message) -> str:
        """Strip the bot's own mention and managed role; replace other users'
        and roles' raw mention tokens with `@name` so the LLM keeps the context.
        """
        text = message.content
        bot_id = self._client.user.id if self._client.user else None
        for user in message.mentions:
            raw_tokens = (f"<@{user.id}>", f"<@!{user.id}>")
            replacement = "" if user.id == bot_id else f"@{user.display_name}"
            for token in raw_tokens:
                text = text.replace(token, replacement)
        for role in getattr(message, "role_mentions", None) or ():
            replacement = "" if self._is_own_role(role) else f"@{role.name}"
            text = text.replace(f"<@&{role.id}>", replacement)
        return text.strip()

    def _collect_mentionable_users(
        self, message: discord.Message
    ) -> tuple[tuple[str, str], ...]:
        """The author and anyone mentioned in the inbound message. Server
        members and roles are looked up at send time from the names the bot
        actually uses (see ``_mentionables_for``)."""
        bot_id = self._client.user.id if self._client.user else None
        pairs: list[tuple[str, str]] = []
        for user in (message.author, *message.mentions):
            if user.id == bot_id:
                continue
            pair = (user.display_name, str(user.id))
            if pair not in pairs:
                pairs.append(pair)
        return tuple(pairs)

    async def _mentionables_for(
        self,
        channel: discord.abc.Messageable,
        text: str,
        known: tuple[tuple[str, str], ...],
    ) -> tuple[tuple[str, str], ...]:
        """Everyone ``text`` may ping in ``channel``, as ``(name, id)`` pairs.

        ``known`` (the author and anyone the inbound message mentioned) always
        applies. A server channel adds, from the text itself: members named
        with ``@Name``, members written as a raw ``<@id>``, and roles.

        One name can point at several of these, and the shared resolver pings
        nobody for a name that belongs to two different ids. So each name is
        claimed only by its best source, and only a tie at that level is a
        real clash. Best first:

        1. someone already in this conversation
        2. a server member whose display name or username is exactly the name
        3. a role of that name (no member lookup is run for a role's name)
        4. a member the typed ``@Name`` only prefixes (``@Bently`` for
           ``Bently [SOMN]``)

        So a "Bently" role never hides the Bently who just wrote to the bot,
        and a member called "PlatformBot" never steals ``@Platform`` from the
        Platform role. Members are found with a gateway query per name, which
        needs no privileged intent. ``@everyone`` and ``@here`` are never
        listed. A DM has no server, so only ``known`` applies.
        """
        guild = getattr(channel, "guild", None)
        if not isinstance(guild, discord.Guild):
            return known
        bot_id = self._client.user.id if self._client.user else None
        candidates: list[tuple[int, str, str]] = [
            (_RANK_CONVERSATION, name, token_id) for name, token_id in known
        ]
        role_names: set[str] = set()
        for role in guild.roles:
            if role.id == guild.id or role.is_default():
                continue
            candidates.append((_RANK_ROLE, role.name, f"{ROLE_ID_PREFIX}{role.id}"))
            role_names.add(role.name.casefold())
        for query in _mention_queries(text):
            # A name that is a role means the role, unless someone in this
            # conversation holds it, and they are already in ``known``.
            if query.casefold() in role_names:
                continue
            for member in await self._query_members(guild, query):
                if member.id == bot_id or member.bot:
                    continue
                member_id = str(member.id)
                for name in (member.display_name, member.name):
                    exact = name.casefold() == query.casefold()
                    candidates.append(
                        (_RANK_MEMBER if exact else _RANK_PREFIX, name, member_id)
                    )
                candidates.append((_RANK_PREFIX, query, member_id))
        listed_ids = {token_id for _, _, token_id in candidates}
        for user_id in _raw_user_mention_ids(text):
            if user_id in listed_ids or user_id == str(bot_id):
                continue
            member = await self._guild_member(guild, int(user_id))
            if member is not None and not member.bot:
                candidates.append((_RANK_MEMBER, member.display_name, user_id))
        return _best_claims(candidates)

    async def _query_members(
        self, guild: discord.Guild, query: str
    ) -> list[discord.Member]:
        try:
            return await guild.query_members(
                query=query, limit=MENTION_QUERY_LIMIT, cache=False
            )
        except (
            asyncio.TimeoutError,
            ValueError,
            discord.ClientException,
            discord.HTTPException,
        ):
            logger.warning("Member lookup for @%s failed", query, exc_info=True)
            return []

    async def _guild_member(
        self, guild: discord.Guild, user_id: int
    ) -> Optional[discord.Member]:
        """The server member behind a raw ``<@id>``, or None when that id is not
        a member here. Cache first, then one REST lookup."""
        member = guild.get_member(user_id)
        if member is not None:
            return member
        try:
            return await guild.fetch_member(user_id)
        except (discord.NotFound, discord.Forbidden, discord.HTTPException):
            return None

    async def _thread_history(
        self, message: discord.Message, thread: Optional[discord.Thread] = None
    ) -> tuple[MessageHistoryEntry, ...]:
        channel = thread or message.channel
        if not isinstance(channel, discord.Thread):
            return ()
        thread = channel
        starter = await self._thread_starter(thread)
        if starter is not None and starter.id == message.id:
            # The mention opened the thread itself (a forum post): it is the
            # current message, not context for it.
            starter = None
        try:
            history = await self._budgeted_history(
                thread.history(
                    limit=THREAD_HISTORY_LIMIT,
                    before=message,
                    oldest_first=False,
                ),
                THREAD_HISTORY_CHAR_BUDGET,
                skip_ids={starter.id} if starter is not None else set(),
            )
        except (discord.Forbidden, discord.HTTPException):
            logger.warning("Could not fetch Discord thread history", exc_info=True)
            history = ()
        entry = self._starter_entry(starter) if starter is not None else None
        return (entry, *history) if entry else history

    async def _channel_history(
        self, message: discord.Message, requester: Optional[discord.Member]
    ) -> tuple[MessageHistoryEntry, ...]:
        """The channel messages before ``message``, as ``requester`` could
        read them. The bot can see history a member who may post here can't
        (no ``read_message_history``), so nothing is read for such a member."""
        channel = message.channel
        if (
            requester is None
            or not isinstance(channel, discord.abc.GuildChannel)
            or not await self._can_requester_read(channel, requester)
        ):
            return ()
        try:
            return await self._budgeted_history(
                channel.history(
                    limit=CHANNEL_HISTORY_LIMIT,
                    before=message,
                    oldest_first=False,
                ),
                CHANNEL_HISTORY_CHAR_BUDGET,
            )
        except (discord.Forbidden, discord.HTTPException):
            logger.warning("Could not fetch Discord channel history", exc_info=True)
            return ()

    async def _thread_starter(
        self, thread: discord.Thread
    ) -> Optional[discord.Message]:
        """The message a thread was opened from, if it has one.

        A thread created from a channel post shares that post's id, but the
        post itself lives in the parent channel and never appears in
        ``thread.history()``. Without it the bot sees a thread whose first
        line is "make this happen" and has no idea what "this" is. A forum
        post's opening message has the same id but lives in the thread, and
        a forum is not a channel messages can be fetched from. Threads opened
        without an origin message have no starter and return None.
        """
        starter = thread.starter_message
        if isinstance(starter, discord.Message):
            return starter
        parent = thread.parent
        if isinstance(parent, discord.ForumChannel):
            source = thread
        elif isinstance(parent, discord.abc.Messageable):
            source = parent
        else:
            return None
        try:
            return await source.fetch_message(thread.id)
        except (discord.NotFound, discord.Forbidden, discord.HTTPException):
            return None

    def _starter_entry(self, starter: discord.Message) -> Optional[MessageHistoryEntry]:
        """The starter as the oldest history entry, outside the character
        budget so it is never truncated away.

        Kept even when the bot wrote it: a thread opened on one of the bot's
        own posts is about that post, and the post belongs to whichever
        session produced it, not to this thread's.
        """
        text = _with_attachment_names(self._message_text(starter), starter)
        if not text:
            return None
        return MessageHistoryEntry(
            username=starter.author.display_name,
            user_id=str(starter.author.id),
            text=text,
        )

    async def _budgeted_history(
        self, history, char_budget: int, skip_ids: set[int] | None = None
    ) -> tuple[MessageHistoryEntry, ...]:
        """Normalize Discord history into entries, then char-budget them.

        The Discord-specific part is the mapping — skip the bot's own messages
        (copilot has its own transcript for those) but keep other bots' as
        context, and strip Discord mention syntax. The budgeting/truncation is
        shared (``budget_history``).
        """
        bot_user_id = self._client.user.id if self._client.user else None

        async def _entries():
            async for prior in history:
                if bot_user_id is not None and prior.author.id == bot_user_id:
                    continue
                if skip_ids and prior.id in skip_ids:
                    continue
                text = _with_attachment_names(self._message_text(prior), prior)
                if not text:
                    continue
                yield MessageHistoryEntry(
                    username=prior.author.display_name,
                    user_id=str(prior.author.id),
                    text=text,
                )

        return await budget_history(_entries(), char_budget=char_budget)

    async def _fetch_referenced_conversations(
        self, message: discord.Message, text: str
    ) -> tuple[ReferencedConversation, ...]:
        """Fetch the recent content of any thread/channel ``text`` references.

        Read as the *requesting member* would: same-guild only, and only
        channels they can actually see. The bot's gateway can read more than
        the user can, so we must never surface a private channel's history to
        someone who lacks access to it themselves.
        """
        if message.guild is None:
            return ()
        requester = self._requester_of(message)
        if requester is None:
            return ()
        targets = extract_referenced_targets(
            text,
            exclude_channel_id=str(message.channel.id),
            limit=MAX_REFERENCED_CONVERSATIONS,
        )
        conversations: list[ReferencedConversation] = []
        for target in targets:
            convo = await self._fetch_one_referenced(message.guild, requester, target)
            if convo is not None:
                conversations.append(convo)
        return tuple(conversations)

    @staticmethod
    def _requester_of(message: discord.Message) -> Optional[discord.Member]:
        if message.guild is None:
            return None
        # ``message.author`` IS the guild Member (the gateway attaches it to the
        # event); ``get_member`` only reads the cache, which is empty without the
        # privileged members intent — so prefer the author and fall back to the
        # cache only if it somehow isn't a Member (e.g. a webhook).
        if isinstance(message.author, discord.Member):
            return message.author
        return message.guild.get_member(message.author.id)

    async def _fetch_one_referenced(
        self, guild: discord.Guild, requester: discord.Member, target: ReferenceTarget
    ) -> Optional[ReferencedConversation]:
        channel = await self._resolve_channel(target.channel_id)
        if not isinstance(channel, (discord.TextChannel, discord.Thread)):
            return None
        if channel.guild.id != guild.id:
            # Cross-guild reference — don't read content from another server.
            return None
        if not await self._can_requester_read(channel, requester):
            return None
        try:
            if target.message_id is not None:
                # A permalink to a specific message: read that message and the
                # turns leading up to it (``before`` the next snowflake includes
                # the message itself), so "what was said here <link>" works even
                # for an older message not in the channel's latest activity.
                history = channel.history(
                    limit=REFERENCED_MESSAGE_CONTEXT,
                    before=discord.Object(id=int(target.message_id) + 1),
                    oldest_first=False,
                )
            else:
                history = channel.history(
                    limit=REFERENCED_HISTORY_LIMIT, oldest_first=False
                )
            messages = await self._budgeted_history(history, REFERENCED_CHAR_BUDGET)
        except (discord.Forbidden, discord.HTTPException):
            logger.warning(
                "Could not fetch referenced channel %s",
                target.channel_id,
                exc_info=True,
            )
            return None
        if not messages:
            return None
        return ReferencedConversation(
            title=channel.name, channel_id=target.channel_id, messages=messages
        )

    async def _can_requester_read(
        self,
        channel: "discord.abc.GuildChannel | discord.Thread",
        requester: discord.Member,
    ) -> bool:
        """Whether ``requester`` may read ``channel`` themselves.

        Channel-level ``view_channel`` + ``read_message_history`` is the base
        gate. For a *private* thread that is not enough — Discord requires the
        member to actually be in the thread (``manage_threads`` bypasses, as it
        does in the client), so check membership explicitly to avoid leaking a
        private thread the bot happens to be in.
        """
        perms = channel.permissions_for(requester)
        if not (perms.view_channel and perms.read_message_history):
            return False
        if isinstance(channel, discord.Thread) and channel.is_private():
            if perms.manage_threads:
                return True
            try:
                await channel.fetch_member(requester.id)
            except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                return False
        return True


def _interaction_channel_type(interaction: discord.Interaction) -> ChannelType:
    if interaction.guild is None:
        return "dm"
    if isinstance(interaction.channel, discord.Thread):
        return "thread"
    return "channel"


def _with_attachment_names(text: str, message: discord.Message) -> str:
    """``text`` followed by a line naming each file ``message`` carries, so a
    message that is only an image still shows up as context."""
    names = [f"[Attached file: {a.filename}]" for a in message.attachments]
    if not names:
        return text
    return "\n".join([text, *names] if text else names)


def _resolve_mentions(
    text: str,
    mentionable_users: tuple[tuple[str, str], ...],
) -> tuple[str, discord.AllowedMentions]:
    """Render allowlisted ``@DisplayName`` as Discord ``<@id>`` markup and
    return an ``AllowedMentions`` that pings exactly those users.

    The allowlist policy (which names match, longest-first, word-bounded) is
    shared in ``text.resolve_mentions``; here we only supply Discord's mention
    token and turn the pinged IDs into Discord's ping-safety object.
    """
    rendered, pinged = resolve_mentions(text, mentionable_users, _mention_token)
    # The shared resolver reads user ids; a raw role token is Discord's own.
    allowlisted = {token_id for _, token_id in mentionable_users}
    for match in _RAW_MENTION.finditer(rendered):
        if match.group(1) != "&":
            continue
        token_id = f"{ROLE_ID_PREFIX}{match.group(2)}"
        if token_id in allowlisted and token_id not in pinged:
            pinged.append(token_id)
    user_ids: list[int] = []
    role_ids: list[int] = []
    for token_id in pinged:
        is_role = token_id.startswith(ROLE_ID_PREFIX)
        try:
            numeric = int(token_id.removeprefix(ROLE_ID_PREFIX))
        except ValueError:
            continue
        (role_ids if is_role else user_ids).append(numeric)
    if not user_ids and not role_ids:
        return rendered, discord.AllowedMentions.none()
    return rendered, discord.AllowedMentions(
        everyone=False,
        users=[discord.Object(id=uid) for uid in user_ids] or False,
        roles=[discord.Object(id=rid) for rid in role_ids] or False,
        replied_user=False,
    )


def _mention_token(_name: str, token_id: str) -> str:
    if token_id.startswith(ROLE_ID_PREFIX):
        return f"<@&{token_id.removeprefix(ROLE_ID_PREFIX)}>"
    return f"<@{token_id}>"


def _best_claims(
    candidates: list[tuple[int, str, str]],
) -> tuple[tuple[str, str], ...]:
    """Keep, for each name, only the ``(name, id)`` pairs from its best rank,
    in first-seen order. A lower-ranked source never makes a name ambiguous."""
    best: dict[str, int] = {}
    for rank, name, _ in candidates:
        key = name.casefold()
        best[key] = min(rank, best.get(key, rank))
    pairs: list[tuple[str, str]] = []
    for rank, name, token_id in candidates:
        pair = (name, token_id)
        if name and rank == best[name.casefold()] and pair not in pairs:
            pairs.append(pair)
    return tuple(pairs)


def _raw_user_mention_ids(text: str) -> list[str]:
    """Distinct user ids written as raw ``<@id>`` / ``<@!id>`` tokens, capped."""
    ids: list[str] = []
    for match in _RAW_MENTION.finditer(text):
        if match.group(1) == "&" or match.group(2) in ids:
            continue
        ids.append(match.group(2))
        if len(ids) >= MENTION_QUERY_CAP:
            break
    return ids


def _mention_queries(text: str) -> list[str]:
    """The distinct first words following an ``@`` in ``text``, capped, used as
    member-query prefixes. ``everyone`` and ``here`` are skipped outright."""
    queries: list[str] = []
    for match in _MENTION_CANDIDATE.finditer(text):
        word = match.group(1).rstrip("'-")
        if word.casefold() in ("everyone", "here") or word in queries:
            continue
        queries.append(word)
        if len(queries) >= MENTION_QUERY_CAP:
            break
    return queries
