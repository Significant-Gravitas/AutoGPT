"""Tests for bot_analytics writer functions (prisma mocked)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.data import bot_analytics
from backend.platform_linking.models import BotEventInput, BotGuildInput, Platform
from backend.util import posthog_client

WORKSPACE_ID = "T0RAWWORKSPACE"


@pytest.fixture
def bot_event_create(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The BotEvent insert, mocked."""
    create = AsyncMock()
    monkeypatch.setattr(
        bot_analytics.BotEvent, "prisma", lambda: MagicMock(create=create)
    )
    return create


@pytest.fixture
def posthog(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The PostHog client, mocked, with a key to hash workspace ids with."""
    client = MagicMock()
    monkeypatch.setattr(posthog_client, "get_posthog_client", lambda: client)
    monkeypatch.setattr(
        bot_analytics.settings.secrets, "encryption_key", "test-hash-key"
    )
    return client


async def _record(event_type: str = "message_received", **fields) -> None:
    fields = {"platform": Platform.SLACK, "server_id": WORKSPACE_ID, **fields}
    await bot_analytics.record_bot_event(BotEventInput(event_type=event_type, **fields))


def _sent(posthog: MagicMock) -> list[dict]:
    return [call.kwargs for call in posthog.capture.call_args_list]


@pytest.mark.asyncio
async def test_record_bot_event_creates_row():
    prisma_mock = MagicMock()
    prisma_mock.create = AsyncMock()
    with patch.object(bot_analytics.BotEvent, "prisma", return_value=prisma_mock):
        await bot_analytics.record_bot_event(
            BotEventInput(
                platform=Platform.DISCORD,
                event_type="reply_sent",
                server_id="9",
                char_count=100,
                duration_ms=2500,
            )
        )

    data = prisma_mock.create.await_args.kwargs["data"]
    assert data["platform"] == "DISCORD"
    assert data["eventType"] == "reply_sent"
    assert data["serverId"] == "9"
    assert data["charCount"] == 100
    assert data["durationMs"] == 2500


@pytest.mark.asyncio
async def test_record_guild_joined_upserts():
    prisma_mock = MagicMock()
    prisma_mock.upsert = AsyncMock()
    with patch.object(bot_analytics.BotGuild, "prisma", return_value=prisma_mock):
        await bot_analytics.record_guild_joined(
            BotGuildInput(platform=Platform.DISCORD, server_id="5", name="Srv")
        )

    kwargs = prisma_mock.upsert.await_args.kwargs
    assert kwargs["where"]["platform_serverId"] == {
        "platform": "DISCORD",
        "serverId": "5",
    }
    assert kwargs["data"]["create"]["serverId"] == "5"
    assert kwargs["data"]["update"]["leftAt"] is None


@pytest.mark.asyncio
async def test_mark_guild_left_updates_active_rows():
    prisma_mock = MagicMock()
    prisma_mock.update_many = AsyncMock()
    with patch.object(bot_analytics.BotGuild, "prisma", return_value=prisma_mock):
        await bot_analytics.mark_guild_left(Platform.DISCORD, "5")

    where = prisma_mock.update_many.await_args.kwargs["where"]
    assert where == {"platform": "DISCORD", "serverId": "5", "leftAt": None}


@pytest.mark.asyncio
async def test_sync_guild_presence_marks_absent_as_left():
    prisma_mock = MagicMock()
    prisma_mock.upsert = AsyncMock()
    prisma_mock.update_many = AsyncMock()
    # Two rows currently joined; only "1" is still present.
    joined = [
        MagicMock(id="row1", serverId="1"),
        MagicMock(id="row2", serverId="2"),
    ]
    prisma_mock.find_many = AsyncMock(return_value=joined)

    with patch.object(bot_analytics.BotGuild, "prisma", return_value=prisma_mock):
        await bot_analytics.sync_guild_presence(
            Platform.DISCORD,
            [BotGuildInput(platform=Platform.DISCORD, server_id="1", name="A")],
        )

    prisma_mock.upsert.assert_awaited_once()
    prisma_mock.update_many.assert_awaited_once()
    where = prisma_mock.update_many.await_args.kwargs["where"]
    assert where == {"id": {"in": ["row2"]}}


@pytest.mark.asyncio
async def test_sync_guild_presence_noop_when_nothing_stale():
    prisma_mock = MagicMock()
    prisma_mock.upsert = AsyncMock()
    prisma_mock.update_many = AsyncMock()
    prisma_mock.find_many = AsyncMock(return_value=[MagicMock(id="row1", serverId="1")])

    with patch.object(bot_analytics.BotGuild, "prisma", return_value=prisma_mock):
        await bot_analytics.sync_guild_presence(
            Platform.DISCORD,
            [BotGuildInput(platform=Platform.DISCORD, server_id="1", name="A")],
        )

    prisma_mock.update_many.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", list(Platform))
@pytest.mark.parametrize(
    ("event_type", "kind"),
    [("message_received", "message"), ("command_used", "command")],
)
async def test_a_persons_message_or_command_counts_the_workspace_as_used(
    bot_event_create: AsyncMock,
    posthog: MagicMock,
    platform: Platform,
    event_type: str,
    kind: str,
):
    await _record(
        event_type, platform=platform, channel_type="channel", command_name="setup"
    )

    bot_event_create.assert_awaited_once()
    [event] = _sent(posthog)
    assert event["event"] == "bot_workspace_used"
    properties = event["properties"]
    # The whole list: nothing else about the workspace or the person may go out.
    assert set(properties) == {
        "platform",
        "workspace_hash",
        "kind",
        "$process_person_profile",
        "environment",
        "source",
    }
    assert properties["platform"] == platform.value.lower()
    assert properties["kind"] == kind
    assert properties["$process_person_profile"] is False
    assert len(properties["workspace_hash"]) == 64
    assert WORKSPACE_ID not in repr(event)


@pytest.mark.asyncio
async def test_a_workspace_keeps_one_hash_and_shares_it_with_no_other(
    bot_event_create: AsyncMock, posthog: MagicMock
):
    await _record()
    await _record("command_used")
    await _record(server_id=None, dm_server_id=WORKSPACE_ID, channel_type="dm")
    await _record(server_id="T0OTHER")
    await _record(platform=Platform.DISCORD)

    channel, command, dm, other, discord = (
        event["properties"]["workspace_hash"] for event in _sent(posthog)
    )
    assert channel == command == dm
    assert len({channel, other, discord}) == 3


@pytest.mark.asyncio
async def test_a_workspace_hash_depends_on_the_key(
    bot_event_create: AsyncMock, posthog: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    """Without a key, hashing candidate ids would show which workspace it is."""
    await _record()
    monkeypatch.setattr(bot_analytics.settings.secrets, "encryption_key", "another key")
    await _record()

    first, second = (e["properties"]["workspace_hash"] for e in _sent(posthog))
    assert first != second


@pytest.mark.asyncio
async def test_a_dms_workspace_is_not_stored(
    bot_event_create: AsyncMock, posthog: MagicMock
):
    await _record(server_id=None, dm_server_id=WORKSPACE_ID, channel_type="dm")

    assert bot_event_create.await_args.kwargs["data"]["serverId"] is None
    assert WORKSPACE_ID not in repr(bot_event_create.await_args)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_type", ["reply_sent", "reply_suppressed", "turn_denied", "stream_error"]
)
async def test_what_the_bot_does_itself_is_not_use(
    bot_event_create: AsyncMock, posthog: MagicMock, event_type: str
):
    await _record(event_type)

    bot_event_create.assert_awaited_once()
    posthog.capture.assert_not_called()


@pytest.mark.asyncio
async def test_joining_and_leaving_a_server_is_not_use(
    monkeypatch: pytest.MonkeyPatch, posthog: MagicMock
):
    guilds = MagicMock(
        upsert=AsyncMock(),
        update_many=AsyncMock(),
        find_many=AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(bot_analytics.BotGuild, "prisma", lambda: guilds)
    guild = BotGuildInput(platform=Platform.SLACK, server_id=WORKSPACE_ID)

    await bot_analytics.record_guild_joined(guild)
    await bot_analytics.sync_guild_presence(Platform.SLACK, [guild])
    await bot_analytics.mark_guild_left(Platform.SLACK, WORKSPACE_ID)

    posthog.capture.assert_not_called()


@pytest.mark.asyncio
async def test_a_dm_with_no_known_workspace_sends_nothing(
    bot_event_create: AsyncMock, posthog: MagicMock
):
    await _record(server_id=None, channel_type="dm")

    bot_event_create.assert_awaited_once()
    posthog.capture.assert_not_called()


@pytest.mark.asyncio
async def test_with_no_key_to_hash_with_nothing_is_sent(
    bot_event_create: AsyncMock, posthog: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(bot_analytics.settings.secrets, "encryption_key", "")

    await _record()

    bot_event_create.assert_awaited_once()
    posthog.capture.assert_not_called()


@pytest.mark.asyncio
async def test_a_posthog_failure_leaves_the_stored_event_alone(
    bot_event_create: AsyncMock, posthog: MagicMock, caplog: pytest.LogCaptureFixture
):
    posthog.capture.side_effect = RuntimeError("posthog down")

    await _record()

    bot_event_create.assert_awaited_once()
    assert "bot_workspace_used" in caplog.text
    assert WORKSPACE_ID not in caplog.text


@pytest.mark.asyncio
async def test_without_posthog_the_event_is_still_stored(
    bot_event_create: AsyncMock, posthog: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(posthog_client, "get_posthog_client", lambda: None)

    await _record()

    bot_event_create.assert_awaited_once()
