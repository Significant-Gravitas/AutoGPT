"""An unlink commits at once while work goes on through the link, and that
work is stopped within a check of it: a chat platform link is checked, not
leased (`PlatformLinkOwnerGuard`). Against Postgres, with every lease held as
tests run, where the link's lease used to make an unlink wait for every
listing, upload, turn start and delivery under way.

The link is checked every 10 ms here and every second in service
(`platform_link_owner_guard_test` pins the second and its grace), so the stop
comes within a check; each wait is capped at 10 s only to end a hung test."""

import asyncio
from collections.abc import AsyncIterator, Awaitable
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma.models import PlatformLink, PlatformUserLink

from backend.api.request_path.conftest import Accounts
from backend.copilot.bot import outbound
from backend.copilot.bot.adapters.base import PostedRef
from backend.copilot.bot.bot_backend import BotBackend
from backend.data.db import prisma
from backend.data.db_accessors import PlatformLinkOwnerGuard
from backend.platform_linking import chat
from backend.platform_linking.db import delete_server_link, delete_user_link
from backend.platform_linking.manager import PlatformLinkingManager
from backend.platform_linking.models import Platform
from backend.util.exceptions import NotFoundError
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


@pytest.fixture(autouse=True)
def checked_often(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(PlatformLinkOwnerGuard, "check_interval", 0.01)


async def _unlinked_at_once(unlink: Awaitable[object], let_go: asyncio.Event) -> None:
    """*unlink*, in a task of its own, committed within 10 s. One that isn't,
    as when the work under way still holds the link, gets the work let go
    (*let_go*) first, so the unlink ends and the test fails rather than
    hangs."""
    unlinking = asyncio.ensure_future(unlink)
    done, _ = await asyncio.wait([unlinking], timeout=10)
    if unlinking not in done:
        let_go.set()
        await asyncio.wait([unlinking], timeout=10)
        await cancel_left_running(unlinking)
        pytest.fail("The unlink waited for the work under way through the link")
    unlinking.result()


async def test_an_unlink_commits_at_once_and_stops_a_listing_under_way(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """An account linked by DM lists its chats through the bot; while the
    listing is under way, the account unlinks its DMs. The unlink commits
    without waiting for the listing, the listing is stopped, and the next
    one is refused."""
    owner = (await accounts.personal()).user_id
    platform_user_id = f"discord-user-{uuid4()}"
    link = await PlatformUserLink.prisma().create(
        data={
            "userId": owner,
            "platform": "DISCORD",
            "platformUserId": platform_user_id,
        }
    )
    listing, let_go = asyncio.Event(), asyncio.Event()

    async def sessions(*_args, **_kwargs):
        listing.set()
        await let_go.wait()
        return [], 0

    monkeypatch.setattr(chat, "get_user_sessions", sessions)
    task = asyncio.create_task(chat.list_user_chats(Platform.DISCORD, platform_user_id))
    try:
        async with asyncio.timeout(10):
            await listing.wait()
        await _unlinked_at_once(delete_user_link(link.id, owner), let_go)
        with pytest.raises(NotFoundError, match="no longer active"):
            async with asyncio.timeout(10):
                await task
        with pytest.raises(NotFoundError, match="not linked"):
            await chat.list_user_chats(Platform.DISCORD, platform_user_id)
    finally:
        await cancel_left_running(task)


async def test_an_unlink_commits_at_once_and_stops_a_post_under_way(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """An account's post into a server it linked is at the platform when the
    account unlinks the server. The unlink commits without waiting for the
    post, the post is stopped, and the next post is refused. The bot asks the
    linking manager, run here in-process."""
    owner = (await accounts.personal()).user_id
    server_id = f"guild-{uuid4()}"
    link = await PlatformLink.prisma().create(
        data={
            "userId": owner,
            "platform": "DISCORD",
            "platformServerId": server_id,
            "ownerPlatformUserId": f"discord-user-{uuid4()}",
        }
    )
    manager = PlatformLinkingManager()
    api = BotBackend.__new__(BotBackend)
    api._client = MagicMock(
        is_platform_link_owner=AsyncMock(side_effect=manager.is_platform_link_owner),
        list_user_server_ids=AsyncMock(side_effect=manager.list_user_server_ids),
    )
    posting, let_go = asyncio.Event(), asyncio.Event()

    async def post(_channel_id: str, _content: str) -> PostedRef:
        posting.set()
        await let_go.wait()
        return PostedRef(id="100")

    adapter = AsyncMock()
    adapter.looks_like_channel_id = MagicMock(return_value=True)
    adapter.get_channel_server_id = AsyncMock(return_value=server_id)
    adapter.post_channel_message = AsyncMock(side_effect=post)
    recorded = AsyncMock()
    monkeypatch.setattr(outbound, "record_sent", recorded)
    task = asyncio.create_task(
        outbound.deliver_message(adapter, api, "discord", owner, "42", "Morning!")
    )
    try:
        async with asyncio.timeout(10):
            await posting.wait()
        await _unlinked_at_once(delete_server_link(link.id, owner), let_go)
        async with asyncio.timeout(10):
            stopped = await task
        again = await outbound.deliver_message(
            adapter, api, "discord", owner, "42", "Morning!"
        )
    finally:
        await cancel_left_running(task)

    assert {"stopped": stopped.error, "again": again.error} == {
        "stopped": "send_failed",
        "again": "no_linked_servers",
    }
    recorded.assert_not_awaited()
