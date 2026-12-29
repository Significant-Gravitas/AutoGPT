"""A link's owner as the bot's link guard reads it, against Postgres: the user
who linked the server or the DMs, and, read for an open account only, no one
once that account is closed."""

from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma.models import AccountDeletionRequest, PlatformLink, PlatformUserLink

from backend.api.request_path.conftest import Accounts
from backend.data.db import prisma
from backend.platform_linking.db import find_server_link_owner, find_user_link_owner

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def linked() -> AsyncIterator[SimpleNamespace]:
    """A user who linked a Discord server and their Discord DMs."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    accounts = Accounts()
    try:
        owner = await accounts.personal()
        server_id, platform_user_id = f"server-{uuid4()}", f"discord-user-{uuid4()}"
        await PlatformLink.prisma().create(
            data={
                "userId": owner.user_id,
                "platform": "DISCORD",
                "platformServerId": server_id,
                "ownerPlatformUserId": platform_user_id,
            }
        )
        await PlatformUserLink.prisma().create(
            data={
                "userId": owner.user_id,
                "platform": "DISCORD",
                "platformUserId": platform_user_id,
            }
        )
        yield SimpleNamespace(
            user_id=owner.user_id,
            server_id=server_id,
            platform_user_id=platform_user_id,
        )
        await AccountDeletionRequest.prisma().delete_many(
            where={"userId": owner.user_id}
        )
    finally:
        try:
            await accounts.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


async def _owners(linked: SimpleNamespace) -> dict[str, str | None]:
    return {
        "server": await find_server_link_owner("DISCORD", linked.server_id),
        "server, open account": await find_server_link_owner(
            "DISCORD", linked.server_id, open_only=True
        ),
        "dms": await find_user_link_owner("DISCORD", linked.platform_user_id),
        "dms, open account": await find_user_link_owner(
            "DISCORD", linked.platform_user_id, open_only=True
        ),
    }


async def test_an_open_accounts_links_are_its_own(linked: SimpleNamespace):
    assert await _owners(linked) == {
        "server": linked.user_id,
        "server, open account": linked.user_id,
        "dms": linked.user_id,
        "dms, open account": linked.user_id,
    }


async def test_a_closed_accounts_links_have_no_open_owner(linked: SimpleNamespace):
    """Closed, the account keeps its links until it is erased, but the bot
    reads them as no one's: it stops what it does for that account."""
    await AccountDeletionRequest.prisma().create(
        data={
            "userId": linked.user_id,
            "eraseAfter": datetime.now(timezone.utc) + timedelta(days=14),
            "source": "SETTINGS",
        }
    )

    assert await _owners(linked) == {
        "server": linked.user_id,
        "server, open account": None,
        "dms": linked.user_id,
        "dms, open account": None,
    }


async def test_a_link_no_one_made_has_no_owner(linked: SimpleNamespace):
    assert (
        await find_server_link_owner("DISCORD", f"server-{uuid4()}", open_only=True),
        await find_user_link_owner(
            "DISCORD", f"discord-user-{uuid4()}", open_only=True
        ),
        await find_server_link_owner("TELEGRAM", linked.server_id, open_only=True),
    ) == (None, None, None)
