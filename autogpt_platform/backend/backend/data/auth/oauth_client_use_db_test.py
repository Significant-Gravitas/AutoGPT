"""A self-registered client's last use is recorded without waiting on the
External API: every v1 request made with the client's tokens holds its row
FOR SHARE until the request ends, and one row serves all the client's users.
Against Postgres, with the row held from another connection as a v1 request
holds it. These tests need no service, so they connect Prisma themselves."""

import asyncio
import secrets
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission
from pydantic import BaseModel

from backend.data.auth import oauth
from backend.data.db import prisma, transaction

pytestmark = pytest.mark.asyncio(loop_scope="session")

REDIRECT_URI = "http://localhost:8765/callback"
SCOPES = [APIKeyPermission.READ_LIBRARY]
# A bound far above anything a test here waits for, so a wrong answer fails
# rather than hangs; nothing is asserted against it.
LOCK_WAIT = 30

Grant = Callable[[], Awaitable[object]]


class Client(BaseModel):
    """A client that registered itself, and someone who signs in through it."""

    app_id: str
    user_id: str


@pytest_asyncio.fixture(loop_scope="session")
async def client() -> AsyncIterator[Client]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Client(
        app_id=str(uuid.uuid4()), user_id=f"oauth-client-use-{uuid.uuid4().hex[:8]}"
    )
    try:
        await prisma.user.create(
            data={"id": made.user_id, "email": f"{made.user_id}@example.com"}
        )
        await prisma.oauthapplication.create(
            data={
                "id": made.app_id,
                "name": "Self-registered client",
                "clientId": f"client-use-{secrets.token_urlsafe(8)}",
                "redirectUris": [REDIRECT_URI],
                "scopes": SCOPES,
            }
        )
        yield made
    finally:
        try:
            if prisma.is_connected():
                await prisma.oauthapplication.delete_many(where={"id": made.app_id})
                await prisma.user.delete_many(where={"id": made.user_id})
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


async def _code_exchange(client: Client) -> Grant:
    code = await oauth.create_authorization_code(
        client.app_id, client.user_id, SCOPES, REDIRECT_URI
    )
    return lambda: oauth.consume_authorization_code(
        code.code, client.app_id, REDIRECT_URI
    )


async def _refresh(client: Client) -> Grant:
    token = await oauth.create_refresh_token(client.app_id, client.user_id, SCOPES)
    return lambda: oauth.refresh_tokens(token.token.get_secret_value(), client.app_id)


GRANTS = {"code exchange": _code_exchange, "refresh": _refresh}


@pytest.mark.parametrize("grant", GRANTS)
async def test_a_sign_in_or_refresh_finishes_while_a_v1_request_holds_the_client(
    client: Client, grant: str
):
    redeem = await GRANTS[grant](client)
    # Due, so recording this use has to write the row the request holds.
    await _stamp(client.app_id, _now() - timedelta(days=2))

    finished_while_held, granted = await _run_while_held(client.app_id, redeem)

    assert finished_while_held, f"the {grant} waited for the v1 request to end"
    assert granted


async def test_a_client_s_use_is_written_only_once_its_stamp_is_an_hour_old(
    client: Client,
):
    recent = (_now() - oauth.REGISTERED_CLIENT_USE_RESOLUTION / 2).replace(
        microsecond=0
    )
    await _stamp(client.app_id, recent)
    await (await _refresh(client))()
    assert await _stamp_of(client.app_id) == recent

    stale = (_now() - oauth.REGISTERED_CLIENT_USE_RESOLUTION * 2).replace(microsecond=0)
    await _stamp(client.app_id, stale)
    await (await _refresh(client))()
    assert await _stamp_of(client.app_id) > _now() - timedelta(minutes=5)


async def _run_while_held(app_id: str, grant: Grant) -> tuple[bool, object]:
    """Whether *grant* finished while another connection held the client's
    row FOR SHARE, as a v1 request's transaction does (`_locked_oauth_rows`),
    and what it returned. The hold ends before the grant is awaited either
    way: a grant stuck behind it can only finish once it has."""
    async with transaction() as request:
        await request.query_raw(
            'SELECT "id" FROM "OAuthApplication" WHERE "id" = $1 FOR SHARE', app_id
        )
        [holder] = await request.query_raw("SELECT pg_backend_pid() AS pid")
        granting = asyncio.create_task(grant())
        blocked = asyncio.create_task(_waiting_on(holder["pid"]))
        await asyncio.wait({granting, blocked}, return_when=asyncio.FIRST_COMPLETED)
        finished_while_held = granting.done()
        blocked.cancel()
        await asyncio.gather(blocked, return_exceptions=True)
    return finished_while_held, await granting


async def _waiting_on(pid: int) -> None:
    """Returns once a session waits for a lock the session *pid* holds."""
    async with asyncio.timeout(LOCK_WAIT):
        while not await prisma.query_raw(
            "SELECT pid FROM pg_stat_activity "
            "WHERE $1::int = ANY(pg_blocking_pids(pid))",
            pid,
        ):
            await asyncio.sleep(0.05)


async def _stamp(app_id: str, last_used: datetime) -> None:
    await prisma.oauthapplication.update(
        where={"id": app_id}, data={"lastUsedAt": last_used}
    )


async def _stamp_of(app_id: str) -> datetime:
    app = await prisma.oauthapplication.find_unique_or_raise(where={"id": app_id})
    return app.lastUsedAt


def _now() -> datetime:
    return datetime.now(timezone.utc)
