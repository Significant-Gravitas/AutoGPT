"""MCP clients whose apps were stored before the server asked for Share Run
sign in again, once the migration that adds it to those apps has run.

A client asks for every permission the server's tools need, Share Run among
them since share_run and unshare_run, and an app may only ask for the
permissions stored on it. So an app with no owner, stored with every
permission the tools needed before, is refused at its next sign-in until
`20261219061800_add_share_run_to_ownerless_mcp_apps` adds Share Run to it.

End to end: rows shaped as each kind of client's sign-in stored them, the
migration's own statement run on them in Postgres, then the MCP SDK's own
OAuth client signing in through the platform's app with the client ID it kept.
"""

import secrets
import uuid
from pathlib import Path
from unittest.mock import AsyncMock

import prisma
import pytest
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata
from prisma.enums import APIKeyPermission
from prisma.models import OAuthApplication as PrismaOAuthApplication

from backend.api.external.v2.mcp_oauth_test_helpers import (
    REDIRECT_URI,
    Storage,
    sign_in,
)
from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.features import oauth_client_metadata, oauth_registration
from backend.api.features.local_executor import oauth_app as local_pc
from backend.api.features.oauth_client_metadata import ClientMetadataDocument

MIGRATION = (
    Path(__file__).parents[4]
    / "migrations/20261219061800_add_share_run_to_ownerless_mcp_apps/migration.sql"
)
# Every permission the MCP server's tools needed before share_run and
# unshare_run: what a client's sign-in stored on its app until then.
BEFORE = [
    APIKeyPermission.READ_CREDITS,
    APIKeyPermission.READ_FILES,
    APIKeyPermission.READ_LIBRARY,
    APIKeyPermission.READ_RUN,
    APIKeyPermission.READ_SCHEDULE,
    APIKeyPermission.RUN_AGENT,
    APIKeyPermission.WRITE_FILES,
    APIKeyPermission.WRITE_GRAPH,
    APIKeyPermission.WRITE_LIBRARY,
    APIKeyPermission.WRITE_SCHEDULE,
]
# What such a client asks for once the server lists Share Run. Named here, not
# read from mcp_scopes(): a permission a later release adds comes with its own
# migration, and must not fail these sign-ins.
AFTER = [*BEFORE, APIKeyPermission.SHARE_RUN]
CLIENT_NAME = "MCP client from before Share Run"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_client_that_registered_itself_before_signs_in_with_share_run(
    mcp_user: str, monkeypatch: pytest.MonkeyPatch
):
    """Its app keeps the permissions it registered with, so the migration is
    what lets it ask for Share Run; it signs in under the client ID it kept."""
    monkeypatch.setattr(
        oauth_registration.settings.config, "oauth_dynamic_client_registration", True
    )
    app = await _app(BEFORE)
    storage = Storage(
        OAuthClientInformationFull(
            client_id=app.clientId,
            redirect_uris=[REDIRECT_URI],
            token_endpoint_auth_method="none",
        )
    )
    try:
        assert await _migrate(app.clientId) == 1
        await sign_in(mcp_user, storage, _client_metadata(), monkeypatch)
    finally:
        await _delete(app.clientId)

    _assert_signed_in_with_share_run(storage, app.clientId)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_client_whose_metadata_document_is_still_cached_signs_in_with_share_run(
    mcp_user: str, monkeypatch: pytest.MonkeyPatch
):
    """Its app is written again from every permission the tools need when
    its document is fetched, but the copy fetched before stands for up to a
    day, and the server signs the client in with that copy until then."""
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_client_id_metadata_documents",
        True,
    )
    client_id = f"https://agents.example/{uuid.uuid4().hex}/client.json"
    document = ClientMetadataDocument(
        client_id=client_id, client_name=CLIENT_NAME, redirect_uris=[REDIRECT_URI]
    )
    fetch = AsyncMock(return_value=(document, 300))
    monkeypatch.setattr(oauth_client_metadata, "_fetch", fetch)
    app = await _app(BEFORE, client_id=client_id)
    # The stored copy is fresh, so sign-in uses it: set here rather than in
    # Redis, whose cache calls give up quietly when slow.
    monkeypatch.setattr(
        oauth_client_metadata, "still_fresh", AsyncMock(return_value=True)
    )
    storage = Storage(None)
    try:
        assert await _migrate(app.clientId) == 1
        await sign_in(
            mcp_user,
            storage,
            _client_metadata(),
            monkeypatch,
            client_metadata_url=client_id,
        )
    finally:
        await _delete(client_id)

    fetch.assert_not_awaited()
    _assert_signed_in_with_share_run(storage, client_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_migration_changes_no_other_app_and_nothing_when_run_again(
    mcp_user: str,
):
    """An app with an owner is left to an admin. An app stored with fewer
    permissions, such as the Local PC app, which its installer registers with
    no owner, didn't ask for everything the server offered, so it doesn't
    gain Share Run either."""
    stored_before = await _app(BEFORE)
    left_alone = [
        await _app(BEFORE, owner_id=mcp_user),
        await _app(BEFORE[:-1]),
        await _app(
            local_pc.SCOPES,
            name=local_pc.APP_NAME,
            redirect_uris=local_pc.REDIRECT_URIS,
        ),
    ]
    client_ids = [app.clientId for app in (stored_before, *left_alone)]
    try:
        first = await _migrate(*client_ids)
        second = await _migrate(*client_ids)
        after = {
            app.clientId: app
            for app in await PrismaOAuthApplication.prisma().find_many(
                where={"clientId": {"in": client_ids}}
            )
        }
    finally:
        await _delete(*client_ids)

    assert (first, second) == (1, 0)
    assert after[stored_before.clientId].scopes == [
        *BEFORE,
        APIKeyPermission.SHARE_RUN,
    ]
    for app in left_alone:
        assert after[app.clientId] == app


async def _app(
    scopes: list[APIKeyPermission],
    *,
    client_id: str | None = None,
    owner_id: str | None = None,
    name: str = CLIENT_NAME,
    redirect_uris: list[str] | None = None,
) -> PrismaOAuthApplication:
    """An app as a client's sign-in stored it: public, with no secret, and
    with no owner unless one is named."""
    return await PrismaOAuthApplication.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "name": name,
            "clientId": client_id or f"agpt_client_{secrets.token_urlsafe(16)}",
            "redirectUris": redirect_uris or [REDIRECT_URI],
            "scopes": scopes,
            "isPublic": True,
            "ownerId": owner_id,
        }
    )


async def _migrate(*client_ids: str) -> int:
    """The migration's own statement, on this test's apps alone, since other
    tests' apps share the database: how many apps it changed."""
    sql = MIGRATION.read_text(encoding="utf-8")
    statement = sql[sql.index('UPDATE "OAuthApplication"') :].rstrip().rstrip(";")
    marks = ", ".join(f"${n}" for n in range(1, len(client_ids) + 1))
    return await prisma.get_client().execute_raw(
        f'{statement} AND "clientId" IN ({marks})', *client_ids
    )


async def _delete(*client_ids: str) -> None:
    await PrismaOAuthApplication.prisma().delete_many(
        where={"clientId": {"in": list(client_ids)}}
    )


def _client_metadata() -> OAuthClientMetadata:
    return OAuthClientMetadata(
        redirect_uris=[REDIRECT_URI],
        token_endpoint_auth_method="none",
        client_name=CLIENT_NAME,
        scope=" ".join(p.value for p in AFTER),
    )


def _assert_signed_in_with_share_run(storage: Storage, client_id: str) -> None:
    assert storage.client_info is not None
    assert storage.client_info.client_id == client_id
    assert storage.tokens is not None
    granted = set((storage.tokens.scope or "").split())
    assert granted == {p.value for p in AFTER}
    # Every one of them is still a permission the server's tools ask for.
    assert granted <= set(mcp_scopes())
