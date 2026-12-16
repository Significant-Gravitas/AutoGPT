"""Finding the client a metadata document describes: when its document is
fetched and the client stored, when a new client is counted, how long a
refusal stands, and when a stored copy stands in for a host that's down."""

from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from prisma.enums import APIKeyPermission

from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.features import oauth_client_metadata, oauth_client_policy
from backend.api.features.oauth_client_metadata import (
    ClientMetadataDocument,
    ClientMetadataError,
    DocumentUnreachable,
    find_metadata_document_client,
)
from backend.api.features.oauth_client_metadata_test_helpers import (
    CALLBACK,
    CHATGPT_CLIENT_ID,
    CHATGPT_DOCUMENT,
    CLIENT_ID,
    USER,
    VERIFIED_CLIENT_ID,
    metadata_document,
    oauth_app,
)
from backend.data.auth.oauth import OAuthApplicationInfo

# The real count, which _patch_lookup replaces with a stub.
COUNT_NEW_CLIENT = oauth_client_metadata._count_new_client


@pytest.mark.asyncio
async def test_no_document_is_fetched_while_the_setting_is_off(
    monkeypatch: pytest.MonkeyPatch,
):
    stored = oauth_app(owner_id=None)
    fetch = _patch_lookup(monkeypatch, enabled=False, stored=stored)

    assert await find_metadata_document_client(CLIENT_ID, USER) is stored
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_app_registered_under_the_url_comes_first(
    monkeypatch: pytest.MonkeyPatch,
):
    """MCP's order: a client the server already knows is used as it is."""
    owned = oauth_app(owner_id="owner")
    fetch = _patch_lookup(monkeypatch, enabled=True, stored=owned)

    assert await find_metadata_document_client(CLIENT_ID, USER) is owned
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_blocked_host_is_refused_without_fetching(
    monkeypatch: pytest.MonkeyPatch,
):
    fetch = _patch_lookup(monkeypatch, enabled=True, stored=None)
    monkeypatch.setattr(
        oauth_client_policy.settings.config,
        "oauth_blocked_client_hosts",
        ["agents.example"],
    )

    with pytest.raises(ClientMetadataError):
        await find_metadata_document_client(CLIENT_ID, USER)
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_recent_copy_is_used_without_fetching(
    monkeypatch: pytest.MonkeyPatch,
):
    stored = oauth_app(owner_id=None)
    fetch = _patch_lookup(monkeypatch, enabled=True, stored=stored, fresh=True)

    assert await find_metadata_document_client(CLIENT_ID, USER) is stored
    fetch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [None, "a stale copy"])
async def test_the_document_is_fetched_and_the_client_stored(
    monkeypatch: pytest.MonkeyPatch, stored: Optional[str]
):
    fetch = _patch_lookup(
        monkeypatch,
        enabled=True,
        stored=oauth_app(owner_id=None) if stored else None,
        fetched=(metadata_document(client_name="Agents"), 600),
    )
    save = AsyncMock(return_value=oauth_app(owner_id=None))
    mark = AsyncMock()
    monkeypatch.setattr(oauth_client_metadata, "save_metadata_document_client", save)
    monkeypatch.setattr(oauth_client_metadata, "mark_fresh", mark)

    await find_metadata_document_client(CLIENT_ID, USER)

    fetch.assert_awaited_once_with(CLIENT_ID)
    saved = save.await_args.kwargs if save.await_args else {}
    assert saved["client_id"] == CLIENT_ID
    assert saved["name"] == "Agents"
    assert saved["redirect_uris"] == [CALLBACK]
    assert saved["scopes"] == [APIKeyPermission(s) for s in mcp_scopes()]
    mark.assert_awaited_once_with(CLIENT_ID, 600)


@pytest.mark.asyncio
async def test_chatgpts_client_is_stored_with_only_the_grant_types_served_here(
    monkeypatch: pytest.MonkeyPatch,
):
    """Its document adds jwt-bearer, which the token endpoint doesn't
    support, so the client is stored without it rather than refused."""
    _patch_lookup(
        monkeypatch,
        enabled=True,
        stored=None,
        fetched=(ClientMetadataDocument(**CHATGPT_DOCUMENT), 600),
    )
    save = AsyncMock(return_value=oauth_app(None, CHATGPT_CLIENT_ID))
    monkeypatch.setattr(oauth_client_metadata, "save_metadata_document_client", save)
    monkeypatch.setattr(oauth_client_metadata, "mark_fresh", AsyncMock())

    await find_metadata_document_client(CHATGPT_CLIENT_ID, USER)

    save.assert_awaited_once()
    assert save.await_args is not None
    saved = save.await_args.kwargs
    assert saved["name"] == "ChatGPT"
    assert saved["redirect_uris"] == CHATGPT_DOCUMENT["redirect_uris"]
    assert saved["grant_types"] == ["authorization_code", "refresh_token"]


@pytest.mark.asyncio
async def test_a_document_outside_the_policy_stores_nothing(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_lookup(
        monkeypatch,
        enabled=True,
        stored=None,
        fetched=(
            metadata_document(token_endpoint_auth_method="client_secret_basic"),
            600,
        ),
    )
    save = AsyncMock()
    monkeypatch.setattr(oauth_client_metadata, "save_metadata_document_client", save)

    with pytest.raises(ClientMetadataError):
        await find_metadata_document_client(CLIENT_ID, USER)
    save.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [False, True])
async def test_only_a_client_id_no_row_has_yet_counts_against_the_user(
    monkeypatch: pytest.MonkeyPatch, stored: bool
):
    """A new client ID costs a fetch and can leave a row behind, as a
    registration does. Fetching a stored one again waits on its age."""
    _patch_lookup(
        monkeypatch,
        enabled=True,
        stored=oauth_app(owner_id=None) if stored else None,
        fetched=(metadata_document(), 600),
    )
    count = AsyncMock()
    monkeypatch.setattr(oauth_client_metadata, "_count_new_client", count)
    monkeypatch.setattr(
        oauth_client_metadata, "save_metadata_document_client", AsyncMock()
    )
    monkeypatch.setattr(oauth_client_metadata, "mark_fresh", AsyncMock())

    await find_metadata_document_client(CLIENT_ID, USER)

    assert count.await_args_list == ([] if stored else [((USER, CLIENT_ID),)])


@pytest.mark.asyncio
@pytest.mark.parametrize("client_id", [VERIFIED_CLIENT_ID, CLIENT_ID])
async def test_a_used_up_shared_limit_still_lets_a_verified_hosts_client_in(
    monkeypatch: pytest.MonkeyPatch, client_id: str
):
    """About 50 accounts can use up the shared limit on new clients for the
    hour. A new client on a verified host is still fetched and stored, and
    counted against its user; any other new client gets the limit's 429."""
    fetch = _patch_lookup(
        monkeypatch,
        enabled=True,
        stored=None,
        fetched=(
            metadata_document(
                client_id=client_id, redirect_uris=["http://localhost/callback"]
            ),
            600,
        ),
    )
    monkeypatch.setattr(oauth_client_metadata, "_count_new_client", COUNT_NEW_CLIENT)
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_verified_client_hosts",
        ["claude.ai", "chatgpt.com"],
    )
    per_user = SimpleNamespace(check=AsyncMock(return_value=object()))
    used_up = HTTPException(status_code=429, detail="Rate limit exceeded")
    overall = SimpleNamespace(check=AsyncMock(side_effect=used_up))
    monkeypatch.setattr(oauth_client_metadata, "_per_user_limiter", per_user)
    monkeypatch.setattr(oauth_client_metadata, "_overall_limiter", overall)
    save = AsyncMock(return_value=oauth_app(owner_id=None, client_id=client_id))
    monkeypatch.setattr(oauth_client_metadata, "save_metadata_document_client", save)
    monkeypatch.setattr(oauth_client_metadata, "mark_fresh", AsyncMock())

    if client_id == VERIFIED_CLIENT_ID:
        app = await find_metadata_document_client(client_id, USER)
        assert app is not None and app.client_id == client_id
        fetch.assert_awaited_once_with(client_id)
    else:
        with pytest.raises(HTTPException) as error:
            await find_metadata_document_client(client_id, USER)
        assert error.value.status_code == 429
        fetch.assert_not_awaited()
        save.assert_not_awaited()
    per_user.check.assert_awaited_once_with(USER)


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize(
    "refusal, fetched, reason",
    [
        (
            ClientMetadataError("the document answered HTTP 404"),
            None,
            "the document answered HTTP 404",
        ),
        (
            None,
            (metadata_document(token_endpoint_auth_method="client_secret_basic"), 600),
            "only public clients can use one",
        ),
    ],
)
async def test_a_refusal_stands_for_a_while(
    monkeypatch: pytest.MonkeyPatch,
    stored: bool,
    refusal: Optional[ClientMetadataError],
    fetched: Optional[tuple[ClientMetadataDocument, int]],
    reason: str,
):
    """A document that breaks the rules, or a host that refuses it, isn't
    fetched again for each request until the refusal runs out."""
    fetch = _patch_lookup(
        monkeypatch,
        enabled=True,
        stored=oauth_app(owner_id=None) if stored else None,
        fetched=fetched,
    )
    fetch.side_effect = refusal
    remember = AsyncMock()
    monkeypatch.setattr(oauth_client_metadata, "remember_refusal", remember)

    with pytest.raises(ClientMetadataError):
        await find_metadata_document_client(CLIENT_ID, USER)

    remember.assert_awaited_once()
    client_id, remembered, seconds = remember.await_args.args
    assert (client_id, seconds) == (CLIENT_ID, oauth_client_metadata.MIN_CACHE_SECONDS)
    assert remembered.startswith(reason)


@pytest.mark.asyncio
async def test_a_remembered_refusal_is_given_without_fetching_or_counting(
    monkeypatch: pytest.MonkeyPatch,
):
    """Even over a stored copy marked fresh while the host was down, as a
    lookup at the same time can leave it."""
    fetch = _patch_lookup(
        monkeypatch, enabled=True, stored=oauth_app(owner_id=None), fresh=True
    )
    monkeypatch.setattr(
        oauth_client_metadata,
        "recent_refusal",
        AsyncMock(return_value="the document answered HTTP 404"),
    )
    count = AsyncMock()
    monkeypatch.setattr(oauth_client_metadata, "_count_new_client", count)

    with pytest.raises(ClientMetadataError, match="answered HTTP 404"):
        await find_metadata_document_client(CLIENT_ID, USER)

    fetch.assert_not_awaited()
    count.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_stored_document_stands_in_while_its_host_is_down(
    monkeypatch: pytest.MonkeyPatch,
):
    """A brief outage at the client's host doesn't stop its users signing in,
    and sign-ins don't wait on the host again for a while."""
    stored = oauth_app(owner_id=None)
    fetch = _patch_lookup(monkeypatch, enabled=True, stored=stored)
    fetch.side_effect = DocumentUnreachable("the host timed out")
    mark = AsyncMock()
    monkeypatch.setattr(oauth_client_metadata, "mark_fresh", mark)
    remember = AsyncMock()
    monkeypatch.setattr(oauth_client_metadata, "remember_refusal", remember)

    assert await find_metadata_document_client(CLIENT_ID, USER) is stored
    mark.assert_awaited_once_with(CLIENT_ID, oauth_client_metadata.MIN_CACHE_SECONDS)
    # A host that's down hasn't refused anything.
    remember.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_new_clients_host_that_is_down_is_remembered_for_a_minute(
    monkeypatch: pytest.MonkeyPatch,
):
    """Its retries meanwhile get the same answer without counting against
    the new-client limits or waiting on the host again."""
    fetch = _patch_lookup(monkeypatch, enabled=True, stored=None)
    fetch.side_effect = DocumentUnreachable("the host timed out")
    remember = AsyncMock()
    monkeypatch.setattr(oauth_client_metadata, "remember_refusal", remember)

    with pytest.raises(ClientMetadataError, match="timed out"):
        await find_metadata_document_client(CLIENT_ID, USER)

    remember.assert_awaited_once_with(
        CLIENT_ID, "the host timed out", oauth_client_metadata.UNREACHABLE_SECONDS
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored, failure",
    [
        (False, DocumentUnreachable("the host timed out")),
        (True, ClientMetadataError("the document answered HTTP 404")),
    ],
)
async def test_any_other_failed_fetch_is_refused(
    monkeypatch: pytest.MonkeyPatch, stored: bool, failure: ClientMetadataError
):
    """With no stored copy nothing can stand in, and a host that refuses has
    withdrawn the document or changed it."""
    fetch = _patch_lookup(
        monkeypatch, enabled=True, stored=oauth_app(owner_id=None) if stored else None
    )
    fetch.side_effect = failure

    with pytest.raises(ClientMetadataError):
        await find_metadata_document_client(CLIENT_ID, USER)


def _patch_lookup(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    stored: Optional[OAuthApplicationInfo],
    fresh: bool = False,
    fetched: Optional[tuple[ClientMetadataDocument, int]] = None,
) -> AsyncMock:
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_client_id_metadata_documents",
        enabled,
    )
    monkeypatch.setattr(
        oauth_client_metadata, "get_oauth_application", AsyncMock(return_value=stored)
    )
    monkeypatch.setattr(
        oauth_client_metadata, "still_fresh", AsyncMock(return_value=fresh)
    )
    monkeypatch.setattr(
        oauth_client_metadata, "recent_refusal", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(oauth_client_metadata, "remember_refusal", AsyncMock())
    fetch = AsyncMock(return_value=fetched)
    monkeypatch.setattr(oauth_client_metadata, "_fetch", fetch)
    monkeypatch.setattr(oauth_client_metadata, "_count_new_client", AsyncMock())
    return fetch
