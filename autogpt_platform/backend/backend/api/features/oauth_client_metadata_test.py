"""Clients that identify themselves with a Client ID Metadata Document: which
client IDs are documents, which documents are used, and how one is fetched
from whatever URL the person starting a sign-in names."""

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from prisma.enums import APIKeyPermission

from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.features import (
    oauth_client_metadata,
    oauth_client_policy,
    oauth_registration,
)
from backend.api.features.oauth_client_metadata import (
    ClientMetadataDocument,
    ClientMetadataError,
    DocumentUnreachable,
    client_host,
    find_metadata_document_client,
    is_metadata_document_client_id,
    is_verified_client_host,
    open_client_refusal,
)
from backend.data.auth.oauth import OAuthApplicationInfo
from backend.util.request import UnresolvableHostError

CLIENT_ID = "https://agents.example/oauth/client.json"
USER = "user-1"
CALLBACK = "https://agents.example/oauth/callback"


def _document_from(**members: Any) -> ClientMetadataDocument:
    base: dict[str, Any] = {"client_id": CLIENT_ID, "redirect_uris": [CALLBACK]}
    return ClientMetadataDocument(**{**base, **members})


@pytest.mark.parametrize(
    "client_id",
    [
        "https://claude.ai/oauth/claude-code-client-metadata",
        "https://chatgpt.com/oauth/client.json",
        "https://agents.example/client?version=2",
    ],
)
def test_an_https_url_with_a_path_is_a_metadata_document_client_id(client_id: str):
    assert is_metadata_document_client_id(client_id)


@pytest.mark.parametrize(
    "client_id",
    [
        "agpt_client_abc123",
        "http://agents.example/client.json",
        "https://agents.example",
        "https://agents.example/",
        "https://agents.example/client.json#me",
        "https://user:pass@agents.example/client.json",
        "https://agents.example/oauth/../client.json",
        "https:///client.json",
        # Spellings of a host the blocklist would miss.
        "https://agents.example./client.json",
        "https://%61gents.example/client.json",
        # Read one way by urlsplit and another by the fetch.
        "https://evil.example\\.claude.ai/client.json",
        "https://agents.example/\\claude.ai/client.json",
        "https://agents.example/client .json",
        "https://agents.example/client\x00.json",
    ],
)
def test_anything_else_is_not_a_metadata_document_client_id(client_id: str):
    assert not is_metadata_document_client_id(client_id)


def test_a_document_that_describes_a_public_client_is_used():
    assert oauth_client_metadata._document_problem(_document(), CLIENT_ID) is None


@pytest.mark.parametrize(
    "members",
    [
        # Fetched from one URL, it can't name another client.
        {"client_id": "https://agents.example/other.json"},
        {"token_endpoint_auth_method": "private_key_jwt"},
        {"grant_types": ["client_credentials"]},
        {"response_types": ["token"]},
        {"redirect_uris": ["javascript:alert(document.domain)"]},
        {"redirect_uris": ["http://evil.example/callback"]},
        # Its host is the site a name it claims must be on.
        {"client_name": "Claude"},
    ],
)
def test_a_document_outside_the_policy_is_refused(members: dict[str, Any]):
    problem = oauth_client_metadata._document_problem(_document(**members), CLIENT_ID)
    assert problem is not None


def test_a_name_on_its_own_site_is_accepted():
    claude = "https://claude.ai/oauth/claude-code-client-metadata"
    document = _document(
        client_id=claude,
        client_name="Claude Code",
        redirect_uris=["http://localhost/callback", "http://127.0.0.1/callback"],
    )
    assert oauth_client_metadata._document_problem(document, claude) is None


@pytest.mark.asyncio
async def test_no_document_is_fetched_while_the_setting_is_off(
    monkeypatch: pytest.MonkeyPatch,
):
    stored = _app(owner_id=None)
    fetch = _patch_lookup(monkeypatch, enabled=False, stored=stored)

    assert await find_metadata_document_client(CLIENT_ID, USER) is stored
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_app_registered_under_the_url_comes_first(
    monkeypatch: pytest.MonkeyPatch,
):
    """MCP's order: a client the server already knows is used as it is."""
    owned = _app(owner_id="owner")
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
    stored = _app(owner_id=None)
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
        stored=_app(owner_id=None) if stored else None,
        fetched=(_document(client_name="Agents"), 600),
    )
    save = AsyncMock(return_value=_app(owner_id=None))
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
async def test_a_document_outside_the_policy_stores_nothing(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_lookup(
        monkeypatch,
        enabled=True,
        stored=None,
        fetched=(_document(token_endpoint_auth_method="client_secret_basic"), 600),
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
        stored=_app(owner_id=None) if stored else None,
        fetched=(_document(), 600),
    )
    count = AsyncMock()
    monkeypatch.setattr(oauth_client_metadata, "_count_new_client", count)
    monkeypatch.setattr(
        oauth_client_metadata, "save_metadata_document_client", AsyncMock()
    )
    monkeypatch.setattr(oauth_client_metadata, "mark_fresh", AsyncMock())

    await find_metadata_document_client(CLIENT_ID, USER)

    assert count.await_args_list == ([] if stored else [((USER,),)])


@pytest.mark.asyncio
async def test_a_new_client_counts_against_the_user_and_everyone(
    monkeypatch: pytest.MonkeyPatch,
):
    per_user = SimpleNamespace(check=AsyncMock(return_value=object()))
    overall = SimpleNamespace(check=AsyncMock(return_value=object()))
    monkeypatch.setattr(oauth_client_metadata, "_per_user_limiter", per_user)
    monkeypatch.setattr(oauth_client_metadata, "_overall_limiter", overall)

    await oauth_client_metadata._count_new_client(USER)

    per_user.check.assert_awaited_once_with(USER)
    overall.check.assert_awaited_once_with("all")


@pytest.mark.asyncio
@pytest.mark.parametrize("uncounted", ["_per_user_limiter", "_overall_limiter"])
async def test_a_new_client_that_cant_be_counted_is_refused(
    monkeypatch: pytest.MonkeyPatch, uncounted: str
):
    """The limiter lets a request through when Redis fails, and here each one
    costs a fetch and can leave a row behind."""
    for name in ("_per_user_limiter", "_overall_limiter"):
        state = None if name == uncounted else object()
        limiter = SimpleNamespace(check=AsyncMock(return_value=state))
        monkeypatch.setattr(oauth_client_metadata, name, limiter)

    with pytest.raises(HTTPException) as error:
        await oauth_client_metadata._count_new_client(USER)

    assert error.value.status_code == 503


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
            (_document_from(token_endpoint_auth_method="client_secret_basic"), 600),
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
        stored=_app(owner_id=None) if stored else None,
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
        monkeypatch, enabled=True, stored=_app(owner_id=None), fresh=True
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
    stored = _app(owner_id=None)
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
        monkeypatch, enabled=True, stored=_app(owner_id=None) if stored else None
    )
    fetch.side_effect = failure

    with pytest.raises(ClientMetadataError):
        await find_metadata_document_client(CLIENT_ID, USER)


@pytest.mark.asyncio
async def test_a_fetch_that_outlasts_its_time_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
):
    """Requests' own timeout doesn't cover looking the host up, so the whole
    fetch has one, and a stored copy can stand in when it runs out."""

    class _SlowRequests(_FakeRequests):
        async def get(self, url: str, **kwargs: Any) -> SimpleNamespace:
            await asyncio.sleep(30)
            return self.response

    fake = _SlowRequests(_response(200, _document().model_dump_json().encode()))
    monkeypatch.setattr(oauth_client_metadata, "Requests", fake)
    monkeypatch.setattr(oauth_client_metadata, "FETCH_TIMEOUT_SECONDS", 0.05)

    with pytest.raises(DocumentUnreachable):
        await oauth_client_metadata._fetch(CLIENT_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_id",
    ["https://127.0.0.1/client.json", "https://localhost/client.json"],
)
async def test_a_document_on_a_private_address_is_never_fetched(client_id: str):
    """The URL comes from whoever starts a sign-in, so this server must not
    reach its own network for them."""
    with pytest.raises(ClientMetadataError) as error:
        await oauth_client_metadata._fetch(client_id)

    # Refused by the address check, not by a connection that failed.
    assert "blocked or private IP address" in str(error.value.__cause__)
    assert not isinstance(error.value, DocumentUnreachable)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, failure, unreachable",
    [
        (503, None, True),
        (200, TimeoutError(), True),
        (200, UnresolvableHostError("Unable to resolve IP address"), True),
        (404, None, False),
        (200, ValueError("the document is larger than 10000 bytes"), False),
    ],
)
async def test_only_a_host_that_failed_to_answer_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    failure: Optional[Exception],
    unreachable: bool,
):
    """A timeout or a server error may pass; a refusal, or an answer this
    server won't read, means the document can't be used."""
    fake = _FakeRequests(_response(status, b"{}"), failure=failure)
    monkeypatch.setattr(oauth_client_metadata, "Requests", fake)

    with pytest.raises(ClientMetadataError) as error:
        await oauth_client_metadata._fetch(CLIENT_ID)

    assert isinstance(error.value, DocumentUnreachable) is unreachable


@pytest.mark.asyncio
async def test_the_fetch_trusts_no_host_and_follows_no_redirect(
    monkeypatch: pytest.MonkeyPatch,
):
    # A valid document, so only the status refuses it.
    body = _document().model_dump_json().encode()
    fake = _FakeRequests(
        _response(302, body, {"Location": "https://elsewhere.example"})
    )
    monkeypatch.setattr(oauth_client_metadata, "Requests", fake)

    with pytest.raises(ClientMetadataError):
        await oauth_client_metadata._fetch(CLIENT_ID)

    assert fake.built["trusted_origins"] == []
    assert fake.calls[0][1]["allow_redirects"] is False


@pytest.mark.asyncio
async def test_a_fetched_document_comes_with_how_long_to_reuse_it(
    monkeypatch: pytest.MonkeyPatch,
):
    body = _document(client_name="Agents").model_dump_json().encode()
    fake = _FakeRequests(_response(200, body, {"Cache-Control": "max-age=900"}))
    monkeypatch.setattr(oauth_client_metadata, "Requests", fake)

    document, seconds = await oauth_client_metadata._fetch(CLIENT_ID)

    assert document.client_name == "Agents"
    assert seconds == 900


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body", [b"not json", json.dumps({"client_id": CLIENT_ID}).encode()]
)
async def test_a_document_that_isnt_one_is_refused(
    monkeypatch: pytest.MonkeyPatch, body: bytes
):
    monkeypatch.setattr(
        oauth_client_metadata, "Requests", _FakeRequests(_response(200, body))
    )

    with pytest.raises(ClientMetadataError):
        await oauth_client_metadata._fetch(CLIENT_ID)


@pytest.mark.parametrize(
    "cache_control, seconds",
    [
        ("max-age=900", 900),
        ("", 300),
        ("no-store", 300),
        ("max-age=10", 300),
        ("public, max-age=999999999", 86_400),
    ],
)
def test_a_document_is_reused_for_its_max_age_within_bounds(
    cache_control: str, seconds: int
):
    assert oauth_client_metadata._cache_seconds(cache_control) == seconds


@pytest.mark.parametrize(
    "client_id, documents, registration, refused",
    [
        (CLIENT_ID, True, False, False),
        (CLIENT_ID, False, True, True),
        ("agpt_client_abc", False, True, False),
        ("agpt_client_abc", True, False, True),
    ],
)
def test_an_app_with_no_owner_stops_with_the_setting_for_its_kind(
    monkeypatch: pytest.MonkeyPatch,
    client_id: str,
    documents: bool,
    registration: bool,
    refused: bool,
):
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_client_id_metadata_documents",
        documents,
    )
    monkeypatch.setattr(
        oauth_registration.settings.config,
        "oauth_dynamic_client_registration",
        registration,
    )

    refusal = open_client_refusal(_app(owner_id=None, client_id=client_id))

    assert (refusal is not None) == refused
    assert open_client_refusal(_app(owner_id="owner", client_id=client_id)) is None


@pytest.mark.parametrize(
    "host, verified",
    [
        ("claude.ai", True),
        ("api.claude.ai", True),
        ("chatgpt.com", True),
        ("notclaude.ai", False),
        ("agents.example", False),
    ],
)
def test_only_listed_hosts_are_verified(
    monkeypatch: pytest.MonkeyPatch, host: str, verified: bool
):
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_verified_client_hosts",
        ["claude.ai", "chatgpt.com"],
    )

    assert is_verified_client_host(host) == verified


def test_an_app_with_an_owner_has_no_client_host_whatever_its_id():
    """Only a client a document identifies is shown by its host."""
    assert client_host(_app(owner_id=None)) == "agents.example"
    assert client_host(_app(owner_id="owner")) is None


def _document(**members: Any) -> ClientMetadataDocument:
    return ClientMetadataDocument(
        **{"client_id": CLIENT_ID, "redirect_uris": [CALLBACK], **members}
    )


def _app(owner_id: Optional[str], client_id: str = CLIENT_ID) -> OAuthApplicationInfo:
    now = datetime.now(UTC)
    return OAuthApplicationInfo(
        id="app-1",
        name="Agents",
        client_id=client_id,
        redirect_uris=[CALLBACK],
        grant_types=["authorization_code", "refresh_token"],
        scopes=[APIKeyPermission.READ_LIBRARY],
        owner_id=owner_id,
        is_active=True,
        is_public=True,
        created_at=now,
        updated_at=now,
    )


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


def _response(
    status: int, content: bytes, headers: Optional[dict[str, str]] = None
) -> SimpleNamespace:
    return SimpleNamespace(status=status, content=content, headers=headers or {})


class _FakeRequests:
    """Stands in for the SSRF-checked client: records how it was made and used."""

    def __init__(
        self, response: SimpleNamespace, failure: Optional[Exception] = None
    ) -> None:
        self.response = response
        self.failure = failure
        self.built: dict[str, Any] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, **kwargs: Any) -> "_FakeRequests":
        self.built = kwargs
        return self

    async def get(self, url: str, **kwargs: Any) -> SimpleNamespace:
        self.calls.append((url, kwargs))
        if self.failure:
            raise self.failure
        return self.response
