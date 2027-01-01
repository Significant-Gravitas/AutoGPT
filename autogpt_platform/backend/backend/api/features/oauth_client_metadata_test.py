"""Clients that identify themselves with a Client ID Metadata Document: which
client IDs are documents, which documents are used, the limits a new client
counts against, and the setting and hosts each kind of client answers to.
Finding the client is tested in oauth_client_metadata_lookup_test.py, and
fetching its document in oauth_client_metadata_fetch_test.py."""

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.api.features import (
    oauth_client_metadata,
    oauth_client_policy,
    oauth_registration,
)
from backend.api.features.oauth_client_metadata import (
    ClientMetadataDocument,
    client_host,
    is_metadata_document_client_id,
    is_self_registered,
    is_verified_client_host,
    is_verified_client_id,
    open_client_refusal,
    shown_identity,
)
from backend.api.features.oauth_client_metadata_test_helpers import (
    CHATGPT_CLIENT_ID,
    CHATGPT_DOCUMENT,
    CLIENT_ID,
    USER,
    VERIFIED_CLIENT_ID,
    metadata_document,
    oauth_app,
)
from backend.util.settings import Config

JWT_BEARER = "urn:ietf:params:oauth:grant-type:jwt-bearer"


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
        # Not a URL urlsplit can read.
        "https://[agents.example/client.json",
        # Another casing of the same URL, which would be another client.
        "https://Agents.Example/client.json",
        "HTTPS://agents.example/client.json",
        "https://[2001:DB8::1]/client.json",
        # Dot segments the fetch decodes and resolves to another path.
        "https://agents.example/victim/%2e%2e/attacker/client.json",
        "https://agents.example/victim/%2E%2E/attacker/client.json",
        "https://agents.example/victim/.%2e/client.json",
        "https://agents.example/%2e/client.json",
    ],
)
def test_anything_else_is_not_a_metadata_document_client_id(client_id: str):
    assert not is_metadata_document_client_id(client_id)


@pytest.mark.parametrize(
    "document, client_id",
    [
        (metadata_document(), CLIENT_ID),
        # It prefers private_key_jwt, which this server doesn't advertise, and
        # can also sign in with none.
        (ClientMetadataDocument(**CHATGPT_DOCUMENT), CHATGPT_CLIENT_ID),
        (metadata_document(grant_types=["authorization_code", JWT_BEARER]), CLIENT_ID),
    ],
    ids=["a public client", "ChatGPT's", "an unsupported grant type alongside"],
)
def test_a_document_that_describes_a_public_client_is_used(
    document: ClientMetadataDocument, client_id: str
):
    assert oauth_client_metadata._document_problem(document, client_id) is None


@pytest.mark.parametrize(
    "members",
    [
        # Fetched from one URL, it can't name another client.
        {"client_id": "https://agents.example/other.json"},
        # A client that can't sign in without a secret.
        {"token_endpoint_auth_method": "private_key_jwt"},
        {
            "token_endpoint_auth_method": "private_key_jwt",
            "token_endpoint_auth_methods_supported": ["private_key_jwt"],
        },
        {"grant_types": ["client_credentials"]},
        {"grant_types": ["refresh_token", JWT_BEARER]},
        {"response_types": ["token"]},
        {"redirect_uris": ["javascript:alert(document.domain)"]},
        {"redirect_uris": ["http://evil.example/callback"]},
        # Its host is the site a name it claims must be on.
        {"client_name": "Claude"},
    ],
)
def test_a_document_outside_the_policy_is_refused(members: dict[str, Any]):
    problem = oauth_client_metadata._document_problem(
        metadata_document(**members), CLIENT_ID
    )
    assert problem is not None


def test_a_name_too_long_to_show_gives_way_to_the_host():
    """The consent page shows the host instead, so the name claims nothing and
    the document is still used."""
    document = metadata_document(client_name="Claude " + "x" * 600)

    assert oauth_client_metadata._document_problem(document, CLIENT_ID) is None
    assert oauth_client_metadata._name(document, CLIENT_ID) == "agents.example"


def test_a_name_on_its_own_site_is_accepted():
    claude = "https://claude.ai/oauth/claude-code-client-metadata"
    document = metadata_document(
        client_id=claude,
        client_name="Claude Code",
        redirect_uris=["http://localhost/callback", "http://127.0.0.1/callback"],
    )
    assert oauth_client_metadata._document_problem(document, claude) is None


@pytest.mark.asyncio
async def test_a_new_client_counts_against_the_user_and_everyone(
    monkeypatch: pytest.MonkeyPatch,
):
    per_user = SimpleNamespace(check=AsyncMock(return_value=object()))
    overall = SimpleNamespace(check=AsyncMock(return_value=object()))
    monkeypatch.setattr(oauth_client_metadata, "_per_user_limiter", per_user)
    monkeypatch.setattr(oauth_client_metadata, "_overall_limiter", overall)

    await oauth_client_metadata._count_new_client(USER, CLIENT_ID)

    per_user.check.assert_awaited_once_with(USER)
    overall.check.assert_awaited_once_with("all")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_id, verified",
    [
        (VERIFIED_CLIENT_ID, True),
        ("https://api.claude.ai/oauth/client.json", True),
        # Names that only look like a verified host.
        ("https://claude.ai.attacker.example/oauth/client.json", False),
        ("https://notclaude.ai/oauth/client.json", False),
        # A listed document, and another path on its host.
        ("https://muse.ai/oauth/client.json", True),
        ("https://muse.ai/oauth/other.json", False),
    ],
)
async def test_a_new_verified_client_counts_only_against_its_user(
    monkeypatch: pytest.MonkeyPatch, client_id: str, verified: bool
):
    """Only its publisher can put a document there, so the shared limit isn't
    needed to bound the rows its clients leave, and accounts working together
    can't use it up to keep a verified client out."""
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_verified_client_hosts",
        ["claude.ai", "chatgpt.com"],
    )
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_verified_client_ids",
        ["https://muse.ai/oauth/client.json"],
    )
    per_user = SimpleNamespace(check=AsyncMock(return_value=object()))
    overall = SimpleNamespace(check=AsyncMock(return_value=object()))
    monkeypatch.setattr(oauth_client_metadata, "_per_user_limiter", per_user)
    monkeypatch.setattr(oauth_client_metadata, "_overall_limiter", overall)

    await oauth_client_metadata._count_new_client(USER, client_id)

    per_user.check.assert_awaited_once_with(USER)
    assert overall.check.await_args_list == ([] if verified else [(("all",),)])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_id, uncounted",
    [
        (CLIENT_ID, "_per_user_limiter"),
        (CLIENT_ID, "_overall_limiter"),
        (VERIFIED_CLIENT_ID, "_per_user_limiter"),
    ],
)
async def test_a_new_client_that_cant_be_counted_is_refused(
    monkeypatch: pytest.MonkeyPatch, client_id: str, uncounted: str
):
    """The limiter lets a request through when Redis fails, and here each one
    costs a fetch and can leave a row behind."""
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_verified_client_hosts",
        ["claude.ai", "chatgpt.com"],
    )
    for name in ("_per_user_limiter", "_overall_limiter"):
        state = None if name == uncounted else object()
        limiter = SimpleNamespace(check=AsyncMock(return_value=state))
        monkeypatch.setattr(oauth_client_metadata, name, limiter)

    with pytest.raises(HTTPException) as error:
        await oauth_client_metadata._count_new_client(USER, client_id)

    assert error.value.status_code == 503


def test_metadata_documents_are_on_unless_the_instance_turns_them_off():
    """Claude, ChatGPT and Claude Code sign in this way whenever a server
    offers it, so it's on wherever the MCP server is."""
    assert Config.model_fields["oauth_client_id_metadata_documents"].default is True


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

    refusal = open_client_refusal(oauth_app(owner_id=None, client_id=client_id))

    assert (refusal is not None) == refused
    assert open_client_refusal(oauth_app(owner_id="owner", client_id=client_id)) is None


@pytest.mark.parametrize(
    "local_pc_client_id, owner_id, client_id, self_registered",
    [
        ("autogpt-local-executor", "owner", "agpt_client_abc", False),
        ("autogpt-local-executor", None, "agpt_client_abc", True),
        ("autogpt-local-executor", None, CLIENT_ID, True),
        ("autogpt-local-executor", "owner", "autogpt-local-executor", False),
        # The app an install registers before any account exists.
        ("autogpt-local-executor", None, "autogpt-local-executor", False),
        ("my-executor", None, "autogpt-local-executor", True),
        # A document's URL is the document's, whatever the settings name.
        (CLIENT_ID, None, CLIENT_ID, True),
    ],
)
def test_an_app_with_no_owner_is_self_registered_unless_it_is_the_local_pc_app(
    monkeypatch: pytest.MonkeyPatch,
    local_pc_client_id: str,
    owner_id: str | None,
    client_id: str,
    self_registered: bool,
):
    monkeypatch.setenv("CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID", local_pc_client_id)

    app = oauth_app(owner_id=owner_id, client_id=client_id)

    assert is_self_registered(app) is self_registered


def test_the_local_pc_app_with_no_owner_signs_in_with_both_settings_off(
    monkeypatch: pytest.MonkeyPatch,
):
    """No client registered or described it, so neither setting is about it."""
    monkeypatch.setenv(
        "CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID", "autogpt-local-executor"
    )
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_client_id_metadata_documents",
        False,
    )
    monkeypatch.setattr(
        oauth_registration.settings.config, "oauth_dynamic_client_registration", False
    )

    local_pc = oauth_app(owner_id=None, client_id="autogpt-local-executor")
    registered = oauth_app(owner_id=None, client_id="agpt_client_abc")

    assert open_client_refusal(local_pc) is None
    assert open_client_refusal(registered) is not None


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


ANTIGRAVITY_DOCUMENT = "https://antigravity.google/oauth/client-metadata.json"
MUSE_DOCUMENT = "https://muse.ai/oauth/client.json"


@pytest.fixture
def default_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    """The verified hosts and client IDs an instance gets by default."""
    for name in ("oauth_verified_client_hosts", "oauth_verified_client_ids"):
        monkeypatch.setattr(
            oauth_client_metadata.settings.config,
            name,
            Config.model_fields[name].default,
        )


@pytest.mark.usefixtures("default_verification")
@pytest.mark.parametrize(
    "client_id, verified",
    [
        (ANTIGRAVITY_DOCUMENT, True),
        (MUSE_DOCUMENT, True),
        ("https://claude.ai/oauth/mcp-oauth-client-metadata", True),
        ("https://api.claude.ai/oauth/client.json", True),
        ("https://chatgpt.com/oauth/client.json", True),
        # Antigravity's and Muse's hosts aren't vouched for, only their
        # documents: anything else on them could be someone else's.
        ("https://muse.ai/oauth/other.json", False),
        ("https://platform.muse.ai/oauth/client-metadata.json", False),
        ("https://x.antigravity.google/oauth/client-metadata.json", False),
        (f"{ANTIGRAVITY_DOCUMENT}/", False),
        (f"{MUSE_DOCUMENT}?v=1", False),
        ("https://notmuse.ai/oauth/client.json", False),
    ],
)
def test_claude_chatgpt_antigravity_and_muse_are_verified_out_of_the_box(
    client_id: str, verified: bool
):
    assert is_verified_client_id(client_id) == verified


@pytest.mark.usefixtures("default_verification")
def test_only_claude_and_chatgpt_are_verified_host_wide_out_of_the_box():
    assert is_verified_client_host("claude.ai")
    assert is_verified_client_host("chatgpt.com")
    assert not is_verified_client_host("muse.ai")
    assert not is_verified_client_host("antigravity.google")


@pytest.mark.parametrize(
    "entry",
    [
        "http://muse.ai/oauth/client.json",
        "https://Muse.ai/oauth/client.json",
        "https://muse.ai:443/oauth/client.json",
        "https://user@muse.ai/oauth/client.json",
        "https://muse.ai/oauth/client.json?v=1",
        "https://muse.ai/oauth/client.json#top",
        "https://mu%73e.ai/oauth/client.json",
        "https://muse.ai/oauth/%63lient.json",
        "https://muse.ai/oauth/cli ent.json",
        "https://muse.ai./oauth/client.json",
        "https://127.1/oauth/client.json",
        "https://127.0.0.1/oauth/client.json",
        "https://127.0.0.0x1/oauth/client.json",
        "https://muse.0x1/oauth/client.json",
        "https://muse.ai",
        "muse.ai/oauth/client.json",
        # Client IDs that can't be a metadata document's.
        "https://muse.ai/",
        "https://muse.ai/oauth/../client.json",
        "https://muse.ai/oauth/./client.json",
        "https://muse.ai//oauth/client.json",
        "https://muse.ai/oauth//client.json",
        "https://muse.ai/" + "a" * 2_048,
        # A host name longer than DNS allows: four 63-letter labels.
        "https://" + ".".join(["a" * 63] * 4) + "/client.json",
    ],
)
def test_a_verified_client_id_no_client_could_send_is_refused_at_startup(
    monkeypatch: pytest.MonkeyPatch, entry: str
):
    # The environment outranks a .env file, which outranks Config's arguments.
    monkeypatch.setenv("OAUTH_VERIFIED_CLIENT_IDS", json.dumps([entry]))
    with pytest.raises(ValueError, match="oauth_verified_client_ids"):
        Config()


def test_the_default_verified_client_ids_are_accepted(
    monkeypatch: pytest.MonkeyPatch,
):
    default = Config.model_fields["oauth_verified_client_ids"].default
    monkeypatch.setenv("OAUTH_VERIFIED_CLIENT_IDS", json.dumps(default))

    assert Config().oauth_verified_client_ids == default
    assert all(is_metadata_document_client_id(url) for url in default)


def test_an_app_with_an_owner_has_no_client_host_whatever_its_id():
    """Only a client a document identifies is shown by its host."""
    assert client_host(oauth_app(owner_id=None)) == "agents.example"
    assert client_host(oauth_app(owner_id="owner")) is None


ANTIGRAVITY_CALLBACK = "https://antigravity.google.com/oauth/callback"
ANTIGRAVITY_OTHER_CALLBACK = "https://antigravity.google/oauth/remote-callback"


def test_a_document_client_listing_a_verified_callback_keeps_its_own_identity():
    """Only a registration is named after a verified client's callbacks: a
    metadata-document client is its document's, whatever it lists."""
    app = oauth_app(owner_id=None).model_copy(
        update={"redirect_uris": [ANTIGRAVITY_CALLBACK]}
    )

    identity = shown_identity(app, ANTIGRAVITY_CALLBACK)

    assert (identity.name, identity.host, identity.verified) == (
        "Agents",
        "agents.example",
        False,
    )


def test_without_a_redirect_uri_a_verified_registration_shows_its_first_callback(
    monkeypatch: pytest.MonkeyPatch,
):
    callbacks = [ANTIGRAVITY_CALLBACK, ANTIGRAVITY_OTHER_CALLBACK]
    monkeypatch.setattr(
        oauth_client_policy.settings.config,
        "oauth_verified_callback_clients",
        {"Google Antigravity": callbacks},
    )
    app = oauth_app(owner_id=None, client_id="agpt_client_abc").model_copy(
        update={"redirect_uris": callbacks}
    )

    identity = shown_identity(app, None)

    assert (identity.name, identity.host, identity.verified) == (
        "Google Antigravity",
        "antigravity.google.com",
        True,
    )
