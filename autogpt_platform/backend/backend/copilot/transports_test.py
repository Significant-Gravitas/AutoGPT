"""Chat transport discovery and the connection a user made their default."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_mock
from pydantic import SecretStr

from backend.copilot import transports
from backend.copilot.transports import (
    DefaultChatRoute,
    InvalidDefaultChatRoute,
    get_chat_transports,
    resolve_default_chat_route,
    save_default_chat_route,
)
from backend.data.model import APIKeyCredentials, OAuth2Credentials
from backend.integrations.codex.auth_bundle import (
    CodexAuthBundleV1,
    CodexAuthTokensV1,
    encode_provider_state,
)
from backend.util.settings import BehaveAs

USER_ID = "3e53486c-cf57-477e-ba2a-cb02dc828e1a"
VALID_CODEX_PROVIDER_STATE = encode_provider_state(
    CodexAuthBundleV1(
        tokens=CodexAuthTokensV1(
            id_token=SecretStr("id-token"),
            access_token=SecretStr("access-token"),
            refresh_token=SecretStr("refresh-token"),
        ),
        codex_runtime_version="0.144.4",
    )
)


def _codex_credentials(credential_id: str = "cred-codex") -> OAuth2Credentials:
    return OAuth2Credentials(
        id=credential_id,
        provider="codex",
        access_token=SecretStr("access"),
        refresh_token=SecretStr("refresh"),
        scopes=[],
        refresh_strategy="provider_runtime",
        provider_state=SecretStr(VALID_CODEX_PROVIDER_STATE),
        provider_state_version=1,
    )


def _microsoft_credentials(
    credential_id: str = "cred-microsoft",
) -> OAuth2Credentials:
    from backend.integrations.oauth.microsoft_365_copilot import (
        Microsoft365CopilotDeviceAuthHandler,
    )

    return OAuth2Credentials(
        id=credential_id,
        provider="microsoft_365_copilot",
        access_token=SecretStr("access"),
        refresh_token=SecretStr("refresh"),
        scopes=Microsoft365CopilotDeviceAuthHandler.CHAT_SCOPES,
    )


@pytest.fixture(autouse=True)
def transport_env(mocker: pytest_mock.MockerFixture):
    """Hosted deployment, entitled user, no connections, nothing saved."""
    mocker.patch.object(transports.settings.config, "behave_as", BehaveAs.CLOUD)
    mocker.patch.object(
        transports,
        "has_codex_access_for_discovery",
        new=AsyncMock(return_value=True),
    )
    mocker.patch.object(
        transports.credentials_manager.store,
        "get_creds_by_provider",
        new=AsyncMock(return_value=[]),
    )
    mocker.patch.object(
        transports,
        "user_db",
        return_value=MagicMock(
            get_user_default_chat_route=AsyncMock(return_value=(None, None))
        ),
    )
    mocker.patch.object(transports, "set_user_default_chat_route", new=AsyncMock())


def _connect(*credential_ids: str) -> None:
    transports.credentials_manager.store.get_creds_by_provider.return_value = [
        _codex_credentials(credential_id) for credential_id in credential_ids
    ]


def _saved(auth_provider: str | None, credential_id: str | None = None) -> None:
    transports.user_db().get_user_default_chat_route.return_value = (
        auth_provider,
        credential_id,
    )


def _self_hosted_without_deployment(mocker: pytest_mock.MockerFixture) -> None:
    mocker.patch.object(transports.settings.config, "behave_as", BehaveAs.LOCAL)
    chat_config = MagicMock()
    chat_config.test_mode = False
    chat_config.use_claude_code_subscription = False
    chat_config.main_client_credentials = (None, "https://api.anthropic.com/v1/")
    mocker.patch.object(transports, "config", chat_config)


def _default_of(transport_list) -> tuple[str, str | None] | None:
    default = next((t for t in transport_list if t.default), None)
    return None if default is None else (default.auth_provider, default.credential_id)


# ─── which transport comes back marked default ─────────────────────────


@pytest.mark.asyncio
async def test_nothing_saved_keeps_the_server_pick() -> None:
    _connect("cred-codex")

    assert _default_of(await get_chat_transports(USER_ID)) == ("platform", None)


@pytest.mark.asyncio
async def test_saved_choice_beats_the_server_pick() -> None:
    _connect("cred-codex")
    _saved("codex", "cred-codex")

    assert _default_of(await get_chat_transports(USER_ID)) == ("codex", "cred-codex")


@pytest.mark.asyncio
async def test_the_connections_and_the_saved_default_are_read_side_by_side() -> None:
    """Each read is a database round trip a new chat waits on: no read waits
    for another to finish. Read one after another, the first never would."""
    started = 0
    all_started = asyncio.Event()

    async def read() -> None:
        nonlocal started
        started += 1
        if started == 3:
            all_started.set()
        await all_started.wait()

    async def connections(_user_id: str, provider: str):
        # The Microsoft lookup reads the shared connection, then the legacy
        # Copilot one: only its first read is one of the three.
        await read()
        if provider == "codex":
            return [_codex_credentials()]
        if provider == "microsoft_365_copilot":
            return [_microsoft_credentials()]
        return []

    async def saved_default(_user_id: str):
        await read()
        return ("codex", "cred-codex")

    transports.credentials_manager.store.get_creds_by_provider.side_effect = connections
    transports.user_db().get_user_default_chat_route.side_effect = saved_default

    found = await asyncio.wait_for(get_chat_transports(USER_ID), timeout=5)

    assert [(t.auth_provider, t.credential_id) for t in found] == [
        ("platform", None),
        ("codex", "cred-codex"),
        ("microsoft_365_copilot", "cred-microsoft"),
    ]
    assert _default_of(found) == ("codex", "cred-codex")


@pytest.mark.parametrize("broken", ["codex", "microsoft_365_copilot", "saved default"])
@pytest.mark.asyncio
async def test_a_read_that_fails_fails_the_list(broken: str) -> None:
    """Taken for "no connections", a failed read would hide an account or move
    the user's default without a word."""

    async def connections(_user_id: str, provider: str):
        if provider == broken:
            raise RuntimeError(f"{broken} read failed")
        return [
            _codex_credentials() if provider == "codex" else _microsoft_credentials()
        ]

    async def saved_default(_user_id: str):
        if broken == "saved default":
            raise RuntimeError(f"{broken} read failed")
        return ("microsoft_365_copilot", "cred-microsoft")

    transports.credentials_manager.store.get_creds_by_provider.side_effect = connections
    transports.user_db().get_user_default_chat_route.side_effect = saved_default

    with pytest.raises(RuntimeError, match=f"{broken} read failed"):
        await get_chat_transports(USER_ID)


@pytest.mark.asyncio
async def test_failed_reads_raise_in_order_once_every_read_has_ended() -> None:
    """The Microsoft read fails first, the ChatGPT read after it, and the saved
    default is still being read. The list fails with the ChatGPT error, the
    same one whichever read finishes first, and only after the saved default's
    read has ended: no read is left running once the list has answered."""
    microsoft_failed = asyncio.Event()
    codex_failed = asyncio.Event()
    saved_default_read_ended = False

    async def connections(_user_id: str, provider: str):
        if provider == "codex":
            await microsoft_failed.wait()
            codex_failed.set()
            raise RuntimeError("codex read failed")
        microsoft_failed.set()
        raise RuntimeError("microsoft read failed")

    async def saved_default(_user_id: str):
        nonlocal saved_default_read_ended
        await codex_failed.wait()
        await asyncio.sleep(0)
        saved_default_read_ended = True
        return (None, None)

    transports.credentials_manager.store.get_creds_by_provider.side_effect = connections
    transports.user_db().get_user_default_chat_route.side_effect = saved_default

    with pytest.raises(RuntimeError, match="codex read failed"):
        await asyncio.wait_for(get_chat_transports(USER_ID), timeout=5)
    assert saved_default_read_ended


@pytest.mark.asyncio
async def test_microsoft_365_copilot_is_a_secretless_user_connection() -> None:
    transports.credentials_manager.store.get_creds_by_provider.side_effect = (
        lambda _user_id, provider: (
            [_microsoft_credentials()] if provider == "microsoft_365_copilot" else []
        )
    )
    _saved("microsoft_365_copilot", "cred-microsoft")

    transport_list = await get_chat_transports(USER_ID)

    microsoft = next(
        transport
        for transport in transport_list
        if transport.auth_provider == "microsoft_365_copilot"
    )
    assert microsoft.credential_id == "cred-microsoft"
    assert microsoft.label == "Microsoft 365 Copilot"
    assert microsoft.default is True


@pytest.mark.asyncio
async def test_a_microsoft_work_connection_offers_copilot_without_a_second_sign_in() -> (
    None
):
    def connection(account_type: str, credential_id: str) -> OAuth2Credentials:
        credentials = _microsoft_credentials(credential_id)
        credentials.provider = "microsoft"
        credentials.metadata["microsoft_identity"] = {
            "tenant_id": "tenant",
            "account_id": credential_id,
            "account_type": account_type,
        }
        return credentials

    transports.credentials_manager.store.get_creds_by_provider.side_effect = (
        lambda _user_id, provider: (
            [connection("work", "work"), connection("personal", "personal")]
            if provider == "microsoft"
            else []
        )
    )

    transport_list = await get_chat_transports(USER_ID)

    assert [
        transport.credential_id
        for transport in transport_list
        if transport.auth_provider == "microsoft_365_copilot"
    ] == ["work"]


@pytest.mark.asyncio
async def test_linking_microsoft_preserves_the_existing_self_host_chatgpt_default(
    mocker: pytest_mock.MockerFixture,
) -> None:
    _self_hosted_without_deployment(mocker)
    transports.credentials_manager.store.get_creds_by_provider.side_effect = (
        lambda _user_id, provider: (
            [_codex_credentials()]
            if provider == "codex"
            else (
                [_microsoft_credentials()]
                if provider == "microsoft_365_copilot"
                else []
            )
        )
    )

    assert _default_of(await get_chat_transports(USER_ID)) == (
        "codex",
        "cred-codex",
    )


@pytest.mark.asyncio
async def test_exactly_one_transport_is_ever_default() -> None:
    _connect("cred-a", "cred-b")
    _saved("codex", "cred-b")

    transport_list = await get_chat_transports(USER_ID)

    assert [t.default for t in transport_list].count(True) == 1


@pytest.mark.asyncio
async def test_saved_choice_names_the_account_not_just_the_provider() -> None:
    _connect("cred-a", "cred-b")
    _saved("codex", "cred-b")

    assert _default_of(await get_chat_transports(USER_ID)) == ("codex", "cred-b")


# ─── healing, when the saved choice can't be honoured ──────────────────


@pytest.mark.asyncio
async def test_disconnected_account_heals_to_the_server_pick() -> None:
    _connect("cred-other")
    _saved("codex", "cred-gone")

    assert _default_of(await get_chat_transports(USER_ID)) == ("platform", None)


@pytest.mark.asyncio
async def test_lost_entitlement_heals_to_the_server_pick() -> None:
    _connect("cred-codex")
    _saved("codex", "cred-codex")
    transports.has_codex_access_for_discovery.return_value = False

    assert _default_of(await get_chat_transports(USER_ID)) == ("platform", None)


@pytest.mark.asyncio
async def test_healing_lands_on_the_remaining_connection_when_there_is_no_platform(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Self-host has no platform route to fall back to.

    Healing to ``platform`` would strand exactly the users who have no
    platform credentials — so it heals to whatever the server would have
    picked on its own, which here is the one connection that still exists.
    """
    _self_hosted_without_deployment(mocker)
    _connect("cred-other")
    _saved("codex", "cred-gone")

    assert _default_of(await get_chat_transports(USER_ID)) == ("codex", "cred-other")


@pytest.mark.asyncio
async def test_the_saved_row_survives_a_heal() -> None:
    _connect()
    _saved("codex", "cred-gone")

    await get_chat_transports(USER_ID)

    transports.set_user_default_chat_route.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_provider_this_version_does_not_know_reads_as_automatic() -> None:
    _connect("cred-codex")
    _saved("github_copilot", "cred-gh")

    assert _default_of(await get_chat_transports(USER_ID)) == ("platform", None)


# ─── resolve_default_chat_route: the unrouted callers ──────────────────


@pytest.mark.asyncio
async def test_unrouted_callers_get_the_saved_choice() -> None:
    _connect("cred-codex")
    _saved("codex", "cred-codex")

    assert await resolve_default_chat_route(USER_ID) == ("codex", "cred-codex")


@pytest.mark.asyncio
async def test_unrouted_callers_fall_back_to_platform_when_nothing_resolves(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Two connections and no platform route is a question, not an answer.

    The HTTP path answers it with a 409 and asks the user. A Discord message
    has nobody to ask, so it keeps the behaviour it had before the setting
    existed rather than failing.
    """
    _self_hosted_without_deployment(mocker)
    _connect("cred-a", "cred-b")

    assert await resolve_default_chat_route(USER_ID) == ("platform", None)


@pytest.mark.asyncio
async def test_unrouted_callers_survive_a_broken_lookup(
    mocker: pytest_mock.MockerFixture,
) -> None:
    mocker.patch.object(
        transports,
        "get_chat_transports",
        new=AsyncMock(side_effect=RuntimeError("credential store down")),
    )

    assert await resolve_default_chat_route(USER_ID) == ("platform", None)


# ─── saving ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_saving_persists_and_returns_the_new_default() -> None:
    _connect("cred-codex")

    transport_list = await save_default_chat_route(
        USER_ID, DefaultChatRoute(auth_provider="codex", credential_id="cred-codex")
    )

    transports.set_user_default_chat_route.assert_awaited_once_with(
        USER_ID, "codex", "cred-codex"
    )
    assert _default_of(transport_list) == ("codex", "cred-codex")


@pytest.mark.asyncio
async def test_clearing_hands_the_decision_back_to_the_server() -> None:
    _connect("cred-codex")
    _saved("codex", "cred-codex")

    transport_list = await save_default_chat_route(USER_ID, DefaultChatRoute())

    transports.set_user_default_chat_route.assert_awaited_once_with(USER_ID, None, None)
    # The stub still reports the old saved value, so asserting the refreshed
    # list would only prove the stub. The write is the contract here.
    assert transport_list is not None


@pytest.mark.asyncio
async def test_chatgpt_without_an_account_is_rejected() -> None:
    _connect("cred-codex")

    with pytest.raises(InvalidDefaultChatRoute) as error:
        await save_default_chat_route(USER_ID, DefaultChatRoute(auth_provider="codex"))

    assert error.value.detail == "codex_credential_required"
    transports.set_user_default_chat_route.assert_not_awaited()


@pytest.mark.asyncio
async def test_microsoft_copilot_without_an_account_is_rejected() -> None:
    with pytest.raises(InvalidDefaultChatRoute) as error:
        await save_default_chat_route(
            USER_ID,
            DefaultChatRoute(auth_provider="microsoft_365_copilot"),
        )

    assert error.value.detail == "microsoft_365_copilot_credential_required"
    transports.set_user_default_chat_route.assert_not_awaited()


@pytest.mark.asyncio
async def test_platform_with_an_account_is_rejected() -> None:
    with pytest.raises(InvalidDefaultChatRoute) as error:
        await save_default_chat_route(
            USER_ID,
            DefaultChatRoute(auth_provider="platform", credential_id="cred-codex"),
        )

    assert error.value.detail == "codex_credential_not_allowed"
    transports.set_user_default_chat_route.assert_not_awaited()


@pytest.mark.asyncio
async def test_clearing_while_naming_an_account_is_rejected() -> None:
    with pytest.raises(InvalidDefaultChatRoute) as error:
        await save_default_chat_route(
            USER_ID, DefaultChatRoute(credential_id="cred-codex")
        )

    assert error.value.detail == "codex_credential_not_allowed"
    transports.set_user_default_chat_route.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_account_the_user_does_not_own_is_rejected() -> None:
    _connect("cred-mine")

    with pytest.raises(InvalidDefaultChatRoute) as error:
        await save_default_chat_route(
            USER_ID,
            DefaultChatRoute(auth_provider="codex", credential_id="cred-someone-else"),
        )

    assert error.value.detail == "codex_credential_not_found"
    transports.set_user_default_chat_route.assert_not_awaited()


@pytest.mark.asyncio
async def test_chatgpt_is_not_saveable_without_the_entitlement() -> None:
    _connect("cred-codex")
    transports.has_codex_access_for_discovery.return_value = False

    with pytest.raises(InvalidDefaultChatRoute) as error:
        await save_default_chat_route(
            USER_ID,
            DefaultChatRoute(auth_provider="codex", credential_id="cred-codex"),
        )

    assert error.value.detail == "codex_credential_not_found"
    transports.set_user_default_chat_route.assert_not_awaited()


@pytest.mark.asyncio
async def test_platform_is_not_saveable_where_it_is_unavailable(
    mocker: pytest_mock.MockerFixture,
) -> None:
    _self_hosted_without_deployment(mocker)

    with pytest.raises(InvalidDefaultChatRoute) as error:
        await save_default_chat_route(
            USER_ID, DefaultChatRoute(auth_provider="platform")
        )

    assert error.value.detail == "chat_transport_not_configured"
    transports.set_user_default_chat_route.assert_not_awaited()


# ─── Microsoft 365 Copilot cannot run tools ─────────────────────────────


@pytest.mark.asyncio
async def test_unattended_callers_never_route_to_microsoft() -> None:
    transports.credentials_manager.store.get_creds_by_provider.side_effect = (
        lambda _user_id, provider: (
            [_microsoft_credentials()] if provider == "microsoft_365_copilot" else []
        )
    )
    _saved("microsoft_365_copilot", "cred-microsoft")

    # The saved default still shows for chats the user opens themselves...
    assert _default_of(await get_chat_transports(USER_ID)) == (
        "microsoft_365_copilot",
        "cred-microsoft",
    )
    # ...but a schedule, briefing or bot turn stays on a route that runs tools.
    assert await transports.resolve_default_chat_route(USER_ID) == (
        "platform",
        None,
    )


@pytest.mark.asyncio
async def test_expired_microsoft_token_without_refresh_is_not_listed() -> None:
    dead = _microsoft_credentials()
    dead.access_token_expires_at = 1
    dead.refresh_token = None
    transports.credentials_manager.store.get_creds_by_provider.side_effect = (
        lambda _user_id, provider: (
            [dead] if provider == "microsoft_365_copilot" else []
        )
    )

    assert not [
        transport
        for transport in await get_chat_transports(USER_ID)
        if transport.auth_provider == "microsoft_365_copilot"
    ]


# ─── a user's own xAI API key ──────────────────────────────────────────


def _xai_key(credential_id: str = "cred-xai", **overrides) -> APIKeyCredentials:
    return APIKeyCredentials(
        id=credential_id,
        provider="xai",
        api_key=SecretStr("xai-key"),
        title="My xAI key",
        **overrides,
    )


def _store(*credentials) -> None:
    async def by_provider(user_id: str, provider: str):
        return [c for c in credentials if c.provider == provider]

    transports.credentials_manager.store.get_creds_by_provider.side_effect = by_provider


@pytest.mark.asyncio
async def test_an_xai_key_is_a_transport_of_its_own() -> None:
    _store(_xai_key())

    xai = [t for t in await get_chat_transports(USER_ID) if t.auth_provider == "xai"]

    assert [(t.credential_id, t.label, t.available) for t in xai] == [
        ("cred-xai", "Grok", True)
    ]


@pytest.mark.asyncio
async def test_an_expired_xai_key_is_not_offered() -> None:
    _store(_xai_key(expires_at=1))

    providers = [t.auth_provider for t in await get_chat_transports(USER_ID)]

    assert providers == ["platform"]


@pytest.mark.asyncio
async def test_connecting_an_xai_key_leaves_the_platform_the_default() -> None:
    _store(_xai_key())

    assert _default_of(await get_chat_transports(USER_ID)) == ("platform", None)


@pytest.mark.asyncio
async def test_a_saved_xai_default_reaches_unattended_chats() -> None:
    _store(_xai_key())
    _saved("xai", "cred-xai")

    route = await transports.resolve_default_chat_route(USER_ID)

    assert route == ("xai", "cred-xai")


@pytest.mark.asyncio
async def test_an_xai_key_leaves_the_self_host_default_where_it_was(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """A key saved for workflows must not leave new chats with nothing picked."""
    _self_hosted_without_deployment(mocker)
    _store(_microsoft_credentials(), _xai_key())

    assert _default_of(await get_chat_transports(USER_ID)) == (
        "microsoft_365_copilot",
        _microsoft_credentials().id,
    )


@pytest.mark.asyncio
async def test_two_xai_keys_are_told_apart_by_their_names() -> None:
    """The person picks which key xAI bills, so each one has to be nameable."""
    _store(_xai_key(), _xai_key("cred-other").model_copy(update={"title": "Team"}))

    offered = await get_chat_transports(USER_ID)

    assert [t.label for t in offered if t.auth_provider == "xai"] == [
        "Grok (My xAI key)",
        "Grok (Team)",
    ]
