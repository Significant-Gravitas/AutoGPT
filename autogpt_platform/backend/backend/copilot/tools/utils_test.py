"""Tests for chat tools utility functions."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.blocks.http import SendAuthenticatedWebRequestBlock
from backend.copilot.credential_selection import CredentialPin, set_turn_credential_pins
from backend.copilot.tools.helpers import unattended_missing_credentials_error
from backend.copilot.tools.utils import (
    find_matching_credential,
    get_or_create_library_agent,
)
from backend.data.model import CredentialsFieldInfo, HostScopedCredentials


def _make_regular_field() -> CredentialsFieldInfo:
    return CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["github"],
            "credentials_types": ["api_key"],
            "is_auto_credential": False,
        },
        by_alias=True,
    )


def test_build_missing_credentials_excludes_auto_creds():
    """
    build_missing_credentials_from_graph() should use regular_credentials_inputs
    and thus exclude auto_credentials from the "missing" set.
    """
    from backend.copilot.tools.utils import build_missing_credentials_from_graph

    regular_field = _make_regular_field()

    mock_graph = MagicMock()
    # regular_credentials_inputs should only return the non-auto field
    mock_graph.regular_credentials_inputs = {
        "github_api_key": (regular_field, {("node-1", "credentials")}, True),
    }

    result = build_missing_credentials_from_graph(mock_graph, matched_credentials=None)

    # Should include the regular credential
    assert "github_api_key" in result
    # Should NOT include the auto_credential (not in regular_credentials_inputs)
    assert "google_oauth2" not in result


@pytest.mark.asyncio
async def test_match_user_credentials_excludes_auto_creds():
    """
    match_user_credentials_to_graph() should use regular_credentials_inputs
    and thus exclude auto_credentials from matching.
    """
    from backend.copilot.tools.utils import match_user_credentials_to_graph

    regular_field = _make_regular_field()

    mock_graph = MagicMock()
    mock_graph.id = "test-graph"
    # regular_credentials_inputs returns only non-auto fields
    mock_graph.regular_credentials_inputs = {
        "github_api_key": (regular_field, {("node-1", "credentials")}, True),
    }

    # Mock the credentials manager to return no credentials
    with patch(
        "backend.copilot.tools.utils.IntegrationCredentialsManager"
    ) as MockCredsMgr:
        mock_store = AsyncMock()
        mock_store.get_all_creds.return_value = []
        MockCredsMgr.return_value.store = mock_store
        MockCredsMgr.return_value.scoped.return_value = MockCredsMgr.return_value

        matched, missing = await match_user_credentials_to_graph(
            user_id="test-user", graph=mock_graph
        )

    # No credentials available, so github should be missing
    assert len(matched) == 0
    assert len(missing) == 1
    assert "github_api_key" in missing[0]


_SECRET = "sk-live-SHOULD-NOT-APPEAR"


@pytest.mark.parametrize(
    "raw, expected",
    [
        (
            "GET https://api.example.com/me?api_key=sk-live-abc failed",
            "GET https://api.example.com/me failed",
        ),
        ("Authorization: Bearer sk-live-abc rejected", "[redacted] rejected"),
        ("bad token=sk-live-abc", "bad [redacted]"),
        ("password: hunter2", "[redacted]"),
        ("HTTP 401 Error:\n  Unauthorized", "HTTP 401 Error: Unauthorized"),
        # The rejection reason is the point of the card, so prose that merely
        # mentions a secret-ish word must survive intact.
        ("Invalid API key provided.", "Invalid API key provided."),
        ("The token has expired; reconnect.", "The token has expired; reconnect."),
        ("Your basic plan does not allow this", "Your basic plan does not allow this"),
    ],
)
def test_sanitize_provider_message_drops_secrets(raw: str, expected: str):
    from backend.copilot.tools.utils import sanitize_provider_message

    assert sanitize_provider_message(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        f"api_key={_SECRET}",
        f'{{"api_key": "{_SECRET}"}}',
        f'{{"api_key":"{_SECRET}"}}',
        f'{{"access_token": "{_SECRET}"}}',
        f"{{'refresh_token': '{_SECRET}'}}",
        f'headers={{"X-Api-Key": "{_SECRET}"}}',
        f"Authorization: Bearer {_SECRET}",
        f"Authorization: Basic {_SECRET}",
        f"Authorization: Token {_SECRET}",
        f'{{"authorization": "Bearer {_SECRET}"}}',
        # An OAuth token endpoint's error can quote these back.
        f"client_secret={_SECRET}",
        f'{{"client_secret": "{_SECRET}"}}',
        f'{{"id_token": "{_SECRET}"}}',
        # A provider can echo its own JSON back inside a JSON string, where
        # every quote arrives escaped.
        f'{{"error": "headers: {{\\"Authorization\\": \\"Basic {_SECRET}\\"}}"}}',
        f'{{"error": "{{\\"api_key\\": \\"{_SECRET}\\"}}"}}',
        f'{{"error": "{{\\"password\\": \\"{_SECRET}\\"}}"}}',
        # A quoted value with spaces: the whole value goes, not its first word.
        # The secret sits after that word, so a match that stops at the space
        # leaves it standing.
        f'{{"password": "correct horse {_SECRET}"}}',
        f"{{'password': 'correct horse {_SECRET}'}}",
        f'{{"error": "{{\\"password\\": \\"correct horse {_SECRET}\\"}}"}}',
        # An escaped quote inside the value: the branch runs past it, or the
        # match ends there and the rest of the secret stands.
        f'{{"api_key": "ab\\"{_SECRET}"}}',
    ],
)
def test_sanitize_provider_message_leaves_no_secret(raw: str):
    """Asserts on the secret, not on "[redacted]" — the Authorization shapes
    substituted the scheme and left the token standing next to the marker."""
    from backend.copilot.tools.utils import sanitize_provider_message

    assert _SECRET not in sanitize_provider_message(raw)


def test_sanitize_provider_message_is_bounded():
    from backend.copilot.tools.utils import sanitize_provider_message

    out = sanitize_provider_message("x" * 500, max_chars=50)
    assert out == "x" * 50 + "…"


def test_sanitize_provider_message_returns_promptly_on_a_huge_reply():
    """A reply arrives as large as the transport allows, and the URL pattern
    walks it quadratically: 256 KiB took 38 s before the input was cut."""
    import threading

    from backend.copilot.tools.utils import sanitize_provider_message

    text = "http://" * (256 * 1024 // 7)
    done = threading.Event()

    def run():
        sanitize_provider_message(text, max_chars=300)
        done.set()

    threading.Thread(target=run, daemon=True).start()
    assert done.wait(15), "sanitize_provider_message did not return within 15 s"


def test_credential_rejection_status_reads_through_the_cause_chain():
    """Blocks wrap the provider's error, so only ``__cause__`` still has it."""
    from backend.copilot.tools.utils import credential_rejection_status
    from backend.util.exceptions import BlockUnknownError
    from backend.util.request import HTTPClientError

    try:
        try:
            raise HTTPClientError("Unauthorized", 401)
        except HTTPClientError as inner:
            raise BlockUnknownError("failed", "Block", "block-id") from inner
    except BlockUnknownError as wrapped:
        assert credential_rejection_status(wrapped) == 401


@pytest.mark.parametrize(
    "exc, expected",
    [
        (type("Aiohttp", (Exception,), {"status": 401})(), 401),
        # A 403 is a scope decision or a WAF, not a rejected credential.
        (type("Forbidden", (Exception,), {"status_code": 403})(), None),
        (
            type(
                "Requests",
                (Exception,),
                {"response": type("R", (), {"status_code": 401})()},
            )(),
            401,
        ),
        (type("ServerErr", (Exception,), {"status_code": 500})(), None),
        (ValueError("no status anywhere"), None),
    ],
)
def test_credential_rejection_status_only_matches_rejections(exc, expected):
    from backend.copilot.tools.utils import credential_rejection_status

    assert credential_rejection_status(exc) == expected


async def test_a_block_run_in_an_expert_session_uses_only_a_granted_credential():
    matched, missing = await _resolve_for("expert-a", ["granted-cred"])
    assert matched["credentials"].id == "granted-cred"
    assert missing == []


async def test_an_ungranted_credential_surfaces_as_missing_not_as_a_match():
    matched, missing = await _resolve_for("expert-a", [])
    assert matched == {}
    assert len(missing) == 1


async def test_a_plain_session_keeps_every_account_credential():
    matched, _ = await _resolve_for(None, [])
    assert matched["credentials"].id == "ungranted-cred"


def _host_cred(cred_id: str) -> HostScopedCredentials:
    return HostScopedCredentials(
        id=cred_id,
        provider="http",
        host="api.example.com",
        headers={"Authorization": SecretStr("Bearer token")},
        title=cred_id,
    )


async def _resolve_for(expert_id: str | None, allowed: list[str]):
    """Resolve an authenticated-request block against two account credentials
    for the same host, only one of which the expert has been granted."""
    from backend.copilot.tools.helpers import resolve_block_credentials

    experts = MagicMock()
    # Saved in the account's own workspace, whose credentials it reads.
    experts.resolve_private_expert_tenancy = AsyncMock(return_value=(None, None))
    experts.seeded_expert_credential_ids = AsyncMock(return_value=allowed)
    with (
        patch(
            "backend.copilot.tools.utils.IntegrationCredentialsManager"
        ) as MockCredsMgr,
        patch("backend.data.db_accessors.experts_db", return_value=experts),
    ):
        # The organization-scoped manager and store are the ones stubbed.
        MockCredsMgr.return_value.scoped.return_value = MockCredsMgr.return_value
        MockCredsMgr.return_value.store = AsyncMock()
        MockCredsMgr.return_value.store.scoped = MagicMock(
            return_value=MockCredsMgr.return_value.store
        )
        MockCredsMgr.return_value.store.get_all_creds.return_value = [
            _host_cred("ungranted-cred"),
            _host_cred("granted-cred"),
        ]
        return await resolve_block_credentials(
            "test-user",
            SendAuthenticatedWebRequestBlock(),
            {"url": "https://api.example.com/v1/data"},
            expert_id,
        )


def _key_cred(cred_id: str, provider: str = "github"):
    from backend.data.model import APIKeyCredentials

    return APIKeyCredentials(
        id=cred_id, provider=provider, title=cred_id, api_key=SecretStr("k")
    )


def _find(creds, selected=None, *, ask=False, field=None):
    from backend.copilot.tools.utils import find_matching_credential

    return find_matching_credential(
        creds, field or _make_regular_field(), selected, ask_when_ambiguous=ask
    )


def test_the_credential_the_user_picked_wins():
    creds = [_key_cred("work"), _key_cred("personal")]
    picked = _find(creds, {"github": "personal"}, ask=True)
    assert picked is not None and picked.id == "personal"


def test_http_hosts_keep_their_own_account_picks():
    credentials = [
        HostScopedCredentials(id=f"{host}-{account}", provider="http", host=host)
        for host in ("api.linear.app", "api.github.com")
        for account in ("work", "personal")
    ]
    selected = {
        "http:api.linear.app": "api.linear.app-work",
        "http:api.github.com": "api.github.com-personal",
    }
    for host, account in (("api.linear.app", "work"), ("api.github.com", "personal")):
        field = CredentialsFieldInfo.model_validate(
            {
                "credentials_provider": ["http"],
                "credentials_types": ["host_scoped"],
                "discriminator_values": [f"https://{host}/v1"],
            },
            by_alias=True,
        )
        picked = find_matching_credential(
            credentials, field, selected, ask_when_ambiguous=True
        )
        assert picked is not None and picked.id == f"{host}-{account}"


def test_a_chat_tool_asks_rather_than_choosing_between_two_accounts():
    # None surfaces as a missing credential, which is the card with a picker.
    assert _find([_key_cred("work"), _key_cred("personal")], ask=True) is None


def test_a_single_credential_needs_no_pick():
    picked = _find([_key_cred("only")], ask=True)
    assert picked is not None and picked.id == "only"


def test_a_pick_that_no_longer_fits_is_ignored_not_trusted():
    # Deleted, or for another provider: fall back to asking, never to a guess.
    creds = [_key_cred("work"), _key_cred("personal")]
    assert _find(creds, {"github": "deleted-id"}, ask=True) is None
    assert _find(creds, {"slack": "work"}, ask=True) is None


def test_callers_that_cannot_ask_keep_the_first_fit():
    # Schedules and expert setup have nobody to ask; their behaviour is unchanged.
    picked = _find([_key_cred("work"), _key_cred("personal")])
    assert picked is not None and picked.id == "work"


def test_a_system_credential_is_used_when_the_user_has_none_of_their_own():
    from backend.integrations.credentials_store import openai_credentials

    field = CredentialsFieldInfo.model_validate(
        {"credentials_provider": ["openai"], "credentials_types": ["api_key"]},
        by_alias=True,
    )
    assert _find([openai_credentials], ask=True, field=field) is openai_credentials
    own = _key_cred("own-openai", provider="openai")
    assert _find([own, openai_credentials], ask=True, field=field) is own


def _exa_field() -> CredentialsFieldInfo:
    return CredentialsFieldInfo.model_validate(
        {"credentials_provider": ["exa"], "credentials_types": ["api_key"]},
        by_alias=True,
    )


@pytest.mark.parametrize("ask", [True, False], ids=["watched", "unattended"])
def test_a_refused_sdk_default_is_never_picked_over_the_system_credential(ask):
    # get_all_creds lists the system credential first and the SDK default
    # after it. exa-default can't run (Exa isn't a runnable SDK default
    # provider), so the system credential must be picked, watched or not.
    from backend.integrations.credentials_store import exa_credentials

    exa_default = _key_cred("exa-default", provider="exa")
    picked = _find([exa_credentials, exa_default], ask=ask, field=_exa_field())
    assert picked is exa_credentials
    assert _find([exa_default], ask=ask, field=_exa_field()) is None


def test_a_refused_sdk_default_does_not_stop_the_users_own_key_being_used():
    own = _key_cred("own-exa", provider="exa")
    exa_default = _key_cred("exa-default", provider="exa")
    assert _find([own, exa_default], ask=True, field=_exa_field()) is own
    assert _find([exa_default, own], field=_exa_field()) is own


@pytest.mark.parametrize("ask", [True, False], ids=["watched", "unattended"])
def test_a_runnable_sdk_default_still_counts_as_a_usable_credential(ask):
    field = CredentialsFieldInfo.model_validate(
        {"credentials_provider": ["tavily"], "credentials_types": ["api_key"]},
        by_alias=True,
    )
    tavily_default = _key_cred("tavily-default", provider="tavily")
    assert _find([tavily_default], ask=ask, field=field) is tavily_default


@pytest.mark.parametrize("ask", [True, False], ids=["watched", "unattended"])
def test_an_expired_key_never_shadows_a_valid_one(ask):
    # #16234: an expired key stored first must not be picked by a scheduled
    # turn (only to be refused) or offered as a second account to choose from.
    expired = _key_cred("expired")
    expired.expires_at = 1_000_000_000  # 2001
    valid = _key_cred("valid")

    assert _find([expired, valid], ask=ask) is valid
    # Alone it fits nothing, so the user is asked to connect a key.
    assert _find([expired], ask=ask) is None


@pytest.mark.parametrize("ask", [True, False], ids=["watched", "unattended"])
def test_an_expired_key_the_user_picked_is_kept_not_swapped(ask):
    # A pick never moves to another account: the run refuses the expired key
    # and says so, rather than quietly running on a different one.
    expired = _key_cred("expired")
    expired.expires_at = 1_000_000_000  # 2001
    valid = _key_cred("valid")

    assert _find([valid, expired], {"github": "expired"}, ask=ask) is expired
    assert _find([expired, valid], {"github": "valid"}, ask=ask) is valid


# ---------------------------------------------------------------------------
# A scheduled turn keeps to the account its schedule pinned (SECRT-2804)
# ---------------------------------------------------------------------------


def _github_oauth(cred_id: str, scopes: list[str]):
    from backend.data.model import OAuth2Credentials

    return OAuth2Credentials(
        id=cred_id,
        provider="github",
        title=cred_id,
        access_token=SecretStr("t"),
        scopes=scopes,
    )


async def _match_with_pins(saved: list, requirements: dict, pins: dict):
    """Match in a turn fired by a schedule with *pins*, as its own task so the
    pins stay inside it."""
    import asyncio

    from backend.copilot.credential_selection import set_turn_credential_pins
    from backend.copilot.tools.utils import match_credentials_to_requirements

    async def turn():
        set_turn_credential_pins(pins)
        with (
            patch(
                "backend.copilot.tools.utils.IntegrationCredentialsManager"
            ) as creds_mgr,
            patch(
                "backend.copilot.credential_selection.get_redis_async",
                AsyncMock(return_value=MagicMock(hgetall=AsyncMock(return_value={}))),
            ),
        ):
            # The organization-scoped manager is the one stubbed.
            creds_mgr.return_value.scoped.return_value = creds_mgr.return_value
            creds_mgr.return_value.store = AsyncMock()
            creds_mgr.return_value.store.get_all_creds.return_value = saved
            return await match_credentials_to_requirements(
                "test-user", requirements, session_id="s1"
            )

    return await asyncio.create_task(turn())


async def test_a_pinned_account_without_the_scope_does_not_switch_accounts():
    # The schedule runs on "work". A step needing `repo` must not quietly run
    # on "personal", which has it: that is the switch the pin exists to stop.
    from backend.copilot.credential_selection import CredentialPin

    field = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["github"],
            "credentials_types": ["oauth2"],
            "credentials_scopes": ["repo"],
        },
        by_alias=True,
    )
    matched, missing = await _match_with_pins(
        [_github_oauth("personal", ["repo"]), _github_oauth("work", ["read:user"])],
        {"credentials": field},
        {"github": CredentialPin(id="work", title="Work")},
    )
    assert matched == {}
    assert len(missing) == 1


async def test_a_pin_for_one_host_leaves_the_credentials_for_other_hosts():
    from backend.copilot.credential_selection import CredentialPin

    other_host = HostScopedCredentials(
        id="other-host",
        provider="http",
        host="api.other.com",
        headers={"Authorization": SecretStr("Bearer token")},
        title="other-host",
    )
    field = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["http"],
            "credentials_types": ["host_scoped"],
            "discriminator": "url",
            "discriminator_values": ["https://api.other.com/v1"],
        },
        by_alias=True,
    )
    matched, _ = await _match_with_pins(
        [_host_cred("example-host"), other_host],
        {"credentials": field},
        {"http": CredentialPin(id="example-host", title="example-host")},
    )
    assert matched["credentials"].id == "other-host"


async def test_a_deleted_host_pin_never_switches_to_another_key():
    field = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["http"],
            "credentials_types": ["host_scoped"],
            "discriminator_values": ["https://api.linear.app/graphql"],
        },
        by_alias=True,
    )
    matched, missing = await _match_with_pins(
        [HostScopedCredentials(id="personal", provider="http", host="api.linear.app")],
        {"credentials": field},
        {"http:api.linear.app": CredentialPin(id="deleted-work")},
    )
    assert matched == {}
    assert len(missing) == 1


@pytest.mark.parametrize(
    "host, expected",
    [
        ("api.linear.app", "pinned_credential_missing"),
        ("api.github.com", "missing_credentials"),
    ],
)
async def test_a_missing_host_account_names_only_its_own_pin(host, expected):
    async def turn():
        set_turn_credential_pins(
            {
                "http:api.linear.app": CredentialPin(
                    id="deleted-work", title="Linear work"
                )
            }
        )
        with patch(
            "backend.copilot.tools.helpers.get_user_credentials",
            AsyncMock(return_value=[]),
        ):
            return await unattended_missing_credentials_error(
                "HTTP request",
                {
                    "credentials": {
                        "provider": "http",
                        "types": ["host_scoped"],
                        "discriminator_values": [f"https://{host}/v1"],
                    }
                },
                "s1",
                "test-user",
                None,
            )

    result = await asyncio.create_task(turn())
    assert result.error == expected
    assert ("Linear work" in result.message) is (host == "api.linear.app")
    assert result.details == {"provider": "http"}


async def test_the_error_names_a_pinned_account_that_cannot_do_the_step():
    import asyncio

    from backend.copilot.credential_selection import (
        CredentialPin,
        set_turn_credential_pins,
    )
    from backend.copilot.tools.helpers import unattended_missing_credentials_error

    async def turn():
        set_turn_credential_pins({"github": CredentialPin(id="work", title="Work")})
        with patch(
            "backend.copilot.tools.helpers.get_user_credentials",
            AsyncMock(return_value=[_github_oauth("work", ["read:user"])]),
        ):
            return await unattended_missing_credentials_error(
                "Block 'Create PR'",
                {"credentials": {"provider": "github", "types": ["oauth2"]}},
                "s1",
                "test-user",
                None,
            )

    result = await asyncio.create_task(turn())
    assert result.error == "pinned_credential_unusable"
    assert "'Work'" in result.message
    assert "did not switch" in result.message
    # What a scheduled chat's failure streak keys on and Reconnect opens.
    assert result.details == {"provider": "github"}


async def test_a_pin_for_one_host_is_not_blamed_for_a_step_on_another():
    # A host pin never filters another host's credentials (see keep_to_pins),
    # so a step on a host with none failed for want of one, as it would
    # unpinned. Naming the pinned account would send the user to fix the wrong
    # credential.
    import asyncio

    from backend.copilot.credential_selection import (
        CredentialPin,
        set_turn_credential_pins,
    )
    from backend.copilot.tools.helpers import unattended_missing_credentials_error

    async def turn():
        set_turn_credential_pins(
            {"http": CredentialPin(id="example-host", title="example-host")}
        )
        with (
            patch(
                "backend.copilot.tools.helpers.get_user_credentials",
                AsyncMock(return_value=[_host_cred("example-host")]),
            ),
            patch(
                "backend.copilot.tools.helpers.ungranted_credential_hint",
                AsyncMock(return_value=""),
            ),
        ):
            return await unattended_missing_credentials_error(
                "Block 'Send Web Request'",
                {"credentials": {"provider": "http", "types": ["host_scoped"]}},
                "s1",
                "test-user",
                None,
            )

    result = await asyncio.create_task(turn())
    assert result.error == "missing_credentials"
    assert "has no http credential" in result.message
    assert "example-host" not in result.message


@pytest.mark.asyncio
async def test_a_library_entry_in_another_organization_is_not_reused():
    """Running a marketplace agent over the External API reuses the user's
    entry for it only in the key's organization and team. Library entries are
    per scope, so another organization's entry is left alone and the agent
    gets its own entry in this one."""
    lib = MagicMock()
    lib.get_library_agent_by_graph_id = AsyncMock(
        return_value=MagicMock(organization_id="org-b", team_id="team-b")
    )
    created = MagicMock(organization_id="org-a", team_id="team-a")
    lib.create_library_agent = AsyncMock(return_value=[created])

    with patch("backend.copilot.tools.utils.library_db", return_value=lib):
        result = await get_or_create_library_agent(
            MagicMock(id="graph-1"), "user-1", "org-a", "team-a"
        )

    assert result is created
    create = lib.create_library_agent.await_args.kwargs
    assert (create["organization_id"], create["team_id"]) == ("org-a", "team-a")
