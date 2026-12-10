import asyncio
import contextlib
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from pydantic import SecretStr

from backend.blocks.mcp.block import MCPToolBlock
from backend.copilot.rate_limit import UserPaywalledError
from backend.data.execution import ExecutionContext, NodeExecutionEntry
from backend.data.model import (
    APIKeyCredentials,
    Credentials,
    CredentialsFieldInfo,
    CredentialsMetaInput,
    HostScopedCredentials,
    NodeExecutionStats,
    OAuth2Credentials,
    UserPasswordCredentials,
)
from backend.executor.manager import execute_node
from backend.integrations.providers import ProviderName

CodexCredentialsInput = CredentialsMetaInput[
    Literal[ProviderName.CODEX], Literal["oauth2"]
]
MixedCredentialsInput = CredentialsMetaInput[
    Literal[ProviderName.OPENAI, ProviderName.CODEX],
    Literal["api_key", "oauth2"],
]
OpenAIKeyInput = CredentialsMetaInput[Literal[ProviderName.OPENAI], Literal["api_key"]]
SMTPLoginInput = CredentialsMetaInput[
    Literal[ProviderName.SMTP], Literal["user_password"]
]
HTTPHeadersInput = CredentialsMetaInput[
    Literal[ProviderName.HTTP], Literal["host_scoped"]
]
OPENAI_KEY = APIKeyCredentials(id="cred-1", provider="openai", api_key=SecretStr("k"))


def _processor(manager: MagicMock) -> SimpleNamespace:
    """The execution processor ``execute_node`` takes its credentials manager
    from; scoping that manager to the run's organization returns the stub."""
    manager.scoped = MagicMock(return_value=manager)
    return SimpleNamespace(creds_manager=manager)


def _lease(credentials):
    lease = MagicMock(credentials=credentials, is_active=True)
    lease.release = AsyncMock()
    lease.validate = AsyncMock()

    async def wait_for_failure():
        await asyncio.Event().wait()

    lease.wait_for_failure = wait_for_failure
    return lease


@pytest.mark.asyncio
async def test_execute_node_injects_and_releases_credential_lease():
    credentials = _codex_credentials("cred-1")
    lease = _lease(credentials)
    manager = MagicMock()
    manager.acquire_lease = AsyncMock(return_value=lease)
    captured: dict[str, object] = {}
    block = _block_with_credentials({"credentials": CodexCredentialsInput}, captured)

    outputs = [
        item
        async for item in execute_node(
            _node(block),
            _entry({"credentials": _credential_metadata("cred-1")}),
            _processor(manager),
        )
    ]

    assert outputs == [("response", "ok")]
    assert captured["credentials"] is credentials
    assert captured["credential_leases"] == {"credentials": lease}
    manager.acquire_lease.assert_awaited_once_with("user-1", "cred-1")
    lease.release.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("credentials_input", "credentials"),
    [
        (OpenAIKeyInput, OPENAI_KEY),
        (
            SMTPLoginInput,
            UserPasswordCredentials(
                id="cred-1",
                provider="smtp",
                username=SecretStr("user"),
                password=SecretStr("secret"),
            ),
        ),
        (
            HTTPHeadersInput,
            HostScopedCredentials(
                id="cred-1",
                provider="http",
                host="api.example.com",
                headers={"Authorization": SecretStr("Bearer secret")},
            ),
        ),
    ],
    ids=["api_key", "user_password", "host_scoped"],
)
async def test_credentials_that_never_refresh_run_without_a_lease(
    credentials_input: type[CredentialsMetaInput],
    credentials: Credentials,
):
    # Nothing refreshes these while a block runs, so a lease would protect
    # nothing; it would only make every other node on the same credential wait
    # for this one, an Orchestrator's own tool calls included.
    manager = MagicMock()
    manager.get = AsyncMock(return_value=credentials)
    manager.acquire_lease = AsyncMock()
    captured: dict[str, object] = {}
    block = _block_with_credentials({"credentials": credentials_input}, captured)

    outputs = [
        item
        async for item in execute_node(
            _node(block),
            _entry({"credentials": _metadata_of(credentials)}),
            _processor(manager),
        )
    ]

    assert outputs == [("response", "ok")]
    assert captured["credentials"] is credentials
    assert "credential_leases" not in captured
    manager.get.assert_awaited_once_with("user-1", "cred-1")
    manager.acquire_lease.assert_not_awaited()


@pytest.mark.asyncio
async def test_oauth_credential_labelled_as_an_api_key_is_refused():
    manager = MagicMock()
    manager.get = AsyncMock(return_value=_codex_credentials("cred-1"))
    manager.acquire_lease = AsyncMock()
    captured: dict[str, object] = {}
    block = _block_with_credentials({"credentials": MixedCredentialsInput}, captured)
    mislabelled = {**_credential_metadata("cred-1"), "type": "api_key"}

    with pytest.raises(ValueError, match="Credentials #cred-1 .* not found"):
        await anext(
            execute_node(
                _node(block),
                _entry({"credentials": mislabelled}),
                _processor(manager),
            )
        )

    manager.acquire_lease.assert_not_awaited()
    assert "credentials" not in captured


@pytest.mark.asyncio
@pytest.mark.parametrize("field_has_default", [False, True])
async def test_missing_api_key_fails_the_node_unless_the_field_has_a_default(
    field_has_default: bool,
):
    manager = MagicMock()
    manager.get = AsyncMock(return_value=None)
    captured: dict[str, object] = {}
    block = _block_with_credentials({"credentials": OpenAIKeyInput}, captured)
    block.input_schema.model_fields = {
        "credentials": SimpleNamespace(default={} if field_has_default else None)
    }
    run = execute_node(
        _node(block),
        _entry({"credentials": _metadata_of(OPENAI_KEY)}),
        _processor(manager),
    )

    if not field_has_default:
        with pytest.raises(ValueError, match="Credentials #cred-1 .* not found"):
            await anext(run)
        return
    assert [item async for item in run] == [("response", "ok")]
    assert captured["input_data"]["credentials"] is None
    assert "credentials" not in captured


@pytest.mark.asyncio
async def test_execute_node_releases_first_lease_when_second_acquisition_fails():
    first = _lease(_codex_credentials("cred-1"))
    manager = MagicMock()
    manager.acquire_lease = AsyncMock(
        side_effect=[first, RuntimeError("second acquisition failed")]
    )
    block = _block_with_credentials(
        {
            "first_credentials": CodexCredentialsInput,
            "second_credentials": CodexCredentialsInput,
        },
        {},
    )
    inputs = {
        "first_credentials": _credential_metadata("cred-1"),
        "second_credentials": _credential_metadata("cred-2"),
    }

    with pytest.raises(RuntimeError, match="second acquisition"):
        await anext(
            execute_node(
                _node(block),
                _entry(inputs),
                _processor(manager),
            )
        )

    first.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_reference_only_credential_is_validated_without_outer_lease():
    credentials = _codex_credentials("cred-1")
    manager = MagicMock()
    manager.get = AsyncMock(return_value=credentials)
    manager.acquire_lease = AsyncMock()
    captured: dict[str, Any] = {}
    block = _block_with_credentials(
        {"codex_credentials": CodexCredentialsInput},
        captured,
        reference_only_fields={"codex_credentials"},
    )
    metadata = _credential_metadata("cred-1")

    outputs = [
        item
        async for item in execute_node(
            _node(block),
            _entry({"codex_credentials": metadata}),
            _processor(manager),
        )
    ]

    assert outputs == [("response", "ok")]
    manager.get.assert_awaited_once_with("user-1", "cred-1")
    manager.acquire_lease.assert_not_awaited()
    assert captured["input_data"]["codex_credentials"] == metadata
    assert "codex_credentials" not in captured
    assert "credential_leases" not in captured


@pytest.mark.asyncio
async def test_owner_mode_revalidates_exact_grant_and_uses_owner_runtime_lease():
    credentials = _codex_credentials("owner-cred")
    lease = _lease(credentials)
    manager = MagicMock()
    manager.acquire_lease = AsyncMock(return_value=lease)
    captured: dict[str, object] = {}
    block = _block_with_credentials({"credentials": CodexCredentialsInput}, captured)
    owner_metadata = _credential_metadata("owner-cred")
    node = _node(block, input_default={"credentials": owner_metadata})
    context = ExecutionContext(
        credentials_owner_id="owner-1",
        credentials_grant_id="grant-1",
    )
    db_client = MagicMock()
    db_client.validate_execution_credentials_owner = AsyncMock(return_value=True)
    db_client.acquire_agent_graph_attachment_lease = AsyncMock(return_value="lease-1")
    db_client.is_agent_graph_attachment_lease_active = AsyncMock(return_value=True)
    db_client.release_agent_graph_attachment_lease = AsyncMock(return_value=True)

    with (
        patch("backend.executor.manager.get_db_async_client", return_value=db_client),
        patch("backend.executor.manager.enforce_codex_access", new=AsyncMock()),
    ):
        outputs = [
            item
            async for item in execute_node(
                node,
                _entry(
                    {"credentials": _credential_metadata("consumer-injected")},
                    execution_context=context,
                ),
                _processor(manager),
            )
        ]

    assert outputs == [("response", "ok")]
    db_client.validate_execution_credentials_owner.assert_awaited_once_with(
        user_id="user-1",
        graph_id="graph-1",
        graph_version=1,
        owner_user_id="owner-1",
        grant_id="grant-1",
    )
    manager.acquire_lease.assert_awaited_once_with("owner-1", "owner-cred")
    assert captured["credential_leases"] == {"credentials": lease}
    lease.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_persons_run_reads_a_shared_connection_through_its_owner():
    """A connection that isn't the person's own, which their team owns and
    they may use, is leased under the team's key once their own store has no
    such one, and its title stays out of the run's record."""
    lease = _lease(_codex_credentials("cred-1"))
    manager = MagicMock()
    manager.acquire_lease = AsyncMock(side_effect=[ValueError("not theirs"), lease])
    captured: dict[str, object] = {}
    block = _block_with_credentials({"credentials": CodexCredentialsInput}, captured)
    source = AsyncMock(return_value=(manager, "team:team-1"))
    metadata = {**_credential_metadata("cred-1"), "title": "Team sign-in"}

    with patch("backend.executor.run_credentials.shared_source", new=source):
        outputs = [
            item
            async for item in execute_node(
                _node(block),
                _entry(
                    {"credentials": metadata},
                    execution_context=ExecutionContext(organization_id="org-1"),
                ),
                _processor(manager),
            )
        ]

    assert outputs == [("response", "ok")]
    source.assert_awaited_once_with(manager, "user-1", "org-1", "cred-1")
    assert manager.acquire_lease.await_args_list == [
        call("user-1", "cred-1"),
        call("team:team-1", "cred-1"),
    ]
    assert captured["input_data"]["credentials"]["title"] is None


@pytest.mark.asyncio
async def test_a_persons_own_connection_needs_no_shared_lookup_and_keeps_its_title():
    """A person's own connection is read as before: no lookup among the
    team's and the organization's, so an outage there can't fail it, and its
    title stays in the run's record."""
    lease = _lease(_codex_credentials("cred-1"))
    manager = MagicMock()
    manager.acquire_lease = AsyncMock(return_value=lease)
    captured: dict[str, object] = {}
    block = _block_with_credentials({"credentials": CodexCredentialsInput}, captured)
    source = AsyncMock(side_effect=ConnectionError("the database manager is down"))
    metadata = {**_credential_metadata("cred-1"), "title": "My sign-in"}

    with patch("backend.executor.run_credentials.shared_source", new=source):
        outputs = [
            item
            async for item in execute_node(
                _node(block),
                _entry(
                    {"credentials": metadata},
                    execution_context=ExecutionContext(organization_id="org-1"),
                ),
                _processor(manager),
            )
        ]

    assert outputs == [("response", "ok")]
    source.assert_not_awaited()
    manager.acquire_lease.assert_awaited_once_with("user-1", "cred-1")
    assert captured["input_data"]["credentials"]["title"] == "My sign-in"


@pytest.mark.parametrize(
    "lookup_fails", [False, True], ids=["nothing shared matches", "lookup raised"]
)
@pytest.mark.asyncio
async def test_a_field_with_a_default_runs_without_only_when_nothing_shared_matches(
    lookup_fails: bool,
):
    """A field with a default, whose connection the person's own store
    lacks, runs without one when no team's or organization's connection they
    may use matches either. When that lookup raised, the node fails instead,
    as a failed read of their own store does: an outage doesn't quietly run
    the node without a connection they may have."""
    manager = MagicMock()
    manager.acquire_lease = AsyncMock(side_effect=ValueError("not theirs"))
    captured: dict[str, object] = {}
    block = _block_with_credentials({"credentials": CodexCredentialsInput}, captured)
    source = AsyncMock(
        return_value=None,
        side_effect=(
            ConnectionError("the database manager is down") if lookup_fails else None
        ),
    )
    run = execute_node(
        _node(block),
        _entry(
            {"credentials": _credential_metadata("cred-1")},
            execution_context=ExecutionContext(organization_id="org-1"),
        ),
        _processor(manager),
    )

    with patch("backend.executor.run_credentials.shared_source", new=source):
        if lookup_fails:
            with pytest.raises(ConnectionError):
                [item async for item in run]
            assert "input_data" not in captured
        else:
            assert [item async for item in run] == [("response", "ok")]
            assert captured["input_data"]["credentials"] is None

    source.assert_awaited_once_with(manager, "user-1", "org-1", "cred-1")


@pytest.mark.asyncio
async def test_a_reference_only_field_reads_a_shared_connection_through_its_owner():
    """A runtime-managed reference to a team's connection is read in the
    team's store once the person's own has no such one, as a leased one is,
    and its title stays out of the run's record."""
    credentials = _codex_credentials("cred-1")
    manager = MagicMock()
    manager.get = AsyncMock(side_effect=[None, credentials])
    captured: dict[str, object] = {}
    block = _block_with_credentials(
        {"credentials": CodexCredentialsInput},
        captured,
        reference_only_fields={"credentials"},
    )
    source = AsyncMock(return_value=(manager, "team:team-1"))

    with (
        patch("backend.executor.run_credentials.shared_source", new=source),
        patch("backend.executor.manager.enforce_codex_access", new=AsyncMock()),
    ):
        outputs = [
            item
            async for item in execute_node(
                _node(block),
                _entry(
                    {
                        "credentials": {
                            **_credential_metadata("cred-1"),
                            "title": "Team sign-in",
                        }
                    },
                    execution_context=ExecutionContext(organization_id="org-1"),
                ),
                _processor(manager),
            )
        ]

    assert outputs == [("response", "ok")]
    assert manager.get.await_args_list == [
        call("user-1", "cred-1"),
        call("team:team-1", "cred-1"),
    ]
    assert captured["input_data"]["credentials"]["title"] is None


@pytest.mark.asyncio
async def test_a_run_hands_its_organization_to_picker_credentials():
    """Picked sign-ins resolve in the run's organization, as its other
    credentials do."""
    manager = MagicMock()
    picker = AsyncMock(return_value=({}, []))

    with patch("backend.executor.manager.acquire_auto_credentials", new=picker):
        outputs = [
            item
            async for item in execute_node(
                _node(_block_with_credentials({}, {})),
                _entry({}, execution_context=ExecutionContext(organization_id="org-1")),
                _processor(manager),
            )
        ]

    assert outputs == [("response", "ok")]
    assert picker.await_args.kwargs["organization_id"] == "org-1"


@pytest.mark.asyncio
async def test_owner_mode_never_reads_a_shared_connection():
    """An OWNER-mode reference the owner's store lacks stays the owner's,
    even in an organization: it never falls back to a team's or the
    organization's connection."""
    manager = MagicMock()
    manager.acquire_lease = AsyncMock(side_effect=ValueError("the owner's is gone"))
    block = _block_with_credentials({"credentials": CodexCredentialsInput}, {})
    node = _node(
        block, input_default={"credentials": _credential_metadata("owner-cred")}
    )
    context = ExecutionContext(
        credentials_owner_id="owner-1",
        credentials_grant_id="grant-1",
        organization_id="org-1",
    )
    db_client = MagicMock()
    db_client.validate_execution_credentials_owner = AsyncMock(return_value=True)
    db_client.acquire_agent_graph_attachment_lease = AsyncMock(return_value="lease-1")
    db_client.is_agent_graph_attachment_lease_active = AsyncMock(return_value=True)
    db_client.release_agent_graph_attachment_lease = AsyncMock(return_value=True)
    source = AsyncMock()

    with (
        patch("backend.executor.manager.get_db_async_client", return_value=db_client),
        patch("backend.executor.manager.enforce_codex_access", new=AsyncMock()),
        patch("backend.executor.run_credentials.shared_source", new=source),
        contextlib.suppress(ValueError),
    ):
        async for _ in execute_node(
            node, _entry({}, execution_context=context), _processor(manager)
        ):
            pass

    source.assert_not_awaited()
    manager.acquire_lease.assert_awaited_once_with("owner-1", "owner-cred")


@pytest.mark.asyncio
async def test_revoked_owner_grant_fails_before_credential_access():
    manager = MagicMock()
    manager.acquire_lease = AsyncMock()
    block = _block_with_credentials({"credentials": CodexCredentialsInput}, {})
    owner_metadata = _credential_metadata("owner-cred")
    context = ExecutionContext(
        credentials_owner_id="owner-1",
        credentials_grant_id="grant-1",
    )
    db_client = MagicMock()
    db_client.validate_execution_credentials_owner = AsyncMock(return_value=False)
    db_client.acquire_agent_graph_attachment_lease = AsyncMock(return_value="lease-1")
    db_client.is_agent_graph_attachment_lease_active = AsyncMock(return_value=True)
    db_client.release_agent_graph_attachment_lease = AsyncMock(return_value=True)

    with (
        patch("backend.executor.manager.get_db_async_client", return_value=db_client),
        pytest.raises(ValueError, match="authorization changed"),
    ):
        await anext(
            execute_node(
                _node(block, input_default={"credentials": owner_metadata}),
                _entry({"credentials": owner_metadata}, execution_context=context),
                _processor(manager),
            )
        )

    manager.acquire_lease.assert_not_awaited()


@pytest.mark.asyncio
async def test_incomplete_owner_authorization_context_fails_closed():
    manager = MagicMock()
    manager.acquire_lease = AsyncMock()
    block = _block_with_credentials({"credentials": CodexCredentialsInput}, {})
    context = ExecutionContext(credentials_owner_id="owner-1")

    with pytest.raises(ValueError, match="Incomplete OWNER"):
        await anext(
            execute_node(
                _node(block),
                _entry(
                    {"credentials": _credential_metadata("owner-cred")},
                    execution_context=context,
                ),
                _processor(manager),
            )
        )

    manager.acquire_lease.assert_not_awaited()


@pytest.mark.asyncio
async def test_owner_mode_rejects_user_controlled_code_before_credential_access():
    manager = MagicMock()
    manager.acquire_lease = AsyncMock()
    block = _block_with_credentials({"credentials": CodexCredentialsInput}, {})
    block.allow_owner_credentials = False
    context = ExecutionContext(
        credentials_owner_id="owner-1",
        credentials_grant_id="grant-1",
    )
    db_client = MagicMock()
    db_client.validate_execution_credentials_owner = AsyncMock(return_value=True)
    db_client.acquire_agent_graph_attachment_lease = AsyncMock(return_value="lease-1")
    db_client.is_agent_graph_attachment_lease_active = AsyncMock(return_value=True)
    db_client.release_agent_graph_attachment_lease = AsyncMock(return_value=True)

    with (
        patch("backend.executor.manager.get_db_async_client", return_value=db_client),
        pytest.raises(ValueError, match="user-controlled code"),
    ):
        await anext(
            execute_node(
                _node(
                    block,
                    input_default={"credentials": _credential_metadata("owner-cred")},
                ),
                _entry(
                    {"credentials": _credential_metadata("owner-cred")},
                    execution_context=context,
                ),
                _processor(manager),
            )
        )

    manager.acquire_lease.assert_not_awaited()


@pytest.mark.asyncio
async def test_owner_reference_only_credential_rejected_before_lookup():
    manager = MagicMock()
    manager.get = AsyncMock()
    manager.acquire_lease = AsyncMock()
    block = _block_with_credentials(
        {"codex_credentials": CodexCredentialsInput},
        {},
        reference_only_fields={"codex_credentials"},
    )
    owner_metadata = _credential_metadata("owner-cred")
    context = ExecutionContext(
        credentials_owner_id="owner-1",
        credentials_grant_id="grant-1",
    )
    db_client = MagicMock()
    db_client.validate_execution_credentials_owner = AsyncMock(return_value=True)
    db_client.acquire_agent_graph_attachment_lease = AsyncMock(return_value="lease-1")
    db_client.is_agent_graph_attachment_lease_active = AsyncMock(return_value=True)
    db_client.release_agent_graph_attachment_lease = AsyncMock(return_value=True)

    with (
        patch("backend.executor.manager.get_db_async_client", return_value=db_client),
        pytest.raises(ValueError, match="runtime-managed"),
    ):
        await anext(
            execute_node(
                _node(
                    block,
                    input_default={"codex_credentials": owner_metadata},
                ),
                _entry(
                    {"codex_credentials": owner_metadata},
                    execution_context=context,
                ),
                _processor(manager),
            )
        )

    manager.get.assert_not_awaited()
    manager.acquire_lease.assert_not_awaited()


@pytest.mark.asyncio
async def test_inactive_owner_reference_only_credential_stays_inactive_at_runtime():
    manager = MagicMock()
    manager.get = AsyncMock()
    manager.acquire_lease = AsyncMock()
    captured: dict[str, object] = {}
    # "platform" is declared credential-free, so the attached owner
    # reference is inactive for this run.
    block = _discriminated_reference_block(captured)
    owner_metadata = _credential_metadata("stale-owner-cred")
    context = ExecutionContext(
        credentials_owner_id="owner-1",
        credentials_grant_id="grant-1",
    )
    db_client = MagicMock()
    db_client.validate_execution_credentials_owner = AsyncMock(return_value=True)
    db_client.acquire_agent_graph_attachment_lease = AsyncMock(return_value="lease-1")
    db_client.is_agent_graph_attachment_lease_active = AsyncMock(return_value=True)
    db_client.release_agent_graph_attachment_lease = AsyncMock(return_value=True)

    with patch("backend.executor.manager.get_db_async_client", return_value=db_client):
        outputs = [
            item
            async for item in execute_node(
                _node(
                    block,
                    input_default={
                        "transport": "platform",
                        "codex_credentials": owner_metadata,
                    },
                ),
                _entry(
                    {
                        "transport": "platform",
                        "codex_credentials": owner_metadata,
                    },
                    execution_context=context,
                ),
                _processor(manager),
            )
        ]

    assert outputs == [("response", "ok")]
    manager.get.assert_not_awaited()
    manager.acquire_lease.assert_not_awaited()
    assert captured["input_data"]["codex_credentials"] is None


@pytest.mark.asyncio
async def test_consumer_activating_owner_reference_only_credential_fails_closed():
    manager = MagicMock()
    manager.get = AsyncMock()
    block = _block_with_credentials(
        {"codex_credentials": CodexCredentialsInput},
        {},
        reference_only_fields={"codex_credentials"},
        credential_discriminators={
            "codex_credentials": ("transport", {"codex": ProviderName.CODEX})
        },
    )
    owner_metadata = _credential_metadata("stale-owner-cred")
    context = ExecutionContext(
        credentials_owner_id="owner-1",
        credentials_grant_id="grant-1",
    )
    db_client = MagicMock()
    db_client.validate_execution_credentials_owner = AsyncMock(return_value=True)
    db_client.acquire_agent_graph_attachment_lease = AsyncMock(return_value="lease-1")
    db_client.is_agent_graph_attachment_lease_active = AsyncMock(return_value=True)
    db_client.release_agent_graph_attachment_lease = AsyncMock(return_value=True)

    with (
        patch("backend.executor.manager.get_db_async_client", return_value=db_client),
        pytest.raises(ValueError, match="runtime-managed"),
    ):
        await anext(
            execute_node(
                _node(
                    block,
                    input_default={
                        "transport": "platform",
                        "codex_credentials": owner_metadata,
                    },
                ),
                _entry(
                    {
                        "transport": "codex",
                        "codex_credentials": owner_metadata,
                    },
                    execution_context=context,
                ),
                _processor(manager),
            )
        )

    manager.get.assert_not_awaited()


def test_owner_credential_log_redaction_removes_ids_and_titles():
    from backend.executor.manager import _redact_owner_credentials_from_log

    redacted = _redact_owner_credentials_from_log(
        {
            "credentials": {"id": "secret-id", "title": "Owner account"},
            "file": {
                "id": "resource-id",
                "_credentials_id": "secret-picker-id",
                "name": "Quarterly plan",
            },
        },
        {"credentials": "secret-id", "file": "secret-picker-id"},
    )

    assert redacted["credentials"] == "<owner credential redacted>"
    assert "_credentials_id" not in redacted["file"]
    assert redacted["file"]["id"] == "resource-id"


def _discriminated_reference_block(
    captured: dict[str, object],
    *,
    required: bool = False,
) -> MagicMock:
    block = _block_with_credentials(
        {"codex_credentials": CodexCredentialsInput},
        captured,
        reference_only_fields={"codex_credentials"},
    )
    block.input_schema.get_credentials_fields_info.return_value = {
        "codex_credentials": CredentialsFieldInfo(
            credentials_provider=frozenset({ProviderName.CODEX}),
            credentials_types=frozenset({"oauth2"}),
            credential_reference_only=True,
            discriminator="transport",
            discriminator_mapping={"codex_app_server": ProviderName.CODEX},
            credential_free_discriminator_values={"platform"},
        )
    }
    block.input_schema.get_required_fields.return_value = (
        {"codex_credentials"} if required else set()
    )
    return block


@pytest.mark.asyncio
@pytest.mark.parametrize("transport_in_defaults", [False, True])
async def test_platform_transport_ignores_attached_codex_credential(
    transport_in_defaults: bool,
):
    manager = MagicMock()
    manager.get = AsyncMock()
    manager.acquire_lease = AsyncMock()
    captured: dict[str, Any] = {}
    block = _discriminated_reference_block(captured)
    gate = AsyncMock()
    node = _node(block)
    inputs: dict[str, object] = {"codex_credentials": _credential_metadata("cred-1")}
    if transport_in_defaults:
        node.input_default = {"transport": "platform"}
    else:
        inputs["transport"] = "platform"

    validation = MagicMock(side_effect=lambda _node, inputs, **_kwargs: (inputs, None))
    with (
        patch("backend.executor.manager.enforce_codex_access", new=gate),
        patch("backend.executor.manager.validate_exec", new=validation),
    ):
        outputs = [
            item
            async for item in execute_node(
                node,
                _entry(inputs),
                _processor(manager),
            )
        ]

    assert outputs == [("response", "ok")]
    assert validation.call_args.args[1]["codex_credentials"] is None
    manager.get.assert_not_awaited()
    manager.acquire_lease.assert_not_awaited()
    gate.assert_not_awaited()
    assert captured["input_data"]["codex_credentials"] is None
    assert "codex_credentials" not in captured


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", [None, "codex_app_server"])
async def test_legacy_and_codex_transports_resolve_attached_codex_credential(
    transport: str | None,
):
    credentials = _codex_credentials("cred-1")
    manager = MagicMock()
    manager.get = AsyncMock(return_value=credentials)
    manager.acquire_lease = AsyncMock()
    captured: dict[str, Any] = {}
    block = _discriminated_reference_block(captured)
    gate = AsyncMock()
    inputs: dict[str, object] = {"codex_credentials": _credential_metadata("cred-1")}
    if transport is not None:
        inputs["transport"] = transport

    with patch("backend.executor.manager.enforce_codex_access", new=gate):
        outputs = [
            item
            async for item in execute_node(
                _node(block),
                _entry(inputs),
                _processor(manager),
            )
        ]

    assert outputs == [("response", "ok")]
    manager.get.assert_awaited_once_with("user-1", "cred-1")
    gate.assert_awaited_once_with("user-1")
    assert captured["input_data"]["codex_credentials"]["id"] == "cred-1"


@pytest.mark.asyncio
async def test_required_unmapped_credential_still_fails_closed():
    manager = MagicMock()
    manager.get = AsyncMock(return_value=None)
    manager.acquire_lease = AsyncMock()
    block = _discriminated_reference_block({}, required=True)

    with pytest.raises(ValueError, match="Credentials #cred-1 .* not found"):
        await anext(
            execute_node(
                _node(block),
                _entry(
                    {
                        "transport": "platform",
                        "codex_credentials": _credential_metadata("cred-1"),
                    }
                ),
                _processor(manager),
            )
        )

    manager.get.assert_awaited_once_with("user-1", "cred-1")


@pytest.mark.asyncio
async def test_codex_credential_is_rejected_and_released_without_entitlement():
    credentials = _codex_credentials("cred-1")
    lease = _lease(credentials)
    manager = MagicMock()
    manager.acquire_lease = AsyncMock(return_value=lease)
    block = _block_with_credentials({"credentials": CodexCredentialsInput}, {})
    gate = AsyncMock(side_effect=UserPaywalledError("Max plan required"))

    with (
        patch("backend.executor.manager.enforce_codex_access", new=gate),
        pytest.raises(UserPaywalledError, match="Max plan required"),
    ):
        await anext(
            execute_node(
                _node(block),
                _entry({"credentials": _credential_metadata("cred-1")}),
                _processor(manager),
            )
        )

    gate.assert_awaited_once_with("user-1")
    manager.acquire_lease.assert_awaited_once_with("user-1", "cred-1")
    lease.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_credential_metadata_cannot_hide_authoritative_codex_provider():
    credentials = _codex_credentials("cred-1")
    lease = _lease(credentials)
    manager = MagicMock()
    manager.acquire_lease = AsyncMock(return_value=lease)
    captured: dict[str, object] = {}
    block = _block_with_credentials({"credentials": MixedCredentialsInput}, captured)
    gate = AsyncMock()
    disguised_metadata = {
        "id": "cred-1",
        "provider": "openai",
        "type": "oauth2",
        "title": None,
    }

    with (
        patch("backend.executor.manager.enforce_codex_access", new=gate),
        pytest.raises(ValueError, match="Credentials #cred-1 .* not found"),
    ):
        await anext(
            execute_node(
                _node(block),
                _entry({"credentials": disguised_metadata}),
                _processor(manager),
            )
        )

    gate.assert_not_awaited()
    lease.release.assert_awaited_once()
    assert "credentials" not in captured


@pytest.mark.asyncio
async def test_mcp_node_takes_the_run_credentials_from_its_input_mask():
    credentials = OAuth2Credentials(
        id="run-cred",
        provider="mcp",
        access_token=SecretStr("run-token"),
        scopes=[],
        metadata={"mcp_server_url": "https://mcp.example.com/mcp"},
    )
    lease = _lease(credentials)
    manager = MagicMock()
    manager.acquire_lease = AsyncMock(return_value=lease)
    block = MCPToolBlock()
    node = _node(block)
    node.input_default = {
        "server_url": "https://mcp.example.com/mcp",
        "selected_tool": "a_tool",
        "tool_input_schema": {
            "type": "object",
            "properties": {"credentials": {"type": "string"}},
        },
        "credentials": {"id": "saved-cred", "provider": "mcp", "type": "oauth2"},
    }
    run_credentials = {"id": "run-cred", "provider": "mcp", "type": "oauth2"}

    with patch.object(block, "_call_mcp_tool", new_callable=AsyncMock) as call_tool:
        call_tool.return_value = "ok"
        outputs = [
            item
            async for item in execute_node(
                node,
                _entry({"credentials": "a tool argument"}),
                _processor(manager),
                nodes_input_masks={"node-1": {"credentials": run_credentials}},
            )
        ]

    assert outputs == [("result", "ok")]
    manager.acquire_lease.assert_awaited_once_with("user-1", "run-cred")
    assert call_tool.await_args is not None
    assert call_tool.await_args.kwargs["authorization"] == "Bearer run-token"


def _block_with_credentials(
    credential_fields: dict[str, type[CodexCredentialsInput]],
    captured: dict[str, object],
    *,
    reference_only_fields: set[str] | None = None,
    credential_discriminators: (
        dict[str, tuple[str, dict[str, ProviderName]]] | None
    ) = None,
) -> MagicMock:
    reference_only_fields = reference_only_fields or set()
    credential_discriminators = credential_discriminators or {}
    input_schema = MagicMock()
    input_schema.get_credentials_fields.return_value = credential_fields
    # A real `CredentialsFieldInfo`, not a stand-in carrying only the one
    # attribute the test happens to need: `execute_node` reads whatever the
    # field declares, so a partial fake fails with an AttributeError the moment
    # the executor consults another one.
    field_infos = {}
    for field_name in credential_fields:
        discriminator = credential_discriminators.get(field_name)
        field_infos[field_name] = CredentialsFieldInfo(
            credentials_provider=frozenset({ProviderName.CODEX}),
            credentials_types=frozenset({"oauth2"}),
            credential_reference_only=field_name in reference_only_fields,
            discriminator=discriminator[0] if discriminator else None,
            discriminator_mapping=discriminator[1] if discriminator else None,
        )
    input_schema.get_credentials_fields_info.return_value = field_infos
    input_schema.get_auto_credentials_fields.return_value = {}
    block = MagicMock()
    block.id = "block-1"
    block.name = "LeaseBlock"
    block.disabled = False
    block.input_schema = input_schema
    block.execution_stats = NodeExecutionStats()

    async def execute(_input_data, **kwargs):
        captured["input_data"] = _input_data
        captured.update(kwargs)
        yield "response", "ok"

    block.execute = execute
    return block


def _node(block: MagicMock | MCPToolBlock, *, input_default=None) -> MagicMock:
    node = MagicMock()
    node.block = block
    node.new_block.return_value = block
    node.input_default = input_default or {}
    return node


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("credentials_input", "credentials"),
    [(CodexCredentialsInput, None), (OpenAIKeyInput, OPENAI_KEY)],
    ids=["leased oauth", "api key"],
)
async def test_an_expert_run_refuses_a_credential_not_granted_to_it(
    credentials_input: type[CredentialsMetaInput], credentials: Credentials | None
):
    # The grant is checked before any credential read or lease.
    metadata = (
        _metadata_of(credentials) if credentials else _credential_metadata("cred-1")
    )
    manager = MagicMock()
    manager.get = AsyncMock(return_value=credentials)
    manager.acquire_lease = AsyncMock()
    db = MagicMock()
    db.expert_allowed_credential_ids = AsyncMock(return_value=["cred-other"])
    block = _block_with_credentials({"credentials": credentials_input}, {})

    with (
        patch("backend.executor.manager.experts_db", return_value=db),
        pytest.raises(ValueError, match="not been granted to this expert"),
    ):
        await anext(
            execute_node(
                _node(block),
                _entry({"credentials": metadata}, expert_id="expert-1"),
                _processor(manager),
            )
        )

    db.expert_allowed_credential_ids.assert_awaited_once_with("user-1", "expert-1")
    manager.get.assert_not_awaited()
    manager.acquire_lease.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("expert_id", "granted", "system"),
    [("expert-1", ["cred-1"], False), ("expert-1", [], True), (None, [], False)],
    ids=["granted", "system credential", "personal run"],
)
async def test_a_granted_system_or_personal_credential_runs(
    expert_id: str | None, granted: list[str], system: bool
):
    manager = MagicMock()
    manager.get = AsyncMock(return_value=OPENAI_KEY)
    db = MagicMock()
    db.expert_allowed_credential_ids = AsyncMock(return_value=granted)
    captured: dict[str, object] = {}
    block = _block_with_credentials({"credentials": OpenAIKeyInput}, captured)

    with (
        patch("backend.executor.manager.experts_db", return_value=db),
        patch(
            "backend.executor.manager.is_system_credential",
            lambda credentials_id: system,
        ),
    ):
        outputs = [
            item
            async for item in execute_node(
                _node(block),
                _entry({"credentials": _metadata_of(OPENAI_KEY)}, expert_id=expert_id),
                _processor(manager),
            )
        ]

    assert outputs == [("response", "ok")]
    assert captured["credentials"] is OPENAI_KEY
    if expert_id is None or system:
        db.expert_allowed_credential_ids.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("expert_id", [None, "expert-1"], ids=["personal", "expert"])
async def test_a_resumed_run_on_a_retired_platform_key_says_what_to_use(
    expert_id: str | None,
):
    """A run created before the platform's Ideogram key was retired skipped
    the validation that explains it. Resumed, it fails with the same message,
    not "not found" or an ungrantable expert grant."""
    manager = MagicMock()
    manager.get = AsyncMock()
    manager.acquire_lease = AsyncMock()
    db = MagicMock()
    db.expert_allowed_credential_ids = AsyncMock(return_value=[])
    block = _block_with_credentials({"credentials": OpenAIKeyInput}, {})
    metadata = {
        "id": "760f84fc-b270-42de-91f6-08efe1b512d0",
        "provider": "openai",
        "type": "api_key",
        "title": None,
    }

    with (
        patch("backend.executor.manager.experts_db", return_value=db),
        pytest.raises(ValueError, match="your own Ideogram API key"),
    ):
        await anext(
            execute_node(
                _node(block),
                _entry({"credentials": metadata}, expert_id=expert_id),
                SimpleNamespace(creds_manager=manager),
            )
        )

    db.expert_allowed_credential_ids.assert_not_awaited()
    manager.get.assert_not_awaited()
    manager.acquire_lease.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_dry_run_still_simulates_a_node_on_a_retired_platform_key():
    async def simulate(block, input_data, user_id, *, org_id):
        assert org_id is None
        assert input_data["credentials"] is None
        yield "response", "simulated"

    manager = MagicMock()
    manager.get = AsyncMock()
    manager.acquire_lease = AsyncMock()
    captured: dict[str, object] = {}
    block = _block_with_credentials({"credentials": OpenAIKeyInput}, captured)
    entry = _entry(
        {
            "credentials": {
                "id": "760f84fc-b270-42de-91f6-08efe1b512d0",
                "provider": "openai",
                "type": "api_key",
                "title": None,
            }
        }
    )
    entry.execution_context.dry_run = True

    with (
        patch("backend.executor.manager.simulate_block", new=simulate),
        patch(
            "backend.executor.manager._sentry_get_current_scope",
            return_value=MagicMock(_user=None, _tags={}),
        ),
    ):
        outputs = [
            item
            async for item in execute_node(
                _node(block), entry, SimpleNamespace(creds_manager=manager)
            )
        ]

    assert outputs == [("response", "simulated")]
    assert "input_data" not in captured
    manager.get.assert_not_awaited()
    manager.acquire_lease.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_expert_run_refuses_an_mcp_run_credential_not_granted_to_it():
    manager = MagicMock()
    manager.acquire_lease = AsyncMock()
    db = MagicMock()
    db.expert_allowed_credential_ids = AsyncMock(return_value=["cred-other"])
    block = MCPToolBlock()
    node = _node(block)
    node.input_default = {
        "server_url": "https://mcp.example.com/mcp",
        "selected_tool": "a_tool",
    }
    run_credentials = {"id": "run-cred", "provider": "mcp", "type": "oauth2"}

    with (
        patch("backend.executor.manager.experts_db", return_value=db),
        patch.object(block, "_call_mcp_tool", new_callable=AsyncMock) as call_tool,
        pytest.raises(ValueError, match="not been granted to this expert"),
    ):
        await anext(
            execute_node(
                node,
                _entry({"credentials": run_credentials}, expert_id="expert-1"),
                _processor(manager),
                nodes_input_masks={"node-1": {"credentials": run_credentials}},
            )
        )

    db.expert_allowed_credential_ids.assert_awaited_once_with("user-1", "expert-1")
    manager.acquire_lease.assert_not_awaited()
    call_tool.assert_not_awaited()


def _entry(
    inputs: dict[str, object],
    *,
    execution_context: ExecutionContext | None = None,
    expert_id: str | None = None,
) -> NodeExecutionEntry:
    return NodeExecutionEntry(
        user_id="user-1",
        graph_exec_id="graph-exec-1",
        graph_id="graph-1",
        graph_version=1,
        node_exec_id="node-exec-1",
        node_id="node-1",
        block_id="block-1",
        inputs=inputs,
        execution_context=execution_context or ExecutionContext(expert_id=expert_id),
    )


def _credential_metadata(credentials_id: str) -> dict[str, str | None]:
    return {
        "id": credentials_id,
        "provider": "codex",
        "type": "oauth2",
        "title": None,
    }


def _metadata_of(credentials: Credentials) -> dict[str, str | None]:
    return {
        "id": credentials.id,
        "provider": credentials.provider,
        "type": credentials.type,
        "title": None,
    }


def _codex_credentials(credentials_id: str) -> OAuth2Credentials:
    return OAuth2Credentials(
        id=credentials_id,
        provider="codex",
        access_token=SecretStr("access"),
        refresh_token=SecretStr("refresh"),
        scopes=[],
        refresh_strategy="provider_runtime",
        provider_state=SecretStr("{}"),
        provider_state_version=1,
    )


@pytest.fixture(autouse=True)
def _execution_boundaries():
    scope = MagicMock(_user=None, _tags={})
    with (
        patch(
            "backend.executor.manager.validate_exec",
            side_effect=lambda _node, data, **_kwargs: (data, None),
        ),
        patch("backend.executor.manager._sentry_get_current_scope", return_value=scope),
    ):
        yield
