"""Tests for SetupAgentWebhookTriggerTool."""

import datetime
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.api.features.library.model import LibraryAgentPreset
from backend.api.features.library.triggers import setup_triggered_preset
from backend.blocks._base import BlockType
from backend.copilot.tools.models import ErrorResponse, SetupRequirementsResponse
from backend.copilot.tools.setup_agent_webhook_trigger import (
    SetupAgentWebhookTriggerTool,
    TriggerConfigRequiredResponse,
    TriggerSetupResponse,
)
from backend.data.integrations import WebhookWithoutSecrets
from backend.data.model import (
    APIKeyCredentials,
    CredentialsFieldInfo,
    CredentialsMetaInput,
)
from backend.integrations.providers import ProviderName
from backend.util.exceptions import (
    InvalidInputError,
    MissingConfigError,
    NotFoundError,
    WebhookRegistrationError,
)
from backend.util.service import _build_return_adapter

from ._test_data import make_session

_USER = "test-user-trigger"
_PATH = "backend.copilot.tools.setup_agent_webhook_trigger"


@pytest.fixture(autouse=True)
def _no_default_team(mocker):
    """A chat without an org reads the user's default one; these tests have none,
    and without a database the lookup waits on the database manager."""
    mocker.patch(
        "backend.copilot.tools.utils.orgs_db",
        return_value=MagicMock(
            get_user_default_team=AsyncMock(return_value=(None, None))
        ),
    )


@pytest.fixture
def tool():
    return SetupAgentWebhookTriggerTool()


@pytest.fixture
def session():
    return make_session(_USER)


def _github_field_info() -> CredentialsFieldInfo:
    return CredentialsFieldInfo(
        credentials_provider=frozenset({ProviderName.GITHUB}),
        credentials_types=frozenset({"api_key"}),
    )


def _github_credential(cred_id: str = "cred-gh-1") -> APIKeyCredentials:
    return APIKeyCredentials(
        id=cred_id,
        provider="github",
        api_key=SecretStr("secret"),
        title="My GitHub",
    )


def _github_meta(cred_id: str = "cred-gh-1") -> CredentialsMetaInput:
    return CredentialsMetaInput(
        id=cred_id,
        provider=ProviderName.GITHUB,
        type="api_key",
        title="My GitHub",
    )


def _make_graph(
    *,
    manual: bool,
    regular_credentials: dict | None = None,
    config_schema: dict | None = None,
    input_schema: dict | None = None,
):
    """Build a fake graph with a webhook trigger node.

    ``config_schema`` defaults to an empty (no-required) schema so the trigger
    config check passes; pass one with ``required`` to exercise that path.
    ``input_schema`` is the graph's regular input schema (for agents with input
    nodes alongside the trigger); defaults to empty (no required inputs).
    """
    node = MagicMock()
    node.id = "trigger-node"
    node.block.block_type = BlockType.WEBHOOK_MANUAL if manual else BlockType.WEBHOOK

    graph = MagicMock()
    graph.id = "graph-1"
    graph.version = 1
    graph.name = "My Webhook Agent"
    graph.webhook_input_node = node
    graph.regular_credentials_inputs = regular_credentials or {}
    graph.trigger_setup_info = MagicMock(config_schema=config_schema or {})
    graph.input_schema = input_schema or {}
    return graph


def _make_preset(*, provider: str, webhook_id: str) -> LibraryAgentPreset:
    """The preset as the tool receives it: built by the library, sent by the
    database manager as JSON and rebuilt by the RPC client's validator."""
    now = datetime.datetime.now(datetime.timezone.utc)
    preset = LibraryAgentPreset(
        id="preset-1",
        user_id=_USER,
        created_at=now,
        updated_at=now,
        graph_id="graph-1",
        graph_version=1,
        name="My Trigger",
        description="",
        is_active=True,
        inputs={},
        credentials={},
        webhook_id=webhook_id,
        webhook=WebhookWithoutSecrets(
            id=webhook_id,
            user_id=_USER,
            provider=ProviderName(provider),
            credentials_id="cred-gh-1",
            webhook_type="repo",
            resource="owner/repo",
            events=[],
            secret="signing-secret",
            provider_webhook_id="provider-webhook-1",
        ),
    )
    adapter = _build_return_adapter(
        setup_triggered_preset, LibraryAgentPreset, "setup_triggered_preset"
    )
    assert adapter is not None
    return adapter.validate_python(json.loads(preset.model_dump_json()))


def _patches(graph, *, matched=None, available=None, preset=None, graph_db_mock=None):
    """Patch graph resolution + credential matching + DB calls for the tool.

    Pass ``graph_db_mock`` to keep a reference for asserting how the graph was
    loaded.
    """
    mock_graph_db = graph_db_mock or MagicMock()
    mock_graph_db.get_graph = AsyncMock(return_value=graph)
    scoped_agent = MagicMock(organization_id=None, team_id=None)
    mock_library_db = MagicMock()
    mock_library_db.get_library_agent_by_graph_id = AsyncMock(return_value=scoped_agent)
    mock_triggers = MagicMock()
    mock_triggers.setup_triggered_preset = AsyncMock(return_value=preset)
    return [
        patch.multiple(
            _PATH,
            graph_db=MagicMock(return_value=mock_graph_db),
            library_db=MagicMock(return_value=mock_library_db),
        ),
        patch(
            f"{_PATH}.get_or_create_library_agent",
            new=AsyncMock(return_value=MagicMock(id="lib-1")),
        ),
        patch(
            f"{_PATH}.match_user_credentials_to_graph",
            new=AsyncMock(return_value=(matched or {}, [])),
        ),
        patch(
            f"{_PATH}.get_user_credentials",
            new=AsyncMock(return_value=available or []),
        ),
        patch(f"{_PATH}.triggers_db", return_value=mock_triggers),
    ], mock_triggers.setup_triggered_preset


@pytest.mark.asyncio
async def test_no_auth(tool, session):
    result = await tool._execute(user_id=None, session=session, name="My Trigger")
    assert isinstance(result, ErrorResponse)
    assert result.error == "auth_required"


@pytest.mark.asyncio
async def test_missing_name(tool, session):
    result = await tool._execute(user_id=_USER, session=session, graph_id="graph-1")
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_argument"


@pytest.mark.asyncio
async def test_no_webhook_node(tool, session):
    graph = _make_graph(manual=True)
    graph.webhook_input_node = None
    ctxs, _ = _patches(graph)
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "no_webhook_trigger"


@pytest.mark.asyncio
async def test_graph_is_loaded_with_subgraphs(tool, session):
    """Without sub-graphs, a sub-agent's credentials are missing from the card
    and the registered trigger fails on every firing."""
    graph = _make_graph(manual=True, regular_credentials={})
    preset = _make_preset(provider="generic_webhook", webhook_id="wh-1")
    graph_db_mock = MagicMock()
    ctxs, _ = _patches(graph, preset=preset, graph_db_mock=graph_db_mock)
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )

    assert graph_db_mock.get_graph.await_args.kwargs["include_subgraphs"] is True


@pytest.mark.asyncio
async def test_manual_webhook_no_creds_proceeds(tool, session):
    """Manual webhook with no required credentials: create the preset, return URL."""
    graph = _make_graph(manual=True, regular_credentials={})
    preset = _make_preset(provider="generic_webhook", webhook_id="wh-1")
    ctxs, setup_mock = _patches(graph, preset=preset)
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )
    assert isinstance(result, TriggerSetupResponse)
    assert result.manual_setup_required is True
    assert preset.webhook is not None
    assert result.webhook_url == preset.webhook.url
    assert result.webhook_url.endswith("/webhooks/wh-1/ingress")
    # The URL lives on webhook_url (rendered in the card's copy box) and must
    # NOT be duplicated inline in the user-facing message.
    assert result.webhook_url not in result.message
    setup_mock.assert_awaited_once()
    assert setup_mock.await_args.kwargs["expert_id"] is None
    # Keyed by an id minted for it: a resend after a lost answer finds the
    # preset this setup made, before a second webhook is registered.
    preset_id = setup_mock.await_args.kwargs["preset_id"]
    assert uuid.UUID(preset_id).version == 4


@pytest.mark.asyncio
async def test_expert_session_passes_expert_scope_to_trigger_setup(
    tool, session, request
):
    session.expert_id = "expert-1"
    graph = _make_graph(manual=True, regular_credentials={})
    preset = _make_preset(provider="generic_webhook", webhook_id="wh-1")
    ctxs, setup_mock = _patches(graph, preset=preset)
    installed = patch(
        "backend.copilot.tools.setup_agent_webhook_trigger.require_installed_workflow",
        new=AsyncMock(return_value=None),
    )
    installed.start()
    request.addfinalizer(installed.stop)
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )

    assert isinstance(result, TriggerSetupResponse)
    assert setup_mock.await_args.kwargs["expert_id"] == "expert-1"


@pytest.mark.asyncio
async def test_expert_session_attributes_trigger_to_expert(tool, request):
    """A trigger set up inside an expert chat threads that expert's id through
    to preset creation, so its webhook fires count as the expert's work."""
    session = make_session(_USER, expert_id="expert-1")
    graph = _make_graph(manual=True, regular_credentials={})
    preset = _make_preset(provider="generic_webhook", webhook_id="wh-1")
    ctxs, setup_mock = _patches(graph, preset=preset)
    installed = patch(
        "backend.copilot.tools.setup_agent_webhook_trigger.require_installed_workflow",
        new=AsyncMock(return_value=None),
    )
    installed.start()
    request.addfinalizer(installed.stop)
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )
    assert isinstance(result, TriggerSetupResponse)
    assert setup_mock.call_args.kwargs["expert_id"] == "expert-1"


@pytest.mark.asyncio
async def test_plain_session_does_not_attribute_trigger(tool, session):
    """A plain (non-expert) chat forwards no expert; setup_triggered_preset's
    graph-level fallback still applies but the tool passes None."""
    graph = _make_graph(manual=True, regular_credentials={})
    preset = _make_preset(provider="generic_webhook", webhook_id="wh-1")
    ctxs, setup_mock = _patches(graph, preset=preset)
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )
    assert setup_mock.call_args.kwargs["expert_id"] is None


@pytest.mark.asyncio
async def test_manual_webhook_missing_body_cred_returns_card(tool, session):
    """Manual webhook whose body needs a (missing) credential -> connect card."""
    graph = _make_graph(
        manual=True,
        regular_credentials={
            "e2b_credentials": (
                _github_field_info(),
                {("body-node", "credentials")},
                True,
            )
        },
    )
    # No match + the body cred is in the graph's regular_credentials_inputs,
    # so it surfaces as missing.
    ctxs, setup_mock = _patches(graph, matched={})
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )
    assert isinstance(result, SetupRequirementsResponse)
    assert "e2b_credentials" in result.setup_info.user_readiness.missing_credentials
    setup_mock.assert_not_called()


@pytest.mark.asyncio
async def test_provider_webhook_first_call_surfaces_trigger_cred(tool, session):
    """Provider webhook: the trigger account is shown in the card even when a
    candidate auto-matched, and the preset is NOT created yet."""
    graph = _make_graph(
        manual=False,
        regular_credentials={
            "github_credentials": (
                _github_field_info(),
                {("trigger-node", "credentials")},
                True,
            )
        },
    )
    # Auto-match would pick the single account, but it must still be surfaced.
    ctxs, setup_mock = _patches(graph, matched={"github_credentials": _github_meta()})
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )
    assert isinstance(result, SetupRequirementsResponse)
    assert "github_credentials" in result.setup_info.user_readiness.missing_credentials
    setup_mock.assert_not_called()


@pytest.mark.asyncio
async def test_provider_webhook_explicit_selection_proceeds(tool, session):
    """Provider webhook resumed with an explicit account -> preset created with it."""
    graph = _make_graph(
        manual=False,
        regular_credentials={
            "github_credentials": (
                _github_field_info(),
                {("trigger-node", "credentials")},
                True,
            )
        },
    )
    preset = _make_preset(provider="github", webhook_id="wh-2")
    ctxs, setup_mock = _patches(
        graph,
        matched={"github_credentials": _github_meta()},
        available=[_github_credential()],
        preset=preset,
    )
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER,
            session=session,
            name="My Trigger",
            graph_id="graph-1",
            credentials={"github_credentials": "cred-gh-1"},
        )
    assert isinstance(result, TriggerSetupResponse)
    assert result.manual_setup_required is False
    setup_mock.assert_awaited_once()
    passed = setup_mock.await_args.kwargs["agent_credentials"]
    assert passed["github_credentials"].id == "cred-gh-1"


@pytest.mark.asyncio
async def test_provider_webhook_missing_config_asks_user(tool, session):
    """Required trigger config (repo/events) the LLM didn't supply -> ask the
    user conversationally; don't attempt setup or guess values."""
    graph = _make_graph(
        manual=False,
        regular_credentials={
            "github_credentials": (
                _github_field_info(),
                {("trigger-node", "credentials")},
                True,
            )
        },
        config_schema={
            "properties": {"repo": {"type": "string"}, "events": {"type": "object"}},
            "required": ["repo", "events"],
        },
    )
    ctxs, setup_mock = _patches(graph)
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )

    assert isinstance(result, TriggerConfigRequiredResponse)
    assert set(result.missing_config) == {"repo", "events"}
    setup_mock.assert_not_called()


@pytest.mark.asyncio
async def test_provider_webhook_config_and_creds_provided_proceeds(tool, session):
    """With required config supplied and an explicit credential, set up the
    preset (config check is satisfied)."""
    graph = _make_graph(
        manual=False,
        regular_credentials={
            "github_credentials": (
                _github_field_info(),
                {("trigger-node", "credentials")},
                True,
            )
        },
        config_schema={
            "properties": {"repo": {"type": "string"}},
            "required": ["repo"],
        },
    )
    preset = _make_preset(provider="github", webhook_id="wh-3")
    ctxs, setup_mock = _patches(
        graph,
        matched={"github_credentials": _github_meta()},
        available=[_github_credential()],
        preset=preset,
    )
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER,
            session=session,
            name="My Trigger",
            graph_id="graph-1",
            trigger_config={"repo": "owner/repo"},
            credentials={"github_credentials": "cred-gh-1"},
        )

    assert isinstance(result, TriggerSetupResponse)
    setup_mock.assert_awaited_once()
    assert setup_mock.await_args.kwargs["trigger_config"] == {"repo": "owner/repo"}


@pytest.mark.asyncio
async def test_constant_inputs_forwarded_to_setup(tool, session):
    """Regular graph inputs (input nodes alongside the trigger) are passed
    through to setup_triggered_preset as `constant_inputs`."""
    graph = _make_graph(manual=True, regular_credentials={})
    preset = _make_preset(provider="generic_webhook", webhook_id="wh-1")
    ctxs, setup_mock = _patches(graph, preset=preset)
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER,
            session=session,
            name="My Trigger",
            graph_id="graph-1",
            constant_inputs={"topic": "weather"},
        )
    assert isinstance(result, TriggerSetupResponse)
    setup_mock.assert_awaited_once()
    assert setup_mock.await_args.kwargs["constant_inputs"] == {"topic": "weather"}


@pytest.mark.asyncio
async def test_missing_required_inputs_asks_user(tool, session):
    """A graph with required regular inputs the LLM didn't supply -> ask the
    user conversationally and surface the input schema; don't attempt setup."""
    graph = _make_graph(
        manual=True,
        regular_credentials={},
        input_schema={
            "properties": {"topic": {"type": "string"}},
            "required": ["topic"],
        },
    )
    ctxs, setup_mock = _patches(graph)
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )

    assert isinstance(result, TriggerConfigRequiredResponse)
    assert result.missing_inputs == ["topic"]
    assert result.input_schema == {
        "properties": {"topic": {"type": "string"}},
        "required": ["topic"],
    }
    setup_mock.assert_not_called()


@pytest.mark.asyncio
async def test_required_inputs_provided_proceeds(tool, session):
    """Once the required regular inputs are supplied, setup proceeds and forwards
    them as `constant_inputs`."""
    graph = _make_graph(
        manual=True,
        regular_credentials={},
        input_schema={
            "properties": {"topic": {"type": "string"}},
            "required": ["topic"],
        },
    )
    preset = _make_preset(provider="generic_webhook", webhook_id="wh-1")
    ctxs, setup_mock = _patches(graph, preset=preset)
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER,
            session=session,
            name="My Trigger",
            graph_id="graph-1",
            constant_inputs={"topic": "weather"},
        )
    assert isinstance(result, TriggerSetupResponse)
    setup_mock.assert_awaited_once()
    assert setup_mock.await_args.kwargs["constant_inputs"] == {"topic": "weather"}


@pytest.mark.asyncio
async def test_setup_failure_surfaces_actionable_message(tool, session):
    """A webhook-setup InvalidInputError (e.g. no enabled events) surfaces its
    specific reason, not a generic error."""
    graph = _make_graph(manual=True)
    ctxs, setup_mock = _patches(graph)
    setup_mock.side_effect = InvalidInputError(
        "Could not set up webhook: Cannot set up github webhook without any "
        "enabled events in event filter input 'events'"
    )
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "trigger_setup_failed"
    assert "without any enabled events" in result.message


@pytest.mark.asyncio
async def test_setup_failure_webhook_registration_error(tool, session):
    """A provider registration failure (WebhookRegistrationError, e.g. GitHub
    refused the repo) surfaces its reason instead of the generic fallback."""
    graph = _make_graph(manual=True)
    ctxs, setup_mock = _patches(graph)
    setup_mock.side_effect = WebhookRegistrationError(
        "Failed to register webhook: repository not found"
    )
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "trigger_setup_failed"
    assert "repository not found" in result.message


@pytest.mark.asyncio
async def test_setup_failure_graph_deleted_midway(tool, session):
    """If the graph is deleted between resolve and preset creation,
    setup_triggered_preset raises NotFoundError — caught as a clean failure."""
    graph = _make_graph(manual=True)
    ctxs, setup_mock = _patches(graph)
    setup_mock.side_effect = NotFoundError("Graph #graph-1 is not accessible (anymore)")
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "trigger_setup_failed"
    assert "not accessible" in result.message


@pytest.mark.asyncio
async def test_setup_failure_expert_workspace_unavailable(tool, session):
    graph = _make_graph(manual=True)
    ctxs, setup_mock = _patches(graph)
    setup_mock.side_effect = MissingConfigError(
        "Your expert workspace is still being set up. Try again shortly."
    )
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "trigger_setup_failed"
    assert "still being set up" in result.message


@pytest.mark.asyncio
async def test_library_agent_id_resolves_and_proceeds(tool, session):
    """Passing library_agent_id resolves the graph via get_library_agent."""
    graph = _make_graph(manual=True, regular_credentials={})
    preset = _make_preset(provider="generic_webhook", webhook_id="wh-1")
    ctxs, setup_mock = _patches(graph, preset=preset)
    mock_lib_db = MagicMock()
    mock_lib_db.get_library_agent = AsyncMock(
        return_value=MagicMock(
            graph_id="graph-1",
            graph_version=1,
            organization_id=None,
            team_id=None,
        )
    )
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], patch(
        f"{_PATH}.library_db", return_value=mock_lib_db
    ):
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", library_agent_id="lib-1"
        )
    assert isinstance(result, TriggerSetupResponse)
    mock_lib_db.get_library_agent.assert_awaited_once()
    setup_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_library_agent_not_found_returns_error(tool, session):
    """get_library_agent raising NotFoundError -> clean library_agent_not_found."""
    graph = _make_graph(manual=True)
    ctxs, _ = _patches(graph)
    mock_lib_db = MagicMock()
    mock_lib_db.get_library_agent = AsyncMock(side_effect=NotFoundError("gone"))
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], patch(
        f"{_PATH}.library_db", return_value=mock_lib_db
    ):
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", library_agent_id="lib-1"
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "library_agent_not_found"


def test_is_filled_treats_falsy_valid_values_as_filled():
    """0/False are valid provided config values (filled); only None/empty
    string/dict/list count as unset."""
    from backend.copilot.tools.setup_agent_webhook_trigger import _is_filled

    assert _is_filled(0) is True
    assert _is_filled(False) is True
    assert _is_filled(None) is False
    assert _is_filled("") is False
    assert _is_filled({}) is False
    assert _is_filled([]) is False


@pytest.mark.asyncio
async def test_an_external_call_files_the_library_entry_in_its_organization(tool):
    session = make_session(_USER)
    session.external_caller = True
    session.organization_id, session.team_id = "org-1", "team-1"
    graph = _make_graph(manual=True, regular_credentials={})
    # The workflow lives in the organization the external call is made from.
    graph.organization_id, graph.team_id = "org-1", "team-1"
    preset = MagicMock(id="preset-1", is_active=True)
    preset.name = "My Trigger"
    preset.webhook.url, preset.webhook.provider = "https://x/ingress", "generic_webhook"
    ctxs, _ = _patches(graph, preset=preset)
    library_entry = AsyncMock(return_value=MagicMock(id="lib-1"))
    with ctxs[0], ctxs[2], ctxs[3], ctxs[4], patch(
        f"{_PATH}.get_or_create_library_agent", new=library_entry
    ):
        await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )

    assert library_entry.await_args.args[2:] == ("org-1", "team-1")


@pytest.mark.asyncio
async def test_an_mcp_client_gets_the_webhook_url_in_the_text(tool):
    """An MCP client has no card with a copy box, so the text carries the URL."""
    session = make_session(_USER)
    session.external_caller = True
    session.organization_id, session.team_id = "org-1", "team-1"
    graph = _make_graph(manual=True, regular_credentials={})
    # The workflow is reached only in exactly the call's organization and team.
    graph.organization_id, graph.team_id = "org-1", "team-1"
    preset = _make_preset(provider="generic_webhook", webhook_id="wh-1")
    ctxs, _ = _patches(graph, preset=preset)
    with ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4]:
        result = await tool._execute(
            user_id=_USER, session=session, name="My Trigger", graph_id="graph-1"
        )

    assert isinstance(result, TriggerSetupResponse)
    assert result.webhook_url is not None
    assert result.webhook_url in result.message


def test_an_mcp_client_is_told_to_hand_on_the_webhook_url(tool):
    """Otto's description points at the result card; an MCP client has none."""
    assert "card" in tool.description
    assert "card" not in tool.external_description
    assert "'webhook_url': give it to the user" in tool.external_description
