import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import orjson
import pytest
import pytest_asyncio
from prisma.models import AgentPreset
from pydantic import SecretStr

from backend.api.features.library import db as library_db_module
from backend.api.features.orgs.db import get_user_default_team
from backend.copilot.context import set_turn_unattended
from backend.copilot.model import ChatSession
from backend.data.execution import (
    ExecutionStatus,
    GraphExecutionMeta,
    GraphExecutionWithNodes,
)
from backend.data.model import (
    USER_TIMEZONE_NOT_SET,
    APIKeyCredentials,
    CredentialsFieldInfo,
    OAuth2Credentials,
)
from backend.executor.scheduler import GraphExecutionJobInfo
from backend.executor.utils import is_credential_validation_error_message
from backend.util.exceptions import (
    ExpertPrivateTenancyNotFoundError,
    GraphValidationError,
    NotAuthorizedError,
    NotFoundError,
    ScheduleCreatorAccessRevoked,
)

from ._test_data import (
    make_session,
    setup_firecrawl_test_data,
    setup_llm_test_data,
    setup_subagent_test_data,
    setup_test_data,
)
from .models import ErrorResponse, ExecutionStartedResponse, SetupRequirementsResponse
from .run_agent import RunAgentInput, RunAgentTool
from .utils import get_or_create_library_agent

# This is so the formatter doesn't remove the fixture imports
setup_llm_test_data = setup_llm_test_data
setup_test_data = setup_test_data
setup_firecrawl_test_data = setup_firecrawl_test_data
setup_subagent_test_data = setup_subagent_test_data


@pytest.fixture(autouse=True)
def mock_personal_scope_for_unit_tests(request, monkeypatch):
    if "server" not in request.fixturenames:
        monkeypatch.setattr(
            "backend.copilot.tools.utils.orgs_db",
            lambda: MagicMock(
                get_user_default_team=AsyncMock(
                    return_value=("personal-org", "personal-team")
                )
            ),
        )


@pytest_asyncio.fixture(autouse=True, loop_scope="session")
async def schedule_lease_database(request):
    from backend.data.tenancy import (
        connect_live_transaction_lease_database,
        disconnect_live_transaction_lease_database,
    )

    owned = False
    if "server" in request.fixturenames:
        owned = await connect_live_transaction_lease_database()
    try:
        yield
    finally:
        if owned:
            await disconnect_live_transaction_lease_database()


@pytest.fixture(scope="session", autouse=True)
def mock_embedding_functions():
    """Mock embedding functions for all tests to avoid database/API dependencies."""
    with patch(
        "backend.api.features.store.db.ensure_embedding",
        new_callable=AsyncMock,
        return_value=True,
    ):
        yield


@pytest.fixture(autouse=True)
def mock_chat_share_link():
    with patch(
        "backend.copilot.tools.run_agent._safe_link_to_chat_share",
        new_callable=AsyncMock,
    ) as link:
        yield link


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent(setup_test_data):
    """Test that the run_agent tool successfully executes an approved agent"""
    # Use test data from fixture
    user = setup_test_data["user"]
    graph = setup_test_data["graph"]
    store_submission = setup_test_data["store_submission"]

    # Create the tool instance
    tool = RunAgentTool()

    # Build the proper marketplace agent_id format: username/slug
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"

    # Build the session
    session = make_session(user_id=user.id)

    # Execute the tool
    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug=agent_marketplace_id,
        inputs={"test_input": "Hello World"},
        dry_run=False,
        session=session,
    )

    # Verify the response
    assert response is not None
    assert hasattr(response, "output")
    # Parse the result JSON to verify the execution started

    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)
    assert "execution_id" in result_data
    assert "graph_id" in result_data
    assert result_data["graph_id"] == graph.id
    assert "graph_name" in result_data
    assert result_data["graph_name"] == "Test Agent"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_refused_preset_save_still_reports_the_started_run(
    setup_test_data, monkeypatch
):
    """An error here would read as a failed run, and invite a second one."""
    monkeypatch.setattr(library_db_module, "MAX_PRESETS_PER_USER", 0)
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    response = await RunAgentTool().execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug=f"{user.email.split('@')[0]}/{store_submission.slug}",
        inputs={"test_input": "Hello World"},
        dry_run=False,
        save_as_preset=True,
        session=make_session(user_id=user.id),
    )

    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)
    assert result_data["execution_id"]
    assert result_data.get("saved_preset_id") is None
    assert "preset was not saved" in result_data["message"]


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_missing_inputs(setup_test_data):
    """Test that the run_agent tool returns error when inputs are missing"""
    # Use test data from fixture
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    # Create the tool instance
    tool = RunAgentTool()

    # Build the proper marketplace agent_id format
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"

    # Build the session
    session = make_session(user_id=user.id)

    # Execute the tool without required inputs
    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug=agent_marketplace_id,
        inputs={},  # Missing required input
        dry_run=False,
        session=session,
    )

    # Verify that we get an error response
    assert response is not None
    assert hasattr(response, "output")
    # The tool should return an ErrorResponse when setup info indicates not ready

    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)
    assert "message" in result_data


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_invalid_agent_id(setup_test_data):
    """Test that the run_agent tool returns error for invalid agent ID"""
    # Use test data from fixture
    user = setup_test_data["user"]

    # Create the tool instance
    tool = RunAgentTool()

    # Build the session
    session = make_session(user_id=user.id)

    # Execute the tool with invalid agent ID
    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug="invalid/agent-id",
        inputs={"test_input": "Hello World"},
        dry_run=False,
        session=session,
    )

    # Verify that we get an error response
    assert response is not None
    assert hasattr(response, "output")

    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)
    assert "message" in result_data
    assert "not found" in result_data["message"].lower()
    # A slug naming no workflow is an error with the code every tool uses.
    assert result_data.get("error") == "agent_not_found"


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_unavailable_store_version_is_agent_not_found(setup_test_data):
    """A listing whose version is no longer available names no workflow: the
    same agent_not_found as an unknown slug, not a failure."""
    user = setup_test_data["user"]

    with patch(
        "backend.copilot.tools.run_agent.fetch_graph_from_store_slug",
        AsyncMock(side_effect=NotFoundError("version unavailable")),
    ):
        response = await RunAgentTool().execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug="alice/digest",
            inputs={},
            dry_run=False,
            session=make_session(user_id=user.id),
        )

    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)
    assert result_data.get("type") == "error"
    assert result_data.get("error") == "agent_not_found"
    assert "alice/digest" in result_data["message"]


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_unknown_library_agent_id(setup_test_data):
    """A library_agent_id naming nothing is agent_not_found, as in
    view_agent_output."""
    user = setup_test_data["user"]
    unknown = str(uuid.uuid4())

    response = await RunAgentTool().execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        library_agent_id=unknown,
        inputs={},
        dry_run=False,
        session=make_session(user_id=user.id),
    )

    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)
    assert result_data.get("type") == "error"
    assert result_data.get("error") == "agent_not_found"
    assert unknown in result_data["message"]


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_with_llm_credentials(setup_llm_test_data):
    """Test that run_agent works with an agent requiring LLM credentials"""
    # Use test data from fixture
    user = setup_llm_test_data["user"]
    graph = setup_llm_test_data["graph"]
    store_submission = setup_llm_test_data["store_submission"]

    # Create the tool instance
    tool = RunAgentTool()

    # Build the proper marketplace agent_id format
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"

    # Build the session
    session = make_session(user_id=user.id)

    # Execute the tool with a prompt for the LLM
    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug=agent_marketplace_id,
        inputs={"user_prompt": "What is 2+2?"},
        dry_run=False,
        session=session,
    )

    # Verify the response
    assert response is not None
    assert hasattr(response, "output")

    # Parse the result JSON to verify the execution started

    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Should successfully start execution since credentials are available
    assert "execution_id" in result_data
    assert "graph_id" in result_data
    assert result_data["graph_id"] == graph.id
    assert "graph_name" in result_data
    assert result_data["graph_name"] == "LLM Test Agent"


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_shows_available_inputs_when_none_provided(setup_test_data):
    """Test that run_agent returns available inputs when called without inputs or use_defaults."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id)

    # Execute without inputs and without use_defaults
    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug=agent_marketplace_id,
        inputs={},
        use_defaults=False,
        dry_run=False,
        session=session,
    )

    assert response is not None
    assert hasattr(response, "output")
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Should return agent_details type showing available inputs
    assert result_data.get("type") == "agent_details"
    assert "agent" in result_data
    assert "message" in result_data
    # Message should mention inputs
    assert "inputs" in result_data["message"].lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_with_use_defaults(setup_test_data):
    """Test that run_agent executes successfully with use_defaults=True."""
    user = setup_test_data["user"]
    graph = setup_test_data["graph"]
    store_submission = setup_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id)

    # Execute with use_defaults=True (no explicit inputs)
    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug=agent_marketplace_id,
        inputs={},
        use_defaults=True,
        dry_run=False,
        session=session,
    )

    assert response is not None
    assert hasattr(response, "output")
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Should execute successfully
    assert "execution_id" in result_data
    assert result_data["graph_id"] == graph.id


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_missing_credentials(setup_firecrawl_test_data):
    """Test that run_agent returns setup_requirements when credentials are missing."""
    user = setup_firecrawl_test_data["user"]
    store_submission = setup_firecrawl_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id)

    # Execute - user doesn't have firecrawl credentials
    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug=agent_marketplace_id,
        inputs={"url": "https://example.com"},
        dry_run=False,
        session=session,
    )

    assert response is not None
    assert hasattr(response, "output")
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Should return setup_requirements type with missing credentials
    assert result_data.get("type") == "setup_requirements"
    assert "setup_info" in result_data
    setup_info = result_data["setup_info"]
    assert "user_readiness" in setup_info
    assert setup_info["user_readiness"]["has_all_credentials"] is False
    assert len(setup_info["user_readiness"]["missing_credentials"]) > 0


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_missing_sub_agent_credentials(setup_subagent_test_data):
    """An orchestrator agent must surface the credentials its SUB-agents need,
    instead of starting a run in which every sub-agent fails."""
    user = setup_subagent_test_data["user"]
    library_agent = setup_subagent_test_data["library_agent"]

    tool = RunAgentTool()
    session = make_session(
        user_id=user.id,
        organization_id=library_agent.organization_id,
        team_id=library_agent.team_id,
    )

    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        library_agent_id=library_agent.id,
        inputs={"url": "https://example.com"},
        dry_run=False,
        session=session,
    )

    assert response is not None
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    assert result_data.get("type") == "setup_requirements", (
        "Expected the inline setup card for the sub-agent's Firecrawl "
        f"credentials, got: {result_data}"
    )
    missing = result_data["setup_info"]["user_readiness"]["missing_credentials"]
    assert [c["provider"] for c in missing.values()] == ["firecrawl"]


@pytest.mark.asyncio(loop_scope="session")
async def test_run_marketplace_agent_missing_sub_agent_credentials(
    setup_subagent_test_data,
):
    """Same as above via the marketplace slug path, which resolves the graph
    through the store."""
    user = setup_subagent_test_data["user"]
    store_submission = setup_subagent_test_data["store_submission"]

    tool = RunAgentTool()
    session = make_session(user_id=user.id)

    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug=f"{user.email.split('@')[0]}/{store_submission.slug}",
        inputs={"url": "https://example.com"},
        dry_run=False,
        session=session,
    )

    assert response is not None
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    assert result_data.get("type") == "setup_requirements", (
        "Expected the inline setup card for the sub-agent's Firecrawl "
        f"credentials, got: {result_data.get('type')}"
    )
    missing = result_data["setup_info"]["user_readiness"]["missing_credentials"]
    assert [c["provider"] for c in missing.values()] == ["firecrawl"]


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_invalid_slug_format(setup_test_data):
    """Test that run_agent returns error for invalid slug format (no slash)."""
    user = setup_test_data["user"]

    tool = RunAgentTool()
    session = make_session(user_id=user.id)

    # Execute with invalid slug format
    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug="no-slash-here",
        inputs={},
        dry_run=False,
        session=session,
    )

    assert response is not None
    assert hasattr(response, "output")
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Should return error
    assert result_data.get("type") == "error"
    assert "username/agent-name" in result_data["message"]
    assert result_data.get("error") == "missing_identifier"


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_unauthenticated():
    """Test that run_agent returns need_login for unauthenticated users."""
    tool = RunAgentTool()
    # Session has a user_id (session owner), but we test tool execution without user_id
    session = make_session(user_id="test-session-owner")

    # Execute without user_id to test unauthenticated behavior
    response = await tool.execute(
        user_id=None,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug="test/test-agent",
        inputs={},
        dry_run=False,
        session=session,
    )

    assert response is not None
    assert hasattr(response, "output")
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Base tool returns need_login type for unauthenticated users
    assert result_data.get("type") == "need_login"
    assert "sign in" in result_data["message"].lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_schedule_without_cron(setup_test_data):
    """Test that run_agent returns error when scheduling without cron expression."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id)

    # Try to schedule without cron
    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug=agent_marketplace_id,
        inputs={"test_input": "test"},
        schedule_name="My Schedule",
        cron="",  # Empty cron
        dry_run=False,
        session=session,
    )

    assert response is not None
    assert hasattr(response, "output")
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Should return error about missing cron
    assert result_data.get("type") == "error"
    assert "cron" in result_data["message"].lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_schedule_without_name(setup_test_data):
    """Test that run_agent returns error when scheduling without schedule_name."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id)

    # Try to schedule without schedule_name
    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug=agent_marketplace_id,
        inputs={"test_input": "test"},
        schedule_name="",  # Empty name
        cron="0 9 * * *",
        dry_run=False,
        session=session,
    )

    assert response is not None
    assert hasattr(response, "output")
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Should return error about missing schedule_name
    assert result_data.get("type") == "error"
    assert "schedule_name" in result_data["message"].lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_rejects_unknown_input_fields(setup_test_data):
    """Test that run_agent returns input_validation_error for unknown input fields."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id)

    # Execute with unknown input field names
    response = await tool.execute(
        user_id=user.id,
        session_id=str(uuid.uuid4()),
        tool_call_id=str(uuid.uuid4()),
        username_agent_slug=agent_marketplace_id,
        inputs={
            "unknown_field": "some value",
            "another_unknown": "another value",
        },
        dry_run=False,
        session=session,
    )

    assert response is not None
    assert hasattr(response, "output")
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Should return input_validation_error type with unrecognized fields
    assert result_data.get("type") == "input_validation_error"
    assert "unrecognized_fields" in result_data
    assert set(result_data["unrecognized_fields"]) == {
        "another_unknown",
        "unknown_field",
    }
    assert "inputs" in result_data  # Contains the valid schema
    assert "Workflow was not executed" in result_data["message"]


# ---------------------------------------------------------------------------
# Credential-race-condition handling
#
# ``_check_prerequisites`` already catches the common "missing creds" case
# at the top of ``_execute``, but the scheduler / executor re-validates and
# can raise ``GraphValidationError`` if creds were deleted between the
# prereq check and the actual call.  The tool turns these credential
# errors back into the inline ``SetupRequirementsResponse`` so the user
# still gets the credential setup card instead of a generic error.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("unattended", [False, True])
async def test_missing_credentials_reuses_one_credential_scope_snapshot(
    unattended: bool,
):
    """One snapshot still honors session choices and filters the grant hint."""

    field = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["github"],
            "credentials_types": ["api_key"],
            "is_auto_credential": False,
        },
        by_alias=True,
    )
    graph = MagicMock()
    graph.id = "test-graph"
    graph.version = 1
    graph.name = "Test Agent"
    graph.input_schema = {}
    graph.trigger_setup_info = None
    graph.regular_credentials_inputs = {
        "github_api_key": (field, {("node-1", "credentials")}, True)
    }
    store = MagicMock()
    store.scoped.return_value = store
    store.get_all_creds = AsyncMock(
        return_value=[
            APIKeyCredentials(
                id="spare-credential",
                provider="github",
                api_key=SecretStr("secret"),
                title="Spare GitHub",
            ),
            OAuth2Credentials(
                id="wrong-type",
                provider="github",
                access_token=SecretStr("token"),
                scopes=["repo"],
            ),
        ]
    )
    store.get_all_creds.side_effect = [store.get_all_creds.return_value, []]
    credentials_manager = MagicMock(store=store)
    credentials_manager.scoped.return_value = credentials_manager
    experts = MagicMock()
    experts.resolve_private_expert_tenancy = AsyncMock(
        return_value=("expert-org", "expert-team")
    )
    experts.expert_allowed_credential_ids = AsyncMock(return_value=[])
    experts.seeded_expert_credential_ids = AsyncMock(return_value=[])

    with (
        patch(
            "backend.copilot.tools.utils.IntegrationCredentialsManager",
            return_value=credentials_manager,
        ),
        patch(
            "backend.copilot.tools.run_agent.is_unattended_turn",
            return_value=unattended,
        ),
        patch("backend.data.db_accessors.experts_db", return_value=experts),
        patch("backend.copilot.tools.expert_scope.experts_db", return_value=experts),
        patch(
            "backend.copilot.tools.utils.selected_credentials",
            AsyncMock(return_value={}),
        ) as selections,
    ):
        _, response = await RunAgentTool()._check_prerequisites(
            graph=graph,
            user_id="test-user",
            params=RunAgentInput(),
            session_id="test-session",
            expert_id="expert-a",
        )

    if unattended:
        assert isinstance(response, ErrorResponse)
        assert response.error == "missing_credentials"
    else:
        assert isinstance(response, SetupRequirementsResponse)
        grant = response.setup_info.user_readiness.missing_credentials[
            "github_api_key"
        ]["expert_grant"]
        assert [credential["id"] for credential in grant["credentials"]] == [
            "spare-credential"
        ]
    assert "spare-credential" in response.message
    assert "wrong-type" not in response.message
    selections.assert_awaited_once_with("test-session")
    store.scoped.assert_called_once_with("expert-org")
    store.get_all_creds.assert_awaited_once_with("test-user")
    experts.seeded_expert_credential_ids.assert_awaited_once_with(
        "test-user", "expert-a"
    )
    experts.expert_allowed_credential_ids.assert_not_awaited()


def test_is_credential_validation_error_message_recognises_credential_strings():
    """Shared helper should match all credential error strings emitted by
    ``backend.executor.utils._validate_node_input_credentials``."""
    assert is_credential_validation_error_message("These credentials are required")
    assert is_credential_validation_error_message("THESE CREDENTIALS ARE REQUIRED")
    assert is_credential_validation_error_message("Invalid credentials: not found")
    assert is_credential_validation_error_message("Credentials not available: github")
    assert is_credential_validation_error_message("Unknown credentials #abc-123")


def test_is_credential_validation_error_message_rejects_non_credential_strings():
    """Shared helper should ignore unrelated graph validation messages."""
    assert not is_credential_validation_error_message("Input field 'url' is required")
    assert not is_credential_validation_error_message("Block configuration invalid")
    assert not is_credential_validation_error_message("")
    assert not is_credential_validation_error_message("credentials are fine")


@pytest.mark.asyncio(loop_scope="session")
async def test_build_setup_requirements_from_credential_validation_error(
    setup_firecrawl_test_data,
):
    """When the scheduler raises a credential-flavoured GraphValidationError,
    the helper should rebuild the inline setup card from the graph schema."""
    graph = setup_firecrawl_test_data["graph"]
    tool = RunAgentTool()

    # Construct an error in the same shape the executor produces.
    error = GraphValidationError(
        message="Graph is invalid",
        node_errors={"some-node-id": {"credentials": "These credentials are required"}},
    )

    # Race path: all credential fields shown as missing.
    response = await tool._build_setup_requirements_from_validation_error(
        graph=graph,
        error=error,
        session_id="test-session",
        user_id="test-user",
        expert_id=None,
    )

    assert isinstance(response, SetupRequirementsResponse)
    assert response.graph_id == graph.id
    assert response.graph_version == graph.version
    assert response.setup_info.user_readiness.has_all_credentials is False
    assert response.setup_info.user_readiness.ready_to_run is False
    # The firecrawl fixture defines exactly one credential field (firecrawl
    # API key).  Pin the count so fixture drift is caught immediately.
    missing_credentials = response.setup_info.user_readiness.missing_credentials
    assert len(missing_credentials) == 1, (
        f"Expected exactly 1 credential from the firecrawl fixture, "
        f"got {len(missing_credentials)}: {list(missing_credentials.keys())}"
    )
    assert "credentials" in response.message.lower()
    # Message must be action-neutral: this helper is shared by the run
    # path and the schedule path, so hardcoding "scheduling again" would
    # mislead users on the run path.
    assert "scheduling again" not in response.message.lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_build_setup_requirements_shows_all_creds_missing_in_race(
    setup_firecrawl_test_data,
):
    """In the race scenario (prereq passed → creds deleted → executor raised),
    the helper must show ALL credential fields as missing so the user knows
    which accounts need to be reconnected — not an empty missing_credentials map."""
    graph = setup_firecrawl_test_data["graph"]
    tool = RunAgentTool()

    error = GraphValidationError(
        message="Graph is invalid",
        node_errors={"some-node-id": {"credentials": "These credentials are required"}},
    )

    response = await tool._build_setup_requirements_from_validation_error(
        graph=graph,
        error=error,
        session_id="test-session",
        user_id="test-user",
        expert_id=None,
    )

    assert isinstance(response, SetupRequirementsResponse)
    # missing_credentials and requirements["credentials"] must both be non-empty
    # and share the same field keys (both come from build_missing_credentials_from_graph).
    missing = response.setup_info.user_readiness.missing_credentials
    requirements_creds = response.setup_info.requirements["credentials"]
    assert len(missing) > 0
    assert set(missing.keys()) == {c["id"] for c in requirements_creds}


@pytest.mark.asyncio(loop_scope="session")
async def test_build_setup_requirements_returns_none_for_empty_node_errors(
    setup_firecrawl_test_data,
):
    """Empty node_errors={} should fall through (helper returns None) because
    there are no messages to classify as credential-related."""
    graph = setup_firecrawl_test_data["graph"]
    tool = RunAgentTool()

    error = GraphValidationError(
        message="Graph is invalid",
        node_errors={},
    )

    response = await tool._build_setup_requirements_from_validation_error(
        graph=graph,
        error=error,
        session_id="test-session",
        user_id="test-user",
        expert_id=None,
    )

    assert response is None


@pytest.mark.asyncio(loop_scope="session")
async def test_build_setup_requirements_returns_none_for_non_credential_error(
    setup_firecrawl_test_data,
):
    """Non-credential validation errors should fall through to the plain
    ErrorResponse path (helper returns None)."""
    graph = setup_firecrawl_test_data["graph"]
    tool = RunAgentTool()

    error = GraphValidationError(
        message="Graph is invalid",
        node_errors={"some-node-id": {"url": "Input field 'url' is required"}},
    )

    response = await tool._build_setup_requirements_from_validation_error(
        graph=graph,
        error=error,
        session_id="test-session",
        user_id="test-user",
        expert_id=None,
    )

    assert response is None


@pytest.mark.asyncio(loop_scope="session")
async def test_build_setup_requirements_returns_none_for_mixed_errors(
    setup_firecrawl_test_data,
):
    """Mixed credential + structural errors must fall through to the plain
    ErrorResponse path so structural errors are not hidden from the user."""
    graph = setup_firecrawl_test_data["graph"]
    tool = RunAgentTool()

    error = GraphValidationError(
        message="Graph is invalid",
        node_errors={
            "node-a": {"credentials": "These credentials are required"},
            "node-b": {"url": "Input field 'url' is required"},
        },
    )

    response = await tool._build_setup_requirements_from_validation_error(
        graph=graph,
        error=error,
        session_id="test-session",
        user_id="test-user",
        expert_id=None,
    )

    assert response is None


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_schedule_credential_race_returns_setup_card(
    setup_test_data,
):
    """End-to-end: if the scheduler raises a credential GraphValidationError
    after _check_prerequisites passed, the user should still see the
    inline credentials-setup card (not a generic error)."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id)

    fake_scheduler = AsyncMock()
    fake_scheduler.add_execution_schedule.side_effect = GraphValidationError(
        message="Graph is invalid",
        node_errors={"some-node-id": {"credentials": "These credentials are required"}},
    )

    with patch(
        "backend.copilot.tools.run_agent.get_scheduler_client",
        return_value=fake_scheduler,
    ):
        response = await tool.execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug=agent_marketplace_id,
            inputs={"test_input": "value"},
            schedule_name="My Schedule",
            cron="0 9 * * *",
            dry_run=False,
            session=session,
        )

    assert response is not None
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Should surface the inline credential card, NOT a generic error or a
    # link redirecting to the Builder.
    assert result_data.get("type") == "setup_requirements"
    assert "setup_info" in result_data
    assert result_data["setup_info"]["user_readiness"]["ready_to_run"] is False
    # Verify that missing_credentials is present (may be empty for graphs
    # where the DB-stored credential schema doesn't surface input-embedded
    # credentials — the important thing is that the card renders instead of
    # a generic error or Builder redirect).
    assert "missing_credentials" in result_data["setup_info"]["user_readiness"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_schedule_the_scheduler_refuses_its_creator_says_why(
    setup_test_data, caplog
):
    """The scheduler's own check of the creator's access refuses the
    schedule: Otto hears the scheduler's message as it is, not a failure to
    process the request, and nothing is logged as an error."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]
    refusal = (
        "You can no longer run workflows in this workspace, so the "
        "schedule wasn't created."
    )
    fake_scheduler = AsyncMock()
    fake_scheduler.add_execution_schedule.side_effect = ScheduleCreatorAccessRevoked(
        refusal
    )

    with (
        patch(
            "backend.copilot.tools.run_agent.get_scheduler_client",
            return_value=fake_scheduler,
        ),
        caplog.at_level("ERROR", logger="backend.copilot.tools.run_agent"),
    ):
        response = await RunAgentTool().execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug=f"{user.email.split('@')[0]}/{store_submission.slug}",
            inputs={"test_input": "value"},
            schedule_name="My Schedule",
            cron="0 9 * * *",
            dry_run=False,
            session=make_session(user_id=user.id),
        )

    result = orjson.loads(response.output)
    assert (result["message"], result.get("error")) == (refusal, "not_authorized")
    assert [r for r in caplog.records if r.levelname == "ERROR"] == []


@pytest.mark.asyncio(loop_scope="session")
async def test_another_refusal_from_the_scheduler_is_answered_as_a_failure(
    setup_test_data,
):
    """A refusal from the scheduler other than its check of the creator's
    access, such as a job made out for another user, is answered as any
    other failure is, not passed on word for word as that check's is."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]
    other = "User ID does not match the job's user ID"
    fake_scheduler = AsyncMock()
    fake_scheduler.add_execution_schedule.side_effect = NotAuthorizedError(other)

    with patch(
        "backend.copilot.tools.run_agent.get_scheduler_client",
        return_value=fake_scheduler,
    ):
        response = await RunAgentTool().execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug=f"{user.email.split('@')[0]}/{store_submission.slug}",
            inputs={"test_input": "value"},
            schedule_name="My Schedule",
            cron="0 9 * * *",
            dry_run=False,
            session=make_session(user_id=user.id),
        )

    result = orjson.loads(response.output)
    assert result["message"].startswith("Failed to process request")
    assert (result["message"], result.get("error")) != (other, "not_authorized")


@pytest.mark.asyncio(loop_scope="session")
async def test_a_schedule_whose_attach_is_refused_is_answered_as_before(
    setup_test_data,
):
    """An attach the database manager refuses in its own call is a
    NotAuthorizedError too, but its message names only why it was refused:
    answered as any other failure, not passed on as the scheduler's message
    is."""
    from backend.data.scoped_writes import ScopedWriteRefused

    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]
    with patch(
        "backend.copilot.tools.run_agent.get_or_create_library_agent",
        new=AsyncMock(side_effect=ScopedWriteRefused("workspace_access_revoked")),
    ):
        response = await RunAgentTool().execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug=f"{user.email.split('@')[0]}/{store_submission.slug}",
            inputs={"test_input": "value"},
            schedule_name="My Schedule",
            cron="0 9 * * *",
            dry_run=False,
            session=make_session(user_id=user.id),
        )

    result = orjson.loads(response.output)
    assert result["message"].startswith("Failed to process request")


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_schedule_in_expert_session_stamps_expert_id(
    setup_test_data,
    request,
):
    """A schedule created from an expert-scoped chat session must carry the
    session's expert_id, otherwise it never shows on the Team card / expert
    page and archive-time cleanup misses it."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    expert_id = str(uuid.uuid4())
    session = make_session(user_id=user.id, expert_id=expert_id)

    fake_scheduler = AsyncMock()
    fake_scheduler.add_execution_schedule.return_value = GraphExecutionJobInfo(
        id=str(uuid.uuid4()),
        name="My Schedule",
        next_run_time="",
        timezone="UTC",
        user_id=user.id,
        graph_id=str(uuid.uuid4()),
        graph_version=1,
        cron="0 9 * * *",
        input_data={},
        expert_id=expert_id,
    )

    installed = patch(
        "backend.copilot.tools.run_agent.require_installed_workflow",
        new=AsyncMock(return_value=None),
    )
    installed.start()
    request.addfinalizer(installed.stop)
    with patch(
        "backend.copilot.tools.run_agent.get_scheduler_client",
        return_value=fake_scheduler,
    ):
        response = await tool.execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug=agent_marketplace_id,
            inputs={"test_input": "value"},
            schedule_name="My Schedule",
            cron="0 9 * * *",
            dry_run=False,
            session=session,
        )

    assert response is not None
    assert fake_scheduler.add_execution_schedule.await_count == 1
    schedule_kwargs = fake_scheduler.add_execution_schedule.await_args.kwargs
    assert schedule_kwargs["expert_id"] == expert_id


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_schedule_in_plain_session_has_no_expert_id(
    setup_test_data,
):
    """A schedule created from a plain Otto session (no expert) must not
    be expert-attributed — expert_id stays None."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id)

    fake_scheduler = AsyncMock()
    fake_scheduler.add_execution_schedule.return_value = GraphExecutionJobInfo(
        id=str(uuid.uuid4()),
        name="My Schedule",
        next_run_time="",
        timezone="UTC",
        user_id=user.id,
        graph_id=str(uuid.uuid4()),
        graph_version=1,
        cron="0 9 * * *",
        input_data={},
    )

    with patch(
        "backend.copilot.tools.run_agent.get_scheduler_client",
        return_value=fake_scheduler,
    ):
        response = await tool.execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug=agent_marketplace_id,
            inputs={"test_input": "value"},
            schedule_name="My Schedule",
            cron="0 9 * * *",
            dry_run=False,
            session=session,
        )

    assert response is not None
    assert fake_scheduler.add_execution_schedule.await_count == 1
    schedule_kwargs = fake_scheduler.add_execution_schedule.await_args.kwargs
    assert schedule_kwargs["expert_id"] is None


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_schedule_structural_error_returns_error_response(
    setup_test_data,
):
    """End-to-end: if the scheduler raises a GraphValidationError with purely
    structural (non-credential) errors after _check_prerequisites passed, the
    tool must return an ErrorResponse with error='graph_validation_failed' —
    not a setup_requirements card."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id)

    fake_scheduler = AsyncMock()
    fake_scheduler.add_execution_schedule.side_effect = GraphValidationError(
        message="Graph is invalid",
        node_errors={"some-node-id": {"url": "Input field 'url' is required"}},
    )

    with patch(
        "backend.copilot.tools.run_agent.get_scheduler_client",
        return_value=fake_scheduler,
    ):
        response = await tool.execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug=agent_marketplace_id,
            inputs={"test_input": "value"},
            schedule_name="My Schedule",
            cron="0 9 * * *",
            dry_run=False,
            session=session,
        )

    assert response is not None
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Structural errors must fall through to the plain error path — the
    # user should see the validation error, not the credential setup card.
    assert result_data.get("error") == "graph_validation_failed"
    assert result_data.get("type") != "setup_requirements"


@pytest.mark.asyncio(loop_scope="session")
async def test_schedule_prefers_explicit_timezone_over_stored_preference(
    setup_test_data,
):
    """The QA repro: Otto asks for a timezone, confirms it back to the
    user, and the schedule must be created in that one — not the profile's."""
    _, fake_scheduler, _ = await _schedule_with_timezone(
        setup_test_data,
        stored_timezone="Europe/Amsterdam",
        timezone="Europe/London",
    )

    kwargs = fake_scheduler.add_execution_schedule.await_args.kwargs
    assert kwargs["user_timezone"] == "Europe/London"


@pytest.mark.asyncio(loop_scope="session")
async def test_schedule_without_explicit_timezone_uses_stored_preference(
    setup_test_data,
):
    _, fake_scheduler, _ = await _schedule_with_timezone(
        setup_test_data, stored_timezone="Europe/Amsterdam"
    )

    kwargs = fake_scheduler.add_execution_schedule.await_args.kwargs
    assert kwargs["user_timezone"] == "Europe/Amsterdam"


@pytest.mark.asyncio(loop_scope="session")
async def test_schedule_falls_back_to_utc_when_user_has_no_timezone(
    setup_test_data,
):
    _, fake_scheduler, _ = await _schedule_with_timezone(
        setup_test_data, stored_timezone=USER_TIMEZONE_NOT_SET
    )

    kwargs = fake_scheduler.add_execution_schedule.await_args.kwargs
    assert kwargs["user_timezone"] == "UTC"


@pytest.mark.asyncio(loop_scope="session")
async def test_schedule_rejects_invalid_explicit_timezone(setup_test_data):
    """An unknown timezone is refused, never silently downgraded to UTC —
    the model has already told the user which timezone it is scheduling in."""
    response, fake_scheduler, library_agent_spy = await _schedule_with_timezone(
        setup_test_data,
        stored_timezone="Europe/Amsterdam",
        timezone="Mars/Olympus_Mons",
    )

    assert response is not None
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)
    assert result_data.get("error") == "invalid_timezone"
    assert "Mars/Olympus_Mons" in result_data["message"]
    assert fake_scheduler.add_execution_schedule.await_count == 0
    # A rejected schedule must not have added the agent to the user's library.
    assert library_agent_spy.await_count == 0


async def _schedule_with_timezone(
    setup_test_data,
    *,
    stored_timezone: str,
    session: ChatSession | None = None,
    **run_agent_kwargs,
):
    """Schedule an agent and hand back (response, scheduler mock, library-agent spy)."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]
    tool = RunAgentTool()

    fake_scheduler = AsyncMock()
    fake_scheduler.add_execution_schedule.return_value = GraphExecutionJobInfo(
        id=str(uuid.uuid4()),
        name="My Schedule",
        next_run_time="",
        timezone="UTC",
        user_id=user.id,
        graph_id=str(uuid.uuid4()),
        graph_version=1,
        cron="0 10 * * *",
        input_data={},
    )

    library_agent_spy = AsyncMock(wraps=get_or_create_library_agent)

    with (
        patch(
            "backend.copilot.tools.run_agent.get_scheduler_client",
            return_value=fake_scheduler,
        ),
        patch(
            "backend.copilot.tools.run_agent.user_db",
            _fake_user_db(stored_timezone),
        ),
        patch(
            "backend.copilot.tools.run_agent.get_or_create_library_agent",
            library_agent_spy,
        ),
    ):
        response = await tool.execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug=(f"{user.email.split('@')[0]}/{store_submission.slug}"),
            inputs={"test_input": "value"},
            schedule_name="My Schedule",
            cron="0 10 * * *",
            dry_run=False,
            session=session or make_session(user_id=user.id),
            **run_agent_kwargs,
        )
    return response, fake_scheduler, library_agent_spy


def _fake_user_db(stored_timezone: str):
    """Stub ``user_db()`` so the stored timezone under test is exact,
    independent of whatever the shared fixture user happens to carry."""
    fake = MagicMock()
    fake.get_user_by_id = AsyncMock(return_value=MagicMock(timezone=stored_timezone))
    return MagicMock(return_value=fake)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_schedule_answers_with_its_schedule_and_still_saves_a_preset(
    setup_test_data,
):
    """A scheduling call answered as a run, so a client polled the schedule's
    id as one; it now answers with the schedule. Saving a preset, which only
    a started run or schedule does, still happens."""
    # In the user's personal team, where the workflow and its library entry
    # are: a preset is saved only for a workflow reached in the chat's scope.
    user = setup_test_data["user"]
    organization_id, team_id = await get_user_default_team(user.id)
    response, fake_scheduler, _ = await _schedule_with_timezone(
        setup_test_data,
        stored_timezone="UTC",
        session=make_session(
            user_id=user.id, organization_id=organization_id, team_id=team_id
        ),
        save_as_preset=True,
    )

    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)
    try:
        assert result_data["type"] == "schedule_created"
        assert (
            result_data["schedule_id"]
            == fake_scheduler.add_execution_schedule.return_value.id
        )
        assert "execution_id" not in result_data
        assert result_data["name"] == "My Schedule"
        assert result_data["cron"] == "0 10 * * *"
        assert result_data["timezone"] == "UTC"
        assert result_data["saved_preset_id"]
    finally:
        # The preset is real: leave nothing for the session's later tests.
        if preset_id := result_data.get("saved_preset_id"):
            await AgentPreset.prisma().delete_many(where={"id": preset_id})


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_execution_credential_race_returns_setup_card(
    setup_test_data,
):
    """End-to-end: if the executor raises a credential GraphValidationError
    after _check_prerequisites passed, the user should still see the
    inline credentials-setup card (not a generic error)."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id)

    with patch(
        "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
        new_callable=AsyncMock,
        side_effect=GraphValidationError(
            message="Graph is invalid",
            node_errors={
                "some-node-id": {"credentials": "These credentials are required"}
            },
        ),
    ):
        response = await tool.execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug=agent_marketplace_id,
            inputs={"test_input": "value"},
            dry_run=False,
            session=session,
        )

    assert response is not None
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Should surface the inline credential card, NOT a generic error or a
    # link redirecting to the Builder.
    assert result_data.get("type") == "setup_requirements"
    assert "setup_info" in result_data
    assert result_data["setup_info"]["user_readiness"]["ready_to_run"] is False


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_expert_workspace_unavailable_returns_stable_error(
    setup_test_data,
    request,
):
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]
    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id, expert_id="expert-1")

    installed = patch(
        "backend.copilot.tools.run_agent.require_installed_workflow",
        new=AsyncMock(return_value=None),
    )
    installed.start()
    request.addfinalizer(installed.stop)
    with patch(
        "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
        new_callable=AsyncMock,
        side_effect=ExpertPrivateTenancyNotFoundError("expert-1"),
    ):
        response = await tool.execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug=agent_marketplace_id,
            inputs={"test_input": "value"},
            dry_run=False,
            session=session,
        )

    result_data = orjson.loads(response.output)
    assert result_data["error"] == "expert_workspace_unavailable"
    assert result_data["message"] == (
        "Your expert workspace is still being set up. Try again shortly."
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_execution_structural_error_returns_error_response(
    setup_test_data,
):
    """End-to-end: if the executor raises a GraphValidationError with purely
    structural (non-credential) errors after _check_prerequisites passed, the
    tool must return an ErrorResponse with error='graph_validation_failed' —
    not a setup_requirements card and not a silent swallow."""
    user = setup_test_data["user"]
    store_submission = setup_test_data["store_submission"]

    tool = RunAgentTool()
    agent_marketplace_id = f"{user.email.split('@')[0]}/{store_submission.slug}"
    session = make_session(user_id=user.id)

    with patch(
        "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
        new_callable=AsyncMock,
        side_effect=GraphValidationError(
            message="Graph is invalid",
            node_errors={
                "some-node-id": {"url": "Input field 'url' is required"},
            },
        ),
    ):
        response = await tool.execute(
            user_id=user.id,
            session_id=str(uuid.uuid4()),
            tool_call_id=str(uuid.uuid4()),
            username_agent_slug=agent_marketplace_id,
            inputs={"test_input": "value"},
            dry_run=False,
            session=session,
        )

    assert response is not None
    assert isinstance(response.output, str)
    result_data = orjson.loads(response.output)

    # Structural errors must fall through to the plain error path — the
    # user should see the validation error, not the credential setup card.
    assert result_data.get("error") == "graph_validation_failed"
    assert result_data.get("type") != "setup_requirements"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("expert_id", [None, "expert-1"])
async def test_run_agent_attributes_execution_to_session_org(mocker, expert_id):
    """An agent launched from chat must carry the session's full scope.
    Regression: ``_run_agent`` previously always resolved
    ``get_user_default_team`` → runs/credits from an org chat were
    misattributed to the personal org."""
    from unittest.mock import MagicMock

    tool = RunAgentTool()
    session = make_session(user_id="user-1", expert_id=expert_id)
    session.organization_id = "org-from-session"
    session.team_id = "team-from-session"

    lib = MagicMock()
    lib.graph_id = "graph-1"
    lib.graph_version = 1
    lib.name = "Test Agent"
    lib.id = "lib-1"
    lib.organization_id = session.organization_id
    lib.team_id = session.team_id
    library_client = MagicMock()
    library_client.get_library_agent_by_graph_id = AsyncMock(return_value=lib)
    mocker.patch(
        "backend.copilot.tools.run_agent.library_db",
        MagicMock(return_value=library_client),
    )
    mocker.patch(
        "backend.copilot.tools.run_agent.get_or_create_library_agent",
        AsyncMock(return_value=lib),
    )
    mocker.patch(
        "backend.copilot.tools.run_agent._safe_link_to_chat_share", AsyncMock()
    )
    default_team = AsyncMock(return_value=("personal-org", "personal-team"))
    mocker.patch(
        "backend.copilot.tools.utils.orgs_db",
        return_value=MagicMock(get_user_default_team=default_team),
    )

    captured: dict = {}

    async def fake_add(**kwargs):
        captured.update(kwargs)
        execution = MagicMock()
        execution.id = "exec-1"
        return execution

    mocker.patch(
        "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
        side_effect=fake_add,
    )

    graph = MagicMock()
    graph.id = "graph-1"
    graph.version = 1
    graph.name = "Test Agent"

    response = await tool._run_agent(
        user_id="user-1",
        session=session,
        graph=graph,
        graph_credentials={},
        inputs={},
        dry_run=False,
    )

    assert response is not None
    assert captured["organization_id"] == "org-from-session"
    assert captured["team_id"] == "team-from-session"
    assert captured["expert_id"] == expert_id
    default_team.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "origin, dry_run, gate_approved, expected",
    [
        ("interactive", False, False, True),
        (None, False, False, True),
        ("automation", False, False, False),
        ("interactive", True, False, False),
        # The card was the question; the run keeps the graph's own setting.
        ("interactive", False, True, False),
    ],
)
async def test_run_agent_pauses_irreversible_actions_for_attended_chats(
    mocker, origin, dry_run, gate_approved, expected
):
    from backend.copilot.model import ChatSessionMetadata

    tool = RunAgentTool()
    session = make_session(user_id="user-1")
    session.metadata = ChatSessionMetadata(origin=origin)
    session.organization_id = "org-1"

    lib = MagicMock(graph_id="graph-1", graph_version=1, id="lib-1")
    lib.name = "Test Agent"
    mocker.patch(
        "backend.copilot.tools.run_agent.get_or_create_library_agent",
        AsyncMock(return_value=lib),
    )
    mocker.patch("backend.copilot.tools.run_agent.track_chat_outcome")
    mocker.patch(
        "backend.copilot.tools.run_agent._safe_link_to_chat_share", AsyncMock()
    )
    add = mocker.patch(
        "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
        AsyncMock(return_value=MagicMock(id="exec-1")),
    )
    graph = MagicMock(id="graph-1", version=1)
    graph.name = "Test Agent"

    await tool._run_agent(
        user_id="user-1",
        session=session,
        graph=graph,
        graph_credentials={},
        inputs={},
        dry_run=dry_run,
        gate_approved=gate_approved,
    )

    assert add.await_args.kwargs["pause_irreversible_actions"] is expected


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "chain, expected",
    [
        # A sub-session of a person's chat pauses as that chat would.
        (["interactive"], True),
        # So does a sub of a sub of one.
        (["automation-sub", "interactive"], True),
        # A sub of a schedule or an AutoPilot block run does not: unchanged.
        (["automation"], False),
        # One whose chat is gone cannot prove nobody is watching.
        ([], True),
    ],
)
async def test_run_agent_in_a_sub_session_pauses_as_the_chat_it_came_from(
    mocker, chain, expected
):
    from backend.copilot.model import ChatSessionMetadata

    sessions = {}
    for index, origin in enumerate(chain):
        if origin == "automation-sub":
            sessions[f"chat-{index}"] = ChatSessionMetadata(
                origin="automation", delegated_by_session_id=f"chat-{index + 1}"
            )
        else:
            sessions[f"chat-{index}"] = ChatSessionMetadata(origin=origin)

    async def metadata(session_id):
        found = sessions.get(session_id)
        return None if found is None else MagicMock(metadata=found)

    mocker.patch(
        "backend.copilot.model.chat_db",
        return_value=MagicMock(
            get_chat_session_metadata=AsyncMock(side_effect=metadata)
        ),
    )

    tool = RunAgentTool()
    session = make_session(user_id="user-1")
    session.metadata = ChatSessionMetadata(
        origin="automation", delegated_by_session_id="chat-0"
    )
    session.organization_id = "org-1"

    lib = MagicMock(graph_id="graph-1", graph_version=1, id="lib-1")
    lib.name = "Test Agent"
    mocker.patch(
        "backend.copilot.tools.run_agent.get_or_create_library_agent",
        AsyncMock(return_value=lib),
    )
    mocker.patch("backend.copilot.tools.run_agent.track_chat_outcome")
    mocker.patch(
        "backend.copilot.tools.run_agent._safe_link_to_chat_share", AsyncMock()
    )
    add = mocker.patch(
        "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
        AsyncMock(return_value=MagicMock(id="exec-1")),
    )
    graph = MagicMock(id="graph-1", version=1)
    graph.name = "Test Agent"

    await tool._run_agent(
        user_id="user-1",
        session=session,
        graph=graph,
        graph_credentials={},
        inputs={},
        dry_run=False,
    )

    assert add.await_args.kwargs["pause_irreversible_actions"] is expected


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("external_caller", [False, True])
async def test_a_run_an_api_caller_starts_names_no_chat(mocker, external_caller):
    """An MCP call's session is never saved: a run pointing at it would ask its
    approvals there, and pause irreversible blocks on resume for want of it."""
    from backend.data.execution import ExecutionTrigger

    tool = RunAgentTool()
    session = make_session(user_id="user-1")
    session.organization_id = "org-1"
    session.external_caller = external_caller

    lib = MagicMock(graph_id="graph-1", graph_version=1, id="lib-1")
    lib.name = "Test Agent"
    mocker.patch(
        "backend.copilot.tools.run_agent.get_or_create_library_agent",
        AsyncMock(return_value=lib),
    )
    mocker.patch("backend.copilot.tools.run_agent.track_chat_outcome")
    mocker.patch(
        "backend.copilot.tools.run_agent._safe_link_to_chat_share", AsyncMock()
    )
    add = mocker.patch(
        "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
        AsyncMock(return_value=MagicMock(id="exec-1")),
    )
    graph = MagicMock(id="graph-1", version=1)
    graph.name = "Test Agent"

    await tool._run_agent(
        user_id="user-1",
        session=session,
        graph=graph,
        graph_credentials={},
        inputs={},
        dry_run=False,
        gate_approved=False,
    )

    kwargs = add.await_args.kwargs
    if external_caller:
        assert kwargs["trigger"] == ExecutionTrigger.API
        assert kwargs["trigger_ref"] != session.session_id
    else:
        assert kwargs["trigger"] == ExecutionTrigger.COPILOT
        assert kwargs["trigger_ref"] == session.session_id


@pytest.mark.asyncio(loop_scope="session")
async def test_run_agent_personal_session_stays_personal(mocker):
    from unittest.mock import MagicMock

    tool = RunAgentTool()
    session = make_session(user_id="user-1")
    assert session.organization_id is None

    lib = MagicMock()
    lib.graph_id = "graph-1"
    lib.graph_version = 1
    lib.name = "Test Agent"
    lib.id = "lib-1"
    lib.organization_id = None
    lib.team_id = None
    library_client = MagicMock()
    library_client.get_library_agent_by_graph_id = AsyncMock(return_value=lib)
    mocker.patch(
        "backend.copilot.tools.run_agent.library_db",
        MagicMock(return_value=library_client),
    )
    mocker.patch(
        "backend.copilot.tools.run_agent.get_or_create_library_agent",
        AsyncMock(return_value=lib),
    )
    mocker.patch(
        "backend.copilot.tools.run_agent._safe_link_to_chat_share", AsyncMock()
    )
    default_team = AsyncMock(return_value=("personal-org", "personal-team"))
    mocker.patch(
        "backend.copilot.tools.utils.orgs_db",
        return_value=MagicMock(get_user_default_team=default_team),
    )

    captured: dict = {}

    async def fake_add(**kwargs):
        captured.update(kwargs)
        execution = MagicMock()
        execution.id = "exec-1"
        return execution

    mocker.patch(
        "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
        side_effect=fake_add,
    )

    graph = MagicMock()
    graph.id = "graph-1"
    graph.version = 1
    graph.name = "Test Agent"

    response = await tool._run_agent(
        user_id="user-1",
        session=session,
        graph=graph,
        graph_credentials={},
        inputs={},
        dry_run=False,
    )

    assert response is not None
    assert isinstance(response, ExecutionStartedResponse)
    assert captured["organization_id"] is None
    assert captured["team_id"] is None
    default_team.assert_not_called()


async def test_run_agent_redirects_webhook_trigger_agent():
    """A webhook-trigger agent can't be run/scheduled — run_agent returns an
    AgentDetailsResponse (carrying trigger_info) that points Otto to
    setup_agent_webhook_trigger instead of attempting to execute it."""
    from backend.data.graph import GraphTriggerInfo

    from .models import AgentDetailsResponse

    tool = RunAgentTool()
    session = make_session(user_id="webhook-user")

    lib_agent = MagicMock()
    lib_agent.id = "lib-wh"
    lib_agent.graph_id = "graph-wh"
    lib_agent.graph_version = 1
    lib_agent.organization_id = None
    lib_agent.team_id = None

    graph = MagicMock()
    graph.id = "graph-wh"
    graph.name = "PR Notifier"
    graph.description = "Notifies on PRs"
    graph.version = 1
    graph.has_external_trigger = True
    graph.input_schema = {}
    graph.credentials_input_schema = {}
    graph.trigger_setup_info = GraphTriggerInfo(
        provider="github",
        config_schema={
            "type": "object",
            "properties": {"repo": {"type": "string"}},
            "required": ["repo"],
        },
        credentials_input_name="payload_credentials",
    )

    mock_lib_db = MagicMock()
    mock_lib_db.get_library_agent = AsyncMock(return_value=lib_agent)
    mock_graph_db = MagicMock()
    mock_graph_db.get_graph = AsyncMock(return_value=graph)
    add_exec = AsyncMock()

    with (
        patch("backend.copilot.tools.run_agent.library_db", return_value=mock_lib_db),
        patch("backend.copilot.tools.run_agent.graph_db", return_value=mock_graph_db),
        patch(
            "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
            new=add_exec,
        ),
    ):
        result = await tool._execute(
            user_id="webhook-user",
            session=session,
            library_agent_id="lib-wh",
        )

    assert isinstance(result, AgentDetailsResponse)
    assert result.agent.trigger_info is not None
    assert result.agent.execution_options.webhook is True
    assert result.agent.execution_options.manual is False
    assert "setup_agent_webhook_trigger" in result.message
    # It must NOT have attempted to execute the graph.
    mock_graph_db.get_graph.assert_awaited_once()
    add_exec.assert_not_awaited()


# ---- preset_id (run on demand) + save_as_preset (create) ----


@pytest.mark.asyncio(loop_scope="session")
async def test_run_preset_rejects_agent_identifier():
    tool = RunAgentTool()
    session = make_session(user_id="preset-user")
    result = await tool._handle_preset_run(
        "preset-user",
        session,
        RunAgentInput(preset_id="p1", library_agent_id="lib1"),
    )
    assert isinstance(result, ErrorResponse)
    assert "not both" in result.message


@pytest.mark.asyncio(loop_scope="session")
async def test_run_preset_rejects_save_as_preset():
    tool = RunAgentTool()
    session = make_session(user_id="preset-user")
    result = await tool._handle_preset_run(
        "preset-user",
        session,
        RunAgentInput(preset_id="p1", save_as_preset=True),
    )
    assert isinstance(result, ErrorResponse)
    assert "already exists" in result.message


@pytest.mark.asyncio(loop_scope="session")
async def test_run_preset_not_found():
    tool = RunAgentTool()
    session = make_session(user_id="preset-user")
    mock_lib_db = MagicMock()
    mock_lib_db.get_preset = AsyncMock(return_value=None)
    with patch("backend.copilot.tools.run_agent.library_db", return_value=mock_lib_db):
        result = await tool._handle_preset_run(
            "preset-user", session, RunAgentInput(preset_id="missing")
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_not_found"


@pytest.mark.asyncio(loop_scope="session")
async def test_run_preset_executes_with_merged_inputs():
    tool = RunAgentTool()
    session = make_session(user_id="preset-user")
    session.organization_id = "personal-org"
    session.team_id = "personal-team"

    preset = MagicMock()
    preset.id = "p1"
    preset.graph_id = "g1"
    preset.graph_version = 2
    preset.inputs = {"a": 1, "b": 2}
    preset.credentials = {}
    preset.expert_id = None
    preset.organization_id = session.organization_id
    preset.team_id = session.team_id

    graph = MagicMock()
    graph.id = "g1"
    graph.name = "My Agent"
    graph.version = 2
    graph.has_external_trigger = False

    library_agent = MagicMock()
    library_agent.id = "lib1"
    library_agent.graph_id = "g1"
    library_agent.graph_version = 2
    library_agent.name = "My Agent"
    library_agent.organization_id = session.organization_id
    library_agent.team_id = session.team_id

    execution = MagicMock()
    execution.id = "exec1"

    mock_lib_db = MagicMock()
    mock_lib_db.get_preset = AsyncMock(return_value=preset)
    mock_lib_db.get_library_agent_by_graph_id = AsyncMock(return_value=library_agent)
    mock_graph_db = MagicMock()
    mock_graph_db.get_graph = AsyncMock(return_value=graph)
    add_exec = AsyncMock(return_value=execution)

    with (
        patch("backend.copilot.tools.run_agent.library_db", return_value=mock_lib_db),
        patch("backend.copilot.tools.run_agent.graph_db", return_value=mock_graph_db),
        patch(
            "backend.copilot.tools.run_agent.get_or_create_library_agent",
            new=AsyncMock(return_value=library_agent),
        ),
        patch(
            "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
            new=add_exec,
        ),
        patch(
            "backend.copilot.tools.run_agent._safe_link_to_chat_share",
            new=AsyncMock(),
        ),
    ):
        result = await tool._handle_preset_run(
            "preset-user", session, RunAgentInput(preset_id="p1", inputs={"b": 99})
        )

    assert isinstance(result, ExecutionStartedResponse)
    kwargs = add_exec.await_args.kwargs
    assert kwargs["preset_id"] == "p1"
    assert kwargs["inputs"] == {"a": 1, "b": 99}


@pytest.mark.asyncio(loop_scope="session")
async def test_public_marketplace_graph_installs_into_destination_scope():
    tool = RunAgentTool()
    session = make_session(user_id="consumer-1")
    session.organization_id = "destination-org"
    session.team_id = "destination-team"
    graph = MagicMock()
    graph.id = "publisher-graph"
    graph.version = 4
    graph.name = "Public Agent"
    graph.organization_id = "publisher-org"
    graph.team_id = None
    library_agent = MagicMock()
    library_agent.id = "lib-1"
    library_agent.graph_id = graph.id
    library_agent.graph_version = graph.version
    library_agent.name = graph.name
    library_agent.organization_id = session.organization_id
    library_agent.team_id = session.team_id
    library_client = MagicMock()
    library_client.get_library_agent_by_graph_id = AsyncMock(return_value=None)
    install = AsyncMock(return_value=library_agent)
    add_exec = AsyncMock(return_value=MagicMock(id="exec-1"))

    with (
        patch(
            "backend.copilot.tools.run_agent.library_db", return_value=library_client
        ),
        patch(
            "backend.copilot.tools.run_agent.get_or_create_library_agent",
            new=install,
        ),
        patch(
            "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
            new=add_exec,
        ),
        patch(
            "backend.copilot.tools.run_agent._safe_link_to_chat_share",
            new=AsyncMock(),
        ),
    ):
        result = await tool._run_agent(
            user_id="consumer-1",
            session=session,
            graph=graph,
            graph_credentials={},
            inputs={},
            dry_run=False,
        )

    assert isinstance(result, ExecutionStartedResponse)
    install.assert_awaited_once_with(
        graph, "consumer-1", "destination-org", "destination-team"
    )
    assert add_exec.await_args.kwargs["organization_id"] == "destination-org"
    assert add_exec.await_args.kwargs["team_id"] == "destination-team"


@pytest.mark.asyncio(loop_scope="session")
async def test_run_preset_rejects_other_memory_scope():
    tool = RunAgentTool()
    session = make_session(user_id="preset-user", expert_id="expert-a")
    preset = MagicMock(expert_id="expert-b")
    preset.id = "p1"
    mock_lib_db = MagicMock()
    mock_lib_db.get_preset = AsyncMock(return_value=preset)
    mock_graph_db = MagicMock()
    mock_graph_db.get_graph = AsyncMock()

    with (
        patch("backend.copilot.tools.run_agent.library_db", return_value=mock_lib_db),
        patch("backend.copilot.tools.run_agent.graph_db", return_value=mock_graph_db),
    ):
        result = await tool._handle_preset_run(
            "preset-user", session, RunAgentInput(preset_id="p1")
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_not_found"
    mock_graph_db.get_graph.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_expert_session_rejects_autopilot_preset():
    tool = RunAgentTool()
    session = make_session(user_id="preset-user", expert_id="expert-a")
    preset = MagicMock(id="p1", expert_id=None)
    mock_lib_db = MagicMock()
    mock_lib_db.get_preset = AsyncMock(return_value=preset)
    mock_graph_db = MagicMock()
    mock_graph_db.get_graph = AsyncMock()

    with (
        patch("backend.copilot.tools.run_agent.library_db", return_value=mock_lib_db),
        patch("backend.copilot.tools.run_agent.graph_db", return_value=mock_graph_db),
    ):
        result = await tool._handle_preset_run(
            "preset-user", session, RunAgentInput(preset_id="p1")
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_not_found"
    mock_graph_db.get_graph.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_run_preset_rejects_webhook_trigger():
    """A webhook-triggered preset can't be run on demand (it fires on its
    event); reject cleanly without attempting execution."""
    tool = RunAgentTool()
    session = make_session(user_id="preset-user")

    preset = MagicMock()
    preset.id = "p-wh"
    preset.graph_id = "g-wh"
    preset.graph_version = 1
    preset.expert_id = None
    preset.organization_id = None
    preset.team_id = None
    preset.inputs = {"repo": "owner/repo"}
    preset.credentials = {}

    graph = MagicMock()
    graph.id = "g-wh"
    graph.has_external_trigger = True

    mock_lib_db = MagicMock()
    mock_lib_db.get_preset = AsyncMock(return_value=preset)
    mock_graph_db = MagicMock()
    mock_graph_db.get_graph = AsyncMock(return_value=graph)
    add_exec = AsyncMock()

    with (
        patch("backend.copilot.tools.run_agent.library_db", return_value=mock_lib_db),
        patch("backend.copilot.tools.run_agent.graph_db", return_value=mock_graph_db),
        patch(
            "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
            new=add_exec,
        ),
    ):
        result = await tool._handle_preset_run(
            "preset-user", session, RunAgentInput(preset_id="p-wh")
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "preset_is_webhook_trigger"
    add_exec.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_maybe_save_preset_returns_none_when_flag_off():
    tool = RunAgentTool()
    graph = MagicMock()
    graph.id = "g1"
    graph.name = "My Agent"
    graph.version = 1
    result = await tool._maybe_save_preset(
        user_id="u1",
        graph=graph,
        graph_credentials={},
        params=RunAgentInput(),
        session=make_session(user_id="u1"),
    )
    assert result is None


@pytest.mark.asyncio(loop_scope="session")
async def test_maybe_save_preset_creates_with_default_name():
    tool = RunAgentTool()
    graph = MagicMock()
    graph.id = "g1"
    graph.name = "My Agent"
    graph.version = 1

    created = MagicMock()
    created.id = "preset-new"
    mock_lib_db = MagicMock()
    mock_lib_db.create_preset = AsyncMock(return_value=created)
    session = make_session(
        user_id="u1",
        expert_id="expert-1",
        organization_id="org-1",
        team_id="team-1",
    )

    with (
        patch("backend.copilot.tools.run_agent.library_db", return_value=mock_lib_db),
    ):
        result = await tool._maybe_save_preset(
            user_id="u1",
            graph=graph,
            graph_credentials={},
            params=RunAgentInput(save_as_preset=True, inputs={"x": 1}),
            session=session,
        )

    assert result == "preset-new"
    preset_arg = mock_lib_db.create_preset.await_args.kwargs["preset"]
    assert preset_arg.name == "My Agent"
    assert preset_arg.inputs == {"x": 1}
    assert preset_arg.graph_id == "g1"
    assert mock_lib_db.create_preset.await_args.kwargs["expert_id"] == "expert-1"
    assert mock_lib_db.create_preset.await_args.kwargs["organization_id"] == "org-1"
    assert mock_lib_db.create_preset.await_args.kwargs["team_id"] == "team-1"
    # Keyed by an id minted for it: a resend after a lost answer finds the
    # preset this save made.
    preset_id = mock_lib_db.create_preset.await_args.kwargs["preset_id"]
    assert uuid.UUID(preset_id).version == 4


def _completed_run_mocks(
    mocker,
    *,
    outputs: dict,
    node_executions: list | None = None,
    detailed_fetch_error: Exception | None = None,
    node_error_count: int = 0,
):
    """Wire the waited-COMPLETED path: library agent, execution, waiter,
    outputs, and the detailed per-node trace fetch."""
    lib = MagicMock()
    lib.graph_id = "graph-1"
    lib.graph_version = 1
    lib.name = "Test Agent"
    lib.id = "lib-1"
    lib.organization_id = "org-1"
    lib.team_id = "team-1"
    library_client = MagicMock()
    library_client.get_library_agent_by_graph_id = AsyncMock(return_value=lib)
    mocker.patch(
        "backend.copilot.tools.run_agent.library_db",
        MagicMock(return_value=library_client),
    )
    mocker.patch(
        "backend.copilot.tools.run_agent.get_or_create_library_agent",
        AsyncMock(return_value=lib),
    )
    mocker.patch(
        "backend.copilot.tools.run_agent._safe_link_to_chat_share", AsyncMock()
    )
    mocker.patch(
        "backend.copilot.tools.utils.orgs_db",
        return_value=MagicMock(
            get_user_default_team=AsyncMock(return_value=("org-1", "team-1"))
        ),
    )
    execution = MagicMock()
    execution.id = "exec-1"
    mocker.patch(
        "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
        AsyncMock(return_value=execution),
    )
    completed = MagicMock()
    completed.status = ExecutionStatus.COMPLETED
    completed.started_at = None
    completed.ended_at = None
    completed.stats = GraphExecutionMeta.Stats(node_error_count=node_error_count)
    mocker.patch(
        "backend.copilot.tools.run_agent.wait_for_execution",
        AsyncMock(return_value=completed),
    )
    mocker.patch(
        "backend.copilot.tools.run_agent.get_execution_outputs",
        return_value=outputs,
    )
    detailed = MagicMock(spec=GraphExecutionWithNodes)
    detailed.node_executions = node_executions or []
    db = MagicMock()
    if detailed_fetch_error is not None:
        db.get_graph_execution = AsyncMock(side_effect=detailed_fetch_error)
    else:
        db.get_graph_execution = AsyncMock(return_value=detailed)
    mocker.patch(
        "backend.copilot.tools.run_agent.execution_db",
        return_value=db,
    )
    return lib


def _failed_node(node_id: str = "n1") -> "MagicMock":
    from unittest.mock import MagicMock

    ne = MagicMock()
    ne.status = ExecutionStatus.FAILED
    ne.node_id = node_id
    ne.block_id = "block-x"
    ne.output_data = {"error": ["boom exploded"]}
    ne.input_data = {}
    ne.start_time = None
    ne.end_time = None
    return ne


async def _run_waited(mocker, *, dry_run: bool):
    from unittest.mock import MagicMock

    tool = RunAgentTool()
    session = make_session(user_id="user-1")
    session.organization_id = "org-1"
    session.team_id = "team-1"
    graph = MagicMock()
    graph.id = "graph-1"
    graph.version = 1
    graph.name = "Test Agent"
    return await tool._run_agent(
        user_id="user-1",
        session=session,
        graph=graph,
        graph_credentials={},
        inputs={},
        dry_run=dry_run,
        wait_for_result=30,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_completed_run_with_failed_node_warns_and_reports(mocker):
    """A COMPLETED run with a FAILED node must NOT read as success: the
    message carries the warning and the response carries nodes_failed."""
    _completed_run_mocks(
        mocker, outputs={"result": ["ok"]}, node_executions=[_failed_node()]
    )
    response = await _run_waited(mocker, dry_run=False)

    assert "finished with status COMPLETED" in response.message
    assert "FAILED despite the COMPLETED" in response.message
    assert "completed successfully" not in response.message
    assert response.execution.nodes_failed is not None
    assert response.execution.nodes_failed[0]["error"] == "boom exploded"


@pytest.mark.asyncio(loop_scope="session")
async def test_completed_run_with_empty_outputs_warns(mocker):
    _completed_run_mocks(mocker, outputs={}, node_executions=[])
    response = await _run_waited(mocker, dry_run=False)

    assert "produced no outputs" in response.message
    assert "completed successfully" not in response.message


@pytest.mark.asyncio(loop_scope="session")
async def test_healthy_completed_run_reports_success(mocker):
    _completed_run_mocks(mocker, outputs={"result": ["ok"]}, node_executions=[])
    response = await _run_waited(mocker, dry_run=False)

    assert "completed successfully" in response.message
    assert response.execution.nodes_failed is None


@pytest.mark.asyncio(loop_scope="session")
async def test_wet_run_omits_node_trace_dry_run_inlines_it(mocker):
    """The full per-node trace is inlined only on dry runs (LLM debugging);
    wet-run responses stay small."""
    _completed_run_mocks(
        mocker, outputs={"result": ["ok"]}, node_executions=[_failed_node()]
    )
    wet = await _run_waited(mocker, dry_run=False)
    assert wet.execution.node_executions is None

    _completed_run_mocks(
        mocker, outputs={"result": ["ok"]}, node_executions=[_failed_node()]
    )
    dry = await _run_waited(mocker, dry_run=True)
    assert dry.execution.node_executions is not None
    assert dry.execution.node_executions[0]["status"] == "FAILED"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("dry_run", [False, True])
async def test_only_a_real_run_reports_agent_run_success(mocker, dry_run):
    _completed_run_mocks(mocker, outputs={"result": ["ok"]}, node_executions=[])
    mocker.patch("backend.copilot.tools.run_agent.charge_credits", AsyncMock())
    tracked = mocker.patch("backend.copilot.tools.run_agent.track_chat_outcome")

    await _run_waited(mocker, dry_run=dry_run)

    if dry_run:
        tracked.assert_not_called()
    else:
        tracked.assert_called_once_with(
            "user-1",
            mocker.ANY,
            "agent_run_success",
            graph_id="graph-1",
            execution_id="exec-1",
            library_agent_id="lib-1",
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_detailed_fetch_failure_degrades_to_summary(mocker):
    """When the per-node trace fetch raises, the run response still returns
    (summary only) instead of crashing."""
    _completed_run_mocks(
        mocker,
        outputs={"result": ["ok"]},
        detailed_fetch_error=RuntimeError("db down"),
    )
    response = await _run_waited(mocker, dry_run=False)

    assert "completed successfully" in response.message
    assert response.execution.nodes_failed is None


@pytest.mark.asyncio(loop_scope="session")
async def test_detailed_fetch_failure_still_reports_the_runs_failed_nodes(mocker):
    """Without the per-node trace, the run's own failed-node count still keeps
    a COMPLETED run with a failed node from reading as success."""
    _completed_run_mocks(
        mocker,
        outputs={"result": ["ok"]},
        detailed_fetch_error=RuntimeError("db down"),
        node_error_count=1,
    )
    response = await _run_waited(mocker, dry_run=False)

    assert "1 node(s) FAILED despite the COMPLETED" in response.message
    assert "completed successfully" not in response.message


@pytest.mark.asyncio(loop_scope="session")
async def test_run_preset_refuses_uninstalled_workflow_for_expert():
    from backend.copilot.tools.run_agent import RunAgentInput

    tool = RunAgentTool()
    session = make_session(user_id="preset-user", expert_id="expert-a")
    # Saved in the chat's workspace, so only the installed gate can refuse it.
    preset = MagicMock(
        expert_id="expert-a",
        graph_id="graph-out",
        graph_version=1,
        inputs={},
        organization_id=session.organization_id,
        team_id=session.team_id,
    )
    lib_db = MagicMock()
    lib_db.get_preset = AsyncMock(return_value=preset)
    graph_db_mock = MagicMock()
    graph_db_mock.get_graph = AsyncMock(
        return_value=MagicMock(id="graph-out", name="Outside", version=1)
    )
    experts = MagicMock()
    experts.get_expert = AsyncMock(
        return_value=MagicMock(
            workflows=[MagicMock(library_agent_id="lib-in", graph_id="graph-in")]
        )
    )
    add_exec = AsyncMock()
    with (
        patch("backend.copilot.tools.run_agent.library_db", return_value=lib_db),
        patch("backend.copilot.tools.run_agent.graph_db", return_value=graph_db_mock),
        patch("backend.copilot.tools.expert_scope.experts_db", return_value=experts),
        patch(
            "backend.copilot.tools.run_agent.execution_utils.add_graph_execution",
            new=add_exec,
        ),
    ):
        result = await tool._handle_preset_run(
            "preset-user", session, RunAgentInput(preset_id="p1")
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "workflow_not_installed"
    add_exec.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_validation_error_card_carries_expert_grants(
    setup_firecrawl_test_data,
):
    """The race-path card is an expert connect card like every other one, so
    the row must not fall back to the account's credential."""
    graph = setup_firecrawl_test_data["graph"]
    tool = RunAgentTool()
    error = GraphValidationError(
        message="Graph is invalid",
        node_errors={"some-node-id": {"credentials": "These credentials are required"}},
    )

    async def annotate(user_id, expert_id, missing):
        return {
            key: {**entry, "expert_grant": {"expert_id": expert_id, "credentials": []}}
            for key, entry in missing.items()
        }

    with patch(
        "backend.copilot.tools.run_agent.annotate_expert_grants", side_effect=annotate
    ):
        response = await tool._build_setup_requirements_from_validation_error(
            graph=graph,
            error=error,
            session_id="test-session",
            user_id="test-user",
            expert_id="expert-a",
        )

    assert isinstance(response, SetupRequirementsResponse)
    missing = response.setup_info.user_readiness.missing_credentials
    assert all(
        entry["expert_grant"]["expert_id"] == "expert-a" for entry in missing.values()
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_validation_race_on_a_scheduled_turn_fails_instead_of_asking():
    """A preset's stale credential reaches the race handler without the
    prerequisite check; on a turn nobody watches, a setup card would never
    be answered, so the step must fail naming the provider (SECRT-2804)."""
    graph = MagicMock(id="graph-1", version=1)
    graph.name = "Daily Scraper"
    error = GraphValidationError(
        message="Graph is invalid",
        node_errors={"some-node-id": {"credentials": "These credentials are required"}},
    )
    session = make_session("test-user")
    session.metadata.origin = "automation"

    async def turn():
        set_turn_unattended(session, scheduled=False)
        return await RunAgentTool()._handle_graph_validation_race(
            error=error,
            graph=graph,
            user_id="test-user",
            session_id=session.session_id,
            action_verb="running",
        )

    with patch(
        "backend.copilot.tools.run_agent.build_missing_credentials_from_graph",
        return_value={"credentials": {"provider": "firecrawl"}},
    ):
        response = await asyncio.create_task(turn())

    assert isinstance(response, ErrorResponse)
    assert response.error == "missing_credentials"
    assert "firecrawl" in response.message
