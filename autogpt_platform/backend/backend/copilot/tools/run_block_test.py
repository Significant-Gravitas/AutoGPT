"""Tests for block execution guards and input validation in RunBlockTool."""

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.blocks._base import BlockType
from backend.copilot.context import _current_permissions
from backend.copilot.permissions import CopilotPermissions
from backend.data.model import APIKeyCredentials
from backend.integrations.providers import ProviderName

from ._test_data import make_session
from .models import (
    BlockDetailsResponse,
    BlockOutputResponse,
    ErrorResponse,
    InputValidationErrorResponse,
    ReviewRequiredResponse,
)
from .run_block import RunBlockTool

_TEST_USER_ID = "test-user-run-block"


def _credential_lease(credentials) -> MagicMock:
    """The lease a block run holds on its stored credential while it runs."""
    lease = MagicMock(credentials=credentials, is_active=True)
    lease.release = AsyncMock()
    lease.validate = AsyncMock()

    async def wait_for_failure():
        await asyncio.Event().wait()

    lease.wait_for_failure = wait_for_failure
    return lease


def _credentials_manager(acquire_lease: AsyncMock) -> MagicMock:
    """The credentials manager, scoped to the run's organization."""
    manager = MagicMock()
    manager.scoped.return_value = manager
    manager.acquire_lease = acquire_lease
    return manager


@pytest.fixture(autouse=True)
def _no_pending_reviews():
    """No test here seeds a review; unstubbed, this lookup is an RPC to a database
    manager that only an earlier test's ``server`` fixture would have started."""
    reviews = MagicMock()
    reviews.get_pending_reviews_for_chat_session = AsyncMock(return_value=[])
    with patch("backend.copilot.tools.helpers.review_db", return_value=reviews):
        yield


def make_mock_block(
    block_id: str, name: str, block_type: BlockType, disabled: bool = False
):
    """Create a mock block for testing."""
    mock = MagicMock()
    mock.id = block_id
    mock.name = name
    mock.block_type = block_type
    mock.disabled = disabled
    mock.is_irreversible_action = False
    mock.input_schema = MagicMock()
    mock.input_schema.jsonschema.return_value = {"properties": {}, "required": []}
    mock.input_schema.get_credentials_fields_info.return_value = {}
    mock.input_schema.get_credentials_fields.return_value = {}

    async def _no_review(input_data, **kwargs):
        return False, input_data

    mock.is_block_exec_need_review = _no_review
    return mock


def make_mock_block_with_schema(
    block_id: str,
    name: str,
    input_properties: dict,
    required_fields: list[str],
    output_properties: dict | None = None,
):
    """Create a mock block with a defined input/output schema for validation tests."""
    mock = MagicMock()
    mock.id = block_id
    mock.name = name
    mock.block_type = BlockType.STANDARD
    mock.disabled = False
    mock.is_irreversible_action = False
    mock.description = f"Test block: {name}"

    input_schema = {
        "properties": input_properties,
        "required": required_fields,
    }
    mock.input_schema = MagicMock()
    mock.input_schema.jsonschema.return_value = input_schema
    mock.input_schema.get_credentials_fields_info.return_value = {}
    mock.input_schema.get_credentials_fields.return_value = {}
    mock.input_schema.validate_data.return_value = None

    output_schema = {
        "properties": output_properties or {"result": {"type": "string"}},
    }
    mock.output_schema = MagicMock()
    mock.output_schema.jsonschema.return_value = output_schema

    # Default: no review needed, pass through input_data unchanged
    async def _no_review(input_data, **kwargs):
        return False, input_data

    mock.is_block_exec_need_review = _no_review

    return mock


class TestRunBlockFiltering:
    """Tests for block execution guards in RunBlockTool."""

    @pytest.mark.asyncio(loop_scope="session")
    async def test_excluded_block_type_returns_error(self):
        """Attempting to execute a block with excluded BlockType returns error."""
        session = make_session(user_id=_TEST_USER_ID)

        input_block = make_mock_block("input-block-id", "Input Block", BlockType.INPUT)

        with patch(
            "backend.copilot.tools.helpers.get_block",
            return_value=input_block,
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="input-block-id",
                input_data={},
                dry_run=False,
            )

        assert isinstance(response, ErrorResponse)
        assert "cannot be run directly" in response.message
        assert "designed for use within workflows only" in response.message

    @pytest.mark.asyncio(loop_scope="session")
    async def test_excluded_block_id_returns_error(self):
        """Attempting to execute OrchestratorBlock returns error."""
        session = make_session(user_id=_TEST_USER_ID)

        orchestrator_id = "3b191d9f-356f-482d-8238-ba04b6d18381"
        smart_block = make_mock_block(
            orchestrator_id, "Orchestrator", BlockType.STANDARD
        )

        with patch(
            "backend.copilot.tools.helpers.get_block",
            return_value=smart_block,
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id=orchestrator_id,
                input_data={},
                dry_run=False,
            )

        assert isinstance(response, ErrorResponse)
        assert "cannot be run directly" in response.message

    @pytest.mark.asyncio(loop_scope="session")
    async def test_block_denied_by_permissions_returns_error(self):
        """A block denied by CopilotPermissions returns an ErrorResponse."""
        session = make_session(user_id=_TEST_USER_ID)
        # NB: must not match any id in COPILOT_EXCLUDED_BLOCK_IDS — we want
        # the permissions guard to fire, not the exclusion guard.
        block_id = "11111111-2222-3333-4444-555555555555"
        standard_block = make_mock_block(block_id, "HTTP Request", BlockType.STANDARD)

        perms = CopilotPermissions(blocks=[block_id], blocks_exclude=True)
        token = _current_permissions.set(perms)
        try:
            with patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=standard_block,
            ):
                tool = RunBlockTool()
                response = await tool._execute(
                    user_id=_TEST_USER_ID,
                    session=session,
                    block_id=block_id,
                    input_data={},
                    dry_run=False,
                )
        finally:
            _current_permissions.reset(token)

        assert isinstance(response, ErrorResponse)
        assert "not permitted" in response.message

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_block_acting_with_a_provider_outside_the_ceiling_is_refused(
        self,
    ):
        """Denying ``github`` to the run denies its GitHub blocks too, not
        only the sandbox's placeholders."""
        session = make_session(user_id=_TEST_USER_ID)
        block_id = "11111111-2222-3333-4444-666666666666"
        github_block = make_mock_block(block_id, "Create PR", BlockType.STANDARD)
        github_block.input_schema.get_credentials_fields_info.return_value = {
            "credentials": MagicMock(provider=frozenset({ProviderName.GITHUB}))
        }

        perms = CopilotPermissions(providers=["github"], providers_exclude=True)
        token = _current_permissions.set(perms)
        try:
            with (
                patch(
                    "backend.copilot.tools.helpers.get_block",
                    return_value=github_block,
                ),
                patch(
                    "backend.copilot.tools.helpers.match_credentials_to_requirements",
                    return_value=({}, []),
                ),
            ):
                response = await RunBlockTool()._execute(
                    user_id=_TEST_USER_ID,
                    session=session,
                    block_id=block_id,
                    input_data={},
                    dry_run=False,
                )
        finally:
            _current_permissions.reset(token)

        assert isinstance(response, ErrorResponse)
        assert "GitHub account" in response.message
        assert "not permitted" in response.message

    @pytest.mark.asyncio(loop_scope="session")
    async def test_allowed_by_permissions_passes_guard(self):
        """A block explicitly allowed by a whitelist CopilotPermissions passes the guard."""
        session = make_session(user_id=_TEST_USER_ID)
        block_id = "c069dc6b-c3ed-4c12-b6e5-d47361e64ce6"
        standard_block = make_mock_block(block_id, "HTTP Request", BlockType.STANDARD)

        perms = CopilotPermissions(blocks=[block_id], blocks_exclude=False)
        token = _current_permissions.set(perms)
        try:
            with (
                patch(
                    "backend.copilot.tools.helpers.get_block",
                    return_value=standard_block,
                ),
                patch(
                    "backend.copilot.tools.helpers.match_credentials_to_requirements",
                    return_value=({}, []),
                ),
            ):
                tool = RunBlockTool()
                response = await tool._execute(
                    user_id=_TEST_USER_ID,
                    session=session,
                    block_id=block_id,
                    input_data={},
                    dry_run=False,
                )
        finally:
            _current_permissions.reset(token)

        # Must NOT be blocked by permissions — assert it's not a permission error
        assert (
            not isinstance(response, ErrorResponse)
            or "not permitted" not in response.message
        )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_non_excluded_block_passes_guard(self):
        """A standard block passes the filtering guard and reaches the schema preview."""
        session = make_session(user_id=_TEST_USER_ID)

        standard_block = make_mock_block_with_schema(
            block_id="standard-id",
            name="HTTP Request",
            input_properties={"url": {"type": "string"}},
            required_fields=["url"],
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=standard_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="standard-id",
                input_data={},
                dry_run=False,
            )

        assert isinstance(response, BlockDetailsResponse)


class TestRunBlockInputValidation:
    """Tests for input field validation in RunBlockTool.

    run_block rejects unknown input field names with InputValidationErrorResponse,
    preventing silent failures where incorrect keys would be ignored and the block
    would execute with default values instead of the caller's intended values.
    """

    @pytest.mark.asyncio(loop_scope="session")
    async def test_unknown_input_fields_are_rejected(self):
        """run_block rejects unknown input fields instead of silently ignoring them."""
        session = make_session(user_id=_TEST_USER_ID)

        mock_block = make_mock_block_with_schema(
            block_id="ai-text-gen-id",
            name="AI Text Generator",
            input_properties={
                "prompt": {"type": "string", "description": "The prompt to send"},
                "model": {
                    "type": "string",
                    "description": "The LLM model to use",
                    "default": "gpt-4o-mini",
                },
                "sys_prompt": {
                    "type": "string",
                    "description": "System prompt",
                    "default": "",
                },
            },
            required_fields=["prompt"],
            output_properties={"response": {"type": "string"}},
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="ai-text-gen-id",
                input_data={
                    "prompt": "Write a haiku about coding",
                    "LLM_Model": "claude-opus-4-6",
                },
                dry_run=False,
            )

        assert isinstance(response, InputValidationErrorResponse)
        assert "LLM_Model" in response.unrecognized_fields
        assert "Block was not executed" in response.message
        assert "inputs" in response.model_dump()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_multiple_wrong_keys_are_all_reported(self):
        """All unrecognized field names are reported in a single error response."""
        session = make_session(user_id=_TEST_USER_ID)

        mock_block = make_mock_block_with_schema(
            block_id="ai-text-gen-id",
            name="AI Text Generator",
            input_properties={
                "prompt": {"type": "string"},
                "model": {"type": "string", "default": "gpt-4o-mini"},
                "sys_prompt": {"type": "string", "default": ""},
                "retry": {"type": "integer", "default": 3},
            },
            required_fields=["prompt"],
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="ai-text-gen-id",
                input_data={
                    "prompt": "Hello",
                    "llm_model": "claude-opus-4-6",
                    "system_prompt": "Be helpful",
                    "retries": 5,
                },
                dry_run=False,
            )

        assert isinstance(response, InputValidationErrorResponse)
        assert set(response.unrecognized_fields) == {
            "llm_model",
            "system_prompt",
            "retries",
        }
        assert "Block was not executed" in response.message

    @pytest.mark.asyncio(loop_scope="session")
    async def test_unknown_fields_rejected_even_with_missing_required(self):
        """Unknown fields are caught before the missing-required-fields check."""
        session = make_session(user_id=_TEST_USER_ID)

        mock_block = make_mock_block_with_schema(
            block_id="ai-text-gen-id",
            name="AI Text Generator",
            input_properties={
                "prompt": {"type": "string"},
                "model": {"type": "string", "default": "gpt-4o-mini"},
            },
            required_fields=["prompt"],
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="ai-text-gen-id",
                input_data={
                    "LLM_Model": "claude-opus-4-6",
                },
                dry_run=False,
            )

        assert isinstance(response, InputValidationErrorResponse)
        assert "LLM_Model" in response.unrecognized_fields

    @pytest.mark.asyncio(loop_scope="session")
    async def test_correct_inputs_still_execute(self):
        """Correct input field names pass validation and the block executes."""
        session = make_session(user_id=_TEST_USER_ID)

        mock_block = make_mock_block_with_schema(
            block_id="ai-text-gen-id",
            name="AI Text Generator",
            input_properties={
                "prompt": {"type": "string"},
                "model": {"type": "string", "default": "gpt-4o-mini"},
            },
            required_fields=["prompt"],
        )

        async def mock_execute(input_data, **kwargs):
            yield "response", "Generated text"

        mock_block.execute = mock_execute

        mock_workspace_db = MagicMock()
        mock_workspace_db.get_or_create_workspace = AsyncMock(
            return_value=MagicMock(id="test-workspace-id")
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
            patch(
                "backend.copilot.tools.helpers.workspace_db",
                return_value=mock_workspace_db,
            ),
        ):
            tool = RunBlockTool()

            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="ai-text-gen-id",
                input_data={
                    "prompt": "Write a haiku",
                    "model": "gpt-4o-mini",
                },
                dry_run=False,
            )

        assert isinstance(response, BlockOutputResponse)
        assert response.success is True

    @pytest.mark.asyncio(loop_scope="session")
    async def test_missing_required_fields_returns_details(self):
        """Missing required fields returns BlockDetailsResponse with schema."""
        session = make_session(user_id=_TEST_USER_ID)

        mock_block = make_mock_block_with_schema(
            block_id="ai-text-gen-id",
            name="AI Text Generator",
            input_properties={
                "prompt": {"type": "string"},
                "model": {"type": "string", "default": "gpt-4o-mini"},
            },
            required_fields=["prompt"],
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
        ):
            tool = RunBlockTool()

            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="ai-text-gen-id",
                input_data={
                    "model": "gpt-4o-mini",
                },
                dry_run=False,
            )

        assert isinstance(response, BlockDetailsResponse)

    @pytest.mark.asyncio(loop_scope="session")
    async def test_validate_only_returns_block_details_without_executing(self):
        """validate_only=True returns BlockDetailsResponse and never calls execute."""
        session = make_session(user_id=_TEST_USER_ID)

        # Block with zero required fields — would normally execute on {}.
        mock_block = make_mock_block_with_schema(
            block_id="noop-id",
            name="Noop",
            input_properties={"optional": {"type": "string"}},
            required_fields=[],
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
            patch(
                "backend.copilot.tools.run_block.execute_block",
                new_callable=AsyncMock,
            ) as mock_exec,
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="noop-id",
                input_data={},
                validate_only=True,
            )

        assert isinstance(response, BlockDetailsResponse)
        assert "all required inputs provided" in response.message
        mock_exec.assert_not_awaited()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_validate_only_reports_missing_required(self):
        """validate_only surfaces missing required fields without executing."""
        session = make_session(user_id=_TEST_USER_ID)

        mock_block = make_mock_block_with_schema(
            block_id="needs-prompt-id",
            name="AI Gen",
            input_properties={"prompt": {"type": "string"}},
            required_fields=["prompt"],
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
            patch(
                "backend.copilot.tools.run_block.execute_block",
                new_callable=AsyncMock,
            ) as mock_exec,
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="needs-prompt-id",
                input_data={},
                validate_only=True,
            )

        assert isinstance(response, BlockDetailsResponse)
        assert "'prompt'" in response.message
        mock_exec.assert_not_awaited()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_validate_only_bypasses_picker_setup_card(self):
        """Regression guard for Sentry r3135709745: validate_only=True on a
        block with missing picker-backed required fields must NOT return a
        SetupRequirementsResponse (that would render the picker, violating
        the no-side-effects contract). BlockDetailsResponse instead."""
        session = make_session(user_id=_TEST_USER_ID)

        mock_block = make_mock_block_with_schema(
            block_id="sheets-read-id",
            name="Google Sheets Read",
            input_properties={
                "spreadsheet": {
                    "type": "object",
                    "format": "google-drive-picker",
                    "auto_credentials": {"provider": "google"},
                },
                "range": {"type": "string"},
            },
            required_fields=["spreadsheet", "range"],
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
            patch(
                "backend.copilot.tools.run_block.execute_block",
                new_callable=AsyncMock,
            ) as mock_exec,
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="sheets-read-id",
                input_data={"range": "Sheet1!A1:Z100"},
                validate_only=True,
            )

        from .models import SetupRequirementsResponse

        assert not isinstance(response, SetupRequirementsResponse)
        assert isinstance(response, BlockDetailsResponse)
        assert "'spreadsheet'" in response.message
        mock_exec.assert_not_awaited()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_missing_picker_field_returns_setup_requirements(self):
        """When a missing required field is picker-backed, skip the schema
        preview and return SetupRequirementsResponse directly so the
        frontend renders the picker inline."""
        from .models import SetupRequirementsResponse

        session = make_session(user_id=_TEST_USER_ID)

        mock_block = make_mock_block_with_schema(
            block_id="sheets-read-id",
            name="Google Sheets Read",
            input_properties={
                "spreadsheet": {
                    "type": "object",
                    "format": "google-drive-picker",
                    "google_drive_picker_config": {
                        "allowed_views": ["SPREADSHEETS"],
                    },
                    "auto_credentials": {"provider": "google"},
                },
                "range": {"type": "string"},
            },
            required_fields=["spreadsheet", "range"],
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
        ):
            tool = RunBlockTool()

            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="sheets-read-id",
                input_data={"range": "Sheet1!A1:Z100"},
                dry_run=False,
            )

        assert isinstance(response, SetupRequirementsResponse)
        # The card shows this line to the user, so it names the field by its
        # title (the key here, since the schema gives none), never quoted.
        assert response.message == (
            "Choose your spreadsheet in the card below. The step runs again "
            "with your choice."
        )
        inputs = response.setup_info.requirements["inputs"]
        picker_field = next((i for i in inputs if i["name"] == "spreadsheet"), None)
        assert picker_field is not None
        assert picker_field["format"] == "google-drive-picker"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_missing_credentials_card_carries_no_plain_inputs(self):
        """A connect card is only a connect card: the block's ordinary inputs
        are collected in chat, so the setup card must not ship a form for
        them alongside the credentials."""
        from backend.data.model import CredentialsFieldInfo

        from .models import SetupRequirementsResponse

        session = make_session(user_id=_TEST_USER_ID)

        mock_block = make_mock_block_with_schema(
            block_id="github-search-id",
            name="GitHub Search Issues",
            input_properties={
                "term": {"type": "string"},
                "limit": {"type": "integer", "default": 10, "advanced": True},
            },
            required_fields=["term"],
        )
        info = CredentialsFieldInfo(
            credentials_provider=frozenset({"github"}),
            credentials_types=frozenset({"api_key"}),
        )
        mock_block.input_schema.get_credentials_fields_info.return_value = {
            "credentials": info
        }
        mock_block.input_schema.get_credentials_fields.return_value = {
            "credentials": MagicMock()
        }
        mock_block.input_schema.get_required_fields.return_value = {
            "credentials",
            "term",
        }

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, [MagicMock()]),
            ),
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="github-search-id",
                input_data={"term": "login bug"},
            )

        assert isinstance(response, SetupRequirementsResponse)
        assert "credentials" in response.setup_info.user_readiness.missing_credentials
        assert response.setup_info.requirements["inputs"] == []

    @pytest.mark.asyncio(loop_scope="session")
    async def test_missing_credentials_card_keeps_picker_inputs(self):
        """Picker-backed fields are the one input the chat cannot supply, so
        they stay on the card next to the credentials."""
        from backend.data.model import CredentialsFieldInfo

        from .models import SetupRequirementsResponse

        session = make_session(user_id=_TEST_USER_ID)

        mock_block = make_mock_block_with_schema(
            block_id="sheets-read-id",
            name="Google Sheets Read",
            input_properties={
                "spreadsheet": {
                    "type": "object",
                    "format": "google-drive-picker",
                },
                "range": {"type": "string"},
            },
            required_fields=["spreadsheet", "range"],
        )
        info = CredentialsFieldInfo(
            credentials_provider=frozenset({"google"}),
            credentials_types=frozenset({"oauth2"}),
        )
        mock_block.input_schema.get_credentials_fields_info.return_value = {
            "credentials": info
        }
        mock_block.input_schema.get_credentials_fields.return_value = {
            "credentials": MagicMock()
        }
        mock_block.input_schema.get_required_fields.return_value = {
            "credentials",
            "spreadsheet",
            "range",
        }

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, [MagicMock()]),
            ),
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="sheets-read-id",
                input_data={"range": "Sheet1!A1:Z100"},
            )

        assert isinstance(response, SetupRequirementsResponse)
        names = [i["name"] for i in response.setup_info.requirements["inputs"]]
        assert names == ["spreadsheet"]


class TestRunBlockSensitiveAction:
    """Tests for sensitive action HITL review in RunBlockTool.

    run_block calls is_block_exec_need_review() explicitly before execution.
    When review is needed (should_pause=True), ReviewRequiredResponse is returned.
    """

    @pytest.mark.asyncio(loop_scope="session")
    async def test_sensitive_block_paused_returns_review_required(self):
        """When is_block_exec_need_review returns should_pause=True, ReviewRequiredResponse is returned."""
        session = make_session(user_id=_TEST_USER_ID)

        input_data = {
            "repo_url": "https://github.com/test/repo",
            "branch": "feature-branch",
        }
        mock_block = make_mock_block_with_schema(
            block_id="delete-branch-id",
            name="Delete Branch",
            input_properties={
                "repo_url": {"type": "string"},
                "branch": {"type": "string"},
            },
            required_fields=["repo_url", "branch"],
        )
        mock_block.is_irreversible_action = True
        mock_block.is_block_exec_need_review = AsyncMock(
            return_value=(True, input_data)
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="delete-branch-id",
                input_data=input_data,
                dry_run=False,
            )

        assert isinstance(response, ReviewRequiredResponse)
        assert "requires human review" in response.message
        assert "resume_capability" in response.message
        assert response.block_name == "Delete Branch"

    async def _paused(
        self, input_data: dict, session=None
    ) -> tuple[ReviewRequiredResponse, AsyncMock]:
        """Gmail Send run with a review required: its output, and the mock that
        opened the review with the input it was given."""
        mock_block = make_mock_block_with_schema(
            block_id="gmail-send-id",
            name="Gmail Send",
            input_properties={key: {"type": "string"} for key in input_data},
            required_fields=list(input_data),
        )
        mock_block.is_irreversible_action = True
        mock_block.is_block_exec_need_review = AsyncMock(
            return_value=(True, input_data)
        )
        with (
            patch("backend.copilot.tools.helpers.get_block", return_value=mock_block),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
        ):
            response = await RunBlockTool()._execute(
                user_id=_TEST_USER_ID,
                session=session or make_session(user_id=_TEST_USER_ID),
                block_id="gmail-send-id",
                input_data=input_data,
                dry_run=False,
            )
        assert isinstance(response, ReviewRequiredResponse)
        return response, mock_block.is_block_exec_need_review

    @pytest.mark.asyncio(loop_scope="session")
    async def test_the_review_tells_the_model_where_its_card_is(self):
        """The reply after a review points to the card in this chat and on
        Home, never to another chat or a second call to raise it again."""
        response, _ = await self._paused({"to": "ada@example.com"})

        assert "bottom of this chat" in response.message
        assert "Needs you on Home" in response.message
        assert "Never say it is in another chat" in response.message
        assert "don't repeat this call to raise it again" in response.message

    @pytest.mark.asyncio(loop_scope="session")
    async def test_on_a_chat_platform_the_review_points_to_home(self):
        """A chat platform posts no card for a block review, so the reply must
        not send the user to the bottom of a chat that has none."""
        session = make_session(user_id=_TEST_USER_ID)
        session.metadata = session.metadata.model_copy(
            update={"source_platform": "discord"}
        )

        response, _ = await self._paused({"to": "ada@example.com"}, session)

        assert "No approval card is posted on this platform" in response.message
        assert "Needs you on Home" in response.message
        assert "bottom of this chat" not in response.message

    @pytest.mark.asyncio(loop_scope="session")
    async def test_the_review_keeps_the_input_the_stream_previews(self):
        """The card reads the input from the review, so the review is written
        with all of it while the tool output carries a preview."""
        body = "<p>" + "Hello. " * 1_400 + "</p>"
        input_data = {"to": "ada@example.com", "body": body}

        response, opened = await self._paused(input_data)

        assert opened.await_args.args[0] == input_data
        assert response.input_data == {
            "to": "ada@example.com",
            "body": f"<{len(body):,} chars>",
        }
        assert response.input_preview is True

    @pytest.mark.asyncio(loop_scope="session")
    async def test_sensitive_block_executes_after_approval(self):
        """After approval (should_pause=False), sensitive blocks execute and return outputs."""
        session = make_session(user_id=_TEST_USER_ID)

        input_data = {
            "repo_url": "https://github.com/test/repo",
            "branch": "feature-branch",
        }
        mock_block = make_mock_block_with_schema(
            block_id="delete-branch-id",
            name="Delete Branch",
            input_properties={
                "repo_url": {"type": "string"},
                "branch": {"type": "string"},
            },
            required_fields=["repo_url", "branch"],
        )
        mock_block.is_irreversible_action = True
        mock_block.is_block_exec_need_review = AsyncMock(
            return_value=(False, input_data)
        )

        async def mock_execute(input_data, **kwargs):
            yield "result", "Branch deleted successfully"

        mock_block.execute = mock_execute

        mock_workspace_db = MagicMock()
        mock_workspace_db.get_or_create_workspace = AsyncMock(
            return_value=MagicMock(id="test-workspace-id")
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
            patch(
                "backend.copilot.tools.helpers.workspace_db",
                return_value=mock_workspace_db,
            ),
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="delete-branch-id",
                input_data=input_data,
                dry_run=False,
            )

        assert isinstance(response, BlockOutputResponse)
        assert response.success is True

    @pytest.mark.asyncio(loop_scope="session")
    async def test_non_sensitive_block_executes_normally(self):
        """Non-sensitive blocks skip review and execute directly."""
        session = make_session(user_id=_TEST_USER_ID)

        input_data = {"url": "https://example.com"}
        mock_block = make_mock_block_with_schema(
            block_id="http-request-id",
            name="HTTP Request",
            input_properties={
                "url": {"type": "string"},
            },
            required_fields=["url"],
        )
        mock_block.is_irreversible_action = False
        mock_block.is_block_exec_need_review = AsyncMock(
            return_value=(False, input_data)
        )

        async def mock_execute(input_data, **kwargs):
            yield "response", {"status": 200}

        mock_block.execute = mock_execute

        mock_workspace_db = MagicMock()
        mock_workspace_db.get_or_create_workspace = AsyncMock(
            return_value=MagicMock(id="test-workspace-id")
        )

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
            patch(
                "backend.copilot.tools.helpers.workspace_db",
                return_value=mock_workspace_db,
            ),
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="http-request-id",
                input_data=input_data,
                dry_run=False,
            )

        assert isinstance(response, BlockOutputResponse)
        assert response.success is True


class TestExecuteBlockTimeout:
    """``execute_block`` caps the block's generator consumption at
    MAX_TOOL_WAIT_SECONDS and must:
      1. Return an actionable ErrorResponse pointing at run_agent / run_sub_session.
      2. Log a ``copilot_tool_timeout`` warning (SECRT-2247 part 3).
      3. Still charge credits when outputs were produced before the timeout
         (sentry r3105079148 — cancellation must not leak billing). The run
         is debited before it starts, so the cancel cannot skip the charge."""

    @pytest.mark.asyncio(loop_scope="session")
    async def test_timeout_returns_error_and_logs(self, caplog):
        import asyncio
        import logging

        from backend.copilot.tools.helpers import execute_block

        mock_block = MagicMock()
        mock_block.name = "SlowBlock"
        mock_block.id = "slow-block-id"
        mock_block.input_schema = MagicMock()
        mock_block.input_schema.jsonschema.return_value = {
            "properties": {},
            "required": [],
        }
        mock_block.input_schema.get_credentials_fields.return_value = {}

        async def _hang(_input, **_kwargs):
            await asyncio.sleep(10)
            yield "never", "never"

        mock_block.execute = _hang

        mock_workspace_db = MagicMock()
        mock_workspace_db.get_or_create_workspace = AsyncMock(
            return_value=MagicMock(id="ws-1")
        )

        with (
            patch(
                "backend.copilot.tools.helpers.workspace_db",
                return_value=mock_workspace_db,
            ),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(0, {}),
            ),
            patch(
                "backend.copilot.tools.helpers.MAX_TOOL_WAIT_SECONDS",
                0.05,
            ),
            caplog.at_level(logging.WARNING, logger="backend.copilot.tools.helpers"),
        ):
            response = await execute_block(
                block=mock_block,
                block_id="slow-block-id",
                input_data={"x": 1},
                user_id="u-1",
                session_id="s-1",
                node_exec_id="n-1",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(response, ErrorResponse)
        assert "single-tool wait cap" in response.message
        assert "run_agent" in response.message
        assert any(
            "copilot_tool_timeout" in record.getMessage() for record in caplog.records
        ), "timeout must emit a grep-friendly log line for SECRT-2247 part 3"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_cancellation_after_output_still_charges_credits(self):
        """Regression for sentry r3105079148 — wait_for's CancelledError
        bypassed credit charging. One output emitted, then timeout:
        spend_credits must still be called once (it ran before the block)."""
        import asyncio

        from backend.copilot.tools.helpers import execute_block

        mock_block = MagicMock()
        mock_block.name = "CostlyBlock"
        mock_block.id = "costly-block-id"
        mock_block.input_schema = MagicMock()
        mock_block.input_schema.jsonschema.return_value = {
            "properties": {},
            "required": [],
        }
        mock_block.input_schema.get_credentials_fields.return_value = {}
        mock_block.input_schema.validate_data.return_value = None

        # Generator: emit ONE output (simulating a side-effectful API call),
        # then hang — execute_block's internal wait_for cancels us.
        async def _one_output_then_hang(_input, **_kw):
            yield "result", "side effect happened"
            await asyncio.sleep(10)
            yield "extra", "should never arrive"

        mock_block.execute = _one_output_then_hang

        charged: dict[str, object] = {}

        class _FakeCreditDB:
            async def get_credits(self, _user_id: str) -> int:
                return 10_000

            async def spend_credits(self, **kwargs):
                charged["last"] = kwargs

        mock_workspace_db = MagicMock()
        mock_workspace_db.get_or_create_workspace = AsyncMock(
            return_value=MagicMock(id="ws-1")
        )

        with (
            patch(
                "backend.copilot.tools.helpers.workspace_db",
                return_value=mock_workspace_db,
            ),
            patch(
                "backend.copilot.tools.helpers.credit_db",
                return_value=_FakeCreditDB(),
            ),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(5, {}),
            ),
            patch(
                "backend.copilot.tools.helpers.MAX_TOOL_WAIT_SECONDS",
                0.2,
            ),
        ):
            response = await execute_block(
                block=mock_block,
                block_id="costly-block-id",
                input_data={},
                user_id="u-42",
                session_id="s-42",
                node_exec_id="n-42",
                matched_credentials={},
                dry_run=False,
            )

        # Cap fired → response is the timeout ErrorResponse
        assert isinstance(response, ErrorResponse)
        assert "single-tool wait cap" in response.message

        # Critical: billing ran via the shielded finally despite the cancellation
        assert charged.get("last") is not None, (
            "Credits were NOT charged after cancellation — billing leak "
            "(sentry r3105079148)"
        )
        assert charged["last"]["user_id"] == "u-42"
        assert charged["last"]["cost"] == 5

    @pytest.mark.asyncio(loop_scope="session")
    async def test_no_double_charge_on_cancellation_during_charge(self):
        """Regression for sentry r3105216985 — a run must be charged exactly
        once, never by both a normal path and a recovery path."""
        import asyncio

        from backend.copilot.tools.helpers import execute_block

        mock_block = MagicMock()
        mock_block.name = "OnceOnlyBlock"
        mock_block.id = "once-only-id"
        mock_block.input_schema = MagicMock()
        mock_block.input_schema.jsonschema.return_value = {
            "properties": {},
            "required": [],
        }
        mock_block.input_schema.get_credentials_fields.return_value = {}
        mock_block.input_schema.validate_data.return_value = None

        async def _one_then_done(_input, **_kw):
            yield "result", "done"

        mock_block.execute = _one_then_done

        spend_calls: list[dict] = []

        class _CountingCreditDB:
            async def get_credits(self, _user_id: str) -> int:
                return 10_000

            async def spend_credits(self, **kwargs):
                # Cooperative suspension so an outer cancellation can
                # theoretically interleave — shield should still make this
                # complete exactly once.
                await asyncio.sleep(0)
                spend_calls.append(kwargs)

        mock_workspace_db = MagicMock()
        mock_workspace_db.get_or_create_workspace = AsyncMock(
            return_value=MagicMock(id="ws-1")
        )

        with (
            patch(
                "backend.copilot.tools.helpers.workspace_db",
                return_value=mock_workspace_db,
            ),
            patch(
                "backend.copilot.tools.helpers.credit_db",
                return_value=_CountingCreditDB(),
            ),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(7, {}),
            ),
        ):
            response = await execute_block(
                block=mock_block,
                block_id="once-only-id",
                input_data={},
                user_id="u-single",
                session_id="s-single",
                node_exec_id="n-single",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(response, BlockOutputResponse)
        assert response.success is True
        assert len(spend_calls) == 1, (
            f"spend_credits must be called exactly once, got {len(spend_calls)} "
            "(double-charge — sentry r3105216985)"
        )


class TestRunBlockCredentialsHidden:
    """The schema returned to the LLM must hide credential fields.

    Credential fields are auto-resolved from the user's connected integrations;
    leaking the picker shape (``{provider, id, type, title}``) into the
    LLM-facing schema makes the model think it has to construct one and bail
    out (Replicate "Seed Dance 2.0" copilot session, May 2026 release).
    """

    @pytest.mark.asyncio(loop_scope="session")
    async def test_credentials_field_stripped_from_block_details(self):
        session = make_session(user_id=_TEST_USER_ID)

        mock_block = make_mock_block_with_schema(
            block_id="replicate-block-id",
            name="Replicate Model",
            input_properties={
                "credentials": {
                    "type": "object",
                    "credentials_provider": ["replicate"],
                    "credentials_types": ["api_key"],
                },
                "model_name": {"type": "string"},
                "model_inputs": {"type": "object"},
            },
            required_fields=["credentials", "model_name"],
        )
        mock_block.input_schema.get_credentials_fields.return_value = {
            "credentials": MagicMock()
        }

        with (
            patch(
                "backend.copilot.tools.helpers.get_block",
                return_value=mock_block,
            ),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
        ):
            tool = RunBlockTool()
            response = await tool._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="replicate-block-id",
                input_data={},
                dry_run=False,
                validate_only=True,
            )

        assert isinstance(response, BlockDetailsResponse)
        inputs = response.block.inputs
        assert "credentials" not in inputs.get("properties", {}), (
            "credentials picker shape leaked into LLM-facing schema — the LLM "
            "will try to construct it and fail"
        )
        assert "credentials" not in inputs.get(
            "required", []
        ), "credentials must not be listed as required — backend resolves it"
        assert "model_name" in inputs["properties"]
        assert "model_name" in inputs["required"]

    def test_strip_credentials_helper(self):
        """Direct unit test for the schema-stripping helper."""
        from backend.copilot.tools.run_block import _strip_credentials_from_schema

        schema = {
            "properties": {
                "credentials": {"type": "object"},
                "prompt": {"type": "string"},
            },
            "required": ["credentials", "prompt"],
        }
        cleaned = _strip_credentials_from_schema(schema, {"credentials"})
        assert "credentials" not in cleaned["properties"]
        assert cleaned["required"] == ["prompt"]
        # Original must not be mutated.
        assert "credentials" in schema["properties"]
        assert schema["required"] == ["credentials", "prompt"]

    def test_strip_credentials_helper_no_creds(self):
        from backend.copilot.tools.run_block import _strip_credentials_from_schema

        schema = {"properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}
        # Empty credentials_fields → return unchanged.
        assert _strip_credentials_from_schema(schema, set()) is schema

    def test_strip_credentials_helper_drops_empty_required(self):
        from backend.copilot.tools.run_block import _strip_credentials_from_schema

        schema = {
            "properties": {"credentials": {"type": "object"}},
            "required": ["credentials"],
        }
        cleaned = _strip_credentials_from_schema(schema, {"credentials"})
        assert "required" not in cleaned


class TestExecuteBlockUserTimezoneAccessor:
    """The user-timezone lookup must go through the connection-aware
    ``user_db()`` accessor (sentry ClientNotConnectedError).

    ``execute_block`` runs in the copilot process, where the local Prisma
    engine is NOT connected (``db.is_connected()`` is False) and DB reads are
    served by the DatabaseManager RPC client. PR #13247 added a user lookup via
    the directly-imported ``backend.data.user`` module, which calls Prisma
    directly and blew up with ``ClientNotConnectedError``. Routing through the
    ``user_db()`` accessor picks the RPC client when disconnected.
    """

    @pytest.mark.asyncio(loop_scope="session")
    async def test_timezone_lookup_uses_accessor_not_direct_prisma(self):
        from backend.copilot.tools.helpers import execute_block

        mock_block = make_mock_block_with_schema(
            block_id="tz-block-id",
            name="Timezone Block",
            input_properties={},
            required_fields=[],
        )

        captured: dict[str, object] = {}

        async def _capture_ctx(_input, **kwargs):
            captured["ctx"] = kwargs["execution_context"]
            yield "result", "ok"

        mock_block.execute = _capture_ctx

        # Accessor returns the RPC client (disconnected-process behaviour);
        # the direct ``user_db.get_user_by_id`` would raise ClientNotConnectedError.
        rpc_client = MagicMock()
        rpc_client.get_user_by_id = AsyncMock(
            return_value=MagicMock(timezone="America/New_York")
        )

        mock_workspace_db = MagicMock()
        mock_workspace_db.get_or_create_workspace = AsyncMock(
            return_value=MagicMock(id="ws-tz")
        )

        with (
            patch(
                "backend.copilot.tools.helpers.user_db",
                return_value=rpc_client,
            ) as mock_user_db,
            patch(
                "backend.copilot.tools.helpers.workspace_db",
                return_value=mock_workspace_db,
            ),
            patch(
                "backend.copilot.tools.helpers.credit_db",
                return_value=_StubCreditDB(),
            ),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(0, {}),
            ),
        ):
            response = await execute_block(
                block=mock_block,
                block_id="tz-block-id",
                input_data={},
                user_id="u-tz",
                session_id="s-tz",
                node_exec_id="n-tz",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(response, BlockOutputResponse)
        assert response.success is True
        # Went through the accessor, not the directly-imported module.
        mock_user_db.assert_called_once()
        rpc_client.get_user_by_id.assert_awaited_once_with("u-tz")
        # The looked-up timezone was plumbed into the block's ExecutionContext.
        ctx = captured["ctx"]
        assert ctx is not None
        assert ctx.user_timezone == "America/New_York"  # type: ignore[attr-defined]


class TestExecuteBlockCredentialRejection:
    """A provider that refuses a stored credential mid-run must produce the
    reconnect card, not a bare "Block execution failed"."""

    @staticmethod
    def _block(exc: Exception, output_first: bool = False):
        from backend.data.model import CredentialsFieldInfo

        block = MagicMock()
        block.name = "AyrsharePostBlock"
        block.id = "ayrshare-block-id"
        block.input_schema = MagicMock()
        block.input_schema.jsonschema.return_value = {"properties": {}, "required": []}
        block.input_schema.get_credentials_fields.return_value = {"credentials": object}
        block.input_schema.get_credentials_fields_info.return_value = {
            "credentials": CredentialsFieldInfo.model_validate(
                {
                    "credentials_provider": ["ayrshare"],
                    "credentials_types": ["api_key"],
                    "is_auto_credential": False,
                },
                by_alias=True,
            )
        }
        block.input_schema.get_required_fields.return_value = {"credentials"}
        block.input_schema.validate_data.return_value = None

        async def _fail(_input, **_kwargs):
            if output_first:
                yield "post_id", "posted"
            raise exc

        block.execute = _fail
        return block

    @staticmethod
    async def _run(
        exc: Exception,
        load_error: Exception | None = None,
        stored: Any = None,
        *,
        cost: int = 0,
        credit: MagicMock | None = None,
        output_first: bool = False,
        system_credential: bool = False,
    ):
        from backend.copilot.tools.helpers import execute_block
        from backend.data.model import CredentialsMetaInput

        cred_meta = CredentialsMetaInput(
            id="cred-1",
            title="Work Ayrshare key",
            provider="ayrshare",  # type: ignore[arg-type]
            type="api_key",
        )
        if stored is None:
            stored = MagicMock()
            stored.provider = "ayrshare"
            stored.type = "api_key"

        creds_manager = _credentials_manager(
            AsyncMock(return_value=_credential_lease(stored), side_effect=load_error)
        )

        workspace = MagicMock()
        workspace.get_or_create_workspace = AsyncMock(return_value=MagicMock(id="ws-1"))

        with (
            patch("backend.copilot.tools.helpers.workspace_db", return_value=workspace),
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                return_value=creds_manager,
            ),
            patch(
                "backend.copilot.tools.helpers.acquire_auto_credentials",
                new_callable=AsyncMock,
                return_value=({}, []),
            ),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(cost, {}),
            ),
            patch("backend.copilot.tools.helpers.credit_db", return_value=credit),
            patch(
                "backend.copilot.tools.helpers.is_system_credential",
                return_value=system_credential,
            ),
        ):
            return await execute_block(
                block=TestExecuteBlockCredentialRejection._block(exc, output_first),
                block_id="ayrshare-block-id",
                input_data={},
                user_id="u-1",
                session_id="s-1",
                node_exec_id="n-1",
                matched_credentials={"credentials": cred_meta},
                dry_run=False,
            )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_refresh_the_provider_refused_returns_the_card(self, caplog):
        # The block never runs: loading the credential refreshes it first, and a
        # revoked grant fails there. Reconnecting is the only way out.
        from backend.util.request import HTTPClientError

        from .models import SetupRequirementsResponse

        response = await self._run(
            RuntimeError("the block must not run"),
            load_error=HTTPClientError("HTTP 400: refresh_token=rt-secret", 400),
        )

        assert isinstance(response, SetupRequirementsResponse)
        assert response.rejection is not None
        assert response.rejection.credential_id == "cred-1"
        assert response.rejection.status_code is None
        assert "rt-secret" not in response.rejection.detail
        assert "rt-secret" not in caplog.text
        assert "could not be refreshed" in response.message
        assert "Work Ayrshare key" in response.message
        assert "credentials" in response.setup_info.user_readiness.missing_credentials

    @staticmethod
    def _expired_key() -> APIKeyCredentials:
        return APIKeyCredentials(
            id="cred-1",
            provider="ayrshare",
            api_key=SecretStr("sk-expired"),
            title="Work Ayrshare key",
            expires_at=int(time.time()) - 60,
        )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_an_expired_api_key_returns_the_card(self):
        # #16234: the block never runs on a key past its expiry.
        from .models import SetupRequirementsResponse

        response = await self._run(
            RuntimeError("the block must not run"), stored=self._expired_key()
        )

        assert isinstance(response, SetupRequirementsResponse)
        assert response.rejection is not None
        assert response.rejection.credential_id == "cred-1"
        assert "expired on" in response.rejection.detail
        assert "sk-expired" not in response.rejection.detail
        assert "'Work Ayrshare key' has expired. Add a new key" in response.message
        assert "credentials" in response.setup_info.user_readiness.missing_credentials

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_scheduled_turn_is_told_the_key_expired(self):
        key = self._expired_key()
        chicago = MagicMock(timezone="America/Chicago")
        users = MagicMock(get_user_by_id=AsyncMock(return_value=chicago))
        with (
            patch(
                "backend.copilot.tools.helpers.is_unattended_turn", return_value=True
            ),
            patch("backend.copilot.tools.helpers.user_db", return_value=users),
        ):
            response = await self._run(
                RuntimeError("the block must not run"), stored=key
            )

        assert isinstance(response, ErrorResponse)
        assert response.error == "credential_rejected"
        assert "'Work Ayrshare key' has expired, so block" in response.message
        assert "Work Ayrshare key' expired on " in response.message
        # Dated in the user's own zone, so it names the day they picked.
        assert str(key.expired_error("America/Chicago")) in response.message
        assert "could not be refreshed" not in response.message
        assert "sk-expired" not in response.message

    @staticmethod
    async def _match_and_run(selected: dict[str, str], *, unattended: bool):
        """Match the block's credential as run_block does, the chat's picks
        included, then run the block. ``cred-1`` is an expired key stored
        before ``cred-2``, which works."""
        from backend.copilot.tools.helpers import (
            execute_block,
            resolve_block_credentials,
        )

        expired = TestExecuteBlockCredentialRejection._expired_key()
        valid = expired.model_copy(
            update={"id": "cred-2", "title": "Spare key", "expires_at": None}
        )
        stored = {c.id: c for c in (expired, valid)}
        ran_with: list[str] = []

        async def _post(_input, **kwargs):
            ran_with.append(kwargs["credentials"].id)
            yield "post_id", "posted"

        block = TestExecuteBlockCredentialRejection._block(RuntimeError("unused"))
        block.execute = _post
        creds_manager = _credentials_manager(
            AsyncMock(side_effect=lambda _u, cid: _credential_lease(stored[cid]))
        )
        workspace = MagicMock()
        workspace.get_or_create_workspace = AsyncMock(return_value=MagicMock(id="ws-1"))
        with (
            patch(
                "backend.copilot.tools.utils.get_user_credentials",
                AsyncMock(return_value=list(stored.values())),
            ),
            patch(
                "backend.copilot.tools.utils.selected_credentials",
                AsyncMock(return_value=selected),
            ),
            patch(
                "backend.copilot.tools.utils.is_unattended_turn",
                return_value=unattended,
            ),
            patch(
                "backend.copilot.tools.helpers.is_unattended_turn",
                return_value=unattended,
            ),
            patch("backend.copilot.tools.helpers.workspace_db", return_value=workspace),
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                return_value=creds_manager,
            ),
            patch(
                "backend.copilot.tools.helpers.acquire_auto_credentials",
                new_callable=AsyncMock,
                return_value=({}, []),
            ),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost", return_value=(0, {})
            ),
            patch(
                "backend.copilot.tools.helpers.credit_db", return_value=_StubCreditDB()
            ),
        ):
            matched, missing = await resolve_block_credentials(
                "u-1", block, {}, session_id="s-1"
            )
            assert missing == []
            response = await execute_block(
                block=block,
                block_id="ayrshare-block-id",
                input_data={},
                user_id="u-1",
                session_id="s-1",
                node_exec_id="n-1",
                matched_credentials=matched,
                dry_run=False,
            )
        return response, ran_with

    @pytest.mark.parametrize("unattended", [False, True], ids=["watched", "unattended"])
    @pytest.mark.asyncio(loop_scope="session")
    async def test_an_expired_key_the_user_picked_is_refused_not_swapped(
        self, unattended
    ):
        # Picked in the chat, the expired key is refused and named; the run
        # never moves to the other key, which could be another account.
        from .models import SetupRequirementsResponse

        response, ran_with = await self._match_and_run(
            {"ayrshare": "cred-1"}, unattended=unattended
        )

        assert ran_with == []
        if unattended:
            assert isinstance(response, ErrorResponse), response
            assert "'Work Ayrshare key' has expired, so block" in response.message
        else:
            assert isinstance(response, SetupRequirementsResponse), response
            assert response.rejection is not None
            assert response.rejection.credential_id == "cred-1"
            assert "'Work Ayrshare key' has expired. Add a new key" in response.message

    @pytest.mark.parametrize("unattended", [False, True], ids=["watched", "unattended"])
    @pytest.mark.asyncio(loop_scope="session")
    async def test_an_expired_key_nobody_picked_gives_way_to_one_that_works(
        self, unattended
    ):
        response, ran_with = await self._match_and_run({}, unattended=unattended)

        assert isinstance(response, BlockOutputResponse), response
        assert ran_with == ["cred-2"]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_failure_that_is_not_the_providers_is_not_a_reconnect_card(self):
        # A store or config error is not fixed by reconnecting, so it must not
        # be dressed up as one.
        from .models import ErrorResponse

        response = await self._run(
            RuntimeError("the block must not run"),
            load_error=RuntimeError("store down for user u-1 credential cred-1"),
        )

        assert isinstance(response, ErrorResponse)
        assert response.message == "Failed to retrieve credentials for credentials"
        # The internal detail stays out of the reply.
        assert "u-1" not in response.message and "store down" not in response.message

    @pytest.mark.asyncio(loop_scope="session")
    async def test_provider_401_returns_a_card_naming_the_credential(self):
        from backend.util.exceptions import BlockUnknownError
        from backend.util.request import HTTPClientError

        from .models import SetupRequirementsResponse

        try:
            raise HTTPClientError("HTTP 401 Error: token=sk-live-abc", 401)
        except HTTPClientError as inner:
            wrapped = BlockUnknownError("failed", "AyrsharePostBlock", "block-id")
            wrapped.__cause__ = inner

        response = await self._run(wrapped)

        assert isinstance(response, SetupRequirementsResponse)
        assert response.rejection is not None
        assert response.rejection.provider == "ayrshare"
        assert response.rejection.status_code == 401
        assert response.rejection.credential_id == "cred-1"
        assert "sk-live-abc" not in response.rejection.detail
        assert "Work Ayrshare key" in response.message
        # The picker must be offered again, or there is no way back.
        assert "credentials" in response.setup_info.user_readiness.missing_credentials

    @staticmethod
    def _rejected_401():
        from backend.util.exceptions import BlockUnknownError
        from backend.util.request import HTTPClientError

        wrapped = BlockUnknownError("failed", "AyrsharePostBlock", "block-id")
        wrapped.__cause__ = HTTPClientError("HTTP 401 Error", 401)
        return wrapped

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_rejection_before_any_output_is_refunded(self):
        """The provider refused the credential before doing any work, so the
        reconnect card stays free: the debit taken before the run is given
        back."""
        from .models import SetupRequirementsResponse

        credit = MagicMock(spend_credits=AsyncMock())
        with (
            patch(
                "backend.copilot.tools.helpers.metered_expert_id",
                AsyncMock(return_value="expert-1"),
            ),
            patch(
                "backend.copilot.tools.helpers.add_weekly_spend", AsyncMock()
            ) as weekly_spend,
        ):
            response = await self._run(self._rejected_401(), cost=5, credit=credit)

        assert isinstance(response, SetupRequirementsResponse)
        charges = [c.kwargs for c in credit.spend_credits.await_args_list]
        assert [c["cost"] for c in charges] == [5, -5]
        assert charges[1]["metadata"].reason == "copilot_block_execution_refund"
        # The expert's weekly spend is given back with the credits.
        assert [c.args for c in weekly_spend.await_args_list] == [
            ("expert-1", 5),
            ("expert-1", -5),
        ]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_rejected_platform_credential_keeps_the_charge(self):
        """Only a credential of the user's own makes a free reconnect card; a
        rejected platform-managed credential is not theirs to reconnect, so
        the debit stands."""
        credit = MagicMock(spend_credits=AsyncMock())
        await self._run(
            self._rejected_401(), cost=5, credit=credit, system_credential=True
        )

        assert [c.kwargs["cost"] for c in credit.spend_credits.await_args_list] == [5]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_rejection_after_output_keeps_the_charge(self):
        """Once the block has produced output the provider has done paid work,
        so a later rejection does not refund it."""
        from .models import SetupRequirementsResponse

        credit = MagicMock(spend_credits=AsyncMock())
        response = await self._run(
            self._rejected_401(), cost=5, credit=credit, output_first=True
        )

        assert isinstance(response, SetupRequirementsResponse)
        assert [c.kwargs["cost"] for c in credit.spend_credits.await_args_list] == [5]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_scheduled_turn_gets_an_error_naming_the_rejected_credential(
        self, caplog
    ):
        # Nobody answers a card on a scheduled turn (SECRT-2804): the reply has
        # to say the step was skipped and which credential to reconnect.
        from backend.util.exceptions import BlockUnknownError
        from backend.util.request import HTTPClientError

        try:
            raise HTTPClientError("HTTP 401 Error: token=sk-live-abc", 401)
        except HTTPClientError as inner:
            wrapped = BlockUnknownError("failed", "AyrsharePostBlock", "block-id")
            wrapped.__cause__ = inner

        with patch(
            "backend.copilot.tools.helpers.is_unattended_turn", return_value=True
        ):
            response = await self._run(wrapped)

        assert isinstance(response, ErrorResponse)
        assert response.error == "credential_rejected"
        assert "'Work Ayrshare key' (HTTP 401)" in response.message
        assert "did not run" in response.message
        assert "did not switch" in response.message
        assert "sk-live-abc" not in response.message
        assert "sk-live-abc" not in caplog.text

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_scheduled_turn_gets_an_error_when_a_refresh_is_refused(
        self, caplog
    ):
        from backend.util.request import HTTPClientError

        with patch(
            "backend.copilot.tools.helpers.is_unattended_turn", return_value=True
        ):
            response = await self._run(
                RuntimeError("the block must not run"),
                load_error=HTTPClientError("HTTP 400: refresh_token=rt-secret", 400),
            )

        assert isinstance(response, ErrorResponse)
        assert response.error == "credential_rejected"
        assert "'Work Ayrshare key' could not be refreshed" in response.message
        assert "rt-secret" not in response.message
        assert "rt-secret" not in caplog.text

    @pytest.mark.asyncio(loop_scope="session")
    async def test_non_auth_block_failure_still_returns_an_error(self):
        from backend.util.exceptions import BlockExecutionError

        response = await self._run(
            BlockExecutionError("bad input", "AyrsharePostBlock", "block-id")
        )

        assert isinstance(response, ErrorResponse)
        assert "Block execution failed" in response.message


class TestExecuteBlockExpertAttribution:
    """A block run from an expert chat must carry the expert on its execution
    context, so ``workspace://`` inputs resolve inside that expert's scope."""

    @pytest.mark.asyncio(loop_scope="session")
    async def test_expert_id_is_plumbed_into_the_execution_context(self):
        from backend.copilot.tools.helpers import execute_block

        mock_block = make_mock_block_with_schema(
            block_id="scope-block-id",
            name="Scope Block",
            input_properties={},
            required_fields=[],
        )

        captured: dict[str, object] = {}

        async def _capture_ctx(_input, **kwargs):
            captured["ctx"] = kwargs["execution_context"]
            yield "result", "ok"

        mock_block.execute = _capture_ctx

        rpc_client = MagicMock()
        rpc_client.get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
        mock_workspace_db = MagicMock()
        mock_workspace_db.get_or_create_workspace = AsyncMock(
            return_value=MagicMock(id="ws-scope")
        )

        with (
            patch("backend.copilot.tools.helpers.user_db", return_value=rpc_client),
            patch(
                "backend.copilot.tools.helpers.workspace_db",
                return_value=mock_workspace_db,
            ),
            patch(
                "backend.copilot.tools.helpers.credit_db",
                return_value=_StubCreditDB(),
            ),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(0, {}),
            ),
        ):
            response = await execute_block(
                block=mock_block,
                block_id="scope-block-id",
                input_data={},
                user_id="u-scope",
                session_id="s-scope",
                node_exec_id="n-scope",
                matched_credentials={},
                dry_run=False,
                expert_id="expert-a",
            )

        assert isinstance(response, BlockOutputResponse)
        ctx = captured["ctx"]
        assert ctx is not None
        assert ctx.expert_id == "expert-a"  # type: ignore[attr-defined]
        assert ctx.session_id == "s-scope"  # type: ignore[attr-defined]


class _StubCreditDB:
    async def get_credits(self, _user_id: str) -> int:
        return 10_000

    async def spend_credits(self, **kwargs):
        return None


class TestSpendApproval:
    """Seam B of SECRT-2599: a paid block in an expert's chat waits for the
    user once she has reached her spend threshold."""

    @staticmethod
    def _needed():
        from backend.api.features.experts.spend_approval import SpendApprovalNeeded

        return SpendApprovalNeeded(
            expert_id="expert-1",
            expert_name="Ada",
            spent=250,
            threshold=250,
            window="week",
        )

    @staticmethod
    def _paid_block():
        block = make_mock_block_with_schema(
            block_id="paid-block",
            name="Paid Block",
            input_properties={"prompt": {"type": "string"}},
            required_fields=["prompt"],
        )
        block.executed = False

        async def execute(input_data, **kwargs):
            block.executed = True
            yield "response", "ok"

        block.execute = execute
        return block

    @staticmethod
    def _patches(block, gate, *, cost: int = 5, billing_enabled: bool = True):
        credit = MagicMock(
            get_credits=AsyncMock(return_value=1_000), spend_credits=AsyncMock()
        )
        workspace = MagicMock(
            get_or_create_workspace=AsyncMock(return_value=MagicMock(id="ws"))
        )
        return [
            patch("backend.copilot.tools.helpers.get_block", return_value=block),
            patch(
                "backend.copilot.tools.helpers.match_credentials_to_requirements",
                return_value=({}, []),
            ),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(cost, {}),
            ),
            patch("backend.copilot.tools.helpers.spend_approval_db", return_value=gate),
            patch("backend.copilot.tools.helpers.credit_db", return_value=credit),
            patch("backend.copilot.tools.helpers.workspace_db", return_value=workspace),
            patch(
                "backend.copilot.tools.helpers.Settings",
                return_value=MagicMock(config=MagicMock(enable_credit=billing_enabled)),
            ),
        ]

    async def _run(self, session, block, gate, **kw):
        from contextlib import ExitStack

        with ExitStack() as stack:
            for p in self._patches(block, gate, **kw):
                stack.enter_context(p)
            return await RunBlockTool()._execute(
                user_id=_TEST_USER_ID,
                session=session,
                block_id="paid-block",
                input_data={"prompt": "hi"},
                dry_run=False,
            )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_expert_at_threshold_parks_a_paid_block(self):
        session = make_session(user_id=_TEST_USER_ID, expert_id="expert-1")
        block = self._paid_block()
        gate = MagicMock(
            spend_approval_required=AsyncMock(return_value=self._needed()),
            open_chat_spend_review=AsyncMock(
                return_value="copilot-node-expert-spend:expert-1:abcd1234"
            ),
        )

        response = await self._run(session, block, gate)

        assert isinstance(response, ReviewRequiredResponse)
        assert response.review_id == "copilot-node-expert-spend:expert-1:abcd1234"
        assert "graph_exec_id" not in response.model_dump()
        assert not block.executed
        gate.spend_approval_required.assert_awaited_once_with(_TEST_USER_ID, "expert-1")
        assert (
            gate.open_chat_spend_review.await_args.kwargs["block_name"] == "Paid Block"
        )

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize("expert_id,cost", [(None, 5), ("expert-1", 0)])
    async def test_plain_sessions_and_free_blocks_are_not_gated(self, expert_id, cost):
        session = make_session(user_id=_TEST_USER_ID, expert_id=expert_id)
        block = self._paid_block()
        gate = MagicMock(spend_approval_required=AsyncMock(return_value=self._needed()))

        response = await self._run(session, block, gate, cost=cost)

        assert isinstance(response, BlockOutputResponse)
        assert block.executed
        gate.spend_approval_required.assert_not_awaited()

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize("billing_enabled", [True, False])
    async def test_below_threshold_meters_only_when_billing_enabled_but_always_scopes(
        self, billing_enabled
    ):
        """Billing controls who is metered, never whose file scope the block
        runs in — ``workspace://`` inputs resolve against the session's expert
        either way."""
        session = make_session(user_id=_TEST_USER_ID, expert_id="expert-1")
        block = self._paid_block()
        captured: dict[str, object] = {}

        async def execute(input_data, **kwargs):
            block.executed = True
            captured["ctx"] = kwargs["execution_context"]
            yield "response", "ok"

        block.execute = execute
        gate = MagicMock(spend_approval_required=AsyncMock(return_value=None))

        with patch(
            "backend.copilot.tools.helpers.add_weekly_spend", AsyncMock()
        ) as add_spend:
            response = await self._run(
                session, block, gate, billing_enabled=billing_enabled
            )

        assert isinstance(response, BlockOutputResponse)
        assert block.executed
        assert captured["ctx"].expert_id == "expert-1"
        if billing_enabled:
            add_spend.assert_awaited_once_with("expert-1", 5)
        else:
            add_spend.assert_not_awaited()


class TestRunBlockOptionalCredentials:
    """An optional credentials field runs empty when the user has none to
    offer, as the executor does; a discriminated field keeps its own rules."""

    @staticmethod
    def _block(schema: type, seen: list):
        block = make_mock_block_with_schema(
            block_id="optional-creds-id",
            name="Optional Key Search",
            input_properties={},
            required_fields=[],
        )
        block.input_schema = schema

        async def _execute(input_data, **kwargs):
            seen.append(kwargs.get("credentials"))
            yield "result", "ok"

        block.execute = _execute
        return block

    @staticmethod
    async def _run(block, available: list, input_data: dict):
        workspace = MagicMock()
        workspace.get_or_create_workspace = AsyncMock(return_value=MagicMock(id="ws"))
        creds_manager = _credentials_manager(
            AsyncMock(side_effect=lambda _u, cid, **_: _credential_lease(available[0]))
        )
        reviews = MagicMock()
        reviews.get_pending_reviews_for_chat_session = AsyncMock(return_value=[])
        users = MagicMock()
        users.get_user_by_id = AsyncMock(return_value=MagicMock(timezone="UTC"))
        with (
            patch("backend.copilot.tools.helpers.get_block", return_value=block),
            patch("backend.copilot.tools.helpers.review_db", return_value=reviews),
            patch("backend.copilot.tools.helpers.user_db", return_value=users),
            patch(
                "backend.copilot.tools.helpers.credit_db", return_value=_StubCreditDB()
            ),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost", return_value=(0, {})
            ),
            patch(
                "backend.copilot.tools.utils.get_user_credentials",
                new_callable=AsyncMock,
                return_value=available,
            ),
            patch(
                "backend.copilot.tools.utils.selected_credentials",
                new_callable=AsyncMock,
                return_value={},
            ),
            patch("backend.copilot.tools.helpers.workspace_db", return_value=workspace),
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                return_value=creds_manager,
            ),
        ):
            return await RunBlockTool()._execute(
                user_id=_TEST_USER_ID,
                session=make_session(user_id=_TEST_USER_ID),
                block_id=block.id,
                input_data=input_data,
                dry_run=False,
            )

    @staticmethod
    def _api_key():
        from pydantic import SecretStr

        from backend.data.model import APIKeyCredentials

        return APIKeyCredentials(
            id="key-1", provider="openai", api_key=SecretStr("sk"), title="Key"
        )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_runs_without_a_credential_when_none_is_connected(self):
        seen: list = []
        response = await self._run(
            self._block(_OptionalKeyInput, seen), [], {"query": "q"}
        )

        assert isinstance(response, BlockOutputResponse), response
        assert seen == [None]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_passes_a_connected_credential(self):
        seen: list = []
        key = self._api_key()
        response = await self._run(
            self._block(_OptionalKeyInput, seen), [key], {"query": "q"}
        )

        assert isinstance(response, BlockOutputResponse), response
        assert seen == [key]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_asks_which_key_when_several_fit(self):
        from .models import SetupRequirementsResponse

        seen: list = []
        second = self._api_key().model_copy(update={"id": "key-2"})
        response = await self._run(
            self._block(_OptionalKeyInput, seen),
            [self._api_key(), second],
            {"query": "q"},
        )

        assert isinstance(response, SetupRequirementsResponse), response
        assert seen == []

    @pytest.mark.asyncio(loop_scope="session")
    async def test_picker_credentials_are_still_reported_missing(self):
        from backend.blocks.google.sheets import GoogleSheetsReadBlock

        from .helpers import resolve_block_credentials

        with (
            patch(
                "backend.copilot.tools.utils.get_user_credentials",
                new_callable=AsyncMock,
                return_value=[],
            ),
            patch(
                "backend.copilot.tools.utils.selected_credentials",
                new_callable=AsyncMock,
                return_value={},
            ),
        ):
            _, missing = await resolve_block_credentials(
                _TEST_USER_ID, GoogleSheetsReadBlock(), {}
            )

        assert [m.id for m in missing] == ["credentials"]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_optional_discriminated_field_still_asks_for_a_credential(self):
        from .models import SetupRequirementsResponse

        seen: list = []
        response = await self._run(
            self._block(_OptionalDiscriminatedInput, seen),
            [],
            {"query": "q", "model": "paid-model"},
        )

        assert isinstance(response, SetupRequirementsResponse), response
        assert seen == []

    @pytest.mark.parametrize(
        "pinned_provider, runs", [("openai", False), ("anthropic", True)]
    )
    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_schedule_pin_on_its_provider_is_never_run_around(
        self, pinned_provider, runs
    ):
        """The schedule's account is gone: running without it is the switch
        the pin exists to prevent. A pin on another provider changes nothing."""
        from backend.copilot.credential_selection import (
            CredentialPin,
            set_turn_credential_pins,
        )

        from .models import SetupRequirementsResponse

        seen: list = []
        set_turn_credential_pins(
            {pinned_provider: CredentialPin(id="key-gone", title="Work key")}
        )
        try:
            response = await self._run(
                self._block(_OptionalKeyInput, seen), [], {"query": "q"}
            )
        finally:
            set_turn_credential_pins(None)

        if runs:
            assert isinstance(response, BlockOutputResponse), response
            assert seen == [None]
        else:
            assert isinstance(response, SetupRequirementsResponse), response
            assert seen == []


def _optional_schemas():
    from typing import Literal

    from backend.blocks._base import BlockSchemaInput
    from backend.data.model import CredentialsField, CredentialsMetaInput, SchemaField
    from backend.integrations.providers import ProviderName

    OpenAIKey = CredentialsMetaInput[Literal[ProviderName.OPENAI], Literal["api_key"]]

    class OptionalKeyInput(BlockSchemaInput):
        query: str = SchemaField(description="Query")
        credentials: OpenAIKey = CredentialsField(
            description="Optional key", default=None
        )

    class OptionalDiscriminatedInput(BlockSchemaInput):
        query: str = SchemaField(description="Query")
        model: str = SchemaField(description="Model", default="paid-model")
        credentials: OpenAIKey = CredentialsField(
            description="Key for the model",
            discriminator="model",
            discriminator_mapping={"paid-model": ProviderName.OPENAI},
            default=None,
        )

    return OptionalKeyInput, OptionalDiscriminatedInput


_OptionalKeyInput, _OptionalDiscriminatedInput = _optional_schemas()
