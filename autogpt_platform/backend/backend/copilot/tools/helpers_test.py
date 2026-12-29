"""Tests for execute_block and prepare_block_for_execution."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any, ClassVar, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.blocks._base import BlockType
from backend.blocks.apollo.models import Contact
from backend.blocks.basic import StoreValueBlock
from backend.blocks.exa.search import ExaSearchBlock
from backend.blocks.google._drive import GoogleDriveFile
from backend.blocks.time_blocks import GetCurrentTimeBlock
from backend.copilot.constants import COPILOT_NODE_PREFIX, COPILOT_SESSION_PREFIX
from backend.copilot.context import set_turn_unattended
from backend.copilot.credential_selection import CredentialPin, set_turn_credential_pins
from backend.copilot.model import ChatSession
from backend.copilot.rate_limit import UserPaywalledError
from backend.copilot.tools.helpers import (
    BlockPreparation,
    _single_provider,
    check_spend_approval,
    execute_block,
    get_block_provider,
    get_inputs_from_schema,
    get_picker_inputs_from_schema,
    is_picker_field,
    prepare_block_for_execution,
    require_library_check,
)
from backend.copilot.tools.models import (
    BlockOutputResponse,
    ErrorResponse,
    InputValidationErrorResponse,
    SetupRequirementsResponse,
)
from backend.data.model import (
    USER_TIMEZONE_NOT_SET,
    APIKeyCredentials,
    CredentialsFieldInfo,
    CredentialsMetaInput,
    CredentialsType,
    OAuth2Credentials,
)
from backend.integrations.credentials_store import exa_credentials
from backend.integrations.providers import ProviderName
from backend.util.exceptions import BlockExecutionError, InsufficientBalanceError

from ._test_data import make_session

_USER = "test-user-helpers"
_SESSION = "test-session-helpers"
# Error-log markers for a run whose charge went wrong, the old one included,
# so a test asserting none were logged also holds against older code.
_CHARGE_LOGS = ("BILLING_LEAK", "SPEND_METERING_MISSED")


def _credential_lease(credentials):
    lease = MagicMock(credentials=credentials, is_active=True)
    lease.release = AsyncMock()
    lease.validate = AsyncMock()

    async def wait_for_failure():
        await asyncio.Event().wait()

    lease.wait_for_failure = wait_for_failure
    return lease


class TestGetBlockProvider:
    def test_returns_only_provider(self):
        block = MagicMock()
        info = CredentialsFieldInfo[ProviderName, CredentialsType](
            credentials_provider=frozenset({ProviderName.GOOGLE}),
            credentials_types=frozenset({"oauth2"}),
        )
        block.input_schema.get_credentials_fields_info.return_value = {
            "credentials": info
        }

        assert get_block_provider(block) == "google"

    def test_returns_none_for_multiple_providers(self):
        block = MagicMock()
        info = CredentialsFieldInfo[ProviderName, CredentialsType](
            credentials_provider=frozenset({ProviderName.GOOGLE, ProviderName.GITHUB}),
            credentials_types=frozenset({"oauth2"}),
        )
        block.input_schema.get_credentials_fields_info.return_value = {
            "credentials": info
        }

        assert get_block_provider(block) is None

    def test_returns_none_without_providers(self):
        block = MagicMock()
        block.input_schema.get_credentials_fields_info.return_value = {}

        assert get_block_provider(block) is None

    def test_returns_none_for_invalid_schema_info_shape(self):
        block = MagicMock()
        block.input_schema.get_credentials_fields_info.return_value = []

        assert get_block_provider(block) is None

    def test_returns_none_when_schema_introspection_fails(self):
        block = MagicMock()
        block.input_schema.get_credentials_fields_info.side_effect = RuntimeError

        assert get_block_provider(block) is None

    def test_retries_schema_introspection_after_transient_failure(self):
        block = MagicMock()
        info = CredentialsFieldInfo[ProviderName, CredentialsType](
            credentials_provider=frozenset({ProviderName.GOOGLE}),
            credentials_types=frozenset({"oauth2"}),
        )
        block.input_schema.get_credentials_fields_info.side_effect = [
            RuntimeError,
            {"credentials": info},
        ]

        assert get_block_provider(block) is None
        assert get_block_provider(block) == "google"


def _make_block(
    block_id: str = "block-1",
    name: str = "TestBlock",
):
    """Create a minimal mock block for execute_block()."""
    mock = MagicMock()
    mock.id = block_id
    mock.name = name
    mock.block_type = BlockType.STANDARD

    mock.input_schema = MagicMock()
    mock.input_schema.get_credentials_fields_info.return_value = {}
    mock.input_schema.validate_data.return_value = None
    mock.runs = 0

    async def _execute(
        input_data: dict, **kwargs: Any
    ) -> AsyncIterator[tuple[str, Any]]:
        mock.runs += 1
        yield "result", "ok"

    mock.execute = _execute
    return mock


def _patch_workspace():
    """Patch workspace_db to return a mock workspace."""
    mock_workspace = MagicMock()
    mock_workspace.id = "ws-1"
    mock_ws_db = MagicMock()
    mock_ws_db.get_or_create_workspace = AsyncMock(return_value=mock_workspace)
    return patch("backend.copilot.tools.helpers.workspace_db", return_value=mock_ws_db)


def _patch_user_db():
    user = MagicMock(timezone="UTC")
    client = MagicMock()
    client.get_user_by_id = AsyncMock(return_value=user)
    return patch("backend.copilot.tools.helpers.user_db", return_value=client)


def _patch_credit_db(
    get_credits_return: int = 100,
    spend_credits_side_effect: Any = None,
):
    """Patch credit_db accessor to return a mock credit adapter."""
    mock_credit = MagicMock()
    mock_credit.get_credits = AsyncMock(return_value=get_credits_return)
    if spend_credits_side_effect is not None:
        mock_credit.spend_credits = AsyncMock(side_effect=spend_credits_side_effect)
    else:
        mock_credit.spend_credits = AsyncMock()
    return (
        patch(
            "backend.copilot.tools.helpers.credit_db",
            return_value=mock_credit,
        ),
        mock_credit,
    )


# ---------------------------------------------------------------------------
# Credit charging tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
class TestExecuteBlockCreditCharging:
    async def test_charges_credits_when_cost_is_positive(self):
        """Block with cost > 0 is debited before it runs."""
        block = _make_block()
        credit_patch, mock_credit = _patch_credit_db(get_credits_return=100)
        runs_at_debit: list[int] = []
        mock_credit.spend_credits.side_effect = lambda **_: runs_at_debit.append(
            block.runs
        )

        with (
            _patch_workspace(),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(10, {"key": "val"}),
            ),
            credit_patch,
        ):
            result = await execute_block(
                block=block,
                block_id="block-1",
                input_data={"text": "hello"},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-1",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, BlockOutputResponse)
        assert result.success is True
        mock_credit.spend_credits.assert_awaited_once()
        call_kwargs = mock_credit.spend_credits.call_args.kwargs
        assert call_kwargs["cost"] == 10
        assert call_kwargs["metadata"].reason == "copilot_block_execution"
        assert runs_at_debit == [0]
        assert block.runs == 1

    async def test_prices_with_resolved_credentials_not_model_supplied(self):
        """A credentials value the model wrote into input_data must not change
        the price: the block runs with the resolved credential, so it is priced
        (and charged) with that one."""
        block = _make_block()
        credit_patch, mock_credit = _patch_credit_db(get_credits_return=100)
        resolved = CredentialsMetaInput(
            id=exa_credentials.id,
            provider=exa_credentials.provider,
            type=exa_credentials.type,
        )
        creds_manager_cls = MagicMock()
        creds_manager = creds_manager_cls.return_value
        creds_manager.scoped.return_value = creds_manager
        creds_manager.acquire_lease = AsyncMock(
            return_value=_credential_lease(exa_credentials)
        )
        priced: list[dict] = []

        def _price(_block, input_data, **_kwargs):
            priced.append(dict(input_data))
            creds = input_data.get("credentials") or {}
            return (10, {}) if creds.get("id") == exa_credentials.id else (0, {})

        with (
            _patch_workspace(),
            _patch_user_db(),
            patch("backend.copilot.tools.helpers.block_usage_cost", side_effect=_price),
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                creds_manager_cls,
            ),
            credit_patch,
        ):
            result = await execute_block(
                block=block,
                block_id="block-1",
                input_data={
                    "text": "hello",
                    "credentials": {"id": "stub", "provider": "exa", "type": "api_key"},
                },
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-stub",
                matched_credentials={"credentials": resolved},
                dry_run=False,
            )

        assert isinstance(result, BlockOutputResponse)
        assert priced and priced[0]["credentials"]["id"] == exa_credentials.id
        mock_credit.spend_credits.assert_awaited_once()
        assert mock_credit.spend_credits.call_args.kwargs["cost"] == 10

    async def test_spend_approval_prices_with_resolved_credentials(self):
        """The expert spend threshold is judged on what the run will cost, so a
        credentials value the model wrote must not hide a paid block from it."""
        resolved = CredentialsMetaInput(
            id=exa_credentials.id,
            provider=exa_credentials.provider,
            type=exa_credentials.type,
        )
        prep = BlockPreparation(
            block=_make_block(),
            block_id="block-1",
            input_data={
                "text": "hello",
                "credentials": {"id": "stub", "provider": "exa", "type": "api_key"},
            },
            matched_credentials={"credentials": resolved},
            input_schema={},
            credentials_fields={"credentials"},
            required_non_credential_keys=set(),
            provided_input_keys={"text"},
            synthetic_graph_id=f"{COPILOT_SESSION_PREFIX}{_SESSION}",
            synthetic_node_id=f"{COPILOT_NODE_PREFIX}block-1",
        )

        def _price(_block, input_data, **_kwargs):
            creds = input_data.get("credentials") or {}
            return (10, {}) if creds.get("id") == exa_credentials.id else (0, {})

        approvals = MagicMock()
        approvals.spend_approval_required = AsyncMock(return_value=None)
        with (
            patch("backend.copilot.tools.helpers.block_usage_cost", side_effect=_price),
            patch(
                "backend.copilot.tools.helpers.spend_approval_db",
                return_value=approvals,
            ),
        ):
            result = await check_spend_approval(
                prep, _USER, make_session(_USER, expert_id="expert-a")
            )

        assert result is None
        approvals.spend_approval_required.assert_awaited_once()
        # The model's own value stays on the request; only the price follows
        # the resolved credential.
        assert prep.input_data["credentials"]["id"] == "stub"

    async def test_returns_error_when_insufficient_credits_before_exec(self):
        """The atomic debit is the balance check: when it refuses, the block
        never runs."""
        block = _make_block()
        credit_patch, mock_credit = _patch_credit_db(
            get_credits_return=100,
            spend_credits_side_effect=InsufficientBalanceError(
                "Low balance", _USER, 5, 10
            ),
        )

        with (
            _patch_workspace(),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(10, {}),
            ),
            credit_patch,
        ):
            result = await execute_block(
                block=block,
                block_id="block-1",
                input_data={},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-1",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, ErrorResponse)
        assert "Insufficient credits" in result.message
        mock_credit.spend_credits.assert_awaited_once()
        assert block.runs == 0

    async def test_no_charge_when_cost_is_zero(self):
        """Block with cost 0 should not call spend_credits."""
        block = _make_block()
        credit_patch, mock_credit = _patch_credit_db()

        with (
            _patch_workspace(),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(0, {}),
            ),
            credit_patch,
        ):
            result = await execute_block(
                block=block,
                block_id="block-1",
                input_data={},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-1",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, BlockOutputResponse)
        assert result.success is True
        # Credit functions should not be called at all for zero-cost blocks
        mock_credit.get_credits.assert_not_awaited()
        mock_credit.spend_credits.assert_not_awaited()

    async def test_a_failed_debit_never_runs_the_block(self):
        """A debit that fails for any reason stops the run: nothing runs
        unpaid, so there is no billing leak to log."""
        block = _make_block()
        credit_patch, mock_credit = _patch_credit_db(
            spend_credits_side_effect=RuntimeError("db down"),
        )

        with (
            _patch_workspace(),
            _patch_user_db(),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(10, {}),
            ),
            patch("backend.copilot.tools.helpers.logger") as log,
            credit_patch,
        ):
            result = await execute_block(
                block=block,
                block_id="block-1",
                input_data={},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-1",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, ErrorResponse)
        assert block.runs == 0
        logged = [str(c.args[0]) for c in log.error.call_args_list if c.args]
        assert not any(marker in line for line in logged for marker in _CHARGE_LOGS)

    async def test_a_run_that_fails_after_the_debit_keeps_the_charge(self):
        """A block that fails once it is running (it may already have called
        its provider) keeps its charge."""
        block = _make_block()
        provider_calls: list[str] = []

        async def _fail_after_provider(input_data: dict, **kwargs: Any):
            provider_calls.append("called")
            raise BlockExecutionError("provider error", block.name, "b")
            yield  # pragma: no cover - makes this an async generator

        block.execute = _fail_after_provider
        credit_patch, mock_credit = _patch_credit_db()

        with (
            _patch_workspace(),
            _patch_user_db(),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(10, {}),
            ),
            credit_patch,
        ):
            results = [
                await execute_block(
                    block=block,
                    block_id="block-1",
                    input_data={},
                    user_id=_USER,
                    session_id=_SESSION,
                    node_exec_id=f"exec-{attempt}",
                    matched_credentials={},
                    dry_run=False,
                )
                for attempt in range(2)
            ]

        assert all(isinstance(r, ErrorResponse) for r in results)
        assert len(provider_calls) == 2
        assert [
            c.kwargs["cost"] for c in mock_credit.spend_credits.await_args_list
        ] == [
            10,
            10,
        ]

    async def test_invalid_input_is_refused_before_the_debit(self):
        """Input the block would reject before any provider call is refused
        without a charge."""
        block = _make_block()
        block.input_schema.validate_data.return_value = "'text' is required"
        credit_patch, mock_credit = _patch_credit_db()

        with (
            _patch_workspace(),
            _patch_user_db(),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(10, {}),
            ),
            credit_patch,
        ):
            result = await execute_block(
                block=block,
                block_id="block-1",
                input_data={},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-1",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, ErrorResponse)
        assert "invalid input data" in result.message
        mock_credit.spend_credits.assert_not_awaited()
        assert block.runs == 0


class _OneRunBalance:
    """A wallet holding exactly one run's credits. ``spend_credits`` checks
    and debits atomically, as the real store does."""

    def __init__(self, balance: int):
        self.balance = balance

    async def spend_credits(self, *, user_id: str, cost: int, **_kwargs) -> int:
        await asyncio.sleep(0)
        if self.balance < cost:
            raise InsufficientBalanceError("Low balance", user_id, self.balance, cost)
        self.balance -= cost
        return self.balance


@pytest.mark.asyncio(loop_scope="session")
class TestRunsOnOneBalance:
    async def test_a_balance_for_one_run_runs_the_block_once(self, caplog):
        """Five runs on a balance covering one: the block runs once, the
        other runs are refused before it starts, and no billing leak is
        logged."""
        runs = 5
        wallet = _OneRunBalance(balance=10)
        block = _make_block()
        provider_calls: list[str] = []

        async def _call_provider(input_data: dict, **kwargs: Any):
            provider_calls.append("called")
            yield "result", "ok"

        block.execute = _call_provider

        with (
            _patch_workspace(),
            _patch_user_db(),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(10, {}),
            ),
            patch("backend.copilot.tools.helpers.credit_db", return_value=wallet),
            caplog.at_level("ERROR", logger="backend.copilot.tools.helpers"),
        ):
            results = await asyncio.gather(
                *(
                    execute_block(
                        block=block,
                        block_id="block-1",
                        input_data={},
                        user_id=_USER,
                        session_id=_SESSION,
                        node_exec_id=f"exec-{i}",
                        matched_credentials={},
                        dry_run=False,
                    )
                    for i in range(runs)
                )
            )

        assert len(provider_calls) == 1
        assert sum(isinstance(r, BlockOutputResponse) for r in results) == 1
        refused = [r for r in results if isinstance(r, ErrorResponse)]
        assert len(refused) == runs - 1
        assert all("Insufficient credits" in r.message for r in refused)
        assert wallet.balance == 0
        assert not any(
            marker in r.getMessage() for r in caplog.records for marker in _CHARGE_LOGS
        )


# ---------------------------------------------------------------------------
# Unregistered block regression: blocks without BLOCK_COSTS entry still run
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
class TestUnregisteredBlockRunsFree:
    """Ensure blocks not listed in BLOCK_COSTS execute cleanly at zero cost.

    A future refactor that accidentally turns an unregistered block into a
    non-zero charge — or crashes when the BLOCK_COSTS lookup returns no
    entry — would silently bill free blocks. ``block_usage_cost`` already
    returns ``(0, {})`` for unregistered blocks; this test locks that
    contract in at the copilot execution boundary.
    """

    async def test_unregistered_block_runs_without_charge(self):
        block = _make_block(block_id="unregistered-block", name="UnregisteredBlock")
        credit_patch, mock_credit = _patch_credit_db()

        with (
            _patch_workspace(),
            credit_patch,
        ):
            result = await execute_block(
                block=block,
                block_id="unregistered-block",
                input_data={},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-unreg",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, BlockOutputResponse)
        assert result.success is True
        # Zero-cost lookup must not touch either credit-wallet endpoint.
        mock_credit.get_credits.assert_not_awaited()
        mock_credit.spend_credits.assert_not_awaited()


# ---------------------------------------------------------------------------
# BLOCK_COSTS regression: newly-registered paid-API blocks must decrement credits
# ---------------------------------------------------------------------------


class TestNewlyRegisteredBlockCosts:
    """Regression coverage for the cost-tracking leak closure.

    Every block listed here was missing from BLOCK_COSTS before this PR and
    would silently no-op ``spend_credits`` when invoked via copilot
    ``run_block``.  Adding a block id to this test locks in the credit wall
    so a future refactor can't quietly drop the entry.
    """

    def test_perplexity_block_registered(self):
        from backend.blocks._base import BlockCostType
        from backend.blocks.perplexity import PerplexityBlock, PerplexityModel
        from backend.data.block_cost_config import BLOCK_COSTS

        assert PerplexityBlock in BLOCK_COSTS
        entries = BLOCK_COSTS[PerplexityBlock]
        # All 3 Perplexity tiers bill via COST_USD 150 cr/$ (OpenRouter
        # returns x-total-cost on each response). Pin cost_type + amount
        # so a regression to per-model flat RUN tiers fails this test.
        assert {entry.cost_filter["model"] for entry in entries} == {
            PerplexityModel.SONAR,
            PerplexityModel.SONAR_PRO,
            PerplexityModel.SONAR_DEEP_RESEARCH,
        }
        for entry in entries:
            assert entry.cost_type == BlockCostType.COST_USD
            assert entry.cost_amount == 150

    def test_fact_checker_block_registered(self):
        from backend.blocks.jina.fact_checker import FactCheckerBlock
        from backend.data.block_cost_config import BLOCK_COSTS

        assert FactCheckerBlock in BLOCK_COSTS
        assert BLOCK_COSTS[FactCheckerBlock][0].cost_amount == 1

    def test_mem0_blocks_registered(self):
        from backend.blocks.mem0 import (
            AddMemoryBlock,
            GetAllMemoriesBlock,
            GetLatestMemoryBlock,
            SearchMemoryBlock,
        )
        from backend.data.block_cost_config import BLOCK_COSTS

        for block_cls in (
            AddMemoryBlock,
            SearchMemoryBlock,
            GetAllMemoriesBlock,
            GetLatestMemoryBlock,
        ):
            assert block_cls in BLOCK_COSTS, f"{block_cls.__name__} missing"
            assert BLOCK_COSTS[block_cls][0].cost_amount == 1

    def test_screenshotone_block_registered(self):
        from backend.blocks.screenshotone import ScreenshotWebPageBlock
        from backend.data.block_cost_config import BLOCK_COSTS

        assert ScreenshotWebPageBlock in BLOCK_COSTS
        assert BLOCK_COSTS[ScreenshotWebPageBlock][0].cost_amount == 2

    def test_nvidia_deepfake_block_registered(self):
        from backend.blocks.nvidia.deepfake import NvidiaDeepfakeDetectBlock
        from backend.data.block_cost_config import BLOCK_COSTS

        assert NvidiaDeepfakeDetectBlock in BLOCK_COSTS
        assert BLOCK_COSTS[NvidiaDeepfakeDetectBlock][0].cost_amount == 2

    def test_smartlead_blocks_registered(self):
        from backend.blocks.smartlead.campaign import (
            AddLeadToCampaignBlock,
            CreateCampaignBlock,
            SaveCampaignSequencesBlock,
        )
        from backend.data.block_cost_config import BLOCK_COSTS

        assert BLOCK_COSTS[CreateCampaignBlock][0].cost_amount == 2
        assert BLOCK_COSTS[AddLeadToCampaignBlock][0].cost_amount == 1
        assert BLOCK_COSTS[SaveCampaignSequencesBlock][0].cost_amount == 1

    def test_zerobounce_validate_block_registered(self):
        from backend.blocks._base import BlockCostType
        from backend.blocks.zerobounce.validate_emails import ValidateEmailsBlock
        from backend.data.block_cost_config import BLOCK_COSTS

        assert ValidateEmailsBlock in BLOCK_COSTS
        # COST_USD with multiplier 150 → ceil(provider_cost_usd * 150) credits.
        # Block reports $0.008/call via merge_stats, so effective charge is 2.
        assert BLOCK_COSTS[ValidateEmailsBlock][0].cost_type == BlockCostType.COST_USD
        assert BLOCK_COSTS[ValidateEmailsBlock][0].cost_amount == 150

    def test_claude_code_block_registered(self):
        """ClaudeCodeBlock is billed for the platform's E2B sandbox by walltime,
        at the other E2B blocks' 1 credit per 10 seconds."""
        from backend.blocks._base import BlockCostType
        from backend.blocks.claude_code import ClaudeCodeBlock
        from backend.data.block_cost_config import BLOCK_COSTS

        assert ClaudeCodeBlock in BLOCK_COSTS
        entry = BLOCK_COSTS[ClaudeCodeBlock][0]
        assert entry.cost_type == BlockCostType.SECOND
        assert entry.cost_amount == 1
        assert entry.cost_divisor == 10
        # Filter keys on `e2b_credentials` (not `credentials`) — verifies the
        # cost gate matches the block's actual input field name.
        assert "e2b_credentials" in entry.cost_filter


# ---------------------------------------------------------------------------
# Type coercion tests
# ---------------------------------------------------------------------------


def _make_block_schema(annotations: dict[str, Any]) -> MagicMock:
    """Create a mock input_schema with model_fields matching the given annotations."""
    schema = MagicMock()
    # coerce_inputs_to_schema uses model_fields (Pydantic v2 API)
    model_fields = {}
    for name, ann in annotations.items():
        field = MagicMock()
        field.annotation = ann
        model_fields[name] = field
    schema.model_fields = model_fields
    return schema


def _make_coerce_block(
    block_id: str,
    name: str,
    annotations: dict[str, Any],
    outputs: dict[str, list[Any]] | None = None,
) -> MagicMock:
    """Create a mock block with typed annotations and a simple execute method."""
    block = MagicMock()
    block.id = block_id
    block.name = name
    block.input_schema = _make_block_schema(annotations)

    captured_inputs: dict[str, Any] = {}

    async def mock_execute(input_data: dict, **_kwargs: Any):
        captured_inputs.update(input_data)
        for output_name, values in (outputs or {"result": ["ok"]}).items():
            for v in values:
                yield output_name, v

    block.execute = mock_execute
    block._captured_inputs = captured_inputs
    return block


_TEST_SESSION_ID = "test-session-coerce"
_TEST_USER_ID = "test-user-coerce"


@pytest.mark.asyncio(loop_scope="session")
async def test_coerce_json_string_to_nested_list():
    """JSON string → list[list[str]] (Google Sheets CSV import case)."""
    block = _make_coerce_block(
        "sheets-write",
        "Google Sheets Write",
        {"values": list[list[str]], "spreadsheet_id": str},
    )

    mock_workspace_db = MagicMock()
    mock_workspace_db.get_or_create_workspace = AsyncMock(
        return_value=MagicMock(id="ws-1")
    )

    with patch(
        "backend.copilot.tools.helpers.workspace_db",
        return_value=mock_workspace_db,
    ):
        response = await execute_block(
            block=block,
            block_id="sheets-write",
            input_data={
                "values": '[["Name","Score"],["Alice","90"],["Bob","85"]]',
                "spreadsheet_id": "abc123",
            },
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-1",
            matched_credentials={},
            dry_run=False,
        )

    assert isinstance(response, BlockOutputResponse)
    assert response.success is True
    # Verify the input was coerced from string to list[list[str]]
    assert block._captured_inputs["values"] == [
        ["Name", "Score"],
        ["Alice", "90"],
        ["Bob", "85"],
    ]
    assert isinstance(block._captured_inputs["values"], list)
    assert isinstance(block._captured_inputs["values"][0], list)


@pytest.mark.asyncio(loop_scope="session")
async def test_coerce_json_string_to_list():
    """JSON string → list[str]."""
    block = _make_coerce_block(
        "list-block",
        "List Block",
        {"items": list[str]},
    )

    mock_workspace_db = MagicMock()
    mock_workspace_db.get_or_create_workspace = AsyncMock(
        return_value=MagicMock(id="ws-1")
    )

    with patch(
        "backend.copilot.tools.helpers.workspace_db",
        return_value=mock_workspace_db,
    ):
        response = await execute_block(
            block=block,
            block_id="list-block",
            input_data={"items": '["a","b","c"]'},
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-2",
            matched_credentials={},
            dry_run=False,
        )

    assert isinstance(response, BlockOutputResponse)
    assert block._captured_inputs["items"] == ["a", "b", "c"]


@pytest.mark.asyncio(loop_scope="session")
async def test_coerce_json_string_to_dict():
    """JSON string → dict[str, str]."""
    block = _make_coerce_block(
        "dict-block",
        "Dict Block",
        {"config": dict[str, str]},
    )

    mock_workspace_db = MagicMock()
    mock_workspace_db.get_or_create_workspace = AsyncMock(
        return_value=MagicMock(id="ws-1")
    )

    with patch(
        "backend.copilot.tools.helpers.workspace_db",
        return_value=mock_workspace_db,
    ):
        response = await execute_block(
            block=block,
            block_id="dict-block",
            input_data={"config": '{"key": "value", "foo": "bar"}'},
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-3",
            matched_credentials={},
            dry_run=False,
        )

    assert isinstance(response, BlockOutputResponse)
    assert block._captured_inputs["config"] == {"key": "value", "foo": "bar"}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "lookup",
    [
        AsyncMock(return_value=MagicMock(timezone=USER_TIMEZONE_NOT_SET)),
        AsyncMock(side_effect=ValueError("User not found")),
    ],
    ids=["none-set", "no-such-user"],
)
async def test_a_chats_time_block_uses_its_own_timezone_when_the_profile_has_none(
    lookup: AsyncMock,
):
    users = MagicMock(get_user_by_id=lookup)
    block = GetCurrentTimeBlock()

    with (
        _patch_workspace(),
        patch("backend.copilot.tools.helpers.user_db", return_value=users),
    ):
        response = await execute_block(
            block=block,
            block_id=block.id,
            input_data={
                "trigger": "go",
                "format_type": {
                    "discriminator": "strftime",
                    "format": "%Z",
                    "timezone": "Asia/Tokyo",
                    "use_user_timezone": True,
                },
            },
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-time",
            matched_credentials={},
            dry_run=False,
        )

    assert isinstance(response, BlockOutputResponse), response
    assert response.outputs == {"time": ["JST"]}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("bad", ["violet-913", "48 violet-913 pallets", ""])
async def test_malformed_number_is_an_error_not_zero(
    bad: str, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)
    block = _make_coerce_block("num-block", "Num Block", {"count": int, "ratio": float})

    mock_workspace_db = MagicMock()
    mock_workspace_db.get_or_create_workspace = AsyncMock(
        return_value=MagicMock(id="ws-1")
    )

    credit_patch, credits = _patch_credit_db()

    with (
        patch(
            "backend.copilot.tools.helpers.workspace_db",
            return_value=mock_workspace_db,
        ),
        patch("backend.copilot.tools.helpers.block_usage_cost", return_value=(10, {})),
        credit_patch,
    ):
        response = await execute_block(
            block=block,
            block_id="num-block",
            input_data={"count": bad, "ratio": "1.5"},
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-num",
            matched_credentials={},
            dry_run=False,
        )

    assert isinstance(response, ErrorResponse)
    assert "`count`" in response.message
    assert bad in response.message
    assert block._captured_inputs == {}
    credits.spend_credits.assert_not_awaited()
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    # What a person typed is for them to read, not for our logs.
    assert "Num Block was given an input" in caplog.text
    assert "violet-913" not in caplog.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_bad_number_and_an_unset_time_zone_are_each_handled_in_one_chat(
    caplog: pytest.LogCaptureFixture,
):
    """The bad number is refused and kept out of the log; put right, the same
    step runs and is told that the profile has no time zone."""
    block = _make_coerce_block("num-block", "Num Block", {"count": int})
    ran: list[tuple[int, str]] = []

    async def run(input_data: dict, *, execution_context: Any, **_: Any):
        ran.append((input_data["count"], execution_context.user_timezone))
        yield "result", "ok"

    block.execute = run
    lookup = AsyncMock(return_value=MagicMock(timezone=USER_TIMEZONE_NOT_SET))

    async def call(count: str):
        return await execute_block(
            block=block,
            block_id="num-block",
            input_data={"count": count},
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-num",
            matched_credentials={},
            dry_run=False,
        )

    with (
        caplog.at_level("DEBUG"),
        _patch_workspace(),
        patch(
            "backend.copilot.tools.helpers.user_db",
            return_value=MagicMock(get_user_by_id=lookup),
        ),
    ):
        refused, accepted = await call("48 secret pallets"), await call("48")

    assert isinstance(refused, ErrorResponse) and "`count`" in refused.message
    assert "Num Block" in caplog.text
    assert "48 secret pallets" not in caplog.text
    assert isinstance(accepted, BlockOutputResponse), accepted
    assert ran == [(48, USER_TIMEZONE_NOT_SET)]


@pytest.mark.asyncio(loop_scope="session")
async def test_malformed_number_fails_a_dry_run_before_simulating(
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.DEBUG)
    block = _make_coerce_block("num-block", "Num Block", {"count": int})
    simulate = AsyncMock()

    with patch("backend.copilot.tools.helpers.simulate_block", simulate):
        response = await execute_block(
            block=block,
            block_id="num-block",
            input_data={"count": "violet-913"},
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-num-dry",
            matched_credentials={},
            dry_run=True,
        )

    assert isinstance(response, ErrorResponse)
    assert "`count`" in response.message
    simulate.assert_not_called()
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert "violet-913" in response.message
    assert "Num Block was given an input" in caplog.text
    assert "violet-913" not in caplog.text


@pytest.mark.asyncio(loop_scope="session")
async def test_no_coercion_when_type_matches():
    """Already-correct types pass through without coercion."""
    block = _make_coerce_block(
        "pass-through",
        "Pass Through",
        {"values": list[list[str]], "name": str},
    )

    original_values = [["a", "b"], ["c", "d"]]
    mock_workspace_db = MagicMock()
    mock_workspace_db.get_or_create_workspace = AsyncMock(
        return_value=MagicMock(id="ws-1")
    )

    with patch(
        "backend.copilot.tools.helpers.workspace_db",
        return_value=mock_workspace_db,
    ):
        response = await execute_block(
            block=block,
            block_id="pass-through",
            input_data={"values": original_values, "name": "test"},
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-4",
            matched_credentials={},
            dry_run=False,
        )

    assert isinstance(response, BlockOutputResponse)
    assert block._captured_inputs["values"] == original_values
    assert block._captured_inputs["name"] == "test"


@pytest.mark.asyncio(loop_scope="session")
async def test_coerce_string_to_int():
    """String number → int."""
    block = _make_coerce_block(
        "int-block",
        "Int Block",
        {"count": int},
    )

    mock_workspace_db = MagicMock()
    mock_workspace_db.get_or_create_workspace = AsyncMock(
        return_value=MagicMock(id="ws-1")
    )

    with patch(
        "backend.copilot.tools.helpers.workspace_db",
        return_value=mock_workspace_db,
    ):
        response = await execute_block(
            block=block,
            block_id="int-block",
            input_data={"count": "42"},
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-5",
            matched_credentials={},
            dry_run=False,
        )

    assert isinstance(response, BlockOutputResponse)
    assert block._captured_inputs["count"] == 42
    assert isinstance(block._captured_inputs["count"], int)


@pytest.mark.asyncio(loop_scope="session")
async def test_coerce_skips_none_values():
    """None values are not coerced (they may be optional fields)."""
    block = _make_coerce_block(
        "optional-block",
        "Optional Block",
        {"data": list[str], "label": str},
    )

    mock_workspace_db = MagicMock()
    mock_workspace_db.get_or_create_workspace = AsyncMock(
        return_value=MagicMock(id="ws-1")
    )

    with patch(
        "backend.copilot.tools.helpers.workspace_db",
        return_value=mock_workspace_db,
    ):
        response = await execute_block(
            block=block,
            block_id="optional-block",
            input_data={"label": "test"},
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-6",
            matched_credentials={},
            dry_run=False,
        )

    assert isinstance(response, BlockOutputResponse)
    # 'data' was not provided, so it should not appear in captured inputs
    assert "data" not in block._captured_inputs


@pytest.mark.asyncio(loop_scope="session")
async def test_coerce_union_type_preserves_valid_member():
    """Union-typed fields should not be coerced when the value matches a member."""
    block = _make_coerce_block(
        "union-block",
        "Union Block",
        {"content": str | list[str]},
    )

    mock_workspace_db = MagicMock()
    mock_workspace_db.get_or_create_workspace = AsyncMock(
        return_value=MagicMock(id="ws-1")
    )

    with patch(
        "backend.copilot.tools.helpers.workspace_db",
        return_value=mock_workspace_db,
    ):
        response = await execute_block(
            block=block,
            block_id="union-block",
            input_data={"content": ["a", "b"]},
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-7",
            matched_credentials={},
            dry_run=False,
        )

    assert isinstance(response, BlockOutputResponse)
    # list[str] should NOT be stringified to '["a", "b"]'
    assert block._captured_inputs["content"] == ["a", "b"]
    assert isinstance(block._captured_inputs["content"], list)


@pytest.mark.asyncio(loop_scope="session")
async def test_coerce_inner_elements_of_generic():
    """Inner elements of generic containers are recursively coerced."""
    block = _make_coerce_block(
        "inner-coerce",
        "Inner Coerce",
        {"values": list[str]},
    )

    mock_workspace_db = MagicMock()
    mock_workspace_db.get_or_create_workspace = AsyncMock(
        return_value=MagicMock(id="ws-1")
    )

    with patch(
        "backend.copilot.tools.helpers.workspace_db",
        return_value=mock_workspace_db,
    ):
        response = await execute_block(
            block=block,
            block_id="inner-coerce",
            # Inner elements are ints, but target is list[str]
            input_data={"values": [1, 2, 3]},
            user_id=_TEST_USER_ID,
            session_id=_TEST_SESSION_ID,
            node_exec_id="exec-8",
            matched_credentials={},
            dry_run=False,
        )

    assert isinstance(response, BlockOutputResponse)
    # Inner elements should be coerced from int to str
    assert block._captured_inputs["values"] == ["1", "2", "3"]
    assert all(isinstance(v, str) for v in block._captured_inputs["values"])


# ---------------------------------------------------------------------------
# prepare_block_for_execution tests
# ---------------------------------------------------------------------------

_PREP_USER = "prep-user"
_PREP_SESSION = "prep-session"


def _make_prep_session(session_id: str = _PREP_SESSION) -> MagicMock:
    session = MagicMock()
    session.session_id = session_id
    return session


def _make_simple_block(
    block_id: str = "blk-1",
    name: str = "Simple Block",
    disabled: bool = False,
    required: list[str] | None = None,
    properties: dict[str, Any] | None = None,
) -> MagicMock:
    block = MagicMock()
    block.id = block_id
    block.name = name
    block.disabled = disabled
    block.description = ""
    block.block_type = MagicMock()

    schema = {
        "type": "object",
        "properties": properties or {"text": {"type": "string"}},
        "required": required or [],
    }
    block.input_schema.jsonschema.return_value = schema
    block.input_schema.get_credentials_fields.return_value = {}
    block.input_schema.get_credentials_fields_info.return_value = {}
    return block


def _patch_excluded(block_ids: set | None = None, block_types: set | None = None):
    # ``block_run_refusal`` reads these off ``block_meta`` each time it runs,
    # so the source module is the patch target.  They were read from
    # ``tools.find_block`` until that module went; ``create=True`` meant the
    # patch kept "working" against a name that was no longer there, and the
    # exclusions under test silently stopped being exercised.
    return (
        patch(
            "backend.copilot.capabilities.block_meta.COPILOT_EXCLUDED_BLOCK_IDS",
            new=block_ids or set(),
        ),
        patch(
            "backend.copilot.capabilities.block_meta.COPILOT_EXCLUDED_BLOCK_TYPES",
            new=block_types or set(),
        ),
    )


@pytest.mark.asyncio
async def test_prepare_block_not_found() -> None:
    excl_ids, excl_types = _patch_excluded()
    with (
        patch("backend.copilot.tools.helpers.get_block", return_value=None),
        excl_ids,
        excl_types,
    ):
        result = await prepare_block_for_execution(
            block_id="missing",
            input_data={},
            user_id=_PREP_USER,
            session=_make_prep_session(),
            session_id=_PREP_SESSION,
            dry_run=False,
        )
    assert isinstance(result, ErrorResponse)
    assert "not found" in result.message


@pytest.mark.asyncio
async def test_prepare_block_disabled() -> None:
    block = StoreValueBlock()
    block.disabled = True
    excl_ids, excl_types = _patch_excluded()
    with (
        patch("backend.copilot.tools.helpers.get_block", return_value=block),
        excl_ids,
        excl_types,
    ):
        result = await prepare_block_for_execution(
            block_id="blk-1",
            input_data={},
            user_id=_PREP_USER,
            session=_make_prep_session(),
            session_id=_PREP_SESSION,
            dry_run=False,
        )
    assert isinstance(result, ErrorResponse)
    assert result.message == block.disabled_message()


@pytest.mark.asyncio
async def test_prepare_block_unrecognized_fields() -> None:
    block = _make_simple_block(properties={"text": {"type": "string"}})
    excl_ids, excl_types = _patch_excluded()
    with (
        patch("backend.copilot.tools.helpers.get_block", return_value=block),
        excl_ids,
        excl_types,
        patch(
            "backend.copilot.tools.helpers.resolve_block_credentials",
            AsyncMock(return_value=({}, [])),
        ),
        patch(
            "backend.copilot.tools.helpers.expand_file_refs_in_args",
            AsyncMock(side_effect=lambda d, *a, **kw: d),
        ),
    ):
        result = await prepare_block_for_execution(
            block_id="blk-1",
            input_data={"text": "hi", "unknown_field": "oops"},
            user_id=_PREP_USER,
            session=_make_prep_session(),
            session_id=_PREP_SESSION,
            dry_run=False,
        )
    assert isinstance(result, InputValidationErrorResponse)
    assert "unknown_field" in result.unrecognized_fields


@pytest.mark.asyncio
async def test_prepare_block_missing_credentials() -> None:
    block = _make_simple_block()
    mock_cred = MagicMock()
    excl_ids, excl_types = _patch_excluded()
    with (
        patch("backend.copilot.tools.helpers.get_block", return_value=block),
        excl_ids,
        excl_types,
        patch(
            "backend.copilot.tools.helpers.resolve_block_credentials",
            AsyncMock(return_value=({}, [mock_cred])),
        ),
        patch(
            "backend.copilot.tools.helpers.build_missing_credentials_from_field_info",
            return_value={"cred_key": mock_cred},
        ),
    ):
        result = await prepare_block_for_execution(
            block_id="blk-1",
            input_data={},
            user_id=_PREP_USER,
            session=_make_prep_session(),
            session_id=_PREP_SESSION,
            dry_run=False,
        )
    assert isinstance(result, SetupRequirementsResponse)


@pytest.mark.asyncio
async def test_prepare_block_success_returns_preparation() -> None:
    block = _make_simple_block(
        required=["text"], properties={"text": {"type": "string"}}
    )
    excl_ids, excl_types = _patch_excluded()
    with (
        patch("backend.copilot.tools.helpers.get_block", return_value=block),
        excl_ids,
        excl_types,
        patch(
            "backend.copilot.tools.helpers.resolve_block_credentials",
            AsyncMock(return_value=({}, [])),
        ),
        patch(
            "backend.copilot.tools.helpers.expand_file_refs_in_args",
            AsyncMock(side_effect=lambda d, *a, **kw: d),
        ),
    ):
        result = await prepare_block_for_execution(
            block_id="blk-1",
            input_data={"text": "hello"},
            user_id=_PREP_USER,
            session=_make_prep_session(),
            session_id=_PREP_SESSION,
            dry_run=False,
        )
    assert isinstance(result, BlockPreparation)
    assert result.required_non_credential_keys == {"text"}
    assert result.provided_input_keys == {"text"}


@pytest.mark.asyncio
async def test_prepare_block_excluded_by_type() -> None:
    """prepare_block_for_execution returns ErrorResponse for excluded block types."""
    from backend.blocks import BlockType

    block = _make_simple_block()
    block.block_type = BlockType.AGENT

    excl_ids, excl_types = _patch_excluded(block_types={BlockType.AGENT})
    with (
        patch("backend.copilot.tools.helpers.get_block", return_value=block),
        excl_ids,
        excl_types,
    ):
        result = await prepare_block_for_execution(
            block_id="blk-agent",
            input_data={},
            user_id=_PREP_USER,
            session=_make_prep_session(),
            session_id=_PREP_SESSION,
            dry_run=False,
        )
    assert isinstance(result, ErrorResponse)
    assert "cannot be run directly" in result.message


@pytest.mark.asyncio
async def test_prepare_block_excluded_by_id() -> None:
    """prepare_block_for_execution returns ErrorResponse for excluded block IDs."""
    block = _make_simple_block(block_id="blk-excluded")

    excl_ids, excl_types = _patch_excluded(block_ids={"blk-excluded"})
    with (
        patch("backend.copilot.tools.helpers.get_block", return_value=block),
        excl_ids,
        excl_types,
    ):
        result = await prepare_block_for_execution(
            block_id="blk-excluded",
            input_data={},
            user_id=_PREP_USER,
            session=_make_prep_session(),
            session_id=_PREP_SESSION,
            dry_run=False,
        )
    assert isinstance(result, ErrorResponse)
    assert "cannot be run directly" in result.message


@pytest.mark.asyncio
async def test_prepare_block_file_ref_expansion_error() -> None:
    """prepare_block_for_execution returns ErrorResponse when file-ref expansion fails."""
    from backend.copilot.sdk.file_ref import FileRefExpansionError

    block = _make_simple_block(properties={"text": {"type": "string"}})
    excl_ids, excl_types = _patch_excluded()
    with (
        patch("backend.copilot.tools.helpers.get_block", return_value=block),
        excl_ids,
        excl_types,
        patch(
            "backend.copilot.tools.helpers.resolve_block_credentials",
            AsyncMock(return_value=({}, [])),
        ),
        patch(
            "backend.copilot.tools.helpers.expand_file_refs_in_args",
            AsyncMock(
                side_effect=FileRefExpansionError("@@agptfile:missing.txt not found")
            ),
        ),
    ):
        result = await prepare_block_for_execution(
            block_id="blk-1",
            input_data={"text": "@@agptfile:missing.txt"},
            user_id=_PREP_USER,
            session=_make_prep_session(),
            session_id=_PREP_SESSION,
            dry_run=False,
        )
    assert isinstance(result, ErrorResponse)
    assert "file reference" in result.message.lower()


# ---------------------------------------------------------------------------
# Null credential-field normalisation tests
# ---------------------------------------------------------------------------


def _make_block_with_cred_field(
    field_name: str = "credentials",
) -> MagicMock:
    """Simple block that declares one credential-typed input field."""
    block = _make_simple_block(
        required=["term"],
        properties={
            "term": {"type": "string"},
            field_name: {"type": "object"},
        },
    )
    block.input_schema.get_credentials_fields.return_value = {field_name: MagicMock()}
    return block


@pytest.mark.asyncio
async def test_prepare_block_null_credentials_field_stripped() -> None:
    """Passing credentials=None is equivalent to omitting the field entirely."""
    block = _make_block_with_cred_field()
    excl_ids, excl_types = _patch_excluded()
    with (
        patch("backend.copilot.tools.helpers.get_block", return_value=block),
        excl_ids,
        excl_types,
        patch(
            "backend.copilot.tools.helpers.resolve_block_credentials",
            AsyncMock(return_value=({}, [])),
        ),
        patch(
            "backend.copilot.tools.helpers.expand_file_refs_in_args",
            AsyncMock(side_effect=lambda d, *a, **kw: d),
        ),
    ):
        result = await prepare_block_for_execution(
            block_id="blk-1",
            input_data={"term": "hello", "credentials": None},
            user_id=_PREP_USER,
            session=_make_prep_session(),
            session_id=_PREP_SESSION,
            dry_run=False,
        )
    assert isinstance(result, BlockPreparation)


@pytest.mark.asyncio
async def test_prepare_block_null_credentials_same_as_absent() -> None:
    """credentials=None and no credentials key produce identical results."""
    block = _make_block_with_cred_field()
    excl_ids, excl_types = _patch_excluded()

    async def _run(input_data: dict):
        with (
            patch("backend.copilot.tools.helpers.get_block", return_value=block),
            excl_ids,
            excl_types,
            patch(
                "backend.copilot.tools.helpers.resolve_block_credentials",
                AsyncMock(return_value=({}, [])),
            ),
            patch(
                "backend.copilot.tools.helpers.expand_file_refs_in_args",
                AsyncMock(side_effect=lambda d, *a, **kw: d),
            ),
        ):
            return await prepare_block_for_execution(
                block_id="blk-1",
                input_data=input_data,
                user_id=_PREP_USER,
                session=_make_prep_session(),
                session_id=_PREP_SESSION,
                dry_run=False,
            )

    result_absent = await _run({"term": "hello"})
    result_null = await _run({"term": "hello", "credentials": None})
    assert type(result_absent) is type(result_null)
    assert isinstance(result_absent, BlockPreparation)


@pytest.mark.asyncio
async def test_prepare_block_null_non_credential_field_not_stripped() -> None:
    """Null on a regular (non-credential) field is left intact."""
    block = _make_block_with_cred_field()
    # Override schema to also include a non-credential nullable field
    block.input_schema.jsonschema.return_value = {
        "type": "object",
        "properties": {
            "term": {"type": "string"},
            "optional_note": {"type": ["string", "null"]},
            "credentials": {"type": "object"},
        },
        "required": ["term"],
    }
    excl_ids, excl_types = _patch_excluded()
    captured: list[dict] = []

    async def _capture_resolve(user_id, block, input_data, expert_id=None, **_):
        captured.append(dict(input_data))
        return {}, []

    with (
        patch("backend.copilot.tools.helpers.get_block", return_value=block),
        excl_ids,
        excl_types,
        patch(
            "backend.copilot.tools.helpers.resolve_block_credentials",
            side_effect=_capture_resolve,
        ),
        patch(
            "backend.copilot.tools.helpers.expand_file_refs_in_args",
            AsyncMock(side_effect=lambda d, *a, **kw: d),
        ),
    ):
        await prepare_block_for_execution(
            block_id="blk-1",
            input_data={"term": "hello", "optional_note": None, "credentials": None},
            user_id=_PREP_USER,
            session=_make_prep_session(),
            session_id=_PREP_SESSION,
            dry_run=False,
        )

    assert len(captured) == 1
    seen = captured[0]
    # credentials (credential field) should have been stripped
    assert "credentials" not in seen
    # optional_note (non-credential field) must remain
    assert "optional_note" in seen
    assert seen["optional_note"] is None


# ---------------------------------------------------------------------------
# Auto-credentials (Google Drive picker) regression tests for execute_block
# ---------------------------------------------------------------------------


def _make_block_with_auto_creds(
    field_name: str = "spreadsheet",
    kwarg_name: str = "credentials",
    provider: str = "google",
):
    """Mock block exposing one auto_credentials field (Drive picker style)."""
    block = _make_block(block_id="drive-consumer", name="DriveConsumer")
    block.input_schema.get_auto_credentials_fields = MagicMock(
        return_value={
            kwarg_name: {
                "field_name": field_name,
                "config": {
                    "provider": provider,
                    "type": "oauth2",
                    "scopes": ["https://www.googleapis.com/auth/drive.file"],
                },
            }
        }
    )
    block.input_schema.get_credentials_fields = MagicMock(return_value={})
    block.input_schema.jsonschema = MagicMock(
        return_value={
            "type": "object",
            "properties": {
                field_name: {
                    "type": "object",
                    "title": "Spreadsheet",
                    "format": "google-drive-picker",
                    "google_drive_picker_config": {
                        "multiselect": False,
                        "allowed_views": ["SPREADSHEETS"],
                    },
                },
                "range": {"type": "string", "title": "Range"},
            },
            "required": [field_name],
        }
    )
    return block


@pytest.mark.asyncio(loop_scope="session")
class TestExecuteBlockAutoCredentials:
    async def test_happy_path_resolves_picker_credentials(self):
        """Drive file with valid _credentials_id → block executes with creds injected."""
        block = _make_block_with_auto_creds()
        credit_patch, _mock_credit = _patch_credit_db()
        mock_creds = MagicMock(id="cred-id-123", provider="google", type="oauth2")
        mock_lease = _credential_lease(mock_creds)
        creds_manager_cls = MagicMock()
        creds_manager_cls.return_value.scoped.return_value = (
            creds_manager_cls.return_value
        )
        creds_manager_cls.return_value.acquire_lease = AsyncMock(
            return_value=mock_lease
        )
        creds_manager_cls.return_value.get = AsyncMock(return_value=None)

        with (
            _patch_workspace(),
            credit_patch,
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                creds_manager_cls,
            ),
        ):
            result = await execute_block(
                block=block,
                block_id="drive-consumer",
                input_data={
                    "spreadsheet": {
                        "_credentials_id": "cred-id-123",
                        "id": "file-1",
                        "name": "Test.xlsx",
                        "mimeType": "application/vnd.google-apps.spreadsheet",
                    },
                    "range": "A1:C10",
                },
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-drive-1",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, BlockOutputResponse)
        assert result.success is True
        creds_manager_cls.return_value.acquire_lease.assert_awaited_once_with(
            _USER, "cred-id-123"
        )
        mock_lease.release.assert_awaited_once()

    async def test_missing_credentials_id_returns_setup_requirements(self):
        """Drive field without _credentials_id → SetupRequirementsResponse
        surfacing the picker field to the frontend."""
        block = _make_block_with_auto_creds()
        credit_patch, _ = _patch_credit_db()

        with (
            _patch_workspace(),
            credit_patch,
        ):
            result = await execute_block(
                block=block,
                block_id="drive-consumer",
                input_data={
                    "spreadsheet": {
                        "id": "file-1",
                        "name": "Test.xlsx",
                        "mimeType": "application/vnd.google-apps.spreadsheet",
                    },
                    "range": "A1:C10",
                },
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-drive-2",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, SetupRequirementsResponse)
        inputs = result.setup_info.requirements["inputs"]
        picker_field = next((i for i in inputs if i["name"] == "spreadsheet"), None)
        assert picker_field is not None
        assert picker_field["format"] == "google-drive-picker"
        assert "google_drive_picker_config" in picker_field

    async def test_chained_none_credentials_id_skips_acquisition(self):
        """_credentials_id=None (upstream-chained) → skip acquire, execute anyway."""
        block = _make_block_with_auto_creds()
        credit_patch, _ = _patch_credit_db()
        creds_manager_cls = MagicMock()
        creds_manager_cls.return_value.scoped.return_value = (
            creds_manager_cls.return_value
        )
        creds_manager_cls.return_value.acquire_lease = AsyncMock()
        creds_manager_cls.return_value.get = AsyncMock(return_value=None)

        with (
            _patch_workspace(),
            credit_patch,
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                creds_manager_cls,
            ),
        ):
            result = await execute_block(
                block=block,
                block_id="drive-consumer",
                input_data={
                    "spreadsheet": {
                        "_credentials_id": None,
                        "id": "file-1",
                        "name": "Test.xlsx",
                        "mimeType": "application/vnd.google-apps.spreadsheet",
                    },
                    "range": "A1:C10",
                },
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-drive-3",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, BlockOutputResponse)
        creds_manager_cls.return_value.acquire_lease.assert_not_awaited()

    async def test_no_file_selected_returns_setup_requirements(self):
        """Drive field provided as None → SetupRequirementsResponse."""
        block = _make_block_with_auto_creds()
        credit_patch, _ = _patch_credit_db()

        with (
            _patch_workspace(),
            credit_patch,
        ):
            result = await execute_block(
                block=block,
                block_id="drive-consumer",
                input_data={"spreadsheet": None, "range": "A1:C10"},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-drive-4",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, SetupRequirementsResponse)
        assert result.setup_info.user_readiness.ready_to_run is False

    async def test_a_refused_picker_credential_is_answered_in_our_own_words(self):
        """The error wraps the model's own input in our guidance, so the content
        judge has nothing from outside in it to read."""
        block = _make_block_with_auto_creds()
        credit_patch, _ = _patch_credit_db()

        with _patch_workspace(), credit_patch:
            result = await execute_block(
                block=block,
                block_id="drive-consumer",
                input_data={
                    "spreadsheet": {"id": "f", "name": "Q3.xlsx", "_credentials_id": ""}
                },
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-drive-refused",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, ErrorResponse) and "re-select" in result.message
        assert result.outside == ()

    async def test_auto_credential_leases_released_when_coerce_raises(self):
        """Regression guard for Sentry r3135420231: if coerce_inputs_to_schema
        raises between acquire_auto_credentials and the inner wait_for try,
        the auto-credential leases must still be released."""
        block = _make_block_with_auto_creds()
        credit_patch, _ = _patch_credit_db()
        mock_creds = MagicMock(id="cred-id-123", provider="google", type="oauth2")
        mock_lease = _credential_lease(mock_creds)
        creds_manager_cls = MagicMock()
        creds_manager_cls.return_value.scoped.return_value = (
            creds_manager_cls.return_value
        )
        creds_manager_cls.return_value.acquire_lease = AsyncMock(
            return_value=mock_lease
        )
        creds_manager_cls.return_value.get = AsyncMock(return_value=None)

        with (
            _patch_workspace(),
            credit_patch,
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                creds_manager_cls,
            ),
            patch(
                "backend.copilot.tools.helpers.coerce_inputs_to_schema",
                side_effect=RuntimeError("boom during coerce"),
            ),
        ):
            result = await execute_block(
                block=block,
                block_id="drive-consumer",
                input_data={
                    "spreadsheet": {
                        "_credentials_id": "cred-id-123",
                        "id": "file-1",
                        "name": "Test.xlsx",
                        "mimeType": "application/vnd.google-apps.spreadsheet",
                    },
                    "range": "A1:C10",
                },
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-drive-5",
                matched_credentials={},
                dry_run=False,
            )

        # Exception propagates to the outer ErrorResponse path, but the lease
        # must have been released on the way out.
        assert isinstance(result, ErrorResponse)
        mock_lease.release.assert_awaited_once()

    async def test_auto_credential_leases_released_on_insufficient_credits(self):
        """Early-return from the refused debit must still release
        auto-credential leases (same r3135420231 surface, different trigger)."""
        block = _make_block_with_auto_creds()
        # the debit refuses → early return ErrorResponse before the block runs
        credit_patch, _ = _patch_credit_db(
            get_credits_return=100,
            spend_credits_side_effect=InsufficientBalanceError(
                "Low balance", _USER, 0, 10
            ),
        )
        mock_creds = MagicMock(id="cred-id-123", provider="google", type="oauth2")
        mock_lease = _credential_lease(mock_creds)
        creds_manager_cls = MagicMock()
        creds_manager_cls.return_value.scoped.return_value = (
            creds_manager_cls.return_value
        )
        creds_manager_cls.return_value.acquire_lease = AsyncMock(
            return_value=mock_lease
        )
        creds_manager_cls.return_value.get = AsyncMock(return_value=None)

        with (
            _patch_workspace(),
            credit_patch,
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                creds_manager_cls,
            ),
            patch(
                "backend.copilot.tools.helpers.block_usage_cost",
                return_value=(10, {}),
            ),
        ):
            result = await execute_block(
                block=block,
                block_id="drive-consumer",
                input_data={
                    "spreadsheet": {
                        "_credentials_id": "cred-id-123",
                        "id": "file-1",
                        "name": "Test.xlsx",
                        "mimeType": "application/vnd.google-apps.spreadsheet",
                    },
                    "range": "A1:C10",
                },
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-drive-6",
                matched_credentials={},
                dry_run=False,
            )

        assert isinstance(result, ErrorResponse)
        assert "Insufficient credits" in result.message
        assert block.runs == 0
        mock_lease.release.assert_awaited_once()


@pytest.mark.asyncio
class TestExecuteBlockCredentialLeases:
    async def test_regular_credentials_are_leased_and_released(self):
        block = _make_block()
        captured: dict[str, Any] = {}
        credentials = MagicMock(id="cred-1", provider="codex", type="oauth2")
        lease = _credential_lease(credentials)
        manager = MagicMock()
        manager.scoped.return_value = manager
        manager.acquire_lease = AsyncMock(return_value=lease)
        manager.get = AsyncMock(return_value=credentials)
        credit_patch, _ = _patch_credit_db()

        async def execute(_input_data: dict, **kwargs: Any):
            captured.update(kwargs)
            yield "result", "ok"

        block.execute = execute
        credential_meta = CredentialsMetaInput[
            Literal[ProviderName.CODEX], Literal["oauth2"]
        ](id="cred-1", provider=ProviderName.CODEX, type="oauth2")

        with (
            _patch_workspace(),
            _patch_user_db(),
            credit_patch,
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                return_value=manager,
            ),
        ):
            result = await execute_block(
                block=block,
                block_id="block-1",
                input_data={},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-lease-1",
                matched_credentials={"credentials": credential_meta},
                dry_run=False,
            )

        assert isinstance(result, BlockOutputResponse)
        assert captured["credentials"] is credentials
        assert captured["credential_leases"] == {"credentials": lease}
        manager.acquire_lease.assert_awaited_once_with(_USER, "cred-1")
        manager.get.assert_not_awaited()
        lease.release.assert_awaited_once()

    async def test_codex_entitlement_is_checked_against_acquired_credentials(self):
        block = _make_block()
        credentials = MagicMock(id="cred-1", provider="codex", type="oauth2")
        lease = _credential_lease(credentials)
        manager = MagicMock()
        manager.scoped.return_value = manager
        manager.acquire_lease = AsyncMock(return_value=lease)
        credit_patch, _ = _patch_credit_db()
        credential_meta = CredentialsMetaInput[
            Literal[ProviderName.CODEX], Literal["oauth2"]
        ](id="cred-1", provider=ProviderName.CODEX, type="oauth2")
        gate = AsyncMock(side_effect=UserPaywalledError("Max plan required"))

        with (
            _patch_workspace(),
            _patch_user_db(),
            credit_patch,
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                return_value=manager,
            ),
            patch(
                "backend.copilot.tools.helpers.enforce_codex_access",
                new=gate,
            ),
        ):
            result = await execute_block(
                block=block,
                block_id="block-1",
                input_data={},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-entitlement",
                matched_credentials={"credentials": credential_meta},
                dry_run=False,
            )

        assert isinstance(result, ErrorResponse)
        assert "Max plan required" in result.message
        gate.assert_awaited_once_with(_USER)
        manager.acquire_lease.assert_awaited_once_with(_USER, "cred-1")
        lease.release.assert_awaited_once()

    async def test_credential_metadata_cannot_hide_authoritative_codex_provider(self):
        block = _make_block()
        credentials = MagicMock(id="cred-1", provider="codex", type="oauth2")
        lease = _credential_lease(credentials)
        manager = MagicMock()
        manager.scoped.return_value = manager
        manager.acquire_lease = AsyncMock(return_value=lease)
        credit_patch, _ = _patch_credit_db()
        credential_meta = CredentialsMetaInput[
            Literal[ProviderName.OPENAI, ProviderName.CODEX],
            Literal["api_key", "oauth2"],
        ](id="cred-1", provider=ProviderName.OPENAI, type="oauth2")
        gate = AsyncMock()

        with (
            _patch_workspace(),
            _patch_user_db(),
            credit_patch,
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                return_value=manager,
            ),
            patch(
                "backend.copilot.tools.helpers.enforce_codex_access",
                new=gate,
            ),
        ):
            result = await execute_block(
                block=block,
                block_id="block-1",
                input_data={},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-disguised-codex",
                matched_credentials={"credentials": credential_meta},
                dry_run=False,
            )

        assert isinstance(result, ErrorResponse)
        assert "Failed to retrieve credentials" in result.message
        gate.assert_not_awaited()
        manager.acquire_lease.assert_awaited_once_with(_USER, "cred-1")
        lease.release.assert_awaited_once()

    async def test_ordinary_credentials_are_leased_and_released(self):
        block = _make_block()
        captured: dict[str, Any] = {}
        credentials = MagicMock(id="cred-1", provider="openai", type="api_key")
        lease = _credential_lease(credentials)
        manager = MagicMock()
        manager.scoped.return_value = manager
        manager.acquire_lease = AsyncMock(return_value=lease)
        credit_patch, _ = _patch_credit_db()

        async def execute(_input_data: dict, **kwargs: Any):
            captured.update(kwargs)
            yield "result", "ok"

        block.execute = execute
        credential_meta = CredentialsMetaInput[
            Literal[ProviderName.OPENAI], Literal["api_key"]
        ](id="cred-1", provider=ProviderName.OPENAI, type="api_key")

        with (
            _patch_workspace(),
            _patch_user_db(),
            credit_patch,
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                return_value=manager,
            ),
        ):
            result = await execute_block(
                block=block,
                block_id="block-1",
                input_data={},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-api-key",
                matched_credentials={"credentials": credential_meta},
                dry_run=False,
            )

        assert isinstance(result, BlockOutputResponse)
        assert captured["credentials"] is credentials
        assert captured["credential_leases"] == {"credentials": lease}
        manager.acquire_lease.assert_awaited_once_with(_USER, "cred-1")
        lease.release.assert_awaited_once()

    async def test_regular_lease_is_released_when_input_coercion_fails(self):
        block = _make_block()
        credentials = MagicMock(id="cred-1", provider="codex", type="oauth2")
        lease = _credential_lease(credentials)
        manager = MagicMock()
        manager.scoped.return_value = manager
        manager.acquire_lease = AsyncMock(return_value=lease)
        manager.get = AsyncMock(return_value=credentials)
        credit_patch, _ = _patch_credit_db()
        credential_meta = CredentialsMetaInput[
            Literal[ProviderName.CODEX], Literal["oauth2"]
        ](id="cred-1", provider=ProviderName.CODEX, type="oauth2")

        with (
            _patch_workspace(),
            _patch_user_db(),
            credit_patch,
            patch(
                "backend.copilot.tools.helpers.IntegrationCredentialsManager",
                return_value=manager,
            ),
            patch(
                "backend.copilot.tools.helpers.coerce_inputs_to_schema",
                side_effect=RuntimeError("coercion failed"),
            ),
        ):
            result = await execute_block(
                block=block,
                block_id="block-1",
                input_data={},
                user_id=_USER,
                session_id=_SESSION,
                node_exec_id="exec-lease-2",
                matched_credentials={"credentials": credential_meta},
                dry_run=False,
            )

        assert isinstance(result, ErrorResponse)
        lease.release.assert_awaited_once()


class TestRequireLibraryCheck:
    """Tests for the library-similarity gate. The gate is turn-scoped:
    only the current turn's in-flight find_library_agent calls satisfy
    it, so a stale call from an earlier turn (against an unrelated
    goal_summary) cannot pass create_agent through."""

    def test_inflight_with_args_satisfies(self):
        session = make_session("user-lib-check", guide_read=False, library_check=False)
        session.announce_inflight_tool_call(
            "find_library_agent",
            arguments={"for_creation": True, "goal_summary": "summarise emails"},
        )
        assert require_library_check(session, "create_agent") is None

    def test_inflight_with_empty_goal_summary_does_not_satisfy(self):
        session = make_session("user-lib-check", guide_read=False, library_check=False)
        session.announce_inflight_tool_call(
            "find_library_agent",
            arguments={"for_creation": True, "goal_summary": ""},
        )
        result = require_library_check(session, "create_agent")
        assert isinstance(result, ErrorResponse)

    def test_inflight_with_for_creation_false_does_not_satisfy(self):
        session = make_session("user-lib-check", guide_read=False, library_check=False)
        session.announce_inflight_tool_call(
            "find_library_agent",
            arguments={"for_creation": False, "goal_summary": "x"},
        )
        result = require_library_check(session, "create_agent")
        assert isinstance(result, ErrorResponse)

    async def test_sdk_dispatch_satisfies_the_gate(self):
        """The SDK engine is the one that runs this gate in production, and it
        reaches ``find_library_agent`` through the MCP adapter rather than the
        baseline executor — so a real call there has to register or the gate
        refuses create_agent forever. Every other test here fabricates the
        announcement, which is why the hole stayed green.

        The tool is a real ``BaseTool``: the announce lives in
        ``BaseTool.execute``, after its gates, so a mock standing in for the
        tool would skip the very line under test."""
        from backend.copilot.sdk.tool_adapter import _execute_tool_sync
        from backend.copilot.tools.base import BaseTool
        from backend.copilot.tools.models import ErrorResponse

        class _FindLibraryAgent(BaseTool):
            @property
            def name(self) -> str:
                return "find_library_agent"

            @property
            def description(self) -> str:
                return "stub"

            @property
            def parameters(self) -> dict:
                return {"type": "object", "properties": {}}

            async def _execute(self, user_id, session, **kwargs):
                return ErrorResponse(message="ran", session_id=session.session_id)

        session = make_session("user-lib-check", guide_read=False, library_check=False)

        await _execute_tool_sync(
            _FindLibraryAgent(),
            "user-lib-check",
            session,
            {"for_creation": True, "goal_summary": "summarise emails"},
        )

        assert require_library_check(session, "create_agent") is None

    def test_inflight_name_only_does_not_satisfy(self):
        session = make_session("user-lib-check", guide_read=False, library_check=False)
        session.announce_inflight_tool_call("find_library_agent")
        result = require_library_check(session, "create_agent")
        assert isinstance(result, ErrorResponse)

    def test_history_only_call_does_not_satisfy(self):
        """A find_library_agent call recorded in session.messages from a
        prior turn must NOT satisfy the gate — it was almost certainly
        against an unrelated goal_summary."""
        from backend.copilot.model import ChatMessage

        session = make_session("user-lib-check", guide_read=False, library_check=False)
        session.messages.append(
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "function": {
                            "name": "find_library_agent",
                            "arguments": (
                                '{"for_creation": true, '
                                '"goal_summary": "summarise emails"}'
                            ),
                        }
                    }
                ],
            )
        )
        result = require_library_check(session, "create_agent")
        assert isinstance(result, ErrorResponse)

    def test_returns_error_when_not_called(self):
        session = make_session("user-lib-check", guide_read=False, library_check=False)
        result = require_library_check(session, "create_agent")
        assert isinstance(result, ErrorResponse)
        assert "find_library_agent" in result.message
        assert "for_creation" in result.message
        assert "library_check_ack" in result.message

    def test_bypassed_in_builder_context(self):
        session = make_session("user-lib-check", guide_read=False, library_check=False)
        session.metadata.builder_graph_id = "some-graph-id"
        assert require_library_check(session, "create_agent") is None


class TestPickerInputs:
    """Setup cards carry only picker-backed inputs; the rest is asked in chat."""

    _schema: ClassVar[dict[str, Any]] = {
        "properties": {
            "term": {"type": "string"},
            "limit": {"type": "integer", "default": 10, "advanced": True},
            "spreadsheet": {
                "type": "object",
                "format": "google-drive-picker",
            },
            "doc": {
                "type": "object",
                "auto_credentials": {"provider": "google", "kwarg_name": "creds"},
            },
            "credentials": {"type": "object"},
        },
        "required": ["term", "spreadsheet", "credentials"],
    }

    def test_is_picker_field(self):
        assert is_picker_field({"format": "google-drive-picker"})
        assert is_picker_field({"auto_credentials": {"provider": "google"}})
        assert not is_picker_field({"type": "string"})
        assert not is_picker_field(None)

    def test_only_picker_fields_survive(self):
        inputs = get_picker_inputs_from_schema(
            self._schema, exclude_fields={"credentials"}
        )
        assert [i["name"] for i in inputs] == ["spreadsheet", "doc"]

    def test_plain_inputs_yield_empty_list(self):
        schema = {
            "properties": {"term": {"type": "string"}},
            "required": ["term"],
        }
        assert get_picker_inputs_from_schema(schema) == []
        assert len(get_inputs_from_schema(schema)) == 1

    def test_provided_values_are_kept_on_picker_fields(self):
        picked = {"id": "file-1", "name": "Sheet"}
        inputs = get_picker_inputs_from_schema(
            self._schema,
            exclude_fields={"credentials"},
            input_data={"term": "bug", "spreadsheet": picked},
        )
        by_name = {i["name"]: i for i in inputs}
        assert by_name["spreadsheet"]["value"] == picked
        assert "term" not in by_name


class TestExecuteBlockExpertFileScope:
    """A ``workspace://`` block input is a second door into the workspace, so
    the run it belongs to must carry the session's expert."""

    async def test_expert_block_run_cannot_read_another_sessions_file(self):
        result = await _store_workspace_file("/sessions/personal/private.txt")
        assert isinstance(result, ErrorResponse)
        assert "outside this expert's scope" in result.message

    async def test_expert_block_run_reads_its_own_session_file(self):
        result = await _store_workspace_file(f"/sessions/{_SESSION}/notes.txt")
        assert isinstance(result, BlockOutputResponse)
        assert result.success is True


async def _store_workspace_file(path: str):
    """Run FileStoreBlock on ``workspace://<path>`` in an expert session."""
    from backend.blocks.basic import FileStoreBlock
    from backend.data.workspace_scope import WorkspaceScope
    from backend.util.workspace_test import _make_workspace_file

    scope_db = MagicMock()
    scope_db.resolve_expert_workspace_scope = AsyncMock(
        return_value=WorkspaceScope(expert_id="expert-a")
    )
    files = MagicMock()
    files.get_workspace_file_by_path = AsyncMock(
        return_value=_make_workspace_file(path=path)
    )
    storage = AsyncMock()
    storage.retrieve.return_value = b"secret"
    credit_patch, _ = _patch_credit_db()

    with (
        _patch_workspace(),
        credit_patch,
        patch("backend.data.db_accessors.workspace_db", return_value=scope_db),
        patch("backend.util.workspace.workspace_db", return_value=files),
        patch("backend.util.workspace.get_workspace_storage", return_value=storage),
        patch("backend.util.file.scan_content_safe", AsyncMock()),
        patch("backend.util.file.get_cloud_storage_handler", AsyncMock()),
    ):
        return await execute_block(
            block=FileStoreBlock(),
            block_id="cbb50872-625b-42f0-8203-a2ae78242d8a",
            input_data={"file_in": f"workspace://{path}", "base_64": True},
            user_id=_USER,
            session_id=_SESSION,
            node_exec_id="exec-scope",
            matched_credentials={},
            dry_run=False,
            expert_id="expert-a",
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_drive_file_from_one_block_runs_the_next_without_the_picker():
    """The model passes a Drive file on as it read it in a block's output.
    Encoded by alias, as stored graph outputs are, it keeps the
    `_credentials_id` the next block's picker field authenticates with."""
    producer = _make_block()

    async def _execute(
        input_data: dict, **kwargs: Any
    ) -> AsyncIterator[tuple[str, Any]]:
        yield "file", GoogleDriveFile.model_validate(
            {
                "id": "file-1",
                "name": "Q3 report",
                "mimeType": "application/vnd.google-apps.spreadsheet",
                "_credentials_id": "cred-1",
            }
        )

    producer.execute = _execute
    creds_manager_cls = MagicMock()
    creds_manager_cls.return_value.scoped.return_value = creds_manager_cls.return_value
    creds_manager_cls.return_value.acquire_lease = AsyncMock(
        return_value=_credential_lease(
            MagicMock(id="cred-1", provider="google", type="oauth2")
        )
    )
    creds_manager_cls.return_value.get = AsyncMock(return_value=None)
    credit_patch, _ = _patch_credit_db()
    with (
        _patch_workspace(),
        patch("backend.copilot.tools.helpers.block_usage_cost", return_value=(0, {})),
        credit_patch,
        patch(
            "backend.copilot.tools.helpers.IntegrationCredentialsManager",
            creds_manager_cls,
        ),
    ):
        produced = await execute_block(
            block=producer,
            block_id="block-1",
            input_data={},
            user_id=_USER,
            session_id=_SESSION,
            node_exec_id="exec-produce",
            matched_credentials={},
            dry_run=False,
        )
        assert isinstance(produced, BlockOutputResponse)
        # The content judge locates the declared outside parts as placed.
        assert produced.outside == (produced.outputs,)
        seen = json.loads(produced.model_dump_json(exclude_none=True))

        consumed = await execute_block(
            block=_make_block_with_auto_creds(),
            block_id="drive-consumer",
            input_data={"spreadsheet": seen["outputs"]["file"][0], "range": "A1"},
            user_id=_USER,
            session_id=_SESSION,
            node_exec_id="exec-consume",
            matched_credentials={},
            dry_run=False,
        )

    assert isinstance(consumed, BlockOutputResponse)
    creds_manager_cls.return_value.acquire_lease.assert_awaited_once_with(
        _USER, "cred-1"
    )


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("dry_run", [False, True])
async def test_output_keys_starting_with_sa_are_kept(dry_run: bool):
    """The encoder drops keys starting with `_sa` unless told not to."""
    value = {"_sales_total": 42, "rows": [{"_sa_region": "EMEA"}]}

    async def _yield_value(*args: Any, **kwargs: Any):
        yield "result", value

    block = _make_block()
    block.execute = _yield_value
    credit_patch, _ = _patch_credit_db()
    with (
        _patch_workspace(),
        patch("backend.copilot.tools.helpers.block_usage_cost", return_value=(0, {})),
        credit_patch,
        patch("backend.copilot.tools.helpers.simulate_block", _yield_value),
    ):
        response = await execute_block(
            block=block,
            block_id="block-1",
            input_data={},
            user_id=_USER,
            session_id=_SESSION,
            node_exec_id="exec-1",
            matched_credentials={},
            dry_run=dry_run,
        )

    assert isinstance(response, BlockOutputResponse)
    assert bool(response.is_dry_run) is dry_run
    assert response.outputs == {"result": [value]}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("dry_run", [False, True])
async def test_unset_output_fields_are_left_out(dry_run: bool):
    """The response dump leaves out unset model fields, but not unset fields
    inside the encoded outputs, so the encoder must: a Drive file with no
    credential would otherwise carry `_credentials_id: null`, which the next
    block reads as a chained file instead of showing the picker."""
    file = GoogleDriveFile.model_validate({"id": "file-1", "name": "Q3 report"})

    async def _yield_file(*args: Any, **kwargs: Any):
        yield "file", file

    block = _make_block()
    block.execute = _yield_file
    credit_patch, _ = _patch_credit_db()
    with (
        _patch_workspace(),
        patch("backend.copilot.tools.helpers.block_usage_cost", return_value=(0, {})),
        credit_patch,
        patch("backend.copilot.tools.helpers.simulate_block", _yield_file),
    ):
        response = await execute_block(
            block=block,
            block_id="block-1",
            input_data={},
            user_id=_USER,
            session_id=_SESSION,
            node_exec_id="exec-1",
            matched_credentials={},
            dry_run=dry_run,
        )

    assert isinstance(response, BlockOutputResponse)
    assert response.outputs == {"file": [{"id": "file-1", "name": "Q3 report"}]}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("dry_run", [False, True])
async def test_an_explicit_none_in_an_output_is_kept(dry_run: bool):
    """Only a model's unset fields are left out: a None a block puts in a
    plain dict is data, and a consumer may treat it apart from a missing key."""
    value = {"status": None, "nested": {"reason": None}}

    async def _yield_value(*args: Any, **kwargs: Any):
        yield "result", value

    block = _make_block()
    block.execute = _yield_value
    credit_patch, _ = _patch_credit_db()
    with (
        _patch_workspace(),
        patch("backend.copilot.tools.helpers.block_usage_cost", return_value=(0, {})),
        credit_patch,
        patch("backend.copilot.tools.helpers.simulate_block", _yield_value),
    ):
        response = await execute_block(
            block=block,
            block_id="block-1",
            input_data={},
            user_id=_USER,
            session_id=_SESSION,
            node_exec_id="exec-1",
            matched_credentials={},
            dry_run=dry_run,
        )

    assert isinstance(response, BlockOutputResponse)
    assert response.outputs == {"result": [value]}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("dry_run", [False, True])
async def test_a_field_left_at_its_default_is_kept(dry_run: bool):
    """Apollo's models override ``model_dump`` to drop fields equal to their
    defaults; the outputs are dumped as the response dump did, without it."""
    contact = Contact.model_validate({"id": "c-1", "free_domain": True})

    async def _yield_contact(*args: Any, **kwargs: Any):
        yield "contact", contact

    block = _make_block()
    block.execute = _yield_contact
    credit_patch, _ = _patch_credit_db()
    with (
        _patch_workspace(),
        patch("backend.copilot.tools.helpers.block_usage_cost", return_value=(0, {})),
        credit_patch,
        patch("backend.copilot.tools.helpers.simulate_block", _yield_contact),
    ):
        response = await execute_block(
            block=block,
            block_id="block-1",
            input_data={},
            user_id=_USER,
            session_id=_SESSION,
            node_exec_id="exec-1",
            matched_credentials={},
            dry_run=dry_run,
        )

    assert isinstance(response, BlockOutputResponse)
    assert response.outputs["contact"][0]["free_domain"] is True


# ---------------------------------------------------------------------------
# Credential choice on unattended turns (SECRT-2804)
# ---------------------------------------------------------------------------


def _exa_key(cred_id: str) -> APIKeyCredentials:
    return APIKeyCredentials(
        id=cred_id, provider="exa", title=cred_id, api_key=SecretStr("k")
    )


async def _prepare_exa_search(
    session: ChatSession,
    saved_creds: list,
    *,
    scheduled: bool = False,
    pins: dict[str, CredentialPin] | None = None,
    chat_picks: dict[str, str] | None = None,
) -> Any:
    """Prepare an Exa search the way run_block does, in a turn the executor
    marked the way it marks every turn, with the pins of the schedule that
    fired it. Run as its own task so the marking stays inside it."""
    redis = MagicMock()
    redis.hgetall = AsyncMock(return_value=chat_picks or {})

    async def turn():
        set_turn_unattended(session, scheduled=scheduled)
        set_turn_credential_pins(pins)
        with (
            patch(
                "backend.copilot.tools.utils.IntegrationCredentialsManager"
            ) as creds_mgr,
            patch(
                "backend.copilot.credential_selection.get_redis_async",
                AsyncMock(return_value=redis),
            ),
            patch(
                "backend.copilot.tools.helpers.expand_file_refs_in_args",
                AsyncMock(side_effect=lambda d, *a, **kw: d),
            ),
        ):
            creds_mgr.return_value.store = AsyncMock()
            creds_mgr.return_value.scoped.return_value = creds_mgr.return_value
            # The store lists the user's own credentials first, oldest first,
            # then the platform's.
            creds_mgr.return_value.store.get_all_creds.return_value = [
                *saved_creds,
                exa_credentials,
            ]
            return await prepare_block_for_execution(
                block_id=ExaSearchBlock().id,
                input_data={"query": "daily briefing"},
                user_id=_USER,
                session=session,
                session_id=session.session_id,
                dry_run=False,
            )

    return await asyncio.create_task(turn())


def _scheduled_session() -> ChatSession:
    session = make_session(_USER)
    session.metadata.origin = "automation"
    return session


@pytest.mark.asyncio
async def test_scheduled_turn_with_two_exa_keys_runs_on_the_first_saved() -> None:
    # Nobody is watching a scheduled turn, so a "which account?" card would
    # never be answered and the step would end as "not configured".
    result = await _prepare_exa_search(
        _scheduled_session(), [_exa_key("exa-old"), _exa_key("exa-new")]
    )

    assert isinstance(result, BlockPreparation), getattr(result, "message", result)
    assert result.matched_credentials["credentials"].id == "exa-old"


@pytest.mark.asyncio
async def test_scheduled_turn_into_a_users_chat_does_not_ask_either() -> None:
    # A pinned follow-up fires into the user's own (interactive) chat; the
    # turn is still unattended.
    result = await _prepare_exa_search(
        make_session(_USER),
        [_exa_key("exa-old"), _exa_key("exa-new")],
        scheduled=True,
    )

    assert isinstance(result, BlockPreparation), getattr(result, "message", result)
    assert result.matched_credentials["credentials"].id == "exa-old"


@pytest.mark.asyncio
async def test_interactive_turn_with_two_exa_keys_still_asks() -> None:
    result = await _prepare_exa_search(
        make_session(_USER), [_exa_key("exa-old"), _exa_key("exa-new")]
    )

    assert isinstance(result, SetupRequirementsResponse)


@pytest.mark.asyncio
async def test_scheduled_turn_without_any_exa_key_fails_naming_the_provider() -> None:
    # No platform key configured and none saved: nothing fits.
    missing = CredentialsMetaInput(
        id="credentials", provider=ProviderName("exa"), type="api_key"
    )
    with patch(
        "backend.copilot.tools.helpers.match_credentials_to_requirements",
        AsyncMock(return_value=({}, [missing])),
    ):
        result = await _prepare_exa_search(_scheduled_session(), [])

    assert isinstance(result, ErrorResponse)
    assert "exa" in result.message.lower()
    assert ExaSearchBlock().name in result.message


@pytest.mark.asyncio
async def test_scheduled_expert_turn_names_the_credential_to_grant() -> None:
    # The account has an Exa key, but the expert was never granted it, so
    # connecting another one would not help: the reply must say to grant it.
    missing = CredentialsMetaInput(
        id="credentials", provider=ProviderName("exa"), type="api_key"
    )
    session = make_session(_USER, expert_id="expert-a")
    session.metadata.origin = "automation"
    with (
        patch(
            "backend.copilot.tools.helpers.match_credentials_to_requirements",
            AsyncMock(return_value=({}, [missing])),
        ),
        patch(
            "backend.copilot.tools.expert_scope._ungranted_credentials",
            AsyncMock(return_value=[_exa_key("exa-old")]),
        ),
    ):
        result = await _prepare_exa_search(session, [])

    assert isinstance(result, ErrorResponse)
    assert "exa-old" in result.message
    assert "grant" in result.message.lower()


@pytest.mark.asyncio
async def test_scheduled_turn_uses_the_pinned_exa_key_not_the_oldest() -> None:
    # The user picked the newer key when the schedule was made.
    result = await _prepare_exa_search(
        _scheduled_session(),
        [_exa_key("exa-old"), _exa_key("exa-new")],
        pins={"exa": CredentialPin(id="exa-new", title="Work key")},
    )

    assert isinstance(result, BlockPreparation), getattr(result, "message", result)
    assert result.matched_credentials["credentials"].id == "exa-new"


@pytest.mark.asyncio
async def test_the_schedules_pin_wins_over_a_pick_in_the_chat_it_lands_in() -> None:
    # A follow-up firing into the user's own chat, where they later picked the
    # other key for something else: the schedule still runs on its own.
    result = await _prepare_exa_search(
        make_session(_USER),
        [_exa_key("exa-old"), _exa_key("exa-new")],
        scheduled=True,
        pins={"exa": CredentialPin(id="exa-new", title="Work key")},
        chat_picks={"exa": "exa-old"},
    )

    assert isinstance(result, BlockPreparation), getattr(result, "message", result)
    assert result.matched_credentials["credentials"].id == "exa-new"


@pytest.mark.asyncio
async def test_a_deleted_pinned_key_fails_naming_it_instead_of_switching() -> None:
    # The pinned key is gone. The other key and the platform's would both fit,
    # and running on either is the silent switch the pin exists to prevent.
    result = await _prepare_exa_search(
        _scheduled_session(),
        [_exa_key("exa-old")],
        pins={"exa": CredentialPin(id="exa-new", title="Work key")},
    )

    assert isinstance(result, ErrorResponse), result
    assert result.error == "pinned_credential_missing"
    assert "Work key" in result.message
    assert "exa-new" in result.message
    assert "exa-old" not in result.message


@pytest.mark.asyncio
async def test_a_pin_for_another_provider_leaves_exa_alone() -> None:
    result = await _prepare_exa_search(
        _scheduled_session(),
        [_exa_key("exa-old"), _exa_key("exa-new")],
        pins={"github": CredentialPin(id="gh-gone", title="Old GitHub")},
    )

    assert isinstance(result, BlockPreparation), getattr(result, "message", result)
    assert result.matched_credentials["credentials"].id == "exa-old"


@pytest.mark.asyncio
async def test_scheduled_expert_turn_does_not_offer_a_credential_of_the_wrong_type() -> (
    None
):
    # The Exa block takes an API key. An ungranted Exa OAuth credential would
    # be refused by the next run too, so it must not be the one to grant.
    missing = CredentialsMetaInput(
        id="credentials", provider=ProviderName("exa"), type="api_key"
    )
    session = make_session(_USER, expert_id="expert-a")
    session.metadata.origin = "automation"
    wrong_type = OAuth2Credentials(
        id="exa-oauth",
        provider="exa",
        title="exa-oauth",
        access_token=SecretStr("t"),
        scopes=[],
    )
    with (
        patch(
            "backend.copilot.tools.helpers.match_credentials_to_requirements",
            AsyncMock(return_value=({}, [missing])),
        ),
        patch(
            "backend.copilot.tools.expert_scope._ungranted_credentials",
            AsyncMock(return_value=[wrong_type]),
        ),
    ):
        result = await _prepare_exa_search(session, [])

    assert isinstance(result, ErrorResponse)
    assert "exa-oauth" not in result.message
    assert "connect exa" in result.message


@pytest.mark.parametrize(
    ("providers", "details"),
    [({"github"}, {"provider": "github"}), (set(), None), ({"github", "slack"}, None)],
    ids=["one", "none", "several"],
)
def test_a_failure_names_its_provider_only_when_there_is_one(providers, details):
    """A scheduled chat's failure streak keys on it, and its card's Reconnect
    opens it: with several to fix, neither could pick one."""
    assert _single_provider(providers) == details
