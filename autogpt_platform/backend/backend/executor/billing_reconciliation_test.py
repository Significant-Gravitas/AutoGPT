"""Tests for charge_reconciled_usage post-flight dynamic-cost charging."""

import math
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from backend.blocks._base import BlockCost, BlockCostType
from backend.blocks.jina.search import SearchTheWebBlock
from backend.blocks.perplexity import PerplexityBlock
from backend.blocks.typesafe.choice import JevChoiceBlock
from backend.data.block_cost_config import BLOCK_COSTS
from backend.data.execution import ExecutionContext, ExecutionStatus, NodeExecutionEntry
from backend.data.expert_spend import SpendReceipt
from backend.data.model import NodeExecutionStats
from backend.executor import billing
from backend.executor import utils as executor_utils
from backend.executor.billing import (
    bills_stop_estimate,
    charge_node_usage,
    charge_reconciled_usage,
    charge_usage,
)
from backend.integrations.credentials_store import open_router_credentials
from backend.sdk.cost_integration import sync_all_provider_costs
from backend.util.exceptions import InsufficientBalanceError


@pytest.fixture(autouse=True)
def _credits_enabled(monkeypatch):
    """With credits off nothing is charged (``billing_disabled_test``); these
    test what each charge bills, and on which ledger, when they are on."""
    monkeypatch.setattr(billing.settings.config, "enable_credit", True)


@pytest.fixture(autouse=True)
def _stub_preflight_estimate(monkeypatch):
    """Force `get_preflight_estimate` to return 0 in this module's tests so
    they don't accidentally couple to a populated
    `block_preflight_estimates.json` once the admin export tool seeds it.
    """
    monkeypatch.setattr(executor_utils, "get_preflight_estimate", lambda _bid: 0)


@pytest.fixture
def tmp_block_costs_override():
    original = BLOCK_COSTS.get(SearchTheWebBlock)
    yield lambda costs: BLOCK_COSTS.__setitem__(SearchTheWebBlock, costs)
    if original is None:
        BLOCK_COSTS.pop(SearchTheWebBlock, None)
    else:
        BLOCK_COSTS[SearchTheWebBlock] = original


def _node_exec(block_id: str):
    return NodeExecutionEntry(
        user_id="test-user",
        graph_exec_id=str(uuid4()),
        graph_id=str(uuid4()),
        graph_version=1,
        node_exec_id=str(uuid4()),
        node_id=str(uuid4()),
        block_id=block_id,
        inputs={},
        execution_context=ExecutionContext(),
    )


def _refused() -> InsufficientBalanceError:
    return InsufficientBalanceError(
        user_id="test-user", message="Insufficient balance", balance=0, amount=1
    )


def _async_db_client(spend_credits_return: int = 0) -> MagicMock:
    """Build an AsyncMock-backed db client stand-in for the reconciliation path.

    ``spend_credits`` is awaited in the production code, so it must be an
    AsyncMock. ``get_credits`` is only read by the sync pre-flight path.
    """
    client = MagicMock()
    client.spend_credits = AsyncMock(return_value=spend_credits_return)
    client.spend_org_credits = AsyncMock(return_value=spend_credits_return)
    client.get_credits = MagicMock(return_value=0)
    client.get_personal_org_owner = AsyncMock(return_value=None)
    return client


def test_dynamic_cost_block_with_zero_balance_raises_ibe_preflight(
    tmp_block_costs_override,
):
    """A dynamic-cost block (SECOND/ITEMS/COST_USD) prices at 0 pre-flight, so
    charge_usage holds its usage first through the checked spend, which an
    empty wallet refuses."""
    from backend.executor.billing import DEFAULT_USAGE_HOLD, charge_usage
    from backend.util.exceptions import InsufficientBalanceError

    tmp_block_costs_override(
        [BlockCost(cost_amount=100, cost_type=BlockCostType.COST_USD)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)

    db_client = MagicMock()
    db_client.spend_credits.side_effect = _refused()

    with (
        patch("backend.executor.billing.get_db_client", return_value=db_client),
        patch("backend.executor.billing.get_block", return_value=SearchTheWebBlock()),
    ):
        with pytest.raises(InsufficientBalanceError):
            charge_usage(exec_entry, execution_count=0)

    assert db_client.spend_credits.call_args.kwargs["cost"] == DEFAULT_USAGE_HOLD


def test_dynamic_cost_guard_matches_with_schema_defaults():
    """The paid-entry check matches cost filters with schema defaults filled in."""
    exec_entry = _node_exec(PerplexityBlock().id)
    exec_entry.inputs = {
        "prompt": "hi",
        "credentials": {
            "id": open_router_credentials.id,
            "provider": open_router_credentials.provider,
            "type": open_router_credentials.type,
        },
    }

    db_client = MagicMock()
    db_client.spend_credits.side_effect = _refused()

    with (
        patch("backend.executor.billing.get_db_client", return_value=db_client),
        patch("backend.executor.billing.get_block", return_value=PerplexityBlock()),
        pytest.raises(InsufficientBalanceError),
    ):
        charge_usage(exec_entry, execution_count=0)


def test_dynamic_cost_block_with_positive_balance_starts(tmp_block_costs_override):
    """A balance that covers the hold starts the block; reconciliation settles
    the hold against the actual charge afterward."""
    from backend.executor.billing import DEFAULT_USAGE_HOLD, charge_usage

    tmp_block_costs_override(
        [BlockCost(cost_amount=100, cost_type=BlockCostType.COST_USD)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)

    db_client = MagicMock()
    db_client.spend_credits.return_value = 40

    with (
        patch("backend.executor.billing.get_db_client", return_value=db_client),
        patch("backend.executor.billing.get_block", return_value=SearchTheWebBlock()),
    ):
        total_cost, remaining, block_pre_flight = charge_usage(
            exec_entry, execution_count=0
        )

    assert (total_cost, remaining, block_pre_flight) == (
        DEFAULT_USAGE_HOLD,
        40,
        DEFAULT_USAGE_HOLD,
    )


def test_free_sdk_price_runs_with_an_empty_wallet():
    """Jev's SDK price is 0 (TypeSafe bills the user's own key), and block
    loading registers it, unfiltered, in the executor too. A free entry never
    debits, so it must not trip the dynamic-cost balance guard."""
    exec_entry = _node_exec(JevChoiceBlock().id)
    db_client = MagicMock()
    db_client.get_credits.return_value = 0  # empty wallet

    with (
        patch.dict(BLOCK_COSTS),
        patch("backend.executor.billing.get_db_client", return_value=db_client),
        patch("backend.executor.billing.get_block", return_value=JevChoiceBlock()),
    ):
        BLOCK_COSTS.pop(JevChoiceBlock, None)
        sync_all_provider_costs([JevChoiceBlock])
        total_cost, _, block_pre_flight = charge_usage(exec_entry, execution_count=0)

    assert (total_cost, block_pre_flight) == (0, 0)
    db_client.spend_credits.assert_not_called()


@pytest.mark.asyncio
async def test_run_cost_produces_zero_delta_noop(tmp_block_costs_override):
    tmp_block_costs_override([BlockCost(cost_amount=7, cost_type=BlockCostType.RUN)])
    exec_entry = _node_exec(SearchTheWebBlock().id)
    stats = NodeExecutionStats(walltime=25.0)

    db_client = _async_db_client()
    with patch(
        "backend.executor.billing.get_database_manager_async_client",
        return_value=db_client,
    ):
        delta, _ = await charge_reconciled_usage(exec_entry, stats)

    # RUN type: pre == post == 7, so reconciliation charges nothing.
    assert delta == 0
    db_client.spend_credits.assert_not_awaited()


@pytest.mark.asyncio
async def test_cost_usd_charges_post_flight_delta(tmp_block_costs_override):
    tmp_block_costs_override(
        [BlockCost(cost_amount=100, cost_type=BlockCostType.COST_USD)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    stats = NodeExecutionStats(provider_cost=0.05, provider_cost_type="cost_usd")

    db_client = _async_db_client(spend_credits_return=42)
    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch("backend.executor.billing.get_db_client", return_value=MagicMock()),
        patch("backend.executor.billing.handle_low_balance") as handle_lb,
    ):
        delta, remaining = await charge_reconciled_usage(exec_entry, stats)

    # Pre-flight COST_USD returns 0 (no stats). Post-flight: ceil(0.05 * 100) = 5.
    assert delta == 5
    assert remaining == 42
    db_client.spend_credits.assert_awaited_once()
    call_kwargs = db_client.spend_credits.await_args.kwargs
    assert call_kwargs["cost"] == 5
    # Positive delta should also fire the low-balance notification so users
    # get alerted when reconciliation crosses the threshold.
    handle_lb.assert_called_once()
    lb_args = handle_lb.call_args.args
    assert lb_args[1] == exec_entry.user_id
    assert lb_args[2] == 42
    assert lb_args[3] == 5


@pytest.mark.asyncio
async def test_personal_org_member_notifies_billing_owner(tmp_block_costs_override):
    tmp_block_costs_override(
        [BlockCost(cost_amount=100, cost_type=BlockCostType.COST_USD)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id).model_copy(
        update={"execution_context": ExecutionContext(organization_id="org-personal")}
    )
    db_client = _async_db_client(spend_credits_return=42)
    db_client.get_personal_org_owner.return_value = "owner-user"

    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch("backend.executor.billing.get_db_client", return_value=MagicMock()),
        patch("backend.executor.billing.handle_low_balance") as handle_lb,
    ):
        await charge_reconciled_usage(
            exec_entry,
            NodeExecutionStats(provider_cost=0.05, provider_cost_type="cost_usd"),
        )

    handle_lb.assert_called_once()
    assert handle_lb.call_args.args[1] == "owner-user"


@pytest.mark.asyncio
async def test_positive_delta_survives_a_failing_low_balance_alert(
    tmp_block_costs_override,
):
    """The delta has landed by the time the low-balance alert runs. If the
    alert raises, the delta must still come back and reach the expert's meter:
    the manager adds the returned delta to the run's cost, and (0, 0) would
    drop money the wallet already paid."""
    tmp_block_costs_override(
        [BlockCost(cost_amount=100, cost_type=BlockCostType.COST_USD)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    exec_entry.execution_context.expert_id = "expert-1"
    stats = NodeExecutionStats(provider_cost=0.05, provider_cost_type="cost_usd")

    db_client = _async_db_client(spend_credits_return=42)
    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch("backend.executor.billing.get_db_client", return_value=MagicMock()),
        patch(
            "backend.executor.billing.handle_low_balance",
            side_effect=RuntimeError("alert store unavailable"),
        ),
        patch(
            "backend.executor.billing.add_weekly_spend", new_callable=AsyncMock
        ) as add_spend,
    ):
        delta, remaining = await charge_reconciled_usage(exec_entry, stats)

    assert (delta, remaining) == (5, 42)
    add_spend.assert_awaited_once_with("expert-1", 5, refund_of=None)


@pytest.mark.asyncio
async def test_positive_delta_survives_a_failing_personal_org_lookup(
    tmp_block_costs_override,
):
    """In an org run, the personal-org lookup only decides whether the user's
    low-balance alert fires. It runs after the delta has landed, so a failed
    lookup skips the alert and must not drop the delta from the run's cost or
    the expert's meter."""
    tmp_block_costs_override(
        [BlockCost(cost_amount=100, cost_type=BlockCostType.COST_USD)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    exec_entry.execution_context.organization_id = "org-1"
    exec_entry.execution_context.expert_id = "expert-1"
    stats = NodeExecutionStats(provider_cost=0.05, provider_cost_type="cost_usd")

    db_client = MagicMock()
    db_client.spend_org_credits = AsyncMock(return_value=42)
    db_client.get_personal_org_owner = AsyncMock(
        side_effect=RuntimeError("database unavailable")
    )
    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch("backend.executor.billing.handle_low_balance") as handle_lb,
        patch(
            "backend.executor.billing.add_weekly_spend", new_callable=AsyncMock
        ) as add_spend,
    ):
        delta, remaining = await charge_reconciled_usage(exec_entry, stats)

    assert (delta, remaining) == (5, 42)
    handle_lb.assert_not_called()
    add_spend.assert_awaited_once_with("expert-1", 5, refund_of=None)


def test_a_run_queued_on_the_wallet_takes_its_pre_flight_charge_from_it(
    tmp_block_costs_override,
):
    """The charge goes to the wallet the run was queued on."""
    tmp_block_costs_override([BlockCost(cost_amount=7, cost_type=BlockCostType.RUN)])
    exec_entry = _node_exec(SearchTheWebBlock().id)
    exec_entry.execution_context.organization_id = "org-1"
    exec_entry.execution_context.bills_own_wallet = True

    db_client = MagicMock()
    with (
        patch("backend.executor.billing.get_db_client", return_value=db_client),
        patch("backend.executor.billing.get_block", return_value=SearchTheWebBlock()),
    ):
        charge_usage(exec_entry, execution_count=0)

    db_client.spend_org_credits.assert_not_called()
    assert db_client.spend_credits.call_args.kwargs["user_id"] == exec_entry.user_id
    assert db_client.spend_credits.call_args.kwargs["cost"] == 7


@pytest.mark.asyncio
async def test_a_run_queued_on_the_wallet_settles_its_post_flight_charge_on_it(
    tmp_block_costs_override,
):
    tmp_block_costs_override(
        [BlockCost(cost_amount=100, cost_type=BlockCostType.COST_USD)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    exec_entry.execution_context.organization_id = "org-1"
    exec_entry.execution_context.bills_own_wallet = True
    stats = NodeExecutionStats(provider_cost=0.05, provider_cost_type="cost_usd")

    db_client = _async_db_client(spend_credits_return=42)
    db_client.spend_org_credits = AsyncMock()
    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch("backend.executor.billing.get_db_client", return_value=MagicMock()),
        patch("backend.executor.billing.handle_low_balance") as handle_lb,
    ):
        delta, remaining = await charge_reconciled_usage(exec_entry, stats)

    assert (delta, remaining) == (5, 42)
    db_client.spend_org_credits.assert_not_awaited()
    assert db_client.spend_credits.await_args.kwargs["user_id"] == exec_entry.user_id
    # The wallet paid, so the wallet's low-balance alert applies.
    handle_lb.assert_called_once()


@pytest.mark.asyncio
async def test_positive_delta_passes_fail_insufficient_credits_false(
    tmp_block_costs_override,
):
    """Reconciliation must call spend_credits with
    fail_insufficient_credits=False on a positive delta — the wallet is
    allowed to go negative so the platform records debt instead of leaking
    the cost."""
    tmp_block_costs_override(
        [BlockCost(cost_amount=100, cost_type=BlockCostType.COST_USD)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    stats = NodeExecutionStats(provider_cost=0.05, provider_cost_type="cost_usd")

    # Wallet went negative: the user had 1 credit, the delta is 5, the new
    # balance is -4. spend_credits returns the post-spend balance.
    db_client = _async_db_client(spend_credits_return=-4)
    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch("backend.executor.billing.get_db_client", return_value=MagicMock()),
        patch("backend.executor.billing.handle_low_balance"),
    ):
        delta, remaining = await charge_reconciled_usage(exec_entry, stats)

    assert delta == 5
    assert remaining == -4
    db_client.spend_credits.assert_awaited_once()
    call_kwargs = db_client.spend_credits.await_args.kwargs
    assert call_kwargs["cost"] == 5
    assert call_kwargs["fail_insufficient_credits"] is False


@pytest.mark.asyncio
async def test_missing_block_returns_zero():
    exec_entry = _node_exec("deadbeef-0000-0000-0000-000000000000")
    stats = NodeExecutionStats(walltime=10)
    with patch("backend.executor.billing.get_block", return_value=None):
        delta, _ = await charge_reconciled_usage(exec_entry, stats)
    assert delta == 0


@pytest.mark.asyncio
async def test_items_cost_scales_linearly_with_result_count(tmp_block_costs_override):
    """ITEMS with cost_divisor=2 bills 1 credit per 2 returned items.

    Apollo SearchOrganizationsBlock uses this exact config. Verifies the
    divisor path in the resolver + post-flight charge.
    """
    tmp_block_costs_override(
        [
            BlockCost(
                cost_amount=1,
                cost_type=BlockCostType.ITEMS,
                cost_divisor=2,
            )
        ]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    # Simulate 20 returned organizations.
    stats = NodeExecutionStats(provider_cost=20, provider_cost_type="items")

    db_client = _async_db_client(spend_credits_return=500)
    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch("backend.executor.billing.get_db_client", return_value=MagicMock()),
        patch("backend.executor.billing.handle_low_balance"),
    ):
        delta, _ = await charge_reconciled_usage(exec_entry, stats)

    # 20 items / cost_divisor=2 * cost_amount=1 = 10 credits.
    assert delta == 10
    call_kwargs = db_client.spend_credits.await_args.kwargs
    assert call_kwargs["cost"] == 10
    meta_input = call_kwargs["metadata"].input
    assert meta_input.get("reconciled_delta") == 10


@pytest.mark.asyncio
async def test_items_cost_bills_zero_when_no_items_returned(tmp_block_costs_override):
    """An ITEMS block that returns 0 results should bill 0, not the floor."""
    tmp_block_costs_override(
        [BlockCost(cost_amount=1, cost_type=BlockCostType.ITEMS, cost_divisor=2)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    stats = NodeExecutionStats(provider_cost=0, provider_cost_type="items")

    db_client = _async_db_client()
    with patch(
        "backend.executor.billing.get_database_manager_async_client",
        return_value=db_client,
    ):
        delta, _ = await charge_reconciled_usage(exec_entry, stats)

    assert delta == 0
    db_client.spend_credits.assert_not_awaited()


@pytest.mark.asyncio
async def test_cost_usd_with_larger_spend_bills_full_delta(tmp_block_costs_override):
    """A larger spend at a 100 credits/USD rate: $0.20 is 20 credits.

    Verifies ceil-semantics on fractional USD amounts and that the full
    post-flight charge lands (no refund / no clamping).
    """
    tmp_block_costs_override(
        [BlockCost(cost_amount=100, cost_type=BlockCostType.COST_USD)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    # $0.207 spend: ceil(0.207 * 100) = 21
    stats = NodeExecutionStats(provider_cost=0.207, provider_cost_type="cost_usd")

    db_client = _async_db_client(spend_credits_return=100)
    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch("backend.executor.billing.get_db_client", return_value=MagicMock()),
        patch("backend.executor.billing.handle_low_balance"),
    ):
        delta, _ = await charge_reconciled_usage(exec_entry, stats)

    assert delta == 21


@pytest.mark.asyncio
async def test_tokens_cost_refunds_when_actual_below_estimate(tmp_block_costs_override):
    """TOKENS pre-flight uses MODEL_COST floor; if real token usage is cheaper,
    the user is refunded the overcharge via a negative-delta spend_credits."""
    from backend.blocks.llm import LLMModel

    tmp_block_costs_override(
        [
            BlockCost(
                cost_amount=1,
                cost_type=BlockCostType.TOKENS,
                cost_filter={"model": LLMModel.GPT5},
            )
        ]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    exec_entry = exec_entry.model_copy(update={"inputs": {"model": LLMModel.GPT5}})
    # Minimal real usage → post-flight < pre-flight MODEL_COST floor.
    stats = NodeExecutionStats(
        input_token_count=1,
        output_token_count=1,
    )

    db_client = _async_db_client(spend_credits_return=999)
    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch("backend.executor.billing.handle_low_balance") as handle_lb,
    ):
        delta, remaining = await charge_reconciled_usage(exec_entry, stats)

    assert delta < 0
    assert remaining == 999
    db_client.spend_credits.assert_awaited_once()
    call_kwargs = db_client.spend_credits.await_args.kwargs
    assert call_kwargs["cost"] == delta  # negative cost ⇒ credit back
    # Refunds can't push the user below the low-balance threshold, so
    # handle_low_balance must not fire here.
    handle_lb.assert_not_called()


@pytest.mark.asyncio
async def test_pre_flight_charge_override_pins_reconciliation_baseline(
    tmp_block_costs_override,
):
    """Reconciliation must use the caller-supplied ``pre_flight_charge``
    instead of recomputing from ``block_usage_cost`` — protects against a
    hot-swap of ``block_preflight_estimates.json`` between charge and
    reconcile that would otherwise shift the delta baseline.

    Setup mimics the race: the executor charged 3 credits up front (captured
    on ``NodeExecutionEntry.pre_flight_charge``); a (counterfactual) JSON
    edit during execution would now make ``block_usage_cost`` return 100 for
    the same inputs. Without the override, delta would be ``post - 100``;
    with the override, delta = ``post - 3``.
    """
    tmp_block_costs_override(
        [BlockCost(cost_amount=100, cost_type=BlockCostType.COST_USD)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    exec_entry.pre_flight_charge = 3  # actual amount billed
    # post-flight: $0.05 * 100 = 5 credits
    stats = NodeExecutionStats(provider_cost=0.05, provider_cost_type="cost_usd")

    db_client = _async_db_client(spend_credits_return=42)
    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch("backend.executor.billing.get_db_client", return_value=MagicMock()),
        patch("backend.executor.billing.handle_low_balance"),
        # If the override is honored, this MUST NOT be called for the
        # pre-flight branch (stats=None). It is still called once for the
        # post-flight branch (stats=...). Use a spy that delegates to the
        # real implementation.
        patch(
            "backend.data.block_preflight_estimates.get_preflight_estimate"
        ) as get_preflight,
    ):
        get_preflight.return_value = 100  # would-be hot-swapped value
        delta, _ = await charge_reconciled_usage(
            exec_entry,
            stats,
            pre_flight_charge=exec_entry.pre_flight_charge,
        )

    # Delta must be (post 5) - (pinned pre 3) = 2, NOT (post 5) - (drifted 100) = -95
    assert delta == 2
    # The pinned baseline must short-circuit the JSON re-read for pre-flight.
    # `get_preflight_estimate` is also reachable from the post-flight path
    # (where stats are populated, dynamic types skip it), so 0 calls is the
    # right assertion: with stats provided, post-flight goes through the
    # COST_USD post-flight branch which doesn't touch get_preflight_estimate.
    assert get_preflight.call_count == 0


@pytest.mark.asyncio
async def test_an_experts_refund_goes_back_to_the_counters_its_charge_took(
    tmp_block_costs_override,
):
    """The pre-flight charge keeps the receipt of the expert's spend counters
    that took it, and a refund at reconciliation hands that receipt to the
    meter, which takes the refund off those counters only
    (``expert_spend.add_weekly_spend``)."""
    tmp_block_costs_override([BlockCost(cost_amount=7, cost_type=BlockCostType.RUN)])
    exec_entry = _node_exec(SearchTheWebBlock().id)
    exec_entry.execution_context.expert_id = "expert-1"
    receipt = SpendReceipt(counted={"expert-spend:expert-1:2026-W37": 0})
    with (
        patch("backend.executor.billing.get_db_client", return_value=MagicMock()),
        patch(
            "backend.executor.billing.add_weekly_spend_sync", return_value=receipt
        ) as metered,
    ):
        charge_usage(exec_entry, execution_count=0)

    metered.assert_called_once_with("expert-1", 7)
    assert exec_entry.pre_flight_spend is receipt

    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=_async_db_client(),
        ),
        patch(
            "backend.executor.billing.add_weekly_spend", new_callable=AsyncMock
        ) as add_spend,
    ):
        # 12 was held up front and the run cost its 7.
        delta, _ = await charge_reconciled_usage(
            exec_entry, NodeExecutionStats(), pre_flight_charge=12
        )

    assert delta == -5
    add_spend.assert_awaited_once_with("expert-1", -5, refund_of=receipt)


@pytest.mark.asyncio
async def test_charge_node_usage_pins_the_amount_actually_charged(
    tmp_block_costs_override,
):
    """Nested tool calls are charged through ``charge_node_usage``; like the
    main queue, it must record the block cost it spent on the entry so that
    reconciliation settles against that amount."""
    from backend.executor.billing import charge_node_usage

    tmp_block_costs_override([BlockCost(cost_amount=7, cost_type=BlockCostType.RUN)])
    exec_entry = _node_exec(SearchTheWebBlock().id)
    assert exec_entry.pre_flight_charge is None

    db_client = MagicMock()
    db_client.spend_credits.return_value = 93
    with (
        patch("backend.executor.billing.get_db_client", return_value=db_client),
        patch("backend.executor.billing.handle_low_balance"),
    ):
        cost, remaining = await charge_node_usage(exec_entry)

    assert (cost, remaining) == (7, 93)
    assert exec_entry.pre_flight_charge == 7
    assert db_client.spend_credits.call_args.kwargs["cost"] == 7


@pytest.mark.asyncio
async def test_charge_node_usage_still_returns_the_charge_when_the_alert_fails(
    tmp_block_costs_override,
):
    """The low-balance alert runs after the spend has landed. If it raises, the
    charge must still come back: the orchestrator adds the returned amount to
    the run's cost, and reconciliation settles against the pinned baseline
    either way."""
    tmp_block_costs_override([BlockCost(cost_amount=7, cost_type=BlockCostType.RUN)])
    exec_entry = _node_exec(SearchTheWebBlock().id)

    db_client = MagicMock()
    db_client.spend_credits.return_value = 3
    with (
        patch("backend.executor.billing.get_db_client", return_value=db_client),
        patch(
            "backend.executor.billing.handle_low_balance",
            side_effect=RuntimeError("alert store unavailable"),
        ),
    ):
        cost, remaining = await charge_node_usage(exec_entry)

    assert (cost, remaining) == (7, 3)
    assert exec_entry.pre_flight_charge == 7


@pytest.mark.asyncio
async def test_charge_node_usage_leaves_the_baseline_alone_when_refused(
    tmp_block_costs_override,
):
    """A refused charge collects nothing, so the baseline the caller set
    beforehand (0 for a nested tool call) must survive."""
    from backend.executor.billing import charge_node_usage
    from backend.util.exceptions import InsufficientBalanceError

    tmp_block_costs_override(
        [BlockCost(cost_amount=100, cost_type=BlockCostType.COST_USD)]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    exec_entry.pre_flight_charge = 0

    db_client = MagicMock()
    db_client.spend_credits.side_effect = _refused()
    with (
        patch("backend.executor.billing.get_db_client", return_value=db_client),
        patch("backend.executor.billing.handle_low_balance"),
        pytest.raises(InsufficientBalanceError),
    ):
        await charge_node_usage(exec_entry)

    assert exec_entry.pre_flight_charge == 0


TOKENS_MODEL = "claude-haiku-4-5-20251001"
# OpenRouter models bill the provider's reported cost (COST_USD).
COST_USD_MODEL = "moonshotai/kimi-k3"
COST_USD_MODEL_WITH_RATE_REMOVED = "z-ai/glm-5"
ESTIMATED_INPUT = 1_000_000


def _llm_priced_node(tmp_block_costs_override, cost_type, model):
    from backend.blocks.llm import LLMModel

    tmp_block_costs_override(
        [
            BlockCost(
                cost_amount=1 if cost_type == BlockCostType.TOKENS else 150,
                cost_type=cost_type,
                cost_filter={"model": LLMModel(model)},
            )
        ]
    )
    exec_entry = _node_exec(SearchTheWebBlock().id)
    return exec_entry.model_copy(update={"inputs": {"model": LLMModel(model)}})


def _input_rate(model) -> float:
    from backend.blocks.llm import LLMModel
    from backend.data.block_cost_config import TOKEN_COST

    return TOKEN_COST[LLMModel(model)].input


async def _reconcile(exec_entry, stats, pre_flight_charge, bill_stop_estimate):
    db_client = _async_db_client(spend_credits_return=0)
    with (
        patch(
            "backend.executor.billing.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch("backend.executor.billing.get_db_client", return_value=MagicMock()),
        patch("backend.executor.billing.handle_low_balance"),
    ):
        delta, _ = await charge_reconciled_usage(
            exec_entry,
            stats,
            pre_flight_charge=pre_flight_charge,
            bill_stop_estimate=bill_stop_estimate,
        )
    return delta


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cost_type", "model"),
    [
        (BlockCostType.TOKENS, TOKENS_MODEL),
        (BlockCostType.COST_USD, COST_USD_MODEL),
    ],
    ids=["tokens", "cost-usd"],
)
async def test_a_stopped_llm_call_is_billed_its_estimated_input(
    tmp_block_costs_override, cost_type, model
):
    """A stop request that cut off an LLM request settles on its estimated
    input tokens at the model's input rate: the delta is their cost less the
    pre-flight charge."""
    exec_entry = _llm_priced_node(tmp_block_costs_override, cost_type, model)
    estimate_cost = math.ceil(_input_rate(model) * ESTIMATED_INPUT / 1_000_000)
    stats = NodeExecutionStats(abandoned_input_token_count=ESTIMATED_INPUT)

    delta = await _reconcile(exec_entry, stats, 50, bill_stop_estimate=True)

    assert estimate_cost > 50
    assert delta == estimate_cost - 50


@pytest.mark.asyncio
async def test_a_stopped_call_on_a_model_with_no_input_rate_keeps_its_pre_flight_charge(
    tmp_block_costs_override, monkeypatch
):
    from backend.blocks.llm import LLMModel
    from backend.data.block_cost_config import TOKEN_COST

    # Which catalog models carry a rate changes as rates are authored, so
    # take this one's away rather than depend on the catalog.
    monkeypatch.delitem(
        TOKEN_COST, LLMModel(COST_USD_MODEL_WITH_RATE_REMOVED), raising=False
    )
    exec_entry = _llm_priced_node(
        tmp_block_costs_override,
        BlockCostType.COST_USD,
        COST_USD_MODEL_WITH_RATE_REMOVED,
    )
    stats = NodeExecutionStats(abandoned_input_token_count=ESTIMATED_INPUT)

    delta = await _reconcile(exec_entry, stats, 30, bill_stop_estimate=True)

    assert delta == 0


@pytest.mark.asyncio
async def test_the_stop_estimate_is_billed_only_on_a_priced_entry(
    tmp_block_costs_override,
):
    """A node no cost entry matches, e.g. one run on the user's own key, is
    billed nothing for the estimate either."""
    exec_entry = _llm_priced_node(
        tmp_block_costs_override, BlockCostType.TOKENS, TOKENS_MODEL
    )
    exec_entry = exec_entry.model_copy(update={"inputs": {"model": COST_USD_MODEL}})
    stats = NodeExecutionStats(abandoned_input_token_count=ESTIMATED_INPUT)

    delta = await _reconcile(exec_entry, stats, 0, bill_stop_estimate=True)

    assert delta == 0


@pytest.mark.parametrize(
    ("status", "stopped", "billed"),
    [
        (ExecutionStatus.TERMINATED, True, True),
        # The block's own wall-clock cap cancelled the request: a timeout.
        (ExecutionStatus.FAILED, False, False),
        (ExecutionStatus.TERMINATED, False, False),
        (ExecutionStatus.COMPLETED, True, False),
    ],
    ids=["stop-request", "timed-out", "run-ended-otherwise", "finished-first"],
)
def test_the_stop_estimate_is_billed_on_a_stop_request(status, stopped, billed):
    assert bills_stop_estimate(status, stopped) is billed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cost_type", "model"),
    [
        (BlockCostType.TOKENS, TOKENS_MODEL),
        (BlockCostType.COST_USD, COST_USD_MODEL),
    ],
    ids=["tokens", "cost-usd"],
)
async def test_without_a_stop_request_a_cut_off_call_settles_on_reported_usage(
    tmp_block_costs_override, cost_type, model
):
    exec_entry = _llm_priced_node(tmp_block_costs_override, cost_type, model)
    stats = NodeExecutionStats(abandoned_input_token_count=ESTIMATED_INPUT)

    delta = await _reconcile(exec_entry, stats, 100, bill_stop_estimate=False)

    assert delta == -100


@pytest.mark.asyncio
async def test_a_failed_call_is_billed_the_usage_it_reported(
    tmp_block_costs_override,
):
    """A call whose reply was unusable still reported its usage, and the node
    pays for it."""
    exec_entry = _llm_priced_node(
        tmp_block_costs_override, BlockCostType.TOKENS, TOKENS_MODEL
    )
    stats = NodeExecutionStats(input_token_count=ESTIMATED_INPUT)

    delta = await _reconcile(exec_entry, stats, 10, bill_stop_estimate=False)

    assert delta == math.ceil(_input_rate(TOKENS_MODEL) * ESTIMATED_INPUT / 1e6) - 10


@pytest.mark.asyncio
async def test_the_stop_estimate_adds_to_the_reported_usage(
    tmp_block_costs_override,
):
    exec_entry = _llm_priced_node(
        tmp_block_costs_override, BlockCostType.COST_USD, COST_USD_MODEL
    )
    stats = NodeExecutionStats(
        provider_cost=2.0,
        provider_cost_type="cost_usd",
        abandoned_input_token_count=ESTIMATED_INPUT,
    )
    estimate_cost = math.ceil(_input_rate(COST_USD_MODEL) * ESTIMATED_INPUT / 1e6)

    delta = await _reconcile(exec_entry, stats, 0, bill_stop_estimate=True)

    assert delta == 300 + estimate_cost
    # The node's own stats keep the estimate apart from the reported usage.
    assert stats.provider_cost == 2.0
