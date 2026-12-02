"""Unit tests for ReplicateModelBlock's billing path.

Verifies run_model correctly:
1. Passes the version of an ``owner/name:version`` ref to the prediction
   helper, and no version for an unpinned ref
2. Reads the finished prediction's metrics["predict_time"] and emits
   provider_cost/cost_usd
3. Returns extract_result(prediction.output) with the same shape as the old
   async_run path
4. Gracefully skips merge_stats when metrics is missing (protects against a
   silent wallet-free leak)
5. Bills nothing when the prediction fails or is canceled
"""

from unittest.mock import AsyncMock, patch

import pytest
from pydantic import SecretStr

from backend.blocks._base import BlockCostType
from backend.blocks.replicate._helper import (
    FinishedPrediction,
    ReplicatePredictionError,
)
from backend.blocks.replicate.replicate_block import (
    _REPLICATE_USD_PER_SEC,
    ReplicateModelBlock,
)
from backend.data.block_cost_config import BLOCK_COSTS
from backend.data.model import NodeExecutionStats


def test_registered_as_cost_usd_150():
    entries = BLOCK_COSTS[ReplicateModelBlock]
    assert len(entries) == 1
    assert entries[0].cost_type == BlockCostType.COST_USD
    assert entries[0].cost_amount == 150


def test_hardware_rate_constant_in_range():
    """Sanity-check we haven't shipped a rate off by an order of magnitude
    (e.g. $0.02 would 10x over-bill every run).

    Replicate's hardware tiers span CPU $0.000100 → 8×H100 $0.005600. The
    flat rate must cover at least up to A100-80GB ($0.001875) to avoid
    under-billing single-GPU community models, without going so high that
    cheap-hardware users are over-billed by an order of magnitude.
    """
    assert 0.001875 <= _REPLICATE_USD_PER_SEC <= 0.0025


_RUN_PREDICTION = "backend.blocks.replicate.replicate_block.run_prediction"


def _finished(output, predict_time=None) -> FinishedPrediction:
    return FinishedPrediction(
        id="pred-1",
        output=output,
        metrics={"predict_time": predict_time} if predict_time is not None else {},
    )


@pytest.mark.asyncio
async def test_run_model_passes_version_when_ref_has_colon():
    """`"owner/name:sha"` → run_prediction(..., version=sha)."""
    block = ReplicateModelBlock()
    run = AsyncMock(return_value=_finished("hello", predict_time=3.2))
    key = SecretStr("fake-key")

    with patch(_RUN_PREDICTION, new=run):
        await block.run_model("owner/model:abc123", {"prompt": "hi"}, key)

    run.assert_awaited_once_with(key, "owner/model", {"prompt": "hi"}, version="abc123")


@pytest.mark.asyncio
async def test_run_model_passes_no_version_when_ref_is_unpinned():
    """`"owner/name"` (no `:version`) → run_prediction(..., version=None)."""
    block = ReplicateModelBlock()
    run = AsyncMock(return_value=_finished("hello", predict_time=1.0))
    key = SecretStr("fake-key")

    with patch(_RUN_PREDICTION, new=run):
        await block.run_model("owner/flux-schnell", {"prompt": "cat"}, key)

    run.assert_awaited_once_with(
        key, "owner/flux-schnell", {"prompt": "cat"}, version=None
    )


@pytest.mark.asyncio
async def test_run_model_emits_provider_cost_from_predict_time():
    """Core contract: provider_cost = predict_time * _REPLICATE_USD_PER_SEC, cost_usd."""
    block = ReplicateModelBlock()

    captured: list[NodeExecutionStats] = []
    with (
        patch(
            _RUN_PREDICTION,
            new=AsyncMock(return_value=_finished("result-data", predict_time=5.0)),
        ),
        patch.object(block, "merge_stats", side_effect=captured.append),
    ):
        result = await block.run_model("owner/model", {}, SecretStr("fake-key"))

    assert len(captured) == 1
    stats = captured[0]
    assert stats.provider_cost == pytest.approx(5.0 * _REPLICATE_USD_PER_SEC)
    assert stats.provider_cost_type == "cost_usd"
    assert result == "result-data"


@pytest.mark.asyncio
async def test_run_model_returns_first_file_url_of_a_list_output():
    """A list of file URLs gives the first URL, as the SDK's FileOutputs did."""
    block = ReplicateModelBlock()
    urls = ["https://replicate.delivery/a.webp", "https://replicate.delivery/b.webp"]

    with patch(_RUN_PREDICTION, new=AsyncMock(return_value=_finished(urls))):
        result = await block.run_model("owner/model", {}, SecretStr("fake-key"))

    assert result == "https://replicate.delivery/a.webp"


@pytest.mark.asyncio
async def test_run_model_skips_merge_stats_when_metrics_missing():
    """Protect against the nightmare scenario: if a prediction completes
    without metrics, merge_stats must NOT fire. Otherwise we'd emit a zero
    provider_cost that the resolver treats as 0 credits — a silent
    wallet-free leak. The block's run() path relies on the flat 0 fallback
    via charge_reconciled_usage's pre-flight balance guard.
    """
    block = ReplicateModelBlock()

    captured: list[NodeExecutionStats] = []
    with (
        patch(_RUN_PREDICTION, new=AsyncMock(return_value=_finished("x"))),
        patch.object(block, "merge_stats", side_effect=captured.append),
    ):
        await block.run_model("owner/model", {}, SecretStr("fake-key"))

    # No merge_stats call → no provider_cost emission → COST_USD resolver
    # returns 0 → run is effectively free post-flight, but pre-flight
    # balance guard still blocks zero-balance wallets per PR #12894.
    assert captured == []


@pytest.mark.asyncio
async def test_run_model_skips_merge_when_predict_time_is_zero():
    """A 0-second predict_time would emit provider_cost=0, which is useless
    telemetry. Treat 0 same as missing (no emission)."""
    block = ReplicateModelBlock()

    captured: list[NodeExecutionStats] = []
    with (
        patch(
            _RUN_PREDICTION,
            new=AsyncMock(return_value=_finished("x", predict_time=0)),
        ),
        patch.object(block, "merge_stats", side_effect=captured.append),
    ):
        await block.run_model("owner/model", {}, SecretStr("fake-key"))

    assert captured == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, match",
    [
        (ReplicatePredictionError("failed", "CUDA OOM"), "CUDA OOM"),
        (ReplicatePredictionError("canceled", None), "canceled"),
    ],
)
async def test_run_model_raises_on_unfinished_prediction_and_does_not_bill(
    error, match
):
    """A failed or canceled prediction raises and is not billed."""
    block = ReplicateModelBlock()

    captured: list[NodeExecutionStats] = []
    with (
        patch(_RUN_PREDICTION, new=AsyncMock(side_effect=error)),
        patch.object(block, "merge_stats", side_effect=captured.append),
    ):
        with pytest.raises(RuntimeError, match=match):
            await block.run_model("owner/model", {}, SecretStr("fake-key"))

    assert captured == []
