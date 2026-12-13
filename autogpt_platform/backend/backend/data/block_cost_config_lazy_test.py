"""Regression tests verifying lazy decoupling of block_cost_config, scheduler_models, and metrics."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import patch

from backend.blocks._base import Block, BlockCost, BlockCostType
from backend.data.block_cost_config import (
    _BLOCK_COST_BUILDERS,
    BLOCK_COSTS,
    _LazyBlockCosts,
    _validate_codex_costs,
)


def _run_fresh(code: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess check failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_importing_block_cost_config_does_not_load_heavy_block_sdks() -> None:
    _run_fresh(
        """
import sys
from backend.data.block_cost_config import BLOCK_COSTS, LLM_COST, MODEL_COST, TOKEN_COST

assert len(MODEL_COST) > 0
assert len(TOKEN_COST) > 0
assert len(LLM_COST) > 0

class _DummyFreeBlock:
    pass

assert _DummyFreeBlock not in BLOCK_COSTS
assert BLOCK_COSTS.get(_DummyFreeBlock) is None

forbidden = (
    "backend.blocks.llm",
    "backend.blocks.codex",
    "backend.blocks.pinecone",
    "backend.blocks.code_executor",
    "backend.blocks.video.narration",
    "backend.blocks.youtube",
    "backend.blocks.mem0",
    "backend.blocks.fal.ai_video_generator",
    "replicate",
    "pinecone",
    "e2b",
    "elevenlabs",
    "yt_dlp",
    "mem0",
    "fal_client",
    "openai",
    "anthropic",
)
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Eagerly imported heavy modules: {loaded}"
"""
    )


def test_importing_scheduler_models_and_gate_references_does_not_load_scheduler_or_graphiti() -> (
    None
):
    _run_fresh(
        """
import sys
from backend.executor.scheduler_models import (
    CopilotTurnJobArgs,
    CopilotTurnJobInfo,
    GraphExecutionJobArgs,
    GraphExecutionJobInfo,
)
import backend.copilot.gate.references
import backend.api.features.schedule_visibility

assert GraphExecutionJobInfo is not None
assert CopilotTurnJobInfo is not None
assert GraphExecutionJobArgs is not None
assert CopilotTurnJobArgs is not None

forbidden = (
    "backend.executor.scheduler",
    "graphiti_core",
    "pyarrow",
    "pandas",
)
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Eagerly imported heavy modules: {loaded}"
"""
    )


def test_importing_metrics_does_not_load_openai_or_anthropic() -> None:
    _run_fresh(
        """
import sys
from backend.util import metrics

assert metrics._is_spent_chatgpt_quota(ValueError("not openai")) is False
assert "openai" not in sys.modules
assert "anthropic" not in sys.modules
"""
    )


def test_importing_dream_pass_models_does_not_load_graphiti_or_pyarrow() -> None:
    _run_fresh(
        """
import sys
import backend.data.dream_pass_models

forbidden = ("graphiti_core", "pyarrow", "pandas", "neo4j")
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Eagerly imported heavy modules: {loaded}"
"""
    )


def test_lazy_block_costs_single_lookup_patch_dict_and_codex_validation() -> None:
    class _CustomBlock(Block):
        def __init__(self) -> None:
            pass

        def run(self, input_data, **kwargs):  # type: ignore[override]
            yield from ()

    cost_entry = [BlockCost(cost_amount=7, cost_type=BlockCostType.RUN)]
    with patch.dict(BLOCK_COSTS):
        BLOCK_COSTS[_CustomBlock] = cost_entry
        assert _CustomBlock in BLOCK_COSTS
        assert BLOCK_COSTS[_CustomBlock] == cost_entry
        popped = BLOCK_COSTS.pop(_CustomBlock)
        assert popped == cost_entry
        assert _CustomBlock not in BLOCK_COSTS

    assert _CustomBlock not in BLOCK_COSTS
    _validate_codex_costs()


def test_lazy_block_costs_all_builders_resolve_to_real_block_classes() -> None:
    # Verifies every (module, qualname) entry in _BLOCK_COST_BUILDERS resolves
    # cleanly to a Block subclass and produces a non-empty list of BlockCost.
    mapping = _LazyBlockCosts(_BLOCK_COST_BUILDERS)
    assert len(mapping) == len(_BLOCK_COST_BUILDERS)
    for cls, costs in mapping.items():
        assert issubclass(cls, Block), f"{cls!r} is not a Block subclass"
        assert isinstance(costs, list) and len(costs) > 0
