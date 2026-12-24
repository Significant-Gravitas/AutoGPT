"""Regression tests verifying lazy decoupling of block_cost_config, scheduler_models, and metrics."""

from __future__ import annotations

import importlib
import subprocess
import sys
from unittest.mock import patch

from backend.blocks._base import Block, BlockCost, BlockCostType
from backend.blocks.basic import FileStoreBlock
from backend.blocks.jina.embeddings import JinaEmbeddingBlock
from backend.data.block_cost_config import (
    _BLOCK_COST_BUILDERS,
    BLOCK_COSTS,
    _LazyBlockCosts,
    _validate_codex_costs,
)


def _run_fresh(code: str, *, timeout: int = 120) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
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
assert BLOCK_COSTS.get(_DummyFreeBlock, "fallback") == "fallback"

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
    assert FileStoreBlock not in BLOCK_COSTS
    original_jina_cost = list(BLOCK_COSTS[JinaEmbeddingBlock])
    custom_cost = [BlockCost(cost_amount=7, cost_type=BlockCostType.RUN)]
    override_cost = [BlockCost(cost_amount=999, cost_type=BlockCostType.RUN)]

    # Leave the added key in BLOCK_COSTS until patch.dict exits so restoration
    # (clear() + update()) is genuinely exercised, and verify an overwritten
    # existing price returns to its original value on exit.
    with patch.dict(BLOCK_COSTS):
        BLOCK_COSTS[FileStoreBlock] = custom_cost
        BLOCK_COSTS[JinaEmbeddingBlock] = override_cost
        assert FileStoreBlock in BLOCK_COSTS
        assert BLOCK_COSTS[FileStoreBlock] == custom_cost
        assert BLOCK_COSTS[JinaEmbeddingBlock] == override_cost

    assert FileStoreBlock not in BLOCK_COSTS
    assert BLOCK_COSTS[JinaEmbeddingBlock] == original_jina_cost

    # Exercise pop() separately inside its own patch.dict context.
    with patch.dict(BLOCK_COSTS):
        BLOCK_COSTS[FileStoreBlock] = custom_cost
        popped = BLOCK_COSTS.pop(FileStoreBlock)
        assert popped == custom_cost
        assert FileStoreBlock not in BLOCK_COSTS

    _validate_codex_costs()


def test_lazy_block_costs_all_builders_resolve_to_real_block_classes() -> None:
    # Verifies every (module, qualname) entry in _BLOCK_COST_BUILDERS resolves
    # to the defining Block subclass (matching cls.__module__ / cls.__qualname__
    # the way live billing looks up keys) and produces a non-empty list of costs.
    for mod_name, qualname in _BLOCK_COST_BUILDERS:
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, qualname)
        assert (cls.__module__, cls.__qualname__) == (mod_name, qualname), (
            f"Builder key {(mod_name, qualname)!r} does not match defining class "
            f"{(cls.__module__, cls.__qualname__)!r}"
        )

    mapping = _LazyBlockCosts(_BLOCK_COST_BUILDERS)
    assert len(mapping) == len(_BLOCK_COST_BUILDERS)
    for cls, costs in mapping.items():
        assert issubclass(cls, Block), f"{cls!r} is not a Block subclass"
        assert isinstance(costs, list) and len(costs) > 0
