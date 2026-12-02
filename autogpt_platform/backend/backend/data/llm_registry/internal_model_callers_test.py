"""Code that names a model itself, outside the ``LLMModel`` pickers, runs on a
current catalog model.

The catalog phases a model out with ``is_enabled=False``, a ``shutdown_at``
date and a fallback, and blocks typed ``LLMModel`` run that fallback from the
date. Nothing does that for a model named here: a block's own model list or
default, or a model an internal service calls. Each one fails on the day its
provider shuts the model down, so each must name an enabled model with no
shutdown date.
"""

import pytest

import scripts.backfill_store_sub_headings as store_sub_headings_backfill
from backend.blocks.codex import RETIRED_CODEX_MODELS, CodeGenerationBlock, CodexModel
from backend.blocks.stagehand.blocks import _RETIRED_MODELS as RETIRED_STAGEHAND_MODELS
from backend.blocks.stagehand.blocks import (
    StagehandObserveBlock,
    StagehandRecommendedLLMModel,
)
from backend.copilot.graphiti.config import GraphitiConfig
from backend.copilot.graphiti.models import DEFAULT_LLM_MODEL as GRAPHITI_MODEL
from backend.data import tally
from backend.data.llm_registry.catalog import get_catalog
from backend.data.llm_registry.llm_models import llm_model_named


def _block_default(block: type, field: str) -> str:
    return block().input_schema.model_fields[field].default.value


MODELS_NAMED_IN_CODE: dict[str, str] = {
    **{
        f"Stagehand option {model.name}": model.value
        for model in StagehandRecommendedLLMModel
    },
    **{
        f"Stagehand replacement for {retired}": model.value
        for retired, model in RETIRED_STAGEHAND_MODELS.items()
    },
    "Stagehand default": _block_default(StagehandObserveBlock, "model"),
    **{f"Codex option {model.name}": model.value for model in CodexModel},
    **{
        f"Codex replacement for {retired}": model.value
        for retired, model in RETIRED_CODEX_MODELS.items()
    },
    "Codex default": _block_default(CodeGenerationBlock, "model"),
    "Tally extraction": tally._EXTRACTION_MODEL_CLOUD,
    "Graphiti default": GRAPHITI_MODEL,
    "Graphiti LLM": GraphitiConfig.model_fields["llm_model"].default,
    "Graphiti reranker": GraphitiConfig.model_fields["reranker_model"].default,
    "Store sub-heading backfill": store_sub_headings_backfill.MODEL,
}


@pytest.mark.parametrize(
    "caller, model", MODELS_NAMED_IN_CODE.items(), ids=MODELS_NAMED_IN_CODE.keys()
)
def test_code_names_a_current_catalog_model(caller: str, model: str):
    member = llm_model_named(model)
    assert member is not None, f"{caller} names {model}, which the catalog lacks"
    entry = next(m for m in get_catalog().models if m.slug == member.value)

    assert entry.is_enabled, f"{caller} names {model}, which the catalog switched off"
    assert entry.shutdown_at is None, (
        f"{caller} names {model}, which its provider shuts down on "
        f"{entry.shutdown_at}: move it to a current model"
    )
