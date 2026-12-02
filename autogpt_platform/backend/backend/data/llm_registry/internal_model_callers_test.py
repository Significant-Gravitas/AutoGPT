"""Code that names a model itself, outside the ``LLMModel`` pickers, runs on a
current catalog model.

The catalog phases a model out with ``is_enabled=False``, a ``shutdown_at``
date and a fallback, and blocks typed ``LLMModel`` run that fallback from the
date. Nothing does that for a model named here: a block's own model list or
default, or a model an internal service calls. Each one fails on the day its
provider shuts the model down, so each must name an enabled model with no
shutdown date.
"""

from datetime import date

import pytest

import scripts.backfill_store_sub_headings as store_sub_headings_backfill
from backend.blocks.codex import RETIRED_CODEX_MODELS, CodeGenerationBlock, CodexModel
from backend.blocks.stagehand.blocks import _RETIRED_MODELS as RETIRED_STAGEHAND_MODELS
from backend.blocks.stagehand.blocks import (
    _RETIRING_MODELS as RETIRING_STAGEHAND_MODELS,
)
from backend.blocks.stagehand.blocks import (
    StagehandObserveBlock,
    StagehandRecommendedLLMModel,
)
from backend.copilot.graphiti.config import GraphitiConfig
from backend.copilot.graphiti.models import DEFAULT_LLM_MODEL as GRAPHITI_MODEL
from backend.data import tally
from backend.data.llm_registry import catalog
from backend.data.llm_registry.llm_models import llm_model_named

# OpenAI shuts gpt-4o-mini down on this day; #17667 records it in the catalog.
GPT_4O_MINI_SHUTDOWN = date(2027, 1, 14)


def _block_default(block: type, field: str) -> str:
    return block().input_schema.model_fields[field].default.value


def _models_named_in_code() -> dict[str, str]:
    return {
        **{
            f"Stagehand option {model.name}": model.value
            for model in StagehandRecommendedLLMModel
            if model not in RETIRING_STAGEHAND_MODELS
        },
        **{
            f"Stagehand replacement for {retired}": model.value
            for retired, model in RETIRED_STAGEHAND_MODELS.items()
        },
        **{
            f"Stagehand replacement for {retiring.value}": model.value
            for retiring, (model, _) in RETIRING_STAGEHAND_MODELS.items()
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


def _why_not_current(caller: str, model: str) -> str | None:
    """Why *model* is no model for *caller* to name; None when it is current."""
    member = llm_model_named(model)
    if member is None:
        return f"{caller} names {model}, which the catalog lacks"
    entry = next(m for m in catalog.get_catalog().models if m.slug == member.value)
    if not entry.is_enabled:
        return f"{caller} names {model}, which the catalog switched off"
    if entry.shutdown_at is not None:
        return (
            f"{caller} names {model}, which its provider shuts down on "
            f"{entry.shutdown_at}: move it to a current model"
        )
    return None


MODELS_NAMED_IN_CODE = _models_named_in_code()


@pytest.mark.parametrize(
    "caller, model", MODELS_NAMED_IN_CODE.items(), ids=MODELS_NAMED_IN_CODE.keys()
)
def test_code_names_a_current_catalog_model(caller: str, model: str):
    problem = _why_not_current(caller, model)

    assert problem is None, problem


def _tally_moved_back_to_gpt_4o_mini(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The guard's findings with Tally's cloud model set back to the one it
    used before this change."""
    monkeypatch.setattr(tally, "_EXTRACTION_MODEL_CLOUD", "openai/gpt-4o-mini")
    return [
        problem
        for caller, model in _models_named_in_code().items()
        if (problem := _why_not_current(caller, model)) is not None
    ]


def test_the_guard_fails_a_caller_moved_back_to_a_model_being_shut_down(
    monkeypatch: pytest.MonkeyPatch,
):
    """With gpt-4o-mini still enabled but dated, as the catalog phases a
    model out ahead of its shutdown."""
    payload = catalog.get_catalog()
    dated = payload.model_copy(
        update={
            "models": [
                (
                    model.model_copy(
                        update={"is_enabled": True, "shutdown_at": GPT_4O_MINI_SHUTDOWN}
                    )
                    if model.slug == "gpt-4o-mini"
                    else model
                )
                for model in payload.models
            ]
        }
    )
    monkeypatch.setattr(catalog, "get_catalog", lambda: dated)

    assert _tally_moved_back_to_gpt_4o_mini(monkeypatch) == [
        "Tally extraction names openai/gpt-4o-mini, which its provider shuts "
        "down on 2027-01-14: move it to a current model"
    ]


def _catalog_dates_gpt_4o_mini() -> bool:
    entry = next(m for m in catalog.get_catalog().models if m.slug == "gpt-4o-mini")
    return not entry.is_enabled or entry.shutdown_at is not None


@pytest.mark.xfail(
    not _catalog_dates_gpt_4o_mini(),
    reason="the catalog records OpenAI's shutdown dates from #17667",
    strict=True,
)
def test_the_guard_fails_on_the_real_catalog(monkeypatch: pytest.MonkeyPatch):
    """The guard reads real shutdown dates: once #17667 is in, a caller moved
    back to gpt-4o-mini fails it without any patched catalog."""
    assert _tally_moved_back_to_gpt_4o_mini(monkeypatch)
