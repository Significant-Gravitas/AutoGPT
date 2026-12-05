"""Blocks whose ``model`` input is a list of their own, not the shared
``LLMModel``: Stagehand, Code Generation. Their enum reads a value it no
longer lists, but a node may still be saved on, as its replacement
(``_missing_``), and the catalog's fallbacks never reach them."""

import functools
from enum import Enum

from backend.blocks import get_block
from backend.data.llm_registry.llm_models import LLMModel


@functools.cache
def _own_model_enum(block_id: str) -> type[Enum] | None:
    """The enum of the block's ``model`` input, when it is one of its own."""
    block = get_block(block_id)
    field = block.input_schema.model_fields.get("model") if block else None
    model_type = field.annotation if field else None
    if (
        isinstance(model_type, type)
        and issubclass(model_type, Enum)
        and model_type is not LLMModel
    ):
        return model_type
    return None


def own_model_replacement(block_id: str, model: object) -> str | None:
    """The model the block runs in place of *model*, a value its own list no
    longer offers; None when *model* is one it lists, or one it reads as
    nothing, or the block's model input is the shared ``LLMModel``."""
    if not isinstance(model, str) or (model_type := _own_model_enum(block_id)) is None:
        return None
    if model in {member.value for member in model_type}:
        return None
    try:
        return model_type(model).value
    except ValueError:
        return None
