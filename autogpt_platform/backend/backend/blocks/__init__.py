import importlib
import logging
import os
import re
from pathlib import Path
from typing import Sequence, Type, TypeVar

from backend.blocks._base import AnyBlockSchema, BlockType
from backend.util import feature_flag
from backend.util.cache import cached

logger = logging.getLogger(__name__)

T = TypeVar("T")


@cached(ttl_seconds=3600)
def load_all_blocks() -> dict[str, type["AnyBlockSchema"]]:
    """The blocks this deployment can run: every block, less those whose
    provider has no authentication configured here, such as an OAuth-only
    provider without its client id and secret."""
    from ._utils import is_block_auth_configured

    filtered_blocks = {
        block_id: block_cls
        for block_id, block_cls in load_every_block().items()
        if is_block_auth_configured(block_cls)
    }

    # Price SDK blocks from their provider's `with_base_cost` here, so every
    # process that loads blocks bills them, not only the REST API process.
    from backend.sdk.cost_integration import sync_all_provider_costs

    sync_all_provider_costs(filtered_blocks.values())

    return filtered_blocks


@cached(ttl_seconds=3600)
def load_every_block() -> dict[str, type["AnyBlockSchema"]]:
    """Every block in the codebase, checked, whatever this deployment has
    configured: what the block docs describe."""
    from backend.blocks._base import Block
    from backend.util.settings import Config

    # Check if example blocks should be loaded from settings
    config = Config()
    load_examples = config.enable_example_blocks

    # Dynamically load all modules under backend.blocks
    current_dir = Path(__file__).parent
    modules = []
    for f in current_dir.rglob("*.py"):
        if (
            not f.is_file()
            or f.name in {"__init__.py", "conftest.py"}
            or f.name.startswith("test_")
            or f.name.endswith("_test.py")
        ):
            continue

        # Skip examples directory if not enabled
        relative_path = f.relative_to(current_dir)
        if {"test", "tests"}.intersection(relative_path.parts[:-1]):
            continue
        if not load_examples and relative_path.parts[0] == "examples":
            continue

        module_path = str(relative_path)[:-3].replace(os.path.sep, ".")
        modules.append(module_path)

    for module in modules:
        if not re.match("^[a-z0-9_.]+$", module):
            raise ValueError(
                f"Block module {module} error: module name must be lowercase, "
                "and contain only alphanumeric characters and underscores."
            )

        importlib.import_module(f".{module}", package=__name__)

    # Load all Block instances from the available modules
    available_blocks: dict[str, type["AnyBlockSchema"]] = {}
    for block_cls in _all_subclasses(Block):
        class_name = block_cls.__name__

        if class_name.endswith("Base"):
            continue

        if not class_name.endswith("Block"):
            raise ValueError(
                f"Block class {class_name} does not end with 'Block'. "
                "If you are creating an abstract class, "
                "please name the class with 'Base' at the end"
            )

        block = block_cls()  # pyright: ignore[reportAbstractUsage]

        if not isinstance(block.id, str) or len(block.id) != 36:
            raise ValueError(
                f"Block ID {block.name} error: {block.id} is not a valid UUID"
            )

        if block.id in available_blocks:
            raise ValueError(
                f"Block ID {block.name} error: {block.id} is already in use"
            )

        input_schema = block.input_schema.model_fields
        output_schema = block.output_schema.model_fields

        # Make sure `error` field is a string in the output schema
        if "error" in output_schema and output_schema["error"].annotation is not str:
            raise ValueError(
                f"{block.name} `error` field in output_schema must be a string"
            )

        # Ensure all fields in input_schema and output_schema are annotated SchemaFields
        for field_name, field in [*input_schema.items(), *output_schema.items()]:
            if field.annotation is None:
                raise ValueError(
                    f"{block.name} has a field {field_name} that is not annotated"
                )
            if field.json_schema_extra is None:
                raise ValueError(
                    f"{block.name} has a field {field_name} not defined as SchemaField"
                )

        for field in block.input_schema.model_fields.values():
            if field.annotation is bool and field.default not in (True, False):
                raise ValueError(
                    f"{block.name} has a boolean field with no default value"
                )

        available_blocks[block.id] = block_cls

    return available_blocks


def _all_subclasses(cls: type[T]) -> list[type[T]]:
    subclasses = cls.__subclasses__()
    for subclass in subclasses:
        subclasses += _all_subclasses(subclass)
    return subclasses


# ============== Block access helper functions ============== #


def get_blocks() -> dict[str, Type["AnyBlockSchema"]]:
    return load_all_blocks()


# Note on the return type annotation: https://github.com/microsoft/pyright/issues/10281
def get_block(block_id: str) -> "AnyBlockSchema | None":
    cls = get_blocks().get(block_id)
    return cls() if cls else None


def get_block_definition(block_id: str) -> "AnyBlockSchema | None":
    """One shared instance per block, for reading what the block declares.

    Never run it: a run keeps state on its instance, so use `get_block()`.
    """
    cls = get_blocks().get(block_id)
    if cls is None:
        return None
    block = _block_definitions.get(block_id)
    if type(block) is not cls:
        block = _block_definitions[block_id] = cls()
    return block


_block_definitions: dict[str, "AnyBlockSchema"] = {}


async def blocks_hidden_for(user_id: str) -> frozenset[str]:
    """Ids of the blocks whose ``feature_flag`` is off for *user_id*."""
    flagged = {
        block_id: flag
        for block_id, block_cls in get_blocks().items()
        if (flag := block_cls.feature_flag) is not None
    }
    off = {
        flag
        for flag in set(flagged.values())
        if not await feature_flag.is_feature_enabled(flag, user_id, default=False)
    }
    return frozenset(block_id for block_id, flag in flagged.items() if flag in off)


@cached(ttl_seconds=3600)
def get_webhook_block_ids() -> Sequence[str]:
    return [
        id
        for id, B in get_blocks().items()
        if B().block_type in (BlockType.WEBHOOK, BlockType.WEBHOOK_MANUAL)
    ]


@cached(ttl_seconds=3600)
def get_io_block_ids() -> Sequence[str]:
    return [
        id
        for id, B in get_blocks().items()
        if B().block_type in (BlockType.INPUT, BlockType.OUTPUT)
    ]


@cached(ttl_seconds=3600)
def get_output_block_ids() -> Sequence[str]:
    return [id for id, B in get_blocks().items() if B().block_type == BlockType.OUTPUT]
