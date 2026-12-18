import hashlib
import importlib
import logging
import os
import re
import threading
from collections.abc import ItemsView, Iterator, Mapping, Sequence, ValuesView
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from backend.blocks._base import AnyBlockSchema, BlockType
from backend.util.cache import cached

logger = logging.getLogger(__name__)

T = TypeVar("T")

MANIFEST_VERSION = 1
MANIFEST_PATH = Path(__file__).parent / "_manifest.json"
_VALID_BLOCK_MODULE_RE = re.compile(r"^backend\.blocks\.[a-z0-9_.]+$")


def _iter_block_source_files(
    blocks_root: Path | None = None, *, load_examples: bool = True
) -> list[tuple[Path, Path]]:
    """Return sorted ``(path, relative_path)`` pairs for non-test block modules."""
    root = blocks_root or Path(__file__).parent
    files: list[tuple[Path, Path]] = []
    for path in sorted(root.rglob("*.py")):
        if (
            not path.is_file()
            or path.name in {"__init__.py", "conftest.py"}
            or path.name.startswith("test_")
            or path.name.endswith("_test.py")
        ):
            continue
        rel = path.relative_to(root)
        if {"test", "tests"}.intersection(rel.parts[:-1]):
            continue
        if not load_examples and rel.parts[0] == "examples":
            continue
        files.append((path, rel))
    return files


def compute_blocks_source_fingerprint(blocks_root: Path | None = None) -> str:
    """Return a content-based SHA-256 fingerprint of all non-test block sources."""
    digest = hashlib.sha256()
    for path, rel in _iter_block_source_files(blocks_root, load_examples=True):
        digest.update(rel.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


class _ManifestCredentialSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    field: str
    providers: list[str]
    supported_types: list[str]


class _ManifestEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    module: str = Field(min_length=1)
    class_name: str = Field(min_length=1)
    block_type: str = Field(min_length=1)
    is_example: bool = False
    credential_providers: list[_ManifestCredentialSpec] = Field(default_factory=list)

    @field_validator("module")
    @classmethod
    def _validate_module(cls, value: str) -> str:
        if not _VALID_BLOCK_MODULE_RE.fullmatch(value):
            raise ValueError(f"Invalid block module name: {value!r}")
        return value


class _BlockManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: Literal[1]
    sources_fingerprint: str = Field(min_length=1)
    provider_modules: list[str]
    blocks: dict[str, _ManifestEntry] = Field(min_length=1)

    @field_validator("provider_modules")
    @classmethod
    def _validate_provider_modules(cls, values: list[str]) -> list[str]:
        for value in values:
            if not _VALID_BLOCK_MODULE_RE.fullmatch(value):
                raise ValueError(f"Invalid provider module name: {value!r}")
        return values


class LazyBlockRegistry(Mapping[str, type["AnyBlockSchema"]]):
    """Manifest-backed block registry that imports each block module on demand.

    Light operations (``len``, ``in``, ``keys``, ``get_io_block_ids``,
    ``get_webhook_block_ids``) read directly from the build-time manifest
    without importing any block modules. Single-block lookups
    (``registry[block_id]``, ``get_block(block_id)``) import only that block's
    module and sync its provider base costs once. Iterating ``.values()`` or
    ``.items()``, or calling ``materialize()``, loads all enabled blocks.
    """

    def __init__(self, entries: dict[str, _ManifestEntry]) -> None:
        self._entries = entries
        self._loaded: dict[str, type["AnyBlockSchema"]] = {}
        self._lock = threading.Lock()
        self._block_locks: dict[str, threading.RLock] = {}

    def _lock_for(self, block_id: str) -> threading.RLock:
        with self._lock:
            block_lock = self._block_locks.get(block_id)
            if block_lock is None:
                block_lock = threading.RLock()
                self._block_locks[block_id] = block_lock
            return block_lock

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        return iter(tuple(self._entries))

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __getitem__(self, block_id: str) -> type["AnyBlockSchema"]:
        if (cached_cls := self._loaded.get(block_id)) is not None:
            return cached_cls

        entry = self._entries[block_id]
        with self._lock_for(block_id):
            if (cached_cls := self._loaded.get(block_id)) is not None:
                return cached_cls

            try:
                module = importlib.import_module(entry.module)
                block_cls: type["AnyBlockSchema"] = getattr(module, entry.class_name)
            except (ImportError, AttributeError) as exc:
                with self._lock:
                    self._entries.pop(block_id, None)
                logger.error(
                    "Failed to load block %s (%s.%s) from manifest: %s",
                    block_id,
                    entry.module,
                    entry.class_name,
                    exc,
                )
                raise KeyError(block_id) from exc

            from backend.sdk.cost_integration import register_provider_costs_for_block

            register_provider_costs_for_block(block_cls)
            self._loaded[block_id] = block_cls
            return block_cls

    def items(self) -> ItemsView[str, type["AnyBlockSchema"]]:
        return _LazyBlockItemsView(self)

    def values(self) -> ValuesView[type["AnyBlockSchema"]]:
        return _LazyBlockValuesView(self)

    def materialize(self) -> None:
        """Import and cache every enabled block class in this registry."""
        skipped: list[str] = []
        for block_id in tuple(self._entries):
            try:
                self[block_id]
            except KeyError:
                skipped.append(block_id)
        if skipped:
            logger.warning(
                "Skipped %d block(s) that failed to import during materialize(): %s",
                len(skipped),
                ", ".join(skipped),
            )

    def block_ids_of_type(self, *block_types: BlockType) -> list[str]:
        wanted = {bt.value for bt in block_types}
        with self._lock:
            snapshot = tuple(self._entries.items())
        return [block_id for block_id, entry in snapshot if entry.block_type in wanted]


class _LazyBlockItemsView(ItemsView[str, type["AnyBlockSchema"]]):
    def __iter__(self) -> Iterator[tuple[str, type["AnyBlockSchema"]]]:
        for block_id in self._mapping:
            try:
                yield (block_id, self._mapping[block_id])
            except KeyError:
                continue


class _LazyBlockValuesView(ValuesView[type["AnyBlockSchema"]]):
    def __iter__(self) -> Iterator[type["AnyBlockSchema"]]:
        for block_id in self._mapping:
            try:
                yield self._mapping[block_id]
            except KeyError:
                continue


def _load_lazy_registry_from_manifest(
    manifest_path: Path, *, load_examples: bool
) -> LazyBlockRegistry | None:
    if not manifest_path.is_file():
        return None

    try:
        manifest = _BlockManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError, ValueError) as exc:
        logger.warning(
            "Failed to load block manifest %s (%s); falling back to eager scan",
            manifest_path,
            exc,
        )
        return None

    expected_fingerprint = compute_blocks_source_fingerprint()
    if manifest.sources_fingerprint != expected_fingerprint:
        logger.warning(
            "Block manifest %s is stale; falling back to eager scan",
            manifest_path,
        )
        return None

    try:
        # Import only the SDK provider config modules so AutoRegistry has every
        # provider, OAuth config, and webhook manager registered before
        # filtering blocks by runtime auth config.
        for mod_name in manifest.provider_modules:
            importlib.import_module(mod_name)

        from ._utils import is_credential_inputs_auth_configured

        enabled: dict[str, _ManifestEntry] = {}
        for block_id, entry in manifest.blocks.items():
            if entry.is_example and not load_examples:
                continue
            cred_specs = [
                (spec.field, spec.providers, spec.supported_types)
                for spec in entry.credential_providers
            ]
            if not is_credential_inputs_auth_configured(entry.class_name, cred_specs):
                continue
            enabled[block_id] = entry
    except Exception as exc:
        logger.warning(
            "Failed to initialize lazy block registry from %s (%s); "
            "falling back to eager scan",
            manifest_path,
            exc,
        )
        return None

    logger.info(
        "Loaded lazy block registry from %s (%d blocks, %d provider modules)",
        manifest_path,
        len(enabled),
        len(manifest.provider_modules),
    )
    return LazyBlockRegistry(enabled)


def _discover_all_blocks(*, load_examples: bool) -> dict[str, type["AnyBlockSchema"]]:
    """Eagerly import and validate all block modules under ``backend.blocks``."""
    from backend.blocks._base import Block

    # Dynamically load all modules under backend.blocks
    modules = [
        str(relative_path)[:-3].replace(os.path.sep, ".")
        for _, relative_path in _iter_block_source_files(load_examples=load_examples)
    ]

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


@cached(ttl_seconds=3600)
def load_all_blocks() -> Mapping[str, type["AnyBlockSchema"]]:
    from backend.util.settings import Config

    config = Config()
    load_examples = config.enable_example_blocks

    eager_override = os.getenv("AUTOGPT_EAGER_LOAD_BLOCKS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if not eager_override:
        lazy_registry = _load_lazy_registry_from_manifest(
            MANIFEST_PATH, load_examples=load_examples
        )
        if lazy_registry is not None:
            return lazy_registry

    available_blocks = _discover_all_blocks(load_examples=load_examples)

    # Filter out blocks with incomplete auth configs, e.g. missing OAuth server secrets
    from ._utils import is_block_auth_configured

    filtered_blocks = {}
    for block_id, block_cls in available_blocks.items():
        if is_block_auth_configured(block_cls):
            filtered_blocks[block_id] = block_cls

    # Price SDK blocks from their provider's `with_base_cost` here, so every
    # process that loads blocks bills them, not only the REST API process.
    from backend.sdk.cost_integration import sync_all_provider_costs

    sync_all_provider_costs(filtered_blocks.values())

    return filtered_blocks


def _all_subclasses(cls: type[T]) -> list[type[T]]:
    subclasses = cls.__subclasses__()
    for subclass in subclasses:
        subclasses += _all_subclasses(subclass)
    return subclasses


# ============== Block access helper functions ============== #


def get_blocks() -> Mapping[str, type["AnyBlockSchema"]]:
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


def _block_ids_of_type(*block_types: BlockType) -> list[str]:
    blocks = get_blocks()
    if isinstance(blocks, LazyBlockRegistry):
        return blocks.block_ids_of_type(*block_types)
    return [id for id, B in blocks.items() if B().block_type in block_types]


@cached(ttl_seconds=3600)
def get_webhook_block_ids() -> Sequence[str]:
    return _block_ids_of_type(BlockType.WEBHOOK, BlockType.WEBHOOK_MANUAL)


@cached(ttl_seconds=3600)
def get_io_block_ids() -> Sequence[str]:
    return _block_ids_of_type(BlockType.INPUT, BlockType.OUTPUT)


@cached(ttl_seconds=3600)
def get_output_block_ids() -> Sequence[str]:
    return _block_ids_of_type(BlockType.OUTPUT)
