#!/usr/bin/env python3
"""Build-time memory optimizations and lazy manifests for the single-container image.

Two build phases align with Dockerfile layer caching:

1. ``optimize-deps`` (dependency layer):
   - Converts ``stripe/__init__.py``'s ~350 eager OpenAPI-generated top-level
     re-exports (including ``StripeClient``) to PEP 562 lazy ``__getattr__``
     imports and wraps ``stripe/_object_classes.py`` lazily, cutting
     ``import stripe`` from ~44 MiB to ~3 MiB per process while preserving full
     runtime behavior if any Stripe API is used.
   - Converts ``neo4j/__init__.py``'s eager Bolt/driver re-exports to PEP 562
     lazy ``__getattr__`` imports and defers ``Neo4jDriver`` inside
     ``graphiti_core/graphiti.py`` until ``Graphiti`` is instantiated without
     an explicit driver, avoiding ~28 MiB of unused Neo4j driver/codec modules
     per process when FalkorDB is the active graph backend.

2. ``build-manifests <output_dir>`` (backend code layer):
   - ``_blocks_manifest.json``: maps every ``Block`` subclass UUID to its
     module, class name, block type, and sibling SDK ``_config`` module so
     services that only look up individual blocks by ID do not eagerly import
     all ~460 block modules (~350 MiB per process).
   - ``_rpc_clients_manifest.json``: records RPC method signatures and return
     type descriptors for ``DatabaseManager[Async]Client``, ``SchedulerClient``,
     and ``NotificationManagerClient`` so RPC client processes do not eagerly
     import the server implementation modules (~150-210 MiB per process).
"""

from __future__ import annotations

import ast
import collections.abc
import importlib
import importlib.util
import inspect
import json
import os
import sys
import types
import typing
from pathlib import Path
from typing import Any

MARKER = "# optimized-by-single-container"


def _optimize_stripe_object_classes(stripe_dir: Path) -> bool:
    """Defer ``stripe/_object_classes.py`` until a Stripe API response is deserialized.

    ``stripe/_object_classes.py`` eagerly touches every OpenAPI resource class on
    ``stripe`` (all ~220 classes) to build ``OBJECT_CLASSES`` and
    ``V2_OBJECT_CLASSES``. Wrapping both dicts in a lazy ``Mapping`` keeps
    ``import stripe`` from force-loading all lazy re-exports in
    ``stripe/__init__.py`` while preserving identical deserialization behavior
    if any Stripe call is made.
    """
    oc_path = stripe_dir / "_object_classes.py"
    impl_path = stripe_dir / "_object_classes_impl.py"
    if not oc_path.exists() or impl_path.exists():
        return False
    source = oc_path.read_text(encoding="utf-8")
    if MARKER in source:
        return False

    oc_path.rename(impl_path)
    proxy_source = f'''{MARKER}
"""Lazy proxy for ``stripe._object_classes`` maps."""

from __future__ import annotations

import collections.abc
from typing import Any

_impl = None


def _load_impl():
    global _impl
    if _impl is None:
        from . import _object_classes_impl

        _impl = _object_classes_impl
    return _impl


class _LazyObjectClasses(collections.abc.Mapping):
    __slots__ = ("_attr", "_data")

    def __init__(self, attr: str) -> None:
        self._attr = attr
        self._data: dict[Any, Any] | None = None

    def _map(self) -> dict[Any, Any]:
        if self._data is None:
            self._data = getattr(_load_impl(), self._attr)
        return self._data

    def __getitem__(self, key: Any) -> Any:
        return self._map()[key]

    def __iter__(self) -> Any:
        return iter(self._map())

    def __len__(self) -> int:
        return len(self._map())

    def __contains__(self, key: object) -> bool:
        return key in self._map()

    def get(self, key: Any, default: Any = None) -> Any:
        return self._map().get(key, default)


OBJECT_CLASSES: Any = _LazyObjectClasses("OBJECT_CLASSES")
V2_OBJECT_CLASSES: Any = _LazyObjectClasses("V2_OBJECT_CLASSES")
'''
    ast.parse(proxy_source)
    oc_path.write_text(proxy_source, encoding="utf-8")
    return True


def optimize_stripe(stripe_dir: Path) -> int:
    """Convert eager OpenAPI re-exports in ``stripe/__init__.py`` to lazy PEP 562 lookups."""
    _optimize_stripe_object_classes(stripe_dir)
    init_path = stripe_dir / "__init__.py"
    source = init_path.read_text(encoding="utf-8")
    if MARKER in source:
        return 0

    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)

    # Locate the `# StripeClient` boundary: keep core setup before it eager,
    # lazify `StripeClient` and every OpenAPI resource/service import after it.
    start_line: int | None = None
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "stripe._stripe_client"
            and node.lineno is not None
        ):
            start_line = node.lineno
            break
    if start_line is None:
        return 0

    lazy_exports: dict[str, tuple[str, str]] = {}
    lazy_submodules: dict[str, str] = {}
    kept_chunks: list[str] = [f"{MARKER}\n"]

    for node in tree.body:
        assert node.lineno is not None and node.end_lineno is not None
        if (
            node.lineno >= start_line
            and isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module is not None
            and all(alias.name != "*" for alias in node.names)
        ):
            if node.module.startswith("stripe."):
                for alias in node.names:
                    exported = alias.asname or alias.name
                    lazy_exports[exported] = (node.module, alias.name)
                continue
            if node.module == "stripe":
                for alias in node.names:
                    exported = alias.asname or alias.name
                    lazy_submodules[exported] = f"stripe.{alias.name}"
                continue
        kept_chunks.append("".join(lines[node.lineno - 1 : node.end_lineno]))

    if not lazy_exports and not lazy_submodules:
        return 0

    kept_chunks.append(
        "\n"
        "import importlib as _importlib\n"
        f"_LAZY_EXPORTS = {lazy_exports!r}\n"
        f"_LAZY_SUBMODULES = {lazy_submodules!r}\n"
        "\n"
        "\n"
        "def __getattr__(name: str):\n"
        "    target = _LAZY_EXPORTS.get(name)\n"
        "    if target is not None:\n"
        "        mod_name, attr_name = target\n"
        "        value = getattr(_importlib.import_module(mod_name), attr_name)\n"
        "        globals()[name] = value\n"
        "        return value\n"
        "    submod = _LAZY_SUBMODULES.get(name)\n"
        "    if submod is not None:\n"
        "        value = _importlib.import_module(submod)\n"
        "        globals()[name] = value\n"
        "        return value\n"
        "    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')\n"
        "\n"
        "\n"
        "def __dir__():\n"
        "    return sorted(set(globals()) | set(_LAZY_EXPORTS) | set(_LAZY_SUBMODULES))\n"
    )

    new_source = "".join(kept_chunks)
    ast.parse(new_source)
    init_path.write_text(new_source, encoding="utf-8")
    return len(lazy_exports) + len(lazy_submodules)


def optimize_neo4j(neo4j_dir: Path) -> int:
    """Convert eager Bolt/driver re-exports in ``neo4j/__init__.py`` to lazy PEP 562 lookups.

    ``graphiti_core.helpers`` imports ``from neo4j import time as neo4j_time``
    even when FalkorDB is the active graph backend, which otherwise loads ~28 MiB
    of Neo4j async/sync Bolt drivers and PackStream codecs into every backend
    process that touches Graphiti.
    """
    init_path = neo4j_dir / "__init__.py"
    if not init_path.exists():
        return 0
    source = init_path.read_text(encoding="utf-8")
    if MARKER in source:
        return 0

    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)

    lazy_exports: dict[str, tuple[str, str]] = {}
    kept_chunks: list[str] = [f"{MARKER}\n"]
    has_orig_getattr = False

    for node in tree.body:
        assert node.lineno is not None and node.end_lineno is not None
        if (
            isinstance(node, ast.ImportFrom)
            and node.level == 1
            and node.module is not None
            and all(alias.name != "*" for alias in node.names)
        ):
            mod_name = f"neo4j.{node.module}"
            for alias in node.names:
                exported = alias.asname or alias.name
                lazy_exports[exported] = (mod_name, alias.name)
            continue
        if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
            has_orig_getattr = True
            fn_text = "".join(lines[node.lineno - 1 : node.end_lineno])
            kept_chunks.append(
                fn_text.replace("def __getattr__(", "def _orig_getattr(", 1)
            )
            continue
        kept_chunks.append("".join(lines[node.lineno - 1 : node.end_lineno]))

    if not lazy_exports:
        return 0

    lazy_block = (
        "\nimport importlib as _importlib\n"
        f"_LAZY_EXPORTS = {lazy_exports!r}\n"
        "_DEPRECATED_ATTRS = {\n"
        "    'SummaryNotification': '_SummaryNotification',\n"
        "    'NotificationCategory': '_NotificationCategory',\n"
        "    'NotificationDisabledCategory': '_NotificationDisabledCategory',\n"
        "    'PreviewWarning': '_PreviewWarning',\n"
        "}\n\n"
        "def __getattr__(name: str):\n"
        "    target = _LAZY_EXPORTS.get(name)\n"
        "    if target is not None:\n"
        "        mod_name, attr_name = target\n"
        "        value = getattr(_importlib.import_module(mod_name), attr_name)\n"
        "        globals()[name] = value\n"
        "        return value\n"
    )
    if has_orig_getattr:
        lazy_block += (
            "    _dep_name = _DEPRECATED_ATTRS.get(name)\n"
            "    if _dep_name is not None:\n"
            "        for _dep in ('_deprecation_warn', _dep_name):\n"
            "            if _dep not in globals() and _dep in _LAZY_EXPORTS:\n"
            "                _m, _a = _LAZY_EXPORTS[_dep]\n"
            "                globals()[_dep] = getattr(_importlib.import_module(_m), _a)\n"
            "        return _orig_getattr(name)\n"
            '    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")\n'
        )
    else:
        lazy_block += (
            '    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")\n'
        )

    kept_chunks.append(lazy_block)
    new_source = "".join(kept_chunks)
    ast.parse(new_source)
    init_path.write_text(new_source, encoding="utf-8")
    return len(lazy_exports)


def optimize_graphiti_neo4j(graphiti_dir: Path) -> bool:
    """Defer ``Neo4jDriver`` import in ``graphiti_core/graphiti.py`` until needed.

    Single-container uses FalkorDB (``AutoGPTFalkorDriver``), so ``Neo4jDriver``
    is never instantiated unless a caller constructs ``Graphiti`` without an
    explicit ``graph_driver``.
    """
    graphiti_path = graphiti_dir / "graphiti.py"
    if not graphiti_path.exists():
        return False
    source = graphiti_path.read_text(encoding="utf-8")
    if MARKER in source:
        return False

    top_import = "from graphiti_core.driver.neo4j_driver import Neo4jDriver\n"
    usage = "            self.driver = Neo4jDriver(uri, user, password)\n"
    if top_import not in source or usage not in source:
        return False

    new_source = f"{MARKER}\n" + source.replace(top_import, "", 1).replace(
        usage,
        "            from graphiti_core.driver.neo4j_driver import Neo4jDriver\n"
        "            self.driver = Neo4jDriver(uri, user, password)\n",
        1,
    )
    ast.parse(new_source)
    graphiti_path.write_text(new_source, encoding="utf-8")
    return True


def _all_subclasses(cls: type[Any]) -> list[type[Any]]:
    result: list[type[Any]] = []
    for sub in cls.__subclasses__():
        result.append(sub)
        result.extend(_all_subclasses(sub))
    return result


def build_blocks_manifest(output_path: Path) -> int:
    """Scan all backend blocks (unfiltered by build-time OAuth env vars) and write a manifest."""
    import backend.blocks as blocks_pkg
    from backend.blocks._base import Block, BlockType

    provider_config_modules: list[str] = []
    blocks_dir = Path(blocks_pkg.__file__).parent
    for py_file in sorted(blocks_dir.rglob("*.py")):
        if (
            not py_file.is_file()
            or py_file.name in {"__init__.py", "conftest.py"}
            or py_file.name.startswith("test_")
            or py_file.name.endswith("_test.py")
        ):
            continue
        rel = py_file.relative_to(blocks_dir)
        if {"test", "tests"}.intersection(rel.parts[:-1]) or rel.parts[0] == "examples":
            continue
        mod_rel = str(rel)[:-3].replace(os.path.sep, ".")
        full_mod = f"backend.blocks.{mod_rel}"
        try:
            src_text = py_file.read_text(encoding="utf-8")
            if "ProviderBuilder(" in src_text or "AutoRegistry.register" in src_text:
                provider_config_modules.append(full_mod)
        except OSError:
            pass
        importlib.import_module(full_mod)

    blocks: dict[str, dict[str, Any]] = {}
    webhook_ids: list[str] = []
    io_ids: list[str] = []
    output_ids: list[str] = []

    for block_cls in _all_subclasses(Block):
        class_name = block_cls.__name__
        if class_name.endswith("Base") or not class_name.endswith("Block"):
            continue
        mod_name = block_cls.__module__
        if not mod_name.startswith("backend.blocks.") or ".examples." in mod_name:
            continue
        instance = block_cls()
        block_id = instance.id
        if not isinstance(block_id, str) or len(block_id) != 36:
            continue

        # Check whether the block lives in a subpackage with a sibling `_config.py`
        # that registers its SDK provider in AutoRegistry.
        config_mod: str | None = None
        parts = mod_name.split(".")
        if len(parts) >= 4:
            candidate_pkg = ".".join(parts[:3])
            candidate_path = blocks_dir / parts[2] / "_config.py"
            if candidate_path.is_file():
                config_mod = f"{candidate_pkg}._config"

        block_type = getattr(instance, "block_type", BlockType.STANDARD)
        entry: dict[str, Any] = {
            "m": mod_name,
            "c": class_name,
            "t": block_type.value,
        }
        if config_mod is not None:
            entry["cfg"] = config_mod
        blocks[block_id] = entry

        if block_type in (BlockType.WEBHOOK, BlockType.WEBHOOK_MANUAL):
            webhook_ids.append(block_id)
        if block_type in (BlockType.INPUT, BlockType.OUTPUT):
            io_ids.append(block_id)
        if block_type == BlockType.OUTPUT:
            output_ids.append(block_id)

    from backend.data.block_cost_config import BLOCK_COSTS
    from backend.data.llm_registry.llm_models import is_llm_model_field

    llm_model_fields: dict[str, str] = {}
    for block_id, entry in blocks.items():
        mod = importlib.import_module(entry["m"])
        block_cls = getattr(mod, entry["c"])
        instance = block_cls()
        for field_name, field in instance.input_schema.model_fields.items():
            if is_llm_model_field(field):
                llm_model_fields[block_id] = field_name

    priced_blocks = sorted(
        {
            f"{cls.__module__}:{cls.__name__}"
            for cls in BLOCK_COSTS.keys()
            if isinstance(cls, type)
        }
    )

    payload = {
        "blocks": blocks,
        "webhook_ids": sorted(set(webhook_ids)),
        "io_ids": sorted(set(io_ids)),
        "output_ids": sorted(set(output_ids)),
        "priced_blocks": priced_blocks,
        "llm_model_fields": llm_model_fields,
        "provider_config_modules": sorted(set(provider_config_modules)),
    }
    output_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return len(blocks)


def serialize_type(tp: Any) -> dict[str, Any] | None:
    """Serialize a Python type annotation into a compact JSON-safe descriptor."""
    if tp is inspect.Signature.empty:
        return {"k": "empty"}
    if tp is None or tp is type(None):
        return {"k": "none"}
    if tp is typing.Any:
        return {"k": "any"}
    if tp in (bool, int, float, str, bytes, dict, list, set, tuple, frozenset):
        return {"k": "builtin", "n": tp.__name__}

    origin = typing.get_origin(tp)
    args = typing.get_args(tp)

    if origin is typing.Annotated:
        if not args:
            return None
        base = serialize_type(args[0])
        if base is None:
            return None
        # Support Pydantic Field(discriminator=...) metadata (e.g. Credentials union).
        meta: list[dict[str, Any]] = []
        for item in args[1:]:
            disc = getattr(item, "discriminator", None)
            if type(item).__name__ == "FieldInfo" and isinstance(disc, str):
                meta.append({"k": "pydantic_discriminator", "d": disc})
            else:
                return None
        return {"k": "annotated", "base": base, "meta": meta}

    if origin is typing.Union or origin is types.UnionType:
        sargs = [serialize_type(a) for a in args]
        if any(a is None for a in sargs):
            return None
        return {"k": "union", "args": sargs}

    if origin is typing.Literal:
        if all(isinstance(a, (str, int, bool, type(None))) for a in args):
            return {"k": "literal", "args": list(args)}
        return None

    if origin in (
        list,
        set,
        frozenset,
        tuple,
        dict,
        collections.abc.Sequence,
        collections.abc.Mapping,
    ):
        sargs = [serialize_type(a) for a in args]
        if any(a is None for a in sargs):
            return None
        return {
            "k": "generic",
            "origin": f"{origin.__module__}.{origin.__name__}",
            "args": sargs,
        }

    if isinstance(tp, type):
        if "<locals>" in tp.__qualname__:
            return None
        return {"k": "class", "m": tp.__module__, "q": tp.__qualname__}

    return None


def build_rpc_clients_manifest(output_path: Path) -> dict[str, int]:
    """Inspect backend RPC client classes and emit a lazy method manifest."""
    from backend.data.db_manager import (
        DatabaseManagerAsyncClient,
        DatabaseManagerClient,
    )
    from backend.executor.scheduler import SchedulerClient
    from backend.notifications.notifications import NotificationManagerClient
    from backend.util.service import resolve_type_hints

    specs = (
        ("DatabaseManagerClient", DatabaseManagerClient, "database_api_port"),
        (
            "DatabaseManagerAsyncClient",
            DatabaseManagerAsyncClient,
            "database_api_port",
        ),
        ("SchedulerClient", SchedulerClient, "execution_scheduler_port"),
        (
            "NotificationManagerClient",
            NotificationManagerClient,
            "notification_service_port",
        ),
    )

    manifest: dict[str, Any] = {}
    counts: dict[str, int] = {}

    for key, client_cls, port_attr in specs:
        service_cls = client_cls.get_service_type()
        methods: dict[str, Any] = {}
        for name in sorted(dir(client_cls)):
            if name.startswith("_") or name in ("get_service_type", "health_check"):
                continue
            fn = getattr(client_cls, name, None)
            if not callable(fn):
                continue
            sig = inspect.signature(fn)
            params = [
                p_name
                for p_name in sig.parameters.keys()
                if p_name not in ("self", "cls")
            ]
            ret_ann = resolve_type_hints(fn).get("return", sig.return_annotation)
            ret_spec = serialize_type(ret_ann)
            methods[name] = {
                "rpc": fn.__name__,
                "async": inspect.iscoroutinefunction(fn),
                "params": params,
                "ret": ret_spec,
            }

        manifest[key] = {
            "module": client_cls.__module__,
            "class_name": client_cls.__name__,
            "service_name": service_cls.__name__,
            "port_attr": port_attr,
            "methods": methods,
        }
        counts[key] = len(methods)

    output_path.write_text(
        json.dumps(manifest, separators=(",", ":")), encoding="utf-8"
    )
    return counts


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: optimize_runtime.py <optimize-deps|build-manifests> [dir]")

    cmd = sys.argv[1]
    if cmd == "optimize-deps":
        if len(sys.argv) > 2:
            stripe_dir = Path(sys.argv[2])
            count = optimize_stripe(stripe_dir)
            print(f"optimized {stripe_dir}: lazified {count} stripe re-exports")
            return 0

        spec = importlib.util.find_spec("stripe")
        if spec is None or not spec.submodule_search_locations:
            raise SystemExit("could not locate installed stripe package")
        stripe_dir = Path(next(iter(spec.submodule_search_locations)))
        count = optimize_stripe(stripe_dir)
        print(f"optimized {stripe_dir}: lazified {count} stripe re-exports")

        neo4j_spec = importlib.util.find_spec("neo4j")
        if neo4j_spec is not None and neo4j_spec.submodule_search_locations:
            neo4j_dir = Path(next(iter(neo4j_spec.submodule_search_locations)))
            n_neo4j = optimize_neo4j(neo4j_dir)
            print(f"optimized {neo4j_dir}: lazified {n_neo4j} neo4j re-exports")

        graphiti_spec = importlib.util.find_spec("graphiti_core")
        if graphiti_spec is not None and graphiti_spec.submodule_search_locations:
            graphiti_dir = Path(next(iter(graphiti_spec.submodule_search_locations)))
            patched = optimize_graphiti_neo4j(graphiti_dir)
            print(f"optimized {graphiti_dir}: deferred Neo4jDriver={patched}")
        return 0

    if cmd == "build-manifests":
        out_dir = (
            Path(sys.argv[2])
            if len(sys.argv) > 2
            else Path("/opt/autogpt/single-container/python")
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        n_blocks = build_blocks_manifest(out_dir / "_blocks_manifest.json")
        rpc_counts = build_rpc_clients_manifest(out_dir / "_rpc_clients_manifest.json")
        print(
            f"built manifests in {out_dir}: {n_blocks} blocks, rpc_clients={rpc_counts}"
        )
        return 0

    raise SystemExit(f"unknown subcommand: {cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
