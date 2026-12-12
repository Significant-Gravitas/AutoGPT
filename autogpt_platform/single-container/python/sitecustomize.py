"""Logging and memory safeguards loaded automatically by appliance Python processes."""

from __future__ import annotations

import ast
import builtins
import collections.abc
import ctypes
import gc
import importlib
import importlib.abc
import importlib.util
import inspect
import json
import logging
import os
import sys
import threading
import types
import typing
from pathlib import Path
from typing import Any

_ASSET_PYTHON_DIR = Path(__file__).resolve().parent


class _RedactWebSocketQuery(logging.Filter):
    """Strip bearer query strings from Uvicorn WebSocket status messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if (
            record.name == "uvicorn.error"
            and isinstance(record.msg, str)
            and "WebSocket %s" in record.msg
            and isinstance(record.args, tuple)
            and len(record.args) >= 2
            and isinstance(record.args[1], str)
        ):
            args = list(record.args)
            args[1] = args[1].partition("?")[0]
            record.args = tuple(args)
        return True


# Uvicorn's HTTP access records include the complete target, including query
# parameters. Application logs remain enabled; only automatic request logs are
# suppressed. WebSocket lifecycle messages use uvicorn.error, so retain those
# after redacting their query string.
logging.getLogger("uvicorn.access").disabled = True
logging.getLogger("uvicorn.error").addFilter(_RedactWebSocketQuery())


def _parse_simple_reexports(init_path: Path) -> dict[str, tuple[str, str | None]] | None:
    """Return ``{exported_name: (submodule, attr_name_or_None)}`` if ``init_path``
    only contains relative re-exports, optional ``from __future__ import annotations``,
    and an optional ``__all__`` assignment."""
    try:
        tree = ast.parse(init_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None
    exports: dict[str, tuple[str, str | None]] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module == "__future__"
        ):
            continue
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            for alias in node.names:
                if alias.name == "*":
                    return None
                if node.module:
                    exports[alias.asname or alias.name] = (node.module, alias.name)
                else:
                    exports[alias.asname or alias.name] = (alias.name, None)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__all__"
        ):
            continue
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            continue
        else:
            return None
    return exports or None


class _LazyPackageLoader(importlib.abc.Loader):
    def __init__(self, exports: dict[str, tuple[str, str | None]]) -> None:
        self._exports = exports

    def create_module(self, spec: Any) -> Any:
        return None

    def exec_module(self, module: Any) -> None:
        package = module.__name__
        exports = self._exports
        module.__all__ = list(exports)

        def __getattr__(name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            target = exports.get(name)
            if target is None:
                raise AttributeError(f"module {package!r} has no attribute {name!r}")
            submod_name, attr_name = target
            submod = importlib.import_module(f"{package}.{submod_name}")
            value = submod if attr_name is None else getattr(submod, attr_name)
            setattr(module, name, value)
            return value

        def __dir__() -> list[str]:
            return sorted(set(module.__dict__) | set(exports))

        module.__getattr__ = __getattr__
        module.__dir__ = __dir__


class _PostExecLoader(importlib.abc.Loader):
    def __init__(self, wrapped: Any, hook: Any) -> None:
        self._wrapped = wrapped
        self._hook = hook

    def create_module(self, spec: Any) -> Any:
        return self._wrapped.create_module(spec)

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        self._hook(module)


_BLOCKS_MANIFEST_CACHE: dict[str, Any] | None = None


def _load_blocks_manifest() -> dict[str, Any] | None:
    global _BLOCKS_MANIFEST_CACHE
    if _BLOCKS_MANIFEST_CACHE is not None:
        return _BLOCKS_MANIFEST_CACHE
    manifest_path = _ASSET_PYTHON_DIR / "_blocks_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    _BLOCKS_MANIFEST_CACHE = data
    return data


def _load_priced_blocks() -> frozenset[str] | None:
    data = _load_blocks_manifest()
    if not data:
        return None
    priced = data.get("priced_blocks")
    if not isinstance(priced, list):
        return None
    return frozenset(str(x) for x in priced)


class _LazyBlockCostsDict(collections.abc.MutableMapping):
    """Mapping proxy for ``backend.data.block_cost_config.BLOCK_COSTS``.

    Importing ``block_cost_config`` eagerly pulls in ~35 heavy block modules
    (~70-103 MiB per process) even in services that never price a block run.
    For free blocks absent from the build-time ``priced_blocks`` set and with
    no credential fields, ``get()`` and ``in`` return immediately without
    materializing ``block_cost_config``.
    """

    def __init__(
        self, materialize: Any, priced_blocks: frozenset[str] | None = None
    ) -> None:
        self._materialize = materialize
        self._priced_blocks = priced_blocks
        self._real: dict[Any, Any] | None = None

    def _data(self) -> dict[Any, Any]:
        if self._real is None:
            self._real = self._materialize().BLOCK_COSTS
        return self._real

    def _definitely_unpriced(self, key: object) -> bool:
        if self._real is not None or self._priced_blocks is None:
            return False
        if not isinstance(key, type):
            return False
        ident = f"{key.__module__}:{key.__name__}"
        if ident in self._priced_blocks:
            return False
        try:
            if key().input_schema.get_credentials_fields():
                return False
        except Exception:
            return False
        return True

    def __getitem__(self, key: Any) -> Any:
        if self._definitely_unpriced(key):
            raise KeyError(key)
        return self._data()[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._data()[key] = value

    def __delitem__(self, key: Any) -> None:
        del self._data()[key]

    def __iter__(self) -> Any:
        return iter(self._data())

    def __len__(self) -> int:
        return len(self._data())

    def __contains__(self, key: object) -> bool:
        if self._definitely_unpriced(key):
            return False
        return key in self._data()

    def get(self, key: Any, default: Any = None) -> Any:
        if self._definitely_unpriced(key):
            return default
        return self._data().get(key, default)

    def copy(self) -> dict[Any, Any]:
        return self._data().copy()


class _LazyBlockCostConfigLoader(importlib.abc.Loader):
    """Defer executing ``backend.data.block_cost_config`` until its data is actually read."""

    _BASE_REEXPORTS = frozenset({"BlockCost", "BlockCostType", "TokenRateDisplay"})

    def __init__(self, wrapped: Any, spec: Any) -> None:
        self._wrapped = wrapped
        self._spec = spec

    def create_module(self, spec: Any) -> Any:
        return self._wrapped.create_module(spec)

    def exec_module(self, module: Any) -> None:
        lock = threading.RLock()
        state: dict[str, Any] = {"real": None}

        def _materialize() -> Any:
            if state["real"] is not None:
                return state["real"]
            with lock:
                if state["real"] is not None:
                    return state["real"]
                real_mod = types.ModuleType(module.__name__)
                real_mod.__file__ = getattr(module, "__file__", None)
                real_mod.__package__ = getattr(module, "__package__", None)
                real_mod.__spec__ = self._spec
                self._wrapped.exec_module(real_mod)
                state["real"] = real_mod
                for key, val in real_mod.__dict__.items():
                    if key.startswith("__") and key.endswith("__"):
                        continue
                    module.__dict__[key] = val
                return real_mod

        lazy_costs = _LazyBlockCostsDict(_materialize, _load_priced_blocks())
        module.__dict__["BLOCK_COSTS"] = lazy_costs

        def compute_token_credits(*args: Any, **kwargs: Any) -> Any:
            return _materialize().compute_token_credits(*args, **kwargs)

        module.__dict__["compute_token_credits"] = compute_token_credits

        def __getattr__(name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            if name in self._BASE_REEXPORTS:
                base = importlib.import_module("backend.blocks._base")
                val = getattr(base, name)
                module.__dict__[name] = val
                return val
            real_mod = _materialize()
            if hasattr(real_mod, name):
                return getattr(real_mod, name)
            raise AttributeError(
                f"module {module.__name__!r} has no attribute {name!r}"
            )

        module.__dict__["__getattr__"] = __getattr__


class _LazyBlockRegistry(collections.abc.Mapping):
    """On-demand block registry backed by the build-time ``_blocks_manifest.json``.

    Services that only check ``len(get_blocks())`` during warm-up or look up
    specific blocks by ID import only those block modules instead of all ~460
    block modules (~350 MiB per process). Any full iteration falls back to the
    canonical ``load_all_blocks()`` so ``rest`` and admin/discovery endpoints
    behave identically.
    """

    def __init__(
        self,
        manifest_blocks: dict[str, dict[str, Any]],
        full_loader: Any,
    ) -> None:
        self._manifest = manifest_blocks
        self._full_loader = full_loader
        self._lock = threading.RLock()
        self._loaded: dict[str, type[Any]] = {}
        self._disabled: set[str] = set()
        self._optimized_descriptions: dict[str, str] = {}
        self._all: dict[str, type[Any]] | None = None

    def set_optimized_description(self, block_id: str, description: str) -> None:
        with self._lock:
            self._optimized_descriptions[block_id] = description
            if self._all is not None and block_id in self._all:
                self._all[block_id]._optimized_description = description
            elif block_id in self._loaded:
                self._loaded[block_id]._optimized_description = description

    def _materialize_all(self) -> dict[str, type[Any]]:
        if self._all is not None:
            return self._all
        with self._lock:
            if self._all is None:
                loaded = self._full_loader()
                for block_id, desc in self._optimized_descriptions.items():
                    if block_id in loaded:
                        loaded[block_id]._optimized_description = desc
                self._all = loaded
            return self._all

    def _load_one(self, block_id: str) -> type[Any]:
        if self._all is not None:
            return self._all[block_id]
        cached = self._loaded.get(block_id)
        if cached is not None:
            return cached
        if block_id in self._disabled:
            raise KeyError(block_id)
        entry = self._manifest.get(block_id)
        if entry is None:
            raise KeyError(block_id)

        with self._lock:
            if self._all is not None:
                return self._all[block_id]
            cached = self._loaded.get(block_id)
            if cached is not None:
                return cached
            if block_id in self._disabled:
                raise KeyError(block_id)

            cfg_mod = entry.get("cfg")
            if cfg_mod:
                importlib.import_module(cfg_mod)
            mod = importlib.import_module(entry["m"])
            cls = getattr(mod, entry["c"])

            from backend.blocks._utils import is_block_auth_configured

            if not is_block_auth_configured(cls):
                self._disabled.add(block_id)
                raise KeyError(block_id)

            if cls().input_schema.get_credentials_fields():
                from backend.sdk.cost_integration import sync_all_provider_costs

                sync_all_provider_costs([cls])

            opt_desc = self._optimized_descriptions.get(block_id)
            if opt_desc is not None:
                cls._optimized_description = opt_desc

            self._loaded[block_id] = cls
            return cls

    def __getitem__(self, block_id: str) -> type[Any]:
        return self._load_one(block_id)

    def get(self, block_id: str, default: Any = None) -> Any:
        try:
            return self._load_one(block_id)
        except KeyError:
            return default

    def __contains__(self, block_id: object) -> bool:
        if not isinstance(block_id, str):
            return False
        if self._all is not None:
            return block_id in self._all
        if block_id not in self._manifest or block_id in self._disabled:
            return False
        try:
            self._load_one(block_id)
            return True
        except KeyError:
            return False

    def __len__(self) -> int:
        if self._all is not None:
            return len(self._all)
        return len(self._manifest)

    def __iter__(self) -> Any:
        return iter(self._materialize_all())

    def keys(self) -> Any:
        return self._materialize_all().keys()

    def values(self) -> Any:
        return self._materialize_all().values()

    def items(self) -> Any:
        return self._materialize_all().items()


def _patch_blocks_package(module: Any) -> None:
    manifest = _load_blocks_manifest()
    if not manifest:
        return

    blocks_map = manifest.get("blocks")
    if not isinstance(blocks_map, dict) or not blocks_map:
        return

    original_load_all = module.load_all_blocks
    registry = _LazyBlockRegistry(blocks_map, original_load_all)

    def _lazy_load_all_blocks() -> Any:
        from backend.util.settings import Config

        if Config().enable_example_blocks:
            return original_load_all()
        return registry

    module.load_all_blocks = _lazy_load_all_blocks

    io_ids = tuple(manifest.get("io_ids", ()))
    output_ids = tuple(manifest.get("output_ids", ()))
    webhook_ids = tuple(manifest.get("webhook_ids", ()))

    def _lazy_io_block_ids() -> tuple[str, ...]:
        return io_ids

    def _lazy_output_block_ids() -> tuple[str, ...]:
        return output_ids

    def _lazy_webhook_block_ids() -> list[str]:
        blocks = module.get_blocks()
        return [bid for bid in webhook_ids if bid in blocks]

    module.get_io_block_ids = _lazy_io_block_ids
    module.get_output_block_ids = _lazy_output_block_ids
    module.get_webhook_block_ids = _lazy_webhook_block_ids


_BUILTIN_TYPES: dict[str, Any] = {
    "bool": bool,
    "int": int,
    "float": float,
    "str": str,
    "bytes": bytes,
    "dict": dict,
    "list": list,
    "set": set,
    "tuple": tuple,
    "frozenset": frozenset,
}

_GENERIC_ORIGINS: dict[str, Any] = {
    "builtins.list": list,
    "builtins.set": set,
    "builtins.frozenset": frozenset,
    "builtins.tuple": tuple,
    "builtins.dict": dict,
    "collections.abc.Sequence": collections.abc.Sequence,
    "collections.abc.Mapping": collections.abc.Mapping,
}


def _deserialize_type(spec: dict[str, Any]) -> Any:
    kind = spec["k"]
    if kind == "empty":
        return inspect.Signature.empty
    if kind == "none":
        return type(None)
    if kind == "any":
        return Any
    if kind == "builtin":
        return _BUILTIN_TYPES[spec["n"]]
    if kind == "literal":
        return typing.Literal[tuple(spec["args"])]
    if kind == "union":
        parts = tuple(_deserialize_type(a) for a in spec["args"])
        return typing.Union[parts]
    if kind == "generic":
        origin = _GENERIC_ORIGINS[spec["origin"]]
        args = tuple(_deserialize_type(a) for a in spec["args"])
        return origin[args[0]] if len(args) == 1 else origin[args]
    if kind == "annotated":
        base = _deserialize_type(spec["base"])
        from pydantic import Field

        extras = []
        for item in spec["meta"]:
            if item["k"] == "pydantic_discriminator":
                extras.append(Field(discriminator=item["d"]))
        return typing.Annotated[(base, *extras)]
    if kind == "class":
        mod = importlib.import_module(spec["m"])
        obj: Any = mod
        for part in spec["q"].split("."):
            obj = getattr(obj, part)
        return obj
    raise ValueError(f"unsupported serialized type kind: {kind!r}")


_RPC_MANIFEST_CACHE: dict[str, Any] | None = None
_LAZY_RPC_CLIENT_TYPES: dict[str, type[Any]] = {}
_LAZY_RPC_LOCK = threading.RLock()


def _load_rpc_manifest() -> dict[str, Any]:
    global _RPC_MANIFEST_CACHE
    if _RPC_MANIFEST_CACHE is not None:
        return _RPC_MANIFEST_CACHE
    manifest_path = _ASSET_PYTHON_DIR / "_rpc_clients_manifest.json"
    if not manifest_path.is_file():
        _RPC_MANIFEST_CACHE = {}
        return _RPC_MANIFEST_CACHE
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        _RPC_MANIFEST_CACHE = data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        _RPC_MANIFEST_CACHE = {}
    return _RPC_MANIFEST_CACHE


def _build_lazy_rpc_stub(info: dict[str, Any]) -> Any:
    rpc_name: str = info["rpc"]
    params: list[str] = info["params"]
    ret_type = _deserialize_type(info["ret"])

    if info["async"]:

        async def _stub(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("should be intercepted by DynamicClient.__getattr__")

    else:

        def _stub(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("should be intercepted by DynamicClient.__getattr__")

    _stub.__name__ = rpc_name
    _stub.__qualname__ = rpc_name
    sig_params = [
        inspect.Parameter(p, inspect.Parameter.POSITIONAL_OR_KEYWORD) for p in params
    ]
    _stub.__signature__ = inspect.Signature(sig_params, return_annotation=ret_type)  # type: ignore[attr-defined]
    if ret_type is not inspect.Signature.empty:
        _stub.__annotations__ = {"return": ret_type}
    else:
        _stub.__annotations__ = {}
    return _stub


def _get_lazy_rpc_client_type(client_key: str) -> type[Any] | None:
    cached = _LAZY_RPC_CLIENT_TYPES.get(client_key)
    if cached is not None:
        return cached

    manifest = _load_rpc_manifest()
    entry = manifest.get(client_key)
    if not isinstance(entry, dict):
        return None

    with _LAZY_RPC_LOCK:
        cached = _LAZY_RPC_CLIENT_TYPES.get(client_key)
        if cached is not None:
            return cached

        from backend.util.service import AppService, AppServiceClient
        from backend.util.settings import Config

        service_name: str = entry["service_name"]
        port_attr: str = entry["port_attr"]
        real_module: str = entry["module"]
        real_class_name: str = entry["class_name"]
        methods: dict[str, Any] = entry["methods"]

        @classmethod  # type: ignore[misc]
        def _get_port(cls: Any) -> int:
            return getattr(Config(), port_attr)

        service_stub = type(
            service_name,
            (AppService,),
            {"get_port": _get_port, "run": lambda self: None},
        )

        class _LazyRpcClientMeta(type(AppServiceClient)):  # type: ignore[misc]
            def __getattr__(cls, name: str) -> Any:
                info = methods.get(name)
                if info is None:
                    raise AttributeError(
                        f"type object {cls.__name__!r} has no attribute {name!r}"
                    )
                if info.get("ret") is None:
                    real_cls = getattr(
                        importlib.import_module(real_module), real_class_name
                    )
                    fn = getattr(real_cls, name)
                else:
                    fn = _build_lazy_rpc_stub(info)
                setattr(cls, name, fn)
                return fn

        @classmethod  # type: ignore[misc]
        def _get_service_type(cls: Any) -> type[Any]:
            return service_stub

        client_cls = _LazyRpcClientMeta(
            real_class_name,
            (AppServiceClient,),
            {"get_service_type": _get_service_type},
        )
        _LAZY_RPC_CLIENT_TYPES[client_key] = client_cls
        return client_cls


def _patch_service_clients(module: Any) -> None:
    manifest = _load_rpc_manifest()
    if not manifest:
        return

    from backend.util.cache import thread_cached

    if "DatabaseManagerClient" in manifest:

        @thread_cached
        def get_database_manager_client() -> Any:
            from backend.util.service import get_service_client

            if "backend.data.db_manager" in sys.modules:
                from backend.data.db_manager import DatabaseManagerClient

                return get_service_client(DatabaseManagerClient, request_retry=True)
            client_type = _get_lazy_rpc_client_type("DatabaseManagerClient")
            assert client_type is not None
            return get_service_client(client_type, request_retry=True)

        module.get_database_manager_client = get_database_manager_client

    if "DatabaseManagerAsyncClient" in manifest:

        @thread_cached
        def get_database_manager_async_client(should_retry: bool = True) -> Any:
            from backend.util.service import get_service_client

            if "backend.data.db_manager" in sys.modules:
                from backend.data.db_manager import DatabaseManagerAsyncClient

                return get_service_client(
                    DatabaseManagerAsyncClient, request_retry=should_retry
                )
            client_type = _get_lazy_rpc_client_type("DatabaseManagerAsyncClient")
            assert client_type is not None
            return get_service_client(client_type, request_retry=should_retry)

        module.get_database_manager_async_client = get_database_manager_async_client

    if "SchedulerClient" in manifest:

        @thread_cached
        def get_scheduler_client(should_retry: bool = False) -> Any:
            from backend.util.service import get_service_client

            if "backend.executor.scheduler" in sys.modules:
                from backend.executor.scheduler import SchedulerClient

                return get_service_client(SchedulerClient, request_retry=should_retry)
            client_type = _get_lazy_rpc_client_type("SchedulerClient")
            assert client_type is not None
            return get_service_client(client_type, request_retry=should_retry)

        module.get_scheduler_client = get_scheduler_client

    if "NotificationManagerClient" in manifest:

        @thread_cached
        def get_notification_manager_client() -> Any:
            from backend.util.service import get_service_client

            if "backend.notifications.notifications" in sys.modules:
                from backend.notifications.notifications import (
                    NotificationManagerClient,
                )

                return get_service_client(NotificationManagerClient)
            client_type = _get_lazy_rpc_client_type("NotificationManagerClient")
            assert client_type is not None
            return get_service_client(client_type)

        module.get_notification_manager_client = get_notification_manager_client


class _LazyDeferredPackageLoader(importlib.abc.Loader):
    """Defer executing a heavy package ``__init__.py`` until an attribute on the
    package itself is accessed.

    Importing a submodule (e.g. ``backend.copilot.tools.skills``) only needs the
    package's ``__path__``, not the ~100 sibling tool modules that
    ``backend/copilot/tools/__init__.py`` imports eagerly.
    """

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    def create_module(self, spec: Any) -> Any:
        return self._wrapped.create_module(spec)

    def exec_module(self, module: Any) -> None:
        lock = threading.RLock()
        state: dict[str, bool] = {"loaded": False}

        def _materialize() -> Any:
            if state["loaded"]:
                return module
            with lock:
                if state["loaded"]:
                    return module
                module.__dict__.pop("__getattr__", None)
                self._wrapped.exec_module(module)
                state["loaded"] = True
                return module

        def __getattr__(name: str) -> Any:
            if name.startswith("__") and name.endswith("__") and name != "__all__":
                raise AttributeError(name)
            real_mod = _materialize()
            if name in real_mod.__dict__:
                return real_mod.__dict__[name]
            raise AttributeError(
                f"module {module.__name__!r} has no attribute {name!r}"
            )

        module.__dict__["__getattr__"] = __getattr__


class _LazyCallableModuleLoader(importlib.abc.Loader):
    """Defer executing a module whose top-level imports are heavy optional SDKs.

    Exposes lightweight forwarding wrappers for top-level sync functions, async
    coroutines, async generators, and ``@asynccontextmanager`` functions parsed
    from the source AST so ``from mod import fn`` binds without importing the
    heavy dependencies until a function is actually called. Any non-function
    attribute lookup materializes the real module on demand.
    """

    def __init__(
        self,
        wrapped: Any,
        origin: str,
        noop_async_if_unloaded: frozenset[str] = frozenset(),
    ) -> None:
        self._wrapped = wrapped
        self._origin = origin
        self._noop_async_if_unloaded = noop_async_if_unloaded

    def create_module(self, spec: Any) -> Any:
        return self._wrapped.create_module(spec)

    def exec_module(self, module: Any) -> None:
        lock = threading.RLock()
        state: dict[str, bool] = {"loaded": False}

        def _materialize() -> Any:
            if state["loaded"]:
                return module
            with lock:
                if state["loaded"]:
                    return module
                module.__dict__.pop("__getattr__", None)
                self._wrapped.exec_module(module)
                state["loaded"] = True
                return module

        try:
            tree = ast.parse(Path(self._origin).read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            self._wrapped.exec_module(module)
            return

        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                fn_name = node.name

                def _make_sync(name: str) -> Any:
                    def _wrapper(*args: Any, **kwargs: Any) -> Any:
                        return getattr(_materialize(), name)(*args, **kwargs)

                    _wrapper.__name__ = name
                    _wrapper.__qualname__ = name
                    return _wrapper

                module.__dict__[fn_name] = _make_sync(fn_name)
            elif isinstance(node, ast.AsyncFunctionDef):
                fn_name = node.name
                is_ctx = any(
                    (isinstance(d, ast.Name) and d.id == "asynccontextmanager")
                    or (
                        isinstance(d, ast.Attribute)
                        and d.attr == "asynccontextmanager"
                    )
                    for d in node.decorator_list
                )
                is_gen = any(
                    isinstance(sub, (ast.Yield, ast.YieldFrom))
                    for sub in ast.walk(node)
                )

                if is_ctx:

                    def _make_sync_ctx(name: str) -> Any:
                        def _wrapper(*args: Any, **kwargs: Any) -> Any:
                            return getattr(_materialize(), name)(*args, **kwargs)

                        _wrapper.__name__ = name
                        _wrapper.__qualname__ = name
                        return _wrapper

                    module.__dict__[fn_name] = _make_sync_ctx(fn_name)
                elif is_gen:

                    def _make_async_gen(name: str) -> Any:
                        async def _wrapper(*args: Any, **kwargs: Any) -> Any:
                            async for item in getattr(_materialize(), name)(
                                *args, **kwargs
                            ):
                                yield item

                        _wrapper.__name__ = name
                        _wrapper.__qualname__ = name
                        return _wrapper

                    module.__dict__[fn_name] = _make_async_gen(fn_name)
                elif fn_name in self._noop_async_if_unloaded:

                    def _make_noop_async(name: str) -> Any:
                        async def _wrapper(*args: Any, **kwargs: Any) -> Any:
                            if not state["loaded"]:
                                return None
                            return await getattr(_materialize(), name)(*args, **kwargs)

                        _wrapper.__name__ = name
                        _wrapper.__qualname__ = name
                        return _wrapper

                    module.__dict__[fn_name] = _make_noop_async(fn_name)
                else:

                    def _make_async(name: str) -> Any:
                        async def _wrapper(*args: Any, **kwargs: Any) -> Any:
                            return await getattr(_materialize(), name)(*args, **kwargs)

                        _wrapper.__name__ = name
                        _wrapper.__qualname__ = name
                        return _wrapper

                    module.__dict__[fn_name] = _make_async(fn_name)

        def __getattr__(name: str) -> Any:
            if name.startswith("__") and name.endswith("__") and name != "__all__":
                raise AttributeError(name)
            real_mod = _materialize()
            if name in real_mod.__dict__:
                return real_mod.__dict__[name]
            raise AttributeError(
                f"module {module.__name__!r} has no attribute {name!r}"
            )

        module.__dict__["__getattr__"] = __getattr__


_FILE_CONTENT_PARSER_LOADING = False


class _FileContentParserLoader(importlib.abc.Loader):
    """Defer ``pyarrow`` and ``openpyxl`` imports in ``file_content_parser``.

    ``backend.util.file_content_parser`` imports ``pyarrow`` (~24 MiB) and
    ``openpyxl`` (~5 MiB) at import time solely to populate ``PARSE_EXCEPTIONS``.
    Skip those two optional-exception probes at import time and append the
    exception classes to ``PARSE_EXCEPTIONS`` lazily if a parquet or xlsx file
    is actually parsed at runtime.
    """

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    def create_module(self, spec: Any) -> Any:
        return self._wrapped.create_module(spec)

    def exec_module(self, module: Any) -> None:
        global _FILE_CONTENT_PARSER_LOADING
        _FILE_CONTENT_PARSER_LOADING = True
        try:
            self._wrapped.exec_module(module)
        finally:
            _FILE_CONTENT_PARSER_LOADING = False
        _patch_file_content_parser(module)


def _patch_file_content_parser(module: Any) -> None:
    parsers = getattr(module, "_BINARY_PARSERS", None)
    if not isinstance(parsers, dict):
        return

    def _register_exc(exc_cls: type[BaseException]) -> None:
        current = getattr(module, "PARSE_EXCEPTIONS", ())
        if exc_cls not in current:
            updated = (*current, exc_cls)
            module.PARSE_EXCEPTIONS = updated
            file_ref_mod = sys.modules.get("backend.copilot.sdk.file_ref")
            if file_ref_mod is not None and hasattr(file_ref_mod, "PARSE_EXCEPTIONS"):
                file_ref_mod.PARSE_EXCEPTIONS = updated

    orig_parquet = parsers.get("parquet")
    if callable(orig_parquet):

        def _parquet_wrapper(content: bytes) -> Any:
            try:
                from pyarrow import ArrowException

                _register_exc(ArrowException)
            except ImportError:
                pass
            return orig_parquet(content)

        parsers["parquet"] = _parquet_wrapper

    orig_xlsx = parsers.get("xlsx")
    if callable(orig_xlsx):

        def _xlsx_wrapper(content: bytes) -> Any:
            try:
                from openpyxl.utils.exceptions import InvalidFileException

                _register_exc(InvalidFileException)
            except ImportError:
                pass
            return orig_xlsx(content)

        parsers["xlsx"] = _xlsx_wrapper


class _LazyLangfuseLoader(importlib.abc.Loader):
    """Defer importing the ~335-module ``langfuse`` SDK when Langfuse keys are unset.

    Callers such as ``backend.copilot.service`` and ``backend.util.langfuse_prompts``
    import ``from langfuse import Langfuse`` at module load time but only
    instantiate ``Langfuse(...)`` when both ``LANGFUSE_PUBLIC_KEY`` and
    ``LANGFUSE_SECRET_KEY`` are configured.
    """

    def __init__(self, wrapped: Any, spec: Any) -> None:
        self._wrapped = wrapped
        self._spec = spec

    def create_module(self, spec: Any) -> Any:
        return self._wrapped.create_module(spec)

    def exec_module(self, module: Any) -> None:
        lock = threading.RLock()
        state: dict[str, Any] = {"loaded": False}

        def _materialize() -> Any:
            if state["loaded"]:
                return module
            with lock:
                if state["loaded"]:
                    return module
                module.__dict__.pop("__getattr__", None)
                self._wrapped.exec_module(module)
                state["loaded"] = True
                return module

        class _LazyLangfuse:
            def __new__(cls, *args: Any, **kwargs: Any) -> Any:
                real_cls = _materialize().Langfuse
                return real_cls(*args, **kwargs)

        module.__dict__["Langfuse"] = _LazyLangfuse

        def __getattr__(name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            real_mod = _materialize()
            if name in real_mod.__dict__:
                return real_mod.__dict__[name]
            raise AttributeError(
                f"module {module.__name__!r} has no attribute {name!r}"
            )

        module.__dict__["__getattr__"] = __getattr__


def _patch_batch_executor(module: Any) -> None:
    """Defer ``_bootstrap_callbacks()`` until a pending batch actually exists in Redis.

    Importing ``backend.copilot.dream.batch_callbacks`` at service boot pulls
    ~150 MiB of dream/graphiti modules into ``batch-executor`` even when no
    Anthropic batch jobs are queued.
    """
    orig_bootstrap = getattr(module, "_bootstrap_callbacks", None)
    orig_walk_entry = getattr(module, "_walk_entry", None)
    if not callable(orig_bootstrap) or not callable(orig_walk_entry):
        return

    bootstrapped = False
    lock = threading.RLock()

    def _ensure_bootstrapped() -> None:
        nonlocal bootstrapped
        if bootstrapped:
            return
        with lock:
            if not bootstrapped:
                orig_bootstrap()
                bootstrapped = True

    def _deferred_bootstrap() -> None:
        return None

    async def _walk_entry_with_bootstrap(*args: Any, **kwargs: Any) -> Any:
        _ensure_bootstrapped()
        return await orig_walk_entry(*args, **kwargs)

    module._bootstrap_callbacks = _deferred_bootstrap
    module._walk_entry = _walk_entry_with_bootstrap


_BLOCK_INIT_SUBPROCESS_CODE = (
    "import asyncio, backend.data.block, backend.data.db\n"
    "from backend.integrations.managed_providers import register_all\n"
    "from backend.sdk.registry import AutoRegistry\n"
    "async def _run():\n"
    "    AutoRegistry.patch_integrations()\n"
    "    register_all()\n"
    "    await backend.data.db.connect()\n"
    "    try:\n"
    "        await backend.data.block.initialize_blocks()\n"
    "    finally:\n"
    "        await backend.data.db.disconnect()\n"
    "asyncio.run(_run())\n"
)


def _patch_block_data_module(module: Any) -> None:
    """Isolate startup block-schema DB sync in a short-lived child process.

    ``initialize_blocks()`` iterates every block class once at ``rest`` startup
    to upsert ``AgentBlock`` rows, which otherwise pins ~150-180 MiB of block
    modules and third-party SDKs in the long-lived ``rest`` process. Running the
    sync in a short-lived subprocess returns that memory to the OS while
    keeping the synced rows and ``optimizedDescription`` metadata identical.
    """
    orig_initialize = getattr(module, "initialize_blocks", None)
    if not callable(orig_initialize):
        return

    async def _subprocess_initialize_blocks() -> None:
        if os.environ.get("_AUTOGPT_IN_BLOCK_INIT_SUBPROCESS") == "1":
            await orig_initialize()
            return

        import asyncio

        env = dict(os.environ)
        env["_AUTOGPT_IN_BLOCK_INIT_SUBPROCESS"] = "1"
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                _BLOCK_INIT_SUBPROCESS_CODE,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await proc.communicate()
        except OSError:
            await orig_initialize()
            return

        if proc.returncode != 0:
            logging.getLogger(__name__).warning(
                "block init subprocess exited with %s (%s); falling back in-process",
                proc.returncode,
                stderr.decode("utf-8", errors="replace")[-500:],
            )
            await orig_initialize()
            return

        # Populate AutoRegistry with provider configs (_static_provider_configs
        # and each integration's _config.py) so GET /integrations/providers sees
        # every provider's metadata without importing all ~695 block classes.
        manifest = _load_blocks_manifest()
        if manifest:
            for mod_name in manifest.get("provider_config_modules", ()):
                try:
                    importlib.import_module(mod_name)
                except Exception:
                    logging.getLogger(__name__).warning(
                        "Failed to load provider config module %s",
                        mod_name,
                        exc_info=True,
                    )

        try:
            from backend.blocks import get_blocks
            from prisma.models import AgentBlock

            all_db_blocks = await AgentBlock.prisma().find_many(
                where={"optimizedDescription": {"not": None}},
            )
            if not all_db_blocks:
                return
            block_classes = get_blocks()
            applied = 0
            for db_block in all_db_blocks:
                if not db_block.optimizedDescription:
                    continue
                if isinstance(block_classes, _LazyBlockRegistry):
                    block_classes.set_optimized_description(
                        db_block.id, db_block.optimizedDescription
                    )
                    applied += 1
                elif db_block.id in block_classes:
                    block_classes[db_block.id]._optimized_description = (
                        db_block.optimizedDescription
                    )
                    applied += 1
            if applied:
                logging.getLogger(__name__).info(
                    "Loaded %d optimized block descriptions", applied
                )
        except Exception:
            logging.getLogger(__name__).error(
                "Could not load optimized descriptions", exc_info=True
            )

    module.initialize_blocks = _subprocess_initialize_blocks


def _patch_graph_data_module(module: Any) -> None:
    """Serve ``find_llm_model_fields()`` from the build-time blocks manifest."""
    orig_find = getattr(module, "find_llm_model_fields", None)
    if not callable(orig_find):
        return
    manifest = _load_blocks_manifest()
    if not manifest:
        return
    llm_fields = manifest.get("llm_model_fields")
    if not isinstance(llm_fields, dict):
        return
    cached_fields = {str(k): str(v) for k, v in llm_fields.items()}

    def _manifest_find_llm_model_fields() -> dict[str, str]:
        from backend.util.settings import Config

        if Config().enable_example_blocks:
            return orig_find()
        return dict(cached_fields)

    module.find_llm_model_fields = _manifest_find_llm_model_fields


_LAZY_REEXPORT_PACKAGES = frozenset(
    {
        "backend.executor",
        "graphiti_core",
        "graphiti_core.driver",
        "graphiti_core.utils.maintenance",
        "openai.types",
        "openai.types.chat",
        "openai.types.beta",
        "openai.resources",
        "anthropic.types",
        "anthropic.types.beta",
        "anthropic.resources",
        "groq.types",
        "groq.resources",
    }
)


class _SingleContainerImportOptimizer(importlib.abc.MetaPathFinder):
    """Avoid eager imports that waste memory across every single-container process.

    1. ``backend.executor/__init__.py`` eagerly imports both ``ExecutionManager``
       and ``Scheduler`` whenever any submodule (such as ``batch_executor`` or
       ``cluster_lock``) is imported. Making its re-exports lazy via PEP 562
       keeps each service from loading the other services' dependency trees.
    2. When ``SENTRY_DSN`` is unset, ``sentry_sdk.init(dsn="")`` still loads
       auto-enabling integrations (``sqlalchemy``, ``openai``, ``anthropic``).
       Disable auto-integrations for empty DSNs while preserving normal Sentry
       behavior whenever an operator configures ``SENTRY_DSN``.
    3. ``backend.data.block_cost_config`` eagerly imports ~35 heavy block modules
       just to build ``BLOCK_COSTS``; defer loading until ``BLOCK_COSTS`` is used.
    4. ``backend.blocks`` loads all ~460 block modules on ``get_blocks()``; use
       the build-time manifest to resolve individual block lookups on demand.
    5. ``backend.util.clients`` imports server modules (``db_manager``,
       ``scheduler``, ``notifications``) just to build RPC clients; use the
       build-time RPC manifest to resolve method signatures lazily on first call.
    """

    def __init__(self) -> None:
        self._active: set[str] = set()

    def find_spec(
        self, fullname: str, path: Any = None, target: Any = None
    ) -> Any:
        if fullname in self._active:
            return None

        if fullname in _LAZY_REEXPORT_PACKAGES:
            spec = self._find_underlying(fullname)
            if spec and spec.origin:
                exports = _parse_simple_reexports(Path(spec.origin))
                if exports:
                    spec.loader = _LazyPackageLoader(exports)
            return spec

        if (
            fullname == "sentry_sdk._init_implementation"
            and not os.environ.get("SENTRY_DSN", "").strip()
        ):
            spec = self._find_underlying(fullname)
            if spec and spec.loader:
                spec.loader = _PostExecLoader(spec.loader, _patch_empty_dsn_sentry)
            return spec

        if fullname == "backend.data.block_cost_config":
            spec = self._find_underlying(fullname)
            if spec and spec.loader:
                spec.loader = _LazyBlockCostConfigLoader(spec.loader, spec)
            return spec

        if fullname == "backend.blocks":
            spec = self._find_underlying(fullname)
            if spec and spec.loader:
                spec.loader = _PostExecLoader(spec.loader, _patch_blocks_package)
            return spec

        if fullname == "backend.data.block":
            spec = self._find_underlying(fullname)
            if spec and spec.loader:
                spec.loader = _PostExecLoader(spec.loader, _patch_block_data_module)
            return spec

        if fullname == "backend.data.graph":
            spec = self._find_underlying(fullname)
            if spec and spec.loader:
                spec.loader = _PostExecLoader(spec.loader, _patch_graph_data_module)
            return spec

        if fullname == "backend.util.clients":
            spec = self._find_underlying(fullname)
            if spec and spec.loader:
                spec.loader = _PostExecLoader(spec.loader, _patch_service_clients)
            return spec

        if fullname in ("backend.copilot.tools", "backend.api.features.store.image_gen"):
            spec = self._find_underlying(fullname)
            if spec and spec.loader:
                spec.loader = _LazyDeferredPackageLoader(spec.loader)
            return spec

        if fullname == "backend.util.cloud_storage":
            spec = self._find_underlying(fullname)
            if spec and spec.loader and spec.origin:
                spec.loader = _LazyCallableModuleLoader(
                    spec.loader,
                    spec.origin,
                    noop_async_if_unloaded=frozenset(
                        {"shutdown_cloud_storage_handler"}
                    ),
                )
            return spec

        if fullname == "backend.util.gcs_utils":
            spec = self._find_underlying(fullname)
            if spec and spec.loader and spec.origin:
                spec.loader = _LazyCallableModuleLoader(spec.loader, spec.origin)
            return spec

        if fullname == "backend.util.file_content_parser":
            spec = self._find_underlying(fullname)
            if spec and spec.loader:
                spec.loader = _FileContentParserLoader(spec.loader)
            return spec

        if fullname == "backend.executor.batch_executor":
            spec = self._find_underlying(fullname)
            if spec and spec.loader:
                spec.loader = _PostExecLoader(spec.loader, _patch_batch_executor)
            return spec

        if (
            fullname == "langfuse"
            and not (
                os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
                and os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
            )
        ):
            spec = self._find_underlying(fullname)
            if spec and spec.loader:
                spec.loader = _LazyLangfuseLoader(spec.loader, spec)
            return spec

        return None

    def _find_underlying(self, fullname: str) -> Any:
        self._active.add(fullname)
        try:
            return importlib.util.find_spec(fullname)
        finally:
            self._active.discard(fullname)


def _patch_empty_dsn_sentry(module: Any) -> None:
    original_init = getattr(module, "init", None)
    if not callable(original_init):
        return

    def _init(dsn: Any = None, *args: Any, **kwargs: Any) -> Any:
        if not dsn and not kwargs.get("dsn"):
            return original_init(
                dsn="",
                default_integrations=False,
                auto_enabling_integrations=False,
            )
        return original_init(dsn, *args, **kwargs)

    module.init = _init


_NEO4J_SKIP_OPTIONAL = frozenset({"numpy", "pandas", "pyarrow"})
_FILE_PARSER_SKIP_OPTIONAL = frozenset({"pyarrow", "openpyxl", "openpyxl.utils.exceptions"})


def _install_neo4j_optional_deps_guard() -> None:
    """Skip neo4j's eager optional ``pandas``/``pyarrow`` import (~70-95 MiB)
    and ``file_content_parser``'s import-time ``pyarrow``/``openpyxl`` probes.

    ``graphiti-core`` imports ``neo4j`` even though this image uses FalkorDB.
    Direct imports of ``pandas``, ``pyarrow``, or ``openpyxl`` anywhere else
    (including when parsing parquet/xlsx files at runtime) are unaffected.
    """
    original_import = builtins.__import__
    if getattr(original_import, "_autogpt_neo4j_guarded", False):
        return

    def _guarded_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        if level == 0 and isinstance(globals, dict):
            caller = str(globals.get("__name__", ""))
            if name in _NEO4J_SKIP_OPTIONAL and caller.startswith("neo4j."):
                raise ImportError(
                    f"single-container skips neo4j optional {name!r} import"
                )
            if (
                _FILE_CONTENT_PARSER_LOADING
                and name in _FILE_PARSER_SKIP_OPTIONAL
                and caller == "backend.util.file_content_parser"
            ):
                raise ImportError(
                    f"single-container defers optional {name!r} import"
                )
        return original_import(name, globals, locals, fromlist, level)

    _guarded_import._autogpt_neo4j_guarded = True  # type: ignore[attr-defined]
    builtins.__import__ = _guarded_import


def _malloc_trim() -> None:
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _install_malloc_trim_on_freeze() -> None:
    """Return freed startup heap pages to the OS after ``gc.freeze()``."""
    original_freeze = gc.freeze
    if getattr(original_freeze, "_autogpt_trims_malloc", False):
        return

    def _freeze_and_trim() -> None:
        original_freeze()
        _malloc_trim()

    _freeze_and_trim._autogpt_trims_malloc = True  # type: ignore[attr-defined]
    gc.freeze = _freeze_and_trim


if not any(
    isinstance(finder, _SingleContainerImportOptimizer) for finder in sys.meta_path
):
    sys.meta_path.insert(0, _SingleContainerImportOptimizer())

_install_neo4j_optional_deps_guard()
_install_malloc_trim_on_freeze()
