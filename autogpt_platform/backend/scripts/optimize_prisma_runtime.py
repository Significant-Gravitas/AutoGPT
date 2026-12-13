#!/usr/bin/env python3
"""Shrink the generated Prisma Python client's import-time memory footprint.

With ``recursive_type_depth = -1`` in ``schema.prisma``, ``prisma-client-py``
generates large eager modules that every backend Python process pays for at
import time:

1. ``prisma/types.py`` (~14 MB, ~48k static ``TypedDict`` definitions) is
   evaluated eagerly at import time even though ``TypedDict``'s runtime
   behavior is ``dict`` and ``gen-prisma-stub`` already emits ``types.pyi``
   for static type checking.
2. ``prisma/actions.py`` (~3.9 MB) is loaded eagerly by ``prisma.client`` even
   in services that never execute a Prisma query.
3. ``prisma/models.py`` (~960 KiB) calls ``model_rebuild()`` on all ~118
   mutually-recursive models at import time, even though Pydantic v2 builds
   each model's validator lazily on first use.

Run right after ``prisma generate && gen-prisma-stub`` during backend image
builds (``poetry run optimize-prisma-runtime``). Idempotent and pure stdlib,
so it works identically across Linux (amd64/arm64), macOS, and Windows.
"""

from __future__ import annotations

import ast
import base64
import sys
import zlib
from pathlib import Path

MARKER = "# optimized-prisma-runtime"


def _is_typeddict_class(node: ast.stmt) -> bool:
    if not isinstance(node, ast.ClassDef):
        return False
    return any(
        isinstance(base, ast.Name) and base.id == "TypedDict" for base in node.bases
    )


def _is_typeddict_call(node: ast.stmt) -> bool:
    if (
        not isinstance(node, ast.Assign)
        or len(node.targets) != 1
        or not isinstance(node.targets[0], ast.Name)
    ):
        return False
    return (
        isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "TypedDict"
    )


def _references_any(node: ast.AST, names: set[str]) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and child.id in names:
            return True
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            ref = child.value.removeprefix("types.")
            if ref in names:
                return True
    return False


def optimize_types(prisma_dir: Path) -> int:
    """Keep all non-TypedDict definitions in ``prisma/types.py`` and serve stripped
    TypedDict names lazily as ``dict`` via PEP 562 ``__getattr__``."""
    types_path = prisma_dir / "types.py"
    source = types_path.read_text(encoding="utf-8")
    if MARKER in source:
        return 0

    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)

    stripped_names: set[str] = set()
    for node in tree.body:
        if _is_typeddict_class(node):
            assert isinstance(node, ast.ClassDef)
            stripped_names.add(node.name)
        elif _is_typeddict_call(node):
            assert isinstance(node, ast.Assign) and isinstance(
                node.targets[0], ast.Name
            )
            stripped_names.add(node.targets[0].id)

    # Transitively strip TypedDict subclasses and type aliases referencing stripped TypedDicts.
    changed = True
    while changed:
        changed = False
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name not in stripped_names:
                if any(
                    isinstance(base, ast.Name) and base.id in stripped_names
                    for base in node.bases
                ):
                    stripped_names.add(node.name)
                    changed = True
            elif (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                target_name = node.targets[0].id
                if target_name not in stripped_names and _references_any(
                    node.value, stripped_names
                ):
                    stripped_names.add(target_name)
                    changed = True

    kept_chunks: list[str] = [f"{MARKER}\n"]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in stripped_names:
            continue
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in stripped_names
        ):
            continue
        assert node.lineno is not None and node.end_lineno is not None
        kept_chunks.append("".join(lines[node.lineno - 1 : node.end_lineno]))

    payload = base64.b64encode(
        zlib.compress("\n".join(sorted(stripped_names)).encode("ascii"), level=9)
    ).decode("ascii")

    kept_chunks.append(
        "\n"
        "import base64 as _b64\n"
        "import zlib as _zlib\n"
        f"_LAZY_TYPED_DICTS_BLOB = {payload!r}\n"
        "_LAZY_TYPED_DICTS = None\n"
        "\n"
        "\n"
        "def __getattr__(name):\n"
        "    global _LAZY_TYPED_DICTS\n"
        "    if _LAZY_TYPED_DICTS is None:\n"
        "        _LAZY_TYPED_DICTS = frozenset(\n"
        "            _zlib.decompress(_b64.b64decode(_LAZY_TYPED_DICTS_BLOB))\n"
        "            .decode('ascii')\n"
        "            .splitlines()\n"
        "        )\n"
        "    if name in _LAZY_TYPED_DICTS:\n"
        "        globals()[name] = dict\n"
        "        return dict\n"
        "    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')\n"
    )

    new_source = "\n".join(kept_chunks)
    ast.parse(new_source)
    types_path.write_text(new_source, encoding="utf-8")
    return len(stripped_names)


def optimize_actions(prisma_dir: Path) -> bool:
    """Defer loading the ~3.9 MB ``prisma/actions.py`` until a Prisma query is actually invoked."""
    actions_path = prisma_dir / "actions.py"
    impl_path = prisma_dir / "_actions_impl.py"
    if impl_path.exists():
        return False
    source = actions_path.read_text(encoding="utf-8")
    if MARKER in source:
        return False

    actions_path.rename(impl_path)
    proxy_source = f'''{MARKER}
"""Lazy proxy for generated Prisma model actions."""

from __future__ import annotations

from typing import Any

_impl = None


def _load_impl():
    global _impl
    if _impl is None:
        from . import _actions_impl

        _impl = _actions_impl
    return _impl


class _LazyActionInstance:
    __slots__ = ("_name", "_model_param", "_args", "_kwargs", "_real")

    def __init__(
        self,
        name: str,
        model_param: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        self._name = name
        self._model_param = model_param
        self._args = args
        self._kwargs = kwargs
        self._real = None

    def _materialize(self) -> Any:
        if self._real is None:
            cls = getattr(_load_impl(), self._name)
            if self._model_param is not None:
                cls = cls[self._model_param]
            self._real = cls(*self._args, **self._kwargs)
            # Replace the proxy attribute on the Prisma client instance so subsequent
            # queries incur zero proxy overhead.
            if self._args:
                client = self._args[0]
                client_dict = getattr(client, "__dict__", None)
                if isinstance(client_dict, dict):
                    for key, value in client_dict.items():
                        if value is self:
                            client_dict[key] = self._real
                            break
                else:
                    replaced = False
                    for cls_in_mro in type(client).__mro__:
                        slots = getattr(cls_in_mro, "__slots__", ())
                        if isinstance(slots, str):
                            slots = (slots,)
                        for slot in slots:
                            try:
                                current = object.__getattribute__(client, slot)
                            except AttributeError:
                                continue
                            if current is self:
                                setattr(client, slot, self._real)
                                replaced = True
                                break
                        if replaced:
                            break
        return self._real

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._materialize(), attr)


class _LazyActionClass:
    __slots__ = ("_name", "_model_param")

    def __init__(self, name: str, model_param: Any = None) -> None:
        self._name = name
        self._model_param = model_param

    def __getitem__(self, model_param: Any) -> _LazyActionClass:
        return _LazyActionClass(self._name, model_param)

    def __call__(self, *args: Any, **kwargs: Any) -> _LazyActionInstance:
        return _LazyActionInstance(self._name, self._model_param, args, kwargs)

    def __getattr__(self, attr: str) -> Any:
        cls = getattr(_load_impl(), self._name)
        if self._model_param is not None:
            cls = cls[self._model_param]
        return getattr(cls, attr)


_proxies: dict[str, _LazyActionClass] = {{}}


def __getattr__(name: str) -> Any:
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)
    if name.endswith("Actions"):
        proxy = _proxies.get(name)
        if proxy is None:
            proxy = _LazyActionClass(name)
            _proxies[name] = proxy
        return proxy
    value = getattr(_load_impl(), name)
    globals()[name] = value
    return value
'''
    ast.parse(proxy_source)
    actions_path.write_text(proxy_source, encoding="utf-8")
    return True


def optimize_models(prisma_dir: Path) -> int:
    """Convert ``prisma/models.py`` into a lazy per-model package ``prisma/models/``
    and drop eager ``model_rebuild()`` calls.

    Each model lives in ``prisma/models/_m_<Model>.py`` so:
    1. Importing ``prisma.models`` constructs zero models until accessed via PEP 562
       ``__getattr__``.
    2. Each model's ``__module__`` is ``prisma.models._m_<Model>`` — preserving
       ``"prisma.models" in cls.__module__`` checks AND giving Pydantic v2's
       on-demand ``model_rebuild`` access to the module's full annotation
       namespace (``models``, ``enums``, ``fields``, ``types``, ``datetime``, ...).
    3. The ``_m_`` filename prefix avoids any attribute collision between the
       submodule and the exported model class on ``prisma.models``.
    """
    models_path = prisma_dir / "models.py"
    models_pkg = prisma_dir / "models"
    if models_pkg.is_dir() and (models_pkg / "__init__.py").is_file():
        return 0
    if not models_path.is_file():
        return 0
    source = models_path.read_text(encoding="utf-8")
    if MARKER in source:
        return 0

    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)

    header_chunks: list[str] = []
    model_chunks: dict[str, list[str]] = {}
    helper_to_model: dict[str, str] = {}
    removed_rebuilds = 0
    seen_first_class = False

    for node in tree.body:
        assert node.lineno is not None and node.end_lineno is not None
        chunk = "".join(lines[node.lineno - 1 : node.end_lineno])
        stripped = chunk.strip()
        if stripped.startswith("model_rebuild(") and stripped.endswith(")"):
            removed_rebuilds += 1
            continue

        if isinstance(node, ast.ClassDef):
            seen_first_class = True
            model_chunks.setdefault(node.name, []).append(chunk)
            continue

        if not seen_first_class:
            header_chunks.append(chunk)
            continue

        # Pair per-model partial metadata assignments (`_<Model>_relational_fields`,
        # `_<Model>_fields`) with their owning model file.
        target_name: str | None = None
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            target_name = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id

        if target_name and target_name.startswith("_"):
            for suffix in ("_relational_fields", "_fields"):
                if target_name.endswith(suffix):
                    owner = target_name[1 : -len(suffix)]
                    if owner in model_chunks:
                        model_chunks[owner].append(chunk)
                        helper_to_model[target_name] = owner
                        target_name = None
                        break
            if target_name is None:
                continue

        # Skip trailing `from . import models, actions` (imported per-module below).
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module is None:
            continue

        # Preserve any unexpected top-level helpers in `_common.py` rather than dropping them.
        header_chunks.append(chunk)

    if not model_chunks:
        return removed_rebuilds

    models_pkg.mkdir(exist_ok=True)

    # Adjust relative imports from `from .` to `from ..` inside `prisma/models/_common.py`.
    common_source = "".join(header_chunks)
    common_source = (
        common_source.replace("from . import ", "from .. import ")
        .replace("from ._types ", "from .._types ")
        .replace("from ._compat ", "from .._compat ")
        .replace("from ._builder ", "from .._builder ")
        .replace("from .generator ", "from ..generator ")
    )
    common_source = (
        f"{MARKER}\n" + common_source + "\nfrom . import log, _created_partial_types\n"
    )
    ast.parse(common_source)
    (models_pkg / "_common.py").write_text(common_source, encoding="utf-8")

    for model_name, chunks in model_chunks.items():
        mod_source = (
            f"{MARKER}\n"
            "from ._common import *  # noqa: F401, F403\n"
            "from ._common import _bool, _int, _float, _str, _created_partial_types\n\n"
            + "\n".join(chunks)
            + "\nfrom .. import models, actions\n"
        )
        ast.parse(mod_source)
        (models_pkg / f"_m_{model_name}.py").write_text(mod_source, encoding="utf-8")

    model_names = sorted(model_chunks)
    proxy_source = (
        f"{MARKER}\n"
        '"""Lazy per-model loader for generated Prisma models."""\n\n'
        "from __future__ import annotations\n\n"
        "import importlib as _importlib\n"
        "import logging as _logging\n"
        "from typing import Any, Set\n\n"
        "log: _logging.Logger = _logging.getLogger(__name__)\n"
        "_created_partial_types: Set[str] = set()\n\n"
        f"_MODEL_NAMES = frozenset({model_names!r})\n"
        f"_HELPER_TO_MODEL = {helper_to_model!r}\n\n\n"
        "def _load_model_module(model_name: str) -> Any:\n"
        "    try:\n"
        "        return _importlib.import_module(f'._m_{model_name}', __name__)\n"
        "    except AttributeError as exc:\n"
        "        raise RuntimeError(f'failed to load prisma model {model_name}: {exc}') from exc\n\n\n"
        "def __getattr__(name: str) -> Any:\n"
        "    if name.startswith('__') and name.endswith('__'):\n"
        "        raise AttributeError(name)\n"
        "    if name in _MODEL_NAMES:\n"
        "        mod = _load_model_module(name)\n"
        "        value = getattr(mod, name)\n"
        "        globals()[name] = value\n"
        "        return value\n"
        "    owner = _HELPER_TO_MODEL.get(name)\n"
        "    if owner is not None:\n"
        "        mod = _load_model_module(owner)\n"
        "        value = getattr(mod, name)\n"
        "        globals()[name] = value\n"
        "        return value\n"
        "    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')\n\n\n"
        "def __dir__() -> list[str]:\n"
        "    return sorted(set(globals()) | set(_MODEL_NAMES))\n"
    )
    ast.parse(proxy_source)
    (models_pkg / "__init__.py").write_text(proxy_source, encoding="utf-8")
    models_path.unlink()
    return removed_rebuilds


def optimize_client(prisma_dir: Path) -> int:
    """Defer ``Prisma.__init__`` model-action bindings so ``Prisma()`` loads zero models."""
    client_path = prisma_dir / "client.py"
    source = client_path.read_text(encoding="utf-8")
    if MARKER in source:
        return 0

    import re

    pattern = re.compile(
        r"^        self\.([A-Za-z0-9_]+) = actions\.([A-Za-z0-9_]+)\[models\.([A-Za-z0-9_]+)\]\(self, models\.\3\)\n$",
        re.MULTILINE,
    )
    bindings: dict[str, tuple[str, str]] = {}
    out_lines: list[str] = [f"{MARKER}\n"]
    for line in source.splitlines(keepends=True):
        m = pattern.match(line)
        if m:
            bindings[m.group(1)] = (m.group(2), m.group(3))
            continue
        out_lines.append(line)

    if not bindings:
        return 0

    new_source = "".join(out_lines)
    # Attach lazy __getattr__ on Prisma right after `Client = Prisma` (or end of file).
    hook_code = (
        f"\n_PRISMA_MODEL_ACTIONS = {bindings!r}\n\n"
        "def _prisma_getattr(self, name: str):\n"
        "    spec = _PRISMA_MODEL_ACTIONS.get(name)\n"
        "    if spec is not None:\n"
        "        action_name, model_name = spec\n"
        "        model_cls = getattr(models, model_name)\n"
        "        action_cls = getattr(actions, action_name)\n"
        "        instance = action_cls[model_cls](self, model_cls)\n"
        "        setattr(self, name, instance)\n"
        "        return instance\n"
        "    raise AttributeError(f'{type(self).__name__!r} object has no attribute {name!r}')\n\n"
        "Prisma.__getattr__ = _prisma_getattr  # type: ignore[attr-defined]\n"
    )
    new_source += hook_code
    ast.parse(new_source)
    client_path.write_text(new_source, encoding="utf-8")
    return len(bindings)


def optimize_init(prisma_dir: Path) -> bool:
    """Defer ``prisma.client``/``prisma.models``/``prisma.types`` imports in ``prisma/__init__.py``.

    Services that only import ``prisma.enums`` or ``prisma.errors`` then skip
    loading the generated client, models, and httpx altogether.
    """
    init_path = prisma_dir / "__init__.py"
    source = init_path.read_text(encoding="utf-8")
    if MARKER in source:
        return False

    old_block = (
        "try:\n"
        "    from .client import *  # noqa: I001, TID251\n"
        "    from .fields import *  # noqa: TID251\n"
        "    from . import (\n"
        "        bases as bases,  # noqa: TID251\n"
        "        types as types,  # noqa: TID251\n"
        "        models as models,  # noqa: TID251\n"
        "        partials as partials,  # noqa: TID251\n"
        "    )\n"
    )
    if old_block not in source:
        return False

    new_block = (
        "import importlib as _importlib\n"
        "_LAZY_SUBMODULES = frozenset({'bases', 'types', 'models', 'partials', 'client', 'fields', 'actions', 'enums'})\n"
        "_LAZY_FROM_FIELDS = frozenset({'Json', 'Base64'})\n"
        "_LAZY_FROM_CLIENT = frozenset({\n"
        "    'Prisma', 'Client', 'Batch', 'register', 'get_client', 'load_env',\n"
        "    'HttpConfig', 'DatasourceOverride', 'MODEL_MAPPING',\n"
        "})\n"
        "def __getattr__(name: str):\n"
        "    if name.startswith('__') and name.endswith('__'):\n"
        "        raise AttributeError(name)\n"
        "    if name in _LAZY_SUBMODULES:\n"
        "        val = _importlib.import_module(f'.{name}', __name__)\n"
        "        globals()[name] = val\n"
        "        return val\n"
        "    if name in _LAZY_FROM_FIELDS:\n"
        "        mod = _importlib.import_module('.fields', __name__)\n"
        "        val = getattr(mod, name)\n"
        "        globals()[name] = val\n"
        "        return val\n"
        "    if name in _LAZY_FROM_CLIENT or name.endswith('BatchActions'):\n"
        "        mod = _importlib.import_module('.client', __name__)\n"
        "        if hasattr(mod, name):\n"
        "            val = getattr(mod, name)\n"
        "            globals()[name] = val\n"
        "            return val\n"
        "    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')\n"
        "if False:\n"
        "    pass\n"
    )
    # Replace the entire `try: ... except ModuleNotFoundError: ...` block cleanly.
    idx = source.index(old_block)
    new_source = f"{MARKER}\n" + source[:idx] + new_block
    ast.parse(new_source)
    init_path.write_text(new_source, encoding="utf-8")
    return True


def optimize_builder(prisma_dir: Path) -> bool:
    """Allow ``prisma._builder`` to resolve relational fields without eager ``model_rebuild()``.

    With eager ``model_rebuild()`` removed from ``prisma/models.py``, relational
    annotations stay as ``ForwardRef`` objects until a model is first validated.
    ``get_default_fields`` can skip known relational fields directly via
    ``self.relational_field_mappings``, and ``_prisma_model_for_field`` resolves
    ``ForwardRef`` targets on demand against ``prisma.models`` / ``prisma.partials``.
    """
    builder_path = prisma_dir / "_builder.py"
    source = builder_path.read_text(encoding="utf-8")
    if MARKER in source:
        return False

    old_default = (
        "        return [\n"
        "            field\n"
        "            for field, info in model_fields(model).items()\n"
        "            if not _field_is_prisma_model(info, name=field, parent=model)\n"
        "        ]"
    )
    new_default = (
        "        relational_fields = self.relational_field_mappings.get(name, ())\n"
        "        return [\n"
        "            field\n"
        "            for field, info in model_fields(model).items()\n"
        "            if field not in relational_fields\n"
        "            and not _field_is_prisma_model(info, name=field, parent=model)\n"
        "        ]"
    )
    if old_default not in source:
        raise RuntimeError(
            "prisma._builder.QueryBuilder.get_default_fields did not match expected pattern"
        )

    old_loop = (
        "    for type_ in types:\n"
        "        if isinstance(type_, ForwardRef):\n"
        "            raise RuntimeError(\n"
        "                f'Encountered forward reference for {cls_name}.{name}; Forward references must be evaluated using {cls_name}.update_forward_refs()'\n"
        "            )\n"
        "\n"
        "        if is_list_type(type_) and type_ is not None:\n"
        "            type_ = get_args(type_)[0]\n"
        "\n"
        "        if hasattr(type_, '__prisma_model__'):\n"
        "            return type_"
    )
    new_loop = (
        "    for type_ in types:\n"
        "        if is_list_type(type_) and type_ is not None:\n"
        "            type_ = get_args(type_)[0]\n"
        "\n"
        "        if isinstance(type_, ForwardRef):\n"
        "            ref_name = type_.__forward_arg__\n"
        "            from . import models as _prisma_models, partials as _prisma_partials\n"
        "            if ref_name.startswith('models.'):\n"
        "                resolved = getattr(_prisma_models, ref_name.removeprefix('models.'), None)\n"
        "            elif ref_name.startswith('partials.'):\n"
        "                resolved = getattr(_prisma_partials, ref_name.removeprefix('partials.'), None)\n"
        "            else:\n"
        "                resolved = getattr(_prisma_models, ref_name, None) or getattr(_prisma_partials, ref_name, None)\n"
        "            if resolved is not None:\n"
        "                type_ = resolved\n"
        "            else:\n"
        "                raise RuntimeError(\n"
        "                    f'Encountered forward reference for {cls_name}.{name}; Forward references must be evaluated using {cls_name}.update_forward_refs()'\n"
        "                )\n"
        "\n"
        "        if hasattr(type_, '__prisma_model__'):\n"
        "            return type_"
    )
    if old_loop not in source:
        raise RuntimeError(
            "prisma._builder._prisma_model_for_field did not match expected pattern"
        )

    new_source = f"{MARKER}\n" + source.replace(old_default, new_default, 1).replace(
        old_loop, new_loop, 1
    )
    ast.parse(new_source)
    builder_path.write_text(new_source, encoding="utf-8")
    return True


def optimize_prisma_package(prisma_dir: Path) -> tuple[int, bool, int, bool, int, bool]:
    stripped_types = optimize_types(prisma_dir)
    lazied_actions = optimize_actions(prisma_dir)
    deferred_rebuilds = optimize_models(prisma_dir)
    patched_builder = optimize_builder(prisma_dir)
    lazied_client = optimize_client(prisma_dir)
    lazied_init = optimize_init(prisma_dir)
    return (
        stripped_types,
        lazied_actions,
        deferred_rebuilds,
        patched_builder,
        lazied_client,
        lazied_init,
    )


def main() -> int:
    if len(sys.argv) > 1:
        prisma_dir = Path(sys.argv[1])
    else:
        import importlib.util

        spec = importlib.util.find_spec("prisma")
        if spec is None or not spec.submodule_search_locations:
            raise SystemExit("could not locate installed prisma package")
        prisma_dir = Path(next(iter(spec.submodule_search_locations)))

    (
        stripped_types,
        lazied_actions,
        deferred_rebuilds,
        patched_builder,
        lazied_client,
        lazied_init,
    ) = optimize_prisma_package(prisma_dir)
    print(
        f"optimized {prisma_dir}: stripped {stripped_types} TypedDicts, "
        f"lazy_actions={lazied_actions}, deferred {deferred_rebuilds} model_rebuild calls, "
        f"patched_builder={patched_builder}, lazy_client_models={lazied_client}, "
        f"lazy_init={lazied_init}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
