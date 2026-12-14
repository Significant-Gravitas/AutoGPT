"""Unit tests for scripts.optimize_prisma_runtime."""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import stat
import sys
import types
from pathlib import Path
from typing import Any, ForwardRef
from unittest.mock import patch

import pytest

from scripts import optimize_prisma_runtime


def _cleanup_modules(prefix: str) -> None:
    for key in list(sys.modules):
        if key == prefix or key.startswith(f"{prefix}."):
            sys.modules.pop(key, None)


def test_optimize_types_strips_typeddicts_and_keeps_literals(tmp_path: Path) -> None:
    prisma_dir = tmp_path / "prisma_types_case"
    prisma_dir.mkdir()
    (prisma_dir / "__init__.py").write_text("", encoding="utf-8")
    (prisma_dir / "types.py").write_text(
        "from typing import Literal, TypedDict, Union\n"
        "Serializable = Union[int, str]\n"
        "UserScalarFieldKeys = Literal['id', 'email']\n"
        "class UserWhereInput(TypedDict, total=False):\n"
        "    id: str\n"
        "UserCreateInput = TypedDict('UserCreateInput', {'id': str}, total=False)\n",
        encoding="utf-8",
    )

    stripped = optimize_prisma_runtime.optimize_types(prisma_dir)
    assert stripped == 2
    assert optimize_prisma_runtime.optimize_types(prisma_dir) == 0

    sys.path.insert(0, str(tmp_path))
    try:
        mod = importlib.import_module("prisma_types_case.types")
        assert mod.UserCreateInput is dict
        assert mod.UserCreateInput(id="u1") == {"id": "u1"}
        assert mod.UserWhereInput(id="u2") == {"id": "u2"}
        assert mod.UserScalarFieldKeys is not dict
        with pytest.raises(AttributeError):
            _ = mod.DoesNotExist
    finally:
        sys.path.remove(str(tmp_path))
        _cleanup_modules("prisma_types_case")


def test_optimize_actions_defers_impl_import_and_replaces_slotted_subclass(
    tmp_path: Path,
) -> None:
    prisma_dir = tmp_path / "prisma_actions_case"
    prisma_dir.mkdir()
    (prisma_dir / "__init__.py").write_text("", encoding="utf-8")
    (prisma_dir / "actions.py").write_text(
        "class UserActions:\n"
        "    marker = 'real'\n"
        "    def __class_getitem__(cls, model):\n"
        "        return cls\n"
        "    def __init__(self, client, model):\n"
        "        self.client = client\n"
        "        self.model = model\n"
        "    def find_first(self):\n"
        "        return (self.client, self.model)\n",
        encoding="utf-8",
    )

    assert optimize_prisma_runtime.optimize_actions(prisma_dir) is True
    assert optimize_prisma_runtime.optimize_actions(prisma_dir) is False
    assert (prisma_dir / "_actions_impl.py").exists()

    sys.path.insert(0, str(tmp_path))
    try:
        mod = importlib.import_module("prisma_actions_case.actions")
        assert "prisma_actions_case._actions_impl" not in sys.modules

        class _SlottedBase:
            __slots__ = ("user",)

            def __init__(self) -> None:
                self.user: Any = None

        class _DictSubclass(_SlottedBase):
            """Mirrors _ThreadBoundPrisma: slotted Prisma base with a __dict__ subclass."""

            extra: str

        client = _DictSubclass()
        client.extra = "in-dict"
        client.user = mod.UserActions["UserModel"](client, "UserModel")
        # Constructing the lazy action wrapper does not import _actions_impl.
        assert "prisma_actions_case._actions_impl" not in sys.modules

        # First real query materializes _actions_impl and replaces the slot in place.
        assert client.user.find_first() == (client, "UserModel")
        assert "prisma_actions_case._actions_impl" in sys.modules
        assert type(client.user).__name__ == "UserActions"
        assert mod.UserActions.marker == "real"

        # Subsequent constructions after _impl is loaded return real instances directly.
        direct = mod.UserActions["UserModel"](client, "UserModel")
        assert type(direct).__name__ == "UserActions"
    finally:
        sys.path.remove(str(tmp_path))
        _cleanup_modules("prisma_actions_case")


def test_lazy_action_class_forwards_setattr_and_delattr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prisma_dir = tmp_path / "prisma_actions_patch_case"
    prisma_dir.mkdir()
    (prisma_dir / "__init__.py").write_text("", encoding="utf-8")
    (prisma_dir / "actions.py").write_text(
        "class UserActions:\n"
        "    def __class_getitem__(cls, model):\n"
        "        return cls\n"
        "    def __init__(self, client, model):\n"
        "        self.client = client\n"
        "        self.model = model\n"
        "    def upsert(self):\n"
        "        return 'orig'\n",
        encoding="utf-8",
    )
    assert optimize_prisma_runtime.optimize_actions(prisma_dir) is True

    sys.path.insert(0, str(tmp_path))
    try:
        actions_mod = importlib.import_module("prisma_actions_patch_case.actions")
        # Bind proxy before _actions_impl is loaded (mirrors `from prisma.actions import ...`).
        user_actions_proxy = actions_mod.UserActions
        assert "prisma_actions_patch_case._actions_impl" not in sys.modules

        monkeypatch.setattr(user_actions_proxy, "upsert", lambda self: "patched")
        inst = actions_mod.UserActions["User"](None, "User")
        assert inst.upsert() == "patched"

        user_actions_proxy.custom_flag = True
        assert user_actions_proxy.custom_flag is True
        del user_actions_proxy.custom_flag
        assert not hasattr(user_actions_proxy, "custom_flag")

        monkeypatch.undo()
        assert inst.upsert() == "orig"
    finally:
        sys.path.remove(str(tmp_path))
        _cleanup_modules("prisma_actions_patch_case")


def test_optimize_actions_handles_regeneration_and_atomic_publish_failure(
    tmp_path: Path,
) -> None:
    prisma_dir = tmp_path / "prisma_actions_regen_case"
    prisma_dir.mkdir()
    (prisma_dir / "__init__.py").write_text("", encoding="utf-8")
    v1_source = (
        "class UserActions:\n"
        "    version = 'v1'\n"
        "    def __class_getitem__(cls, model):\n"
        "        return cls\n"
    )
    (prisma_dir / "actions.py").write_text(v1_source, encoding="utf-8")
    assert optimize_prisma_runtime.optimize_actions(prisma_dir) is True

    # Simulate `prisma generate` rewriting actions.py while leaving _actions_impl.py.
    v2_source = (
        "class UserActions:\n"
        "    version = 'v2'\n"
        "    def __class_getitem__(cls, model):\n"
        "        return cls\n"
    )
    (prisma_dir / "actions.py").write_text(v2_source, encoding="utf-8")

    # If publishing the new proxy fails, actions.py remains intact and retry succeeds.
    real_atomic_write = optimize_prisma_runtime._atomic_write_text

    def fail_on_actions(path: Path, content: str) -> None:
        if path.name == "actions.py":
            raise OSError("disk full")
        real_atomic_write(path, content)

    with patch.object(
        optimize_prisma_runtime, "_atomic_write_text", side_effect=fail_on_actions
    ):
        with pytest.raises(OSError, match="disk full"):
            optimize_prisma_runtime.optimize_actions(prisma_dir)

    assert (prisma_dir / "actions.py").read_text(encoding="utf-8") == v2_source

    # Simulate a stale compiled .pyc for _actions_impl before regenerating.
    pycache_dir = prisma_dir / "__pycache__"
    pycache_dir.mkdir(exist_ok=True)
    stale_pyc = pycache_dir / "_actions_impl.cpython-311.pyc"
    stale_pyc.write_bytes(b"stale-bytecode")

    # Retry succeeds, refreshes _actions_impl.py to v2, and invalidates stale .pyc.
    assert optimize_prisma_runtime.optimize_actions(prisma_dir) is True
    assert optimize_prisma_runtime.optimize_actions(prisma_dir) is False
    assert not stale_pyc.exists()

    sys.path.insert(0, str(tmp_path))
    try:
        mod = importlib.import_module("prisma_actions_regen_case.actions")
        assert mod.UserActions.version == "v2"
    finally:
        sys.path.remove(str(tmp_path))
        _cleanup_modules("prisma_actions_regen_case")


def test_optimize_models_splits_and_replaces_stale_package_on_regenerate(
    tmp_path: Path,
) -> None:
    prisma_dir = tmp_path / "prisma_models_case"
    prisma_dir.mkdir()
    (prisma_dir / "__init__.py").write_text("", encoding="utf-8")
    (prisma_dir / "actions.py").write_text("", encoding="utf-8")
    (prisma_dir / "bases.py").write_text(
        "from pydantic import BaseModel\n"
        "class _PrismaModel(BaseModel):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (prisma_dir / "models.py").write_text(
        "from typing import List, Optional\n"
        "from . import actions, bases\n"
        "_bool = bool\n"
        "_int = int\n"
        "_float = float\n"
        "_str = str\n\n"
        "class Parent(bases._PrismaModel):\n"
        "    id: _str\n"
        "    children: Optional[List['models.Child']] = None\n\n"
        "class Child(bases._PrismaModel):\n"
        "    id: _str\n"
        "    parent: Optional['models.Parent'] = None\n\n"
        "from . import models\n"
        "model_rebuild(Parent)\n"
        "model_rebuild(Child)\n",
        encoding="utf-8",
    )

    deferred = optimize_prisma_runtime.optimize_models(prisma_dir)
    assert deferred == 2
    assert optimize_prisma_runtime.optimize_models(prisma_dir) == 0
    assert (prisma_dir / "models" / "__init__.py").is_file()
    assert (prisma_dir / "models" / "_m_Parent.py").is_file()
    assert (prisma_dir / "models" / "_m_Child.py").is_file()

    sys.path.insert(0, str(tmp_path))
    try:
        models_pkg = importlib.import_module("prisma_models_case.models")
        assert "prisma_models_case.models._m_Parent" not in sys.modules
        assert "prisma_models_case.models._m_Child" not in sys.modules

        parent_cls = models_pkg.Parent
        assert "prisma_models_case.models" in parent_cls.__module__
        assert "prisma_models_case.models._m_Child" not in sys.modules

        # Validating nested relation resolves the forward reference on demand.
        inst = parent_cls.model_validate({"id": "p1", "children": [{"id": "c1"}]})
        assert inst.id == "p1"
        assert inst.children is not None and inst.children[0].id == "c1"

        # Cold wildcard import resolves all generated model names via __all__.
        _cleanup_modules("prisma_models_case")
        ns: dict[str, Any] = {}
        exec("from prisma_models_case.models import *", ns)
        assert "Parent" in ns and "Child" in ns
    finally:
        sys.path.remove(str(tmp_path))
        _cleanup_modules("prisma_models_case")

    # Simulate `prisma generate` writing a fresh models.py next to the old models/
    # package: Child is removed, Parent gets a new field, and BrandNew is added.
    (prisma_dir / "models.py").write_text(
        "from typing import Optional\n"
        "from . import actions, bases\n"
        "_bool = bool\n"
        "_int = int\n"
        "_float = float\n"
        "_str = str\n\n"
        "class Parent(bases._PrismaModel):\n"
        "    id: _str\n"
        "    label: Optional[_str] = None\n\n"
        "class BrandNew(bases._PrismaModel):\n"
        "    id: _str\n\n"
        "from . import models\n"
        "model_rebuild(Parent)\n"
        "model_rebuild(BrandNew)\n",
        encoding="utf-8",
    )

    assert optimize_prisma_runtime.optimize_models(prisma_dir) == 2
    assert not (prisma_dir / "models.py").exists()
    assert not (prisma_dir / "models" / "_m_Child.py").exists()
    assert (prisma_dir / "models" / "_m_BrandNew.py").is_file()

    sys.path.insert(0, str(tmp_path))
    try:
        importlib.invalidate_caches()
        models_pkg = importlib.import_module("prisma_models_case.models")
        parent = models_pkg.Parent.model_validate({"id": "p2", "label": "fresh"})
        assert parent.label == "fresh"
        assert models_pkg.BrandNew.model_validate({"id": "b1"}).id == "b1"
        with pytest.raises(AttributeError):
            _ = models_pkg.Child
    finally:
        sys.path.remove(str(tmp_path))
        _cleanup_modules("prisma_models_case")


def test_optimize_builder_resolves_forward_refs_and_skips_relations(
    tmp_path: Path,
) -> None:
    prisma_dir = tmp_path / "prisma_builder_case"
    prisma_dir.mkdir()
    (prisma_dir / "__init__.py").write_text("", encoding="utf-8")
    (prisma_dir / "partials.py").write_text("", encoding="utf-8")
    (prisma_dir / "models.py").write_text(
        "class Child:\n    __prisma_model__ = True\n",
        encoding="utf-8",
    )
    (prisma_dir / "_builder.py").write_text(
        "from typing import Any, ForwardRef, List, get_args, get_origin\n"
        "def is_list_type(t):\n"
        "    return get_origin(t) is list\n"
        "def model_fields(m):\n"
        "    return m\n"
        "def _field_is_prisma_model(info, name, parent):\n"
        "    return False\n"
        "class QueryBuilder:\n"
        "    def __init__(self):\n"
        "        self.relational_field_mappings = {'Parent': {'children': 'Child'}}\n"
        "    def get_default_fields(self, name, model):\n"
        "        return [\n"
        "            field\n"
        "            for field, info in model_fields(model).items()\n"
        "            if not _field_is_prisma_model(info, name=field, parent=model)\n"
        "        ]\n"
        "def _prisma_model_for_field(types, cls_name, name):\n"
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
        "            return type_\n"
        "    return None\n",
        encoding="utf-8",
    )

    assert optimize_prisma_runtime.optimize_builder(prisma_dir) is True
    assert optimize_prisma_runtime.optimize_builder(prisma_dir) is False

    sys.path.insert(0, str(tmp_path))
    try:
        builder_mod = importlib.import_module("prisma_builder_case._builder")
        qb = builder_mod.QueryBuilder()
        assert qb.get_default_fields("Parent", {"id": int, "children": object}) == [
            "id"
        ]
        resolved = builder_mod._prisma_model_for_field(
            [list[ForwardRef("models.Child")]], "Parent", "children"
        )
        assert resolved is not None and resolved.__name__ == "Child"
    finally:
        sys.path.remove(str(tmp_path))
        _cleanup_modules("prisma_builder_case")


def test_optimize_client_and_init_preserve_tail_exports_and_wildcard_import(
    tmp_path: Path,
) -> None:
    prisma_dir = tmp_path / "prisma_client_case"
    prisma_dir.mkdir()
    (prisma_dir / "__init__.py").write_text(
        "LOGGING_CONFIGURED = False\n"
        "def setup_logging() -> None:\n"
        "    global LOGGING_CONFIGURED\n"
        "    LOGGING_CONFIGURED = True\n"
        "try:\n"
        "    from .client import *  # noqa: I001, TID251\n"
        "    from .fields import *  # noqa: TID251\n"
        "    from . import (\n"
        "        bases as bases,  # noqa: TID251\n"
        "        types as types,  # noqa: TID251\n"
        "        models as models,  # noqa: TID251\n"
        "        partials as partials,  # noqa: TID251\n"
        "    )\n"
        "except ModuleNotFoundError:\n"
        "    pass\n"
        "\n"
        "setup_logging()\n",
        encoding="utf-8",
    )
    (prisma_dir / "enums.py").write_text("STATUS = 'ok'\n", encoding="utf-8")
    (prisma_dir / "bases.py").write_text("BASE = 1\n", encoding="utf-8")
    (prisma_dir / "partials.py").write_text("PARTIAL = 1\n", encoding="utf-8")
    (prisma_dir / "models.py").write_text("class User:\n    pass\n", encoding="utf-8")
    (prisma_dir / "types.py").write_text("X = 1\n", encoding="utf-8")
    (prisma_dir / "_fields.py").write_text(
        "__all__ = ('Json', 'Base64')\nclass Json: pass\nclass Base64: pass\n",
        encoding="utf-8",
    )
    (prisma_dir / "fields.py").write_text("from ._fields import *\n", encoding="utf-8")
    (prisma_dir / "actions.py").write_text(
        "class UserActions:\n"
        "    def __class_getitem__(cls, item):\n"
        "        return lambda client, model: (client, model)\n",
        encoding="utf-8",
    )
    (prisma_dir / "client.py").write_text(
        "from . import actions, models\n"
        "__all__ = ('ENGINE_TYPE', 'SCHEMA_PATH', 'BINARY_PATHS', 'Prisma')\n"
        "ENGINE_TYPE = 'binary'\n"
        "SCHEMA_PATH = 'schema.prisma'\n"
        "BINARY_PATHS = {}\n"
        "class Prisma:\n"
        "    __slots__ = ('connected', 'user')\n"
        "    def __init__(self):\n"
        "        self.connected = False\n"
        "        self.user = actions.UserActions[models.User](self, models.User)\n",
        encoding="utf-8",
    )

    assert optimize_prisma_runtime.optimize_client(prisma_dir) == 1
    assert optimize_prisma_runtime.optimize_client(prisma_dir) == 0
    assert optimize_prisma_runtime.optimize_init(prisma_dir) is True
    assert optimize_prisma_runtime.optimize_init(prisma_dir) is False

    sys.path.insert(0, str(tmp_path))
    try:
        enums = importlib.import_module("prisma_client_case.enums")
        assert enums.STATUS == "ok"
        assert "prisma_client_case.client" not in sys.modules
        assert "prisma_client_case.models" not in sys.modules
        assert "prisma_client_case.types" not in sys.modules

        pkg = sys.modules["prisma_client_case"]
        assert pkg.LOGGING_CONFIGURED is True
        assert pkg.SCHEMA_PATH == "schema.prisma"
        assert pkg.ENGINE_TYPE == "binary"
        assert pkg.BINARY_PATHS == {}

        client = pkg.Prisma()
        assert client.connected is False
        bound = client.user
        assert bound[0] is client
        assert bound[1].__name__ == "User"

        # Cold wildcard import resolves lazy exports via __all__ + __getattr__.
        _cleanup_modules("prisma_client_case")
        ns: dict[str, Any] = {}
        exec("from prisma_client_case import *", ns)
        for name in (
            "Prisma",
            "Json",
            "Base64",
            "SCHEMA_PATH",
            "ENGINE_TYPE",
            "models",
        ):
            assert name in ns, f"{name} missing from wildcard import"
    finally:
        sys.path.remove(str(tmp_path))
        _cleanup_modules("prisma_client_case")


def test_optimize_client_and_init_fail_loudly_on_unmatched_source(
    tmp_path: Path,
) -> None:
    prisma_dir = tmp_path / "prisma_mismatch_case"
    prisma_dir.mkdir()
    (prisma_dir / "client.py").write_text("class Prisma:\n    pass\n", encoding="utf-8")
    (prisma_dir / "__init__.py").write_text("X = 1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Prisma.__init__"):
        optimize_prisma_runtime.optimize_client(prisma_dir)
    with pytest.raises(RuntimeError, match="generated import block"):
        optimize_prisma_runtime.optimize_init(prisma_dir)


def test_optimize_installed_prisma_package_copy(tmp_path: Path) -> None:
    spec = importlib.util.find_spec("prisma")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("installed prisma package not available")

    src_prisma = Path(next(iter(spec.submodule_search_locations)))
    if (
        not (src_prisma / "client.py").is_file()
        or not (src_prisma / "models.py").is_file()
    ):
        pytest.skip("installed prisma client not generated or already split")

    copied = tmp_path / "prisma_installed_copy"
    shutil.copytree(src_prisma, copied, ignore=shutil.ignore_patterns("__pycache__"))

    rewritten_rel_paths = (
        "__init__.py",
        "types.py",
        "actions.py",
        "client.py",
        "_builder.py",
    )
    original_modes = {
        rel: stat.S_IMODE((copied / rel).stat().st_mode) for rel in rewritten_rel_paths
    }

    result = optimize_prisma_runtime.optimize_prisma_package(copied)
    (
        stripped_types,
        lazied_actions,
        deferred_rebuilds,
        patched_builder,
        lazied_client,
        lazied_init,
    ) = result
    assert stripped_types > 0
    assert lazied_actions is True
    assert deferred_rebuilds > 0
    assert patched_builder is True
    assert lazied_client > 0
    assert lazied_init is True

    # Second run is completely idempotent.
    assert optimize_prisma_runtime.optimize_prisma_package(copied) == (
        0,
        False,
        0,
        False,
        0,
        False,
    )

    if sys.platform != "win32":
        for rel in rewritten_rel_paths:
            mode = stat.S_IMODE((copied / rel).stat().st_mode)
            assert (
                mode == original_modes[rel]
            ), f"{rel} mode changed: {oct(original_modes[rel])} -> {oct(mode)}"
        for rel in ("_actions_impl.py", "models/__init__.py"):
            mode = stat.S_IMODE((copied / rel).stat().st_mode)
            assert mode & 0o444 == 0o444, f"{rel} is not world-readable: {oct(mode)}"
        models_dir_mode = stat.S_IMODE((copied / "models").stat().st_mode)
        assert (
            models_dir_mode & 0o555 == 0o555
        ), f"models/ is not world-traversable: {oct(models_dir_mode)}"


def test_optimize_models_fails_when_both_models_py_and_pkg_are_missing(
    tmp_path: Path,
) -> None:
    prisma_dir = tmp_path / "prisma_missing_models"
    prisma_dir.mkdir()
    with pytest.raises(RuntimeError, match="prisma generate"):
        optimize_prisma_runtime.optimize_models(prisma_dir)


def test_partial_types_callback_clears_stale_split_models(tmp_path: Path) -> None:
    # Build a fake `prisma` package with a stale split `models/` lacking StoreAgent
    # alongside a freshly rendered `models.py` defining StoreAgent, and execute
    # backend/data/partial_types.py in-process so coverage measures the cleanup.
    fake_prisma = tmp_path / "prisma"
    stale_models = fake_prisma / "models"
    stale_models.mkdir(parents=True)
    (fake_prisma / "__init__.py").write_text("", encoding="utf-8")
    (stale_models / "__init__.py").write_text(
        "# stale split package without StoreAgent\n", encoding="utf-8"
    )
    (fake_prisma / "models.py").write_text(
        "class StoreAgent:\n    source = 'fresh'\n", encoding="utf-8"
    )

    partial_types_path = (
        Path(__file__).resolve().parent.parent / "backend" / "data" / "partial_types.py"
    )
    saved_prisma_mods = {
        k: v for k, v in sys.modules.items() if k == "prisma" or k.startswith("prisma.")
    }
    _cleanup_modules("prisma")
    # Seed a stale prisma.models module entry so the sys.modules eviction loop runs.
    sys.modules["prisma.models"] = types.ModuleType("prisma.models")
    sys.path.insert(0, str(tmp_path))
    importlib.invalidate_caches()
    try:
        spec = importlib.util.spec_from_file_location(
            "backend.data.partial_types", partial_types_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assert mod.StoreAgentWithRank.source == "fresh"
        assert not stale_models.exists()

        # Re-running when stale models/ is already gone is a clean no-op.
        mod._clear_stale_split_models()

        # Missing prisma package spec is also a clean no-op.
        with patch.object(importlib.util, "find_spec", return_value=None):
            mod._clear_stale_split_models()
    finally:
        sys.path.remove(str(tmp_path))
        _cleanup_modules("prisma")
        sys.modules.update(saved_prisma_mods)
        importlib.invalidate_caches()
