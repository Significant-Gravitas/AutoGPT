"""Unit tests for scripts.optimize_prisma_runtime."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, ForwardRef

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


def test_optimize_actions_defers_impl_import_until_first_use(tmp_path: Path) -> None:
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

        class _Client:
            user: Any = None

        client = _Client()
        client.user = mod.UserActions["UserModel"](client, "UserModel")
        # Constructing the lazy action wrapper does not import _actions_impl.
        assert "prisma_actions_case._actions_impl" not in sys.modules

        # First real query materializes _actions_impl and replaces client.user in place.
        assert client.user.find_first() == (client, "UserModel")
        assert "prisma_actions_case._actions_impl" in sys.modules
        assert type(client.user).__name__ == "UserActions"
        assert mod.UserActions.marker == "real"
    finally:
        sys.path.remove(str(tmp_path))
        _cleanup_modules("prisma_actions_case")


def test_optimize_models_splits_per_model_and_validates_forward_refs(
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


def test_optimize_client_and_init_defer_eager_bindings(tmp_path: Path) -> None:
    prisma_dir = tmp_path / "prisma_client_case"
    prisma_dir.mkdir()
    (prisma_dir / "__init__.py").write_text(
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
        "    pass\n",
        encoding="utf-8",
    )
    (prisma_dir / "enums.py").write_text("STATUS = 'ok'\n", encoding="utf-8")
    (prisma_dir / "models.py").write_text("class User:\n    pass\n", encoding="utf-8")
    (prisma_dir / "types.py").write_text("X = 1\n", encoding="utf-8")
    (prisma_dir / "actions.py").write_text(
        "class UserActions:\n"
        "    def __class_getitem__(cls, item):\n"
        "        return lambda client, model: (client, model)\n",
        encoding="utf-8",
    )
    (prisma_dir / "client.py").write_text(
        "from . import actions, models\n"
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
        client = pkg.Prisma()
        assert client.connected is False
        bound = client.user
        assert bound[0] is client
        assert bound[1].__name__ == "User"
    finally:
        sys.path.remove(str(tmp_path))
        _cleanup_modules("prisma_client_case")
