from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
import tempfile
import types
import typing
import unittest
from pathlib import Path
from typing import Any

ASSET_DIR = Path(__file__).resolve().parents[1]
PYTHON_DIR = ASSET_DIR / "python"


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


optimize_prisma = _load_module(
    "single_container_optimize_prisma", PYTHON_DIR / "optimize_prisma.py"
)
optimize_runtime = _load_module(
    "single_container_optimize_runtime", PYTHON_DIR / "optimize_runtime.py"
)
sitecustomize = _load_module(
    "single_container_sitecustomize_mem", PYTHON_DIR / "sitecustomize.py"
)


class OptimizePrismaTest(unittest.TestCase):
    def test_optimize_types_strips_typeddicts_and_keeps_literals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prisma_dir = Path(tmp)
            (prisma_dir / "types.py").write_text(
                "from typing import Any, Literal, TypedDict, Union\n"
                "_str = str\n"
                "UserScalarFieldKeys = Literal['id', 'email']\n"
                "class UserWhereInput(TypedDict, total=False):\n"
                "    id: str\n"
                "UserFilter = TypedDict('UserFilter', {'id': str}, total=False)\n"
                "UserWhereAlias = Union[UserWhereInput, UserFilter]\n"
                "Serializable = Union[str, int]\n",
                encoding="utf-8",
            )

            stripped = optimize_prisma.optimize_types(prisma_dir)
            self.assertEqual(stripped, 3)
            # Idempotent on second run.
            self.assertEqual(optimize_prisma.optimize_types(prisma_dir), 0)

            mod = _load_module("_fake_prisma_types", prisma_dir / "types.py")
            try:
                self.assertEqual(
                    typing.get_args(mod.UserScalarFieldKeys), ("id", "email")
                )
                self.assertIs(mod.UserWhereInput, dict)
                self.assertIs(mod.UserFilter, dict)
                self.assertIs(mod.UserWhereAlias, dict)
                with self.assertRaises(AttributeError):
                    _ = mod.DoesNotExist
            finally:
                sys.modules.pop("_fake_prisma_types", None)

    def test_optimize_actions_defers_impl_import_until_first_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "_fake_prisma_pkg"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "actions.py").write_text(
                "from typing import Generic, TypeVar\n"
                "LOADED = True\n"
                "T = TypeVar('T')\n"
                "class UserActions(Generic[T]):\n"
                "    def __init__(self, client, model):\n"
                "        self.client = client\n"
                "        self.model = model\n"
                "    def ping(self):\n"
                "        return f'pong:{self.model}'\n",
                encoding="utf-8",
            )

            self.assertTrue(optimize_prisma.optimize_actions(pkg_dir))
            self.assertFalse(optimize_prisma.optimize_actions(pkg_dir))

            sys.path.insert(0, tmp)
            try:
                actions = importlib.import_module("_fake_prisma_pkg.actions")

                class FakeClient:
                    def __init__(self) -> None:
                        self.user = actions.UserActions["UserModel"](self, "UserModel")

                client = FakeClient()
                self.assertNotIn("_fake_prisma_pkg._actions_impl", sys.modules)

                self.assertEqual(client.user.ping(), "pong:UserModel")
                self.assertIn("_fake_prisma_pkg._actions_impl", sys.modules)
                # Proxy replaces itself on the client instance after materialization.
                self.assertNotIsInstance(client.user, actions._LazyActionInstance)
            finally:
                sys.path.remove(tmp)
                for key in list(sys.modules):
                    if key.startswith("_fake_prisma_pkg"):
                        sys.modules.pop(key, None)

    def test_optimize_models_splits_per_model_and_removes_eager_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "_fake_models_pkg"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "actions.py").write_text("", encoding="utf-8")
            (pkg_dir / "models.py").write_text(
                "import logging\n"
                "from builtins import bool as _bool, int as _int, float as _float, str as _str\n"
                "log = logging.getLogger(__name__)\n"
                "_created_partial_types = set()\n"
                "class User:\n"
                "    name = 'user'\n"
                "class Post:\n"
                "    name = 'post'\n"
                "_User_relational_fields = set()\n"
                "_User_fields = {'id': 'str'}\n"
                "from . import models, actions\n"
                "model_rebuild(User)\n"
                "model_rebuild(Post)\n",
                encoding="utf-8",
            )
            removed = optimize_prisma.optimize_models(pkg_dir)
            self.assertEqual(removed, 2)
            self.assertEqual(optimize_prisma.optimize_models(pkg_dir), 0)
            self.assertFalse((pkg_dir / "models.py").exists())
            self.assertTrue((pkg_dir / "models" / "__init__.py").is_file())
            self.assertTrue((pkg_dir / "models" / "_m_User.py").is_file())
            self.assertTrue((pkg_dir / "models" / "_m_Post.py").is_file())

            sys.path.insert(0, tmp)
            try:
                models = importlib.import_module("_fake_models_pkg.models")
                self.assertNotIn("_fake_models_pkg.models._m_User", sys.modules)
                self.assertNotIn("_fake_models_pkg.models._m_Post", sys.modules)
                u = models.User
                self.assertEqual(u.name, "user")
                self.assertIn("models._m_User", u.__module__)
                self.assertIn("_fake_models_pkg.models._m_User", sys.modules)
                self.assertNotIn("_fake_models_pkg.models._m_Post", sys.modules)
                self.assertEqual(models._User_fields, {"id": "str"})
            finally:
                sys.path.remove(tmp)
                for key in list(sys.modules):
                    if key.startswith("_fake_models_pkg"):
                        sys.modules.pop(key, None)

    def test_optimize_client_defers_model_action_bindings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "_fake_client_pkg"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "models.py").write_text(
                "ACCESSED = []\n"
                "def __getattr__(name):\n"
                "    if name == 'User':\n"
                "        ACCESSED.append(name)\n"
                "        return 'UserModel'\n"
                "    raise AttributeError(name)\n",
                encoding="utf-8",
            )
            (pkg_dir / "actions.py").write_text(
                "class _Act:\n"
                "    def __getitem__(self, m):\n"
                "        return lambda client, model: (client, model)\n"
                "UserActions = _Act()\n",
                encoding="utf-8",
            )
            (pkg_dir / "client.py").write_text(
                "from . import actions, models\n"
                "class Prisma:\n"
                "    def __init__(self):\n"
                "        self.ready = True\n"
                "        self.user = actions.UserActions[models.User](self, models.User)\n"
                "Client = Prisma\n",
                encoding="utf-8",
            )
            bound = optimize_prisma.optimize_client(pkg_dir)
            self.assertEqual(bound, 1)
            self.assertEqual(optimize_prisma.optimize_client(pkg_dir), 0)

            sys.path.insert(0, tmp)
            try:
                client_mod = importlib.import_module("_fake_client_pkg.client")
                models_mod = importlib.import_module("_fake_client_pkg.models")
                c = client_mod.Prisma()
                self.assertEqual(models_mod.ACCESSED, [])
                self.assertEqual(c.user, (c, "UserModel"))
                self.assertEqual(models_mod.ACCESSED, ["User"])
            finally:
                sys.path.remove(tmp)
                for key in list(sys.modules):
                    if key.startswith("_fake_client_pkg"):
                        sys.modules.pop(key, None)

    def test_optimize_builder_resolves_forward_refs_and_skips_relations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "_fake_builder_pkg"
            pkg_dir.mkdir()
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "partials.py").write_text("", encoding="utf-8")
            (pkg_dir / "models.py").write_text(
                "class Target:\n"
                "    __prisma_model__ = 'Target'\n",
                encoding="utf-8",
            )
            (pkg_dir / "_builder.py").write_text(
                "from typing import Any, ForwardRef, Iterable, List, Optional, get_args, get_origin\n"
                "def is_union(origin):\n"
                "    import typing\n"
                "    return origin is typing.Union\n"
                "def is_list_type(tp):\n"
                "    return get_origin(tp) is list\n"
                "def model_fields(m):\n"
                "    return m.fields\n"
                "def model_field_type(info):\n"
                "    return info\n"
                "class QueryBuilder:\n"
                "    def __init__(self, rels):\n"
                "        self.relational_field_mappings = rels\n"
                "    def get_default_fields(self, model):\n"
                "        name = model.__prisma_model__\n"
                "        return [\n"
                "            field\n"
                "            for field, info in model_fields(model).items()\n"
                "            if not _field_is_prisma_model(info, name=field, parent=model)\n"
                "        ]\n"
                "def _prisma_model_for_field(field, *, name, parent):\n"
                "    cls_name = parent.__name__\n"
                "    type_ = model_field_type(field)\n"
                "    if is_union(get_origin(type_)):\n"
                "        types = get_args(type_)\n"
                "    else:\n"
                "        types = [type_]\n"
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
                "    return None\n"
                "def _field_is_prisma_model(field, *, name, parent):\n"
                "    return _prisma_model_for_field(field, name=name, parent=parent) is not None\n",
                encoding="utf-8",
            )

            self.assertTrue(optimize_prisma.optimize_builder(pkg_dir))
            self.assertFalse(optimize_prisma.optimize_builder(pkg_dir))

            sys.path.insert(0, tmp)
            try:
                builder_mod = importlib.import_module("_fake_builder_pkg._builder")
                models_mod = importlib.import_module("_fake_builder_pkg.models")

                class SourceModel:
                    __prisma_model__ = "Source"
                    fields = {
                        "id": str,
                        "targets": typing.Optional[
                            typing.List[typing.ForwardRef("models.Target")]
                        ],
                        "primary": typing.Optional[typing.ForwardRef("models.Target")],
                    }

                qb = builder_mod.QueryBuilder(
                    {"Source": {"targets": "Target", "primary": "Target"}}
                )
                self.assertEqual(qb.get_default_fields(SourceModel), ["id"])
                self.assertIs(
                    builder_mod._prisma_model_for_field(
                        SourceModel.fields["targets"],
                        name="targets",
                        parent=SourceModel,
                    ),
                    models_mod.Target,
                )
                self.assertIs(
                    builder_mod._prisma_model_for_field(
                        SourceModel.fields["primary"],
                        name="primary",
                        parent=SourceModel,
                    ),
                    models_mod.Target,
                )
            finally:
                sys.path.remove(tmp)
                for key in list(sys.modules):
                    if key.startswith("_fake_builder_pkg"):
                        sys.modules.pop(key, None)


class OptimizeRuntimeTest(unittest.TestCase):
    def test_optimize_stripe_lazifies_post_client_reexports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "stripe"
            pkg.mkdir()
            (pkg / "_core.py").write_text("CORE = 'ok'\n", encoding="utf-8")
            (pkg / "_stripe_client.py").write_text(
                "class StripeClient:\n    pass\n", encoding="utf-8"
            )
            (pkg / "_invoice.py").write_text(
                "class Invoice:\n    OBJECT_NAME = 'invoice'\n", encoding="utf-8"
            )
            (pkg / "_object_classes.py").write_text(
                "import stripe\n"
                "OBJECT_CLASSES = {stripe.Invoice.OBJECT_NAME: stripe.Invoice}\n"
                "V2_OBJECT_CLASSES = {}\n",
                encoding="utf-8",
            )
            (pkg / "billing").mkdir()
            (pkg / "billing" / "__init__.py").write_text(
                "TAG = 'billing'\n", encoding="utf-8"
            )
            (pkg / "__init__.py").write_text(
                "from stripe._core import CORE as CORE\n"
                "from stripe import _object_classes as object_classes\n"
                "from stripe._stripe_client import StripeClient as StripeClient\n"
                "from stripe._invoice import Invoice as Invoice\n"
                "from stripe import billing as billing\n",
                encoding="utf-8",
            )

            count = optimize_runtime.optimize_stripe(pkg)
            self.assertEqual(count, 3)
            self.assertEqual(optimize_runtime.optimize_stripe(pkg), 0)

            saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "stripe" or k.startswith("stripe.")}
            sys.path.insert(0, tmp)
            try:
                stripe_mod = importlib.import_module("stripe")
                self.assertEqual(stripe_mod.CORE, "ok")
                self.assertNotIn("stripe._stripe_client", sys.modules)
                self.assertNotIn("stripe._invoice", sys.modules)
                self.assertNotIn("stripe.billing", sys.modules)
                self.assertNotIn("stripe._object_classes_impl", sys.modules)
                self.assertIn("Invoice", dir(stripe_mod))
                self.assertIn("billing", dir(stripe_mod))

                inv = stripe_mod.Invoice
                self.assertEqual(inv.__name__, "Invoice")
                self.assertIn("stripe._invoice", sys.modules)
                self.assertNotIn("stripe._stripe_client", sys.modules)
                self.assertEqual(stripe_mod.billing.TAG, "billing")
                self.assertIn("stripe.billing", sys.modules)

                # Looking up in OBJECT_CLASSES materializes _object_classes_impl lazily.
                self.assertIs(stripe_mod.object_classes.OBJECT_CLASSES["invoice"], inv)
                self.assertIn("stripe._object_classes_impl", sys.modules)
            finally:
                sys.path.remove(tmp)
                for k in list(sys.modules):
                    if k == "stripe" or k.startswith("stripe."):
                        sys.modules.pop(k, None)
                sys.modules.update(saved)

    def test_optimize_neo4j_lazifies_driver_reexports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "neo4j"
            pkg.mkdir()
            (pkg / "_typing.py").write_text("from typing import Any\n", encoding="utf-8")
            (pkg / "_driver.py").write_text(
                "class GraphDatabase:\n    pass\n", encoding="utf-8"
            )
            (pkg / "_warnings.py").write_text(
                "def deprecation_warn(msg, stack_level=1):\n    pass\n"
                "class PreviewWarning(UserWarning):\n    pass\n",
                encoding="utf-8",
            )
            (pkg / "time").mkdir()
            (pkg / "time" / "__init__.py").write_text(
                "class DateTime:\n    pass\n", encoding="utf-8"
            )
            (pkg / "__init__.py").write_text(
                "from . import _typing as _t\n"
                "from ._driver import GraphDatabase\n"
                "from ._warnings import (\n"
                "    deprecation_warn as _deprecation_warn,\n"
                "    PreviewWarning as _PreviewWarning,\n"
                ")\n"
                "__all__ = ['GraphDatabase', 'PreviewWarning']\n"
                "def __getattr__(name) -> _t.Any:\n"
                "    if name == 'PreviewWarning':\n"
                "        _deprecation_warn('deprecated', stack_level=2)\n"
                "        return _PreviewWarning\n"
                "    raise AttributeError(name)\n",
                encoding="utf-8",
            )

            count = optimize_runtime.optimize_neo4j(pkg)
            self.assertEqual(count, 3)
            self.assertEqual(optimize_runtime.optimize_neo4j(pkg), 0)

            saved = {
                k: sys.modules.pop(k)
                for k in list(sys.modules)
                if k == "neo4j" or k.startswith("neo4j.")
            }
            sys.path.insert(0, tmp)
            try:
                neo4j_time = importlib.import_module("neo4j.time")
                self.assertEqual(neo4j_time.DateTime.__name__, "DateTime")
                self.assertNotIn("neo4j._driver", sys.modules)
                self.assertNotIn("neo4j._warnings", sys.modules)

                neo4j_mod = sys.modules["neo4j"]
                self.assertEqual(neo4j_mod.GraphDatabase.__name__, "GraphDatabase")
                self.assertIn("neo4j._driver", sys.modules)
                self.assertEqual(neo4j_mod.PreviewWarning.__name__, "PreviewWarning")
                self.assertIn("neo4j._warnings", sys.modules)
            finally:
                sys.path.remove(tmp)
                for k in list(sys.modules):
                    if k == "neo4j" or k.startswith("neo4j."):
                        sys.modules.pop(k, None)
                sys.modules.update(saved)

    def test_optimize_graphiti_neo4j_defers_driver_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "graphiti_core"
            pkg.mkdir()
            (pkg / "graphiti.py").write_text(
                "from graphiti_core.driver.neo4j_driver import Neo4jDriver\n"
                "class Graphiti:\n"
                "    def __init__(self, uri=None, user=None, password=None, graph_driver=None):\n"
                "        if graph_driver:\n"
                "            self.driver = graph_driver\n"
                "        else:\n"
                "            self.driver = Neo4jDriver(uri, user, password)\n",
                encoding="utf-8",
            )
            self.assertTrue(optimize_runtime.optimize_graphiti_neo4j(pkg))
            self.assertFalse(optimize_runtime.optimize_graphiti_neo4j(pkg))
            patched = (pkg / "graphiti.py").read_text(encoding="utf-8")
            self.assertFalse(
                patched.splitlines()[1].startswith("from graphiti_core.driver.neo4j_driver")
            )
            self.assertIn(
                "            from graphiti_core.driver.neo4j_driver import Neo4jDriver\n"
                "            self.driver = Neo4jDriver(uri, user, password)\n",
                patched,
            )

    def test_serialize_and_deserialize_type_roundtrip(self) -> None:
        cases = (
            inspect.Signature.empty,
            type(None),
            Any,
            bool,
            str,
            list[str],
            dict[str, int],
            typing.Optional[int],
            typing.Literal["a", "b"],
            tuple[int, str],
        )
        for tp in cases:
            with self.subTest(tp=tp):
                spec = optimize_runtime.serialize_type(tp)
                self.assertIsNotNone(spec)
                rebuilt = sitecustomize._deserialize_type(spec)
                self.assertEqual(rebuilt, tp)


class SiteCustomizeMemoryHooksTest(unittest.TestCase):
    def test_lazy_block_costs_dict_defers_materialization(self) -> None:
        calls = 0
        backing: dict[str, int] = {"a": 1}

        def materialize() -> Any:
            nonlocal calls
            calls += 1
            return types.SimpleNamespace(BLOCK_COSTS=backing)

        proxy = sitecustomize._LazyBlockCostsDict(materialize)
        self.assertEqual(calls, 0)
        self.assertIn("a", proxy)
        self.assertEqual(calls, 1)
        proxy["b"] = 2
        self.assertEqual(backing["b"], 2)
        self.assertEqual(calls, 1)

    def test_lazy_block_costs_dict_skips_materialization_for_unpriced_blocks(self) -> None:
        calls = 0

        class FreeBlock:
            class input_schema:
                @staticmethod
                def get_credentials_fields() -> dict[str, Any]:
                    return {}

        class PaidBlock:
            class input_schema:
                @staticmethod
                def get_credentials_fields() -> dict[str, Any]:
                    return {}

        def materialize() -> Any:
            nonlocal calls
            calls += 1
            return types.SimpleNamespace(BLOCK_COSTS={PaidBlock: ["cost"]})

        priced = frozenset({f"{PaidBlock.__module__}:{PaidBlock.__name__}"})
        proxy = sitecustomize._LazyBlockCostsDict(materialize, priced)
        self.assertIsNone(proxy.get(FreeBlock))
        self.assertNotIn(FreeBlock, proxy)
        self.assertEqual(calls, 0)

        self.assertEqual(proxy.get(PaidBlock), ["cost"])
        self.assertEqual(calls, 1)

    def test_lazy_block_registry_len_avoids_full_load_until_iterated(self) -> None:
        full_calls = 0

        def full_loader() -> dict[str, Any]:
            nonlocal full_calls
            full_calls += 1
            return {"block-1": object}

        registry = sitecustomize._LazyBlockRegistry(
            {"block-1": {"m": "nonexistent", "c": "X"}}, full_loader
        )
        self.assertEqual(len(registry), 1)
        self.assertEqual(full_calls, 0)
        self.assertEqual(list(registry.keys()), ["block-1"])
        self.assertEqual(full_calls, 1)

    def test_run_db_clears_forkserver_preload_before_db_manager_import(self) -> None:
        source = (PYTHON_DIR / "run_db.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        # Ensure DatabaseManager is not imported at module top level.
        top_level_imports = [
            node
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        for node in top_level_imports:
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("db_manager", node.module)
        self.assertIn("set_forkserver_preload([])", source)
        self.assertLess(
            source.index("SwapCredentialService"),
            source.index("DatabaseManager"),
        )

    def test_patch_batch_executor_defers_bootstrap_until_first_walk_entry(self) -> None:
        import asyncio

        bootstrapped = 0
        walked = 0

        def _bootstrap_callbacks() -> None:
            nonlocal bootstrapped
            bootstrapped += 1

        async def _walk_entry(entry: str) -> str:
            nonlocal walked
            walked += 1
            return f"ok:{entry}"

        fake_mod = types.SimpleNamespace(
            _bootstrap_callbacks=_bootstrap_callbacks,
            _walk_entry=_walk_entry,
        )
        sitecustomize._patch_batch_executor(fake_mod)

        fake_mod._bootstrap_callbacks()
        self.assertEqual(bootstrapped, 0)

        res = asyncio.run(fake_mod._walk_entry("batch-1"))
        self.assertEqual(res, "ok:batch-1")
        self.assertEqual(bootstrapped, 1)
        self.assertEqual(walked, 1)

        # Second walk does not re-run bootstrap.
        asyncio.run(fake_mod._walk_entry("batch-2"))
        self.assertEqual(bootstrapped, 1)
        self.assertEqual(walked, 2)

    def test_lazy_block_cost_config_ignores_dunder_lookups(self) -> None:
        executed = 0

        class FakeLoader:
            def create_module(self, spec: Any) -> Any:
                return None

            def exec_module(self, mod: Any) -> None:
                nonlocal executed
                executed += 1
                mod.BLOCK_COSTS = {"x": 1}

        mod = types.ModuleType("_fake_bcc")
        loader = sitecustomize._LazyBlockCostConfigLoader(FakeLoader(), None)
        loader.exec_module(mod)

        # Dunder lookups such as importlib checking __path__ must not trigger materialization.
        with self.assertRaises(AttributeError):
            _ = mod.__path__
        self.assertEqual(executed, 0)

        # Real access materializes exactly once.
        self.assertEqual(mod.BLOCK_COSTS["x"], 1)
        self.assertEqual(executed, 1)

    def test_lazy_deferred_package_loader_skips_init_until_attr_accessed(self) -> None:
        executed = 0

        class FakeLoader:
            def create_module(self, spec: Any) -> Any:
                return None

            def exec_module(self, mod: Any) -> None:
                nonlocal executed
                executed += 1
                mod.TOOL_REGISTRY = {"tool": 1}

        mod = types.ModuleType("_fake_tools_pkg")
        mod.__path__ = []
        loader = sitecustomize._LazyDeferredPackageLoader(FakeLoader())
        loader.exec_module(mod)

        self.assertEqual(executed, 0)
        with self.assertRaises(AttributeError):
            _ = mod.__file__
        self.assertEqual(executed, 0)

        self.assertEqual(mod.TOOL_REGISTRY, {"tool": 1})
        self.assertEqual(executed, 1)
        # Subsequent access hits the materialized attribute directly.
        self.assertEqual(mod.TOOL_REGISTRY, {"tool": 1})
        self.assertEqual(executed, 1)

    def test_lazy_block_registry_applies_optimized_descriptions_on_materialize(self) -> None:
        class FakeBlock:
            _optimized_description: str | None = None

        reg = sitecustomize._LazyBlockRegistry(
            {"id-1": {"m": "fake", "c": "FakeBlock"}},
            lambda: {"id-1": FakeBlock},
        )
        reg.set_optimized_description("id-1", "Better description")
        self.assertIsNone(FakeBlock._optimized_description)
        self.assertIs(reg._materialize_all()["id-1"], FakeBlock)
        self.assertEqual(FakeBlock._optimized_description, "Better description")

    def test_lazy_callable_module_loader_defers_exec_and_noop_shutdown(self) -> None:
        import asyncio

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "fake_cloud.py"
            src.write_text(
                "LOADED = True\n"
                "def parse(x):\n"
                "    return x.upper()\n"
                "async def get_handler():\n"
                "    return 'handler'\n"
                "async def shutdown_handler():\n"
                "    return 'closed'\n",
                encoding="utf-8",
            )
            executed = 0

            class FakeLoader:
                def create_module(self, spec: Any) -> Any:
                    return None

                def exec_module(self, mod: Any) -> None:
                    nonlocal executed
                    executed += 1
                    exec(compile(src.read_text(encoding="utf-8"), str(src), "exec"), mod.__dict__)

            mod = types.ModuleType("_fake_cloud")
            loader = sitecustomize._LazyCallableModuleLoader(
                FakeLoader(),
                str(src),
                noop_async_if_unloaded=frozenset({"shutdown_handler"}),
            )
            loader.exec_module(mod)

            self.assertEqual(executed, 0)
            # No-op shutdown does not materialize the module.
            self.assertIsNone(asyncio.run(mod.shutdown_handler()))
            self.assertEqual(executed, 0)

            # Calling a real function materializes once and returns its value.
            self.assertEqual(mod.parse("ok"), "OK")
            self.assertEqual(executed, 1)
            self.assertEqual(asyncio.run(mod.get_handler()), "handler")
            self.assertEqual(asyncio.run(mod.shutdown_handler()), "closed")
            self.assertEqual(executed, 1)


if __name__ == "__main__":
    unittest.main()
