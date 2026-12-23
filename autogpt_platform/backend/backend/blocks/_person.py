"""Which blocks work with what is kept for the person a run is for.

A block is told whose run it is, so it can use what is kept under that person's
id, with no connection between them. An expert a team owns works for a person
and never with what is theirs, so a block that can tell who the person is has to
say what it does with that (`Block.person_use`), and is refused for a team's
expert until it does.

Whether it can tell is read from its source: `run` takes an id of theirs, or the
block's file, or one it imports from `backend.blocks`, reads their id from the
run's context or imports a part of the platform that isn't listed as harmless
below. `architecture_block_person_test.py` keeps the declarations complete.
"""

import ast
import inspect
from enum import Enum
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from backend.blocks._base import Block


class PersonUse(Enum):
    """What a block does with the person it runs for."""

    NOTHING_OF_THEIRS = "nothing"
    """Their id is for billing, a log line or a check; or what it keeps for them
    is kept apart for a team's expert."""
    THEIR_ACCOUNT = "account"
    """It reads or changes something of theirs: their library, their inbox, what
    their other workflows remember."""


_BACKEND = Path(__file__).parents[1]
_IDS = frozenset({"user_id", "graph_id", "graph_exec_id"})
_PLATFORM = (
    "backend.api",
    "backend.copilot",
    "backend.data",
    "backend.executor",
    "backend.integrations.creds_manager",
    "backend.integrations.credentials_store",
    "backend.integrations.expert_connections",
    "backend.notifications",
    "backend.util.clients",
    "backend.util.cloud_storage",
    "backend.util.workspace",
)
# Types, constants and pure functions, which reach nobody's things.
_HARMLESS_MODULES = (
    "backend.api.features.store.exceptions",
    "backend.copilot.constants",
    "backend.data.block",
    "backend.data.cost",
    "backend.data.dynamic_fields",
    "backend.data.llm_registry",
    "backend.data.model",
)
_HARMLESS_NAMES = frozenset(
    {
        ("backend.api.features.library.model", "preset_trigger_configs"),
        ("backend.data", "integrations"),
        ("backend.data.credential_scope", "ServerTarget"),
        ("backend.data.execution", "ExecutionContext"),
        ("backend.data.integrations", "Webhook"),
        ("backend.data.integrations", "WebhookWithRelations"),
        ("backend.executor.utils", "ExecutionContext"),
        ("backend.integrations.credentials_store", "is_system_credential"),
        ("backend.util.clients", "OPENROUTER_BASE_URL"),
    }
)


def refusal_for_a_teams_expert(block: "Block[Any, Any]") -> str | None:
    """Why an expert a team owns can't run *block*; None when it can."""
    if block.person_use is PersonUse.NOTHING_OF_THEIRS:
        return None
    if block.person_use is None and not knows_the_person(type(block)):
        return None
    return (
        f'An expert a team owns can\'t use the "{block.display_name}" step, because '
        "it works with one person's own account. Say so plainly."
    )


@cache
def knows_the_person(block_type: "type[Block[Any, Any]]") -> bool:
    """Whether *block_type* can tell whose run it is, or reaches the platform by
    itself. One whose source can't be read counts as if it could."""
    if _IDS & set(inspect.signature(block_type.run).parameters):
        return True
    try:
        return any(
            _reaches(Path(inspect.getfile(made_from)), frozenset())
            for made_from in block_type.__mro__
            if made_from.__module__.startswith("backend.blocks.")
            and made_from.__module__ != "backend.blocks._base"
        )
    except (OSError, TypeError, SyntaxError, UnicodeDecodeError):
        return True


def _reaches(path: Path, seen: frozenset[Path]) -> bool:
    """Whether the file, or one of the blocks package it imports, does."""
    reaches, imported = _facts(path)
    seen |= {path}
    return reaches or any(_reaches(other, seen) for other in imported - seen)


@cache
def _facts(path: Path) -> tuple[bool, frozenset[Path]]:
    """Whether the file by itself does, and the files of the blocks package it
    imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = [name for node in ast.walk(tree) for name in _imported(node, path)]
    reaches = any(_reads_the_person(node) for node in ast.walk(tree)) or any(
        _is_platform(module, name) for module, name in names
    )
    files = {
        file
        for module, name in names
        if module.startswith("backend.blocks")
        for file in (_file(module), _file(f"{module}.{name}"))
        if file is not None and file.name != "_base.py"
    }
    return reaches, frozenset(files)


def _reads_the_person(node: ast.AST) -> bool:
    """``context.user_id``, whatever the context is called, or the id looked up
    in ``kwargs``."""
    if isinstance(node, ast.Attribute):
        return node.attr == "user_id" and not (
            isinstance(node.value, ast.Name) and node.value.id == "input_data"
        )
    if isinstance(node, ast.Subscript):
        return _is_kwargs(node.value) and _is_an_id(node.slice)
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and _is_kwargs(node.func.value)
        and any(_is_an_id(argument) for argument in node.args[:1])
    )


def _is_kwargs(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "kwargs"


def _is_an_id(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value in _IDS


def _is_platform(module: str, name: str) -> bool:
    return (
        _within(module, _PLATFORM)
        and not _within(module, _HARMLESS_MODULES)
        and (module, name) not in _HARMLESS_NAMES
    )


def _within(module: str, packages: tuple[str, ...]) -> bool:
    return any(module == p or module.startswith(f"{p}.") for p in packages)


def _imported(node: ast.AST, path: Path) -> list[tuple[str, str]]:
    """The modules *node* imports, each with the name it takes from it."""
    if isinstance(node, ast.Import):
        return [(alias.name, "") for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    module = node.module or ""
    if node.level:
        package = path.parents[node.level - 1].relative_to(_BACKEND.parent)
        module = ".".join((*package.parts, *filter(None, [module])))
    return [(module, alias.name) for alias in node.names]


def _file(module: str) -> Path | None:
    path = _BACKEND.parent.joinpath(*module.split(".")).with_suffix(".py")
    return path if path.exists() else None
