"""Which blocks work with what is kept for the person a run is for.

A block is told whose run it is, so it can use what is kept under that person's
id, with no connection between them. An expert a team owns works for a person
and never with what is theirs, so a block that can tell who the person is has to
say what it does with that (`Block.person_use`), and is refused for a team's
expert until it does.

Whether it can tell is read from its source: `run` takes an id of theirs or uses
whatever else it is handed (`**kwargs`), or the block's file, or one it imports
from `backend.blocks`, reads their id from the run's context or imports a part of
the platform that isn't listed as harmless below.
`architecture_block_person_test.py` keeps the declarations complete.

What the scan doesn't see: the context read as a whole (`model_dump`, `getattr`),
its workspace or chat id, and a module imported by name at run time. Files go
through `store_media_file`, which keeps to the chat's own, and the person's time
zone, which six blocks may read, is accepted as it is.
"""

import ast
import inspect
import textwrap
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
_IDS = frozenset({"user_id", "graph_id", "graph_exec_id", "session_id", "workspace_id"})
# The parts of the platform that reach nobody's things: types, constants, pure
# functions, calls to other services. Any other import counts, so one that is
# missing here asks for a declaration, or for its place in this list.
_HARMLESS_MODULES = frozenset(
    {
        "backend.api.features.store.exceptions",
        "backend.copilot.constants",
        "backend.data.block",
        "backend.data.cost",
        "backend.data.dynamic_fields",
        "backend.data.model",
        "backend.integrations.ayrshare",
        "backend.integrations.codex.models",
        "backend.integrations.credential_lease",
        "backend.integrations.credential_scope",
        "backend.integrations.providers",
        "backend.util.e2b_network",
        "backend.util.exceptions",
        "backend.util.file",
        "backend.util.file_content_parser",
        "backend.util.filename",
        "backend.util.html_to_text",
        "backend.util.json",
        "backend.util.logging",
        "backend.util.mock",
        "backend.util.prompt",
        "backend.util.request",
        "backend.util.retry",
        "backend.util.sandbox_files",
        "backend.util.sandbox_metadata",
        "backend.util.sandbox_output",
        "backend.util.security",
        "backend.util.settings",
        "backend.util.test",
        "backend.util.text",
        "backend.util.text_limits",
        "backend.util.tool_call_loop",
        "backend.util.truncate",
        "backend.util.type",
        "backend.util.url_redaction",
        "backend.util.user_regex",
        "backend.util.virus_scanner",
    }
)
_PACKAGES = ("backend", "backend.data", "backend.integrations", "backend.util")
_HARMLESS_PACKAGES = (
    "backend.blocks",
    "backend.data.llm_registry",
    "backend.integrations.oauth",
    "backend.integrations.webhooks",
    "backend.sdk",
    "backend.util.llm",
)
_HARMLESS_NAMES = frozenset(
    {
        ("backend.api.features.library.model", "preset_trigger_configs"),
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
    try:
        return _takes_the_person(block_type) or any(
            _reaches(Path(inspect.getfile(made_from)), frozenset())
            for made_from in block_type.__mro__
            if made_from.__module__.startswith("backend.blocks.")
            and made_from.__module__ != "backend.blocks._base"
        )
    except (OSError, TypeError, SyntaxError, UnicodeDecodeError):
        return True


def _takes_the_person(block_type: "type[Block[Any, Any]]") -> bool:
    """`run` asks for an id of theirs, or uses what else it is handed."""
    parameters = inspect.signature(block_type.run).parameters
    rest = {name for name, p in parameters.items() if p.kind is p.VAR_KEYWORD}
    source = ast.parse(textwrap.dedent(inspect.getsource(block_type.run)))
    return bool(_IDS & set(parameters)) or any(
        isinstance(node, ast.Name) and node.id in rest for node in ast.walk(source)
    )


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
    """``context.user_id``, whatever the context is called."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "user_id"
        and not (isinstance(node.value, ast.Name) and node.value.id == "input_data")
    )


def _is_platform(module: str, name: str) -> bool:
    if module in _PACKAGES:
        # `from backend.util import json` imports the module `backend.util.json`.
        module, name = f"{module}.{name}", ""
    return (
        module.startswith("backend.")
        and not _within(module, _HARMLESS_PACKAGES)
        and module not in _HARMLESS_MODULES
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
    path = _BACKEND.parent.joinpath(*module.split("."))
    files = path.with_suffix(".py"), path / "__init__.py"
    return next((file for file in files if file.exists()), None)
