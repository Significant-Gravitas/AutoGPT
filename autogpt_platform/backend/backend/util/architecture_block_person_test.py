"""Rule: what a block says about the person it runs for is true.

A block is handed the id of the person it runs for, so it can use what is kept
under that id with no connection between them. An expert a team owns never works
with what is one member's own, so it runs only a block that says it does nothing
with it (`backend/blocks/_person.py`). At run time only that word counts. Here the
blocks' source is read, to catch one that isn't true.

Whether a block can tell who the person is: `run` takes an id of theirs or uses
whatever else it is handed (`**kwargs`), or the block's file, or one it imports
from `backend.blocks`, reads their id from the run's context or imports a part of
the platform that isn't listed as harmless below.

What the scan doesn't see: the context read as a whole (`model_dump`, `getattr`),
its workspace or chat id, and a module imported by name at run time. Files go
through `store_media_file`, which keeps to the chat's own, and the person's time
zone, which six blocks may read, is accepted as it is.
"""

import ast
import inspect
import textwrap
from functools import cache
from pathlib import Path

import pytest

from backend.blocks import load_every_block
from backend.blocks._base import AnyBlockSchema
from backend.blocks._person import PersonUse, declared_use
from backend.blocks._person_unaware import UNAWARE
from backend.util.architecture_test import BACKEND_ROOT, _parsed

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
        "backend.util.feed.process",
        "backend.util.feed.reader",
        "backend.util.file",
        "backend.util.file_content_parser",
        "backend.util.filename",
        "backend.util.html_to_text",
        "backend.util.json",
        "backend.util.logging",
        "backend.util.mock",
        "backend.util.prompt",
        "backend.util.request",
        "backend.util.request_body",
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


def test_a_block_that_can_tell_whose_run_it_is_says_what_it_does_with_them():
    every = load_every_block().values()
    knowing = {block for block in every if knows_the_person(block)}
    # Those that do today; a scan that sees none proves nothing.
    assert {"AIConversationBlock", "ListLibraryAgentsBlock"} <= {
        block.__name__ for block in knowing
    }
    untrue = sorted(
        block.__name__
        for block in knowing
        if declared_use(block) in (None, PersonUse.CANT_TELL)
    )
    assert not untrue, (
        "These blocks can tell whose run it is: `run` takes an id of the "
        "person's, or the block's file, or one it imports, reads it from the "
        "run's context or imports a part of the platform. Give each a "
        "`person_use` of its own (one it inherits doesn't count), and take it out of `blocks/_person_unaware.py` if it is "
        "there:\n"
        "- PersonUse.THEIR_ACCOUNT when it reads or changes something of the "
        "person's own that no connection guards, such as their library, inbox or "
        "saved data;\n"
        "- PersonUse.NOTHING_OF_THEIRS when it doesn't, with the reason if that "
        "isn't plain.\n\n  " + "\n  ".join(untrue)
    )


def test_a_block_that_cant_tell_says_so():
    untrue = sorted(
        block.__name__
        for block in load_every_block().values()
        if declared_use(block) in (PersonUse.NOTHING_OF_THEIRS, PersonUse.THEIR_ACCOUNT)
        and not knows_the_person(block)
    )
    assert not untrue, (
        "These blocks can't tell whose run it is, so their `person_use` is "
        "PersonUse.CANT_TELL:\n  " + "\n  ".join(untrue)
    )


def test_the_list_names_blocks_there_are_that_say_nothing_themselves():
    listed = {(module, name) for module, names in UNAWARE.items() for name in names}
    silent = {
        (block.__module__.removeprefix("backend.blocks."), block.__name__)
        for block in load_every_block().values()
        if block.person_use is None
    }
    assert not listed - silent, (
        "`blocks/_person_unaware.py` names blocks that are gone, have moved or "
        "say what they do themselves. Take them out, and give one that moved its "
        f"own `person_use`:\n  {sorted(listed - silent)}"
    )


@pytest.mark.parametrize(
    "name", ["AIConversationBlock", "ListLibraryAgentsBlock", "StoreValueBlock"]
)
def test_the_scan_tells_those_apart_that_it_should(name: str):
    [block] = [b for b in load_every_block().values() if b.__name__ == name]
    assert knows_the_person(block) is (name != "StoreValueBlock")


def test_the_sdk_gives_a_block_no_other_way_to_the_platform():
    """The scan above doesn't look through `backend.sdk`, which most blocks
    import, so what that takes from the platform is listed here."""
    sdk = BACKEND_ROOT / "sdk/__init__.py"
    taken = {
        name
        for node in ast.walk(_parsed(sdk))
        for module, name in _imported(node, sdk)
        if _is_platform(module, name)
    }
    # Prices, and a webhook's own settings by its id.
    assert taken == {
        "BlockCost",
        "BlockCostType",
        "UsageTransactionMetadata",
        "block_usage_cost",
        "update_webhook",
    }, (
        "A block could reach something of the person's through `backend.sdk` "
        "unseen. Import it from its own module instead."
    )


@cache
def knows_the_person(block_type: type[AnyBlockSchema]) -> bool:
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


def _takes_the_person(block_type: type[AnyBlockSchema]) -> bool:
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
        package = path.parents[node.level - 1].relative_to(BACKEND_ROOT.parent)
        module = ".".join((*package.parts, *filter(None, [module])))
    return [(module, alias.name) for alias in node.names]


def _file(module: str) -> Path | None:
    path = BACKEND_ROOT.parent.joinpath(*module.split("."))
    files = path.with_suffix(".py"), path / "__init__.py"
    return next((file for file in files if file.exists()), None)
