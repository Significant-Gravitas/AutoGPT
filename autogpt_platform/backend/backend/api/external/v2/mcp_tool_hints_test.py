"""Every MCP tool is listed with a title and hints that match what it does."""

import re
from typing import Any

from prisma.enums import APIKeyPermission

from backend.api.external.v2.mcp_calls import input_schema
from backend.api.external.v2.mcp_tool_hints import MCP_TOOL_HINTS, tool_hints
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools.base import BaseTool

# Permissions that let a credential look things up and change nothing.
# USE_TOOLS is here because it lets a key spend on a lookup such as a web
# search, not change anything.
READ_PERMISSIONS = frozenset(
    {
        APIKeyPermission.IDENTITY,
        APIKeyPermission.READ_GRAPH,
        APIKeyPermission.READ_BLOCK,
        APIKeyPermission.READ_INTEGRATIONS,
        APIKeyPermission.READ_SCHEDULE,
        APIKeyPermission.READ_STORE,
        APIKeyPermission.READ_LIBRARY,
        APIKeyPermission.READ_RUN,
        APIKeyPermission.READ_RUN_REVIEW,
        APIKeyPermission.READ_CREDITS,
        APIKeyPermission.READ_FILES,
        APIKeyPermission.USE_TOOLS,
    }
)

HINTS = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")


def _exposed() -> dict[str, BaseTool]:
    return {
        name: tool for name, tool in TOOL_REGISTRY.items() if tool.allow_external_use[0]
    }


def test_every_exposed_tool_is_classified_and_nothing_else_is():
    exposed = set(_exposed())

    missing = sorted(exposed - set(MCP_TOOL_HINTS))
    assert not missing, f"add these MCP tools to MCP_TOOL_HINTS: {missing}"
    stale = sorted(set(MCP_TOOL_HINTS) - exposed)
    assert not stale, f"MCP_TOOL_HINTS lists tools the server doesn't expose: {stale}"


def test_every_tool_has_a_title_and_all_four_hints_set():
    """OpenAI's directory wants each hint stated, not left to a default."""
    for name, hints in MCP_TOOL_HINTS.items():
        assert hints.title and hints.title.strip(), name
        unset = [hint for hint in HINTS if not isinstance(getattr(hints, hint), bool)]
        assert not unset, f"{name} leaves {unset} unset"


def test_no_title_says_agent_or_graph():
    """A title is copy a person reads, so it says workflow (root AGENTS.md)."""
    for name, hints in MCP_TOOL_HINTS.items():
        assert not re.search(r"agent|graph", hints.title or "", re.I), name


def test_a_read_only_tool_is_neither_destructive_nor_repeated_with_effect():
    for name, hints in MCP_TOOL_HINTS.items():
        if hints.readOnlyHint:
            assert hints.destructiveHint is False, name
            assert hints.idempotentHint is True, name


def test_a_tool_is_read_only_exactly_when_it_needs_only_read_permissions():
    """A read-only tool can't need a permission to change something, and a
    tool that changes something must need one: otherwise a lookup key could
    drive it, or its hints say less than it does.

    The arguments a call adds permissions for count, so a tool is held to the
    most it can do with every argument it advertises set.
    """
    for name, tool in _exposed().items():
        needed = {*_permissions_with_every_argument(tool)}
        reads_only = needed <= READ_PERMISSIONS
        assert MCP_TOOL_HINTS[name].readOnlyHint is reads_only, (
            f"{name} needs {sorted(p.value for p in needed)} but is listed "
            f"readOnlyHint={MCP_TOOL_HINTS[name].readOnlyHint}"
        )


def test_a_tool_that_deletes_or_changes_by_name_is_destructive():
    for name, hints in MCP_TOOL_HINTS.items():
        if re.match(r"(delete|update|edit|move)_", name):
            assert hints.destructiveHint is True, name


def test_a_tool_missing_from_the_table_gets_the_most_cautious_hints():
    hints = tool_hints("a_tool_nobody_classified")

    assert hints.title == "a_tool_nobody_classified"
    assert hints.readOnlyHint is False
    assert hints.destructiveHint is True
    assert hints.idempotentHint is False
    assert hints.openWorldHint is True


def _permissions_with_every_argument(tool: BaseTool) -> list[APIKeyPermission]:
    _, required = tool.allow_external_use
    properties = input_schema(tool)["properties"]
    args = {arg: _a_value_for(spec) for arg, spec in properties.items()}
    return [*(required or []), *tool.external_permissions(args)]


def _a_value_for(spec: dict[str, Any]) -> Any:
    """A set, non-empty value of the argument's type."""
    match spec.get("type"):
        case "boolean":
            return True
        case "integer" | "number":
            return 1
        case "array":
            return ["x"]
        case "object":
            return {"x": "x"}
        case _:
            return "x"
