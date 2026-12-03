"""The permissions the MCP server's tools can require."""

from backend.copilot.tools import TOOL_REGISTRY


def mcp_scopes() -> list[str]:
    """Every permission an exposed tool can require."""
    uses = [tool.allow_external_use for tool in TOOL_REGISTRY.values()]
    return sorted({p.value for allowed, perms in uses if allowed for p in perms or []})
