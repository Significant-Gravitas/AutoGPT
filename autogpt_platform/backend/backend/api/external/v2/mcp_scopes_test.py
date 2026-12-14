"""Which permissions count as the MCP server's."""

from types import SimpleNamespace

import pytest
from prisma.enums import APIKeyPermission

from backend.api.external.v2 import mcp_scopes as module
from backend.api.external.v2.mcp_scopes import mcp_scopes


def test_only_the_permissions_of_exposed_tools_count_each_once_and_sorted(
    monkeypatch: pytest.MonkeyPatch,
):
    registry = {
        "run_agent": (True, [APIKeyPermission.RUN_AGENT, APIKeyPermission.READ_RUN]),
        "view_agent_output": (True, [APIKeyPermission.READ_RUN]),
        "search_docs": (True, []),
        "bash_exec": (False, [APIKeyPermission.WRITE_FILES]),
        "pause_schedule": (False, None),
    }
    monkeypatch.setattr(
        module,
        "TOOL_REGISTRY",
        {
            name: SimpleNamespace(allow_external_use=use)
            for name, use in registry.items()
        },
    )

    assert mcp_scopes() == ["READ_RUN", "RUN_AGENT"]


def test_the_servers_own_tools_need_permissions_an_app_can_be_given():
    scopes = mcp_scopes()

    assert "RUN_AGENT" in scopes
    # No MCP tool needs it since web search and fetch left the server, and the
    # key dialog labels it v1-only on that account.
    assert "USE_TOOLS" not in scopes
    assert [APIKeyPermission(scope).value for scope in scopes] == scopes
