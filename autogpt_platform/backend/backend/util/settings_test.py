"""What the settings accept for the MCP server's own host (MCP_BASE_URL)."""

import pytest
from pydantic import ValidationError

from backend.util.settings import Config

PLATFORM = "https://api.example.com"
FRONTEND = "https://app.example.com"


def _config(
    mcp_base_url: str, platform: str = PLATFORM, frontend: str = FRONTEND
) -> Config:
    return Config(
        mcp_base_url=mcp_base_url,
        platform_base_url=platform,
        frontend_base_url=frontend,
    )


@pytest.mark.parametrize(
    "value, kept",
    [
        ("", ""),
        ("https://mcp.example.com", "https://mcp.example.com"),
        ("https://mcp.example.com/", "https://mcp.example.com"),
        ("http://localhost:8007", "http://localhost:8007"),
    ],
)
def test_the_mcp_host_is_an_origin(value: str, kept: str) -> None:
    assert _config(value).mcp_base_url == kept


@pytest.mark.parametrize(
    "value",
    [
        "mcp.example.com",
        "https://",
        "https://mcp.example.com/mcp",
        "https://mcp.example.com?mcp=1",
        "https://mcp.example.com#mcp",
    ],
)
def test_more_or_less_than_an_origin_is_refused(value: str) -> None:
    with pytest.raises(ValidationError, match="mcp_base_url"):
        _config(value)


@pytest.mark.parametrize("taken", ["platform", "frontend"])
def test_the_mcp_host_cannot_be_the_platforms_or_the_frontends(taken: str) -> None:
    """It serves nothing but the MCP server, so it would 404 the rest."""
    with pytest.raises(ValidationError, match="host of its own"):
        _config("https://MCP.example.com", **{taken: "https://mcp.example.com"})
