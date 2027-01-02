"""What the settings accept for the MCP server's own host (MCP_BASE_URL), and
for the Muse ownership tokens that host answers."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.util.settings import Config, Settings

PLATFORM = "https://api.example.com"
FRONTEND = "https://app.example.com"


@pytest.fixture(autouse=True)
def no_configured_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    """The environment outranks a Config's arguments, so a configured URL
    would replace the test's own."""
    for name in (
        "MCP_BASE_URL",
        "PLATFORM_BASE_URL",
        "FRONTEND_BASE_URL",
        "MUSE_CHALLENGE_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)


def _config(
    mcp_base_url: str, platform: str = PLATFORM, frontend: str = FRONTEND
) -> Config:
    return Config(
        _env_file=None,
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
        ("https://MCP.Example.com:443", "https://mcp.example.com"),
        ("http://mcp.example.com:443", "http://mcp.example.com:443"),
        ("http://localhost:8007", "http://localhost:8007"),
    ],
)
def test_the_mcp_host_is_kept_as_an_origin_as_clients_name_it(
    value: str, kept: str
) -> None:
    assert _config(value).mcp_base_url == kept


@pytest.mark.parametrize(
    "value",
    [
        "mcp.example.com",
        "https://",
        "https://mcp.example.com/mcp",
        "https://mcp.example.com?mcp=1",
        "https://mcp.example.com#mcp",
        "https://user@mcp.example.com",
        "https://mcp.bücher.example",
        "https://mcp.example.com.",
    ],
)
def test_more_or_less_than_an_ascii_origin_is_refused(value: str) -> None:
    with pytest.raises(ValidationError, match="mcp_base_url"):
        _config(value)


@pytest.mark.parametrize("taken", ["platform", "frontend"])
def test_the_mcp_host_cannot_be_the_platforms_or_the_frontends(taken: str) -> None:
    """It serves nothing but the MCP server, so it would 404 the rest."""
    with pytest.raises(ValidationError, match="host of its own"):
        _config("https://MCP.example.com", **{taken: "https://mcp.example.com"})


@pytest.mark.parametrize(
    "mcp, platform",
    [
        ("https://api.example.com:443", "https://api.example.com"),
        ("https://API.example.com", "https://api.example.com:443"),
        ("http://api.example.com:80", "https://api.example.com"),
        ("http://api.example.com:443", "https://api.example.com"),
        ("https://api.example.com", "https://api.example.com."),
    ],
)
def test_another_spelling_of_the_platforms_host_is_still_its_host(
    mcp: str, platform: str
) -> None:
    """Behind a proxy the Host header doesn't say the scheme, so a request to
    the platform could name either default port, and a trailing dot names
    the same host."""
    with pytest.raises(ValidationError, match="host of its own"):
        _config(mcp, platform=platform)


def test_another_port_on_the_platforms_host_is_a_host_of_its_own() -> None:
    """A request names any other port in the Host header, so the two never mix."""
    config = _config("http://localhost:8007", platform="http://localhost:8006")

    assert config.mcp_base_url == "http://localhost:8007"


@pytest.mark.parametrize(
    "token",
    ["short", "has space", "../../../etc", "a/b/c/d/e", "%2e%2e%2fhidden", "x" * 201],
)
def test_a_muse_token_that_isnt_one_plain_path_segment_stops_startup(
    token: str,
) -> None:
    with pytest.raises(ValidationError, match="muse_challenge_tokens"):
        Config(_env_file=None, muse_challenge_tokens=[token])


def test_a_muse_token_is_kept_as_issued() -> None:
    token = "mct_3f9a.2b7c-1d~X"
    config = Config(_env_file=None, muse_challenge_tokens=[token])

    assert config.muse_challenge_tokens == [token]


def test_muse_tokens_are_read_from_the_environment_as_a_json_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MUSE_CHALLENGE_TOKENS", '["mct_3f9a2b7c1d", "an-older-token"]')

    assert Config(_env_file=None).muse_challenge_tokens == [
        "mct_3f9a2b7c1d",
        "an-older-token",
    ]


def test_no_muse_token_is_listed_out_of_the_box() -> None:
    assert Config.model_fields["muse_challenge_tokens"].default == []


def test_settings_save_preserves_utf8_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("backend.util.settings.get_data_path", lambda: str(tmp_path))
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"note": "café — 日本語"}, ensure_ascii=False),
        encoding="utf-8",
    )

    settings = Settings(config=Config(_env_file=None))
    settings.config.frontend_base_url = FRONTEND
    settings.save()

    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved == {"note": "café — 日本語", "frontend_base_url": FRONTEND}
