"""Muse's ownership check on the MCP host: Meta's developer portal fetches
`/.well-known/muse-challenge/<token>` there, for the token it issued, and needs
`muse-challenge=<token>` back in plain text, with no sign-in or redirect.
Only a listed token is answered, so nobody else can claim the server."""

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.api.external.v2 import mcp_host
from backend.api.rest_api import app
from backend.util.settings import _MUSE_CHALLENGE_TOKEN

MCP_BASE_URL = "https://mcp.example.com"
TOKEN = "mct_3f9a2b7c1d"
CHALLENGE = f"/.well-known/muse-challenge/{TOKEN}"


@pytest.fixture
def token_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_host.settings.config, "mcp_base_url", MCP_BASE_URL)
    monkeypatch.setattr(
        mcp_host.settings.config, "muse_challenge_tokens", ["an-older-token", TOKEN]
    )


@pytest.mark.usefixtures("token_listed")
def test_the_mcp_host_answers_a_listed_token() -> None:
    response = _send("GET", f"{MCP_BASE_URL}{CHALLENGE}")

    assert response.status_code == 200
    assert response.text == f"muse-challenge={TOKEN}"
    assert response.headers["content-type"].startswith("text/plain")
    assert "location" not in response.headers
    # A token can be replaced; a cached answer would outlive it.
    assert "no-store" in response.headers["cache-control"]


@pytest.mark.usefixtures("token_listed")
def test_a_head_request_gets_the_same_answer_without_the_body() -> None:
    response = _send("HEAD", f"{MCP_BASE_URL}{CHALLENGE}")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.headers["content-length"] == str(len(f"muse-challenge={TOKEN}"))
    assert response.content == b""


@pytest.mark.usefixtures("token_listed")
@pytest.mark.parametrize(
    "method, url",
    [
        ("GET", f"{MCP_BASE_URL}/.well-known/muse-challenge/an-unlisted-token"),
        ("GET", f"{MCP_BASE_URL}{CHALLENGE}/"),
        ("GET", f"{MCP_BASE_URL}/.well-known/muse-challenge/"),
        ("GET", f"{MCP_BASE_URL}/.well-known/muse-challenge"),
        ("POST", f"{MCP_BASE_URL}{CHALLENGE}"),
        # The platform's own host has no such route.
        ("GET", f"https://backend.example.com{CHALLENGE}"),
    ],
)
def test_anything_else_is_not_found(method: str, url: str) -> None:
    assert _send(method, url).status_code == 404


def test_without_an_mcp_host_no_token_is_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mcp_host.settings.config, "mcp_base_url", "")
    monkeypatch.setattr(mcp_host.settings.config, "muse_challenge_tokens", [TOKEN])

    assert _send("GET", f"{MCP_BASE_URL}{CHALLENGE}").status_code == 404


@pytest.mark.parametrize(
    "mcp_base_url, answered",
    [("https://mcp.agpt.co", True), (MCP_BASE_URL, False)],
)
def test_a_token_issued_for_autogpt_cloud_is_answered_only_there(
    monkeypatch: pytest.MonkeyPatch, mcp_base_url: str, answered: bool
) -> None:
    """Self-hosted copies run the same code, and must not answer the check
    Meta's portal issued to AutoGPT."""
    monkeypatch.setattr(mcp_host.settings.config, "mcp_base_url", mcp_base_url)
    monkeypatch.setattr(mcp_host.settings.config, "muse_challenge_tokens", [])
    monkeypatch.setattr(
        mcp_host, "_ISSUED_MUSE_TOKENS", {"https://mcp.agpt.co": frozenset({TOKEN})}
    )

    response = _send("GET", f"{mcp_base_url}{CHALLENGE}")

    assert response.status_code == (200 if answered else 404)


def test_every_issued_token_is_one_plain_path_segment() -> None:
    for origin, tokens in mcp_host._ISSUED_MUSE_TOKENS.items():
        assert origin == origin.lower().rstrip("/"), origin
        for token in tokens:
            assert _MUSE_CHALLENGE_TOKEN.fullmatch(token), token


def _send(method: str, url: str) -> httpx.Response:
    """Following no redirect, as the portal's check doesn't. Not entered as a
    context, so the platform app's lifespan doesn't start."""
    client = TestClient(app)
    try:
        return client.request(method, url, follow_redirects=False)
    finally:
        client.close()
