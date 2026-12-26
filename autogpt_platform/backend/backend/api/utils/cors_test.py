import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.middleware.cors import CORSMiddleware

from backend.api.utils.cors import CORS_ALLOW_HEADERS, build_cors_params
from backend.util.settings import AppEnvironment


def test_cors_preflight_names_authorization_header_explicitly() -> None:
    app = CORSMiddleware(
        app=FastAPI(),
        allow_origins=["http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=CORS_ALLOW_HEADERS,
    )

    response = TestClient(app).options(
        "/api/credits",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization, x-api-key",
        },
    )

    assert response.status_code == 200
    allowed = response.headers["access-control-allow-headers"].lower()
    assert allowed != "*"
    assert "authorization" in [h.strip() for h in allowed.split(",")]
    assert "x-api-key" in [h.strip() for h in allowed.split(",")]


def test_build_cors_params_splits_regex_patterns() -> None:
    origins = [
        "https://app.example.com",
        "regex:https://.*\\.example\\.com",
    ]

    result = build_cors_params(origins, AppEnvironment.LOCAL)

    assert result["allow_origins"] == ["https://app.example.com"]
    assert result["allow_origin_regex"] == "^(?:https://.*\\.example\\.com)$"


def test_build_cors_params_combines_multiple_regex_patterns() -> None:
    origins = [
        "regex:https://alpha.example.com",
        "regex:https://beta.example.com",
    ]

    result = build_cors_params(origins, AppEnvironment.DEVELOPMENT)

    assert result["allow_origins"] == []
    assert result["allow_origin_regex"] == (
        "^(?:(?:https://alpha.example.com)|(?:https://beta.example.com))$"
    )


def test_build_cors_params_blocks_localhost_literal_in_production() -> None:
    with pytest.raises(ValueError):
        build_cors_params(["http://localhost:3000"], AppEnvironment.PRODUCTION)


def test_build_cors_params_blocks_localhost_regex_in_production() -> None:
    with pytest.raises(ValueError):
        build_cors_params(["regex:https://.*localhost.*"], AppEnvironment.PRODUCTION)


def test_build_cors_params_blocks_case_insensitive_localhost_regex() -> None:
    with pytest.raises(ValueError, match="localhost origins via regex"):
        build_cors_params(["regex:https://(?i)LOCALHOST.*"], AppEnvironment.PRODUCTION)


def test_build_cors_params_blocks_regex_matching_localhost_at_runtime() -> None:
    with pytest.raises(ValueError, match="matches localhost"):
        build_cors_params(["regex:https?://.*:3000"], AppEnvironment.PRODUCTION)


def test_build_cors_params_allows_vercel_preview_regex() -> None:
    result = build_cors_params(
        ["regex:https://autogpt-git-[a-z0-9-]+\\.vercel\\.app"],
        AppEnvironment.PRODUCTION,
    )

    assert result["allow_origins"] == []
    assert result["allow_origin_regex"] == (
        "^(?:https://autogpt-git-[a-z0-9-]+\\.vercel\\.app)$"
    )
