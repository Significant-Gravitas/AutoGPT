from types import SimpleNamespace
from unittest.mock import AsyncMock

import fastapi
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from fastapi.testclient import TestClient

from backend.api.features.experts import avatar_routes
from backend.copilot.rate_limit import enforce_payment_paywall


def test_generation_requires_authentication():
    app = fastapi.FastAPI()
    app.include_router(avatar_routes.router)
    response = TestClient(app).post("/avatars/generations", json={})
    assert response.status_code in (401, 403)


def test_start_generation_returns_job_and_uses_authenticated_owner(
    monkeypatch, mock_jwt_user
):
    app = fastapi.FastAPI()
    app.include_router(avatar_routes.router)
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    monkeypatch.setattr(
        avatar_routes,
        "Settings",
        lambda: SimpleNamespace(
            secrets=SimpleNamespace(gemini_api_key="test-key", openai_api_key=""),
            config=SimpleNamespace(expert_avatar_model="gemini-nano-banana-3"),
        ),
    )
    reserve, save, run = AsyncMock(), AsyncMock(), AsyncMock()
    monkeypatch.setattr(avatar_routes.avatar_jobs, "reserve_generation", reserve)
    monkeypatch.setattr(avatar_routes.avatar_jobs, "save_job", save)
    monkeypatch.setattr(avatar_routes.avatar_jobs, "run_generation", run)
    client = TestClient(app)
    response = client.post("/avatars/generations", json={"category": "finance"})
    assert response.status_code == 202
    assert response.json()["status"] == "pending"
    assert response.json()["avatar_url"] is None
    owner = reserve.call_args.args[0]
    assert owner
    assert save.call_args.args[0] == owner
    assert run.call_args.args[0] == owner
    assert str(run.call_args.args[1].id) == response.json()["id"]
    invalid = client.post(
        "/avatars/generations", json={"category": "otto", "user_id": "another-user"}
    )
    assert invalid.status_code == 422
    assert reserve.await_count == 1


@pytest.mark.parametrize(
    "model, gemini_key, openai_key, status",
    [
        ("gemini-nano-banana-3", "g-key", "", 202),
        ("gemini-nano-banana-3", "", "o-key", 503),
        ("gpt-image-2.6-flare", "", "o-key", 202),
        ("gpt-image-2.6-flare", "g-key", "", 503),
    ],
)
def test_generation_needs_the_key_of_the_configured_model_before_taking_a_slot(
    monkeypatch, mock_jwt_user, model, gemini_key, openai_key, status
):
    app = fastapi.FastAPI()
    app.include_router(avatar_routes.router)
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    monkeypatch.setattr(
        avatar_routes,
        "Settings",
        lambda: SimpleNamespace(
            secrets=SimpleNamespace(
                gemini_api_key=gemini_key, openai_api_key=openai_key
            ),
            config=SimpleNamespace(expert_avatar_model=model),
        ),
    )
    reserve = AsyncMock()
    monkeypatch.setattr(avatar_routes.avatar_jobs, "reserve_generation", reserve)
    monkeypatch.setattr(avatar_routes.avatar_jobs, "save_job", AsyncMock())
    monkeypatch.setattr(avatar_routes.avatar_jobs, "run_generation", AsyncMock())

    response = TestClient(app).post("/avatars/generations", json={})

    assert response.status_code == status
    assert reserve.await_count == (1 if status == 202 else 0)
