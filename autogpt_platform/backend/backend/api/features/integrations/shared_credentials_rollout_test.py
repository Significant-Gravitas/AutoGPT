"""A team's and the organization's connections once the organization's
collaboration access is switched off: its admins can still remove them, and
can't list, add or give one."""

from unittest.mock import AsyncMock

import pytest
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from fastapi import FastAPI, HTTPException, Request
from httpx import ASGITransport, AsyncClient

from backend.api import org_rollout
from backend.api.features.integrations import shared_credentials_routes as routes
from backend.data.entitlement import enforce_payment_paywall


@pytest.fixture
def app(monkeypatch, mocker) -> FastAPI:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    mocker.patch.object(
        org_rollout,
        "get_user_default_team",
        AsyncMock(return_value=("personal", "default-team")),
    )

    async def resolve(request: Request, jwt_payload: dict) -> RequestContext:
        return RequestContext(
            user_id=jwt_payload["sub"],
            org_id=request.headers.get("X-Org-Id", "personal"),
            team_id=request.headers.get("X-Team-Id") or None,
            is_org_owner=False,
            is_org_admin=True,
            is_org_billing_manager=False,
            is_team_admin=False,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )

    mocker.patch.object(
        org_rollout, "resolve_request_context", AsyncMock(side_effect=resolve)
    )
    app = FastAPI()
    org_rollout.install_org_rollout_boundary(app)
    app.dependency_overrides[get_jwt_payload] = lambda: {"sub": "admin"}
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    app.include_router(routes.router)
    return app


@pytest.mark.asyncio
async def test_with_collaboration_off_its_admins_can_only_remove_connections(
    app: FastAPI, mocker
):
    removal = mocker.patch.object(
        routes.access,
        "get_manageable_shared_credential",
        AsyncMock(side_effect=HTTPException(status_code=404)),
    )
    refused_handlers = [
        mocker.patch.object(routes.access, name, AsyncMock())
        for name in (
            "list_usable_shared_credentials",
            "add_shared_credential",
            "give_credential",
        )
    ]
    headers = {"X-Org-Id": "shared"}
    key = {"type": "api_key", "provider": "openai", "api_key": "sk-test"}
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        removed = await client.delete("/shared-credentials/cred-1", headers=headers)
        refused = [
            await client.get("/shared-credentials", headers=headers),
            await client.post(
                "/openai/shared-credentials",
                headers=headers,
                json={"credentials": key},
            ),
            await client.post("/credentials/cred-2/give", headers=headers, json={}),
        ]

    # The removal reached its own role check; listing, adding and giving were
    # refused before their handlers ran.
    removal.assert_awaited_once_with("admin", "shared", "cred-1")
    assert removed.status_code == 404
    assert [response.status_code for response in refused] == [403, 403, 403]
    for handler in refused_handlers:
        handler.assert_not_awaited()
