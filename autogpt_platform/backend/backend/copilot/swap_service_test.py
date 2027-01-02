"""The swap proxy's service answers the two swap methods and nothing else."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from starlette.routing import Route

from backend.copilot.swap_credentials import NoLiveBox, SwapCredential
from backend.copilot.swap_service import SwapCredentialService
from backend.data.db_manager import DatabaseManager
from backend.util import service_auth
from backend.util.service import EXPOSED_FLAG, AppService, UnhealthyServiceError
from backend.util.settings import Settings

_SWAP_METHODS = {"get_swap_bindings", "resolve_swap_credential"}


@pytest.fixture(scope="module")
def client():
    # Not entered as a context manager: the lifespan (database, Redis) is not
    # what is under test, the routes are. Calls carry the internal key, as the
    # swap proxy's do.
    settings = Settings()
    settings.secrets.internal_api_key = "swap-service-test-key-0123456789abcdef"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(service_auth, "Settings", lambda: settings)
        yield TestClient(
            SwapCredentialService().build_fastapi_app(),
            headers=service_auth.internal_auth_headers(),
        )


def _database_manager_methods() -> list[str]:
    return sorted(
        name
        for name, attr in vars(DatabaseManager).items()
        if getattr(attr, EXPOSED_FLAG, False)
    )


def test_the_only_rpc_routes_are_the_two_swap_methods():
    app = SwapCredentialService().build_fastapi_app()
    posts = {
        route.path.lstrip("/")
        for route in app.routes
        if isinstance(route, Route) and "POST" in (route.methods or ())
    }
    assert posts == _SWAP_METHODS | {"health_check", "health_check_async"}


def test_it_starts_no_flag_client_and_closes_one_a_swap_built():
    """Most swaps never read a flag, so none of them waits for PostHog."""
    assert SwapCredentialService.reads_feature_flags is False
    with (
        patch("backend.copilot.swap_service.shutdown_feature_flags") as closed,
        patch.object(AppService, "cleanup") as cleaned_up,
    ):
        SwapCredentialService().cleanup()
    closed.assert_called_once_with()
    cleaned_up.assert_called_once_with()


def test_the_swap_methods_are_no_longer_on_database_manager():
    assert _SWAP_METHODS.isdisjoint(_database_manager_methods())


def test_every_database_manager_method_is_refused(client):
    methods = _database_manager_methods()
    assert "get_user_credentials" in methods  # the list is the real one
    answered = [
        method
        for method in methods
        if client.post(f"/{method}", json={"user_id": "user-1"}).status_code
        not in (404, 405)
    ]
    assert answered == []


def test_resolve_swap_credential_answers(client):
    credential = SwapCredential(
        name="github",
        values={"cred-a": "ghp_a"},
        allowed_hosts=["github.com"],
        scrub_only={"cred-b": "ghp_b"},
        incomplete=True,
    )
    with patch(
        "backend.copilot.swap_service.resolve_swap_credential",
        AsyncMock(return_value=credential),
    ) as resolve:
        response = client.post(
            "/resolve_swap_credential",
            json={
                "user_id": "user-1",
                "name": "github",
                "host": "github.com",
                "box": "box-1",
            },
        )
    assert response.status_code == 200
    # As ``swap_proxy/swap_proxy/source_test.py`` has it.
    assert response.json() == {
        "name": "github",
        "values": {"cred-a": "ghp_a"},
        "allowed_hosts": ["github.com"],
        "scrub_only": {"cred-b": "ghp_b"},
        "incomplete": True,
    }
    resolve.assert_awaited_once_with("user-1", "github", "github.com", "box-1")


def test_resolve_swap_credential_answers_none(client):
    with patch(
        "backend.copilot.swap_service.resolve_swap_credential",
        AsyncMock(return_value=None),
    ):
        response = client.post(
            "/resolve_swap_credential",
            json={
                "user_id": "user-1",
                "name": "github",
                "host": "evil.test",
                "box": "box-1",
            },
        )
    assert response.status_code == 200
    assert response.json() is None


def test_get_swap_bindings_answers(client):
    response = client.post("/get_swap_bindings", json={})
    assert response.status_code == 200
    assert "github" in response.json()


@pytest.mark.asyncio
async def test_health_check_runs_a_query_not_just_the_connected_flag():
    """``is_connected`` only says an engine object exists, so a wedged one
    would read healthy."""
    query = AsyncMock(side_effect=RuntimeError("engine is wedged"))
    with (
        patch("backend.copilot.swap_service.db.is_connected", return_value=True),
        patch("backend.copilot.swap_service.db.query_raw_with_schema", query),
        pytest.raises(UnhealthyServiceError, match="wedged"),
    ):
        await SwapCredentialService().health_check()
    query.assert_awaited_once()


def test_a_box_that_is_not_live_is_an_error_not_an_answer(client):
    """The proxy reads an error as "cannot say" and refuses that connection's
    responses; ``None`` would read as "not connected" and pass them on."""
    with patch(
        "backend.copilot.swap_service.resolve_swap_credential",
        AsyncMock(side_effect=NoLiveBox("no live box")),
    ):
        response = client.post(
            "/resolve_swap_credential",
            json={
                "user_id": "user-1",
                "name": "github",
                "host": "github.com",
                "box": "box-stale",
            },
        )
    assert response.status_code == 404
