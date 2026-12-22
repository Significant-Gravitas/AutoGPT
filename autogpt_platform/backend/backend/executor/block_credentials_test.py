"""Both direct block-execute routes run a block on the caller's stored credentials.

These drive the routes against the real credential store, whose credential a run
may use is decided there, and run each block in a process of its own, as the
routes do, so a credential has to reach that process to be used.
"""

import asyncio
import gc
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import fastapi
import httpx
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from prisma.enums import APIKeyPermission
from pydantic import SecretStr

from backend.api.external.middleware import require_auth
from backend.api.external.v1.routes import v1_router
from backend.api.features.blocks.routes import router as blocks_router
from backend.api.utils.exceptions import add_exception_handlers
from backend.blocks._base import AnyBlockSchema
from backend.blocks.airtable.bases import AirtableListBasesBlock
from backend.blocks.anysearch.search import AnySearchBlock
from backend.blocks.code_executor import ExecuteCodeBlock
from backend.data.auth.base import APIAuthorizationInfo
from backend.data.model import APIKeyCredentials
from backend.data.user import get_or_create_user
from backend.executor import block_credentials
from backend.executor.block_credentials import BlockCredentials
from backend.executor.direct_block_execution import start_run_parent, stop_run_parent
from backend.integrations.credentials_store import (
    RETIRED_SYSTEM_CREDENTIALS,
    IntegrationCredentialsStore,
    e2b_credentials,
)
from backend.util.test import SpinTestServer

ROUTES = ["internal", "external"]


@pytest.fixture
async def caller(server: SpinTestServer) -> str:
    return await _user()


@pytest.fixture
def spend(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Every run here costs something, so a run that gets as far as the charge shows."""
    spend_credits = AsyncMock(return_value=95)
    monkeypatch.setattr(
        "backend.executor.utils.block_usage_cost", lambda *_a, **_k: (5, {})
    )
    monkeypatch.setattr(
        "backend.executor.utils.get_user_credit_model",
        AsyncMock(return_value=MagicMock(spend_credits=spend_credits)),
    )
    return spend_credits


@pytest.fixture
def sandboxes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Where ``ExecuteCodeBlock`` marks each sandbox it opens, from the run's own
    process. The stub answers with the E2B key it was given."""
    opened = tmp_path / "sandboxes"
    opened.touch()

    async def _execute_code(self, *, api_key: str, **_kwargs):
        with open(opened, "a") as marks:
            marks.write("opened\n")
        return [], api_key, "", "", None, []

    monkeypatch.setattr(ExecuteCodeBlock, "execute_code", _execute_code)
    return opened


@pytest.fixture
def airtable_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Where ``AirtableListBasesBlock`` marks each run, from the run's own process,
    with the provider of the credential it was given."""
    runs = tmp_path / "airtable-runs"
    runs.touch()

    async def _run(self, input_data, *, credentials, **_kwargs):
        with open(runs, "a") as marks:
            marks.write(f"{credentials.provider}\n")
        yield "bases", []

    monkeypatch.setattr(AirtableListBasesBlock, "run", _run)
    return runs


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("route", ROUTES)
async def test_a_block_that_needs_credentials_runs_on_the_callers_stored_credential(
    route: str, caller: str, spend: AsyncMock, sandboxes: Path
):
    credential = await _store_key(caller)

    response = await _execute(
        route, caller, ExecuteCodeBlock(), _code_input(credential)
    )

    assert response.status_code == 200, response.text
    assert response.json()["response"] == [credential.api_key.get_secret_value()]
    assert sandboxes.read_text() == "opened\n"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "credential, refusal",
    [
        ("missing", "needs credentials in field 'credentials'"),
        ("another user's", "field 'credentials' are not in your account"),
        ("the platform's", "field 'credentials' are the platform's own"),
        ("a retired platform key's", "Connect your own Ideogram API key"),
    ],
)
async def test_a_credential_the_caller_cannot_use_is_refused_before_the_charge(
    route: str,
    credential: str,
    refusal: str,
    caller: str,
    spend: AsyncMock,
    sandboxes: Path,
):
    if credential == "missing":
        block_input = {"code": "print(1)"}
    elif credential == "another user's":
        block_input = _code_input(await _store_key(await _user()))
    elif credential == "a retired platform key's":
        block_input = _code_input(
            e2b_credentials.model_copy(
                update={"id": next(iter(RETIRED_SYSTEM_CREDENTIALS))}
            )
        )
    else:
        block_input = _code_input(e2b_credentials)

    response = await _execute(route, caller, ExecuteCodeBlock(), block_input)

    assert response.status_code == 400, response.text
    assert refusal in response.json()["detail"]
    spend.assert_not_awaited()
    assert sandboxes.read_text() == ""


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("route", ROUTES)
async def test_an_expired_stored_key_is_refused_before_the_charge(
    route: str, caller: str, spend: AsyncMock, sandboxes: Path
):
    credential = await _store_key(caller, expires_at=int(time.time()) - 60)

    response = await _execute(
        route, caller, ExecuteCodeBlock(), _code_input(credential)
    )

    assert response.status_code == 400, response.text
    assert "expired" in response.json()["detail"]
    spend.assert_not_awaited()
    assert sandboxes.read_text() == ""


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "provider, fits", [("airtable", True), ("github", False)], ids=["own", "other"]
)
async def test_a_stored_credential_runs_only_where_its_field_takes_its_provider(
    route: str,
    provider: str,
    fits: bool,
    caller: str,
    spend: AsyncMock,
    airtable_runs: Path,
):
    """The Airtable block's field is an untyped CredentialsMetaInput, so only its
    field info holds a stored credential to Airtable."""
    credential = await _store_key(caller, provider)

    response = await _execute(
        route,
        caller,
        AirtableListBasesBlock(),
        {"credentials": _credentials_meta(credential)},
    )

    if fits:
        assert response.status_code == 200, response.text
        spend.assert_awaited_once()
        assert airtable_runs.read_text() == "airtable\n"
    else:
        assert response.status_code == 400, response.text
        assert "not of the provider and type" in response.json()["detail"]
        spend.assert_not_awaited()
        assert airtable_runs.read_text() == ""


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("auth", [{"auth": "anonymous"}, {}], ids=["chosen", "default"])
@pytest.mark.parametrize("leftover", [False, True], ids=["none", "stale"])
async def test_a_block_whose_credentials_are_optional_runs_without_any(
    route: str,
    auth: dict,
    leftover: bool,
    caller: str,
    spend: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """Anonymous AnySearch ignores a credential it doesn't use, even one that's gone."""

    async def _search(self, credentials, payload):
        return {"code": 0, "message": "success", "data": {"results": []}}

    monkeypatch.setattr(AnySearchBlock, "_search", _search)
    block_input: dict = {"query": "q", **auth}
    if leftover:
        block_input["credentials"] = {
            "id": str(uuid.uuid4()),
            "provider": "anysearch",
            "type": "api_key",
            "title": "Deleted key",
        }

    response = await _execute(
        route,
        caller,
        AnySearchBlock(),
        block_input,
        scopes=(APIKeyPermission.EXECUTE_BLOCK,),
    )

    assert response.status_code == 200, response.text
    assert response.json()["results"] == [[]]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("route", ROUTES)
async def test_a_credential_another_run_holds_answers_409_without_waiting_it_out(
    route: str,
    caller: str,
    spend: AsyncMock,
    sandboxes: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    async def _held_by_another_run(*_args, **_kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(
        "backend.executor.block_credentials._get_node_credentials",
        _held_by_another_run,
    )
    monkeypatch.setattr(
        "backend.executor.block_credentials.DIRECT_CREDENTIALS_WAIT_SECONDS", 0.2
    )
    credential = await _store_key(caller)

    response = await asyncio.wait_for(
        _execute(route, caller, ExecuteCodeBlock(), _code_input(credential)),
        timeout=10,
    )

    assert response.status_code == 409, response.text
    spend.assert_not_awaited()
    assert sandboxes.read_text() == ""


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("route", ROUTES)
async def test_a_credential_the_block_refreshes_as_it_runs_is_refused_before_the_charge(
    route: str,
    caller: str,
    spend: AsyncMock,
    sandboxes: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """A provider-runtime OAuth lease lives in the server's process, so the run's
    process could not keep it."""
    credential = await _store_key(caller)
    lease = MagicMock(release=AsyncMock())
    acquire = block_credentials.acquire_block_credentials

    async def _leased(*args, **kwargs) -> BlockCredentials:
        taken = await acquire(*args, **kwargs)
        taken.exec_kwargs["credential_leases"] = {"credentials": lease}
        taken.leases.append(lease)
        return taken

    monkeypatch.setattr(block_credentials, "acquire_block_credentials", _leased)

    response = await _execute(
        route, caller, ExecuteCodeBlock(), _code_input(credential)
    )

    assert response.status_code == 400, response.text
    assert "field 'credentials'" in response.json()["detail"]
    lease.release.assert_awaited_once()
    spend.assert_not_awaited()
    assert sandboxes.read_text() == ""


@pytest.mark.asyncio(loop_scope="session")
async def test_an_api_key_that_cannot_build_a_graph_cannot_use_a_stored_credential(
    caller: str, spend: AsyncMock, sandboxes: Path
):
    credential = await _store_key(caller)

    response = await _execute(
        "external",
        caller,
        ExecuteCodeBlock(),
        _code_input(credential),
        scopes=(APIKeyPermission.EXECUTE_BLOCK, APIKeyPermission.EXECUTE_GRAPH),
    )

    assert response.status_code == 403, response.text
    assert "WRITE_GRAPH" in response.json()["detail"]
    spend.assert_not_awaited()
    assert sandboxes.read_text() == ""


async def _execute(
    route: str,
    user_id: str,
    block: AnyBlockSchema,
    block_input: dict,
    scopes: tuple[APIKeyPermission, ...] = tuple(APIKeyPermission),
) -> httpx.Response:
    app = fastapi.FastAPI()
    add_exception_handlers(app)
    if route == "internal":
        app.include_router(blocks_router)
        app.dependency_overrides[get_jwt_payload] = lambda: {
            "sub": user_id,
            "role": "user",
        }
        app.dependency_overrides[get_request_context] = lambda: _request_context(
            user_id
        )
    else:
        app.include_router(v1_router)
        app.dependency_overrides[require_auth] = lambda: APIAuthorizationInfo(
            user_id=user_id,
            scopes=list(scopes),
            type="api_key",
            created_at=datetime.now(UTC),
        )
    # Without raise_app_exceptions=False a 500 surfaces as the exception, not a response.
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    # Forked here, so the run's process has the blocks as the test patched them.
    start_run_parent()
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://api") as c:
            return await c.post(f"/blocks/{block.id}/execute", json=block_input)
    finally:
        stop_run_parent()
        gc.unfreeze()


async def _user() -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"direct-execute-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Direct Execute",
        }
    )
    return user.id


async def _store_key(
    user_id: str, provider: str = "e2b", expires_at: int | None = None
) -> APIKeyCredentials:
    credential = APIKeyCredentials(
        id=str(uuid.uuid4()),
        provider=provider,
        api_key=SecretStr(f"{provider}-{uuid.uuid4().hex}"),
        title="Key",
        expires_at=expires_at,
    )
    await IntegrationCredentialsStore().add_creds(user_id, credential)
    return credential


def _code_input(credential: APIKeyCredentials) -> dict:
    return {"code": "print(1)", "credentials": _credentials_meta(credential)}


def _credentials_meta(credential: APIKeyCredentials) -> dict:
    return {
        "id": credential.id,
        "provider": credential.provider,
        "type": credential.type,
        "title": credential.title,
    }


def _request_context(user_id: str) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id="test-org",
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
