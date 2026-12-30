"""Fixtures for the tasks API against the real database: users, a client that
calls as a chosen user, and the tasks switch on or off."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext

from backend.copilot.tasks import starter
from backend.data.expert_task_fixtures import task_user
from backend.data.tenancy import tenancy_for_new_row

from . import routes


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest_asyncio.fixture(loop_scope="session")
async def other_user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def tasks_on(mocker):
    mocker.patch.object(routes, "tasks_enabled", return_value=True)
    mocker.patch.object(starter, "tasks_enabled", return_value=True)


@pytest.fixture
def tasks_off(mocker):
    return mocker.patch.object(routes, "tasks_enabled", return_value=False)


@pytest.fixture
def client_for():
    """``async with client_for(user_id) as client``: calls as that user, in
    their personal organization, or in the one (and team) named after it."""

    @asynccontextmanager
    async def open_client(
        user_id: str, org_id: str | None = None, team_id: str | None = None
    ) -> AsyncIterator[httpx.AsyncClient]:
        if org_id is None:
            org_id, _ = await tenancy_for_new_row(user_id, None)
        app = fastapi.FastAPI()
        app.include_router(routes.router, prefix="/api")
        app.dependency_overrides[get_jwt_payload] = lambda: {
            "sub": user_id,
            "role": "user",
            "email": f"{user_id}@example.invalid",
        }
        app.dependency_overrides[get_request_context] = lambda: RequestContext(
            user_id=user_id,
            org_id=org_id,
            team_id=team_id,
            is_org_owner=True,
            is_org_admin=True,
            is_org_billing_manager=False,
            is_team_admin=True,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            yield client

    return open_client
