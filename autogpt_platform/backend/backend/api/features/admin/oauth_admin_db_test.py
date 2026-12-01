"""The admin OAuth app routes against a real Postgres: what is stored, what
is never read back, and that registering the Local PC executor's app never
changes a row that is already there.

Needs only the database (no ``server`` fixture): the fixture connects itself.
"""

import uuid
from collections.abc import AsyncIterator

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.api_key.keysmith import APIKeySmith
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.models import OAuthApplication

from backend.api.rest_api import app as rest_app
from backend.data import db

from .oauth_admin_routes import router

app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
app.include_router(router)

_NEW_APP = {
    "name": "Zapier",
    "description": "Runs workflows from Zaps.",
    "redirect_uris": ["https://zapier.com/callback"],
    "scopes": ["EXECUTE_GRAPH", "READ_GRAPH"],
}


@pytest_asyncio.fixture(loop_scope="session")
async def admin_id() -> AsyncIterator[str]:
    """An admin of their own; deleting it takes the apps it owns."""
    owned_connection = not db.is_connected()
    if owned_connection:
        await db.connect()
    user_id = str(uuid.uuid4())
    await db.prisma.user.create(
        data={"id": user_id, "email": f"oauth-admin-{user_id}@example.com"}
    )
    try:
        yield user_id
    finally:
        await db.prisma.user.delete(where={"id": user_id})
        if owned_connection:
            await db.disconnect()


@pytest_asyncio.fixture(loop_scope="session")
async def api(admin_id: str) -> AsyncIterator[httpx.AsyncClient]:
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": admin_id,
        "role": "admin",
        "email": f"oauth-admin-{admin_id}@example.com",
    }
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_jwt_payload, None)


@pytest.fixture
def executor_client_id(monkeypatch: pytest.MonkeyPatch) -> str:
    """A client ID of this test's own, so no other test's row is in the way."""
    client_id = f"local-executor-{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID", client_id)
    return client_id


@pytest.mark.asyncio(loop_scope="session")
async def test_a_confidential_apps_secret_is_returned_once_and_never_read_back(
    api: httpx.AsyncClient, admin_id: str
):
    created = await api.post(
        "/admin/apps",
        json=_NEW_APP,
        headers={"X-Act-As-User-Id": str(uuid.uuid4())},
    )

    assert created.status_code == 201
    body = created.json()
    secret = body["client_secret"]
    assert secret.startswith("agpt_secret_")
    assert body["client_id"].startswith("agpt_client_")
    assert body["owner_id"] == admin_id
    assert body["grant_types"] == ["authorization_code", "refresh_token"]
    row = await OAuthApplication.prisma().find_unique_or_raise(where={"id": body["id"]})
    assert row.ownerId == admin_id
    assert not row.isPublic
    assert APIKeySmith().verify_key(secret, row.clientSecret, row.clientSecretSalt)

    listed = await api.get("/admin/apps", params={"search": body["client_id"]})
    updated = await api.patch(f"/admin/apps/{body['id']}", json={"name": "Zapier 2"})

    for later in (listed.text, updated.text):
        assert secret not in later
        assert row.clientSecret not in later
        assert row.clientSecretSalt not in later
    [app] = listed.json()["apps"]
    assert "client_secret" not in app
    assert app["owner_email"] == f"oauth-admin-{admin_id}@example.com"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_public_app_gets_no_secret(api: httpx.AsyncClient):
    created = await api.post("/admin/apps", json={**_NEW_APP, "is_public": True})

    assert created.status_code == 201
    assert created.json()["client_secret"] is None
    row = await OAuthApplication.prisma().find_unique_or_raise(
        where={"id": created.json()["id"]}
    )
    assert row.isPublic
    # The columns are required; a public client stores a random placeholder.
    assert row.clientSecret and row.clientSecretSalt


@pytest.mark.asyncio(loop_scope="session")
async def test_a_taken_client_id_is_a_409_and_writes_nothing(
    api: httpx.AsyncClient,
):
    client_id = f"taken-{uuid.uuid4().hex[:8]}"
    first = await api.post("/admin/apps", json={**_NEW_APP, "client_id": client_id})
    second = await api.post(
        "/admin/apps", json={**_NEW_APP, "name": "Other", "client_id": client_id}
    )

    assert first.status_code == 201
    assert second.status_code == 409
    rows = await OAuthApplication.prisma().find_many(where={"clientId": client_id})
    assert [r.name for r in rows] == ["Zapier"]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_update_changes_only_what_was_sent(api: httpx.AsyncClient):
    created = (await api.post("/admin/apps", json=_NEW_APP)).json()

    updated = await api.patch(
        f"/admin/apps/{created['id']}",
        json={"is_active": False, "scopes": ["READ_GRAPH"]},
    )

    assert updated.status_code == 200
    row = await OAuthApplication.prisma().find_unique_or_raise(
        where={"id": created["id"]}
    )
    assert (row.isActive, row.scopes) == (False, ["READ_GRAPH"])
    assert (row.name, row.description, row.redirectUris, row.isPublic) == (
        "Zapier",
        "Runs workflows from Zaps.",
        ["https://zapier.com/callback"],
        False,
    )
    assert row.clientId == created["client_id"]

    cleared = await api.patch(
        f"/admin/apps/{created['id']}", json={"description": None}
    )

    assert cleared.status_code == 200
    assert cleared.json()["description"] is None
    assert cleared.json()["is_active"] is False


@pytest.mark.asyncio(loop_scope="session")
async def test_delete_removes_the_app_and_a_second_delete_is_a_404(
    api: httpx.AsyncClient,
):
    created = (await api.post("/admin/apps", json=_NEW_APP)).json()

    first = await api.delete(f"/admin/apps/{created['id']}")
    second = await api.delete(f"/admin/apps/{created['id']}")
    patched = await api.patch(f"/admin/apps/{created['id']}", json={"name": "x"})

    assert (first.status_code, second.status_code, patched.status_code) == (
        204,
        404,
        404,
    )
    assert (
        await OAuthApplication.prisma().find_unique(where={"id": created["id"]}) is None
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_the_list_is_newest_first_and_paged(api: httpx.AsyncClient):
    tag = uuid.uuid4().hex[:8]
    ids = [
        (await api.post("/admin/apps", json={**_NEW_APP, "name": f"{tag} {n}"})).json()[
            "id"
        ]
        for n in range(3)
    ]

    first = (
        await api.get("/admin/apps", params={"search": tag, "page_size": 2})
    ).json()
    second = (
        await api.get("/admin/apps", params={"search": tag, "page_size": 2, "page": 2})
    ).json()

    assert [a["id"] for a in first["apps"] + second["apps"]] == ids[::-1]
    assert first["pagination"] == {
        "total_items": 3,
        "total_pages": 2,
        "current_page": 1,
        "page_size": 2,
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_registering_the_executor_creates_it_once_and_then_leaves_it(
    api: httpx.AsyncClient, admin_id: str, executor_client_id: str
):
    before = (await api.get("/admin/local-executor")).json()
    created = (await api.post("/admin/local-executor")).json()
    row = await OAuthApplication.prisma().find_unique_or_raise(
        where={"clientId": executor_client_id}
    )
    again = (await api.post("/admin/local-executor")).json()

    assert before["registered"] is False
    assert before["problems"] == ["it is not registered"]
    assert created["outcome"] == "created"
    assert created["registered"] is True
    assert created["problems"] == []
    assert row.ownerId == admin_id
    assert row.isPublic
    assert again["outcome"] == "existing"
    assert again["problems"] == []
    after = await OAuthApplication.prisma().find_unique_or_raise(
        where={"clientId": executor_client_id}
    )
    assert after == row


@pytest.mark.asyncio(loop_scope="session")
async def test_an_executor_row_with_a_problem_is_reported_and_left_alone(
    api: httpx.AsyncClient, executor_client_id: str
):
    await api.post("/admin/local-executor")
    row = await OAuthApplication.prisma().update(
        where={"clientId": executor_client_id},
        data={
            "isActive": False,
            "scopes": {"set": ["CONNECT_LOCAL_EXECUTOR", "READ_GRAPH"]},
        },
    )

    checked = (await api.get("/admin/local-executor")).json()
    registered = (await api.post("/admin/local-executor")).json()

    for answer in (checked, registered):
        assert answer["problems"] == ["it is turned off (isActive is false)"]
        assert answer["notes"] == [
            "it may also request READ_GRAPH, which the executor never asks for"
        ]
    assert registered["outcome"] == "existing"
    assert (
        await OAuthApplication.prisma().find_unique_or_raise(
            where={"clientId": executor_client_id}
        )
        == row
    )
