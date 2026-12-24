"""The admin OAuth app routes against a real Postgres: what is stored, what
is never read back, and that registering the Local PC executor's app never
changes a row that is already there.

Needs only the database (no ``server`` fixture): the fixture connects itself.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import fastapi
import httpx
import pytest
import pytest_asyncio
import pytest_mock
from autogpt_libs.api_key.keysmith import APIKeySmith
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.enums import APIKeyPermission
from prisma.models import (
    OAuthAccessToken,
    OAuthApplication,
    OAuthAuthorizationCode,
    OAuthRefreshToken,
)

from backend.api.external.v2 import mcp_host
from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.features import oauth_registration
from backend.api.features.local_executor.oauth_app import (
    ensure_local_executor_oauth_app,
)
from backend.api.rest_api import app as rest_app
from backend.data import db
from backend.data.auth import oauth as oauth_data

from . import oauth_admin_db
from .oauth_admin_models import UpdateOAuthAppRequest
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


async def _grant(app_id: str, user_id: str, scopes: list[str]) -> dict[str, str]:
    """An access token, a refresh token and an unspent code carrying
    ``scopes``, as a sign-in through the app would leave them."""
    later = datetime.now(UTC) + timedelta(hours=1)
    held = {"applicationId": app_id, "userId": user_id, "scopes": scopes}
    access = await OAuthAccessToken.prisma().create(
        data={**held, "token": uuid.uuid4().hex, "expiresAt": later}
    )
    refresh = await OAuthRefreshToken.prisma().create(
        data={**held, "token": uuid.uuid4().hex, "expiresAt": later}
    )
    code = await OAuthAuthorizationCode.prisma().create(
        data={
            **held,
            "code": uuid.uuid4().hex,
            "expiresAt": later,
            "redirectUri": "https://zapier.com/callback",
            # Spent, as the code of a sign-in that went through is.
            "usedAt": datetime.now(UTC),
        }
    )
    return {"access": access.id, "refresh": refresh.id, "code": code.id}


async def _is_live(grant: dict[str, str]) -> dict[str, bool]:
    access = await OAuthAccessToken.prisma().find_unique(where={"id": grant["access"]})
    refresh = await OAuthRefreshToken.prisma().find_unique(
        where={"id": grant["refresh"]}
    )
    code = await OAuthAuthorizationCode.prisma().find_unique(
        where={"id": grant["code"]}
    )
    return {
        "access": access is not None and access.revokedAt is None,
        "refresh": refresh is not None and refresh.revokedAt is None,
        "code": code is not None,
    }


_ALL_LIVE = {"access": True, "refresh": True, "code": True}
_ALL_ENDED = {"access": False, "refresh": False, "code": False}


@pytest.mark.asyncio(loop_scope="session")
async def test_taking_a_scope_away_ends_the_grants_that_carry_it(
    api: httpx.AsyncClient, admin_id: str
):
    """A token is checked against its own scopes and a refresh renews them,
    so a grant made before the scope was removed would otherwise keep it."""
    app = (await api.post("/admin/apps", json=_NEW_APP)).json()
    other = (await api.post("/admin/apps", json=_NEW_APP)).json()
    both = await _grant(app["id"], admin_id, ["EXECUTE_GRAPH", "READ_GRAPH"])
    kept_scope_only = await _grant(app["id"], admin_id, ["READ_GRAPH"])
    another_apps = await _grant(other["id"], admin_id, ["EXECUTE_GRAPH"])

    renamed = await api.patch(f"/admin/apps/{app['id']}", json={"name": "Zapier 2"})

    assert renamed.status_code == 200
    assert await _is_live(both) == _ALL_LIVE

    narrowed = await api.patch(
        f"/admin/apps/{app['id']}", json={"scopes": ["READ_GRAPH"]}
    )

    assert narrowed.status_code == 200
    assert await _is_live(both) == _ALL_ENDED
    assert await _is_live(kept_scope_only) == _ALL_LIVE
    assert await _is_live(another_apps) == _ALL_LIVE


@pytest.mark.asyncio(loop_scope="session")
async def test_a_refresh_under_way_cannot_keep_a_scope_taken_away(
    api: httpx.AsyncClient, admin_id: str, mocker: pytest_mock.MockerFixture
):
    """A refresh claims its token, then mints the replacements with the same
    scopes. The scope is taken away between the two here. The claim and the
    mint are one transaction, so the clean-up waits on the claimed token until
    the pair is committed; it then ends the whole family, the new pair with
    it, whether or not the refresh saw the family end."""
    app = (await api.post("/admin/apps", json=_NEW_APP)).json()
    held = await oauth_data.create_refresh_token(
        app["id"],
        admin_id,
        [APIKeyPermission.EXECUTE_GRAPH, APIKeyPermission.READ_GRAPH],
    )
    mint = oauth_data.create_refresh_token
    narrowing: list[asyncio.Task[httpx.Response]] = []

    async def narrow_then_mint(*args, **kwargs):
        narrowing.append(
            asyncio.create_task(
                api.patch(f"/admin/apps/{app['id']}", json={"scopes": ["READ_GRAPH"]})
            )
        )
        # Let the clean-up start, so it reaches the claimed token first.
        await asyncio.sleep(0.5)
        return await mint(*args, **kwargs)

    mocker.patch.object(
        oauth_data, "create_refresh_token", side_effect=narrow_then_mint
    )

    try:
        await oauth_data.refresh_tokens(held.token.get_secret_value(), app["id"])
    except oauth_data.RefreshTokenFamilyRevokedError:
        pass
    [narrowed] = [await task for task in narrowing]
    assert narrowed.status_code == 200

    assert (
        await OAuthRefreshToken.prisma().count(
            where={"applicationId": app["id"], "revokedAt": None}
        ),
        await OAuthAccessToken.prisma().count(
            where={"applicationId": app["id"], "revokedAt": None}
        ),
    ) == (0, 0)


@pytest.mark.asyncio
async def test_grants_are_ended_before_the_app_is_changed(
    mocker: pytest_mock.MockerFixture,
):
    """Were the app narrowed first, an update that failed straight after would
    leave grants holding more than the app allows, with nothing to end them."""
    order: list[str] = []

    async def end_grants(*_args) -> None:
        order.append("end grants")

    async def fail_to_update(**_kwargs) -> None:
        order.append("change the app")
        raise RuntimeError("the database went away")

    mocker.patch.object(oauth_admin_db, "_end_grants_beyond", side_effect=end_grants)
    table = MagicMock()
    table.update = AsyncMock(side_effect=fail_to_update)
    mocker.patch.object(OAuthApplication, "prisma", return_value=table)

    with pytest.raises(RuntimeError):
        await oauth_admin_db.update_oauth_app(
            "app-1", UpdateOAuthAppRequest(scopes=[APIKeyPermission.READ_GRAPH])
        )

    assert order == ["end grants", "change the app"]


@pytest.mark.asyncio(loop_scope="session")
async def test_the_next_save_finishes_a_clean_up_that_was_cut_short(
    api: httpx.AsyncClient, admin_id: str, mocker: pytest_mock.MockerFixture
):
    """A sign-in that completes between the first clean-up and the app's change
    is left to the second clean-up. If that one fails, the update fails with
    the app narrowed and that grant still live: nothing retries by itself. The
    clean-up goes by what the app allows and runs on every update, so the
    next save of anything ends it."""
    app = (await api.post("/admin/apps", json=_NEW_APP)).json()
    narrow = UpdateOAuthAppRequest(scopes=[APIKeyPermission.READ_GRAPH])
    end_grants = oauth_admin_db._end_grants_beyond
    signed_in_between: dict[str, str] = {}

    async def end_grants_once_then_fail(app_id: str, allowed: list) -> None:
        if signed_in_between:
            raise RuntimeError("the database went away")
        await end_grants(app_id, allowed)
        signed_in_between.update(
            await _grant(app["id"], admin_id, ["EXECUTE_GRAPH", "READ_GRAPH"])
        )

    cut_short = mocker.patch.object(
        oauth_admin_db, "_end_grants_beyond", side_effect=end_grants_once_then_fail
    )
    with pytest.raises(RuntimeError):
        await oauth_admin_db.update_oauth_app(app["id"], narrow)

    row = await OAuthApplication.prisma().find_unique_or_raise(where={"id": app["id"]})
    assert row.scopes == ["READ_GRAPH"]
    assert await _is_live(signed_in_between) == _ALL_LIVE

    mocker.stop(cut_short)
    # Any later save, since the page sends only the fields that changed and
    # the scopes no longer differ from the app's.
    await oauth_admin_db.update_oauth_app(
        app["id"], UpdateOAuthAppRequest(name="Zapier 2")
    )

    assert await _is_live(signed_in_between) == _ALL_ENDED


@pytest.mark.asyncio(loop_scope="session")
async def test_taking_a_redirect_uri_away_drops_the_codes_waiting_there(
    api: httpx.AsyncClient, admin_id: str
):
    """The token endpoint holds a code to the address it was issued for, not
    to the app's list, so one issued just before would still be exchanged."""
    removed, kept = "https://zapier.com/callback", "https://zapier.com/v2/callback"
    app = (
        await api.post(
            "/admin/apps", json={**_NEW_APP, "redirect_uris": [removed, kept]}
        )
    ).json()

    async def waiting_code(redirect_uri: str) -> str:
        code = await OAuthAuthorizationCode.prisma().create(
            data={
                "applicationId": app["id"],
                "userId": admin_id,
                "scopes": ["READ_GRAPH"],
                "code": uuid.uuid4().hex,
                "expiresAt": datetime.now(UTC) + timedelta(minutes=10),
                "redirectUri": redirect_uri,
            }
        )
        return code.id

    at_removed, at_kept = await waiting_code(removed), await waiting_code(kept)

    renamed = await api.patch(f"/admin/apps/{app['id']}", json={"name": "Zapier 2"})
    assert renamed.status_code == 200
    assert await OAuthAuthorizationCode.prisma().find_unique(where={"id": at_removed})

    narrowed = await api.patch(
        f"/admin/apps/{app['id']}", json={"redirect_uris": [kept]}
    )

    assert narrowed.status_code == 200
    assert (
        await OAuthAuthorizationCode.prisma().find_unique(where={"id": at_removed})
        is None
    )
    assert await OAuthAuthorizationCode.prisma().find_unique(where={"id": at_kept})


@pytest.mark.asyncio(loop_scope="session")
async def test_the_next_save_drops_a_code_left_at_a_removed_redirect_uri(
    api: httpx.AsyncClient, admin_id: str
):
    """An update that removes an address changes the app's row before it drops
    the codes waiting there. If that drop fails, the address is gone and its
    code can still be exchanged. The row is written directly here to leave
    exactly that; the next save of anything drops the code."""
    removed, kept = "https://zapier.com/callback", "https://zapier.com/v2/callback"
    app = (
        await api.post(
            "/admin/apps", json={**_NEW_APP, "redirect_uris": [removed, kept]}
        )
    ).json()
    waiting = {
        "applicationId": app["id"],
        "userId": admin_id,
        "scopes": ["READ_GRAPH"],
        "expiresAt": datetime.now(UTC) + timedelta(minutes=10),
    }
    at_removed = await OAuthAuthorizationCode.prisma().create(
        data={**waiting, "code": uuid.uuid4().hex, "redirectUri": removed}
    )
    at_kept = await OAuthAuthorizationCode.prisma().create(
        data={**waiting, "code": uuid.uuid4().hex, "redirectUri": kept}
    )
    await OAuthApplication.prisma().update(
        where={"id": app["id"]}, data={"redirectUris": {"set": [kept]}}
    )

    renamed = await api.patch(f"/admin/apps/{app['id']}", json={"name": "Zapier 2"})

    assert renamed.status_code == 200
    codes = OAuthAuthorizationCode.prisma()
    assert await codes.find_unique(where={"id": at_removed.id}) is None
    assert await codes.find_unique(where={"id": at_kept.id})


@pytest.mark.asyncio(loop_scope="session")
async def test_adding_a_scope_ends_no_grant(api: httpx.AsyncClient, admin_id: str):
    app = (await api.post("/admin/apps", json=_NEW_APP)).json()
    grant = await _grant(app["id"], admin_id, ["EXECUTE_GRAPH", "READ_GRAPH"])

    widened = await api.patch(
        f"/admin/apps/{app['id']}",
        json={"scopes": ["EXECUTE_GRAPH", "READ_GRAPH", "IDENTITY"]},
    )

    assert widened.status_code == 200
    assert await _is_live(grant) == _ALL_LIVE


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
    api: httpx.AsyncClient, admin_id: str
):
    created = (await api.post("/admin/apps", json=_NEW_APP)).json()
    grant = await _grant(created["id"], admin_id, ["EXECUTE_GRAPH"])
    assert await _is_live(grant) == _ALL_LIVE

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
    # The dialog says deleting signs everyone out: the grants go with the app.
    held = {"applicationId": created["id"]}
    assert await OAuthAccessToken.prisma().count(where=held) == 0
    assert await OAuthRefreshToken.prisma().count(where=held) == 0
    assert await OAuthAuthorizationCode.prisma().count(where=held) == 0


@pytest.mark.asyncio(loop_scope="session")
async def test_deleting_an_app_removes_its_logo_file(
    api: httpx.AsyncClient, mocker: pytest_mock.MockerFixture
):
    """The logo is a file in the media bucket: deleting the row can't reach
    it, and afterwards nothing knows where it is."""
    created = (await api.post("/admin/apps", json=_NEW_APP)).json()
    logo = (
        "https://storage.googleapis.com/media/"
        f"oauth-apps/{created['id']}/logo/logo.png"
    )
    await OAuthApplication.prisma().update(
        where={"id": created["id"]}, data={"logoUrl": logo}
    )
    remove_logo = mocker.patch.object(
        oauth_admin_db, "_delete_app_current_logo_file", new_callable=AsyncMock
    )

    deleted = await api.delete(f"/admin/apps/{created['id']}")

    assert deleted.status_code == 204
    remove_logo.assert_awaited_once()
    removed_for = remove_logo.await_args.args[0]
    assert (removed_for.id, removed_for.logo_url) == (created["id"], logo)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_list_is_newest_first_and_paged(api: httpx.AsyncClient):
    tag = uuid.uuid4().hex[:8]
    ids = [
        (await api.post("/admin/apps", json={**_NEW_APP, "name": f"{tag} {n}"})).json()[
            "id"
        ]
        for n in range(3)
    ]
    # Their own creation times could fall in one millisecond, and a tie is
    # ordered by ID.
    start = datetime.now(UTC)
    for n, app_id in enumerate(ids):
        await OAuthApplication.prisma().update(
            where={"id": app_id}, data={"createdAt": start + timedelta(seconds=n)}
        )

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
        assert answer["problems"] == ["it is turned off"]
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


@pytest.mark.asyncio(loop_scope="session")
async def test_the_executor_row_an_install_registered_is_ready_and_left_alone(
    api: httpx.AsyncClient, executor_client_id: str
):
    """The installer registers the app before any account exists, so with no
    owner. That row is the deployment's own app, which a computer signs in
    through (oauth_local_pc_app_test.py), so there is nothing to repair: the
    card reports it ready and registering here leaves it as it is."""
    assert await ensure_local_executor_oauth_app(None) == "created"
    try:
        row = await OAuthApplication.prisma().find_unique_or_raise(
            where={"clientId": executor_client_id}
        )
        checked = (await api.get("/admin/local-executor")).json()
        registered = (await api.post("/admin/local-executor")).json()
        after = await OAuthApplication.prisma().find_unique_or_raise(
            where={"clientId": executor_client_id}
        )
    finally:
        await OAuthApplication.prisma().delete_many(
            where={"clientId": executor_client_id}
        )

    for answer in (checked, registered):
        assert answer["registered"] is True
        assert answer["problems"] == []
    assert registered["outcome"] == "existing"
    assert row.ownerId is None
    assert after == row


@pytest.mark.asyncio(loop_scope="session")
async def test_the_mcp_check_lists_an_app_only_while_a_client_can_sign_in_through_it(
    api: httpx.AsyncClient,
):
    scopes = mcp_scopes()
    created = (
        await api.post("/admin/apps", json={**_NEW_APP, "scopes": scopes})
    ).json()
    listing = {
        "id": created["id"],
        "name": "Zapier",
        "client_id": created["client_id"],
    }

    async def check() -> dict:
        response = await api.get("/admin/mcp")
        assert response.status_code == 200
        return response.json()

    async def change(**fields) -> None:
        changed = await api.patch(f"/admin/apps/{created['id']}", json=fields)
        assert changed.status_code == 200

    usable = await check()
    assert usable["scopes"] == scopes
    assert listing in usable["apps"]

    await change(is_active=False)
    assert listing not in (await check())["apps"]

    await change(is_active=True)
    assert listing in (await check())["apps"]

    await change(scopes=scopes[:-1])
    assert listing not in (await check())["apps"]

    await change(scopes=scopes)
    assert listing in (await check())["apps"]

    # No route changes an app's grant types, but a row can lack one.
    await OAuthApplication.prisma().update(
        where={"id": created["id"]},
        data={"grantTypes": {"set": ["authorization_code"]}},
    )
    assert listing not in (await check())["apps"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_client_that_registered_itself_is_listed_with_no_owner_and_is_no_app_to_hand_out(
    api: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
):
    name = f"Claude Code {uuid.uuid4().hex[:8]}"
    registered = await oauth_data.register_public_client(
        name=name,
        redirect_uris=["http://127.0.0.1:8765/callback"],
        grant_types=["authorization_code", "refresh_token"],
        scopes=[APIKeyPermission(scope) for scope in mcp_scopes()],
    )
    config = oauth_registration.settings.config
    try:
        listed = (await api.get("/admin/apps", params={"search": name})).json()["apps"]
        # Set both ways: a developer's own .env may turn it on.
        monkeypatch.setattr(config, "oauth_dynamic_client_registration", False)
        off = (await api.get("/admin/mcp")).json()
        monkeypatch.setattr(config, "oauth_dynamic_client_registration", True)
        on = (await api.get("/admin/mcp")).json()
    finally:
        await OAuthApplication.prisma().delete(where={"id": registered.id})

    assert [
        (app["client_id"], app["owner_id"], app["owner_email"], app["is_public"])
        for app in listed
    ] == [(registered.client_id, None, None, True)]
    assert (off["self_registration"], on["self_registration"]) == (False, True)
    for check in (off, on):
        assert registered.client_id not in [app["client_id"] for app in check["apps"]]


@pytest.mark.asyncio(loop_scope="session")
async def test_the_mcp_check_names_the_servers_own_host_when_it_has_one(
    api: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
):
    config = mcp_host.settings.config
    monkeypatch.setattr(config, "mcp_base_url", "https://mcp.example.com")
    own_host = (await api.get("/admin/mcp")).json()
    monkeypatch.setattr(config, "mcp_base_url", "")
    platform_host = (await api.get("/admin/mcp")).json()

    assert own_host["server_url"] == "https://mcp.example.com/mcp"
    assert platform_host["server_url"].endswith("/api/v2/mcp/")
    assert "mcp.example.com" not in platform_host["server_url"]
