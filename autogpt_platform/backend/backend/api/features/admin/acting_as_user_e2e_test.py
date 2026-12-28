"""An admin acting as a user (X-Act-As-User-Id), through the real app's
credentials list. The request goes out as the user, so the organization it
names is checked against the user: their own answers with their connections,
and any other, the admin's own included, is refused. Someone who isn't an
admin can't act as anyone, nor name an organization they aren't in.
"""

import uuid

import httpx
import pytest
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import SecretStr

from backend.api import org_rollout
from backend.api.features.orgs.db import get_user_default_team
from backend.api.rest_api import app
from backend.data.model import APIKeyCredentials
from backend.data.user import get_or_create_user
from backend.integrations.credential_scope import credential_scope
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util.test import SpinTestServer

CREDENTIALS = "/api/integrations/credentials"
ACT_AS = "X-Act-As-User-Id"
ORG = "X-Org-Id"
NOT_A_MEMBER = "User is not an active member of this organization"
NOT_AN_ADMIN = "Only admin users can impersonate other users"


class _Account:
    def __init__(self, user_id: str, email: str, role: str) -> None:
        self.user_id = user_id
        self.email = email
        self.role = role

    def payload(self) -> dict[str, str]:
        return {"sub": self.user_id, "role": self.role, "email": self.email}


async def _account(label: str, role: str = "user") -> _Account:
    email = f"acting-as-e2e-{label}-{uuid.uuid4().hex[:8]}@example.com"
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": email, "name": label}
    )
    return _Account(user.id, email, role)


async def _key_in_own_org(account: _Account) -> tuple[str, str]:
    """An API key the account keeps in its personal organization: that
    organization's id, and the key's."""
    org_id, _ = await get_user_default_team(account.user_id)
    assert org_id is not None
    key = APIKeyCredentials(
        provider="openai",
        api_key=SecretStr("sk-acting-as"),
        title=f"{account.email}'s key",
    )
    with credential_scope(org_id):
        await IntegrationCredentialsManager().create(account.user_id, key)
    return org_id, key.id


@pytest.fixture
async def client():
    # Restored, not cleared: the session's SpinTestServer keeps its own
    # get_user_id override on this app. The gate's boundary is installed
    # again as rest_api does, in case a test before cleared the overrides.
    previous = dict(app.dependency_overrides)
    org_rollout.install_org_rollout_boundary(app)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


async def _list(
    client: httpx.AsyncClient, account: _Account, headers: dict[str, str]
) -> httpx.Response:
    """The credentials list as *account* signs in: only their token is stood
    in for, and who the request is for is the app's to work out."""
    app.dependency_overrides[get_jwt_payload] = account.payload
    return await client.get(CREDENTIALS, headers=headers)


def _ids(response: httpx.Response) -> set[str]:
    assert response.status_code == 200, response.text
    return {credential["id"] for credential in response.json()}


@pytest.mark.asyncio(loop_scope="session")
async def test_an_admin_acting_as_a_user_gets_the_users_credentials(
    server: SpinTestServer, client: httpx.AsyncClient
):
    user = await _account("user")
    admin = await _account("admin", role="admin")
    user_org, users_key = await _key_in_own_org(user)
    admin_org, admins_key = await _key_in_own_org(admin)
    acting = {ACT_AS: user.user_id}

    # In the user's organization, and with none named, which is answered from
    # the user's own.
    for headers in ({**acting, ORG: user_org}, acting):
        listed = _ids(await _list(client, admin, headers))
        assert users_key in listed
        assert admins_key not in listed

    # Acting as the user in the admin's organization: the user's membership
    # is what's checked, and they aren't in it.
    refused = await _list(client, admin, {**acting, ORG: admin_org})
    assert refused.status_code == 403, refused.text
    assert refused.json()["detail"] == NOT_A_MEMBER

    # Without the header the admin is themselves again.
    own = _ids(await _list(client, admin, {ORG: admin_org}))
    assert admins_key in own
    assert users_key not in own


@pytest.mark.asyncio(loop_scope="session")
async def test_someone_who_isnt_an_admin_cant_reach_another_users_credentials(
    server: SpinTestServer, client: httpx.AsyncClient
):
    user = await _account("user")
    other = await _account("other")
    user_org, users_key = await _key_in_own_org(user)
    _, others_key = await _key_in_own_org(other)

    for headers in ({ACT_AS: user.user_id}, {ACT_AS: user.user_id, ORG: user_org}):
        acting = await _list(client, other, headers)
        assert acting.status_code == 403, acting.text
        assert acting.json()["detail"] == NOT_AN_ADMIN

    named = await _list(client, other, {ORG: user_org})
    assert named.status_code == 403, named.text
    assert named.json()["detail"] == NOT_A_MEMBER

    own = _ids(await _list(client, other, {}))
    assert others_key in own
    assert users_key not in own
