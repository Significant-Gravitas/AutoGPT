"""An admin turns organizations on and off for one account, and for one team
organization whoever owns it, through the real app's admin API.

Nothing reads these switches yet: until the organization gate does, a granted
account gets the same answers from the organization API as any other.
"""

import uuid

import httpx
import pytest
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.orgs.db import create_org, get_user_default_team
from backend.api.rest_api import app
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

ACCESS = "/api/admin/org-access"


class _Account:
    def __init__(self, user_id: str, email: str, role: str = "user") -> None:
        self.user_id = user_id
        self.email = email
        self.role = role

    def payload(self) -> dict[str, str]:
        return {"sub": self.user_id, "role": self.role, "email": self.email}


async def _account(label: str, role: str = "user") -> _Account:
    email = f"org-access-e2e-{label}-{uuid.uuid4().hex[:8]}@example.com"
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": email, "name": label}
    )
    return _Account(user.id, email, role)


@pytest.fixture
def flag_off(monkeypatch: pytest.MonkeyPatch, mocker) -> None:
    """The rollout flag off for every account, as PostHog answers it in
    production, and no install-wide override: only an admin's switches
    turn organizations on."""
    for name in (
        "FORCE_FLAG_SHOW_ORG_SETTINGS",
        "NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS",
        "FORCE_ALL_FLAGS",
        "NEXT_PUBLIC_FORCE_ALL_FLAGS",
    ):
        monkeypatch.delenv(name, raising=False)
    mocker.patch(
        "backend.util.feature_flag._evaluate_flag_value",
        side_effect=lambda key, user_id, default=None, **_: (
            (False, True) if key == "SHOW_ORG_SETTINGS" else (default, False)
        ),
    )


@pytest.fixture
async def client():
    # Restored, not cleared: the session's SpinTestServer keeps its own
    # get_user_id override on this app.
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


async def _as(
    client: httpx.AsyncClient, account: _Account, method: str, url: str, **kwargs
) -> httpx.Response:
    app.dependency_overrides[get_jwt_payload] = account.payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: account.user_id
    return await client.request(method, url, **kwargs)


def _routes(user_id: str, org_id: str) -> list[tuple[str, str, dict]]:
    """Every organization access route, with a body each would accept."""
    return [
        ("GET", ACCESS, {}),
        ("GET", f"{ACCESS}/users/{user_id}", {}),
        ("PUT", f"{ACCESS}/users/{user_id}", {"json": {"note": "Trial"}}),
        ("POST", f"{ACCESS}/by-email", {"json": {"email": "nobody@example.com"}}),
        ("DELETE", f"{ACCESS}/users/{user_id}", {}),
        ("GET", f"{ACCESS}/orgs/{org_id}", {}),
        ("PUT", f"{ACCESS}/orgs/{org_id}", {"json": {"note": "Invoice"}}),
        ("DELETE", f"{ACCESS}/orgs/{org_id}", {}),
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_only_an_admin_reaches_the_organization_access_routes(
    server: SpinTestServer, client: httpx.AsyncClient
):
    owner = await _account("owner")
    admin = await _account("admin", role="admin")
    org = await create_org(
        "Acme", f"acme-{uuid.uuid4().hex[:8]}", owner.user_id, description=None
    )

    for method, url, kwargs in _routes(owner.user_id, org.id):
        refused = await _as(client, owner, method, url, **kwargs)
        assert refused.status_code == 403, (method, url, refused.text)

    # None of the refused requests switched anything.
    status = await _as(client, admin, "GET", f"{ACCESS}/users/{owner.user_id}")
    assert status.status_code == 200, status.text
    assert status.json()["grant"] is None
    assert status.json()["owned_organizations"] == [
        {"org_id": org.id, "org_name": "Acme", "enabled": False}
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_admin_switches_an_account_and_its_organization_on_and_off(
    server: SpinTestServer, flag_off: None, client: httpx.AsyncClient
):
    owner = await _account("owner")
    admin = await _account("admin", role="admin")
    orgs_before = await _as(client, owner, "GET", "/api/orgs")
    assert orgs_before.status_code == 200, orgs_before.text

    granted = await _as(
        client,
        admin,
        "PUT",
        f"{ACCESS}/users/{owner.user_id}",
        json={"note": " Team plan trial "},
    )
    assert granted.status_code == 200, granted.text
    assert granted.json()["has_access"] is True
    assert granted.json()["grant"]["note"] == "Team plan trial"
    assert granted.json()["grant"]["granted_by_user_id"] == admin.user_id

    listed = await _as(client, admin, "GET", ACCESS, params={"search": owner.email})
    assert listed.status_code == 200, listed.text
    assert [g["user_id"] for g in listed.json()["grants"]] == [owner.user_id]

    # Nothing reads the grant yet: the organization API answers as before.
    refused = await _as(
        client,
        owner,
        "POST",
        "/api/orgs",
        json={"name": "Acme", "slug": f"acme-{uuid.uuid4().hex[:8]}"},
    )
    assert refused.status_code == 403, refused.text
    orgs_after = await _as(client, owner, "GET", "/api/orgs")
    assert orgs_after.json() == orgs_before.json()

    # A team organization the granted account makes is switched on at once.
    org = await create_org(
        "Acme", f"acme-{uuid.uuid4().hex[:8]}", owner.user_id, description=None
    )
    on = await _as(client, admin, "GET", f"{ACCESS}/orgs/{org.id}")
    assert on.status_code == 200, on.text
    assert on.json()["enabled"] is True
    assert on.json()["access"]["via_user_id"] == owner.user_id

    # The organization switch turns that one organization off and on.
    off = await _as(client, admin, "DELETE", f"{ACCESS}/orgs/{org.id}")
    assert off.status_code == 200, off.text
    assert off.json()["enabled"] is False
    back_on = await _as(
        client, admin, "PUT", f"{ACCESS}/orgs/{org.id}", json={"note": "Invoice 7"}
    )
    assert back_on.json()["enabled"] is True
    assert back_on.json()["access"]["note"] == "Invoice 7"

    # Turning the account off reaches the organization it owns.
    revoked = await _as(client, admin, "DELETE", f"{ACCESS}/users/{owner.user_id}")
    assert revoked.status_code == 200, revoked.text
    assert revoked.json()["has_access"] is False
    assert revoked.json()["owned_organizations"] == [
        {"org_id": org.id, "org_name": "Acme", "enabled": False}
    ]

    # By email, as support finds an account; an address nobody uses is a 404.
    by_email = await _as(
        client,
        admin,
        "POST",
        f"{ACCESS}/by-email",
        json={"email": owner.email.upper(), "note": "Renewed"},
    )
    assert by_email.status_code == 200, by_email.text
    assert by_email.json()["user_id"] == owner.user_id
    assert by_email.json()["owned_organizations"][0]["enabled"] is True
    unknown = await _as(
        client,
        admin,
        "POST",
        f"{ACCESS}/by-email",
        json={"email": f"nobody-{uuid.uuid4().hex[:8]}@example.com"},
    )
    assert unknown.status_code == 404, unknown.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_switch_records_the_admin_not_the_account_they_act_as(
    server: SpinTestServer, client: httpx.AsyncClient
):
    """An admin acting as another account (X-Act-As-User-Id) is still the one
    on record: the request's user id is the other account, its token the
    admin's."""
    owner = await _account("owner")
    acted_as = await _account("acted-as")
    admin = await _account("admin", role="admin")
    app.dependency_overrides[get_jwt_payload] = admin.payload
    app.dependency_overrides[get_user_id] = lambda: acted_as.user_id

    granted = await client.put(f"{ACCESS}/users/{owner.user_id}", json={})

    assert granted.status_code == 200, granted.text
    assert granted.json()["grant"]["granted_by_user_id"] == admin.user_id
    org = await create_org(
        "Acme", f"acme-{uuid.uuid4().hex[:8]}", owner.user_id, description=None
    )
    off = await client.delete(f"{ACCESS}/orgs/{org.id}")
    assert off.status_code == 200, off.text
    on = await client.put(f"{ACCESS}/orgs/{org.id}", json={})
    assert on.json()["access"]["granted_by_user_id"] == admin.user_id


@pytest.mark.asyncio(loop_scope="session")
async def test_the_organization_switch_refuses_a_personal_or_unknown_organization(
    server: SpinTestServer, client: httpx.AsyncClient
):
    owner = await _account("owner")
    admin = await _account("admin", role="admin")
    personal_org_id, _ = await get_user_default_team(owner.user_id)

    refused = await _as(
        client, admin, "PUT", f"{ACCESS}/orgs/{personal_org_id}", json={}
    )
    assert refused.status_code == 400, refused.text
    unknown = await _as(client, admin, "PUT", f"{ACCESS}/orgs/{uuid.uuid4()}", json={})
    assert unknown.status_code == 404, unknown.text
