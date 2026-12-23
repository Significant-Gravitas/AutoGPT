"""An admin turns organizations on and off for one account, and for one team
organization whoever owns it, through the real app's admin API; and the
organization API follows: a granted account makes a team organization and
invites someone, who gets organizations from it, and a revoke turns both off
at once while they can still leave. The account's own flags follow the
switches too, and a transfer of ownership changes none of it.
"""

import uuid

import httpx
import pytest
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api import org_rollout
from backend.api.features.orgs.db import create_org, get_user_default_team
from backend.api.rest_api import app
from backend.data.org_access import has_org_access
from backend.data.user import get_or_create_user
from backend.util.feature_flag import Flag
from backend.util.test import SpinTestServer

# These read the real grants (see `no_org_access_grants` in the conftest).
pytestmark = pytest.mark.real_org_access

ACCESS = "/api/admin/org-access"
REFUSED = "Organization collaboration is not enabled for this account"
SHOW_ORG_SETTINGS = Flag.SHOW_ORG_SETTINGS.value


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
    # get_user_id override on this app. The gate's boundary is installed
    # again as rest_api does, in case a test before cleared the overrides.
    previous = dict(app.dependency_overrides)
    org_rollout.install_org_rollout_boundary(app)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


async def _as(
    client: httpx.AsyncClient, account: _Account, method: str, url: str, **kwargs
) -> httpx.Response:
    """A request as *account*. No cached answer is dropped: what a request
    sees is what the app's own caching gives it."""
    app.dependency_overrides[get_jwt_payload] = account.payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: account.user_id
    return await client.request(method, url, **kwargs)


async def _shows_orgs(client: httpx.AsyncClient, account: _Account) -> bool:
    """Whether the account's flags turn the organization screens on, read
    afresh: an invitee's cached answer catches up within a minute."""
    has_org_access.cache_delete(account.user_id)
    response = await _as(client, account, "GET", "/api/feature-flags")
    assert response.status_code == 200, response.text
    return response.json()["flags"].get(SHOW_ORG_SETTINGS) is True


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

    # With only its personal organization, it lists that one as before.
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
async def test_a_grant_turns_organizations_on_for_an_account_and_the_people_it_invites(
    server: SpinTestServer, flag_off: None, client: httpx.AsyncClient
):
    owner = await _account("owner")
    invitee = await _account("invitee")
    admin = await _account("admin", role="admin")
    new_org = {"name": "Acme", "slug": f"acme-{uuid.uuid4().hex[:8]}"}

    # Off by default: the API refuses to make one.
    refused = await _as(client, owner, "POST", "/api/orgs", json=new_org)
    assert refused.status_code == 403, refused.text

    granted = await _as(
        client, admin, "PUT", f"{ACCESS}/users/{owner.user_id}", json={}
    )
    assert granted.status_code == 200, granted.text

    # On: the owner makes a team organization and invites someone...
    created = await _as(client, owner, "POST", "/api/orgs", json=new_org)
    assert created.status_code == 200, created.text
    org_id = created.json()["id"]
    in_org = {"X-Org-Id": org_id}
    invited = await _as(
        client,
        owner,
        "POST",
        f"/api/orgs/{org_id}/invitations",
        json={"email": invitee.email},
        headers=in_org,
    )
    assert invited.status_code == 200, invited.text
    team = await _as(
        client,
        owner,
        "POST",
        f"/api/orgs/{org_id}/workspaces",
        json={"name": "Projects", "join_policy": "OPEN"},
        headers=in_org,
    )
    assert team.status_code == 200, team.text
    team_url = f"/api/orgs/{org_id}/workspaces/{team.json()['id']}"
    # ...who gets organizations from it: they join it, and act in it.
    token = invited.json()["token"]
    accepted = await _as(client, invitee, "POST", f"/api/invitations/{token}/accept")
    assert accepted.status_code == 200, accepted.text
    joined = await _as(client, invitee, "POST", f"{team_url}/join", headers=in_org)
    assert joined.status_code == 200, joined.text
    members = f"/api/orgs/{org_id}/members"
    seen = await _as(client, invitee, "GET", members, headers=in_org)
    assert seen.status_code == 200, seen.text

    # Off again: both are refused at once, without waiting out a cache, and
    # the organization leaves both their lists...
    revoked = await _as(client, admin, "DELETE", f"{ACCESS}/users/{owner.user_id}")
    assert revoked.status_code == 200, revoked.text
    for account in (owner, invitee):
        off = await _as(client, account, "GET", members, headers=in_org)
        assert (off.status_code, off.json()["detail"]) == (403, REFUSED)
        listed = await _as(client, account, "GET", "/api/orgs")
        assert [org["is_personal"] for org in listed.json()] == [True]
    # ...and the invitee can still leave.
    left = await _as(client, invitee, "POST", f"{team_url}/leave", headers=in_org)
    assert left.status_code == 204, left.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_revoke_turns_an_account_off_at_once(
    server: SpinTestServer, flag_off: None, client: httpx.AsyncClient
):
    """A revoke drops the account's own cached answer: its next request is
    refused, not let through until the cache runs out. The address asked for
    is already taken, so the create fails after the gate and makes nothing."""
    owner = await _account("owner")
    admin = await _account("admin", role="admin")
    listed = await _as(client, owner, "GET", "/api/orgs")
    taken = {"name": "Taken", "slug": listed.json()[0]["slug"]}

    await _as(client, admin, "PUT", f"{ACCESS}/users/{owner.user_id}", json={})
    let_through = await _as(client, owner, "POST", "/api/orgs", json=taken)
    assert let_through.status_code == 400, let_through.text

    await _as(client, admin, "DELETE", f"{ACCESS}/users/{owner.user_id}")
    refused = await _as(client, owner, "POST", "/api/orgs", json=taken)
    assert refused.status_code == 403, refused.text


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


@pytest.mark.asyncio(loop_scope="session")
async def test_an_admin_switches_organizations_on_and_off_for_one_account(
    server: SpinTestServer, flag_off: None, client: httpx.AsyncClient
):
    owner = await _account("owner")
    invitee = await _account("invitee")
    admin = await _account("admin", role="admin")
    slug = f"acme-{uuid.uuid4().hex[:8]}"

    # Off by default: no organization UI, and the API refuses to make one.
    assert not await _shows_orgs(client, owner)
    refused = await _as(
        client, owner, "POST", "/api/orgs", json={"name": "Acme", "slug": slug}
    )
    assert refused.status_code == 403

    # Only an admin can turn it on.
    forbidden = await _as(
        client, owner, "PUT", f"/api/admin/org-access/users/{owner.user_id}", json={}
    )
    assert forbidden.status_code == 403
    enabled = await _as(
        client,
        admin,
        "PUT",
        f"/api/admin/org-access/users/{owner.user_id}",
        json={"note": "Team plan trial"},
    )
    assert enabled.status_code == 200, enabled.text
    assert enabled.json()["has_access"] is True

    # On: the owner sees organizations, creates one and invites a teammate,
    # whose invitation brings organizations to their account too.
    assert await _shows_orgs(client, owner)
    created = await _as(
        client, owner, "POST", "/api/orgs", json={"name": "Acme", "slug": slug}
    )
    assert created.status_code == 200, created.text
    org_id = created.json()["id"]
    invited = await _as(
        client,
        owner,
        "POST",
        f"/api/orgs/{org_id}/invitations",
        json={"email": invitee.email},
        headers={"X-Org-Id": org_id},
    )
    assert invited.status_code == 200, invited.text
    assert await _shows_orgs(client, invitee)

    # Off again: both lose organizations and the API refuses once more;
    # the organization itself is kept.
    disabled = await _as(
        client, admin, "DELETE", f"/api/admin/org-access/users/{owner.user_id}"
    )
    assert disabled.status_code == 200, disabled.text
    assert disabled.json()["has_access"] is False
    assert not await _shows_orgs(client, owner)
    assert not await _shows_orgs(client, invitee)
    again = await _as(
        client,
        owner,
        "POST",
        "/api/orgs",
        json={"name": "Acme 2", "slug": f"{slug}-2"},
    )
    assert again.status_code == 403
    listed = await _as(
        client, admin, "GET", f"/api/admin/org-access/users/{owner.user_id}"
    )
    assert listed.json()["grant"] is None


@pytest.mark.asyncio(loop_scope="session")
async def test_a_buyer_hands_the_organization_to_a_colleague_and_back(
    server: SpinTestServer, flag_off: None, client: httpx.AsyncClient
):
    buyer = await _account("buyer")
    colleague = await _account("colleague")
    admin = await _account("admin", role="admin")
    enabled = await _as(
        client,
        admin,
        "PUT",
        f"/api/admin/org-access/users/{buyer.user_id}",
        json={"note": "Invoice 1001"},
    )
    assert enabled.status_code == 200, enabled.text

    # The buyer creates the organization and brings a colleague in.
    created = await _as(
        client,
        buyer,
        "POST",
        "/api/orgs",
        json={"name": "Acme", "slug": f"acme-{uuid.uuid4().hex[:8]}"},
    )
    assert created.status_code == 200, created.text
    org_id = created.json()["id"]
    in_org = {"X-Org-Id": org_id}
    invited = await _as(
        client,
        buyer,
        "POST",
        f"/api/orgs/{org_id}/invitations",
        json={"email": colleague.email},
        headers=in_org,
    )
    assert invited.status_code == 200, invited.text
    accepted = await _as(
        client, colleague, "POST", f"/api/invitations/{invited.json()['token']}/accept"
    )
    assert accepted.status_code == 200, accepted.text

    # The buyer hands it over. The colleague keeps organizations...
    handed = await _as(
        client,
        buyer,
        "POST",
        f"/api/orgs/{org_id}/transfer-ownership",
        json={"new_owner_id": colleague.user_id},
        headers=in_org,
    )
    assert handed.status_code == 200, handed.text
    assert await _shows_orgs(client, colleague)
    # ...but can't start one of their own, which is for sales to give...
    refused = await _as(
        client,
        colleague,
        "POST",
        "/api/orgs",
        json={"name": "Side", "slug": f"side-{uuid.uuid4().hex[:8]}"},
    )
    assert refused.status_code == 403
    # ...and can hand it back.
    returned = await _as(
        client,
        colleague,
        "POST",
        f"/api/orgs/{org_id}/transfer-ownership",
        json={"new_owner_id": buyer.user_id},
        headers=in_org,
    )
    assert returned.status_code == 200, returned.text

    # Only an admin can turn the organization off...
    forbidden = await _as(
        client, colleague, "DELETE", f"/api/admin/org-access/orgs/{org_id}"
    )
    assert forbidden.status_code == 403
    disabled = await _as(
        client, admin, "DELETE", f"/api/admin/org-access/orgs/{org_id}"
    )
    assert disabled.status_code == 200, disabled.text
    assert disabled.json()["enabled"] is False
    # ...which hides organizations from everyone in it but the buyer, whose
    # own grant it leaves alone.
    assert not await _shows_orgs(client, colleague)
    assert await _shows_orgs(client, buyer)
