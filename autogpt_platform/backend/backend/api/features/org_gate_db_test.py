"""The organization gate on the real REST app against Postgres, with
organizations off unless an admin's grant turns them on.

- The org list hides a team organization from a member who has them off.
- A request naming a team organization is refused, and so is one naming a
  team outside the personal organization; one naming none reads nothing
  about organizations.
- The clean-up routes stay open, so someone whose organizations were switched
  off can still leave and tidy up.

Lives outside ``orgs/``, whose tests run with organizations forced on and
without the test server.
"""

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import httpx
import pytest
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.models import OrgInvitation

from backend.api import org_rollout
from backend.api.features.orgs import team_db
from backend.api.features.orgs.db import (
    add_org_member,
    create_org,
    get_user_default_team,
)
from backend.api.rest_api import app
from backend.data import org_access
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

pytestmark = [pytest.mark.asyncio(loop_scope="session"), pytest.mark.real_org_access]
REFUSED = "Organization collaboration is not enabled for this account"
NOT_ITS_MEMBER = "User is not an active member of this workspace"


class _Account:
    def __init__(self, user_id: str, email: str) -> None:
        self.user_id = user_id
        self.email = email


async def _account(label: str) -> _Account:
    email = f"org-gate-{label}-{uuid.uuid4().hex[:8]}@example.com"
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": email, "name": label}
    )
    return _Account(user.id, email)


async def _team_org(owner: _Account) -> str:
    suffix = uuid.uuid4().hex[:8]
    return (await create_org(f"Team {suffix}", f"team-{suffix}", owner.user_id)).id


@pytest.fixture
def orgs_off(monkeypatch, mocker):
    """No install-wide override, and the flag off for every account as PostHog
    answers it in production: only an admin's grant turns organizations on,
    whatever the local settings say."""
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
async def client(orgs_off):
    # Restored, not cleared: the session's SpinTestServer keeps its own
    # get_user_id override on this app. The boundary is installed again as
    # rest_api does, since a test before may have cleared the app's overrides
    # (org_gate_architecture_test checks rest_api installs it).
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
    payload = {"sub": account.user_id, "role": "user", "email": account.email}
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: account.user_id
    return await client.request(method, url, **kwargs)


async def test_orgs_off_hides_a_team_org_from_the_list(
    server: SpinTestServer, client: httpx.AsyncClient
):
    owner, member, admin = [await _account(n) for n in ("owner", "member", "admin")]
    org_id = await _team_org(owner)
    await add_org_member(org_id, member.user_id)

    listed = await _as(client, member, "GET", "/api/orgs")
    assert listed.status_code == 200, listed.text
    assert [org["is_personal"] for org in listed.json()] == [True]

    await org_access.grant_org_access(member.user_id, admin.user_id, None)
    listed = await _as(client, member, "GET", "/api/orgs")
    assert [org["id"] for org in listed.json() if not org["is_personal"]] == [org_id]


async def test_an_org_header_is_refused_with_orgs_off(
    server: SpinTestServer, client: httpx.AsyncClient
):
    owner, member, admin = [await _account(n) for n in ("owner", "member", "admin")]
    org_id = await _team_org(owner)
    await add_org_member(org_id, member.user_id)
    in_org = {"X-Org-Id": org_id}

    for url in ("/api/library/agents", "/api/credits"):
        refused = await _as(client, member, "GET", url, headers=in_org)
        assert refused.status_code == 403, refused.text
        assert refused.json()["detail"] == REFUSED

    # With organizations on, the org's own permissions answer: a plain member
    # reads the Library, and isn't the one who sees the balance.
    await org_access.grant_org_access(member.user_id, admin.user_id, None)
    library = await _as(client, member, "GET", "/api/library/agents", headers=in_org)
    assert library.status_code == 200, library.text
    credits = await _as(client, member, "GET", "/api/credits", headers=in_org)
    assert credits.json()["detail"] == "Missing org permission: MANAGE_BILLING"


async def test_a_named_team_outside_the_requests_organization_is_refused(
    server: SpinTestServer, client: httpx.AsyncClient
):
    """A request naming a team that isn't in the organization it runs in is
    refused, with organizations off or on, never run in the personal
    organization instead: the resolver rejects a team scope it can't honour.
    With organizations on, the team is used in its own organization."""
    owner, member, admin = [await _account(n) for n in ("owner", "member", "admin")]
    org_id = await _team_org(owner)
    await add_org_member(org_id, member.user_id)
    team = await team_db.create_team(
        org_id=org_id, name="Projects", user_id=owner.user_id, join_policy="OPEN"
    )
    await team_db.join_team(team.id, member.user_id, org_id)
    _, default_team = await get_user_default_team(member.user_id)
    assert default_team is not None
    library = "/api/library/agents"

    own = await _as(client, member, "GET", library, headers={"X-Team-Id": default_team})
    assert own.status_code == 200, own.text
    elsewhere = {"X-Team-Id": team.id}
    refused = await _as(client, member, "GET", library, headers=elsewhere)
    assert (refused.status_code, refused.json()["detail"]) == (403, NOT_ITS_MEMBER)

    await org_access.grant_org_access(member.user_id, admin.user_id, None)
    still_refused = await _as(client, member, "GET", library, headers=elsewhere)
    assert (still_refused.status_code, still_refused.json()["detail"]) == (
        403,
        NOT_ITS_MEMBER,
    )
    in_its_org = {"X-Org-Id": org_id, "X-Team-Id": team.id}
    allowed = await _as(client, member, "GET", library, headers=in_its_org)
    assert allowed.status_code == 200, allowed.text


async def test_no_header_reads_nothing(
    server: SpinTestServer, client: httpx.AsyncClient, mocker
):
    owner, member = [await _account(n) for n in ("owner", "member")]
    await add_org_member(await _team_org(owner), member.user_id)
    lookup = mocker.patch.object(
        org_rollout,
        "get_user_default_team",
        AsyncMock(wraps=org_rollout.get_user_default_team),
    )
    gate = mocker.patch.object(
        org_rollout,
        "org_collaboration_enabled",
        AsyncMock(wraps=org_rollout.org_collaboration_enabled),
    )

    response = await _as(client, member, "GET", "/api/library/agents")

    assert response.status_code == 200, response.text
    lookup.assert_not_awaited()
    gate.assert_not_awaited()


async def test_cleanup_routes_stay_open_with_orgs_off(
    server: SpinTestServer, client: httpx.AsyncClient
):
    owner, member, other, invitee, admin = [
        await _account(n) for n in ("owner", "member", "other", "invitee", "admin")
    ]
    await org_access.grant_org_access(owner.user_id, admin.user_id, None)
    org_id = await _team_org(owner)
    team = await team_db.create_team(
        org_id=org_id, name="Projects", user_id=owner.user_id, join_policy="OPEN"
    )
    for account in (member, other):
        await add_org_member(org_id, account.user_id)
        await team_db.join_team(team.id, account.user_id, org_id)
    declined, revoked = [
        await _invite(org_id, owner, email)
        for email in (invitee.email, "x@example.com")
    ]
    # Organizations off for the company: the owner's account switch reaches it.
    await org_access.revoke_org_access(owner.user_id, admin.user_id)
    in_org = {"X-Org-Id": org_id}
    members = f"/api/orgs/{org_id}/members"
    off = await _as(client, owner, "GET", members, headers=in_org)
    assert (off.status_code, off.json()["detail"]) == (403, REFUSED)

    teams = f"/api/orgs/{org_id}/workspaces/{team.id}"
    for account, method, url in [
        (member, "POST", f"{teams}/leave"),
        (invitee, "POST", f"/api/invitations/{declined.token}/decline"),
        (owner, "DELETE", f"/api/orgs/{org_id}/invitations/{revoked.id}"),
        (owner, "DELETE", f"{teams}/members/{other.user_id}"),
        (owner, "DELETE", f"{members}/{member.user_id}"),
        (owner, "DELETE", teams),
        (owner, "DELETE", f"/api/orgs/{org_id}"),
    ]:
        response = await _as(client, account, method, url, headers=in_org)
        assert response.status_code == 204, (method, url, response.text)


async def _invite(org_id: str, owner: _Account, email: str) -> OrgInvitation:
    return await OrgInvitation.prisma().create(
        data={
            "orgId": org_id,
            "email": email,
            "invitedByUserId": owner.user_id,
            "teamIds": [],
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=7),
        }
    )
