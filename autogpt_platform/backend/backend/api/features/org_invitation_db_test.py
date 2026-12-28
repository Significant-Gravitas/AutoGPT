"""Organization invitations against the real schema and services, through the
real app: the email each one sends, the link in it, and who may use it.

Outside ``api/features/orgs/``, whose conftest forces organizations on and
stubs the test server: these read admins' real grants, and the access an
invitation passes on, as production does. The email is caught where the REST
API hands it to the notification service.
"""

import re
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import prisma.models
import pytest
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.orgs import invitation_email
from backend.api.model import CreateGraph
from backend.api.rest_api import app
from backend.blocks.text import FillTextTemplateBlock
from backend.data import org_access
from backend.data.user import get_or_create_user
from backend.usecases.sample import create_test_graph
from backend.util.test import SpinTestServer, wait_execution

pytestmark = pytest.mark.real_org_access

FRONTEND = "https://platform.example.com"
JOIN_LINK = re.compile(re.escape(FRONTEND) + r"/org/invite/([0-9a-f-]{36})")


class _Account:
    def __init__(self, user_id: str, email: str) -> None:
        self.user_id = user_id
        self.email = email

    def payload(self) -> dict[str, str]:
        return {"sub": self.user_id, "role": "user", "email": self.email}


class _Outbox:
    """Every email the REST API hands the notification service."""

    def __init__(self) -> None:
        self.sent: list[SimpleNamespace] = []

    def send_email_or_raise(self, to, subject, html, text=None, reply_to=None, **kw):
        self.sent.append(
            SimpleNamespace(to=to, subject=subject, html=html, text=text, **kw)
        )

    def to(self, address: str) -> list[SimpleNamespace]:
        return [email for email in self.sent if email.to == address]


def _link_token(email: SimpleNamespace) -> str:
    """The token in the email's one join link, the same in both parts."""
    in_text = JOIN_LINK.findall(email.text)
    in_html = set(JOIN_LINK.findall(email.html))
    assert len(in_text) == 1 and in_html == set(in_text), (in_text, in_html)
    return in_text[0]


@pytest.fixture
def outbox(monkeypatch) -> _Outbox:
    box = _Outbox()
    monkeypatch.setattr(
        invitation_email, "get_quick_notification_manager_client", lambda: box
    )
    monkeypatch.setattr(invitation_email.settings.config, "frontend_base_url", FRONTEND)
    return box


@pytest.fixture
async def client():
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


async def _as(
    client: httpx.AsyncClient,
    account: _Account,
    method: str,
    url: str,
    org_id: str | None = None,
    **kwargs,
) -> httpx.Response:
    app.dependency_overrides[get_jwt_payload] = account.payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: account.user_id
    headers = {"X-Org-Id": org_id} if org_id else {}
    return await client.request(method, url, headers=headers, **kwargs)


def _address(label: str) -> str:
    return f"invite-{label}-{uuid.uuid4().hex[:8]}@example.com"


async def _sign_up(email: str, *, proven: bool = False) -> _Account:
    """An account as sign-up makes it: the platform user, and with `proven`
    the auth identity Better Auth marks verified once its emailed link opens."""
    user = await get_or_create_user({"sub": str(uuid.uuid4()), "email": email})
    if proven:
        await prisma.models.AuthUser.prisma().create(
            data={"id": user.id, "name": email, "email": email, "emailVerified": True}
        )
    return _Account(user.id, email)


async def _granted(account: _Account) -> _Account:
    await org_access.grant_org_access(
        account.user_id, account.user_id, "invitation test"
    )
    return account


async def _team_org(client: httpx.AsyncClient, owner: _Account) -> str:
    created = await _as(
        client,
        owner,
        "POST",
        "/api/orgs",
        json={"name": "Acme Invitations", "slug": f"acme-{uuid.uuid4().hex[:10]}"},
    )
    assert created.status_code == 200, created.text
    return created.json()["id"]


async def _invite(client, owner: _Account, org_id: str, email: str) -> dict:
    invited = await _as(
        client,
        owner,
        "POST",
        f"/api/orgs/{org_id}/invitations",
        org_id,
        json={"email": email},
    )
    assert invited.status_code == 200, invited.text
    return invited.json()


async def _signed_in_without_organizations(client, account: _Account) -> None:
    """The account's open browser asks for its flags, as the app does on every
    page, so its "no organizations" answer is cached for a minute."""
    flags = await _as(client, account, "GET", "/api/feature-flags")
    assert flags.status_code == 200, flags.text
    assert flags.json()["flags"].get("SHOW_ORG_SETTINGS") is not True


async def _flags_open_organizations(client, account: _Account) -> None:
    """The account's next flags request turns organizations on. The flags read
    the cached answer without asking the database again, so this holds within
    the minute only once the invitation has dropped the cached "no"."""
    flags = await _as(client, account, "GET", "/api/feature-flags")
    assert flags.status_code == 200, flags.text
    assert flags.json()["flags"].get("SHOW_ORG_SETTINGS") is True


@pytest.mark.asyncio(loop_scope="session")
async def test_a_person_without_an_account_joins_from_the_emailed_link_and_runs_a_workflow(
    server: SpinTestServer, client: httpx.AsyncClient, outbox: _Outbox
):
    owner = await _granted(await _sign_up(_address("owner")))
    org_id = await _team_org(client, owner)
    await prisma.models.OrgBalance.prisma().upsert(
        where={"orgId": org_id},
        data={
            "create": {"orgId": org_id, "balance": 10_000},
            "update": {"balance": 10_000},
        },
    )
    graph = CreateGraph(graph=create_test_graph()).model_dump(mode="json")
    workflow = await _as(client, owner, "POST", "/api/graphs", org_id, json=graph)
    assert workflow.status_code == 200, workflow.text

    # The owner invites an address nobody has signed up with yet.
    newcomer_email = _address("newcomer")
    invited = await _invite(client, owner, org_id, newcomer_email)
    assert invited["email_sent"] is True
    (email,) = outbox.to(newcomer_email)
    assert email.tag == "org_invitation"
    assert "Acme Invitations" in email.subject
    token = _link_token(email)

    # They open the link, sign up with that address, and the page shows the
    # invitation the link holds.
    newcomer = await _sign_up(newcomer_email)
    details = await _as(client, newcomer, "GET", f"/api/invitations/{token}/details")
    assert details.status_code == 200, details.text
    assert details.json()["org_name"] == "Acme Invitations"
    assert (details.json()["status"], details.json()["email_matches"]) == (
        "pending",
        True,
    )

    accepted = await _as(client, newcomer, "POST", f"/api/invitations/{token}/accept")
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["orgId"] == org_id

    # They are in the organization, as a member, in its default team.
    orgs = await _as(client, newcomer, "GET", "/api/orgs")
    assert org_id in {org["id"] for org in orgs.json()}
    member = await prisma.models.OrgMember.prisma().find_unique_or_raise(
        where={"orgId_userId": {"orgId": org_id, "userId": newcomer.user_id}}
    )
    assert (member.status, member.isOwner, member.isAdmin) == ("ACTIVE", False, False)
    default_team = await prisma.models.Team.prisma().find_first_or_raise(
        where={"orgId": org_id, "isDefault": True}
    )
    assert await prisma.models.TeamMember.prisma().count(
        where={"teamId": default_team.id, "userId": newcomer.user_id}
    )

    # And they run the organization's workflow there, to the end.
    graph_id, version = workflow.json()["id"], workflow.json()["version"]
    started = await _as(
        client,
        newcomer,
        "POST",
        f"/api/graphs/{graph_id}/execute/{version}",
        org_id,
        json={"inputs": {"input_1": "Hello", "input_2": "World"}},
    )
    assert started.status_code == 200, started.text
    run_id = started.json()["id"]
    run = await prisma.models.AgentGraphExecution.prisma().find_unique_or_raise(
        where={"id": run_id}
    )
    assert (run.userId, run.organizationId) == (newcomer.user_id, org_id)
    results = await wait_execution(newcomer.user_id, run_id, 60)
    outputs = {
        output
        for result in results
        if result.block_id == FillTextTemplateBlock().id
        for output in result.output_data.get("output", [])
    }
    assert any("Hello" in output and "World" in output for output in outputs)
    # One email in all: accepting sends none.
    assert len(outbox.to(newcomer_email)) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_a_resend_emails_a_new_link_and_the_old_one_stops_working(
    server: SpinTestServer, client: httpx.AsyncClient, outbox: _Outbox
):
    owner = await _granted(await _sign_up(_address("owner")))
    org_id = await _team_org(client, owner)
    sam_email = _address("sam")
    invited = await _invite(client, owner, org_id, sam_email)
    (first,) = outbox.to(sam_email)
    old_token = _link_token(first)
    assert old_token == invited["token"]

    resent = await _as(
        client,
        owner,
        "POST",
        f"/api/orgs/{org_id}/invitations/{invited['id']}/resend",
        org_id,
    )
    assert resent.status_code == 200, resent.text
    assert resent.json()["email_sent"] is True
    first_again, second = outbox.to(sam_email)
    assert first_again is first
    new_token = _link_token(second)
    assert new_token == resent.json()["token"] != old_token

    sam = await _sign_up(sam_email)
    for method, path in (
        ("GET", f"/api/invitations/{old_token}/details"),
        ("POST", f"/api/invitations/{old_token}/accept"),
        ("POST", f"/api/invitations/{old_token}/decline"),
    ):
        refused = await _as(client, sam, method, path)
        assert refused.status_code == 404, (path, refused.text)

    accepted = await _as(client, sam, "POST", f"/api/invitations/{new_token}/accept")
    assert accepted.status_code == 200, accepted.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_signed_in_invitee_answers_at_once_when_invited_and_when_revived(
    server: SpinTestServer, client: httpx.AsyncClient, outbox: _Outbox
):
    owner = await _granted(await _sign_up(_address("owner")))
    org_id = await _team_org(client, owner)
    sam = await _sign_up(_address("sam"))
    await _signed_in_without_organizations(client, sam)

    # Invited while signed in, Sam's link opens at once, not a minute later.
    invited = await _invite(client, owner, org_id, sam.email)
    await _flags_open_organizations(client, sam)
    first_token = _link_token(outbox.to(sam.email)[0])
    details = await _as(client, sam, "GET", f"/api/invitations/{first_token}/details")
    assert details.status_code == 200, details.text
    assert details.json()["status"] == "pending"

    # The invitation runs out, and a minute later Sam's answer is "no" again.
    await prisma.models.OrgInvitation.prisma().update(
        where={"id": invited["id"]},
        data={"expiresAt": datetime.now(timezone.utc) - timedelta(minutes=1)},
    )
    org_access.has_org_access.cache_delete(sam.user_id)
    await _signed_in_without_organizations(client, sam)

    # Revived, it lets Sam in at once, as a new one does.
    resent = await _as(
        client,
        owner,
        "POST",
        f"/api/orgs/{org_id}/invitations/{invited['id']}/resend",
        org_id,
    )
    assert resent.status_code == 200, resent.text
    await _flags_open_organizations(client, sam)
    new_token = _link_token(outbox.to(sam.email)[-1])
    accepted = await _as(client, sam, "POST", f"/api/invitations/{new_token}/accept")
    assert accepted.status_code == 200, accepted.text
    orgs = await _as(client, sam, "GET", "/api/orgs")
    assert org_id in {org["id"] for org in orgs.json()}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("opens_the_page_first", [True, False], ids=["page", "accept"])
async def test_an_invitee_whose_cached_no_outlived_the_invitation_still_gets_in(
    server: SpinTestServer,
    client: httpx.AsyncClient,
    outbox: _Outbox,
    opens_the_page_first: bool,
):
    """Dropping a signed-in invitee's cached answer is best effort: Redis may
    not answer, or a request already reading the old answer may store it just
    after. The invitation written here drops nothing, as such a miss would
    leave it; the invitee's page and Accept, each on its own, still read the
    invitation."""
    owner = await _granted(await _sign_up(_address("owner")))
    org_id = await _team_org(client, owner)
    sam = await _sign_up(_address("sam"))
    await _signed_in_without_organizations(client, sam)
    invitation = await prisma.models.OrgInvitation.prisma().create(
        data={
            "orgId": org_id,
            "email": sam.email,
            "targetUserId": sam.user_id,
            "invitedByUserId": owner.user_id,
            "teamIds": [],
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=7),
        }
    )

    if opens_the_page_first:
        details = await _as(
            client, sam, "GET", f"/api/invitations/{invitation.token}/details"
        )
        assert details.status_code == 200, details.text
        assert details.json()["status"] == "pending"
    accepted = await _as(
        client, sam, "POST", f"/api/invitations/{invitation.token}/accept"
    )
    assert accepted.status_code == 200, accepted.text
    orgs = await _as(client, sam, "GET", "/api/orgs")
    assert org_id in {org["id"] for org in orgs.json()}


@pytest.mark.asyncio(loop_scope="session")
async def test_an_invitation_is_refused_to_any_account_it_was_not_sent_to(
    server: SpinTestServer, client: httpx.AsyncClient, outbox: _Outbox
):
    owner = await _granted(await _sign_up(_address("owner")))
    org_id = await _team_org(client, owner)
    sam_email = _address("sam")
    invited = await _invite(client, owner, org_id, sam_email)
    token = _link_token(outbox.to(sam_email)[0])
    # Someone else, who may use organizations themselves, holding the link.
    bob = await _granted(await _sign_up(_address("bob"), proven=True))

    details = await _as(client, bob, "GET", f"/api/invitations/{token}/details")
    assert details.status_code == 200, details.text
    # Only the organization's name and, partly, the address the link went to.
    assert details.json() == {
        "org_id": None,
        "org_name": "Acme Invitations",
        "invited_by": None,
        "email": "i•••@example.com",
        "email_matches": False,
        "status": None,
        "is_member": False,
        "is_admin": None,
        "is_billing_manager": None,
        "expires_at": None,
    }
    for path in (
        f"/api/invitations/{token}/accept",
        f"/api/invitations/{token}/decline",
    ):
        refused = await _as(client, bob, "POST", path)
        assert refused.status_code == 403, (path, refused.text)
        assert "different email address" in refused.json()["detail"]
    for action in ("accept", "decline"):
        refused = await _as(
            client, bob, "POST", f"/api/invitations/by-id/{invited['id']}/{action}"
        )
        assert refused.status_code == 404, (action, refused.text)

    untouched = await prisma.models.OrgInvitation.prisma().find_unique_or_raise(
        where={"id": invited["id"]}
    )
    assert (untouched.acceptedAt, untouched.revokedAt) == (None, None)
    assert not await prisma.models.OrgMember.prisma().count(
        where={"orgId": org_id, "userId": bob.user_id}
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_an_invitee_sees_and_answers_their_list_once_their_address_is_proven(
    server: SpinTestServer, client: httpx.AsyncClient, outbox: _Outbox
):
    owner = await _granted(await _sign_up(_address("owner")))
    org_id = await _team_org(client, owner)
    unproven_email, proven_email = _address("unproven"), _address("proven")
    unproven_invitation = await _invite(client, owner, org_id, unproven_email)
    await _invite(client, owner, org_id, proven_email)
    unproven = await _sign_up(unproven_email)
    proven = await _sign_up(proven_email, proven=True)

    # Anyone can sign up with an address: until the account proves it is its
    # own, it neither sees the invitations to it, nor the organizations they
    # name, nor answers one by its id. The emailed link still works.
    listed = await _as(client, unproven, "GET", "/api/invitations/pending")
    assert (listed.status_code, listed.json()) == (200, [])
    refused = await _as(
        client,
        unproven,
        "POST",
        f"/api/invitations/by-id/{unproven_invitation['id']}/accept",
    )
    assert refused.status_code == 403, refused.text
    assert "Verify your email address" in refused.json()["detail"]

    (theirs,) = (await _as(client, proven, "GET", "/api/invitations/pending")).json()
    accepted = await _as(
        client, proven, "POST", f"/api/invitations/by-id/{theirs['id']}/accept"
    )
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["orgId"] == org_id
    assert (await _as(client, proven, "GET", "/api/invitations/pending")).json() == []
    member = await prisma.models.OrgMember.prisma().find_unique_or_raise(
        where={"orgId_userId": {"orgId": org_id, "userId": proven.user_id}}
    )
    assert member.status == "ACTIVE"
