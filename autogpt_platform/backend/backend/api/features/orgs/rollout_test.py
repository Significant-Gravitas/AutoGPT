"""The organization gates. Creating an organization needs organizations on
for the caller's own account, and the org list shows a team org only to an
account that has them on; a personal account's list is answered without
asking either. Collaboration routes refuse before reading anything."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException

from backend.api.features.orgs import invitation_routes, rollout, routes
from backend.api.features.orgs.model import (
    CreateInvitationRequest,
    CreateOrgRequest,
    OrgResponse,
)
from backend.api.features.orgs.routes import router as org_router
from backend.util.feature_flag import Flag


def owner_context():
    return RequestContext(
        user_id="owner",
        org_id="org",
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "invite", "resend", "accept"])
async def test_disabled_rollout_blocks_collaboration_before_database_access(
    operation, monkeypatch, mocker
):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    ctx = owner_context()
    blocked = AsyncMock(
        side_effect=AssertionError("Database access before rollout gate")
    )
    if operation == "create":
        mocker.patch.object(routes.org_db, "create_org", blocked)
        call = routes.create_org(
            CreateOrgRequest(name="New organization", slug="new-organization"), "owner"
        )
    elif operation == "invite":
        mocker.patch.object(invitation_routes, "_create_invitation_locked", blocked)
        call = invitation_routes.create_invitation(
            "org", CreateInvitationRequest(email="recipient@example.com"), ctx
        )
    elif operation == "resend":
        mocker.patch.object(invitation_routes, "_get_org_invitation", blocked)
        call = invitation_routes.resend_invitation("org", "invitation", ctx)
    else:
        mocker.patch.object(
            invitation_routes,
            "prisma",
            MagicMock(orginvitation=MagicMock(find_unique=blocked)),
        )
        call = invitation_routes.accept_invitation("token", "recipient")
    with pytest.raises(HTTPException) as error:
        await call
    assert error.value.status_code == 403
    assert "not enabled" in error.value.detail
    blocked.assert_not_awaited()


@pytest.mark.asyncio
async def test_rollout_uses_existing_literal_flag_key_and_defaults_closed(mocker):
    check = mocker.patch.object(
        rollout, "evaluate_feature_flag", AsyncMock(return_value=(False, True))
    )
    with pytest.raises(HTTPException) as error:
        await rollout.require_org_collaboration("owner")
    assert error.value.status_code == 403
    assert Flag.SHOW_ORG_SETTINGS.value == "SHOW_ORG_SETTINGS"
    check.assert_awaited_once_with(Flag.SHOW_ORG_SETTINGS, "owner")


@pytest.mark.asyncio
async def test_enabled_rollout_reaches_org_creation(mocker):
    created = MagicMock()
    create = mocker.patch.object(
        routes.org_db, "create_org", AsyncMock(return_value=created)
    )
    assert (
        await routes.create_org(CreateOrgRequest(name="New", slug="new-org"), "owner")
        is created
    )
    create.assert_awaited_once()


@pytest.mark.asyncio
async def test_disabled_rollout_still_allows_removing_existing_members(
    monkeypatch, mocker
):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    remove = mocker.patch.object(
        routes.member_removal, "remove_org_member", AsyncMock()
    )
    await routes.remove_member("org", "recipient", owner_context())
    remove.assert_awaited_once_with("org", "recipient", requesting_user_id="owner")


@pytest.mark.asyncio
@pytest.mark.real_org_access
async def test_an_admins_grant_turns_organizations_on_without_the_flag(
    mocker, monkeypatch
):
    monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS", raising=False)
    grants = AsyncMock(return_value=True)
    mocker.patch.object(rollout, "has_org_access", grants)
    flag = mocker.patch.object(
        rollout, "evaluate_feature_flag", AsyncMock(return_value=(False, True))
    )

    assert await rollout.org_collaboration_enabled("owner")
    grants.assert_awaited_once_with("owner")
    flag.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.real_org_access
@pytest.mark.parametrize("forced", ["true", "false"])
async def test_an_env_override_decides_before_any_grant(mocker, monkeypatch, forced):
    """An installation that turns organizations on or off for everyone is not
    overruled by one account's grant."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", forced)
    grants = AsyncMock(return_value=True)
    mocker.patch.object(rollout, "has_org_access", grants)

    assert await rollout.org_collaboration_enabled("owner") is (forced == "true")
    assert await rollout.org_access_granted("owner") is False
    grants.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.real_org_access
@pytest.mark.parametrize(
    "own_grant, inherited, flag, allowed",
    [
        (True, True, False, True),
        (False, True, False, False),
        (False, False, True, True),
        (False, False, False, False),
    ],
    ids=["own-grant", "inherited-only", "rollout-flag", "nothing"],
)
async def test_only_the_accounts_own_access_lets_it_create_organizations(
    mocker, monkeypatch, own_grant, inherited, flag, allowed
):
    """An invitee whose access comes from someone else's team organization
    may join it, but may not create one of its own."""
    monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS", raising=False)
    mocker.patch.object(
        rollout, "has_own_org_access", AsyncMock(return_value=own_grant)
    )
    mocker.patch.object(rollout, "has_org_access", AsyncMock(return_value=inherited))
    mocker.patch.object(
        rollout, "evaluate_feature_flag", AsyncMock(return_value=(flag, True))
    )

    assert await rollout.org_creation_enabled("invitee") is allowed
    assert await rollout.org_collaboration_enabled("invitee") is (
        inherited or own_grant or flag
    )


@pytest.mark.asyncio
@pytest.mark.real_org_access
async def test_inherited_access_cannot_create(mocker, monkeypatch):
    monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS", raising=False)
    mocker.patch.object(rollout, "has_own_org_access", AsyncMock(return_value=False))
    mocker.patch.object(rollout, "has_org_access", AsyncMock(return_value=True))
    mocker.patch.object(
        rollout, "evaluate_feature_flag", AsyncMock(return_value=(False, True))
    )
    blocked = AsyncMock(side_effect=AssertionError("reached the database"))
    mocker.patch.object(routes.org_db, "create_org", blocked)

    with pytest.raises(HTTPException) as error:
        await routes.create_org(CreateOrgRequest(name="Mine", slug="mine"), "owner")
    assert error.value.status_code == 403
    blocked.assert_not_awaited()


@pytest.fixture
def access_without_a_flag(mocker, monkeypatch):
    """No installation override and no rollout flag: only grants decide."""
    monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS", raising=False)
    mocker.patch.object(
        rollout, "evaluate_feature_flag", AsyncMock(return_value=(False, True))
    )


@pytest.mark.asyncio
@pytest.mark.real_org_access
@pytest.mark.parametrize("fresh, allowed", [(True, True), (False, False)])
async def test_an_invitees_cached_refusal_is_asked_again_before_it_stands(
    mocker, access_without_a_flag, fresh, allowed
):
    """An invitee may hold a "no" cached before their invitation was sent, so
    a refusal is read again from the database before it stands."""
    mocker.patch.object(rollout, "has_org_access", AsyncMock(return_value=False))
    asked_again = mocker.patch.object(
        rollout, "has_org_access_now", AsyncMock(return_value=fresh)
    )

    assert (
        await rollout.org_collaboration_enabled("invitee", recheck_refusal=True)
        is allowed
    )
    asked_again.assert_awaited_once_with("invitee")


@pytest.mark.asyncio
@pytest.mark.real_org_access
async def test_other_requests_and_a_cached_yes_are_not_asked_again(
    mocker, access_without_a_flag
):
    cached = mocker.patch.object(
        rollout, "has_org_access", AsyncMock(return_value=False)
    )
    asked_again = mocker.patch.object(
        rollout, "has_org_access_now", AsyncMock(return_value=True)
    )

    with pytest.raises(HTTPException):
        await rollout.require_org_collaboration("member")
    cached.return_value = True
    await rollout.require_org_collaboration("member", recheck_refusal=True)

    asked_again.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.real_org_access
async def test_an_installation_override_is_not_asked_again(mocker, monkeypatch):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    asked_again = mocker.patch.object(
        rollout, "has_org_access_now", AsyncMock(return_value=True)
    )

    with pytest.raises(HTTPException):
        await rollout.require_org_collaboration("invitee", recheck_refusal=True)
    asked_again.assert_not_awaited()


ORG_ID = "org-personal"
REFUSED = (
    "Creating organizations is not enabled for this account. Being a member "
    "of someone else's organization doesn't enable it."
)
CREATED = OrgResponse(
    id="org-new",
    name="Acme",
    slug="acme",
    avatar_url=None,
    description=None,
    is_personal=False,
    member_count=1,
    created_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
)


@pytest.fixture
def app(mocker, mock_jwt_user) -> fastapi.FastAPI:
    app = fastapi.FastAPI()
    app.include_router(org_router, prefix="/orgs")
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    owner = RequestContext(
        user_id=mock_jwt_user["user_id"],
        org_id=ORG_ID,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    app.dependency_overrides[get_request_context] = lambda: owner
    return app


@pytest.fixture
def org_db(mocker):
    db = mocker.patch("backend.api.features.orgs.routes.org_db")
    db.create_org = AsyncMock(return_value=CREATED)
    return db


@pytest.fixture
def posthog_answers(mocker, monkeypatch):
    """Sets what PostHog answers SHOW_ORG_SETTINGS with, with no install
    override; returns the mock so a test can see who it was asked for."""
    for name in (
        "FORCE_FLAG_SHOW_ORG_SETTINGS",
        "NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS",
        "FORCE_ALL_FLAGS",
        "NEXT_PUBLIC_FORCE_ALL_FLAGS",
    ):
        monkeypatch.delenv(name, raising=False)
    read = mocker.patch("backend.util.feature_flag._evaluate_flag_value")

    def answer(enabled: bool | None, authoritative: bool = True):
        # None: PostHog couldn't answer, so the read falls back to its default.
        # authoritative=False: PostHog answered, but for a user whose details
        # couldn't be read, so the answer isn't the account's own.
        read.side_effect = lambda key, user_id, default=None, **_: (
            (default, False) if enabled is None else (enabled, authoritative)
        )
        return read

    return answer


def _create(app: fastapi.FastAPI):
    return fastapi.testclient.TestClient(app).post(
        "/orgs", json={"name": "Acme", "slug": "acme"}
    )


@pytest.mark.parametrize(
    "posthog, authoritative",
    [(False, True), (None, True), (True, False)],
    ids=["off", "unanswered", "on-without-the-accounts-details"],
)
def test_refused_unless_the_flag_is_on_for_the_account(
    app, org_db, posthog_answers, mock_jwt_user, posthog, authoritative
):
    read = posthog_answers(posthog, authoritative)

    response = _create(app)

    assert response.status_code == 403
    assert response.json()["detail"] == REFUSED
    org_db.create_org.assert_not_awaited()
    read.assert_called_once()
    assert read.call_args.args[:2] == (
        Flag.SHOW_ORG_SETTINGS.value,
        mock_jwt_user["user_id"],
    )


def test_allowed_when_the_flag_is_on_for_the_account(app, org_db, posthog_answers):
    posthog_answers(True)

    response = _create(app)

    assert response.status_code == 200
    assert response.json()["id"] == CREATED.id
    org_db.create_org.assert_awaited_once()


@pytest.mark.parametrize(
    "forced, posthog, status",
    [("true", False, 200), ("false", True, 403)],
    ids=["forced-on", "forced-off"],
)
def test_the_install_override_decides_over_posthog(
    app, org_db, posthog_answers, monkeypatch, forced, posthog, status
):
    read = posthog_answers(posthog)
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", forced)

    response = _create(app)

    assert response.status_code == status
    assert org_db.create_org.await_count == (1 if status == 200 else 0)
    read.assert_not_called()


PERSONAL = CREATED.model_copy(update={"id": ORG_ID, "is_personal": True})


@pytest.mark.real_org_access
def test_a_personal_account_lists_its_org_without_asking_the_gate(
    app, org_db, posthog_answers, mocker
):
    """The one org read every browser makes: an account whose only org is its
    personal one gets today's answer, and nothing about organizations is
    read for it."""
    read = posthog_answers(False)
    read.side_effect = AssertionError("the flag was read")
    for name in ("has_org_access", "has_own_org_access"):
        mocker.patch.object(
            rollout, name, AsyncMock(side_effect=AssertionError("a grant was read"))
        )
    org_db.list_user_orgs = AsyncMock(return_value=[PERSONAL])

    response = fastapi.testclient.TestClient(app).get("/orgs")

    assert response.status_code == 200, response.text
    assert response.json() == [PERSONAL.model_dump(mode="json")]


@pytest.mark.parametrize(
    "posthog, listed", [(False, [ORG_ID]), (True, [ORG_ID, "org-new"])]
)
def test_the_list_holds_team_orgs_only_with_organizations_on(
    app, org_db, posthog_answers, posthog, listed
):
    """With organizations off, a member of a team org sees only its personal
    org; with them on, both, in the order the data layer gave them."""
    posthog_answers(posthog)
    org_db.list_user_orgs = AsyncMock(return_value=[PERSONAL, CREATED])

    response = fastapi.testclient.TestClient(app).get("/orgs")

    assert response.status_code == 200, response.text
    assert [org["id"] for org in response.json()] == listed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "organizations, approvals, configured, answer",
    [
        ((True, True), (True, True), True, "on"),
        ((True, True), (False, True), True, "off"),
        ((True, True), (False, False), True, "unread"),
        # Answered without the account's details.
        ((True, True), (True, False), True, "unread"),
        ((False, True), (True, True), True, "off"),
        ((False, False), (True, True), True, "unread"),
        ((True, False), (True, True), True, "unread"),
        # No flag service, which asking again doesn't change.
        ((False, False), (False, False), False, "off"),
        ((True, True), (False, False), False, "off"),
        # There a flag set by the installation still counts.
        ((True, True), (True, True), False, "on"),
    ],
)
async def test_team_expert_chats_are_on_only_when_both_say_so(
    mocker, organizations, approvals, configured, answer
):
    mocker.patch.object(rollout, "org_access_granted", AsyncMock(return_value=False))
    mocker.patch.object(rollout, "_flag_backend_configured", return_value=configured)
    flags = {
        Flag.SHOW_ORG_SETTINGS: organizations,
        Flag.COPILOT_AUTO_MODE: approvals,
    }
    mocker.patch.object(
        rollout,
        "evaluate_feature_flag",
        AsyncMock(side_effect=lambda flag, *_, **__: flags[flag]),
    )

    assert await rollout.team_expert_chats_answer("owner") == answer
    assert await rollout.team_expert_chats_enabled("owner") is (answer == "on")
