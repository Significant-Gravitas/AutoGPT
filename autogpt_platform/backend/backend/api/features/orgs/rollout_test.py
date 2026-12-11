from unittest.mock import AsyncMock, MagicMock

import pytest
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException

from backend.api.features.orgs import invitation_routes, rollout, routes
from backend.api.features.orgs.model import CreateInvitationRequest, CreateOrgRequest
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
@pytest.mark.parametrize(
    "operation", ["create", "convert", "invite", "resend", "accept"]
)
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
    elif operation == "convert":
        mocker.patch.object(routes.org_db, "convert_personal_org", blocked)
        call = routes.convert_org("org", ctx)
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
async def test_disabled_rollout_only_returns_the_owned_personal_organization(
    monkeypatch, mocker
):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    personal = MagicMock(id="own-personal-org")
    default = mocker.patch.object(
        routes.org_db,
        "get_user_default_team",
        AsyncMock(return_value=("own-personal-org", "default-team")),
    )
    get_org = mocker.patch.object(
        routes.org_db, "get_org", AsyncMock(return_value=personal)
    )
    roster = mocker.patch.object(routes.org_db, "list_user_orgs", AsyncMock())
    assert await routes.list_orgs("owner") == [personal]
    default.assert_awaited_once_with("owner")
    get_org.assert_awaited_once_with("own-personal-org")
    roster.assert_not_awaited()


@pytest.mark.asyncio
async def test_rollout_uses_existing_literal_flag_key_and_defaults_closed(mocker):
    check = mocker.patch.object(
        rollout, "is_feature_enabled", AsyncMock(return_value=False)
    )
    with pytest.raises(HTTPException) as error:
        await rollout.require_org_collaboration("owner")
    assert error.value.status_code == 403
    assert Flag.SHOW_ORG_SETTINGS.value == "SHOW_ORG_SETTINGS"
    check.assert_awaited_once_with(Flag.SHOW_ORG_SETTINGS, "owner", default=False)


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
        rollout, "is_feature_enabled", AsyncMock(return_value=False)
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
    may join it, but may not create or convert one of its own."""
    monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS", raising=False)
    mocker.patch.object(
        rollout, "has_own_org_access", AsyncMock(return_value=own_grant)
    )
    mocker.patch.object(rollout, "has_org_access", AsyncMock(return_value=inherited))
    mocker.patch.object(rollout, "is_feature_enabled", AsyncMock(return_value=flag))

    assert await rollout.org_creation_enabled("invitee") is allowed
    assert await rollout.org_collaboration_enabled("invitee") is (
        inherited or own_grant or flag
    )


@pytest.mark.asyncio
@pytest.mark.real_org_access
@pytest.mark.parametrize("operation", ["create", "convert"])
async def test_inherited_access_cannot_create_or_convert(
    operation, mocker, monkeypatch
):
    monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS", raising=False)
    mocker.patch.object(rollout, "has_own_org_access", AsyncMock(return_value=False))
    mocker.patch.object(rollout, "has_org_access", AsyncMock(return_value=True))
    mocker.patch.object(rollout, "is_feature_enabled", AsyncMock(return_value=False))
    blocked = AsyncMock(side_effect=AssertionError("reached the database"))
    if operation == "create":
        mocker.patch.object(routes.org_db, "create_org", blocked)
        call = routes.create_org(CreateOrgRequest(name="Mine", slug="mine"), "owner")
    else:
        mocker.patch.object(routes.org_db, "convert_personal_org", blocked)
        call = routes.convert_org("org", owner_context())

    with pytest.raises(HTTPException) as error:
        await call
    assert error.value.status_code == 403
    blocked.assert_not_awaited()


@pytest.fixture
def access_without_a_flag(mocker, monkeypatch):
    """No installation override and no rollout flag: only grants decide."""
    monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS", raising=False)
    mocker.patch.object(rollout, "is_feature_enabled", AsyncMock(return_value=False))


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
