"""Access-control tests for the scoped (org/team) credential store.

These lock the in-function authz rules — the store must not trust
callers to have verified team membership before handing out secrets.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma import Json
from prisma.enums import CredentialOwnerType
from prisma.models import OrgMember

from backend.integrations import scoped_credentials

ORG_ID = "org-1"
TEAM_A = "team-a"
TEAM_B = "team-b"
USER_ID = "user-1"
OTHER_USER = "user-2"


def _cred(
    *,
    owner_type: str,
    owner_id: str,
    organization_id: str = ORG_ID,
    created_by: str = USER_ID,
):
    cred = MagicMock()
    cred.id = "cred-1"
    cred.organizationId = organization_id
    cred.ownerType = owner_type
    cred.ownerId = owner_id
    cred.createdByUserId = created_by
    cred.provider = "github"
    cred.credentialType = "api_key"
    cred.displayName = "GitHub"
    cred.lastUsedAt = None
    cred.expiresAt = None
    cred.createdAt = None
    cred.encryptedPayload = "enc"
    return cred


@pytest.fixture
def mock_prisma(mocker):
    p = MagicMock()
    mocker.patch.object(scoped_credentials, "prisma", p)
    return p


@pytest.mark.asyncio
async def test_team_cred_denied_outside_owning_team(mock_prisma):
    """Regression: an org member NOT in the owning team must not fetch a
    team credential by ID — previously the function trusted callers to
    have verified membership, and nothing did."""
    mock_prisma.integrationcredential.find_unique = AsyncMock(
        return_value=_cred(owner_type="TEAM", owner_id=TEAM_B)
    )
    mock_prisma.teammember.find_unique = AsyncMock(return_value=None)

    result = await scoped_credentials.get_credential_by_id(
        "cred-1", user_id=USER_ID, organization_id=ORG_ID, team_id=TEAM_A
    )

    assert result is None


@pytest.mark.asyncio
async def test_team_cred_allowed_for_active_team(mock_prisma):
    mock_prisma.integrationcredential.find_unique = AsyncMock(
        return_value=_cred(owner_type="TEAM", owner_id=TEAM_A)
    )

    result = await scoped_credentials.get_credential_by_id(
        "cred-1", user_id=USER_ID, organization_id=ORG_ID, team_id=TEAM_A
    )

    assert result is not None
    assert result["scope"] == "TEAM"


@pytest.mark.asyncio
async def test_team_cred_allowed_via_verified_membership(mock_prisma):
    """A member of the owning team may fetch its credential even when their
    ACTIVE context is a different team."""
    mock_prisma.integrationcredential.find_unique = AsyncMock(
        return_value=_cred(owner_type="TEAM", owner_id=TEAM_B)
    )
    membership = MagicMock()
    membership.status = "ACTIVE"
    mock_prisma.teammember.find_unique = AsyncMock(return_value=membership)

    result = await scoped_credentials.get_credential_by_id(
        "cred-1", user_id=USER_ID, organization_id=ORG_ID, team_id=TEAM_A
    )

    assert result is not None
    mock_prisma.teammember.find_unique.assert_awaited_once_with(
        where={"teamId_userId": {"teamId": TEAM_B, "userId": USER_ID}}
    )


@pytest.mark.asyncio
async def test_user_cred_denied_for_other_user(mock_prisma):
    mock_prisma.integrationcredential.find_unique = AsyncMock(
        return_value=_cred(
            owner_type="USER", owner_id=OTHER_USER, created_by=OTHER_USER
        )
    )

    result = await scoped_credentials.get_credential_by_id(
        "cred-1", user_id=USER_ID, organization_id=ORG_ID
    )

    assert result is None


@pytest.mark.asyncio
async def test_wrong_org_denied(mock_prisma):
    mock_prisma.integrationcredential.find_unique = AsyncMock(
        return_value=_cred(
            owner_type="ORG", owner_id="org-OTHER", organization_id="org-OTHER"
        )
    )

    result = await scoped_credentials.get_credential_by_id(
        "cred-1", user_id=USER_ID, organization_id=ORG_ID
    )

    assert result is None


@pytest.mark.asyncio
async def test_delete_denied_for_non_creator(mock_prisma):
    """Regression: any org member could revoke anyone's credential — the
    'admin check done at route level' comment guarded nothing."""
    mock_prisma.integrationcredential.find_unique = AsyncMock(
        return_value=_cred(
            owner_type="USER", owner_id=OTHER_USER, created_by=OTHER_USER
        )
    )
    mock_prisma.integrationcredential.update = AsyncMock()

    with pytest.raises(ValueError):
        await scoped_credentials.delete_credential(
            "cred-1", user_id=USER_ID, organization_id=ORG_ID
        )
    mock_prisma.integrationcredential.update.assert_not_called()


@pytest.mark.asyncio
async def test_delete_allowed_for_creator(mock_prisma):
    mock_prisma.integrationcredential.find_unique = AsyncMock(
        return_value=_cred(owner_type="USER", owner_id=USER_ID, created_by=USER_ID)
    )
    mock_prisma.integrationcredential.update = AsyncMock()

    await scoped_credentials.delete_credential(
        "cred-1", user_id=USER_ID, organization_id=ORG_ID
    )
    mock_prisma.integrationcredential.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_allowed_for_org_admin(mock_prisma):
    mock_prisma.integrationcredential.find_unique = AsyncMock(
        return_value=_cred(owner_type="ORG", owner_id=ORG_ID, created_by=OTHER_USER)
    )
    mock_prisma.integrationcredential.update = AsyncMock()

    await scoped_credentials.delete_credential(
        "cred-1", user_id=USER_ID, organization_id=ORG_ID, is_org_admin=True
    )
    mock_prisma.integrationcredential.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_stores_metadata_as_json(mock_prisma):
    """Prisma refuses a bare dict for a Json column."""
    mock_prisma.integrationcredential.create = AsyncMock(
        return_value=_cred(owner_type="ORG", owner_id=ORG_ID)
    )

    await scoped_credentials.create_credential(
        organization_id=ORG_ID,
        owner_type=CredentialOwnerType.ORG,
        owner_id=ORG_ID,
        provider="github",
        credential_type="api_key",
        display_name="GitHub",
        payload={"api_key": "k"},
        user_id=USER_ID,
        metadata={"scopes": ["repo"]},
    )

    stored = mock_prisma.integrationcredential.create.await_args.kwargs["data"]
    assert isinstance(stored["metadata"], Json)
    assert stored["metadata"].data == {"scopes": ["repo"]}


@pytest.mark.parametrize(
    "roles",
    [
        pytest.param({}, id="plain-member"),
        pytest.param({"isOwner": True}, id="owner"),
        pytest.param({"isAdmin": True}, id="admin"),
        pytest.param(
            {"isOwner": True, "isBillingManager": True}, id="owner-and-billing"
        ),
    ],
)
@pytest.mark.asyncio
async def test_org_cred_allowed_for_role_covering_resources(mock_prisma, roles):
    mock_prisma.integrationcredential.find_unique = AsyncMock(
        return_value=_cred(owner_type="ORG", owner_id=ORG_ID, created_by=OTHER_USER)
    )
    mock_prisma.orgmember.find_unique = AsyncMock(return_value=_org_member(**roles))

    result = await scoped_credentials.get_credential_by_id(
        "cred-1", user_id=USER_ID, organization_id=ORG_ID
    )

    assert result is not None
    assert result["scope"] == "ORG"
    mock_prisma.orgmember.find_unique.assert_awaited_once_with(
        where={"orgId_userId": {"orgId": ORG_ID, "userId": USER_ID}}
    )


@pytest.mark.parametrize(
    "membership",
    [
        pytest.param(
            lambda: _org_member(isBillingManager=True), id="billing-manager-only"
        ),
        pytest.param(
            lambda: _org_member(status="SUSPENDED"), id="membership-suspended"
        ),
        pytest.param(lambda: None, id="not-a-member"),
    ],
)
@pytest.mark.asyncio
async def test_org_cred_denied_without_a_role_covering_resources(
    mock_prisma, membership
):
    """An org role covering only billing covers the org's spend, not its
    secrets, so it must not resolve an ORG credential — with ``decrypt``, hand
    over the payload."""
    mock_prisma.integrationcredential.find_unique = AsyncMock(
        return_value=_cred(owner_type="ORG", owner_id=ORG_ID, created_by=OTHER_USER)
    )
    mock_prisma.orgmember.find_unique = AsyncMock(return_value=membership())

    result = await scoped_credentials.get_credential_by_id(
        "cred-1", user_id=USER_ID, organization_id=ORG_ID, decrypt=True
    )

    assert result is None


def _org_member(**roles) -> OrgMember:
    """An ACTIVE org membership with no role flags, unless *roles* sets some.

    Real booleans, not a mock: every attribute of a ``MagicMock`` is truthy, so
    a mocked membership passes any role check put to it.
    """
    now = datetime.now(timezone.utc)
    return OrgMember.model_validate(
        {
            "id": "orgmember-1",
            "createdAt": now,
            "updatedAt": now,
            "orgId": ORG_ID,
            "userId": USER_ID,
            "isOwner": False,
            "isAdmin": False,
            "isBillingManager": False,
            "status": "ACTIVE",
            "joinedAt": now,
            **roles,
        }
    )
