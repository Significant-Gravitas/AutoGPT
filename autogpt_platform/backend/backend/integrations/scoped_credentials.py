"""Scoped credential store using the IntegrationCredential table.

Provides the new credential resolution path (USER → WORKSPACE → ORG)
using the IntegrationCredential table introduced in PR1. During the
dual-read transition period, callers should try this store first and
fall back to the legacy IntegrationCredentialsStore.

This store is used alongside the existing credentials_store.py which
reads from the User.integrations encrypted blob.
"""

import logging
from typing import Optional

from prisma.enums import CredentialOwnerType
from prisma.types import IntegrationCredentialWhereInput

from backend.data.db import prisma
from backend.data.tenancy import org_role_grants_resources
from backend.util.encryption import JSONCryptor
from backend.util.json import SafeJson

logger = logging.getLogger(__name__)

_cryptor = JSONCryptor()


async def get_scoped_credentials(
    user_id: str,
    organization_id: str,
    team_id: str | None = None,
    provider: str | None = None,
) -> list[dict]:
    """Get credentials visible to the user in the current org/workspace context.

    Resolution order (per plan 3D):
    1. USER credentials created by this user in this org
    2. WORKSPACE credentials for the active workspace (if workspace is set)
    3. ORG credentials for the active org

    Returns a list of credential metadata dicts (not decrypted payloads).
    """
    results: list[dict] = []

    # 1. User-scoped credentials
    user_where: IntegrationCredentialWhereInput = {
        "organizationId": organization_id,
        "ownerType": CredentialOwnerType.USER,
        "ownerId": user_id,
        "status": "active",
    }
    if provider:
        user_where["provider"] = provider

    user_creds = await prisma.integrationcredential.find_many(where=user_where)
    for c in user_creds:
        results.append(_cred_to_metadata(c, scope="USER"))

    # 2. Workspace-scoped credentials (only if workspace is active)
    if team_id:
        ws_where: IntegrationCredentialWhereInput = {
            "organizationId": organization_id,
            "ownerType": CredentialOwnerType.TEAM,
            "ownerId": team_id,
            "status": "active",
        }
        if provider:
            ws_where["provider"] = provider

        ws_creds = await prisma.integrationcredential.find_many(where=ws_where)
        for c in ws_creds:
            results.append(_cred_to_metadata(c, scope="TEAM"))

    # 3. Org-scoped credentials
    org_where: IntegrationCredentialWhereInput = {
        "organizationId": organization_id,
        "ownerType": CredentialOwnerType.ORG,
        "ownerId": organization_id,
        "status": "active",
    }
    if provider:
        org_where["provider"] = provider

    org_creds = await prisma.integrationcredential.find_many(where=org_where)
    for c in org_creds:
        results.append(_cred_to_metadata(c, scope="ORG"))

    return results


async def get_credential_by_id(
    credential_id: str,
    user_id: str,
    organization_id: str,
    team_id: str | None = None,
    decrypt: bool = False,
) -> Optional[dict]:
    """Get a specific credential by ID if the user has access.

    Access rules (enforced HERE, not trusted to callers):
    - USER creds: only the creating user can access
    - TEAM creds: only via the matching active team, or verified team
      membership when the caller's active context is a different team
    - ORG creds: an org member whose role covers the org's resources,
      which the role matrix in ``autogpt_libs.auth.permissions`` grants to
      owners, admins and plain members, never to a billing manager
    """
    cred = await prisma.integrationcredential.find_unique(where={"id": credential_id})
    if cred is None or cred.organizationId != organization_id:
        return None

    if cred.ownerType == "USER" and cred.createdByUserId != user_id:
        return None

    if cred.ownerType == "TEAM" and cred.ownerId != team_id:
        # Not the active team — allow only if the user is actually a
        # member of the owning team. Without this check any org member
        # could fetch (and with decrypt=True, exfiltrate) another
        # team's secrets by ID.
        membership = await prisma.teammember.find_unique(
            where={"teamId_userId": {"teamId": cred.ownerId, "userId": user_id}}
        )
        if membership is None or membership.status != "ACTIVE":
            return None

    if cred.ownerType == "ORG":
        # Membership is not the rule: a role that covers only the org's
        # billing covers its spend, not its secrets.
        org_membership = await prisma.orgmember.find_unique(
            where={"orgId_userId": {"orgId": organization_id, "userId": user_id}}
        )
        if (
            org_membership is None
            or org_membership.status != "ACTIVE"
            or not org_role_grants_resources(org_membership)
        ):
            return None

    result = _cred_to_metadata(cred, scope=cred.ownerType)
    if decrypt:
        result["payload"] = _cryptor.decrypt(cred.encryptedPayload)

    return result


async def create_credential(
    organization_id: str,
    owner_type: CredentialOwnerType,
    owner_id: str,  # userId, teamId, or orgId
    provider: str,
    credential_type: str,
    display_name: str,
    payload: dict,
    user_id: str,
    expires_at=None,
    metadata: dict | None = None,
) -> dict:
    """Create a new scoped credential."""
    encrypted = _cryptor.encrypt(payload)

    cred = await prisma.integrationcredential.create(
        data={
            "organizationId": organization_id,
            "ownerType": owner_type,
            "ownerId": owner_id,
            "provider": provider,
            "credentialType": credential_type,
            "displayName": display_name,
            "encryptedPayload": encrypted,
            "createdByUserId": user_id,
            "expiresAt": expires_at,
            "metadata": SafeJson(metadata) if metadata is not None else None,
        }
    )

    return _cred_to_metadata(cred, scope=owner_type)


async def delete_credential(
    credential_id: str,
    user_id: str,
    organization_id: str,
    is_org_admin: bool = False,
) -> None:
    """Soft-delete a credential by setting status to 'revoked'.

    Only the creator may revoke, unless ``is_org_admin`` is set — which
    callers must derive from a verified RequestContext (owner/admin),
    never from request input.
    """
    cred = await prisma.integrationcredential.find_unique(where={"id": credential_id})
    if cred is None or cred.organizationId != organization_id:
        raise ValueError(f"Credential {credential_id} not found")

    if not is_org_admin and cred.createdByUserId != user_id:
        raise ValueError(f"Credential {credential_id} not found")

    await prisma.integrationcredential.update(
        where={"id": credential_id},
        data={"status": "revoked"},
    )


def _cred_to_metadata(cred, scope: str) -> dict:
    """Convert a Prisma IntegrationCredential to a metadata dict."""
    return {
        "id": cred.id,
        "provider": cred.provider,
        "credentialType": cred.credentialType,
        "displayName": cred.displayName,
        "scope": scope,
        "createdByUserId": cred.createdByUserId,
        "lastUsedAt": cred.lastUsedAt,
        "expiresAt": cred.expiresAt,
        "createdAt": cred.createdAt,
    }
