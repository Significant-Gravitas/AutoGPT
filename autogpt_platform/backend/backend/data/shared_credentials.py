"""Connections a team or an organization owns.

A connection is an ``IntegrationCredential`` row. A person's own (owner USER)
go through `backend.data.user`, which replaces a person's whole list at once.
A team's (owner TEAM: ``ownerId`` and ``teamId`` are the team) and the
organization's (owner ORG: ``ownerId`` is the organization, in its home) are
read and written one row at a time here and in
`backend.data.shared_credential_access`, so a member's write never touches
another row. They stay when whoever added them leaves or deletes their
account: removal and erasure delete only USER rows.

Seeing or using one takes `SharedAction.USE_CONNECTION` where it lives;
adding or giving one takes `SharedAction.MANAGE_CONNECTIONS`, and removing
one `SharedAction.REMOVE_CONNECTION`, which the organization's owner and
admins also hold on a team they aren't in (`backend.data.ownership`).
"""

import logging
from time import time

from prisma.enums import CredentialOwnerType
from prisma.models import IntegrationCredential
from prisma.types import IntegrationCredentialWhereInput
from pydantic import BaseModel

from backend.data.db import prisma
from backend.data.model import CREDENTIALS_ADAPTER, Credentials, OAuth2Credentials
from backend.util.encryption import JSONCryptor
from backend.util.exceptions import NotFoundError

logger = logging.getLogger(__name__)

SHARED_OWNER_TYPES = [CredentialOwnerType.TEAM, CredentialOwnerType.ORG]


class SharedCredential(BaseModel):
    """A connection a team or an organization owns."""

    credentials: Credentials
    owner_type: CredentialOwnerType
    organization_id: str
    team_id: str | None
    created_by_user_id: str

    @property
    def owner_key(self) -> str:
        return shared_owner_key(self.organization_id, self.team_id)


def shared_owner_key(organization_id: str, team_id: str | None) -> str:
    """The key of the team *team_id*'s connections, or of the organization's
    own when *team_id* is None, as `backend.data.ownership.owner_key` spells
    it. The credentials store keeps each owner's list and locks under it."""
    return f"team:{team_id}" if team_id is not None else f"org:{organization_id}"


def parse_shared_owner_key(key: str) -> tuple[CredentialOwnerType, str]:
    """The owner type and ``ownerId`` a `shared_owner_key` names.

    Raises:
        ValueError: *key* names neither a team nor an organization.
    """
    kind, _, owner_id = key.partition(":")
    if kind == "team" and owner_id:
        return CredentialOwnerType.TEAM, owner_id
    if kind == "org" and owner_id:
        return CredentialOwnerType.ORG, owner_id
    raise ValueError(f"Not a team's or an organization's key: {key!r}")


async def list_shared_credentials(
    organization_id: str, team_id: str | None
) -> list[SharedCredential]:
    """The organization's own connections, and the team *team_id*'s when it
    is given: the active ones, oldest first."""
    owners: list[IntegrationCredentialWhereInput] = [
        {"ownerType": CredentialOwnerType.ORG, "ownerId": organization_id}
    ]
    if team_id is not None:
        owners.append(
            {
                "ownerType": CredentialOwnerType.TEAM,
                "ownerId": team_id,
                "teamId": team_id,
            }
        )
    rows = await prisma.integrationcredential.find_many(
        where={"organizationId": organization_id, "status": "active", "OR": owners},
        order={"createdAt": "asc"},
    )
    return [shared for row in rows if (shared := to_shared_credential(row))]


async def get_shared_credential(
    credential_id: str, organization_id: str
) -> SharedCredential | None:
    """The active connection *credential_id* if a team of *organization_id*,
    or the organization itself, owns it."""
    row = await prisma.integrationcredential.find_first(
        where={
            "id": credential_id,
            "organizationId": organization_id,
            "OR": [{"ownerType": owner} for owner in SHARED_OWNER_TYPES],
            "status": "active",
        }
    )
    return to_shared_credential(row) if row else None


async def get_owner_credentials(
    owner_key: str, organization_id: str
) -> list[Credentials]:
    """One team's or the organization's active connections, oldest first:
    the list the credentials store reads for *owner_key*."""
    owner_type, owner_id = parse_shared_owner_key(owner_key)
    rows = await prisma.integrationcredential.find_many(
        where={
            "organizationId": organization_id,
            "ownerType": owner_type,
            "ownerId": owner_id,
            "status": "active",
        },
        order={"createdAt": "asc"},
    )
    return [shared.credentials for row in rows if (shared := to_shared_credential(row))]


async def get_owner_credential(
    owner_key: str, organization_id: str, credential_id: str
) -> Credentials | None:
    """*owner_key*'s active connection *credential_id*, read and decrypted on
    its own: the one row a refresh or a lease needs, rather than the owner's
    whole list."""
    owner_type, owner_id = parse_shared_owner_key(owner_key)
    row = await prisma.integrationcredential.find_first(
        where={
            "id": credential_id,
            "organizationId": organization_id,
            "ownerType": owner_type,
            "ownerId": owner_id,
            "status": "active",
        }
    )
    shared = to_shared_credential(row) if row else None
    return shared.credentials if shared else None


async def update_owner_credential(
    owner_key: str, organization_id: str, updated: Credentials
) -> None:
    """Store a refreshed or re-marked copy of one of *owner_key*'s active
    connections, leaving every other row alone.

    Raises:
        NotFoundError: *owner_key* has no active connection with that id.
    """
    owner_type, owner_id = parse_shared_owner_key(owner_key)
    count = await prisma.integrationcredential.update_many(
        where={
            "id": updated.id,
            "organizationId": organization_id,
            "ownerType": owner_type,
            "ownerId": owner_id,
            "status": "active",
        },
        data={
            "encryptedPayload": JSONCryptor().encrypt(updated.model_dump()),
            "displayName": updated.title or updated.provider,
        },
    )
    if count == 0:
        raise NotFoundError(f"Connection #{updated.id} not found")


async def get_near_expiry_shared_oauth_credentials(
    refresh_before: int,
) -> list[tuple[str, str, OAuth2Credentials]]:
    """(owner key, organization id, connection) of each refreshable sign-in a
    live organization or one of its teams owns, whose access token expired at
    or before *refresh_before*. As `backend.data.user`'s version, for trusted
    system callers only."""
    rows = await prisma.integrationcredential.find_many(
        where={
            "status": "active",
            "credentialType": "oauth2",
            "Organization": {"is": {"deletedAt": None}},
            "AND": [
                {"OR": [{"ownerType": owner} for owner in SHARED_OWNER_TYPES]},
                {"OR": [{"teamId": None}, {"Workspace": {"is": {"archivedAt": None}}}]},
            ],
        }
    )
    now = int(time())
    candidates: list[tuple[str, str, OAuth2Credentials]] = []
    for row in rows:
        shared = to_shared_credential(row)
        if shared is None:
            continue
        credential = shared.credentials
        if (
            isinstance(credential, OAuth2Credentials)
            and credential.refresh_strategy == "oauth_handler"
            and not credential.is_managed
            and credential.refresh_token is not None
            and credential.access_token_expires_at is not None
            and credential.access_token_expires_at <= refresh_before
            and (
                credential.refresh_token_expires_at is None
                or credential.refresh_token_expires_at > now
            )
        ):
            candidates.append((shared.owner_key, row.organizationId, credential))
    return candidates


def to_shared_credential(row: IntegrationCredential) -> SharedCredential | None:
    """The connection in a team's or the organization's row; None, logged,
    when its payload can't be read."""
    try:
        credentials = CREDENTIALS_ADAPTER.validate_python(
            JSONCryptor().decrypt(row.encryptedPayload)
        )
    except Exception as e:
        # The error's text can quote what it was given.
        logger.error(
            f"Corrupt shared credential row {row.id}; skipping: {type(e).__name__}"
        )
        return None
    return SharedCredential(
        credentials=credentials,
        owner_type=row.ownerType,
        organization_id=row.organizationId,
        team_id=row.teamId,
        created_by_user_id=row.createdByUserId,
    )
