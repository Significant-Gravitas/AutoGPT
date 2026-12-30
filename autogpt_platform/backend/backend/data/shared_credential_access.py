"""Who may see, add, give or remove the connections a team or an organization
owns, and the writes that do it.

What these rows are is in `backend.data.shared_credentials`. Each write runs
in one transaction with the role check it depends on, and leaves an audit
row. Adds and gives first take the shared side of the tenancy locks
(`backend.data.tenancy`), so a team's deletion or a role change waits for
them, or they for it. A removal needs none: its row update already makes the
team's deletion wait.
"""

from uuid import uuid4

from autogpt_libs.auth.permissions import TeamAccess
from prisma import Prisma
from prisma.enums import CredentialOwnerType
from prisma.models import IntegrationCredential
from prisma.types import AuditLogCreateInput, IntegrationCredentialCreateInput

from backend.data import ownership
from backend.data.db import transaction
from backend.data.model import Credentials
from backend.data.ownership import SharedAction
from backend.data.personal_scope import personal_org_ids
from backend.data.shared_credentials import (
    SHARED_OWNER_TYPES,
    SharedCredential,
    get_shared_credential,
    list_shared_credentials,
    shared_owner_key,
    to_shared_credential,
)
from backend.data.tenancy import lock_live_scope_shared
from backend.data.user import lock_user_credentials
from backend.integrations.credentials_store import provider_matches
from backend.integrations.providers import ProviderName
from backend.util.encryption import JSONCryptor
from backend.util.exceptions import (
    ConflictError,
    InvalidInputError,
    NeedConfirmation,
    NotAuthorizedError,
    NotFoundError,
)
from backend.util.json import SafeJson

MAX_SHARED_CREDENTIALS_PER_OWNER = 100
NOT_FOUND = "Connection not found"
TEAM_NOT_FOUND = "Team not found"
PERSONAL_ORG = "A connection in a personal organization stays yours"
HAS_TRIGGERS = "Triggers use this connection; remove them first"
STAYS_WITH_ACCOUNT = "This connection stays with the account that made it"
MANAGED = "Connections AutoGPT manages can't be added by hand"


async def list_usable_shared_credentials(
    user_id: str, organization_id: str, team_id: str | None
) -> list[SharedCredential]:
    """The connections *user_id* may use in *organization_id*: the org's own,
    and the team *team_id*'s when it is given; none where their role stops
    them."""
    org_allowed = await _may(user_id, organization_id, None)
    team_allowed = team_id is not None and await _may(user_id, organization_id, team_id)
    found = await list_shared_credentials(
        organization_id, team_id if team_allowed else None
    )
    return [
        shared
        for shared in found
        if shared.owner_type == CredentialOwnerType.TEAM or org_allowed
    ]


async def get_usable_shared_credential(
    user_id: str, organization_id: str, credential_id: str
) -> SharedCredential | None:
    """The team's or organization's connection *credential_id* if *user_id*
    may use it; None as well when it doesn't exist."""
    shared = await get_shared_credential(credential_id, organization_id)
    if shared is None or not await _may(user_id, organization_id, shared.team_id):
        return None
    return shared


async def usable_credential_ids(
    user_id: str, organization_id: str | None, credential_ids: list[str]
) -> list[str]:
    """Those of *credential_ids* that a run of *user_id* in *organization_id* (None:
    their personal one) could use: their own there, and those `get_usable_shared_credential`
    finds. One query for them all, and one look at the role for each team that owns any;
    what the connections hold isn't read."""
    places = [organization_id] if organization_id else await personal_org_ids(user_id)
    found = await IntegrationCredential.prisma().find_many(
        where={
            "id": {"in": credential_ids},
            "organizationId": {"in": places},
            "status": "active",
            "OR": [
                {"ownerType": CredentialOwnerType.USER, "ownerId": user_id},
                {"ownerType": {"in": SHARED_OWNER_TYPES}},
            ],
        }
    )
    allowed = {
        team_id: organization_id is not None
        and await _may(user_id, organization_id, team_id)
        for team_id in {row.teamId for row in found if row.ownerType != "USER"}
    }
    return [row.id for row in found if row.ownerType == "USER" or allowed[row.teamId]]


async def get_manageable_shared_credential(
    user_id: str, organization_id: str, credential_id: str
) -> SharedCredential:
    """The team's or organization's connection *credential_id* if *user_id*
    may remove it, checked before anything waits on it. The organization's
    owner and admins may remove a team's without being in it, though they
    may not use it.

    Raises:
        NotFoundError: there's no such connection, or they may neither use
            nor remove it.
        NotAuthorizedError: they may use it but not remove it.
    """
    shared = await get_shared_credential(credential_id, organization_id)
    if shared is None:
        raise NotFoundError(NOT_FOUND)
    refusal = await ownership.shared_role_refusal(
        user_id, organization_id, shared.team_id, SharedAction.REMOVE_CONNECTION
    )
    if refusal is not None:
        if not await _may(user_id, organization_id, shared.team_id):
            raise NotFoundError(NOT_FOUND)
        raise NotAuthorizedError(refusal)
    return shared


async def add_shared_credential(
    credentials: Credentials,
    *,
    user_id: str,
    organization_id: str,
    team_id: str | None,
) -> SharedCredential:
    """Store *credentials*, under a new id, as a connection of the team
    *team_id*, or of the organization when *team_id* is None.

    Raises:
        NotFoundError: the team isn't one of the organization's, or it's
            archived.
        NotAuthorizedError: the organization is personal, or *user_id* may
            not manage connections there.
        InvalidInputError: the credentials claim AutoGPT manages them, or
            that team or organization holds the most connections allowed.
    """
    if credentials.is_managed:
        raise InvalidInputError(MANAGED)
    stored = credentials.model_copy(update={"id": str(uuid4())})
    async with transaction() as tx:
        await lock_live_scope_shared(tx, user_id, organization_id, team_id)
        owner_type = await _require_manager(user_id, organization_id, team_id, tx)
        await _check_room(organization_id, team_id, tx)
        row = await tx.integrationcredential.create(
            data=IntegrationCredentialCreateInput(
                id=stored.id,
                organizationId=organization_id,
                ownerType=owner_type,
                ownerId=team_id or organization_id,
                teamId=team_id,
                provider=stored.provider,
                credentialType=stored.type,
                displayName=stored.title or stored.provider,
                encryptedPayload=JSONCryptor().encrypt(stored.model_dump()),
                createdByUserId=user_id,
            )
        )
        await _audit(tx, row, user_id, "SHARED_CREDENTIAL_ADDED")
    return SharedCredential(
        credentials=stored,
        owner_type=owner_type,
        organization_id=organization_id,
        team_id=team_id,
        created_by_user_id=user_id,
    )


async def give_credential(
    credential_id: str,
    *,
    user_id: str,
    organization_id: str,
    team_id: str | None,
    confirm_sign_in: bool,
) -> SharedCredential:
    """Give one of *user_id*'s own connections in *organization_id* to the
    team *team_id*, or to the organization when *team_id* is None. The row
    keeps its id, so workflows that name it keep naming it, and its
    ``createdByUserId``.

    Raises:
        NotFoundError: it isn't the user's active connection here, or the
            team isn't one of the organization's.
        NotAuthorizedError: the organization is personal, the user may not
            manage connections there, or the connection stays with its
            account (AutoGPT-managed, or a sign-in its provider refreshes).
        ConflictError: triggers use it.
        NeedConfirmation: it signs in as the user and *confirm_sign_in* is
            False.
        InvalidInputError: the team or organization holds the most
            connections allowed.
    """
    async with transaction() as tx:
        await lock_live_scope_shared(tx, user_id, organization_id, team_id)
        await lock_user_credentials(tx, user_id)
        row = await tx.integrationcredential.find_first(
            where={
                "id": credential_id,
                "organizationId": organization_id,
                "ownerType": CredentialOwnerType.USER,
                "ownerId": user_id,
                "status": "active",
            }
        )
        own = to_shared_credential(row) if row else None
        if own is None:
            raise NotFoundError(NOT_FOUND)
        _check_giveable(own.credentials)
        owner_type = await _require_manager(user_id, organization_id, team_id, tx)
        if await tx.integrationwebhook.find_first(
            where={"credentialsId": credential_id}
        ):
            raise ConflictError(HAS_TRIGGERS)
        if own.credentials.type == "oauth2" and not confirm_sign_in:
            raise NeedConfirmation(
                f"This connection signs in to {own.credentials.provider} as you. "
                "Once it's shared, everyone who may use it acts as you there, "
                "in the shared workflows and in their own."
            )
        await _check_room(organization_id, team_id, tx)
        given = await tx.integrationcredential.update(
            where={"id": credential_id},
            data={
                "ownerType": owner_type,
                "ownerId": team_id or organization_id,
                "teamId": team_id,
            },
        )
        # Kept for a delete that takes neither of this transaction's locks.
        if given is None:
            raise NotFoundError(NOT_FOUND)
        action = "CREDENTIAL_GIVEN_TO_TEAM" if team_id else "CREDENTIAL_GIVEN_TO_ORG"
        await _audit(tx, given, user_id, action, user_id)
    return own.model_copy(update={"owner_type": owner_type, "team_id": team_id})


async def remove_shared_credential(
    credential_id: str, *, user_id: str, organization_id: str
) -> SharedCredential:
    """Revoke a connection a team of *organization_id*, or the organization,
    owns. Revoking its tokens at the provider is the caller's to do. The
    audit row names who removed it, and says so when they weren't in its
    team, as an owner or admin of the organization may be.

    Raises:
        NotFoundError: there's no such connection, or *user_id* may neither
            use nor remove it.
        NotAuthorizedError: they may use it but not remove it.
        ConflictError: triggers use it.
    """
    async with transaction() as tx:
        row = await tx.integrationcredential.find_first(
            where={
                "id": credential_id,
                "organizationId": organization_id,
                "ownerType": {"in": SHARED_OWNER_TYPES},
                "status": "active",
            }
        )
        removed = to_shared_credential(row) if row else None
        if row is None or removed is None:
            raise NotFoundError(NOT_FOUND)
        # The route checked this before taking the lease; it's checked again
        # here, in the transaction that writes.
        refusal = await ownership.shared_role_refusal(
            user_id, organization_id, row.teamId, SharedAction.REMOVE_CONNECTION, tx
        )
        if refusal is not None:
            if not await _may(user_id, organization_id, row.teamId, tx):
                raise NotFoundError(NOT_FOUND)
            raise NotAuthorizedError(refusal)
        if await tx.integrationwebhook.find_first(
            where={"credentialsId": credential_id}
        ):
            raise ConflictError(HAS_TRIGGERS)
        await tx.integrationcredential.update(
            where={"id": credential_id}, data={"status": "revoked"}
        )
        from_outside = row.teamId is not None and (
            await ownership.shared_access(user_id, organization_id, row.teamId, tx)
            is TeamAccess.VIEW
        )
        await _audit(
            tx,
            row,
            user_id,
            "SHARED_CREDENTIAL_REMOVED",
            removed_from_outside_the_team=from_outside,
        )
    return removed


async def _may(
    user_id: str,
    organization_id: str,
    team_id: str | None,
    client: Prisma | None = None,
) -> bool:
    """Whether *user_id* may use the connections of the team *team_id*, or of
    the organization when *team_id* is None."""
    refusal = await ownership.shared_role_refusal(
        user_id, organization_id, team_id, SharedAction.USE_CONNECTION, client
    )
    return refusal is None


async def _require_manager(
    user_id: str, organization_id: str, team_id: str | None, tx: Prisma
) -> CredentialOwnerType:
    """The owner type of connections added to *team_id*, or to the
    organization, once *user_id* is found to manage them there."""
    if team_id is not None and not await tx.team.find_first(
        where={"id": team_id, "orgId": organization_id, "archivedAt": None}
    ):
        raise NotFoundError(TEAM_NOT_FOUND)
    owner = await ownership.owner_type_for_new_row(organization_id, team_id, tx)
    if not ownership.is_shared(owner):
        raise NotAuthorizedError(PERSONAL_ORG)
    await ownership.require_shared_role(
        user_id, organization_id, team_id, SharedAction.MANAGE_CONNECTIONS, tx
    )
    return CredentialOwnerType.TEAM if team_id else CredentialOwnerType.ORG


def _check_giveable(credentials: Credentials) -> None:
    if credentials.is_managed or (
        credentials.type == "oauth2"
        and (
            credentials.refresh_strategy == "provider_runtime"
            # An older row spells it "ProviderName.CODEX".
            or provider_matches(credentials.provider, ProviderName.CODEX.value)
        )
    ):
        raise NotAuthorizedError(STAYS_WITH_ACCOUNT)


async def _check_room(organization_id: str, team_id: str | None, tx: Prisma) -> None:
    """Refuse a new connection for an owner already at the limit. Adds and
    gives for one owner take its lock until their transaction ends, so two
    can't both count the room left and both take it."""
    await tx.execute_raw(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"shared-credentials:{shared_owner_key(organization_id, team_id)}",
    )
    if await _held(organization_id, team_id, tx) >= MAX_SHARED_CREDENTIALS_PER_OWNER:
        raise InvalidInputError(
            f"A team or organization holds at most "
            f"{MAX_SHARED_CREDENTIALS_PER_OWNER} connections; remove one first"
        )


async def _held(organization_id: str, team_id: str | None, tx: Prisma) -> int:
    """How many active connections the team *team_id*, or the organization
    when it is None, holds."""
    return await tx.integrationcredential.count(
        where={
            "organizationId": organization_id,
            "ownerType": {"in": SHARED_OWNER_TYPES},
            "ownerId": team_id or organization_id,
            "status": "active",
        }
    )


async def _audit(
    tx: Prisma,
    row: IntegrationCredential,
    actor_user_id: str,
    action: str,
    previous_owner_user_id: str | None = None,
    *,
    removed_from_outside_the_team: bool = False,
) -> None:
    after: dict[str, str | bool] = {
        "ownerType": str(row.ownerType),
        "provider": row.provider,
    }
    if removed_from_outside_the_team:
        # An owner or admin of the organization removed a team's connection
        # without being in the team.
        after["removedFromOutsideTheTeam"] = True
    data: AuditLogCreateInput = {
        "organizationId": row.organizationId,
        "teamId": row.teamId,
        "actorUserId": actor_user_id,
        "entityType": "IntegrationCredential",
        "entityId": row.id,
        "action": action,
        # A row's enum column reads back as its plain string.
        "afterJson": SafeJson(after),
    }
    if previous_owner_user_id is not None:
        data["beforeJson"] = SafeJson(
            {
                "ownerType": CredentialOwnerType.USER.value,
                "ownerId": previous_owner_user_id,
            }
        )
    await tx.auditlog.create(data=data)
