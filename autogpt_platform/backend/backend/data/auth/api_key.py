import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from autogpt_libs.api_key.keysmith import APIKeySmith
from prisma import Prisma
from prisma.enums import APIKeyPermission, APIKeyStatus
from prisma.models import APIKey as PrismaAPIKey
from prisma.types import APIKeyUpdateManyMutationInput, APIKeyWhereInput
from pydantic import Field

from backend.data.db import prisma
from backend.data.includes import MAX_USER_API_KEYS_FETCH
from backend.data.tenancy import tenancy_for_new_row
from backend.util.exceptions import NotAuthorizedError, NotFoundError

from .base import APIAuthorizationInfo

# Granted only through OAuth, to one client: an API key carrying one could not
# use it, and listing it on a key would suggest it could.
OAUTH_ONLY_PERMISSIONS = frozenset({APIKeyPermission.CONNECT_LOCAL_EXECUTOR})

logger = logging.getLogger(__name__)
keysmith = APIKeySmith()

# How stale a key's recorded last use may get. Writing it on every request
# would add a database write to every External API call.
LAST_USED_RESOLUTION = timedelta(minutes=5)


class APIKeyInfo(APIAuthorizationInfo):
    id: str
    name: str
    head: str = Field(
        description=f"The first {APIKeySmith.HEAD_LENGTH} characters of the key"
    )
    tail: str = Field(
        description=f"The last {APIKeySmith.TAIL_LENGTH} characters of the key"
    )
    status: APIKeyStatus
    description: Optional[str] = None
    owner_type: Optional[str] = None

    type: Literal["api_key"] = "api_key"  # type: ignore

    @staticmethod
    def from_db(api_key: PrismaAPIKey):
        return APIKeyInfo(
            id=api_key.id,
            name=api_key.name,
            head=api_key.head,
            tail=api_key.tail,
            status=APIKeyStatus(api_key.status),
            scopes=[APIKeyPermission(p) for p in api_key.permissions],
            created_at=api_key.createdAt,
            last_used_at=api_key.lastUsedAt,
            revoked_at=api_key.revokedAt,
            description=api_key.description,
            user_id=api_key.userId,
            organization_id=api_key.organizationId,
            owner_type=api_key.ownerType,
            team_id_restriction=api_key.teamIdRestriction,
        )


class APIKeyInfoWithHash(APIKeyInfo):
    hash: str
    salt: str | None = None  # None for legacy keys

    def match(self, plaintext_key: str) -> bool:
        """Returns whether the given key matches this API key object."""
        return keysmith.verify_key(plaintext_key, self.hash, self.salt)

    @staticmethod
    def from_db(api_key: PrismaAPIKey):
        return APIKeyInfoWithHash(
            **APIKeyInfo.from_db(api_key).model_dump(),
            hash=api_key.hash,
            salt=api_key.salt,
        )

    def without_hash(self) -> APIKeyInfo:
        return APIKeyInfo(**self.model_dump(exclude={"hash", "salt"}))


async def create_api_key(
    name: str,
    user_id: str,
    permissions: list[APIKeyPermission],
    description: Optional[str] = None,
    organization_id: Optional[str] = None,
    owner_type: Optional[str] = None,
    team_id_restriction: Optional[str] = None,
) -> tuple[APIKeyInfo, str]:
    """
    Generate a new API key and store it in the database.
    Returns the API key object (without hash) and the plain text key.
    """
    generated_key = keysmith.generate_key()
    organization_id, _ = await tenancy_for_new_row(user_id, organization_id)

    create_data: dict[str, object] = {
        "id": str(uuid.uuid4()),
        "name": name,
        "head": generated_key.head,
        "tail": generated_key.tail,
        "hash": generated_key.hash,
        "salt": generated_key.salt,
        "permissions": [p for p in permissions],
        "description": description,
        "userId": user_id,
        "organizationId": organization_id,
    }
    if owner_type is not None:
        create_data["ownerType"] = owner_type
    if team_id_restriction is not None:
        create_data["teamIdRestriction"] = team_id_restriction
        create_data["teamId"] = team_id_restriction

    saved_key_obj = await PrismaAPIKey.prisma().create(data=create_data)  # type: ignore

    return APIKeyInfo.from_db(saved_key_obj), generated_key.key


async def get_active_api_keys_by_head(
    head: str,
    tail: str | None = None,
) -> list[APIKeyInfoWithHash]:
    where: APIKeyWhereInput = {"head": head, "status": APIKeyStatus.ACTIVE}
    if tail is not None:
        where["tail"] = tail
    results = await PrismaAPIKey.prisma().find_many(where=where)
    return [APIKeyInfoWithHash.from_db(key) for key in results]


async def validate_api_key(
    plaintext_key: str,
    *,
    before_verify: Callable[[], Awaitable[None]] | None = None,
) -> APIKeyInfo | None:
    """
    Validate an API key and return the API key object if valid and active.
    """
    try:
        if not plaintext_key.startswith(APIKeySmith.PREFIX):
            # Every OAuth bearer reaches this line.
            logger.debug("Not an API key: wrong prefix")
            return None

        head = plaintext_key[: APIKeySmith.HEAD_LENGTH]
        # Generated and legacy keys store the final TAIL_LENGTH characters as tail.
        # All head+tail matches, including legacy keys, remain eligible so a
        # collision cannot make an otherwise valid key unauthenticatable.
        tail = plaintext_key[-APIKeySmith.TAIL_LENGTH :]
        potential_matches = await get_active_api_keys_by_head(head, tail=tail)
    except Exception as e:
        logger.error(f"Error while looking up API key: {e}")
        raise RuntimeError("Failed to validate API key") from e

    if not potential_matches:
        return None
    if before_verify is not None:
        await before_verify()
    return await _verify_api_key_candidates(plaintext_key, potential_matches)


async def _verify_api_key_candidates(
    plaintext_key: str, potential_matches: list[APIKeyInfoWithHash]
) -> APIKeyInfo | None:
    try:
        # Scrypt costs tens of milliseconds of CPU, which on the event loop
        # stalls every other request the worker is serving.
        matched_api_key = None
        for potential_match in potential_matches:
            if await asyncio.to_thread(potential_match.match, plaintext_key):
                matched_api_key = potential_match
                break
        if not matched_api_key:
            # API key not found or invalid
            return None

        # Migrate legacy keys to secure format on successful validation
        if matched_api_key.salt is None:
            matched_api_key = await _migrate_key_to_secure_hash(
                plaintext_key, matched_api_key
            )

        # Whether the owner is still a member where the key acts is checked
        # where it is used (v1's `require_auth`, v2's tenancy, the MCP
        # verifier), which refuse a former member's key with a 403 saying so.
        await _record_use(matched_api_key)
        return matched_api_key.without_hash()
    except Exception as e:
        logger.error(f"Error while validating API key: {e}")
        raise RuntimeError("Failed to validate API key") from e


async def _record_use(key_obj: APIKeyInfoWithHash) -> None:
    """Stamp the key's last use, unless it was stamped within the resolution.

    A failed write is logged and swallowed: it must never refuse a valid key.
    """
    now = datetime.now(timezone.utc)
    if key_obj.last_used_at and now - key_obj.last_used_at < LAST_USED_RESOLUTION:
        return
    try:
        updated = await prisma.execute_raw(
            """
            WITH available AS (
                SELECT "id" FROM "APIKey"
                WHERE "id" = $1
                  AND ("lastUsedAt" IS NULL
                       OR "lastUsedAt" <= ($3::timestamptz AT TIME ZONE 'UTC'))
                FOR NO KEY UPDATE SKIP LOCKED
            )
            UPDATE "APIKey" AS key
            SET "lastUsedAt" = ($2::timestamptz AT TIME ZONE 'UTC')
            FROM available WHERE key."id" = available."id"
            """,
            key_obj.id,
            now,
            now - LAST_USED_RESOLUTION,
        )
    except Exception as e:
        logger.warning(f"Failed to record use of API key #{key_obj.id}: {e}")
        return
    if updated:
        key_obj.last_used_at = now


async def _migrate_key_to_secure_hash(
    plaintext_key: str, key_obj: APIKeyInfoWithHash
) -> APIKeyInfoWithHash:
    """Replace the SHA256 hash of a legacy API key with a salted Scrypt hash."""
    try:
        new_hash, new_salt = keysmith.hash_key(plaintext_key)
        await PrismaAPIKey.prisma().update(
            where={"id": key_obj.id}, data={"hash": new_hash, "salt": new_salt}
        )
        logger.info(f"Migrated legacy API key #{key_obj.id} to secure format")
        # Update the API key object with new values for return
        key_obj.hash = new_hash
        key_obj.salt = new_salt
    except Exception as e:
        logger.error(f"Failed to migrate legacy API key #{key_obj.id}: {e}")

    return key_obj


async def revoke_api_key(
    key_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    exact_scope: bool = False,
) -> APIKeyInfo:
    await _get_owned_api_key(
        key_id,
        user_id,
        organization_id,
        "revoke",
        team_id_restriction=team_id_restriction,
        exact_scope=exact_scope,
    )

    try:
        updated_api_key = await _update_unless_revoked(
            key_id,
            user_id,
            organization_id,
            {"status": APIKeyStatus.REVOKED, "revokedAt": datetime.now(timezone.utc)},
            "revoked",
            team_id_restriction=team_id_restriction,
            exact_scope=exact_scope,
        )
    except APIKeyRevokedError as e:
        # Revoking is idempotent; keep the original revokedAt for the audit trail.
        return APIKeyInfo.from_db(e.api_key)

    return APIKeyInfo.from_db(updated_api_key)


async def revoke_api_keys(db: Prisma, where: APIKeyWhereInput) -> int:
    """Revoke every key ``where`` matches, through ``db`` (the client or a
    transaction), and return how many were revoked.

    For keys whose scope is gone, such as the ones a member made in an
    organization they were removed from. A key revoked earlier keeps its
    ``revokedAt``.
    """
    return await db.apikey.update_many(
        where={**where, "status": {"not": APIKeyStatus.REVOKED}},
        data={"status": APIKeyStatus.REVOKED, "revokedAt": datetime.now(timezone.utc)},
    )


async def revoke_user_api_keys(user_id: str) -> int:
    """Revoke every key of the user that isn't revoked yet; returns how many.

    Suspended keys are revoked too, so nothing can bring them back. Keys the
    user minted for an organization are included: they act as the user who
    created them. Keys revoked earlier keep their original ``revokedAt``.
    """
    return await PrismaAPIKey.prisma().update_many(
        where={"userId": user_id, "status": {"not": APIKeyStatus.REVOKED}},
        data={
            "status": APIKeyStatus.REVOKED,
            "revokedAt": datetime.now(timezone.utc),
        },
    )


async def list_user_api_keys(
    user_id: str,
    limit: int = MAX_USER_API_KEYS_FETCH,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    team_ids: list[str] | None = None,
    exact_scope: bool = False,
) -> list[APIKeyInfo]:
    """List the user's keys in the active organization."""
    where: dict[str, object] = {"userId": user_id}
    if organization_id is not None:
        where["organizationId"] = organization_id
    if exact_scope:
        where["organizationId"] = organization_id
        where["teamIdRestriction"] = team_id_restriction
    elif organization_id is not None and team_ids is not None:
        where["OR"] = [
            {"teamIdRestriction": None},
            {"teamIdRestriction": {"in": team_ids}},
        ]

    api_keys = await PrismaAPIKey.prisma().find_many(
        where=where,
        order={"createdAt": "desc"},
        take=limit,
    )

    return [APIKeyInfo.from_db(key) for key in api_keys]


async def suspend_api_key(
    key_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    exact_scope: bool = False,
) -> APIKeyInfo:
    await _get_owned_api_key(
        key_id,
        user_id,
        organization_id,
        "suspend",
        team_id_restriction=team_id_restriction,
        exact_scope=exact_scope,
    )
    updated_api_key = await _update_unless_revoked(
        key_id,
        user_id,
        organization_id,
        {"status": APIKeyStatus.SUSPENDED},
        "suspended",
        team_id_restriction=team_id_restriction,
        exact_scope=exact_scope,
    )
    return APIKeyInfo.from_db(updated_api_key)


def has_permission(api_key: APIKeyInfo, required_permission: APIKeyPermission) -> bool:
    return required_permission in api_key.scopes


async def get_api_key_by_id(
    key_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    exact_scope: bool = False,
) -> APIKeyInfo | None:
    where: dict[str, object] = {"id": key_id, "userId": user_id}
    if organization_id is not None:
        where["organizationId"] = organization_id
    if exact_scope:
        where["organizationId"] = organization_id
        where["teamIdRestriction"] = team_id_restriction

    api_key = await PrismaAPIKey.prisma().find_first(where=where)

    if not api_key:
        return None

    return APIKeyInfo.from_db(api_key)


async def update_api_key_permissions(
    key_id: str,
    user_id: str,
    permissions: list[APIKeyPermission],
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    exact_scope: bool = False,
) -> APIKeyInfo:
    """
    Update the permissions of an API key.
    """
    await _get_owned_api_key(
        key_id,
        user_id,
        organization_id,
        "update",
        team_id_restriction=team_id_restriction,
        exact_scope=exact_scope,
    )
    updated_api_key = await _update_unless_revoked(
        key_id,
        user_id,
        organization_id,
        {"permissions": permissions},
        "changed",
        team_id_restriction=team_id_restriction,
        exact_scope=exact_scope,
    )
    return APIKeyInfo.from_db(updated_api_key)


class APIKeyRevokedError(ValueError):
    """Raised when a write targets a REVOKED key. REVOKED is terminal."""

    def __init__(self, api_key: PrismaAPIKey, action: str):
        super().__init__(f"API key has been revoked and can't be {action}.")
        self.api_key = api_key


async def _get_owned_api_key(
    key_id: str,
    user_id: str,
    organization_id: str | None,
    verb: str,
    *,
    team_id_restriction: str | None = None,
    exact_scope: bool = False,
) -> PrismaAPIKey:
    api_key = await PrismaAPIKey.prisma().find_unique(where={"id": key_id})

    if not api_key:
        raise NotFoundError(f"API key with id {key_id} not found")

    if api_key.userId != user_id:
        raise NotAuthorizedError(f"You do not have permission to {verb} this API key.")

    if organization_id is not None and api_key.organizationId != organization_id:
        raise NotAuthorizedError(f"You do not have permission to {verb} this API key.")

    if exact_scope and (
        api_key.organizationId,
        api_key.teamIdRestriction,
    ) != (organization_id, team_id_restriction):
        raise NotAuthorizedError(f"You do not have permission to {verb} this API key.")

    return api_key


async def _update_unless_revoked(
    key_id: str,
    user_id: str,
    organization_id: str | None,
    data: APIKeyUpdateManyMutationInput,
    action: str,
    *,
    team_id_restriction: str | None = None,
    exact_scope: bool = False,
) -> PrismaAPIKey:
    """Apply ``data`` only while the key is not REVOKED.

    The status check is part of the UPDATE's WHERE clause, so a revoke that
    commits after the caller read the key can't be overwritten; so is the
    key's scope, so a key moved out of it in the meantime is not written.
    """
    where: APIKeyWhereInput = {
        "id": key_id,
        "userId": user_id,
        "status": {"not": APIKeyStatus.REVOKED},
    }
    if organization_id is not None:
        where["organizationId"] = organization_id
    if exact_scope:
        where["organizationId"] = organization_id
        where["teamIdRestriction"] = team_id_restriction

    updated_count = await PrismaAPIKey.prisma().update_many(where=where, data=data)
    api_key = await PrismaAPIKey.prisma().find_unique(where={"id": key_id})

    if updated_count == 0 and api_key and api_key.status == APIKeyStatus.REVOKED:
        raise APIKeyRevokedError(api_key, action)
    if updated_count == 0 or not api_key:
        raise NotFoundError(f"API key #{key_id} vanished while trying to update.")

    return api_key
