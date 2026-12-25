"""CRUD operations for phones registered for mobile push (MobilePushDevice)."""

import logging
from datetime import datetime, timezone
from typing import Literal

from prisma import Prisma
from prisma.errors import RecordNotFoundError, UniqueViolationError
from prisma.models import AuthSession, MobilePushDevice
from prisma.types import AuthSessionWhereInput
from pydantic import BaseModel

from backend.data.db import transaction
from backend.data.db_endpoints import db_endpoint

logger = logging.getLogger(__name__)

# Cap on phones per user, so one account cannot register unbounded tokens to
# amplify outbound pushes. A person rarely has more than two or three.
MAX_DEVICES_PER_USER = 10


class MobilePushDeviceDTO(BaseModel):
    """RPC-serializable projection of MobilePushDevice."""

    id: str
    user_id: str
    expo_push_token: str
    platform: Literal["ios", "android"]
    show_previews: bool

    @staticmethod
    def from_db(model: MobilePushDevice) -> "MobilePushDeviceDTO":
        # The column is a plain string; validation refuses any other value.
        return MobilePushDeviceDTO.model_validate(
            {
                "id": model.id,
                "user_id": model.userId,
                "expo_push_token": model.expoPushToken,
                "platform": model.platform,
                "show_previews": model.showPreviews,
            }
        )


@db_endpoint
async def register_mobile_push_device(
    user_id: str,
    auth_session_id: str,
    expo_push_token: str,
    platform: Literal["ios", "android"],
    app_version: str | None,
    show_previews: bool,
) -> MobilePushDeviceDTO:
    """Register a phone, or refresh it, for the session that is signed in on it.

    Raises ``ValueError`` when the session is not this user's live, real
    session (an admin impersonating the user must not receive their pushes),
    or when a new phone would take the user past ``MAX_DEVICES_PER_USER``.
    """
    try:
        return await _register(
            user_id,
            auth_session_id,
            expo_push_token,
            platform,
            app_version,
            show_previews,
        )
    except (UniqueViolationError, RecordNotFoundError):
        # Prisma runs the upsert as a read then a write, and a concurrent
        # register or delete changed the token's row in between. The
        # transaction rolled back, so one more run sees the row as it is now.
        return await _register(
            user_id,
            auth_session_id,
            expo_push_token,
            platform,
            app_version,
            show_previews,
        )


async def _register(
    user_id: str,
    auth_session_id: str,
    expo_push_token: str,
    platform: Literal["ios", "android"],
    app_version: str | None,
    show_previews: bool,
) -> MobilePushDeviceDTO:
    # The lock, purge, count and upsert share one transaction, so the cap
    # holds against parallel registrations.
    async with transaction() as tx:
        await _check_session(tx, user_id, auth_session_id)
        await _lock_user_devices(tx, user_id)
        previous_owner = await _make_room(tx, user_id, expo_push_token)
        row = await MobilePushDevice.prisma(tx).upsert(
            where={"expoPushToken": expo_push_token},
            data={
                "create": {
                    "userId": user_id,
                    "authSessionId": auth_session_id,
                    "expoPushToken": expo_push_token,
                    "platform": platform,
                    "appVersion": app_version,
                    "showPreviews": show_previews,
                },
                "update": {
                    "User": {"connect": {"id": user_id}},
                    "AuthSession": {"connect": {"id": auth_session_id}},
                    "platform": platform,
                    "appVersion": app_version,
                    "showPreviews": show_previews,
                    "failCount": 0,
                    "lastFailedAt": None,
                },
            },
        )
    if previous_owner is not None and previous_owner != user_id:
        logger.info(
            f"Push device {row.id} moved from user {previous_owner} to user {user_id}"
        )
    return MobilePushDeviceDTO.from_db(row)


async def _check_session(tx: Prisma, user_id: str, auth_session_id: str) -> None:
    """Refuse a session that is not this user's own live, real session."""
    session = await AuthSession.prisma(tx).find_unique(where={"id": auth_session_id})
    if (
        session is None
        or session.userId != user_id
        or session.impersonatedBy is not None
        or session.expiresAt <= datetime.now(timezone.utc)
    ):
        raise ValueError("This session cannot register a device")


async def _lock_user_devices(tx: Prisma, user_id: str) -> None:
    """Registrations for one account queue here until the transaction ends,
    so parallel requests cannot each count below the cap and all insert."""
    # execute_raw, not query_raw: pg_advisory_xact_lock returns void, which
    # Prisma cannot deserialize as a result column.
    await tx.execute_raw(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"mobile-push-device:{user_id}",
    )


async def _make_room(tx: Prisma, user_id: str, expo_push_token: str) -> str | None:
    """Drop the user's phones whose session ended, then refuse a phone new to
    the user past the cap. Returns the token's current owner, if any."""
    # A phone whose session ended can never receive again, so it gives up its
    # place before the cap is counted.
    devices = MobilePushDevice.prisma(tx)
    await devices.delete_many(
        where={"userId": user_id, "AuthSession": {"is_not": _deliverable_session()}}
    )
    current = await devices.find_unique(where={"expoPushToken": expo_push_token})
    previous_owner = current.userId if current else None
    if (
        previous_owner != user_id
        and await devices.count(where={"userId": user_id}) >= MAX_DEVICES_PER_USER
    ):
        raise ValueError(f"Device limit of {MAX_DEVICES_PER_USER} per user reached")
    return previous_owner


@db_endpoint
async def get_deliverable_mobile_push_devices(
    user_id: str,
) -> list[MobilePushDeviceDTO]:
    """The user's phones whose registering session is live and their own."""
    rows = await MobilePushDevice.prisma().find_many(
        where={
            "userId": user_id,
            "AuthSession": {"is": _deliverable_session()},
        }
    )
    return [MobilePushDeviceDTO.from_db(row) for row in rows]


def _deliverable_session() -> AuthSessionWhereInput:
    """A session that may receive pushes: real, and not yet expired."""
    return {
        "expiresAt": {"gt": datetime.now(timezone.utc)},
        "impersonatedBy": None,
    }


@db_endpoint
async def delete_mobile_push_device(user_id: str, expo_push_token: str) -> None:
    await MobilePushDevice.prisma().delete_many(
        where={"userId": user_id, "expoPushToken": expo_push_token}
    )


class DeadPushToken(BaseModel):
    """A token Expo reported gone, and when the push that found out went."""

    expo_push_token: str
    sent_at: datetime


@db_endpoint
async def delete_mobile_push_devices_by_token(dead: list[DeadPushToken]) -> int:
    """Delete the rows of tokens Expo reported as no longer registered.

    A row registered again after that push went stays: a reinstalled iPhone
    can get its old token back, and the new registration is live.
    """
    if not dead:
        return 0
    return await MobilePushDevice.prisma().delete_many(
        where={
            "OR": [
                {"expoPushToken": d.expo_push_token, "updatedAt": {"lt": d.sent_at}}
                for d in dead
            ]
        }
    )
