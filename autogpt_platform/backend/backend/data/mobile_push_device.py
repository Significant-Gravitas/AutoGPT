"""CRUD operations for phones registered for mobile push (MobilePushDevice)."""

import hashlib
from datetime import datetime, timezone
from typing import Literal

from prisma.errors import RecordNotFoundError, UniqueViolationError
from prisma.models import AuthSession, MobilePushDevice
from pydantic import BaseModel

from backend.data.db import transaction

# Cap on phones per user, so one account cannot register unbounded tokens to
# amplify outbound pushes. A person rarely has more than two or three.
MAX_DEVICES_PER_USER = 10


class PushTokenInUseError(ValueError):
    """The token belongs to another account's live session on a different install."""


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


async def register_mobile_push_device(
    user_id: str,
    auth_session_id: str,
    expo_push_token: str,
    install_id: str,
    platform: Literal["ios", "android"],
    app_version: str | None,
    show_previews: bool,
) -> MobilePushDeviceDTO:
    """Register a phone, or refresh it, for the session that is signed in on it.

    Raises ``ValueError`` when the session is not this user's live, real
    session (an admin impersonating the user must not receive their pushes),
    or when a new phone would take the user past ``MAX_DEVICES_PER_USER``.
    Raises ``PushTokenInUseError`` when another account's live session holds
    the token and the request does not come from the same app install.
    """
    try:
        return await _register(
            user_id,
            auth_session_id,
            expo_push_token,
            install_id,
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
            install_id,
            platform,
            app_version,
            show_previews,
        )


async def _register(
    user_id: str,
    auth_session_id: str,
    expo_push_token: str,
    install_id: str,
    platform: Literal["ios", "android"],
    app_version: str | None,
    show_previews: bool,
) -> MobilePushDeviceDTO:
    async with transaction() as tx:
        session = await AuthSession.prisma(tx).find_unique(
            where={"id": auth_session_id}
        )
        if session is None or session.userId != user_id or not _is_live(session):
            raise ValueError("This session cannot register a device")

        # Registrations for one account queue here until this transaction
        # ends, so parallel requests cannot each count below the cap and all
        # insert. execute_raw, not query_raw: pg_advisory_xact_lock returns
        # void, which Prisma cannot deserialize as a result column.
        await tx.execute_raw(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            f"mobile-push-device:{user_id}",
        )

        devices = MobilePushDevice.prisma(tx)
        current = await devices.find_unique(where={"expoPushToken": expo_push_token})
        install_id_hash = hashlib.sha256(install_id.encode()).hexdigest()
        is_new_for_user = current is None or current.userId != user_id
        # Moving a token off another account needs proof that this is the same
        # install, unless that account's session can no longer receive.
        if (
            current is not None
            and is_new_for_user
            and current.installIdHash != install_id_hash
            and _is_live(
                await AuthSession.prisma(tx).find_unique(
                    where={"id": current.authSessionId}
                )
            )
        ):
            raise PushTokenInUseError("This phone is registered to another account.")
        if (
            is_new_for_user
            and await devices.count(where={"userId": user_id}) >= MAX_DEVICES_PER_USER
        ):
            raise ValueError(f"Device limit of {MAX_DEVICES_PER_USER} per user reached")

        row = await devices.upsert(
            where={"expoPushToken": expo_push_token},
            data={
                "create": {
                    "userId": user_id,
                    "authSessionId": auth_session_id,
                    "expoPushToken": expo_push_token,
                    "installIdHash": install_id_hash,
                    "platform": platform,
                    "appVersion": app_version,
                    "showPreviews": show_previews,
                },
                "update": {
                    "User": {"connect": {"id": user_id}},
                    "AuthSession": {"connect": {"id": auth_session_id}},
                    "installIdHash": install_id_hash,
                    "platform": platform,
                    "appVersion": app_version,
                    "showPreviews": show_previews,
                    "failCount": 0,
                    "lastFailedAt": None,
                },
            },
        )
        return MobilePushDeviceDTO.from_db(row)


def _is_live(session: AuthSession | None) -> bool:
    """A session that may receive pushes: it exists, is real and has not expired."""
    return (
        session is not None
        and session.impersonatedBy is None
        and session.expiresAt > datetime.now(timezone.utc)
    )


async def get_deliverable_mobile_push_devices(
    user_id: str,
) -> list[MobilePushDeviceDTO]:
    """The user's phones whose registering session is live and their own."""
    rows = await MobilePushDevice.prisma().find_many(
        where={
            "userId": user_id,
            "AuthSession": {
                "is": {
                    "expiresAt": {"gt": datetime.now(timezone.utc)},
                    "impersonatedBy": None,
                }
            },
        }
    )
    return [MobilePushDeviceDTO.from_db(row) for row in rows]


async def delete_mobile_push_device(user_id: str, expo_push_token: str) -> None:
    await MobilePushDevice.prisma().delete_many(
        where={"userId": user_id, "expoPushToken": expo_push_token}
    )


async def delete_mobile_push_devices_by_token(expo_push_tokens: list[str]) -> int:
    """Delete the rows of tokens Expo reported as no longer registered."""
    if not expo_push_tokens:
        return 0
    return await MobilePushDevice.prisma().delete_many(
        where={"expoPushToken": {"in": expo_push_tokens}}
    )
