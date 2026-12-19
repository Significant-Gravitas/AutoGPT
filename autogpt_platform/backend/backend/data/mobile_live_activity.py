"""CRUD for the iPhone Live Activities that follow a chat (MobileLiveActivity).

Every read and write is scoped to one user: a row is only ever found through
the user who registered it, so one account's turn never reaches another's
lock screen.
"""

from datetime import datetime, timedelta, timezone

from prisma import Prisma
from prisma.models import ChatSession, MobileLiveActivity
from pydantic import BaseModel

from backend.data.db import transaction
from backend.data.mobile_push_device import check_push_session, deliverable_session

# iOS shows a handful of activities per app at once; this only bounds what one
# account can make the backend push to.
MAX_LIVE_ACTIVITIES_PER_USER = 20
# iOS ends an activity after at most 12 hours on screen; a row the phone has
# not touched for that long follows nothing.
LIVE_ACTIVITY_MAX_AGE = timedelta(hours=12)


class LiveActivityDTO(BaseModel):
    """RPC-serializable projection of MobileLiveActivity."""

    activity_id: str
    user_id: str
    chat_session_id: str
    push_token: str
    show_previews: bool
    registered_at: datetime

    @staticmethod
    def from_db(model: MobileLiveActivity) -> "LiveActivityDTO":
        return LiveActivityDTO(
            activity_id=model.activityId,
            user_id=model.userId,
            chat_session_id=model.chatSessionId,
            push_token=model.pushToken,
            show_previews=model.showPreviews,
            registered_at=model.createdAt,
        )


class LiveActivityRegistration(BaseModel):
    user_id: str
    auth_session_id: str
    chat_session_id: str
    activity_id: str
    push_token: str
    show_previews: bool


async def register_live_activity(registration: LiveActivityRegistration) -> None:
    """Store the activity's push token, or its new one.

    Raises ``ValueError`` when the chat is not the user's, the auth session is
    not their own live and real one, the activity id is another user's, or a
    new activity would take the user past ``MAX_LIVE_ACTIVITIES_PER_USER``.
    """
    r = registration
    async with transaction() as tx:
        await check_push_session(tx, r.user_id, r.auth_session_id)
        await _check_chat(tx, r.user_id, r.chat_session_id)
        # Registrations for one account queue here, so parallel ones cannot
        # each count below the cap; and those for one activity id queue here
        # whichever account sends them, so two accounts cannot both find the
        # id free and the second take over the first one's row.
        for key in (
            f"mobile-live-activity:{r.user_id}",
            f"mobile-live-activity-id:{r.activity_id}",
        ):
            await tx.execute_raw(
                "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", key
            )
        await _make_room(tx, r.user_id, r.activity_id)
        await MobileLiveActivity.prisma(tx).upsert(
            where={"activityId": r.activity_id},
            data={
                "create": {
                    "userId": r.user_id,
                    "authSessionId": r.auth_session_id,
                    "chatSessionId": r.chat_session_id,
                    "activityId": r.activity_id,
                    "pushToken": r.push_token,
                    "showPreviews": r.show_previews,
                },
                "update": {
                    "AuthSession": {"connect": {"id": r.auth_session_id}},
                    "pushToken": r.push_token,
                    "showPreviews": r.show_previews,
                },
            },
        )


async def _check_chat(tx: Prisma, user_id: str, chat_session_id: str) -> None:
    chat = await ChatSession.prisma(tx).find_first(
        where={"id": chat_session_id, "userId": user_id}
    )
    if chat is None:
        raise ValueError("Chat not found")


async def _make_room(tx: Prisma, user_id: str, activity_id: str) -> None:
    """Drop the user's activities whose session ended or that iOS has long
    ended, then refuse an activity id another user holds, or one past the
    cap."""
    activities = MobileLiveActivity.prisma(tx)
    stale_before = datetime.now(timezone.utc) - LIVE_ACTIVITY_MAX_AGE
    await activities.delete_many(
        where={
            "userId": user_id,
            "OR": [
                {"AuthSession": {"is_not": deliverable_session()}},
                {"updatedAt": {"lt": stale_before}},
            ],
        }
    )
    current = await activities.find_unique(where={"activityId": activity_id})
    if current is not None and current.userId != user_id:
        raise ValueError("This activity belongs to another account")
    if (
        current is None
        and await activities.count(where={"userId": user_id})
        >= MAX_LIVE_ACTIVITIES_PER_USER
    ):
        raise ValueError(
            f"Live activity limit of {MAX_LIVE_ACTIVITIES_PER_USER} per user reached"
        )


async def get_live_activities(
    user_id: str, chat_session_id: str
) -> list[LiveActivityDTO]:
    """The user's activities following this chat, from live, real sessions."""
    rows = await MobileLiveActivity.prisma().find_many(
        where={
            "userId": user_id,
            "chatSessionId": chat_session_id,
            "AuthSession": {"is": deliverable_session()},
        }
    )
    return [LiveActivityDTO.from_db(row) for row in rows]


async def delete_live_activities(user_id: str, activity_ids: list[str]) -> int:
    """Forget the user's activities with these ids; another user's stay."""
    if not activity_ids:
        return 0
    return await MobileLiveActivity.prisma().delete_many(
        where={"userId": user_id, "activityId": {"in": activity_ids}}
    )


async def delete_gone_live_activities(user_id: str, push_tokens: list[str]) -> int:
    """Forget the user's activities whose push token Apple says is gone. By
    token, not id: an activity that has since sent a new token keeps it."""
    if not push_tokens:
        return 0
    return await MobileLiveActivity.prisma().delete_many(
        where={"userId": user_id, "pushToken": {"in": push_tokens}}
    )
