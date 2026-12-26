"""Who is in a multiplayer chat.

A chat starts as one person's: ``ChatSession.userId`` created it and is the
only person who can read it. Adding someone makes it multiplayer
(``ChatSession.isMultiplayer``): its creator gets an OWNER row here and each
person added a MEMBER row. Everyone with an active row reads the whole chat,
and each turn runs as whoever sent it. Renaming, pinning, archiving, deleting
and public share links stay the creator's.

Leaving sets ``leftAt`` instead of deleting the row, so the chat still names
who said what.
"""

from datetime import UTC, datetime
from typing import Literal

from prisma.enums import ChatParticipantRole
from prisma.models import ChatSession as PrismaChatSession
from prisma.models import ChatSessionParticipant as PrismaChatSessionParticipant
from prisma.types import (
    ChatSessionParticipantCreateInput,
    ChatSessionParticipantWhereUniqueInput,
)
from pydantic import BaseModel

from backend.data import db

# The most people one chat holds at once, its creator included.
MAX_CHAT_PARTICIPANTS = 20


class ChatFullError(ValueError):
    """Adding these people would take the chat past MAX_CHAT_PARTICIPANTS."""


class ChatParticipant(BaseModel):
    user_id: str
    role: Literal["owner", "member"]
    name: str | None = None
    email: str | None = None
    joined_at: datetime

    @classmethod
    def from_db(cls, row: PrismaChatSessionParticipant) -> "ChatParticipant":
        return cls(
            user_id=row.userId,
            role="owner" if row.role == "OWNER" else "member",
            name=row.User.name if row.User else None,
            email=row.User.email if row.User else None,
            joined_at=row.joinedAt,
        )


async def is_chat_participant(session_id: str, user_id: str) -> bool:
    """Whether *user_id* is in the multiplayer chat *session_id* now."""
    row = await PrismaChatSessionParticipant.prisma().find_first(
        where={"sessionId": session_id, "userId": user_id, "leftAt": None}
    )
    return row is not None


async def list_chat_participants(session_id: str) -> list[ChatParticipant]:
    """Everyone in the chat now: its creator first, then by when they joined."""
    rows = await PrismaChatSessionParticipant.prisma().find_many(
        where={"sessionId": session_id, "leftAt": None},
        include={"User": True},
        order=[{"role": "asc"}, {"joinedAt": "asc"}],
    )
    return [ChatParticipant.from_db(row) for row in rows]


async def add_chat_participants(
    session_id: str,
    owner_id: str,
    added_by_user_id: str,
    user_ids: list[str],
) -> None:
    """Make the chat multiplayer, if it isn't yet, and add *user_ids* to it.

    Someone who left comes back in. The chat's row is locked first, so two
    adds at the same moment can't both squeeze under MAX_CHAT_PARTICIPANTS.
    Raises ChatFullError, and adds nobody, when they would not all fit.
    """
    async with db.transaction() as tx:
        await db.query_raw_with_schema(
            'SELECT 1 FROM {schema_prefix}"ChatSession" WHERE "id" = $1 FOR UPDATE',
            session_id,
            client=tx,
        )
        active = await PrismaChatSessionParticipant.prisma(tx).find_many(
            where={"sessionId": session_id, "leftAt": None}
        )
        present = {row.userId for row in active} | {owner_id}
        joining = sorted(set(user_ids) - present)
        if len(present) + len(joining) > MAX_CHAT_PARTICIPANTS:
            raise ChatFullError(f"A chat holds at most {MAX_CHAT_PARTICIPANTS} people.")
        await PrismaChatSession.prisma(tx).update(
            where={"id": session_id}, data={"isMultiplayer": True}
        )
        await PrismaChatSessionParticipant.prisma(tx).upsert(
            where=_row(session_id, owner_id),
            data={
                "create": _new_row(
                    session_id, owner_id, ChatParticipantRole.OWNER, None
                ),
                "update": {"leftAt": None},
            },
        )
        for user_id in joining:
            await PrismaChatSessionParticipant.prisma(tx).upsert(
                where=_row(session_id, user_id),
                data={
                    "create": _new_row(
                        session_id,
                        user_id,
                        ChatParticipantRole.MEMBER,
                        added_by_user_id,
                    ),
                    "update": {
                        "leftAt": None,
                        "joinedAt": datetime.now(UTC),
                        "addedByUserId": added_by_user_id,
                    },
                },
            )


async def remove_chat_participant(session_id: str, user_id: str) -> bool:
    """Take *user_id* out of the chat; False when they were not in it.

    Its creator can't be taken out: they delete the chat instead.
    """
    removed = await PrismaChatSessionParticipant.prisma().update_many(
        where={
            "sessionId": session_id,
            "userId": user_id,
            "leftAt": None,
            "role": ChatParticipantRole.MEMBER,
        },
        data={"leftAt": datetime.now(UTC)},
    )
    return removed > 0


def _row(session_id: str, user_id: str) -> ChatSessionParticipantWhereUniqueInput:
    return {"sessionId_userId": {"sessionId": session_id, "userId": user_id}}


def _new_row(
    session_id: str,
    user_id: str,
    role: ChatParticipantRole,
    added_by_user_id: str | None,
) -> ChatSessionParticipantCreateInput:
    row: ChatSessionParticipantCreateInput = {
        "Session": {"connect": {"id": session_id}},
        "User": {"connect": {"id": user_id}},
        "role": role,
    }
    if added_by_user_id is not None:
        row["addedByUserId"] = added_by_user_id
    return row
