"""The per-expert notification switch (ExpertNotificationMute).

A row is a switch a person turned off; no row means on. Every read and write
is keyed by the person, so one teammate's switch never silences another's.
"""

from typing import TypedDict

from prisma.enums import ExpertNotificationScope
from prisma.models import ExpertNotificationMute


async def is_expert_muted(user_id: str, expert_id: str) -> bool:
    """Whether the person turned off notifications from this expert."""
    row = await ExpertNotificationMute.prisma().find_unique(
        where={
            "userId_expertId_scope": {
                "userId": user_id,
                "expertId": expert_id,
                "scope": ExpertNotificationScope.ALL,
            }
        }
    )
    return row is not None


async def is_chat_muted(user_id: str, session_id: str) -> bool:
    """Whether the person turned off the expert this chat of theirs is with.
    A chat with Otto has no expert, so it always notifies."""
    count = await ExpertNotificationMute.prisma().count(
        where={
            "userId": user_id,
            "scope": ExpertNotificationScope.ALL,
            "Expert": {
                "is": {"ChatSessions": {"some": {"id": session_id, "userId": user_id}}}
            },
        }
    )
    return count > 0


async def is_graph_execution_muted(user_id: str, graph_exec_id: str) -> bool:
    """Whether the person turned off the expert a run of theirs was for."""
    count = await ExpertNotificationMute.prisma().count(
        where={
            "userId": user_id,
            "scope": ExpertNotificationScope.ALL,
            "Expert": {
                "is": {
                    "GraphExecutions": {
                        "some": {"id": graph_exec_id, "userId": user_id}
                    }
                }
            },
        }
    )
    return count > 0


async def set_expert_muted(user_id: str, expert_id: str, muted: bool) -> None:
    """Turn the person's notifications from this expert off or back on.

    The caller checks first that the person can see the expert.
    """
    key: _MuteKey = {
        "userId": user_id,
        "expertId": expert_id,
        "scope": ExpertNotificationScope.ALL,
    }
    if not muted:
        await ExpertNotificationMute.prisma().delete_many(where={**key})
        return
    await ExpertNotificationMute.prisma().upsert(
        where={"userId_expertId_scope": key},
        data={"create": {**key}, "update": {}},
    )


class _MuteKey(TypedDict):
    userId: str
    expertId: str
    scope: ExpertNotificationScope
