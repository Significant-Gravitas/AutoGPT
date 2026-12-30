"""The Prisma inputs a task write sends (``expert_tasks.py``): a new task,
the change a write makes (the version moves on by one), and one event."""

from typing import Any, cast

import prisma.types

from backend.data.expert_task_models import (
    ExpertTaskChanges,
    ExpertTaskDraft,
    ExpertTaskEventDraft,
)
from backend.util.json import SafeJson

# ExpertTaskChanges field -> column; the JSON columns take SafeJson.
_COLUMNS = {
    "title": "title",
    "status": "status",
    "steps": "steps",
    "standing": "standing",
    "waiting_on": "waitingOn",
    "result": "result",
    "next_step": "nextStep",
    "last_sequence": "lastSequence",
    "skipped_at": "skippedAt",
    "seen_at": "seenAt",
    "finished_at": "finishedAt",
    "last_turn_at": "lastTurnAt",
    "start_message_id": "startMessageId",
    "start_sequence": "startSequence",
    "from_session_id": "fromSessionId",
}
_JSON_FIELDS = frozenset({"steps", "result", "next_step"})


def create_input(draft: ExpertTaskDraft) -> prisma.types.ExpertTaskCreateInput:
    return {
        "userId": draft.user_id,
        "sessionId": draft.session_id,
        "expertId": draft.expert_id,
        "fromSessionId": draft.from_session_id,
        "startMessageId": draft.start_message_id,
        "startSequence": draft.start_sequence,
        "originRef": draft.origin_ref,
        "title": draft.title,
        "status": draft.status,
        "origin": draft.origin,
        "steps": SafeJson([step.model_dump() for step in draft.steps]),
        "standing": draft.standing,
        "waitingOn": draft.waiting_on,
        "lastSequence": draft.last_sequence,
    }


def changes_input(
    changes: ExpertTaskChanges,
) -> prisma.types.ExpertTaskUpdateManyMutationInput:
    data: dict[str, Any] = {"version": {"increment": 1}}
    for name, value in changes.model_dump(exclude_none=True, exclude={"clear"}).items():
        data[_COLUMNS[name]] = SafeJson(value) if name in _JSON_FIELDS else value
    for name in changes.clear:
        data[_COLUMNS[name]] = SafeJson(None) if name in _JSON_FIELDS else None
    return cast(prisma.types.ExpertTaskUpdateManyMutationInput, data)


def event_input(
    task_id: str, user_id: str, event: ExpertTaskEventDraft
) -> prisma.types.ExpertTaskEventCreateWithoutRelationsInput:
    return {
        "taskId": task_id,
        "userId": user_id,
        "kind": event.kind,
        "level": event.level,
        "turnId": event.turn_id,
        "data": SafeJson(event.data),
    }
