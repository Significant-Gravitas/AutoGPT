"""The switch in an expert's panel that turns off the person's notifications
from that expert: replies they finish and questions or approvals they wait on.
"""

from typing import Any

from autogpt_libs.auth import get_user_id, requires_user
from fastapi import APIRouter, HTTPException, Security
from pydantic import BaseModel

from backend.api.features.experts import experts_db
from backend.data.expert_notifications import is_expert_muted, set_expert_muted

router = APIRouter(
    prefix="/{expert_id}/notifications",
    dependencies=[Security(requires_user)],
)

_NOT_FOUND: dict[int | str, dict[str, Any]] = {404: {"description": "Expert not found"}}


class ExpertNotificationSettings(BaseModel):
    """Whether the expert's replies and requests notify the person."""

    enabled: bool


@router.get(
    "",
    operation_id="get_expert_notification_settings",
    responses=_NOT_FOUND,
)
async def get_expert_notification_settings(
    expert_id: str, user_id: str = Security(get_user_id)
) -> ExpertNotificationSettings:
    await _require_owner(user_id, expert_id)
    return ExpertNotificationSettings(
        enabled=not await is_expert_muted(user_id, expert_id)
    )


@router.put(
    "",
    operation_id="update_expert_notification_settings",
    responses=_NOT_FOUND,
)
async def update_expert_notification_settings(
    expert_id: str,
    request: ExpertNotificationSettings,
    user_id: str = Security(get_user_id),
) -> ExpertNotificationSettings:
    await _require_owner(user_id, expert_id)
    await set_expert_muted(user_id, expert_id, muted=not request.enabled)
    return request


async def _require_owner(user_id: str, expert_id: str) -> None:
    if not await experts_db.owns_active_expert(user_id, expert_id):
        raise HTTPException(status_code=404, detail="Expert not found")
