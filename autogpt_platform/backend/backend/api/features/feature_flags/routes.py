from typing import Annotated

from autogpt_libs.auth import get_optional_user_id
from fastapi import APIRouter, Query, Security

from backend.api.features.orgs import rollout as org_rollout
from backend.copilot.tasks.gating import on_tasks_test_arm
from backend.util.feature_flag.frontend import (
    FrontendFlag,
    FrontendFlagValues,
    evaluate_frontend_flags,
)

router = APIRouter(prefix="/feature-flags", tags=["feature-flags"])


@router.get("", operation_id="get_feature_flags")
async def get_feature_flags(
    user_id: Annotated[str | None, Security(get_optional_user_id)] = None,
    visitor_id: Annotated[
        str | None,
        Query(
            description="A signed-out visitor's analytics id, sent only with their "
            "analytics consent; ignored for a signed-in caller or when malformed."
        ),
    ] = None,
) -> FrontendFlagValues:
    """The frontend's flags for the caller, evaluated as the backend's own reads are."""
    answer = await evaluate_frontend_flags(user_id, visitor_id)
    # An admin's grant turns organizations on for one account, the same
    # answer the backend's gate (`org_collaboration_enabled`) gives.
    if user_id is not None and await org_rollout.org_access_granted(user_id):
        answer.flags[FrontendFlag.SHOW_ORG_SETTINGS] = True
    # A user on the "on" arm of the tasks test group gets tasks as the flag
    # gives them, so the page reads one switch and never an experiment arm.
    # Asked only when the flag just said no: the read enrols a flag-off
    # account on its first call (stores PostHog's arm), so this page load is
    # where most accounts are put in the test group.
    tasks = FrontendFlag.EXPERT_TASKS
    if answer.flags.get(tasks) is not True and await on_tasks_test_arm(user_id):
        answer.flags[tasks] = True
    return answer
