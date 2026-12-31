"""Admin endpoints for a sales-led team plan.

Sales invoices the customer outside the product. An admin then finds the
customer's team organization, sets its plan (tier, seats, end date, status,
note) and adds the credits the invoice bought to its wallet, keyed by the
invoice so adding them twice adds them once.
"""

import asyncio
import functools
import logging

from autogpt_libs.auth import User, requires_admin_user
from fastapi import APIRouter, HTTPException, Query, Security
from pydantic import BaseModel, Field, field_validator

from backend.copilot.turn_queue import resume_queued_turns
from backend.data.org_access import find_user_id_by_email
from backend.data.org_plan_admin import (
    OrgCreditGrantResult,
    OrgPlanInput,
    grant_org_credits,
    list_account_team_orgs,
    set_org_plan,
)
from backend.data.org_plan_list import OrgPlanPage, OrgPlanSearch, list_org_plans
from backend.data.org_plan_summary import OrgPlanSummary, org_plan_summary
from backend.data.payment_reference import typed_reference
from backend.data.setup_refusals import refused_with
from backend.util.background import spawn_background_task

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin/org-plans",
    tags=["admin"],
    dependencies=[Security(requires_admin_user)],
)
# The writes record the admin the token is for (``admin.user_id``), never the
# account an admin acts as with X-Act-As-User-Id.
# The renewal resumes under way in this process, by organization, and the
# organizations whose plan changed again while theirs ran.
_resuming: dict[str, asyncio.Task] = {}
_changed_while_resuming: set[str] = set()


class AddOrgCreditsRequest(BaseModel):
    amount: int = Field(gt=0, le=100_000_000, description="Credits to add (100 = $1).")
    reference: str = Field(
        min_length=1,
        max_length=200,
        description="The invoice or other reference; one reference adds once.",
    )
    note: str | None = Field(default=None, max_length=500)

    _reference = field_validator("reference")(typed_reference)


@router.get("/orgs", summary="List an account's team organizations")
async def list_team_orgs(
    user_id: str | None = Query(default=None),
    email: str | None = Query(default=None, max_length=320),
) -> list[OrgPlanSummary]:
    """The team organizations an account belongs to, by id or sign-in email,
    with each one's plan, seats in use and wallet balance. Admin-only."""
    if user_id is None and email:
        user_id = await find_user_id_by_email(email)
        if user_id is None:
            raise HTTPException(status_code=404, detail="No account uses that email")
    if user_id is None:
        raise HTTPException(status_code=422, detail="Give a user_id or an email")
    return await list_account_team_orgs(user_id)


@router.post("/search", summary="List team organizations with a plan")
async def search_org_plans(
    request: OrgPlanSearch,
    admin: User = Security(requires_admin_user),
) -> OrgPlanPage:
    """Every live team organization that has a plan, by its last day, with how many
    are in each state. Admin-only."""
    # Never what was searched for.
    logger.info(
        f"Admin user {admin.user_id} is listing team plans (page={request.page}, "
        f"states={request.states or 'all'})"
    )
    return await list_org_plans(request)


@router.get("/orgs/{org_id}", summary="Get a team organization's plan")
async def get_team_org_plan(org_id: str) -> OrgPlanSummary:
    """A team organization's plan, seats in use and wallet balance. Admin-only."""
    return await org_plan_summary(org_id)


@router.put("/orgs/{org_id}", summary="Set a team organization's plan")
async def put_team_org_plan(
    org_id: str,
    request: OrgPlanInput,
    admin: User = Security(requires_admin_user),
) -> OrgPlanSummary:
    """Set the plan's tier, seats, end date, status and note. Its members use
    paid features under the tier while the plan is active and not past its end
    date. Admin-only."""
    summary = await set_org_plan(org_id, admin.user_id, request)
    # A renewal lets the chat turns an ended plan held start now.
    _resume_queued_turns_in_background(org_id)
    return summary


def _resume_queued_turns_in_background(org_id: str) -> None:
    """Off the admin's request, as a large organization can have many turns
    to start; ``resume_queued_turns`` logs how it went.

    A plan change while a resume runs for *org_id* in this process asks it
    for one more pass once its current one ends, rather than starting another
    beside it: the pass under way read the plan as it was, and may already
    have refused a turn the new plan lets start."""
    running = _resuming.get(org_id)
    if running is not None and not running.done():
        _changed_while_resuming.add(org_id)
        return
    task = spawn_background_task(
        _resume_until_settled(org_id), name=f"resume-queued-turns-{org_id}"
    )
    _resuming[org_id] = task
    task.add_done_callback(functools.partial(_forget_resume, org_id))


async def _resume_until_settled(org_id: str) -> None:
    """A pass over the organization's queued turns, and another for each time
    its plan changed while one ran."""
    while True:
        _changed_while_resuming.discard(org_id)
        await resume_queued_turns(org_id)
        if org_id not in _changed_while_resuming:
            return


def _forget_resume(org_id: str, task: asyncio.Task) -> None:
    if _resuming.get(org_id) is task:
        del _resuming[org_id]


@router.post(
    "/orgs/{org_id}/credits",
    summary="Add credits to a team organization",
    responses=refused_with(409),
)
async def add_team_org_credits(
    org_id: str,
    request: AddOrgCreditsRequest,
    admin: User = Security(requires_admin_user),
) -> OrgCreditGrantResult:
    """Add credits to the organization's wallet. Repeating a reference adds
    nothing and answers with ``granted`` false. Admin-only."""
    return await grant_org_credits(
        org_id, admin.user_id, request.amount, request.reference, request.note
    )
