"""A member's use of a team, which orders their teams in the sidebar
(``team_use``). Mounted under ``/api/orgs/{org_id}/workspaces``."""

from typing import Annotated

from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.models import RequestContext
from fastapi import APIRouter, HTTPException, Security

from . import team_use
from .rollout import require_org_collaboration

router = APIRouter()


@router.post(
    "/{ws_id}/used",
    summary="Record workspace use",
    tags=["orgs", "workspaces"],
    status_code=204,
)
async def record_team_use(
    org_id: str,
    ws_id: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> None:
    """Record that the caller used a team they're an active member of just now.
    404 for anyone else, so a team someone only looks at never joins their
    list. 403 when organizations are off for the caller, or when the request
    is made in another organization than the path's."""
    await require_org_collaboration(ctx.user_id)
    if ctx.org_id != org_id:
        raise HTTPException(
            403, detail="Switch to this organization to record team use"
        )
    if not await team_use.record_team_use(ws_id, ctx.user_id, org_id):
        raise HTTPException(404, detail="You're not a member of this team")
