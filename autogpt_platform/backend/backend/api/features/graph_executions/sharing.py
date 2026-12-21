"""Turning a run's public share link on and off, and deleting a run.

A run's share state, its share token and the allowlist of output files the
public link may download have to change together: the public file download
checks only the allowlist. The web app's routes and External API v2 both come
through here, so neither can update one and leave the others behind.

Every function loads the caller's own run first and raises `NotFoundError`
otherwise, so nothing is written for a run someone else owns. Sharing also
needs the caller's role in the run's own org and team to allow it
(`require_role_where_resource_lives`), whatever org the request names, and
deleting the role the web app deletes a run with there, under that scope's
locks (`live_resource_permission_barrier`); withdrawing a share needs
neither, since it only takes exposure away.
"""

from datetime import datetime, timezone

from autogpt_libs.auth.permissions import OrgAction, TeamAction

from backend.data import execution as execution_db
from backend.data.sharing.tokens import generate_share_token
from backend.data.tenancy import (
    live_resource_permission_barrier,
    require_role_where_resource_lives,
)
from backend.util.exceptions import NotAuthorizedError, NotFoundError
from backend.util.settings import Settings

settings = Settings()


async def share_execution(user_id: str, execution_id: str) -> str:
    """Share the caller's run publicly and return its new share token.

    A previous share's file allowlist is dropped before the new token is
    written, so links from an earlier share stop working.
    """
    execution = await _own_execution(user_id, execution_id)
    await require_role_where_resource_lives(
        user_id,
        execution.organization_id,
        execution.team_id,
        OrgAction.SHARE_RESOURCES,
        TeamAction.VIEW_EXECUTIONS,
    )
    share_token = generate_share_token()

    await execution_db.delete_shared_execution_files(execution_id=execution_id)
    # Owner-gated at the DB layer too: a delete racing the check above
    # surfaces as NotFoundError rather than a silent no-op.
    await execution_db.update_graph_execution_share_status(
        execution_id=execution_id,
        user_id=user_id,
        is_shared=True,
        share_token=share_token,
        shared_at=datetime.now(timezone.utc),
    )
    await execution_db.create_shared_execution_files(
        execution_id=execution_id,
        share_token=share_token,
        user_id=user_id,
        outputs=execution.outputs,
    )
    return share_token


async def unshare_execution(user_id: str, execution_id: str) -> None:
    """Revoke the run's public link and every file download it allowed."""
    await _own_execution(user_id, execution_id)

    await execution_db.delete_shared_execution_files(execution_id=execution_id)
    await execution_db.update_graph_execution_share_status(
        execution_id=execution_id,
        user_id=user_id,
        is_shared=False,
        share_token=None,
        shared_at=None,
    )


async def delete_execution(user_id: str, execution_id: str) -> None:
    """Delete the caller's run, revoking the file downloads a share allowed.

    It takes the role the web app deletes a run with, where the run lives,
    checked under that scope's locks and held until the run is gone, as the
    web app's delete holds them: a membership change waits for it, and once
    the caller's place there is gone the delete is refused.

    The shared page already hides deleted runs, but the file download checks
    only the allowlist, which would otherwise outlive the run.
    """
    execution = await execution_db.get_graph_execution_meta(user_id, execution_id)
    if execution is None:
        raise NotFoundError(f"Run #{execution_id} not found")
    async with live_resource_permission_barrier(
        user_id,
        execution.organization_id,
        execution.team_id,
        OrgAction.CREATE_RESOURCES,
        TeamAction.DELETE_AGENTS,
    ) as allowed:
        if not allowed:
            raise NotAuthorizedError("Resource scope is inactive")
        await execution_db.delete_graph_execution(
            graph_exec_id=execution_id,
            user_id=user_id,
            organization_id=execution.organization_id,
            team_id_restriction=execution.team_id,
            exact_scope=True,
        )
        await execution_db.delete_shared_execution_files(execution_id=execution_id)


def share_url(share_token: str) -> str:
    frontend_url = settings.config.frontend_base_url or "http://localhost:3000"
    return f"{frontend_url}/share/{share_token}"


async def _own_execution(
    user_id: str, execution_id: str
) -> execution_db.GraphExecution:
    execution = await execution_db.get_graph_execution(
        user_id=user_id, execution_id=execution_id
    )
    if execution is None:
        raise NotFoundError(f"Run #{execution_id} not found")
    return execution
