"""Tools that turn a run's public share link on and off.

The web app and External API v2 share a run through
``graph_executions.sharing``; these tools call the same functions, through
``run_sharing_db()`` because Otto's executor keeps no Prisma connection of
its own. So a share made here changes the run's share state, its link and the
files that link may download together, as a share made anywhere else does.
"""

from typing import Any

from prisma.enums import APIKeyPermission

from backend.api.features.graph_executions.sharing import share_url
from backend.copilot.model import ChatSession
from backend.data.db_accessors import execution_db, run_sharing_db
from backend.data.tenancy import ResourceAccess
from backend.util.exceptions import NotAuthorizedError, NotFoundError

from .agent_output import run_in_chat_scope
from .base import BaseTool
from .models import ErrorResponse, ResponseType, ToolResponseBase

# What the public page shows (`SharedExecutionResponse` and the files its
# share allows), which a caller must know before sharing.
_SHARED_PAGE = (
    "the workflow's name and description, the run's status and start time, "
    "and its outputs and output files"
)


class RunShareResponse(ToolResponseBase):
    """A run's public link after the call: shared with its link, or not."""

    type: ResponseType = ResponseType.RUN_SHARE
    run_id: str
    shared: bool
    share_url: str | None = None


class _RunShareTool(BaseTool):
    @property
    def allow_external_use(self):
        # Sharing hands the run's outputs to anyone with the link, so it costs
        # READ_RUN too, as REST's share routes do in both directions.
        return True, [APIKeyPermission.READ_RUN, APIKeyPermission.SHARE_RUN]

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        # The tool reads the run. Sharing it also takes the role the web app
        # shares with where the run lives, which the sharing service checks;
        # stopping a share is open to the run's owner whatever their role.
        return "view"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {
                    "type": "string",
                    "description": "The run's ID: the execution_id run_agent or tool:view_agent_output returned.",
                    "title": "Run",
                    "entity": None,
                },
            },
            "required": ["run_id"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        run_id: str = "",
        **kwargs,
    ) -> ToolResponseBase:
        assert user_id is not None  # guaranteed by requires_auth
        run_id = (run_id or "").strip()
        if not run_id:
            return ErrorResponse(
                message="run_id is required.",
                error="missing_run_id",
                session_id=session.session_id,
            )
        try:
            if not await _in_reach(user_id, run_id, session):
                return _not_found(run_id, session)
            return await self._change(user_id, run_id, session.session_id)
        except NotFoundError:
            return _not_found(run_id, session)
        except NotAuthorizedError as e:
            return ErrorResponse(
                message=f"Not authorized: {e}",
                error="not_authorized",
                session_id=session.session_id,
            )

    async def _change(
        self, user_id: str, run_id: str, session_id: str | None
    ) -> RunShareResponse:
        raise NotImplementedError


class ShareRunTool(_RunShareTool):
    """Share a run on a public page and return its link."""

    @property
    def name(self) -> str:
        return "share_run"

    @property
    def description(self) -> str:
        return (
            "Share a run on a public page and return its link. Anyone with the "
            f"link sees {_SHARED_PAGE}: share only when the user asks. Sharing "
            "again replaces the link. Undo with tool:unshare_run."
        )

    async def _change(
        self, user_id: str, run_id: str, session_id: str | None
    ) -> RunShareResponse:
        token = await run_sharing_db().share_execution(user_id, run_id)
        link = share_url(token)
        return RunShareResponse(
            message=(
                f"Run {run_id} is shared. Anyone with this link sees "
                f"{_SHARED_PAGE}: {link}"
            ),
            run_id=run_id,
            shared=True,
            share_url=link,
            session_id=session_id,
        )


class UnshareRunTool(_RunShareTool):
    """Stop sharing a run: its public link and file downloads stop working."""

    @property
    def name(self) -> str:
        return "unshare_run"

    @property
    def description(self) -> str:
        return "Stop sharing a run: its public link stops working."

    async def _change(
        self, user_id: str, run_id: str, session_id: str | None
    ) -> RunShareResponse:
        await run_sharing_db().unshare_execution(user_id, run_id)
        return RunShareResponse(
            message=f"Run {run_id} is not shared. Its public link no longer works.",
            run_id=run_id,
            shared=False,
            session_id=session_id,
        )


async def _in_reach(user_id: str, run_id: str, session: ChatSession) -> bool:
    """Whether the chat may act on the run, by view_agent_output's rule
    (`run_in_chat_scope`).

    The sharing service checks that the account owns the run, and for a share
    the person's role where the run lives, but not which chat asks. So an
    expert's chat reaches only runs that expert started, an External API call
    only runs in its organization, and every chat only runs in exactly its own
    org and team.
    """
    run = await execution_db().get_graph_execution_meta(
        user_id=user_id,
        execution_id=run_id,
        organization_id=session.organization_id,
        team_id_restriction=session.team_id,
    )
    return run is not None and run_in_chat_scope(run, session)


def _not_found(run_id: str, session: ChatSession) -> ErrorResponse:
    # Worded as the MCP server words a run in another organization, so no
    # refusal says whether the run exists.
    return ErrorResponse(
        message=f"Execution '{run_id}' not found",
        error="execution_not_found",
        session_id=session.session_id,
    )
