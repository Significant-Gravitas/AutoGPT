"""Tool for searching agents in the user's library."""

from typing import Any

from prisma.enums import APIKeyPermission

from backend.copilot.model import ChatSession
from backend.data.db_accessors import graph_db
from backend.data.tenancy import ResourceAccess

from .agent_generator import get_agent_as_json
from .agent_json_input import write_agent_json_to_workspace
from .agent_search import (
    lookup_library_agent_by_id,
    search_agents,
    search_library_for_creation,
)
from .base import BaseTool
from .expert_scope import (
    ExpertWorkflowScope,
    require_installed_workflow,
    session_workflow_scope,
)
from .external_scope import external_tenant
from .models import AgentInfo, AgentsFoundResponse, ErrorResponse, ToolResponseBase


class FindLibraryAgentTool(BaseTool):
    """Tool for searching agents in the user's library."""

    @property
    def name(self) -> str:
        return "find_library_agent"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.READ_LIBRARY]

    def external_permissions(self, args: dict[str, Any]) -> list[APIKeyPermission]:
        # Writing the graph out puts a file in the caller's workspace.
        if (
            isinstance(args.get("write_graph_to"), str)
            and args["write_graph_to"].strip()
        ):
            return [APIKeyPermission.WRITE_FILES]
        return []

    @property
    def description(self) -> str:
        return (
            "Search library agents by name/description, or pass agent_id "
            "(library_agent_id/graph_id) for a direct by-id lookup. "
            "for_creation=true+goal_summary runs the create_agent similarity "
            "check. Omit query to list all; include_graph=true for nodes+links."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search by name/description. Omit to list all.",
                },
                "agent_id": {
                    "type": "string",
                    "description": (
                        "Exact library_agent_id/graph_id for a direct lookup "
                        "(no fuzzy fallback). Use when you know the id."
                    ),
                },
                "include_graph": {
                    "type": "boolean",
                    "description": (
                        "When true, includes the full graph structure "
                        "(nodes + links) for each found agent. "
                        "Use when you need to inspect, debug, or edit an agent."
                    ),
                    "default": False,
                },
                "write_graph_to": {
                    "type": "string",
                    "description": (
                        "Workspace filename (no directories) to write the "
                        "agent's full graph JSON to (pretty-printed, "
                        "overwrites) instead of returning it inline. Requires "
                        "agent_id. The response includes an @@agptfile ref to "
                        "pass to tool:edit_agent — avoids pulling a large graph "
                        "through context when editing an existing agent."
                    ),
                },
                "for_creation": {
                    "type": "boolean",
                    "description": "Pre-create similarity check.",
                    "default": False,
                },
                "goal_summary": {
                    "type": "string",
                    "description": "Required when for_creation.",
                },
            },
            # goal_summary is enforced inside the for_creation branch via
            # a NoResultsResponse soft-fail, not as a JSON-schema required.
            "required": [],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "view"

    async def _execute(
        self, user_id: str | None, session: ChatSession, **kwargs
    ) -> ToolResponseBase:
        result = await self._find(user_id, session, **kwargs)
        if not isinstance(result, AgentsFoundResponse):
            return result.from_outside()
        with_graph = [agent for agent in result.agents if agent.graph is not None]
        owned = [a.graph_id for a in with_graph if a.can_access_graph and a.graph_id]
        # Holding a graph is not writing it, so a copy of any workflow is judged.
        copied = set(await graph_db().get_copied_graph_ids(owned)) if owned else set()
        # Declared as the response serialises it: a stored ``GraphModel`` has
        # fields it drops.
        return result.from_outside(
            *(
                agent.model_dump(mode="json", include={"graph"}, exclude_none=True)[
                    "graph"
                ]
                for agent in with_graph
                if not agent.can_access_graph or agent.graph_id in copied
            )
        )

    async def _find(
        self,
        user_id: str | None,
        session: ChatSession,
        query: str = "",
        agent_id: str = "",
        include_graph: bool = False,
        write_graph_to: str = "",
        for_creation: bool = False,
        goal_summary: str = "",
        **kwargs,
    ) -> ToolResponseBase:
        """Search the library, narrowed to installed workflows for an expert."""
        if user_id and (direct_id := agent_id.strip()):
            scope_error = await require_installed_workflow(
                user_id,
                session,
                graph_id=direct_id,
                library_agent_id=direct_id,
                name=direct_id,
            )
            if scope_error is not None:
                return scope_error
        # An expert's own workflows come from a second search, within its scope;
        # this one only names what it could install, which needs no graphs.
        names_only = bool(session.expert_id) and not (agent_id.strip() or for_creation)
        result = await self._search(
            user_id,
            session,
            query=query,
            agent_id=agent_id,
            include_graph=include_graph and not names_only,
            write_graph_to=write_graph_to,
            for_creation=for_creation,
            goal_summary=goal_summary,
        )
        if not user_id or not isinstance(result, AgentsFoundResponse):
            return result
        scope = await session_workflow_scope(user_id, session)
        if scope is None:
            return result
        if for_creation:
            # The pre-create similarity check exists to avoid duplicates, so it
            # must see the whole library; an expert installs a match instead
            # of building it again.
            return result.model_copy(
                update={
                    "message": (
                        f"{result.message} You are an expert: to reuse a match, "
                        "install it with tool:install_expert_workflow rather than "
                        "building a new agent."
                    )
                }
            )
        installed = await self._installed_agents(
            user_id,
            session,
            scope,
            found=result,
            query=query,
            agent_id=agent_id,
            include_graph=include_graph,
        )
        if isinstance(installed, ErrorResponse):
            return installed
        uninstalled = [
            agent
            for agent in result.agents
            if not scope.allows_agent(
                library_agent_id=agent.id, graph_id=agent.graph_id
            )
        ]
        message = (
            f"Found {len(installed)} installed workflows. Only installed "
            "workflows can be run, edited or scheduled."
        )
        if uninstalled:
            message += (
                " Also in the owner's library, not installed on you: "
                f"{_install_candidates(uninstalled)} — install one with "
                "tool:install_expert_workflow to use it."
            )
        return result.model_copy(
            update={
                "agents": installed,
                "count": len(installed),
                "title": f"Found {len(installed)} installed workflows",
                "message": message,
            }
        )

    async def _installed_agents(
        self,
        user_id: str,
        session: ChatSession,
        scope: ExpertWorkflowScope,
        *,
        found: AgentsFoundResponse,
        query: str,
        agent_id: str,
        include_graph: bool,
    ) -> list[AgentInfo] | ErrorResponse:
        """The expert's installed workflows among the matches for this search.

        A library search is limited to one page, so filtering *found* would
        miss an installed workflow ranked behind a page of uninstalled ones.
        The search is therefore repeated within the scope, so the limit
        applies to the installed set. A by-id lookup returns at most one
        agent, so *found* already holds every candidate.
        """
        candidates = found.agents
        if not agent_id.strip():
            if not (scope.library_agent_ids or scope.graph_ids):
                return []
            scoped = await self._search(
                user_id,
                session,
                query=query,
                agent_id="",
                include_graph=include_graph,
                write_graph_to="",
                for_creation=False,
                goal_summary="",
                scope=scope,
            )
            if isinstance(scoped, ErrorResponse):
                return scoped
            candidates = (
                scoped.agents if isinstance(scoped, AgentsFoundResponse) else []
            )
        # Not redundant with the query's filter: during a rolling deploy, an
        # older database manager doesn't know that filter and returns the whole
        # page. The runnable set must be exact then too.
        return [
            agent
            for agent in candidates
            if scope.allows_agent(library_agent_id=agent.id, graph_id=agent.graph_id)
        ]

    async def _search(
        self,
        user_id: str | None,
        session: ChatSession,
        *,
        query: str,
        agent_id: str,
        include_graph: bool,
        write_graph_to: str,
        for_creation: bool,
        goal_summary: str,
        scope: ExpertWorkflowScope | None = None,
    ) -> ToolResponseBase:
        """Run the library search; *scope* limits it to those workflows."""
        tenant = external_tenant(session)
        if for_creation:
            # No ``or query`` fallback: the gate only accepts non-empty
            # goal_summary, so falling back to ``query`` would loop the LLM.
            return await search_library_for_creation(
                goal_summary=goal_summary,
                session_id=session.session_id,
                user_id=user_id,
                organization_id=session.organization_id,
                team_id=session.team_id,
                tenant=tenant,
            )
        write_graph_to = write_graph_to.strip()
        if write_graph_to and not agent_id.strip():
            return ErrorResponse(
                message=(
                    "write_graph_to requires agent_id — pass the library workflow "
                    "or graph id whose graph should be written to the file."
                ),
                error="missing_agent_id",
                session_id=session.session_id,
            )
        if agent_id := agent_id.strip():
            result = await lookup_library_agent_by_id(
                agent_id=agent_id,
                session_id=session.session_id,
                user_id=user_id,
                include_graph=include_graph and not write_graph_to,
                organization_id=session.organization_id,
                team_id=session.team_id,
                tenant=tenant,
            )
            if write_graph_to and isinstance(result, AgentsFoundResponse):
                note = await _write_graph_note(
                    agent_id,
                    write_graph_to,
                    user_id,
                    session,
                )
                result.message = f"{result.message}\n\n{note.strip()}"
            return result
        return await search_agents(
            query=query.strip(),
            source="library",
            session_id=session.session_id,
            user_id=user_id,
            include_graph=include_graph,
            organization_id=session.organization_id,
            team_id=session.team_id,
            tenant=tenant,
            library_agent_ids=scope.library_agent_ids if scope else None,
            graph_ids=scope.graph_ids if scope else None,
        )


_INSTALL_CANDIDATE_LIMIT = 10


def _install_candidates(agents: list[AgentInfo]) -> str:
    """Name library agents an expert may install, with the id install takes.

    They stay out of ``agents``, which consumers read as the runnable set.
    """
    shown = agents[:_INSTALL_CANDIDATE_LIMIT]
    listed = ", ".join(f'"{a.name}" ({a.id})' for a in shown)
    if len(agents) > len(shown):
        listed += f", and {len(agents) - len(shown)} more"
    return listed


async def _write_graph_note(
    agent_id: str,
    write_to: str,
    user_id: str | None,
    session: ChatSession,
) -> str:
    """Write the agent's graph to a workspace file; return the message note.

    The note either carries the @@agptfile ref to pass to edit_agent, or
    explains why the write failed and what to do instead. Never raises —
    the agent lookup already succeeded, so a graph-write hiccup must degrade
    to a note on that result, not replace it with a generic tool error.
    """
    try:
        agent_json = await get_agent_as_json(
            agent_id,
            user_id,
            organization_id=session.organization_id,
            team_id=session.team_id,
            exact_scope=True,
        )
    except Exception:
        agent_json = None
    if agent_json is None:
        return (
            "NOTE: could not load the workflow to write it to a file; "
            "retry with include_graph=true to inspect it inline."
        )
    _ref, note = await write_agent_json_to_workspace(
        agent_json,
        write_to,
        user_id,
        session.session_id,
        label="Workflow",
        pass_to="tool:edit_agent / tool:validate_agent_graph",
        fallback_note="retry with include_graph=true to inspect the graph inline.",
    )
    return note
