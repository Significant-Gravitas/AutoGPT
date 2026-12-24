"""CreateAgentTool - Creates agents from pre-built JSON."""

import logging
import uuid
from typing import Any

from prisma.enums import APIKeyPermission

from backend.copilot.model import ChatSession
from backend.copilot.tracking import track_library_check_outcome
from backend.data.tenancy import ResourceAccess

from .agent_generator.pipeline import fetch_library_agents, fix_validate_and_save
from .agent_json_input import (
    AGENT_JSON_REF_SCHEMA,
    AGENT_JSON_SCHEMA,
    reads_workspace_file,
    resolve_agent_json_or_error,
)
from .base import BaseTool
from .expert_scope import install_saved_agent
from .helpers import require_guide_read, require_library_check
from .models import ErrorResponse, ToolResponseBase

logger = logging.getLogger(__name__)


class CreateAgentTool(BaseTool):
    """Tool for creating agents from pre-built JSON."""

    @property
    def name(self) -> str:
        return "create_agent"

    @property
    def allow_external_use(self):
        return True, [
            APIKeyPermission.WRITE_GRAPH,
            APIKeyPermission.WRITE_LIBRARY,
            APIKeyPermission.READ_LIBRARY,  # for finding relevant library (sub-)agents
        ]

    def external_permissions(self, args: dict[str, Any]) -> list[APIKeyPermission]:
        # Reading the graph from a workspace file is a read of the caller's files.
        return [APIKeyPermission.READ_FILES] if reads_workspace_file(args) else []

    @property
    def description(self) -> str:
        return (
            "Create a new agent from JSON (nodes + links). Validates, "
            "auto-fixes, and saves. Requires tool:get_agent_building_guide and "
            "tool:find_library_agent(for_creation=true) first."
        )

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "create"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "agent_json": AGENT_JSON_SCHEMA,
                "agent_json_ref": AGENT_JSON_REF_SCHEMA,
                "library_agent_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Library agent IDs as building blocks.",
                    "title": "Building blocks",
                    "entity": "library_agent",
                },
                "save": {
                    "type": "boolean",
                    "description": "Save the agent (default: true). False for preview.",
                    "default": True,
                },
                "folder_id": {
                    "type": "string",
                    "description": "Folder ID to save into (default: root).",
                    "entity": "library_folder",
                },
                "is_hidden": {
                    "type": "boolean",
                    "description": (
                        "Hide from the user's library listing. "
                        "Use for trigger agents — they appear under "
                        "the parent agent's triggers (auto-derived "
                        "from AgentExecutorBlock usage in the graph)."
                    ),
                    "default": False,
                    "title": "Hidden from your library",
                },
                "library_check_ack": {
                    "type": "boolean",
                    "description": "Bypass library-similarity gate after user declined.",
                    "default": False,
                    "title": "Skips the library check",
                },
            },
            "required": [],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        agent_json: dict[str, Any] | str | None = None,
        agent_json_ref: str | None = None,
        save: bool = True,
        library_agent_ids: list[str] | None = None,
        folder_id: str | None = None,
        is_hidden: bool = False,
        library_check_ack: bool = False,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id if session else None

        guide_gate = require_guide_read(session, "create_agent")
        if guide_gate is not None:
            return guide_gate

        if not library_check_ack:
            library_gate = require_library_check(session, "create_agent")
            if library_gate is not None:
                return library_gate
        elif user_id and not (session and session.metadata.builder_graph_id):
            # Track the LLM-driven gate bypass so we can measure how often
            # users were shown matches but chose to build new anyway.
            track_library_check_outcome(
                user_id=user_id, session_id=session_id, outcome="bypassed_ack"
            )

        agent_json, resolve_error = await resolve_agent_json_or_error(
            agent_json=agent_json,
            agent_json_ref=agent_json_ref,
            user_id=user_id,
            session=session,
            session_id=session_id,
            missing_message=(
                "Please provide agent_json with the complete workflow "
                '(inline or as an "@@agptfile:<path>" string), or '
                "agent_json_ref pointing at the workspace workflow file. "
                'Use find_capability(context="graph") to discover blocks, then generate the JSON.'
            ),
        )
        if resolve_error is not None:
            return resolve_error
        assert agent_json is not None  # narrowed: resolve_error covers the None case

        if library_agent_ids is None:
            library_agent_ids = []

        nodes = agent_json.get("nodes", [])
        if not nodes:
            return ErrorResponse(
                message=(
                    "The agent JSON has no nodes. "
                    "A workflow needs at least one block."
                ),
                error="empty_agent",
                session_id=session_id,
            )

        # Ensure top-level fields
        if "id" not in agent_json:
            agent_json["id"] = str(uuid.uuid4())
        if "version" not in agent_json:
            agent_json["version"] = 1
        if "is_active" not in agent_json:
            agent_json["is_active"] = True

        # Fetch library agents for AgentExecutorBlock validation
        library_agents = await fetch_library_agents(
            user_id,
            library_agent_ids,
            session.organization_id,
            session.team_id,
        )

        saved = await fix_validate_and_save(
            agent_json,
            user_id=user_id,
            session_id=session_id,
            save=save,
            is_update=False,
            default_name="Generated Workflow",
            organization_id=session.organization_id,
            team_id=session.team_id,
            library_agents=library_agents,
            folder_id=folder_id,
            is_hidden=is_hidden,
            external_caller=session.external_caller,
        )
        if user_id:
            return await install_saved_agent(user_id, session, saved)
        return saved
