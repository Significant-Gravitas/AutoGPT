"""ValidateAgentGraphTool - Validates agent JSON structure."""

import logging
from typing import Any

from prisma.enums import APIKeyPermission

from backend.copilot.model import ChatSession

from .agent_generator.validation import AgentValidator, get_blocks_as_dicts
from .agent_json_input import (
    AGENT_JSON_REF_SCHEMA,
    AGENT_JSON_SCHEMA,
    reads_workspace_file,
    resolve_agent_json_or_error,
)
from .base import BaseTool
from .external_scope import error_detail
from .helpers import require_guide_read
from .models import ErrorResponse, ToolResponseBase, ValidationResultResponse

logger = logging.getLogger(__name__)


class ValidateAgentGraphTool(BaseTool):
    """Tool for validating agent JSON graphs."""

    @property
    def name(self) -> str:
        return "validate_agent_graph"

    @property
    def allow_external_use(self):
        return True, []

    def external_permissions(self, args: dict[str, Any]) -> list[APIKeyPermission]:
        # Reading the graph from a workspace file is a read of the caller's files.
        return [APIKeyPermission.READ_FILES] if reads_workspace_file(args) else []

    @property
    def description(self) -> str:
        return (
            "Validate agent JSON for correctness: block_ids, links, required fields, "
            "type compatibility, nested sink notation, prompt brace escaping, "
            "and AgentExecutorBlock configs. On failure, use tool:fix_agent_graph to auto-fix. "
            "Requires tool:get_agent_building_guide first (refuses otherwise)."
        )

    @property
    def external_description(self) -> str:
        # fix_agent_graph isn't on the MCP server; the tools that save a
        # workflow apply the same fixes.
        return (
            "Validate agent JSON for correctness: block_ids, links, required fields, "
            "type compatibility, nested sink notation, prompt brace escaping, "
            "and AgentExecutorBlock configs. On failure, fix what it reports and "
            "validate again; tool:create_agent and tool:edit_agent apply the common "
            "fixes automatically when they save. "
            "Requires tool:get_agent_building_guide first (refuses otherwise)."
        )

    @property
    def requires_auth(self) -> bool:
        return False

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "agent_json": AGENT_JSON_SCHEMA,
                "agent_json_ref": AGENT_JSON_REF_SCHEMA,
            },
            "required": [],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        agent_json: dict | str | None = None,
        agent_json_ref: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        session_id = session.session_id if session else None

        guide_gate = require_guide_read(session, "validate_agent_graph")
        if guide_gate is not None:
            return guide_gate

        agent_json, resolve_error = await resolve_agent_json_or_error(
            agent_json=agent_json,
            agent_json_ref=agent_json_ref,
            user_id=user_id,
            session=session,
            session_id=session_id,
            missing_message=(
                "Please provide a valid agent JSON object via agent_json (inline "
                'or an "@@agptfile:<path>" string), or agent_json_ref pointing '
                "at the workspace workflow file."
            ),
            missing_error="Missing or invalid agent_json parameter",
        )
        if resolve_error is not None:
            return resolve_error
        assert agent_json is not None  # narrowed: resolve_error covers the None case

        nodes = agent_json.get("nodes", [])

        if not nodes:
            return ErrorResponse(
                message="The agent JSON has no nodes. A workflow needs at least one block.",
                error="empty_agent",
                session_id=session_id,
            )

        try:
            blocks = get_blocks_as_dicts()
            validator = AgentValidator()
            is_valid, error_message = validator.validate(
                agent_json, blocks, user_id=user_id
            )
        except Exception as e:
            logger.error(f"Validation error: {e}", exc_info=True)
            return ErrorResponse(
                message=f"Validation encountered an error: {error_detail(e, session)}",
                error="validation_exception",
                session_id=session_id,
            )

        if is_valid:
            return ValidationResultResponse(
                message="Workflow is valid! No issues found.",
                valid=True,
                errors=[],
                error_count=0,
                session_id=session_id,
            )

        # Parse individual errors from the validator's error list
        errors = validator.errors if hasattr(validator, "errors") else []
        if not errors and error_message:
            errors = [error_message]
            error_count = len(errors)
        else:
            error_count = validator.listed_error_count
        # Past the cap the run stopped, so the count is a floor.
        at_least = "at least " if validator.truncated else ""

        return ValidationResultResponse(
            message=(
                f"Found {at_least}{error_count} validation error(s). "
                "Fix them and re-validate."
            ),
            valid=False,
            errors=errors,
            error_count=error_count,
            session_id=session_id,
        )
