"""External API routes for chat tools - stateless HTTP endpoints.

Note: These endpoints use ephemeral sessions that are not persisted to Redis.
As a result, session-based rate limiting (max_agent_runs, max_agent_schedules)
is not enforced for external API calls. Each request creates a fresh session
with zeroed counters. Both routes use rate_limit.EXECUTION_LIMIT to share the
per-user execution budget with the other v1 write operations.
"""

import json
import logging
from typing import Any

from fastapi import APIRouter, Security
from prisma.enums import APIKeyPermission
from pydantic import BaseModel, Field

from backend.api.external.middleware import (
    require_permission,
    require_permission_in_organization,
)
from backend.api.external.rate_limit import EXECUTION_LIMIT
from backend.copilot.model import ChatSession
from backend.copilot.tools import find_agent_tool, run_agent_tool
from backend.copilot.tools.models import ToolResponseBase
from backend.data.auth.base import APIAuthorizationInfo
from backend.util.timezone_utils import MAX_TIMEZONE_LENGTH

logger = logging.getLogger(__name__)

tools_router = APIRouter(prefix="/tools", tags=["tools"])

# Note: We use Security() as a function parameter dependency (auth: APIAuthorizationInfo = Security(...))
# rather than in the decorator's dependencies= list. This avoids duplicate permission checks
# while still enforcing auth AND giving us access to auth for extracting user_id.


# Request models
class FindAgentRequest(BaseModel):
    query: str = Field(..., description="Search query for finding agents")


class RunAgentRequest(BaseModel):
    """Request to run or schedule an agent.

    The tool automatically handles the setup flow:
    - First call returns available inputs so user can decide what values to use
    - Returns missing credentials if user needs to configure them
    - Executes when inputs are provided OR use_defaults=true
    - Schedules execution if schedule_name and cron are provided
    """

    username_agent_slug: str = Field(
        ...,
        description="The marketplace agent slug (e.g., 'username/agent-name')",
    )
    inputs: dict[str, Any] = Field(
        default_factory=dict,
        description="Dictionary of input values for the agent",
    )
    use_defaults: bool = Field(
        default=False,
        description="Set to true to run with default values (user must confirm)",
    )
    schedule_name: str | None = Field(
        None,
        description="Name for scheduled execution (triggers scheduling mode)",
    )
    cron: str | None = Field(
        None,
        description="Cron expression (5 fields: minute hour day month weekday)",
    )
    timezone: str = Field(
        default="UTC",
        max_length=MAX_TIMEZONE_LENGTH,
        description="IANA timezone (e.g., 'America/New_York', 'UTC')",
    )


def _create_ephemeral_session(
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> ChatSession:
    """Create an ephemeral session for stateless API requests.

    An automation session: nobody is watching to answer an approval card, so
    the key's permissions are the authorization, as over MCP.
    """
    return ChatSession.new(
        user_id,
        dry_run=False,
        origin="automation",
        organization_id=organization_id,
        team_id=team_id,
    )


@tools_router.post(
    path="/find-agent",
    dependencies=[EXECUTION_LIMIT],
)
async def find_agent(
    request: FindAgentRequest,
    auth: APIAuthorizationInfo = require_permission(APIKeyPermission.USE_TOOLS),
) -> dict[str, Any]:
    """
    Search for agents in the marketplace based on capabilities and user needs.

    Args:
        request: Search query for finding agents

    Returns:
        List of matching agents or no results response
    """
    session = _create_ephemeral_session(
        auth.user_id,
        auth.organization_id,
        auth.team_id_restriction,
    )
    result = await find_agent_tool._execute(
        user_id=auth.user_id,
        session=session,
        query=request.query,
    )
    return _response_to_dict(result)


@tools_router.post(
    path="/run-agent",
    dependencies=[EXECUTION_LIMIT],
)
async def run_agent(
    request: RunAgentRequest,
    auth: APIAuthorizationInfo = Security(
        require_permission_in_organization(APIKeyPermission.USE_TOOLS)
    ),
) -> dict[str, Any]:
    """
    Run or schedule an agent from the marketplace.

    The endpoint automatically handles the setup flow:
    - Returns missing inputs if required fields are not provided
    - Returns missing credentials if user needs to configure them
    - Executes immediately if all requirements are met
    - Schedules execution if schedule_name and cron are provided

    For scheduled execution:
    - Cron format: "minute hour day month weekday"
    - Examples: "0 9 * * 1-5" (9am weekdays), "0 0 * * *" (daily at midnight)
    - Timezone: Use IANA timezone names like "America/New_York"

    Args:
        request: Agent slug, inputs, and optional schedule config

    Returns:
        - setup_requirements: If inputs or credentials are missing
        - execution_started: If agent was run successfully
        - schedule_created: If agent was scheduled, or already was
        - error: If something went wrong
    """
    session = _create_ephemeral_session(
        auth.user_id,
        auth.organization_id,
        auth.team_id_restriction,
    )
    result = await run_agent_tool.execute(
        user_id=auth.user_id,
        session=session,
        tool_call_id=f"external:{session.session_id}",
        username_agent_slug=request.username_agent_slug,
        inputs=request.inputs,
        use_defaults=request.use_defaults,
        schedule_name=request.schedule_name or "",
        cron=request.cron or "",
        timezone=request.timezone,
    )
    if isinstance(result.output, dict):
        return result.output
    parsed = json.loads(result.output)
    if not isinstance(parsed, dict):
        raise ValueError("Tool response must be a JSON object")
    return parsed


def _response_to_dict(result: ToolResponseBase) -> dict[str, Any]:
    """Convert a tool response to a dictionary for JSON serialization."""
    return result.model_dump()
