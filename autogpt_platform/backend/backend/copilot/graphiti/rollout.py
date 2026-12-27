"""Presentation and runtime gates for shared memory during the org rollout."""

from copy import deepcopy
from typing import Any

from backend.api.features.orgs.rollout import org_collaboration_enabled

# Worded to stay true for an account with organizations on, which
# `SHARED_MEMORY` below refuses too.
SHARED_MEMORY_DISABLED = "Shared memory isn't available for this account."

# Shared memory is left out of the organizations rollout: it stays off
# whatever the organization flag or a grant says, and its routes
# (`api/features/orgs/memory_routes.py`) aren't mounted. Its code stays, so
# the tests that cover it turn it on here.
SHARED_MEMORY = False


async def shared_memory_enabled(user_id: str | None) -> bool:
    if not SHARED_MEMORY or not user_id:
        return False
    return await org_collaboration_enabled(user_id)


def memory_tool_parameters(
    tool_name: str, parameters: dict[str, Any], *, shared_memory: bool
) -> dict[str, Any]:
    """Hide shared-tier arguments without changing the shared tool instances."""
    if shared_memory or tool_name not in {
        "memory_store",
        "memory_search",
        "memory_forget_search",
        "memory_forget_confirm",
    }:
        return parameters
    parameters = deepcopy(parameters)
    properties = parameters.get("properties", {})
    properties.pop("tier", None)
    properties.pop("team_id", None)
    return parameters
