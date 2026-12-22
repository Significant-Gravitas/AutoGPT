"""The access checks a turn and its tools make, granted.

The executor checks its user's access to the session's workspace as a turn
starts, while it streams and while each tool call runs, through the database
manager (``credit_db``). The suite runs without one and its users may run in
their own workspace, so every ``credit_db`` it stands in grants them.
"""

from unittest.mock import AsyncMock


def granted_access() -> dict[str, AsyncMock]:
    return {"has_live_resource_access": AsyncMock(return_value=True)}
