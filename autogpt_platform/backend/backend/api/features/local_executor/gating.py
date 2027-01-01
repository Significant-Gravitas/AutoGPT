"""Per-user gates for the Local PC executor, its computer use and recording.

Each is a PostHog flag, default off, so one switch per feature decides who
gets it in every deployment: a deployment without PostHog has them off unless
it forces one on (``FORCE_FLAG_<NAME>=true``).
"""

from backend.util.feature_flag import Flag, evaluate_feature_flag, is_feature_enabled


async def is_local_executor_enabled(user_id: str) -> bool:
    """Whether this user may link a computer and use Local PC routes."""
    return await is_feature_enabled(Flag.LOCAL_PC_EXECUTOR, user_id, default=False)


async def is_local_projects_enabled(user_id: str) -> bool:
    """Whether this user may keep projects and start chats from them."""
    return await is_local_executor_enabled(user_id) and await is_feature_enabled(
        Flag.LOCAL_PC_PROJECTS, user_id, default=False
    )


async def local_executor_turned_off(user_id: str) -> bool:
    """Whether the rollout flag has turned the Local PC executor off for this
    user, for a connection opened while it was on. A flag read that fails
    returns its default, which says nothing, so it keeps the connection rather
    than drop every connected machine at once."""
    enabled, authoritative = await evaluate_feature_flag(
        Flag.LOCAL_PC_EXECUTOR, user_id, default=False
    )
    return authoritative and not enabled


async def local_executor_flag(user_id: str) -> bool | None:
    """Whether the rollout flag has the Local PC executor on for this user,
    or None when the flag could not be read: a failed read returns its
    default, which says nothing either way. For a renewal on a connection
    already open, which only a confirmed off may end; the handshake reads
    the flag with ``is_local_executor_enabled``, which takes no answer as
    off."""
    enabled, authoritative = await evaluate_feature_flag(
        Flag.LOCAL_PC_EXECUTOR, user_id, default=False
    )
    return enabled if enabled or authoritative else None


async def is_computer_use_enabled(user_id: str) -> bool:
    """Whether this user may let Otto drive their Local PC's apps. The shim
    must still offer computer use, and the user consent for the machine."""
    return await is_local_executor_enabled(user_id) and await is_feature_enabled(
        Flag.LOCAL_PC_COMPUTER_USE, user_id, default=False
    )


async def is_workflow_recording_enabled(user_id: str) -> bool:
    """Return whether workflow recording is enabled for this Local PC user."""
    return await is_local_executor_enabled(user_id) and await is_feature_enabled(
        Flag.WORKFLOW_RECORDING, user_id, default=False
    )
