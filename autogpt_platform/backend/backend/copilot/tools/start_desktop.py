"""Turn the screen on in the session's computer (E2B) and stream it.

There is one box per owner: the session, or in an expert session the
expert itself, and it is the same sandbox ``bash_exec`` runs in.  It runs
our desktop image with nothing graphical started, so a screen costs nothing
until this tool starts X, XFCE and the VNC stream *in that box*
(``backend.copilot.computer.open_desktop``).  The expert page's Computer tab
and the copilot side panel open the very same screen.

Everything is shared because it is one machine: files, processes, installed
tools, and the durable volumes (``/home/user/workspace`` is the owner's
persistent home; for an expert ``/home/user/shared`` is the owning user's
workspace).  The model has a root shell in that same VM, so the desktop is
shared with it, never private from it: any account a person signs into on
it is readable by the model.  The box pauses at turn end like always and
the screen comes back exactly as it was on the next resume.
"""

import logging
from typing import Any

from backend.blocks.desktop._api import DISPLAY, SHARED_PATH, WORKSPACE_PATH
from backend.copilot.context import get_current_permissions
from backend.copilot.model import ChatSession
from backend.copilot.permissions import allowed_providers
from backend.copilot.sdk.env import config as chat_config
from backend.util.sandbox_limits import SandboxLimitError

from .base import BaseTool
from .e2b_sandbox import SandboxOwner
from .models import DesktopStreamToolResponse, ErrorResponse, ToolResponseBase

logger = logging.getLogger(__name__)


class StartDesktopTool(BaseTool):
    """Turn on the screen of the session's computer and return its live stream."""

    @property
    def name(self) -> str:
        return "start_desktop"

    @property
    def description(self) -> str:
        return (
            "Turn on the screen of your computer and return a live stream the "
            "user can watch and control. It is the same machine bash_exec runs "
            "in, so files, ~/workspace and running processes are shared (in an "
            "expert session it is the expert's own persistent computer; "
            "~/shared is the user's folder). The machine suspends between "
            "turns and the screen comes back as you left it. Use when a task "
            "needs a browser or GUI app."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    @property
    def requires_auth(self) -> bool:
        # A desktop is a billed box; only a signed-in user may start one.
        return True

    @property
    def is_available(self) -> bool:
        # Without E2B the tool can only fail; do not offer it to the model.
        return bool(chat_config.active_e2b_api_key)

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        **kwargs: Any,
    ) -> ToolResponseBase:
        session_id = session.session_id if session else None
        if not session_id:
            return ErrorResponse(
                message="No active session to turn a screen on for.",
                error="session_unavailable",
            )
        # Local PC turns never register this tool; this guards every other
        # way in, since a cloud box is not the machine this chat runs on.
        if session.metadata.execution_target.kind == "local":
            return ErrorResponse(
                message=(
                    "This chat runs on the user's Local PC, so there is no "
                    "cloud desktop to turn on."
                ),
                error="local_pc_session",
                session_id=session_id,
            )
        api_key = chat_config.active_e2b_api_key
        if not api_key:
            return ErrorResponse(
                message="E2B is not configured, so a desktop cannot be started.",
                error="e2b_unconfigured",
                session_id=session_id,
            )

        # ``execute()`` already refuses an unauthenticated caller (the tool
        # requires auth); this guards a direct ``_execute`` call.
        if not user_id:
            return ErrorResponse(
                message="A desktop needs a signed-in user to hand its link to.",
                error="user_required",
                session_id=session_id,
            )

        expert_id = session.box_expert_id if session else None
        # Imported here: ``computer`` imports the sandbox module, whose package
        # imports this tool, so a module-level import is a cycle.
        from backend.copilot.computer import mounts_for, open_desktop

        owner = (
            SandboxOwner.for_chat(session)
            if session
            else SandboxOwner.for_session(session_id)
        )
        try:
            stream, first_time, shared = await open_desktop(
                owner,
                mounts_for(
                    user_id,
                    expert_id,
                    team_expert=session is not None and session.metadata.team_expert,
                ),
                api_key,
                user_id=user_id,
                session_id=session_id,
                # The turn's own ceiling: a box this creates must not get
                # every provider (KEEP is for the UI, which has no turn).
                providers=allowed_providers(get_current_permissions()),
            )
        except SandboxLimitError as refusal:
            return ErrorResponse(
                message=str(refusal), error=refusal.code, session_id=session_id
            )
        except Exception as exc:
            logger.error("[E2B] start_desktop failed: %s", exc, exc_info=True)
            # The cause is in the server log; the model gets a stable message.
            return ErrorResponse(
                message="Failed to start the desktop. Try again in a moment.",
                error="desktop_start_failed",
                session_id=session_id,
            )

        return DesktopStreamToolResponse(
            message=_build_message(first_time, shared, expert=owner.is_expert),
            desktop_stream=stream.model_dump(),
            session_id=session_id,
        )


def _build_message(first_time: bool, shared: bool, *, expert: bool = False) -> str:
    state = "Screen is on" if first_time else "Screen was already on; stream refreshed"
    if shared and expert:
        files = (
            f"This is your own persistent computer. {WORKSPACE_PATH} is your "
            "durable home — customise it freely; installed tools survive "
            f"between sessions — and {SHARED_PATH} is the user's shared "
            "workspace, so put anything the user should see there. The desktop "
            "is shared with the user, not private from either of you."
        )
    elif shared:
        files = (
            f"Your persistent {WORKSPACE_PATH} is on it, so put anything the "
            "user should see (or that should persist) there."
        )
    else:
        files = (
            "No per-user volume is attached (no user context), so nothing on "
            "this machine persists beyond the sandbox."
        )
    return (
        f"{state}. This is the same machine bash_exec runs in, so files, "
        "processes and installed tools are shared. The user can watch and "
        "control it via the live stream, which shows only what runs here on "
        f"DISPLAY={DISPLAY}: start GUI apps or a browser with bash_exec in the "
        "background; browser_* tools run elsewhere and never appear on it. "
        "The machine suspends between turns and the screen comes back as you "
        "left it, but the user's live view stops when your turn ends: if they "
        "must use the screen themselves (to sign in, say), tell them to press "
        f"Reconnect on the desktop card after your reply. {files}"
    )
