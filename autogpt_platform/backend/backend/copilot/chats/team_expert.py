"""A chat with an expert a team owns: who may have one, and what it can't be given.

It runs on the platform's model, in the cloud and on the team's connections: a
sign-in, a computer or an account of the person's own is theirs, not the team's.
"""

from backend.api.features.experts import team_expert_chats, team_experts
from backend.copilot.autopilot_mode import AutopilotMode, is_looser_than_the_teams
from backend.copilot.chats.models import ChatRoute
from backend.copilot.chats.refusals import ChatRefusal
from backend.copilot.model import ChatSessionInfo
from backend.copilot.transports import is_deployment_chat_available
from backend.integrations.credential_scope import TeamExpertActor

MODEL_IS_FIXED = "A team's expert always uses AutoGPT's own models."
MODE_IS_THE_LOOSEST = (
    "This expert's team decides how much it may do without asking. You can choose "
    "a stricter approval mode for your chat, not a looser one."
)
CONNECTIONS_ONLY = (
    "A team's expert uses only the connections its team gave it, so none of yours "
    "can be picked here."
)


async def require_team_expert(user_id: str, expert_id: str) -> TeamExpertActor:
    """The team's expert, when *user_id* may start a chat with it or go on with
    one; 409 saying why when they only may see it, 404 when not even that."""
    try:
        actor = await team_experts.team_expert_for_chat(user_id, expert_id)
    except team_experts.TeamExpertChatRefused as refusal:
        raise ChatRefusal("expert_not_available", 409, str(refusal)) from refusal
    if actor is None:
        raise ChatRefusal("expert_not_found", 404, "Expert not found")
    return actor


def team_expert_route(
    route: ChatRoute | None, *, local: bool = False, kickoff: bool = False
) -> ChatRoute:
    """The connection the chat runs on: the platform's, never the person's
    default. 409 for any other they picked, for a computer of their own
    (*local*), and for a private expert's first chat (*kickoff*)."""
    refusal = None
    if route is not None and route != ChatRoute():
        refusal = MODEL_IS_FIXED
    elif local:
        refusal = "A team's expert can't work on your own computer."
    elif kickoff:
        refusal = "This expert has no setup chat. Start a normal chat with it instead."
    if refusal is not None:
        raise ChatRefusal("invalid_request", 409, refusal)
    if not is_deployment_chat_available():
        raise ChatRefusal(
            "connection_not_available", 503, "chat_transport_not_configured"
        )
    return ChatRoute()


async def refuse_looser_mode(user_id: str, expert_id: str, mode: AutopilotMode) -> None:
    """A team's expert acts through the team's accounts, so whoever manages its
    experts says how much it may do without asking: 409 for a looser *mode*."""
    if await _managers_refuse(user_id, expert_id, mode):
        raise ChatRefusal("mode_looser_than_default", 409, MODE_IS_THE_LOOSEST)


async def takes_mode(
    session: ChatSessionInfo, user_id: str, mode: AutopilotMode
) -> bool:
    """Whether the chat, if it is with a team's expert, changes to *mode*. An open
    page still names the mode the managers have since tightened: its message goes
    through on theirs. 409 for any other looser one."""
    if not session.metadata.team_expert:
        return True
    if session.expert_id is None:
        raise ChatRefusal("expert_not_found", 404, "Expert not found")
    if not await _managers_refuse(user_id, session.expert_id, mode):
        return True
    if mode == session.metadata.autopilot_mode_before:
        return False
    raise ChatRefusal("mode_looser_than_default", 409, MODE_IS_THE_LOOSEST)


async def _managers_refuse(user_id: str, expert_id: str, mode: AutopilotMode) -> bool:
    teams = await team_expert_chats.team_expert_autopilot_mode(user_id, expert_id)
    return is_looser_than_the_teams(teams, mode)
