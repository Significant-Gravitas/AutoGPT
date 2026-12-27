"""What changes when an outside app starts a chat or sends a message.

An outside app is the AI client the person connected to AutoGPT's MCP server
or API (``ChatCaller.client``). Its chats are ordinary chats, its messages
count as the person's own, and they run under the chat's own approval mode.
What differs from a chat the person starts in AutoGPT:

- it is started in the workspace the app's credential acts in, with that
  workspace's experts, the person's own (:func:`refuse_an_expert_elsewhere`)
  or its team's (:func:`refuse_a_team_expert_elsewhere`), and a plain one
  only while the person may still work there (:func:`hold_a_new_chat`);
- it starts in no looser approval mode than it would without the app's ask
  (:func:`hold_a_new_chat`).

What differs from a message the person sends in AutoGPT:

- it carries only what an app may set: the text, its attachments and its
  retry key (:func:`narrowed`);
- it goes only to a chat an app may write to, one the person has to
  themselves (:func:`refuse_unsendable`);
- a Local PC chat takes it only while its computer is connected
  (``admission.refuse_disconnected_computer``);
- it approves no card: only the person's own click does
  (``backend.copilot.gate.card_approval``);
- it is stored with the app's name on it (:func:`stamp`).
"""

from typing import Any

from backend.api.features.experts import team_experts
from backend.api.features.experts.models import Expert
from backend.copilot.autopilot_mode import DEFAULT_MODE, strictest_mode
from backend.copilot.chat_client import ChatClient
from backend.copilot.chats.models import ChatCaller, OutgoingMessage
from backend.copilot.chats.refusals import (
    OUTSIDE_MESSAGES,
    ChatRefusal,
    expert_not_found,
)
from backend.copilot.chats.sessions import in_scope
from backend.copilot.model import AutopilotMode, ChatSessionInfo
from backend.integrations.credential_scope import TeamExpertActor


async def refuse_an_expert_elsewhere(caller: ChatCaller, expert: Expert) -> None:
    """An expert's chat is made, and runs, in its expert's organization and
    team, on their plan, memory, files and logins. So an app starts one only
    with an expert of the workspace its credential acts in, checked as a chat
    of that workspace is (``sessions.in_scope``). Any other expert is
    answered as one that doesn't exist."""
    if not await in_scope(
        caller.user_id, caller, expert.organization_id, expert.team_id, "execute"
    ):
        raise expert_not_found()


async def refuse_a_team_expert_elsewhere(caller: ChatCaller, expert_id: str) -> None:
    """The same for a team's expert, asked before whether the person may see
    it: one of another workspace is answered as one that doesn't exist. Who
    may chat with one of the app's workspace is the team's to say
    (``team_expert.require_team_expert``)."""
    workspace = await team_experts.team_expert_workspace(expert_id)
    if workspace is None or not _of_the_workspace(caller, *workspace):
        raise expert_not_found()


async def hold_a_new_chat(
    caller: ChatCaller,
    expert: Expert | None,
    team_expert: TeamExpertActor | None,
    autopilot_mode: AutopilotMode | None,
) -> None:
    """A plain chat is made in the workspace the app's credential acts in,
    which the person must still be able to work in, as every message to it
    is checked; and a requested mode is no looser than the one the chat
    would start on. A team's expert's managers set its mode
    (``team_expert.refuse_looser_mode``)."""
    if (
        expert is None
        and team_expert is None
        and not await in_scope(
            caller.user_id, caller, caller.organization_id, caller.team_id, "execute"
        )
    ):
        raise ChatRefusal(
            "organization_not_available", 403, "You can't work here anymore."
        )
    if autopilot_mode is not None and team_expert is None:
        _refuse_a_looser_mode(autopilot_mode, expert)


def _of_the_workspace(caller: ChatCaller, organization_id: str, team_id: str) -> bool:
    """Whether a team is in the workspace the caller acts in: its team, or
    any team of its organization from the organization's home."""
    return organization_id == caller.organization_id and caller.team_id in (
        None,
        team_id,
    )


def _refuse_a_looser_mode(requested: AutopilotMode, expert: Expert | None) -> None:
    """An app may start a chat in the mode it would start on anyway, the
    expert's own default or the platform's, or in a stricter one; never in a
    looser one. Only the person changes a mode, in AutoGPT."""
    default = (expert.autopilot_mode if expert is not None else None) or DEFAULT_MODE
    if strictest_mode(requested, default) != requested:
        raise ChatRefusal(
            "mode_looser_than_default",
            403,
            f"The chat would start in {default}; an outside app can't start it "
            f"in the looser {requested}.",
        )


def narrowed(request: OutgoingMessage) -> OutgoingMessage:
    """An outside app's message, made of what an app may set: the text, its
    files and folders, and its retry key. The approval mode, model, voice
    and page are the person's to pick in AutoGPT, the day-one kickoff is
    AutoGPT's own, and every message an app sends is the person's; a field
    added to a message later is left at its default until it is named
    here."""
    return OutgoingMessage(
        message=request.message,
        file_ids=request.file_ids,
        folder_ids=request.folder_ids,
        message_id=request.message_id,
    )


def refuse_unsendable(session: ChatSessionInfo) -> None:
    """An app writes only to an ordinary chat the person has to themselves:
    not one with other people in it, whoever made it, as they read and write
    it in AutoGPT; not a subtask's, which the chat that started it reads; and
    not the sign-up interview or another special kind, which have their own
    surfaces in AutoGPT. A chat bound to a workflow in the builder, or linked
    to Discord or Slack, is an ordinary chat."""
    metadata = session.metadata
    if (
        session.is_multiplayer
        or metadata.kind != "normal"
        or metadata.delegated_by_session_id is not None
    ):
        raise ChatRefusal("not_sendable", 409, OUTSIDE_MESSAGES["not_sendable"])


def stamp(client: ChatClient) -> dict[str, Any]:
    """The metadata an outside app's message is stored with, naming the app:
    its kind and name. Which app and credential made the chat is on the
    chat's own metadata. Not ``from_session_id``: that marks a message as
    not the person's."""
    return {"client": client.model_dump(mode="json", include={"kind", "name"})}
