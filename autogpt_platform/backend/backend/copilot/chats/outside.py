"""What changes when an outside app sends a message.

An outside app is the AI client the person connected to AutoGPT's MCP server
or API (``ChatCaller.client``). Its chats are ordinary chats, its messages
count as the person's own, and they run under the chat's own approval mode.
What differs from a message the person sends in AutoGPT:

- it carries only what an app may set: the text, its attachments and its
  retry key (:func:`narrowed`);
- it goes only to a chat an app may write to (:func:`refuse_unsendable`);
- a Local PC chat takes it only while its computer is connected
  (``admission.refuse_disconnected_computer``);
- it approves no card: only the person's own click does
  (``backend.copilot.gate.card_approval``);
- it is stored with the app's name on it (:func:`stamp`).
"""

from typing import Any

from backend.copilot.chat_client import ChatClient
from backend.copilot.chats.models import OutgoingMessage
from backend.copilot.chats.refusals import OUTSIDE_MESSAGES, ChatRefusal
from backend.copilot.model import ChatSessionInfo


def narrowed(request: OutgoingMessage) -> OutgoingMessage:
    """An outside app's message, with what is not the app's to set taken
    out: the approval mode, model, voice and page are the person's to pick
    in AutoGPT, the day-one kickoff is AutoGPT's own, and every message an
    app sends is the person's."""
    return request.model_copy(
        update={
            "is_user_message": True,
            "autopilot_mode": None,
            "model": None,
            "voice": False,
            "context": None,
            "expert_kickoff": False,
        }
    )


def refuse_unsendable(session: ChatSessionInfo) -> None:
    """An app writes only to an ordinary chat: not a subtask's, which the
    chat that started it reads, and not the sign-up interview or another
    special kind, which have their own surfaces in AutoGPT."""
    metadata = session.metadata
    if metadata.kind != "normal" or metadata.delegated_by_session_id is not None:
        raise ChatRefusal("not_sendable", 409, OUTSIDE_MESSAGES["not_sendable"])


def stamp(client: ChatClient) -> dict[str, Any]:
    """The metadata an outside app's message is stored with, naming the app.
    Not ``from_session_id``: that marks a message as not the person's."""
    return {"client": client.model_dump(mode="json")}
