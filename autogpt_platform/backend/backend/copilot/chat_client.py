"""The outside app a chat or a message came from.

An outside app is an AI client, such as Claude or ChatGPT, that reaches the
person's chats through AutoGPT's MCP server or API with a credential the
person gave it. Its chats are ordinary chats marked with it, and its
messages count as the person's own. A leaf module, so the session model can
store it without importing the chat service.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatClient(BaseModel):
    """An outside app, as the credential it connected with names it. Frozen:
    which chats it may adopt follows from it."""

    model_config = ConfigDict(frozen=True)

    # How it connected, as ``APIAuthorizationInfo.type`` says.
    kind: Literal["oauth", "api_key"]
    # The app: its OAuth client's id, or the API key's.
    id: str = Field(min_length=1, max_length=256)
    # What the person sees it called, such as "Claude".
    name: str = Field(min_length=1, max_length=256)
    # The connection: the API key's id, or the OAuth app's, for the one
    # person it acts for. A chat this connection started is adopted only by
    # this connection.
    credential_id: str = Field(min_length=1, max_length=256)
