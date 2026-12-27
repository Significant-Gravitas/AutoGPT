"""What the chat operations take and give back."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SkipValidation,
    StringConstraints,
    ValidationInfo,
    model_validator,
)

from backend.copilot.chat_client import ChatClient
from backend.copilot.config import CopilotLlmAuthProvider, CopilotLLMModel
from backend.copilot.model import AutopilotMode, ChatSession, ChatSessionInfo
from backend.util.text_limits import MAX_URL_LENGTH, IDText


class ChatScope(BaseModel):
    """The workspace a request acts in: a team of ``organization_id``, or the
    organization's home when ``team_id`` is None, which takes in the chats of
    its teams too."""

    organization_id: str
    team_id: str | None = None


# Passed by ChatCaller's own constructors only, so a caller can't be built,
# or copied, without saying which kind it is.
_BUILT_BY = object()


class ChatCaller(ChatScope):
    """The signed-in user an operation acts for, and where they act from.

    Built from the request's authentication, with :meth:`web` for AutoGPT's
    own apps or :meth:`app` for an outside app and the credential it
    connected with; constructed any other way it is refused. A new chat
    belongs to ``organization_id`` and ``team_id``. A message goes only to a
    chat in that workspace, and runs where its chat belongs. ``impersonated``
    marks an admin acting as the user; the turn's analytics say so.
    ``client`` is the outside app the user acts through, None in AutoGPT's
    own apps.
    """

    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1)
    organization_id: str = Field(min_length=1)
    impersonated: bool = False
    client: ChatClient | None = None

    @classmethod
    def web(
        cls,
        user_id: str,
        organization_id: str,
        team_id: str | None = None,
        *,
        impersonated: bool = False,
    ) -> Self:
        """The person signed in to AutoGPT's own app, or an admin acting as
        them (*impersonated*)."""
        return cls._built(
            "web",
            user_id=user_id,
            organization_id=organization_id,
            team_id=team_id,
            impersonated=impersonated,
        )

    @classmethod
    def app(
        cls,
        user_id: str,
        organization_id: str,
        team_id: str | None,
        client: ChatClient,
    ) -> Self:
        """The person, acting through the outside app *client*, in the
        workspace the app's credential acts in."""
        return cls._built(
            "app",
            user_id=user_id,
            organization_id=organization_id,
            team_id=team_id,
            client=client,
        )

    @classmethod
    def _built(cls, kind: Literal["web", "app"], **fields: Any) -> Self:
        return cls.model_validate(fields, context={"built_by": _BUILT_BY, "kind": kind})

    @classmethod
    def model_construct(
        cls, _fields_set: set[str] | None = None, **values: Any
    ) -> Self:
        """Refused: a caller is checked as it is built."""
        raise TypeError("Build a ChatCaller with ChatCaller.web or ChatCaller.app")

    def copy(
        self,
        *,
        include: Any = None,
        exclude: Any = None,
        update: dict[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        """Refused: pydantic's old copy skips the checks :meth:`model_copy`
        makes."""
        raise TypeError("Copy a ChatCaller with model_copy")

    def model_copy(
        self, *, update: Mapping[str, Any] | None = None, deep: bool = False
    ) -> Self:
        """A copy acts for the same person, as the same kind of caller (the
        same outside app, or AutoGPT's own), and is checked as a new caller
        is. AutoGPT's own caller may move where it acts from; an outside
        app's stays in the workspace its credential acts in. Always a new
        caller that shares nothing with this one, so *deep* changes nothing."""
        changes = dict(update or {})
        if changes.pop("user_id", self.user_id) != self.user_id:
            raise ValueError("A copy of a ChatCaller acts for the same user")
        if changes.pop("client", self.client) != self.client:
            raise ValueError("A copy of a ChatCaller is the same kind of caller")
        if self.client is not None and (
            changes.get("organization_id", self.organization_id) != self.organization_id
            or changes.get("team_id", self.team_id) != self.team_id
        ):
            raise ValueError("An outside app's caller acts in its own workspace")
        return self._built(
            "web" if self.client is None else "app",
            **{**self.model_dump(), **changes},
        )

    @model_validator(mode="after")
    def _built_as_a_kind(self, info: ValidationInfo) -> Self:
        context = info.context or {}
        if context.get("built_by") is not _BUILT_BY:
            raise ValueError("Build a ChatCaller with ChatCaller.web or ChatCaller.app")
        # Without its app an outside app's caller would be taken for
        # AutoGPT's own, which no outside rule holds.
        if (context.get("kind") == "app") != (self.client is not None):
            raise ValueError("An outside app's caller names its app, and only it")
        # Acting as a user is an admin's tool in AutoGPT's own app; an
        # outside app only ever acts for the person who connected it.
        if self.client is not None and self.impersonated:
            raise ValueError("An outside app's caller is never impersonated")
        return self


# {url: str, content: str}: the page the user attached.
MAX_CHAT_MESSAGE_LENGTH = 64_000
MAX_CONTEXT_ENTRIES = 5
ChatContext = dict[
    Annotated[str, StringConstraints(max_length=MAX_URL_LENGTH)],
    Annotated[str, StringConstraints(max_length=MAX_CHAT_MESSAGE_LENGTH)],
]


class OutgoingMessage(BaseModel):
    """A message for a chat, with what was attached and switched on with it."""

    message: str = Field(max_length=MAX_CHAT_MESSAGE_LENGTH)
    is_user_message: bool = True
    context: ChatContext | None = Field(default=None, max_length=MAX_CONTEXT_ENTRIES)
    voice: bool = Field(
        default=False,
        description="Voice mode is waiting on speech. Adds one line asking the "
        "reply to open with a spoken acknowledgement before any tool call; "
        "text turns never pay for it.",
    )
    file_ids: list[IDText] | None = Field(
        default=None, max_length=20
    )  # Workspace file IDs attached to this message
    folder_ids: list[IDText] | None = Field(
        default=None,
        max_length=5,
        description="Workspace folder IDs attached to this message. Named in "
        "the message for the model to open, never expanded into their files.",
    )
    model: CopilotLLMModel | None = Field(
        default=None,
        description="Model tier: 'standard' for the default model, 'advanced' for the highest-capability model. "
        "If None, the server applies per-user LD targeting then falls back to config.",
    )
    message_id: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "Optional per-click UUID generated by the frontend. The server "
            "scopes it to the authenticated user and session before using "
            "the result as ``ChatMessage.id``. Frontend / network / "
            "RMQ-redelivery retransmits of the same logical send reuse the "
            "key, and the server claims it once: a retransmit neither starts "
            "a parallel turn nor, while a turn is running, queues the "
            "message again, and gets a subscribe-only response. "
            "Distinct user clicks (even with identical text) MUST send "
            "different ids — the frontend's per-click ``crypto.randomUUID()`` "
            "guarantees that."
        ),
    )
    expert_kickoff: bool = Field(
        default=False,
        description=(
            "Marks the hidden, once-per-expert day-one kickoff. The server "
            "derives its owner-scoped message ID and persistence metadata."
        ),
    )
    autopilot_mode: AutopilotMode | None = Field(
        default=None,
        description="The chat's approval mode from this turn on; None keeps "
        "the mode it already has.",
    )


class SendOutcome(BaseModel):
    """What became of a message its chat admitted.

    - ``started``: it started turn ``turn_id``.
    - ``duplicate``: a copy of a send the chat already took. The chat's
      running turn, if it has one, is that send's.
    - ``follow_up``: it went to the running turn, which reads it at its next
      step, or to the turn after it.
    - ``queued``: its turn waits for one of the user's running turns to end.
    - ``kickoff_sent``: an expert's day-one kickoff the chat already has.
    """

    delivery: Literal["started", "duplicate", "follow_up", "queued", "kickoff_sent"]
    # The chat as the send read it, for the caller to act on, as the web
    # route does to check its reader for as long as it streams the turn. The
    # send's own read of it, so not parsed again.
    chat: SkipValidation[ChatSessionInfo]
    turn_id: str | None = None


class ChatRoute(BaseModel):
    """The connection a chat's turns run on and bill to."""

    auth_provider: CopilotLlmAuthProvider = "platform"
    credential_id: str | None = None


def _as_uuid(value: str) -> str:
    """*value*, which must be a UUID, written as UUIDs are."""
    return str(UUID(value))


class NewChat(BaseModel):
    """A chat to start in the cloud, on the connection
    :func:`~backend.copilot.chats.start.prepare_new_chat` resolved for it."""

    expert_id: str | None = None
    # Names the chat up front, so a retried start adopts the chat its first
    # attempt made. A UUID only, written as UUIDs are: the id keys the chat's
    # row, its Redis keys and its working folder.
    chat_id: Annotated[str, AfterValidator(_as_uuid)] | None = None
    dry_run: bool = False
    # Unset, the chat starts on the expert's default mode, or the platform's.
    # An outside app may only ask for that mode or a stricter one.
    autopilot_mode: AutopilotMode | None = None


class StartedChat(BaseModel):
    """A chat :func:`~backend.copilot.chats.start.start_chat` made, and what
    became of its first message."""

    chat: ChatSession
    outcome: SendOutcome
