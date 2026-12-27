"""Why a chat operation refuses a request, as one closed set of codes.

A refusal is the ``HTTPException`` the web chat has always answered with,
with the same status, detail and headers, and it also carries a code. An
outside caller, an AI app that reaches the person's chats through AutoGPT's
MCP server or API, is told the code and the words ``OUTSIDE_MESSAGES`` has for
it, never the web's ``detail``.

Four refusals are answered by a handler of the app's own, which adds a hint
and names the request: a missing chat (``NotFoundError``), a plan
(``UserPaywalledError``), an organization the person may no longer act in
(``OrgAccessRefusedError``) and a new chat Redis could not take
(``NewChatUnavailableError``). Each is that type first, so the same handler
answers it, and a ``ChatRefusal`` after it. So an outside edge catches
``ChatRefusal`` around the operation: a handler registered for
``ChatRefusal`` alone would lose to one registered for those types.
"""

import logging
from collections.abc import Mapping
from typing import Any, Literal, get_args

import redis.exceptions
from fastapi import HTTPException
from redis.exceptions import RedisClusterException

from backend.util.exceptions import (
    NEW_CHAT_UNAVAILABLE_MESSAGE,
    NewChatUnavailableError,
    NotFoundError,
    OrgAccessRefusedError,
    OrganizationBusyError,
    RequestSlotUnavailableError,
    SchedulerUnavailableError,
    ScopeLocksBusyError,
    UserPaywalledError,
)

logger = logging.getLogger(__name__)

# Named for what the caller can do about it.
RefusalCode = Literal[
    "attachment_not_allowed",
    "chat_busy",
    "chat_id_in_use",
    "chat_not_found",
    "computer_not_connected",
    "connection_choice_needed",
    "connection_not_available",
    "empty_message",
    "expert_not_available",
    "expert_not_found",
    "invalid_request",
    "mode_looser_than_default",
    "model_not_available",
    "not_sendable",
    "organization_not_available",
    "plan_required",
    "request_failed",
    "send_again",
    "slow_down",
    "still_sending",
    "temporarily_unavailable",
    "too_many_queued",
    "too_many_running",
    "usage_limit_reached",
]
REFUSAL_CODES: frozenset[str] = frozenset(get_args(RefusalCode))

# What an outside caller reads. Never "agent", "graph", "session", "review" or
# a route: see "User-facing copy" in the repository's AGENTS.md.
OUTSIDE_MESSAGES: dict[RefusalCode, str] = {
    "attachment_not_allowed": (
        "One of the attached files or folders can't be used in this chat. "
        "Nothing was sent."
    ),
    "chat_busy": (
        "Otto is still answering someone else in this chat. Nothing was "
        "sent. Send it again once that reply finishes."
    ),
    "chat_id_in_use": "Another chat already has that id. No chat was started.",
    "chat_not_found": (
        "This chat wasn't found. It may have been deleted, or it isn't in "
        "the workspace this connection works in."
    ),
    "computer_not_connected": (
        "This chat runs on a computer that isn't connected to AutoGPT right "
        "now. Nothing was sent. Open AutoGPT on that computer, then send the "
        "message again."
    ),
    "connection_choice_needed": (
        "You have more than one chat connection and no default. Choose a "
        "default in AutoGPT's settings, then start the chat again."
    ),
    "connection_not_available": (
        "The AI connection this chat needs isn't available. Check your "
        "connections in AutoGPT's settings."
    ),
    "empty_message": "The message is empty. Nothing was sent.",
    "expert_not_available": (
        "This expert belongs to a team, and you can't chat with it right now. "
        "Chat with Otto or one of your own experts instead."
    ),
    "expert_not_found": (
        "This expert wasn't found. It may have been let go, or it isn't one "
        "of yours."
    ),
    "invalid_request": "This request can't be carried out as it was sent.",
    "mode_looser_than_default": (
        "An app can't start a chat in a looser approval mode than the one it "
        "would start in. Start it in that mode or a stricter one, or change "
        "the mode in AutoGPT."
    ),
    "model_not_available": "That model isn't available on your plan.",
    "not_sendable": (
        "This chat can't take messages from an app. A chat with other people "
        "in it, a subtask's chat and the sign-up interview are answered in "
        "AutoGPT only."
    ),
    "organization_not_available": (
        "You can't work in this organization or team anymore. Nothing was sent."
    ),
    "plan_required": (
        "The plan this chat runs on doesn't allow this right now. Nothing "
        "was sent. Check the plan in AutoGPT."
    ),
    "request_failed": (
        "AutoGPT couldn't carry out this request. If it keeps happening, "
        "contact AutoGPT support."
    ),
    "send_again": (
        "A reply started or finished while this message was on its way, so "
        "it wasn't sent. Send it again."
    ),
    "slow_down": (
        "The message was added to the chat, but too many messages were sent "
        "this minute. Wait a minute before sending the next one."
    ),
    "still_sending": (
        "This message is still being sent. Send it again with the same "
        "message id in a moment: it won't be sent twice."
    ),
    "temporarily_unavailable": (
        "AutoGPT couldn't finish this just now. Try again in a moment."
    ),
    "too_many_queued": (
        "This chat already holds as many waiting messages as it can. "
        "Nothing was sent. Send it again once the reply in progress has "
        "read them."
    ),
    "too_many_running": (
        "Too many chats are running right now. Nothing was sent. Send it "
        "again when one of them finishes."
    ),
    "usage_limit_reached": (
        "The usage limit for now is reached. Nothing was sent. Send it again "
        "once the limit resets."
    ),
}


class ChatRefusal(HTTPException):
    """A chat operation's refusal: the web's HTTP answer, plus the code an
    outside caller is told. ``details`` holds what the code's words leave
    out, such as when a usage limit resets, or the chat a ``start_chat`` made
    before its first message was refused."""

    def __init__(
        self,
        code: RefusalCode,
        status_code: int,
        detail: Any = None,
        headers: Mapping[str, str] | None = None,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            status_code=status_code,
            detail=detail,
            headers=dict(headers) if headers is not None else None,
        )
        self.code: RefusalCode = code
        self.details: dict[str, Any] = dict(details or {})

    @property
    def retry_after_seconds(self) -> int | None:
        """When to ask again, as the web's ``Retry-After`` says."""
        value = (self.headers or {}).get("Retry-After", "")
        return int(value) if value.isdigit() else None

    @property
    def outside_message(self) -> str:
        return OUTSIDE_MESSAGES[self.code]


def refused(
    code: RefusalCode,
    error: HTTPException,
    *,
    details: Mapping[str, Any] | None = None,
) -> ChatRefusal:
    """*error*, a helper's ``HTTPException``, as the refusal it means: the
    same answer for the web, with *code*."""
    return ChatRefusal(
        code, error.status_code, error.detail, error.headers, details=details
    )


# Failures that pass on their own: a store or service out of reach for a
# moment, or busy. Nothing was changed, so asking again shortly is safe.
_PASSING_FAILURES: tuple[type[BaseException], ...] = (
    ConnectionError,
    TimeoutError,
    redis.exceptions.ConnectionError,
    redis.exceptions.TimeoutError,
    RedisClusterException,
    NewChatUnavailableError,
    OrganizationBusyError,
    RequestSlotUnavailableError,
    SchedulerUnavailableError,
    ScopeLocksBusyError,
)


def expert_not_found() -> ChatRefusal:
    """The expert named is none the caller may chat with, or there is none:
    one answer for both."""
    return ChatRefusal("expert_not_found", 404, "Expert not found")


def chat_service_degraded() -> ChatRefusal:
    """A store the chat service reads is out of reach for a moment: ask again
    shortly."""
    return ChatRefusal(
        "temporarily_unavailable",
        503,
        "Chat service degraded, retry shortly",
        {"Retry-After": "30"},
    )


def outside_refusal(error: BaseException) -> ChatRefusal:
    """What an outside caller is told for *error*, which a chat operation
    raised: the refusal itself; for a failure known to pass,
    ``temporarily_unavailable`` and when to ask again; for any other
    ``Exception``, ``request_failed``, which doesn't invite another try.
    Either of the last two is logged by its type alone, so its path gets a
    code: what such an error says may carry what it was handed. A cancel,
    and anything else that is no ``Exception``, is raised again as it is."""
    if not isinstance(error, Exception):
        raise error
    if isinstance(error, ChatRefusal):
        return error
    failure = f"{type(error).__module__}.{type(error).__qualname__}"
    if isinstance(error, _PASSING_FAILURES):
        logger.warning(
            f"A chat operation refused an outside caller without a code: {failure}"
        )
        return chat_service_degraded()
    logger.error(
        f"A chat operation refused an outside caller without a code: {failure}"
    )
    return ChatRefusal("request_failed", 500, "Chat request failed")


class _AnsweredByItsOwnHandler(ChatRefusal):
    """A refusal whose other type the app has a handler for, which shows
    ``str()`` of it: the message alone, as that type's own ``str()`` is,
    where ``HTTPException``'s puts the status first.

    The other type's ``__init__`` is not called: it would call on to
    ``ChatRefusal``'s, which is after it in the order Python looks them up.
    """

    def __init__(self, code: RefusalCode, status_code: int, message: str) -> None:
        ChatRefusal.__init__(self, code, status_code, message)
        self.args = (message,)

    def __str__(self) -> str:
        return str(self.detail)


class ChatNotFound(NotFoundError, _AnsweredByItsOwnHandler):
    """``chat_not_found``, answered by the app's ``NotFoundError`` handler."""

    def __init__(self, message: str) -> None:
        _AnsweredByItsOwnHandler.__init__(self, "chat_not_found", 404, message)


class ChatPlanRequired(UserPaywalledError, _AnsweredByItsOwnHandler):
    """``plan_required``, answered by the app's ``UserPaywalledError``
    handler."""

    def __init__(self, refusal: UserPaywalledError) -> None:
        _AnsweredByItsOwnHandler.__init__(self, "plan_required", 402, str(refusal))
        self.reason = refusal.reason
        self.org_id = refusal.org_id


class ChatOrganizationRefused(OrgAccessRefusedError, _AnsweredByItsOwnHandler):
    """``organization_not_available``, answered by the app's
    ``OrgAccessRefusedError`` handler."""

    def __init__(self, refusal: OrgAccessRefusedError) -> None:
        _AnsweredByItsOwnHandler.__init__(
            self, "organization_not_available", 403, str(refusal)
        )
        self.reason = refusal.reason
        self.org_id = refusal.org_id


class ChatNotMade(NewChatUnavailableError, _AnsweredByItsOwnHandler):
    """``temporarily_unavailable`` for a new chat Redis could not take,
    answered by the app's ``NewChatUnavailableError`` handler."""

    def __init__(self, message: str = NEW_CHAT_UNAVAILABLE_MESSAGE) -> None:
        _AnsweredByItsOwnHandler.__init__(self, "temporarily_unavailable", 503, message)


def plan_refusal(
    refusal: UserPaywalledError,
) -> ChatPlanRequired | ChatOrganizationRefused:
    """A plan check's refusal, of the type the app answers it as."""
    if isinstance(refusal, OrgAccessRefusedError):
        return ChatOrganizationRefused(refusal)
    return ChatPlanRequired(refusal)
