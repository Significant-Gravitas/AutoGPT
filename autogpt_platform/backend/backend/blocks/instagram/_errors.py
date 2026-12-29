"""Turns Meta's error replies into messages a person can act on.

Meta answers most failures with HTTP 400, so its own code decides, not the status:
https://developers.facebook.com/docs/graph-api/guides/error-handling
https://developers.facebook.com/docs/messenger-platform/error-codes
"""

from pydantic import BaseModel, ValidationError

from backend.util.request import HTTPClientError, HTTPServerError, Response

CHECK_BEFORE_RETRY = (
    "It may have been sent all the same: check Instagram before trying again."
)
MAX_QUOTED_MESSAGE = 300

_TOKEN_REFUSED = {102, 190}
_RATE_LIMITED = {4, 17, 32, 341, 613, *range(80000, 80015)}
_TEMPORARY = {1, 2}
_WINDOW_CLOSED = {2018065, 2018278, 2534022}
_NOT_PRIVATELY_REPLIABLE = {2534025}
# Not in Meta's Instagram list; its Facebook twin answers this for a second reply.
_ALREADY_REPLIED = 10900
_UNREACHABLE_PERSON = {1545041, 2018001, 2018108, 2534014}
_MESSAGE_ACCESS_OFF = 2534041
_OBJECT_MISSING = 33
# Meta documents these two by their text and gives no subcode.
_MESSAGE_ACCESS_OFF_TEXT = "disabled access to instagram direct"
_NOT_PROFESSIONAL_TEXT = "account type is not business or creator"


class InstagramError(HTTPClientError, ValueError):
    """A refusal from Instagram, worded for the user. Keeps the shared HTTP error
    contract, so a 401 still offers a reconnect, and is a ValueError so a block run
    reports it as the user's to fix, not as a platform fault."""


class GraphError(BaseModel):
    message: str = ""
    code: int = 0
    error_subcode: int = 0

    @property
    def refuses_token(self) -> bool:
        return self.code in _TOKEN_REFUSED


class _ErrorReply(BaseModel):
    error: GraphError


def read_error(response: Response) -> GraphError:
    try:
        return _ErrorReply.model_validate_json(response.content).error
    except ValidationError:
        return GraphError()


def raise_for_error(response: Response, write: bool = False) -> None:
    if response.ok:
        return
    error = read_error(response)
    if refusal := _refusal(error, response.status):
        raise InstagramError(*refusal)
    if error.code in _TEMPORARY or response.status >= 500:
        next_step = CHECK_BEFORE_RETRY if write else "Try again in a few minutes."
        raise HTTPServerError(
            f"Instagram's API failed. {next_step}", max(response.status, 500)
        )
    detail = error.message[:MAX_QUOTED_MESSAGE] or f"HTTP {response.status}"
    raise InstagramError(f"Instagram refused the request: {detail}", response.status)


def _refusal(error: GraphError, status: int) -> tuple[str, int] | None:
    """The message and status for a failure people can fix. Subcodes come first:
    code 10 means both a closed messaging window and a missing permission."""
    if error.refuses_token or status == 401:
        return (
            "Instagram no longer accepts this connection: it expired or access was "
            "removed. Connect Instagram again.",
            401,
        )
    if error.error_subcode in _WINDOW_CLOSED:
        return (
            "Instagram's messaging window for this person is closed. A direct "
            "message must be sent within 24 hours of their last message.",
            400,
        )
    if (
        error.error_subcode in _NOT_PRIVATELY_REPLIABLE
        or error.code == _ALREADY_REPLIED
    ):
        return (
            "Instagram does not allow a private reply to this comment. Each comment "
            "can get one, within 7 days of being posted; it may already have had "
            "one, be too old or have been deleted.",
            400,
        )
    if error.error_subcode in _UNREACHABLE_PERSON or error.code == 551:
        return (
            "Instagram can't deliver a message to this person. Use the ID from "
            "their comment or message, not a username; they may also have turned "
            "off messages.",
            400,
        )
    text = error.message.casefold()
    if _NOT_PROFESSIONAL_TEXT in text:
        return (
            "Instagram only lets apps use business and creator accounts. In the "
            "Instagram app, switch this one to a professional account, then connect "
            "Instagram again.",
            400,
        )
    if error.error_subcode == _MESSAGE_ACCESS_OFF or _MESSAGE_ACCESS_OFF_TEXT in text:
        return (
            "This Instagram account does not let connected apps use its messages. "
            "In Instagram, open the message settings, allow access to messages for "
            "connected tools, then try again.",
            400,
        )
    if error.code in _RATE_LIMITED or status == 429:
        return (
            "Instagram is limiting requests from this account for now. Wait a "
            "while before running this again.",
            429,
        )
    if (error.code == 100 and error.error_subcode == _OBJECT_MISSING) or status == 404:
        return (
            "Instagram has no post or comment with that ID that this account can "
            "use. It may have been deleted, or belong to another account.",
            404,
        )
    if error.code in {3, 10} or 200 <= error.code < 300:
        return (
            "This Instagram connection is missing a permission. Connect Instagram "
            "again and leave every permission switched on.",
            403,
        )
    return None
