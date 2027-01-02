"""Turns Meta's error replies into messages a person can act on.

Meta answers most failures with HTTP 400, so its own code decides, not the status:
https://developers.facebook.com/docs/graph-api/guides/error-handling
https://developers.facebook.com/documentation/business-messaging/messenger-platform/error-codes

Its wording is never passed on: it can quote a person or a token.
"""

from pydantic import BaseModel, ValidationError

from backend.util.request import HTTPClientError, HTTPServerError, Response

TRY_LATER = "Try again in a few minutes."
CHECK_BEFORE_RETRY = (
    "It may have gone through all the same: check Facebook before trying again."
)

_TOKEN_REFUSED = {102, 190}
_RATE_LIMITED = {4, 17, 32, 341, 613, *range(80000, 80015)}
_TEMPORARY = {1, 2}
_RESTRICTED = {368, 2022}
_WINDOW_CLOSED = {2018065, 2018278, 2534022}
_ANOTHER_APP = {2018300, 2018321, 2534037}
_NOT_REVIEWED = {2018027, 2018028}
_SENDING_PAUSED = 1893063
_UNREACHABLE_PERSON = {1545041, 2018001, 2018108}
_NOT_PRIVATELY_REPLIABLE = 2534025
# Not in Meta's Messenger list. It is the answer to a second private reply.
_ALREADY_REPLIED = 10900
_OBJECT_MISSING = 33


class FacebookError(HTTPClientError, ValueError):
    """A refusal from Facebook, worded for the user. Keeps the shared HTTP error
    contract, so a 401 still offers a reconnect, and is a ValueError so a block run
    reports it as the user's to fix, not as a platform fault."""


class FacebookUnavailableError(HTTPServerError, ValueError):
    """Facebook failed, or did not answer. A ValueError because any other error is
    reported with the variables around it, which here are people's names, phone
    numbers and messages."""


class GraphError(BaseModel):
    code: int = 0
    error_subcode: int = 0


class _ErrorReply(BaseModel):
    error: GraphError


def raise_for_error(response: Response, if_unclear: str) -> None:
    """`if_unclear` tells the user what to do when Facebook's answer does not say
    whether the request was carried out."""
    if response.ok:
        return
    error = _read_error(response)
    if refusal := _refusal(error, response.status):
        raise FacebookError(*refusal)
    if error.code in _TEMPORARY or not 400 <= response.status < 500:
        raise FacebookUnavailableError(
            f"Facebook's API failed. {if_unclear}", max(response.status, 500)
        )
    raise FacebookError(
        f"Facebook refused the request (error {error.code}, {error.error_subcode}).",
        response.status,
    )


def _read_error(response: Response) -> GraphError:
    try:
        return _ErrorReply.model_validate_json(response.content).error
    except ValidationError:
        return GraphError()


def _refusal(error: GraphError, status: int) -> tuple[str, int] | None:
    """The message and status for a failure people can act on. Subcodes come first:
    code 10 means a closed messaging window as well as a missing permission."""
    if error.code in _TOKEN_REFUSED or status == 401:
        return (
            "Facebook no longer accepts this connection: it expired or access was "
            "removed. Connect Facebook again.",
            401,
        )
    if error.error_subcode in _WINDOW_CLOSED:
        return (
            "Facebook's messaging window for this person is closed. A reply must be "
            "sent within 24 hours of their last message.",
            400,
        )
    if error.error_subcode in _ANOTHER_APP or error.code in _ANOTHER_APP:
        return (
            "Another app or Messenger's own automatic answers are handling this "
            "conversation. Wait until they finish, or change who answers in Meta "
            "Business Suite, under Settings, Conversation routing.",
            400,
        )
    if error.error_subcode in _NOT_REVIEWED:
        return (
            "Until Meta approves this Facebook app, it can only message people with "
            "a role on the app.",
            403,
        )
    if error.error_subcode == _SENDING_PAUSED or error.code in _RESTRICTED:
        return (
            "Facebook is restricting what this Page or app may do for now. The "
            "Page's support inbox on Facebook says why and until when.",
            403,
        )
    if (
        error.error_subcode == _NOT_PRIVATELY_REPLIABLE
        or error.code == _ALREADY_REPLIED
    ):
        return (
            "Facebook does not allow a private reply to this comment. Each comment "
            "can get one private reply, within 7 days of being posted; it may "
            "already have had one, be too old or have been deleted.",
            400,
        )
    if error.error_subcode in _UNREACHABLE_PERSON or error.code == 551:
        return (
            "Facebook can't deliver a message to this person. Use the ID from Get New "
            "Messenger Conversations, and to write to somebody who commented, use "
            "Send Facebook Private Reply. They may also have blocked the Page or left "
            "Messenger.",
            400,
        )
    if error.code in _RATE_LIMITED or status == 429:
        return (
            "Facebook is limiting requests for this Page for now. Wait a while "
            "before running this again, and check less often.",
            429,
        )
    if (error.code == 100 and error.error_subcode == _OBJECT_MISSING) or status == 404:
        return (
            "Facebook has nothing with that ID that this Page can use. It may have "
            "been deleted, or belong to another Page.",
            404,
        )
    if error.code in {3, 10} or 200 <= error.code < 300:
        return (
            "Facebook does not let this connection do that. Connect Facebook again "
            "and leave every permission switched on. For leads, the Page's owner may "
            "also have to allow it in Meta Business settings, under Leads access.",
            403,
        )
    return None
