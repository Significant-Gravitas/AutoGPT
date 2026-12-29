"""Client for Meta's Instagram API with Unified Login.

Reference: https://developers.facebook.com/documentation/instagram-platform/reference
"""

import re
from collections.abc import Callable
from datetime import datetime
from typing import Any, Generic, TypeVar

from aiohttp import ClientError, ClientTimeout
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
)

from backend.sdk import OAuth2Credentials, Requests
from backend.util.request import HTTPServerError, Response, UnresolvableHostError

from ._accounts import connected_accounts, pick_account
from ._errors import CHECK_BEFORE_RETRY, raise_for_error

# Meta retires each version about two years after its release. v27.0 was the newest
# in December 2026, so move on by mid-2028:
# https://developers.facebook.com/docs/graph-api/changelog/versions
GRAPH_URL = "https://graph.facebook.com/v27.0"
TIMEOUT = ClientTimeout(total=30)
READ_ATTEMPTS = 3

MEDIA_PAGE_SIZE = 100
# The most Instagram returns per request for a post's comments.
COMMENT_PAGE_SIZE = 50
# Instagram can't filter either list, so pages are read and filtered here; a
# run looks through at most this many.
MAX_SCAN_PAGES = 20
# Instagram counts the UTF-8 bytes of a message, not its characters.
MAX_MESSAGE_BYTES = 1000

_MEDIA_FIELDS = (
    "id,caption,media_type,media_product_type,permalink,timestamp,"
    "comments_count,like_count"
)
_COMMENT_FIELDS = "id,text,username,from,timestamp,like_count"


class ApiModel(BaseModel):
    # Validation errors would otherwise quote people's comments, or tokens.
    model_config = ConfigDict(hide_input_in_errors=True)


class InstagramMedia(ApiModel):
    id: str
    caption: str = ""
    media_type: str = Field(
        default="", description="IMAGE, VIDEO or CAROUSEL_ALBUM; a reel is a VIDEO"
    )
    media_product_type: str = Field(
        default="", description="Where it was published: FEED, REELS, STORY or AD"
    )
    permalink: str = ""
    timestamp: datetime | None = None
    comments_count: int | None = None
    like_count: int | None = Field(
        default=None, description="Left out when the owner hides like counts"
    )


class InstagramComment(ApiModel):
    id: str
    text: str = ""
    username: str = Field(
        default="",
        validation_alias=AliasChoices("username", AliasPath("from", "username")),
    )
    author_id: str = Field(
        default="",
        description="Instagram-scoped ID of the person who commented",
        validation_alias=AliasChoices("author_id", AliasPath("from", "id")),
    )
    timestamp: datetime | None = None
    like_count: int | None = None


class SentMessage(ApiModel):
    recipient_id: str
    message_id: str


class _CreatedComment(ApiModel):
    id: str


Model = TypeVar("Model", bound=BaseModel)


class Listing(BaseModel, Generic[Model]):
    records: list[Model]
    has_more: bool


class _Cursors(ApiModel):
    after: str | None = None


class _Paging(ApiModel):
    cursors: _Cursors = Field(default_factory=_Cursors)
    # Only says that another page exists: the URL itself carries the token.
    next: str | None = None


class Page(ApiModel, Generic[Model]):
    data: list[Model]
    paging: _Paging = Field(default_factory=_Paging)

    @property
    def next_cursor(self) -> str | None:
        return self.paging.cursors.after if self.paging.next else None


class InstagramClient:
    """Calls for the professional accounts a connection covers. `account` is the
    handle or ID of the one to act as, and can be empty when there is only one."""

    def __init__(self, credentials: OAuth2Credentials):
        self._accounts = connected_accounts(credentials)
        self._headers = {
            "Authorization": f"Bearer {credentials.access_token.get_secret_value()}",
            "Accept": "application/json",
        }

    def wrote(self, comment: InstagramComment) -> bool:
        """Whether one of the accounts wrote it. A handle can pass to somebody else,
        so it only decides when Instagram leaves the author's ID out."""
        if comment.author_id:
            return any(comment.author_id == account.id for account in self._accounts)
        return any(comment.username == account.username for account in self._accounts)

    async def list_media(
        self, account: str, limit: int, keep: Callable[[InstagramMedia], bool]
    ) -> Listing[InstagramMedia]:
        return await self._scan(
            Page[InstagramMedia],
            f"{pick_account(self._accounts, account).id}/media",
            {"fields": _MEDIA_FIELDS, "limit": str(MEDIA_PAGE_SIZE)},
            limit,
            keep,
        )

    async def list_comments(
        self,
        media_id: str,
        limit: int,
        keep: Callable[[InstagramComment], bool],
        posted_after: datetime | None = None,
    ) -> Listing[InstagramComment]:
        """The post's top-level comments, without the replies under them.
        Instagram lists them newest first, so a whole page older than
        `posted_after` ends the search:
        https://developers.facebook.com/documentation/instagram-platform/instagram-graph-api/reference/ig-media/comments
        """
        return await self._scan(
            Page[InstagramComment],
            f"{instagram_id(media_id, 'media_id')}/comments",
            {"fields": _COMMENT_FIELDS, "limit": str(COMMENT_PAGE_SIZE)},
            limit,
            lambda comment: _is_newer(comment, posted_after) and keep(comment),
            lambda comment: not _is_newer(comment, posted_after),
        )

    async def reply_to_comment(self, comment_id: str, text: str) -> str:
        path = f"{instagram_id(comment_id, 'comment_id')}/replies"
        return (await self._post(_CreatedComment, path, {"message": text})).id

    async def send_private_reply(
        self, account: str, comment_id: str, text: str
    ) -> SentMessage:
        return await self._send_message(
            account, {"comment_id": instagram_id(comment_id, "comment_id")}, text
        )

    async def send_message(
        self, account: str, recipient_id: str, text: str
    ) -> SentMessage:
        return await self._send_message(
            account, {"id": instagram_id(recipient_id, "recipient_id")}, text
        )

    async def _send_message(
        self, account: str, recipient: dict[str, str], text: str
    ) -> SentMessage:
        size = len(text.encode())
        if size > MAX_MESSAGE_BYTES:
            raise ValueError(
                f"Instagram messages can be at most {MAX_MESSAGE_BYTES} bytes and "
                f"this one is {size}. Shorten it; emoji and accented letters count "
                "as more than one."
            )
        return await self._post(
            SentMessage,
            f"{pick_account(self._accounts, account).id}/messages",
            {"recipient": recipient, "message": {"text": text}},
        )

    async def _scan(
        self,
        page_model: type[Page[Model]],
        path: str,
        params: dict[str, str],
        limit: int,
        keep: Callable[[Model], bool],
        too_old: Callable[[Model], bool] | None = None,
    ) -> Listing[Model]:
        found: list[Model] = []
        for _ in range(MAX_SCAN_PAGES):
            page = await self._get(page_model, path, params)
            found += [record for record in page.data if keep(record)]
            cursor = page.next_cursor
            if len(found) >= limit:
                more = len(found) > limit or cursor is not None
                return Listing(records=found[:limit], has_more=more)
            past_cutoff = (
                too_old is not None and page.data and all(map(too_old, page.data))
            )
            if cursor is None or past_cutoff:
                return Listing(records=found, has_more=False)
            params = {**params, "after": cursor}
        return Listing(records=found, has_more=True)

    async def _get(self, model: type[Model], path: str, params: dict[str, str]):
        response = await send_request(
            "GET", f"{GRAPH_URL}/{path}", headers=self._headers, params=params
        )
        raise_for_error(response)
        return parse_reply(model, response)

    async def _post(self, model: type[Model], path: str, body: dict[str, object]):
        response = await send_request(
            "POST", f"{GRAPH_URL}/{path}", headers=self._headers, json=body
        )
        raise_for_error(response, write=True)
        return parse_reply(model, response, write=True)


async def send_request(method: str, url: str, **kwargs: Any) -> Response:
    """Only a GET is sent again: Instagram has no idempotency keys, so repeating a
    message after a lost reply could deliver it twice."""
    write = method != "GET"
    requests = Requests(
        raise_for_status=False, retry_max_attempts=1 if write else READ_ATTEMPTS
    )
    try:
        return await requests.request(
            method,
            url,
            timeout=TIMEOUT,
            # The request carries a token; a redirect would resend it.
            allow_redirects=False,
            **kwargs,
        )
    except (ClientError, TimeoutError, UnresolvableHostError):
        # From None: the original error can quote a URL that holds a token.
        raise HTTPServerError(
            f"Instagram did not answer. {_next_step(write)}", 504
        ) from None


def parse_reply(model: type[Model], response: Response, write: bool = False) -> Model:
    try:
        return model.model_validate_json(response.content)
    except ValidationError:
        raise HTTPServerError(
            f"Instagram sent a reply that could not be read. {_next_step(write)}", 502
        ) from None


def instagram_id(value: str, name: str) -> str:
    """An ID as one URL path segment, or ValueError."""
    value = value.strip()
    if not re.fullmatch(r"[0-9]{1,32}", value):
        raise ValueError(
            f"{name} must be the number Instagram uses, like 17895695668004550, "
            "not a link or a username."
        )
    return value


def _is_newer(comment: InstagramComment, moment: datetime | None) -> bool:
    if moment is None or comment.timestamp is None:
        return True
    return comment.timestamp > moment


def _next_step(write: bool) -> str:
    return CHECK_BEFORE_RETRY if write else "Try again in a few minutes."
