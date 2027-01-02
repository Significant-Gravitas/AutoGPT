"""Client for Meta's Graph API, acting as a Facebook Page.

A connection's token belongs to the business portfolio that shared its Pages. Meta
gives each Page's own token for it, and the calls here need that one:
https://developers.facebook.com/docs/business-management-apis/system-users/guides/api-calls
"""

import re
from asyncio import sleep
from collections.abc import AsyncIterator, Mapping
from typing import Any, Generic, TypeVar

from aiohttp import ClientError, ClientTimeout
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from backend.integrations.oauth.base import SignInAdvice
from backend.sdk import OAuth2Credentials, Requests
from backend.util.request import (
    Response,
    ResponseTooLargeError,
    UnresolvableHostError,
)

from ._errors import (
    CHECK_BEFORE_RETRY,
    TRY_LATER,
    FacebookError,
    FacebookUnavailableError,
    raise_for_error,
)

# Meta retires each version about two years after its release. v27.0 was the newest
# in December 2026, so move on by mid-2028:
# https://developers.facebook.com/docs/graph-api/changelog/versions
GRAPH_VERSION = "v27.0"
GRAPH_URL = f"https://graph.facebook.com/{GRAPH_VERSION}"
TIMEOUT = ClientTimeout(total=30)
READ_ATTEMPTS = 3
PAGE_SIZE = 100
# The most pages of one list a check reads.
MAX_LIST_PAGES = 50

Params = dict[str, str]


class ApiModel(BaseModel):
    # A validation error would otherwise quote what people wrote, or a token.
    model_config = ConfigDict(hide_input_in_errors=True)


Model = TypeVar("Model", bound=BaseModel)


class _Cursors(ApiModel):
    after: str | None = None


class _Paging(ApiModel):
    cursors: _Cursors = Field(default_factory=_Cursors)
    # Only says that another page exists: the URL itself carries the token.
    next: str | None = None


class Listing(ApiModel, Generic[Model]):
    """One page of a list. It can be empty and still have a next one:
    https://developers.facebook.com/docs/graph-api/results"""

    data: list[Model]
    paging: _Paging = Field(default_factory=_Paging)

    @property
    def next_cursor(self) -> str | None:
        return self.paging.cursors.after if self.paging.next else None


class ConnectedPage(ApiModel):
    id: str = Field(pattern=r"^[0-9]{1,32}$")
    name: str = ""
    access_token: SecretStr | None = None


class PageClient:
    """Calls that act as one Page."""

    def __init__(self, page: ConnectedPage):
        if page.access_token is None:
            raise FacebookError(
                f"This connection can't act as {page.name}. The person who connected "
                "it needs full control of the Page. Connect Facebook again.",
                403,
            )
        self.id = page.id
        self.name = page.name
        self._token = page.access_token

    async def get(self, model: type[Model], path: str, params: Params) -> Model:
        return await get(model, path, params, self._token)

    async def post(
        self, model: type[Model], path: str, body: Mapping[str, object]
    ) -> Model:
        """Sent once: Meta has no idempotency keys, so repeating a message after a
        lost reply could deliver it twice."""
        response = await _send(
            "POST", path, CHECK_BEFORE_RETRY, headers=_headers(self._token), json=body
        )
        return _parsed(model, response, CHECK_BEFORE_RETRY)

    async def pages(
        self,
        model: type[Model],
        path: str,
        params: Params,
        after: str | None = None,
        pause: float = 0,
    ) -> AsyncIterator[Listing[Model]]:
        """Each page of a list, from the cursor `after`. One too long to finish is an
        error, since a caller that got part of it would take the rest as read."""
        for number in range(MAX_LIST_PAGES):
            if number and pause:
                await sleep(pause)
            listing = await self.get(
                Listing[model], path, {**params, "after": after} if after else params
            )
            yield listing
            after = listing.next_cursor
            if after is None:
                return
        raise ValueError(
            "There is more than one check can read, so nothing was returned. Leave "
            "`checkpoint` empty and lower `first_check_hours` to go on from a later "
            "time, and look at the older ones on Facebook."
        )


async def connected_pages(token: SecretStr) -> list[ConnectedPage]:
    pages: list[ConnectedPage] = []
    params = {"fields": "id,name,access_token", "limit": str(PAGE_SIZE)}
    for _ in range(MAX_LIST_PAGES):
        listing = await get(Listing[ConnectedPage], "me/accounts", params, token)
        pages += listing.data
        if listing.next_cursor is None:
            return pages
        params = {**params, "after": listing.next_cursor}
    raise SignInAdvice(
        "This Facebook connection covers more Pages than can be read. Connect "
        "Facebook again and share only the Pages you need."
    )


async def open_page(credentials: OAuth2Credentials, wanted: str) -> PageClient:
    """The Page with that name or ID, or the only one when none is named. Never a
    guess: a message from the wrong Page can't be taken back.

    Meta has one system user for a business and app, so signing in again changes which
    Pages the tokens of earlier sign-ins reach. A connection acts only as the Pages it
    was made with, which its username lists."""
    shared = (credentials.username or "").split(",")
    pages = [
        page
        for page in await connected_pages(credentials.access_token)
        if page.id in shared
    ]
    if not pages:
        raise FacebookError(
            "This connection no longer covers the Facebook Page it was made for. "
            "Connect Facebook again and select your Page.",
            401,
        )
    name = wanted.strip().casefold()
    matches = [
        page for page in pages if not name or name in (page.id, page.name.casefold())
    ]
    if len(matches) == 1:
        return PageClient(matches[0])
    names = ", ".join(f"{page.name} ({page.id})" for page in pages)
    problem = (
        "covers more than one Page that fits"
        if matches
        else f"does not cover {wanted.strip()}"
    )
    raise ValueError(
        f"This Facebook connection {problem}. It covers {names}. Put the name or ID "
        "of the one to use in `page`."
    )


async def get(
    model: type[Model], path: str, params: Params, token: SecretStr | None = None
) -> Model:
    headers = _headers(token) if token else {}
    response = await _send("GET", path, TRY_LATER, headers=headers, params=params)
    return _parsed(model, response, TRY_LATER)


def graph_id(value: str, name: str) -> str:
    """An ID as one URL path segment, or ValueError."""
    value = value.strip()
    if not re.fullmatch(r"[0-9]{1,32}(_[0-9]{1,32})?", value):
        raise ValueError(
            f"{name} must be the number Facebook uses, like 122100000000000001 or "
            "101_122100000000000001, not a link or a name."
        )
    return value


def outgoing_text(text: str, most: int | None = None) -> str:
    """Text to send. Checked here and not by the block's input model, whose errors
    quote the value."""
    if not text.strip():
        raise ValueError("The text is blank, so nothing was sent.")
    if most is not None and len(text) > most:
        raise ValueError(
            f"Messenger takes at most {most:,} characters and this message has "
            f"{len(text):,}. Shorten it."
        )
    return text


def _headers(token: SecretStr) -> dict[str, str]:
    return {"Authorization": f"Bearer {token.get_secret_value()}"}


async def _send(method: str, path: str, if_unclear: str, **request: Any) -> Response:
    attempts = READ_ATTEMPTS if method == "GET" else 1
    try:
        response = await Requests(
            raise_for_status=False, retry_max_attempts=attempts
        ).request(
            method,
            f"{GRAPH_URL}/{path}",
            timeout=TIMEOUT,
            # The request carries a token; a redirect would resend it.
            allow_redirects=False,
            **request,
        )
    except (ClientError, OSError, ResponseTooLargeError, UnresolvableHostError):
        # From None: the original error can quote a URL that holds a secret.
        raise FacebookUnavailableError(
            f"Facebook did not answer. {if_unclear}", 504
        ) from None
    raise_for_error(response, if_unclear)
    return response


def _parsed(model: type[Model], response: Response, if_unclear: str) -> Model:
    try:
        return model.model_validate_json(response.content)
    except ValidationError:
        raise FacebookUnavailableError(
            f"Facebook sent a reply that could not be read. {if_unclear}", 502
        ) from None
