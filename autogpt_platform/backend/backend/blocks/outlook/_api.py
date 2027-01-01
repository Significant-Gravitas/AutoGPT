"""Client for the Outlook mail and calendar parts of Microsoft Graph v1.0.

Reference: https://learn.microsoft.com/graph/api/overview
Throttling: https://learn.microsoft.com/graph/throttling
Item IDs: https://learn.microsoft.com/graph/outlook-immutable-id
"""

import re
from asyncio import sleep
from typing import Any, TypeVar
from urllib.parse import quote, unquote, urlencode, urlsplit

from aiohttp import ClientError, ClientTimeout
from pydantic import (
    BaseModel,
    ConfigDict,
    TypeAdapter,
    ValidationError,
    model_validator,
)
from pydantic.alias_generators import to_camel

from backend.integrations.oauth.microsoft_services import MicrosoftService
from backend.util.request import (
    HTTPServerError,
    Requests,
    Response,
    ResponseTooLargeError,
    UnresolvableHostError,
)

from ._auth import MicrosoftCredentials
from ._errors import (
    CHECK_OUTLOOK,
    OutlookError,
    raise_for_status,
    retry_after,
    unanswered,
)

GRAPH_HOST = "graph.microsoft.com"
GRAPH_URL = f"https://{GRAPH_HOST}/v1.0"
# Only calls that can't do anything twice are sent again: reads, and creates
# that carry a key Microsoft uses to spot a repeat.
MAX_ATTEMPTS = 3
# A run sits out a wait up to this long; a longer one is reported instead.
MAX_WAIT_SECONDS = 30.0
REQUEST_TIMEOUT = ClientTimeout(total=60)
# Microsoft gives an item a new ID each time it changes folders unless every
# call asks for IDs that stay the same.
STABLE_IDS = 'IdType="ImmutableId"'

_RETRIED_STATUSES = {429, 500, 502, 503, 504}
_LOST_REPLY = (ClientError, TimeoutError, UnresolvableHostError)
_JSON_OBJECT = TypeAdapter(dict[str, Any])
_LIST_ROOTS = {"messages", "mailfolders", "calendar", "calendars", "calendarview"}
_ITEM_ID = re.compile(r"[A-Za-z0-9_=+/-]+")
# Graph's links hold none of these, and URL parsers disagree about them.
_AMBIGUOUS_IN_URL = re.compile(r"[\\\x00-\x1f\x7f]")
_PATH = re.compile(r"[A-Za-z0-9._~!$&'()*+,;=:@%/-]*")


class GraphAPI:
    def __init__(self, credentials: MicrosoftCredentials, service: MicrosoftService):
        self._credentials = credentials
        self._service: MicrosoftService = service

    async def get(
        self, path: str, params: dict[str, str] | None = None, *, prefer: str = ""
    ) -> dict[str, Any]:
        query = f"?{urlencode(params, quote_via=quote)}" if params else ""
        return await self._read(f"{GRAPH_URL}/{path}{query}", prefer)

    async def get_page(
        self, page_token: str, collection: str, *, prefer: str = ""
    ) -> dict[str, Any]:
        """The page a next link leads to. The token goes with the request, so
        the link must be one of Graph's own, for the collection being read."""
        try:
            url = urlsplit(page_token)
        except ValueError:
            url = urlsplit("")
        if (
            _AMBIGUOUS_IN_URL.search(page_token)
            or (url.scheme, url.netloc) != ("https", GRAPH_HOST)
            or not _is_list_path(url.path, collection)
        ):
            raise ValueError(
                "That page token is not from this block. Use next_page_token from "
                "an earlier run, or leave it empty to start from the first page."
            )
        return await self._read(page_token, prefer)

    async def post(
        self,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        prefer: str = "",
        unknown: str = CHECK_OUTLOOK,
        repeatable: bool = False,
    ) -> dict[str, Any]:
        """`unknown` is the advice when Microsoft may have acted without saying
        so; `repeatable` is for a body that carries its own duplicate check."""
        response = await self._send(
            "POST",
            f"{GRAPH_URL}/{path}",
            body,
            prefer=prefer,
            unknown=unknown,
            repeatable=repeatable,
        )
        return _json(response, unknown) if response.content else {}

    async def patch(
        self, path: str, body: dict[str, Any], *, unknown: str = CHECK_OUTLOOK
    ) -> dict[str, Any]:
        response = await self._send(
            "PATCH", f"{GRAPH_URL}/{path}", body, unknown=unknown
        )
        return _json(response, unknown)

    async def delete(self, path: str, *, unknown: str = CHECK_OUTLOOK) -> None:
        await self._send("DELETE", f"{GRAPH_URL}/{path}", unknown=unknown)

    async def upload(
        self, url: str, chunk: bytes, start: int, total: int, *, unknown: str
    ) -> None:
        """Sends one range of a file to an upload session's own address, which
        carries its own authorization and must not be sent the user's token."""
        end = start + len(chunk) - 1
        await self._attempt(
            "PUT",
            url,
            {
                "Content-Type": "application/octet-stream",
                "Content-Range": f"bytes {start}-{end}/{total}",
            },
            unknown,
            data=chunk,
        )

    async def _read(self, url: str, prefer: str) -> dict[str, Any]:
        response = await self._send(
            "GET", url, prefer=prefer, unknown=None, repeatable=True
        )
        return _json(response, None)

    async def _send(
        self,
        method: str,
        url: str,
        body: dict[str, Any] | None = None,
        *,
        prefer: str = "",
        unknown: str | None,
        repeatable: bool = False,
    ) -> Response:
        token = self._credentials.access_token.get_secret_value()
        headers = {
            "Authorization": f"Bearer {token}",
            "Prefer": ", ".join(part for part in (STABLE_IDS, prefer) if part),
        }
        return await self._attempt(
            method,
            url,
            headers,
            unknown,
            attempts=MAX_ATTEMPTS if repeatable else 1,
            json=body,
        )

    async def _attempt(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        unknown: str | None,
        *,
        attempts: int = 1,
        **content: Any,
    ) -> Response:
        requests = Requests(raise_for_status=False, retry_max_attempts=1)
        response: Response | None = None
        for attempt in range(1, attempts + 1):
            try:
                response = await requests.request(
                    method,
                    url,
                    headers=headers,
                    timeout=REQUEST_TIMEOUT,
                    # A redirect would resend the token and the message.
                    allow_redirects=False,
                    **content,
                )
            except ResponseTooLargeError:
                if unknown is not None:
                    # The reply was too long, but the change was made.
                    raise _unreadable(unknown) from None
                raise OutlookError(
                    "Outlook sent more than can be read at once. Ask for fewer "
                    "results.",
                    413,
                ) from None
            except _LOST_REPLY:
                response = None
            wait = _wait_before_retry(response, attempt)
            if wait is None or attempt == attempts:
                break
            await sleep(wait)
        if response is None:
            raise unanswered(unknown)
        raise_for_status(response, self._credentials, self._service, unknown)
        return response


def _wait_before_retry(response: Response | None, attempt: int) -> float | None:
    """Seconds until the call may be sent again, or None to stop."""
    backoff = 2.0 ** (attempt - 1)
    if response is None:
        return backoff
    if response.status not in _RETRIED_STATUSES:
        return None
    wait = retry_after(response)
    if wait is None:
        return backoff
    return wait if wait <= MAX_WAIT_SECONDS else None


def _json(response: Response, unknown: str | None) -> dict[str, Any]:
    try:
        return _JSON_OBJECT.validate_json(response.content)
    except ValidationError:
        raise _unreadable(unknown) from None


def _is_list_path(path: str, collection: str) -> bool:
    """Whether a next link's path is the user's own mail or calendar list."""
    parts = unquote(path).lower().split("/")
    return (
        _PATH.fullmatch(path) is not None
        and "\\" not in unquote(path)
        and not {".", ".."} & set(parts)
        and "%" not in unquote(path)
        and parts[:3] == ["", "v1.0", "me"]
        and len(parts) > 3
        # Graph can write an item as mailFolders('id') as well as mailFolders/id.
        and parts[3].split("(")[0] in _LIST_ROOTS
        and parts[-1] == collection.lower()
    )


def item_path(collection: str, item_id: str) -> str:
    """The path of one item, e.g. `me/messages/<id>`. An ID goes into a URL, so
    anything that isn't shaped like one is refused before a call."""
    item_id = item_id.strip()
    if not _ITEM_ID.fullmatch(item_id):
        raise ValueError(
            "That is not an Outlook ID. Use one that another Outlook block gave you."
        )
    return f"{collection}/{quote(item_id, safe='')}"


class GraphModel(BaseModel):
    """A record as Graph sends it: camelCase, with null for what is not set."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def _leave_out_nulls(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {key: value for key, value in data.items() if value is not None}


Record = TypeVar("Record", bound=BaseModel)


def parse(model: type[Record], data: Any, *, unknown: str | None = None) -> Record:
    """Reads a record from a reply; `unknown` is the advice for one that
    answers a write, which happened even though its reply can't be read."""
    try:
        return model.model_validate(data)
    except ValidationError:
        raise _unreadable(unknown) from None


def _unreadable(unknown: str | None) -> HTTPServerError:
    return HTTPServerError(
        "Outlook sent a reply that could not be read. "
        f"{unknown or 'Try again shortly.'}",
        502,
    )
