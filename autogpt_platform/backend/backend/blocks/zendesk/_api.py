"""Client for the Zendesk Support API (https://developer.zendesk.com/api-reference/)."""

import re
from typing import Any, Literal

from aiohttp import (
    ClientConnectionError,
    ClientHandlerType,
    ClientOSError,
    ClientRequest,
    ClientResponse,
    ServerDisconnectedError,
)
from pydantic import ValidationError, field_validator

from backend.blocks.zendesk._account import account_host
from backend.blocks.zendesk._config import ZendeskCredentials
from backend.integrations.oauth.server_scoped import stored_server
from backend.sdk import BaseModel, Field, Requests
from backend.util.request import HTTPClientError, HTTPServerError

# Throttling and 5xx are retried; without a cap a sustained one never ends.
MAX_ATTEMPTS = 3
# Zendesk's page size limit for search, views and comments.
MAX_PAGE_SIZE = 100

_ACCOUNT_HOST = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.zendesk\.com")
# A second type: term beside the search's own would let users or organizations in.
_TYPE_TERM = re.compile(r"(?<![\w-])type:", re.IGNORECASE)

TicketStatus = Literal["open", "pending", "hold", "solved"]
TicketPriority = Literal["low", "normal", "high", "urgent"]
SortField = Literal["updated_at", "created_at", "priority", "status"]
SortOrder = Literal["asc", "desc"]


class ZendeskError(HTTPClientError, ValueError):
    """A 4xx from Zendesk, worded for the user. Keeps the shared HTTP error
    contract (and its status) so a rejected token still gets the reconnect
    card; as a ValueError, a block reports it as the user's to fix."""


class ZendeskTicket(BaseModel):
    id: int
    subject: str | None = None
    description: str | None = None
    status: str = ""
    priority: str | None = None
    requester_id: int | None = None
    assignee_id: int | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""


class ZendeskComment(BaseModel):
    id: int
    body: str = ""
    public: bool = True
    author_id: int | None = None
    created_at: str = ""


class ZendeskUser(BaseModel):
    id: int
    name: str = ""
    email: str | None = None
    role: str = ""
    organization_id: int | None = None
    time_zone: str | None = None
    created_at: str = ""


class ZendeskClient:
    def __init__(self, credentials: ZendeskCredentials):
        # The account the connection was granted on, checked again: a token
        # only ever goes to that account's own server.
        host = account_host(stored_server(credentials.metadata))
        self._base = f"https://{host}/api/v2"
        self._auth = f"Bearer {credentials.access_token.get_secret_value()}"
        self._requests = Requests(
            raise_for_status=False, retry_max_attempts=MAX_ATTEMPTS
        )
        # A comment goes out once: a 5xx or a dropped connection after Zendesk
        # saved it would otherwise post it twice (see _no_resend). A new ticket
        # carries an idempotency key instead, so it is retried.
        self._once = Requests(raise_for_status=False, retry_max_attempts=1)

    async def search_tickets(
        self, query: str, limit: int, sort_by: SortField, sort_order: SortOrder
    ) -> tuple[list[ZendeskTicket], int]:
        """Tickets matching a Zendesk search, and how many match in all."""
        if _TYPE_TERM.search(query):
            raise ValueError(
                "Search Tickets finds tickets only: take the type: term out of "
                "the query."
            )
        data = await self._request(
            "GET",
            "/search",
            params={
                "query": f"type:ticket {query}".strip(),
                "per_page": limit,
                "sort_by": sort_by,
                "sort_order": sort_order,
            },
        )
        page = _SearchPage.model_validate(data)
        return page.results, page.count

    async def list_view_tickets(self, view_id: int, limit: int) -> list[ZendeskTicket]:
        data = await self._request(
            "GET", f"/views/{view_id}/tickets", params={"per_page": limit}
        )
        return _TicketPage.model_validate(data).tickets

    async def get_ticket(self, ticket_id: int) -> ZendeskTicket:
        data = await self._request("GET", f"/tickets/{ticket_id}")
        return _TicketEnvelope.model_validate(data).ticket

    async def list_comments(self, ticket_id: int) -> list[ZendeskComment]:
        """The ticket's newest comments, oldest first."""
        data = await self._request(
            "GET",
            f"/tickets/{ticket_id}/comments",
            params={"per_page": MAX_PAGE_SIZE, "sort_order": "desc"},
        )
        return list(reversed(_CommentPage.model_validate(data).comments))

    async def create_ticket(
        self, ticket: dict[str, Any], idempotency_key: str
    ) -> ZendeskTicket:
        """Open a ticket. Zendesk answers a repeat of the same key and body
        with the ticket the first one made, for two hours, so this one is
        retried: a 5xx after Zendesk saved the ticket can't open a second."""
        data = await self._request(
            "POST",
            "/tickets",
            json={"ticket": ticket},
            retry=True,
            headers={"Idempotency-Key": idempotency_key},
        )
        return _TicketEnvelope.model_validate(data).ticket

    async def update_ticket(
        self, ticket_id: int, changes: dict[str, Any]
    ) -> ZendeskTicket:
        """Set fields on a ticket. Setting the same values twice is harmless,
        so this one is retried."""
        data = await self._request(
            "PUT", f"/tickets/{ticket_id}", json={"ticket": changes}, retry=True
        )
        return _TicketEnvelope.model_validate(data).ticket

    async def add_comment(
        self, ticket_id: int, body: str, *, public: bool
    ) -> ZendeskTicket:
        """Zendesk has no endpoint that creates a comment: it rides on an update."""
        data = await self._request(
            "PUT",
            f"/tickets/{ticket_id}",
            json={"ticket": {"comment": {"body": body, "public": public}}},
        )
        return _TicketEnvelope.model_validate(data).ticket

    async def get_user(self, user_id: int) -> ZendeskUser:
        data = await self._request("GET", f"/users/{user_id}")
        return _UserEnvelope.model_validate(data).user

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        retry: bool = False,
        headers: dict[str, str] | None = None,
    ) -> Any:
        once = method != "GET" and not retry
        response = await (self._once if once else self._requests).request(
            method,
            f"{self._base}{path}",
            headers={
                "Authorization": self._auth,
                "Accept": "application/json",
                "Content-Type": "application/json",
                **(headers or {}),
            },
            json=json,
            params=params,
            # Requests passes this on to aiohttp, whose own resend it stops;
            # None keeps the session's own middlewares (it has none today).
            middlewares=(_no_resend,) if once else None,
        )
        if response.ok:
            return response.json() if response.content else None
        message = _error_message(response.status, response.content)
        if response.status >= 500:
            raise HTTPServerError(message, response.status)
        raise ZendeskError(message, response.status)


async def _no_resend(
    request: ClientRequest, handler: ClientHandlerType
) -> ClientResponse:
    """Send a request once, even over a connection that drops.

    aiohttp sends an idempotent method again after a dropped connection
    (``ServerDisconnectedError`` or ``ClientOSError``), PUT included, and
    ``retry_max_attempts`` does not reach that. A comment rides on a PUT, so
    when Zendesk saves it and the response is lost, the resend posts it twice.
    Raised as a plain ``ClientConnectionError``, the drop is not resent.
    """
    try:
        return await handler(request)
    except (ServerDisconnectedError, ClientOSError) as error:
        raise ClientConnectionError(
            f"Zendesk's connection dropped before it answered: {error}"
        ) from error


def _error_message(status: int, body: bytes) -> str:
    if status == 401:
        return (
            "Zendesk did not accept this connection: it was signed out, or its "
            "access was removed in Zendesk. Connect Zendesk again."
        )
    if status == 403:
        return (
            "This Zendesk user is not allowed to do that. Use a Zendesk agent or "
            "admin login."
        )
    if status == 404:
        return "Zendesk has no such record, or this login cannot see it."
    if status == 429:
        return "Zendesk is rate limiting requests. Try again in a minute."
    detail = _detail(body)
    return f"Zendesk error {status}: {detail}" if detail else f"Zendesk error {status}"


def _detail(body: bytes) -> str:
    """The most specific reason Zendesk gave, from its ``error`` object. An
    answer in any other shape (an HTML page, plain text) is not quoted."""
    try:
        error = _ErrorBody.model_validate_json(body)
    except ValidationError:
        return ""
    fields = "; ".join(
        f"{name} {problem.description}"
        for name, problems in error.details.items()
        for problem in problems
    )
    reason = error.description or error.error
    return " ".join(part for part in (reason, fields) if part)[:300]


class _ErrorDetail(BaseModel):
    description: str = ""


class _ErrorBody(BaseModel):
    error: str = ""
    description: str = ""
    details: dict[str, list[_ErrorDetail]] = Field(default_factory=dict)

    @field_validator("error", mode="before")
    @classmethod
    def _error_text(cls, value: object) -> object:
        # Newer endpoints send {"title", "message"} where older ones send a code.
        if isinstance(value, dict):
            return value.get("message") or value.get("title") or ""
        return value


# Envelopes Zendesk wraps records in; parsing them makes a malformed reply a
# validation error rather than a KeyError.
class _TicketEnvelope(BaseModel):
    ticket: ZendeskTicket


class _TicketPage(BaseModel):
    tickets: list[ZendeskTicket]


class _SearchPage(BaseModel):
    results: list[ZendeskTicket]
    count: int = 0


class _CommentPage(BaseModel):
    comments: list[ZendeskComment]


class _UserEnvelope(BaseModel):
    user: ZendeskUser
