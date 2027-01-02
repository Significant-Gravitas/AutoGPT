"""REST calls to Google's Business Profile APIs, and the errors they return.

A Business Profile spans four Google APIs, all reached with the user's Google
sign-in and its ``business.manage`` permission: Account Management (accounts),
Business Information (a location's details and hours), Performance (daily
metrics and search keywords) and the older My Business v4 API (reviews, posts
and photos). Google gives a Cloud project no quota for any of them until it
approves the project's request for access.
"""

import re
from typing import Any

from pydantic import BaseModel

from backend.util.exceptions import BlockError, BlockExecutionError, BlockInputError
from backend.util.json import loads
from backend.util.request import Requests
from backend.util.settings import Config

from ._auth import GOOGLE_OAUTH_IS_CONFIGURED, GoogleCredentials

BUSINESS_SCOPE = "https://www.googleapis.com/auth/business.manage"
ACCOUNTS_API = "https://mybusinessaccountmanagement.googleapis.com/v1"
INFO_API = "https://mybusinessbusinessinformation.googleapis.com/v1"
PERFORMANCE_API = "https://businessprofileperformance.googleapis.com/v1"
V4_API = "https://mybusiness.googleapis.com/v4"
UPLOAD_API = "https://mybusiness.googleapis.com/upload/v1/media"
# Everything a location's details show; see BusinessLocation.
LOCATION_FIELDS = (
    "name,title,storefrontAddress,phoneNumbers,websiteUri,profile,categories,"
    "openInfo,regularHours,specialHours,metadata"
)
# Hidden until this deployment may call the APIs; see the setting's description.
GOOGLE_BUSINESS_PROFILE_DISABLED = not (
    GOOGLE_OAUTH_IS_CONFIGURED and Config().enable_google_business_profile_blocks
)
# Our own reason for a successful reply we can't read; Google never sends it.
UNREADABLE_REPLY = "UNREADABLE_REPLY"
PREREQUISITES_URL = "https://developers.google.com/my-business/content/prereqs"
_TRUSTED = [ACCOUNTS_API, INFO_API, PERFORMANCE_API, V4_API]
# Reads, and writes that leave the same result however often they are sent.
_SAFE_TO_RESEND = {"GET", "PUT", "PATCH"}
_MAX_PAGES = 20
_FULL_NAME = re.compile(r"^accounts/(\d+)/locations/(\d+)$")
_LOCATION_ID = re.compile(r"^(?:locations/)?(\d+)$")


class BusinessProfileError(Exception):
    """A non-2xx reply from a Business Profile API."""

    def __init__(
        self, status: int, message: str, reason: str = "", *, zero_quota: bool = False
    ):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message
        self.reason = reason
        # Google answers a project it hasn't approved with a quota of 0.
        self.zero_quota = zero_quota


class BusinessProfileInputError(ValueError):
    """An input the blocks can't use, worded for the person who gave it."""


class RawReply(BaseModel):
    status: int
    content: bytes = b""
    reason: str = ""


class LocationRef(BaseModel):
    """A location, with the account that holds it when that is known."""

    account: str = ""
    location: str

    @property
    def full_name(self) -> str:
        """The name the v4 API wants: accounts/{a}/locations/{l}."""
        return f"{self.account}/{self.location}" if self.account else self.location


async def call_business_profile(
    method: str,
    url: str,
    credentials: GoogleCredentials,
    *,
    params: dict[str, Any] | list[tuple[str, Any]] | None = None,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call a Business Profile REST method and return its JSON reply."""
    reply = await _send(method, url, credentials, params=params, body=body)
    if not 200 <= reply.status < 300:
        raise api_error(reply)
    data = loads(reply.content, fallback=None) if reply.content else {}
    if not isinstance(data, dict):
        raise BusinessProfileError(
            reply.status, "the reply isn't a JSON object", UNREADABLE_REPLY
        )
    return data


async def upload_media_bytes(
    resource_name: str, data: bytes, content_type: str, credentials: GoogleCredentials
) -> None:
    """Send a photo's bytes to the upload slot ``media:startUpload`` gave."""
    reply = await _send(
        "POST",
        f"{UPLOAD_API}/{resource_name}",
        credentials,
        params={"upload_type": "media"},
        data=data,
        content_type=content_type,
    )
    if not 200 <= reply.status < 300:
        raise api_error(reply)


async def _send(
    method: str,
    url: str,
    credentials: GoogleCredentials,
    *,
    params: dict[str, Any] | list[tuple[str, Any]] | None = None,
    body: dict[str, Any] | None = None,
    data: bytes | None = None,
    content_type: str = "",
) -> RawReply:
    token = credentials.access_token.get_secret_value()
    headers = {"Authorization": f"Bearer {token}"}
    if content_type:
        headers["Content-Type"] = content_type
    response = await Requests(
        trusted_origins=_TRUSTED,
        raise_for_status=False,
        # A retry sends the request again: a POST that Google carried out before
        # a 5xx would create a second post or photo, so only these are retried.
        retry_max_attempts=2 if method in _SAFE_TO_RESEND else 1,
        retry_max_wait=10,
    ).request(method, url, headers=headers, params=params, json=body, data=data)
    return RawReply(
        status=response.status, content=response.content, reason=response.reason or ""
    )


def api_error(reply: RawReply) -> BusinessProfileError:
    """Read Google's error envelope: ``{"error": {"message", "details"}}``."""
    data = loads(reply.content, fallback=None) if reply.content else None
    error = as_dict(data.get("error")) if isinstance(data, dict) else {}
    details = json_objects(error.get("details"))
    reasons = [d["reason"] for d in details if d.get("reason")]
    violations = [
        v["description"]
        for d in details
        for v in json_objects(d.get("fieldViolations"))
        if v.get("description")
    ]
    message = error.get("message") or reply.reason or "no details"
    if violations:
        message = f"{message} ({'; '.join(violations)})"
    return BusinessProfileError(
        reply.status,
        message,
        reasons[0] if reasons else str(error.get("status") or ""),
        zero_quota=any(
            as_dict(d.get("metadata")).get("quota_limit_value") == "0" for d in details
        ),
    )


def business_profile_error(
    exc: BusinessProfileError, block_name: str, block_id: str
) -> BlockError:
    """Turn a Business Profile API error into a message the user can act on."""
    if exc.status == 400 and not exc.zero_quota:
        return BlockInputError(
            f"Google rejected the request: {exc.message}", block_name, block_id
        )
    return BlockExecutionError(_error_message(exc), block_name, block_id)


def _error_message(exc: BusinessProfileError) -> str:
    if exc.reason == UNREADABLE_REPLY:
        return f"Google sent a reply that couldn't be read ({exc}). Try again."
    if exc.zero_quota or exc.reason == "SERVICE_DISABLED":
        return (
            "Google hasn't given this AutoGPT installation access to the Business "
            "Profile APIs yet, so its Google Cloud project has no quota for them. "
            f"Whoever runs it has to ask Google for access: {PREREQUISITES_URL}"
        )
    if exc.reason == "ACCESS_TOKEN_SCOPE_INSUFFICIENT":
        return (
            "Your Google connection doesn't include Business Profile access. "
            "Connect Google again and allow it to manage your Business Profile."
        )
    if exc.status == 401:
        return "Google didn't accept the sign-in. Connect your Google account again."
    if exc.status == 403:
        return (
            f"Google won't let this account do that: {exc.message}. Only an owner "
            "or manager of the Business Profile can."
        )
    if exc.status == 404:
        return (
            f"Google couldn't find it: {exc.message}. List your locations with "
            "List Google Business Profile Locations and use one of those."
        )
    if exc.status == 429:
        return f"Google's Business Profile rate limit was reached. Try again in a minute. ({exc.message})"
    return f"Google Business Profile error {exc.status}: {exc.message}"


async def resolve_location(
    credentials: GoogleCredentials, value: str, *, need_account: bool
) -> LocationRef:
    """The location a block acts on. Blank means the only one the user manages.

    The v1 APIs name a location ``locations/{id}``; the v4 API (reviews, posts,
    photos) also needs the account that holds it, which is looked up when the
    value doesn't carry it.
    """
    value = value.strip()
    if match := _FULL_NAME.match(value):
        return LocationRef(
            account=f"accounts/{match[1]}", location=f"locations/{match[2]}"
        )
    match = _LOCATION_ID.match(value)
    if value and not match:
        raise BusinessProfileInputError(
            f"{value!r} isn't a Business Profile location. Use one from List "
            "Google Business Profile Locations, such as accounts/123/locations/456."
        )
    if match and not need_account:
        return LocationRef(location=f"locations/{match[1]}")
    known = await list_locations(credentials, read_mask="name,title")
    if match:
        return _find_location(known, f"locations/{match[1]}")
    return _only_location(known)


async def list_locations(
    credentials: GoogleCredentials, *, read_mask: str = LOCATION_FIELDS
) -> list[tuple[str, dict[str, Any]]]:
    """Every location the user can manage, each with the account it was listed under."""
    accounts = await _pages(
        f"{ACCOUNTS_API}/accounts", credentials, {"pageSize": 20}, "accounts"
    )
    found: dict[str, tuple[str, dict[str, Any]]] = {}
    for account in [a["name"] for a in accounts if a.get("name")]:
        locations = await _pages(
            f"{INFO_API}/{account}/locations",
            credentials,
            {"readMask": read_mask, "pageSize": 100},
            "locations",
        )
        for location in locations:
            found.setdefault(str(location.get("name", "")), (account, location))
    return list(found.values())


async def _pages(
    url: str, credentials: GoogleCredentials, params: dict[str, Any], key: str
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    token = ""
    for _ in range(_MAX_PAGES):
        page_params = {**params, "pageToken": token} if token else params
        reply = await call_business_profile("GET", url, credentials, params=page_params)
        items += json_objects(reply.get(key))
        token = str(reply.get("nextPageToken") or "")
        if not token:
            return items
    raise BusinessProfileInputError(
        f"This Google account has more {key} than the Business Profile blocks read "
        f"({_MAX_PAGES} pages). Name the location you want, as accounts/…/locations/…."
    )


def _find_location(
    known: list[tuple[str, dict[str, Any]]], location: str
) -> LocationRef:
    for account, raw in known:
        if raw.get("name") == location:
            return LocationRef(account=account, location=location)
    raise BusinessProfileInputError(
        f"None of the Business Profiles this Google account manages is {location}."
    )


def _only_location(known: list[tuple[str, dict[str, Any]]]) -> LocationRef:
    if not known:
        raise BusinessProfileInputError(
            "This Google account doesn't manage any Business Profile. Connect the "
            "Google account that owns or manages the business on Google."
        )
    if len(known) > 1:
        listed = ", ".join(
            f"{raw.get('title') or 'untitled'} ({account}/{raw.get('name')})"
            for account, raw in known[:10]
        )
        raise BusinessProfileInputError(
            f"This Google account manages {len(known)} Business Profiles, so say "
            f"which one in the location input: {listed}"
        )
    account, raw = known[0]
    return LocationRef(account=account, location=str(raw.get("name", "")))


def json_objects(value: Any) -> list[dict[str, Any]]:
    """The objects in a reply's list field; Google leaves an empty list out."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def as_dict(value: Any) -> dict[str, Any]:
    """A reply field read as an object; anything else reads as empty."""
    return value if isinstance(value, dict) else {}
