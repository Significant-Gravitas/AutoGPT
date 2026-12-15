"""Which location a block acts on, and what Google's refusals tell the user."""

import json

import pytest

from backend.blocks.google._auth import TEST_CREDENTIALS
from backend.blocks.google._business_profile_api import (
    ACCOUNTS_API,
    INFO_API,
    BusinessProfileInputError,
    RawReply,
    call_business_profile,
    resolve_location,
)
from backend.blocks.google.business_profile_locations import (
    GoogleBusinessProfileListLocationsBlock,
)
from backend.blocks.google.conftest import FakeGoogle
from backend.util.exceptions import BlockExecutionError, BlockInputError

_ACCOUNTS = f"{ACCOUNTS_API}/accounts"


def _accounts(*names: str) -> dict:
    return {"accounts": [{"name": name} for name in names]}


def _locations(*ids: str) -> dict:
    return {
        "locations": [{"name": f"locations/{i}", "title": f"Shop {i}"} for i in ids]
    }


def _error(status: int, message: str, **detail) -> RawReply:
    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", **detail}]
    body = {"error": {"code": status, "message": message, "details": details}}
    return RawReply(status=status, content=json.dumps(body).encode())


async def test_a_blank_location_means_the_only_one(fake_google: FakeGoogle):
    fake_google.routes[("GET", _ACCOUNTS)] = _accounts("accounts/1")
    fake_google.routes[("GET", f"{INFO_API}/accounts/1/locations")] = _locations("7")
    ref = await resolve_location(TEST_CREDENTIALS, " ", need_account=True)
    assert ref.full_name == "accounts/1/locations/7"


async def test_a_blank_location_is_refused_when_there_are_several(
    fake_google: FakeGoogle,
):
    fake_google.routes[("GET", _ACCOUNTS)] = _accounts("accounts/1", "accounts/2")
    fake_google.routes[("GET", f"{INFO_API}/accounts/1/locations")] = _locations("7")
    fake_google.routes[("GET", f"{INFO_API}/accounts/2/locations")] = _locations("8")
    with pytest.raises(BusinessProfileInputError) as refused:
        await resolve_location(TEST_CREDENTIALS, "", need_account=False)
    assert "manages 2 Business Profiles" in str(refused.value)
    assert "Shop 7 (accounts/1/locations/7)" in str(refused.value)
    assert "Shop 8 (accounts/2/locations/8)" in str(refused.value)


async def test_a_bare_location_finds_its_account_only_when_needed(
    fake_google: FakeGoogle,
):
    fake_google.routes[("GET", _ACCOUNTS)] = _accounts("accounts/1", "accounts/2")
    fake_google.routes[("GET", f"{INFO_API}/accounts/1/locations")] = _locations("7")
    fake_google.routes[("GET", f"{INFO_API}/accounts/2/locations")] = _locations("8")

    v1 = await resolve_location(TEST_CREDENTIALS, "8", need_account=False)
    assert (v1.full_name, fake_google.calls) == ("locations/8", [])

    v4 = await resolve_location(TEST_CREDENTIALS, "locations/8", need_account=True)
    assert v4.full_name == "accounts/2/locations/8"


@pytest.mark.parametrize("value", ["https://maps.google.com/x", "accounts/1"])
async def test_refuses_what_isnt_a_location(fake_google: FakeGoogle, value: str):
    with pytest.raises(
        BusinessProfileInputError, match="isn't a Business Profile location"
    ):
        await resolve_location(TEST_CREDENTIALS, value, need_account=True)
    assert fake_google.calls == []


async def test_lists_every_page_of_every_account_once(fake_google: FakeGoogle, run):
    fake_google.routes[("GET", _ACCOUNTS)] = [
        {**_accounts("accounts/1"), "nextPageToken": "a2"},
        _accounts("accounts/2"),
    ]
    fake_google.routes[("GET", f"{INFO_API}/accounts/1/locations")] = [
        {**_locations("7"), "nextPageToken": "p2"},
        _locations("8"),
    ]
    # A location group lists a location its owner's account listed too.
    fake_google.routes[("GET", f"{INFO_API}/accounts/2/locations")] = _locations(
        "8", "9"
    )
    outputs = await run(GoogleBusinessProfileListLocationsBlock())
    assert [loc.location for loc in outputs["locations"][0]] == [
        "accounts/1/locations/7",
        "accounts/1/locations/8",
        "accounts/2/locations/9",
    ]
    pages = fake_google.sent("GET", f"{INFO_API}/accounts/1/locations")
    assert pages[1]["params"]["pageToken"] == "p2"


@pytest.mark.parametrize(
    "reply, error, message",
    [
        (
            _error(
                429,
                "Quota exceeded",
                reason="RATE_LIMIT_EXCEEDED",
                metadata={"quota_limit_value": "0"},
            ),
            BlockExecutionError,
            "hasn't given this AutoGPT installation access",
        ),
        (
            _error(
                403, "Insufficient scopes", reason="ACCESS_TOKEN_SCOPE_INSUFFICIENT"
            ),
            BlockExecutionError,
            "doesn't include Business Profile access",
        ),
        (
            _error(403, "The caller does not have permission", reason="PERMISSION"),
            BlockExecutionError,
            "Only an owner or manager",
        ),
        (
            _error(429, "Too many requests", reason="RATE_LIMIT_EXCEEDED"),
            BlockExecutionError,
            "Try again in a minute",
        ),
        (
            RawReply(status=200, content=b"<html>proxy</html>"),
            BlockExecutionError,
            "couldn't be read",
        ),
    ],
)
async def test_tells_the_user_what_google_refused(
    fake_google: FakeGoogle, run, reply: RawReply, error: type, message: str
):
    fake_google.routes[("GET", _ACCOUNTS)] = reply
    with pytest.raises(error, match=message):
        await run(GoogleBusinessProfileListLocationsBlock())


async def test_a_rejected_field_is_the_users_to_fix(fake_google: FakeGoogle, run):
    body = {
        "error": {
            "code": 400,
            "message": "Request contains an invalid argument.",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.BadRequest",
                    "fieldViolations": [
                        {"field": "website_uri", "description": "Invalid website."}
                    ],
                }
            ],
        }
    }
    fake_google.routes[("GET", _ACCOUNTS)] = RawReply(
        status=400, content=json.dumps(body).encode()
    )
    with pytest.raises(
        BlockInputError, match=r"invalid argument\. \(Invalid website\.\)"
    ):
        await run(GoogleBusinessProfileListLocationsBlock())


class _Reply:
    status = 200
    content = b"{}"
    reason = "OK"


async def test_sends_the_users_token_to_google_only(monkeypatch: pytest.MonkeyPatch):
    sent: dict = {}

    class _Client:
        def __init__(self, **kwargs):
            sent["trusted"] = kwargs["trusted_origins"]

        async def request(self, method, url, *, headers, **kwargs):
            sent["headers"] = headers
            return _Reply()

    monkeypatch.setattr("backend.blocks.google._business_profile_api.Requests", _Client)
    await call_business_profile("GET", _ACCOUNTS, TEST_CREDENTIALS)
    assert sent["headers"] == {"Authorization": "Bearer mock-google-access-token"}
    assert sent["trusted"] == [
        ACCOUNTS_API,
        INFO_API,
        "https://businessprofileperformance.googleapis.com/v1",
        "https://mybusiness.googleapis.com/v4",
    ]


@pytest.mark.parametrize(
    "method, attempts", [("GET", 2), ("PATCH", 2), ("PUT", 2), ("POST", 1)]
)
async def test_never_sends_a_create_twice(
    monkeypatch: pytest.MonkeyPatch, method: str, attempts: int
):
    # A POST Google carried out before a 502 would post a second time.
    sent: dict = {}

    class _Client:
        def __init__(self, **kwargs):
            sent["attempts"] = kwargs["retry_max_attempts"]

        async def request(self, method, url, **kwargs):
            return _Reply()

    monkeypatch.setattr("backend.blocks.google._business_profile_api.Requests", _Client)
    await call_business_profile(method, _ACCOUNTS, TEST_CREDENTIALS)
    assert sent["attempts"] == attempts


def _endless(key: str, item: dict, pages_before_last: int | None = None):
    """A list Google keeps paging, or ends after ``pages_before_last`` pages."""
    served: list[int] = []

    def reply(params: dict) -> dict:
        served.append(1)
        more = pages_before_last is None or len(served) <= pages_before_last
        return {key: [item], **({"nextPageToken": "more"} if more else {})}

    return reply


@pytest.mark.parametrize("key", ["accounts", "locations"])
async def test_says_so_when_google_has_more_pages_than_it_reads(
    fake_google: FakeGoogle, run, key: str
):
    if key == "accounts":
        fake_google.routes[("GET", _ACCOUNTS)] = _endless(key, {"name": "accounts/1"})
    else:
        fake_google.routes[("GET", _ACCOUNTS)] = _accounts("accounts/1")
    fake_google.routes[("GET", f"{INFO_API}/accounts/1/locations")] = _endless(
        "locations", {"name": "locations/7", "title": "Shop 7"}
    )
    with pytest.raises(BlockInputError, match=f"more {key} than the Business Profile"):
        await run(GoogleBusinessProfileListLocationsBlock())


async def test_reads_up_to_the_last_page_it_allows(fake_google: FakeGoogle, run):
    fake_google.routes[("GET", _ACCOUNTS)] = _accounts("accounts/1")
    fake_google.routes[("GET", f"{INFO_API}/accounts/1/locations")] = _endless(
        "locations", {"name": "locations/7", "title": "Shop 7"}, pages_before_last=19
    )
    outputs = await run(GoogleBusinessProfileListLocationsBlock())
    assert len(fake_google.sent("GET", f"{INFO_API}/accounts/1/locations")) == 20
    assert [loc.location for loc in outputs["locations"][0]] == [
        "accounts/1/locations/7"
    ]
