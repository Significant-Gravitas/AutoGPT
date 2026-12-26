"""Fetching a metadata document from whatever URL the person starting a
sign-in names: what the fetch trusts, which answers are used, which refuse,
and which mean only that the host is down."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from backend.api.features import oauth_client_metadata
from backend.api.features.oauth_client_metadata import (
    ClientMetadataError,
    DocumentUnreachable,
)
from backend.api.features.oauth_client_metadata_test_helpers import (
    CLIENT_ID,
    metadata_document,
)
from backend.util.request import BlockedHostError, UnresolvableHostError
from backend.util.request_test_helpers import resolve_names


@pytest.mark.asyncio
async def test_a_fetch_that_outlasts_its_time_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
):
    """Requests' own timeout doesn't cover looking the host up, so the whole
    fetch has one, and a stored copy can stand in when it runs out."""

    class _SlowRequests(_FakeRequests):
        async def get(self, url: str, **kwargs: Any) -> SimpleNamespace:
            await asyncio.sleep(30)
            return self.response

    fake = _SlowRequests(_response(200, metadata_document().model_dump_json().encode()))
    monkeypatch.setattr(oauth_client_metadata, "Requests", fake)
    monkeypatch.setattr(oauth_client_metadata, "FETCH_TIMEOUT_SECONDS", 0.05)

    with pytest.raises(DocumentUnreachable):
        await oauth_client_metadata._fetch(CLIENT_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_id",
    ["https://127.0.0.1/client.json", "https://localhost/client.json"],
)
async def test_a_document_on_a_private_address_is_never_fetched(client_id: str):
    """The URL comes from whoever starts a sign-in, so this server must not
    reach its own network for them."""
    with pytest.raises(ClientMetadataError) as error:
        await oauth_client_metadata._fetch(client_id)

    # Refused by the address check, not by a connection that failed.
    assert isinstance(error.value.__cause__, BlockedHostError)
    assert not isinstance(error.value, DocumentUnreachable)


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["intranet.example", "typo.example"])
async def test_a_refused_host_reads_as_one_that_does_not_exist(
    monkeypatch: pytest.MonkeyPatch, host: str
):
    resolve_names(monkeypatch, {"intranet.example": "10.0.0.7"})

    with pytest.raises(ClientMetadataError) as error:
        await oauth_client_metadata._fetch(f"https://{host}/client.json")

    assert str(error.value) == "the client's metadata document couldn't be fetched"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, failure, unreachable",
    [
        (503, None, True),
        (429, None, True),
        (408, None, True),
        # Often a firewall turning this server's address away.
        (401, None, True),
        (403, None, True),
        (200, TimeoutError(), True),
        (200, UnresolvableHostError("Unable to resolve IP address"), True),
        (404, None, False),
        (200, ValueError("the document is larger than 10000 bytes"), False),
    ],
)
async def test_only_a_host_that_failed_to_answer_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    failure: Optional[Exception],
    unreachable: bool,
):
    """A timeout or a server error may pass; a refusal, or an answer this
    server won't read, means the document can't be used."""
    fake = _FakeRequests(_response(status, b"{}"), failure=failure)
    monkeypatch.setattr(oauth_client_metadata, "Requests", fake)

    with pytest.raises(ClientMetadataError) as error:
        await oauth_client_metadata._fetch(CLIENT_ID)

    assert isinstance(error.value, DocumentUnreachable) is unreachable


@pytest.mark.asyncio
async def test_the_fetch_trusts_no_host_and_follows_no_redirect(
    monkeypatch: pytest.MonkeyPatch,
):
    # A valid document, so only the status refuses it.
    body = metadata_document().model_dump_json().encode()
    fake = _FakeRequests(
        _response(302, body, {"Location": "https://elsewhere.example"})
    )
    monkeypatch.setattr(oauth_client_metadata, "Requests", fake)

    with pytest.raises(ClientMetadataError):
        await oauth_client_metadata._fetch(CLIENT_ID)

    assert fake.built["trusted_origins"] == []
    assert fake.calls[0][1]["allow_redirects"] is False
    # A long body is cut, not refused, so an error page still shows its status.
    assert (
        fake.calls[0][1]["max_body_bytes"] == oauth_client_metadata.MAX_DOCUMENT_BYTES
    )
    assert fake.built["max_response_bytes"] > oauth_client_metadata.MAX_DOCUMENT_BYTES


@pytest.mark.asyncio
async def test_a_long_error_page_still_shows_the_host_is_down(
    monkeypatch: pytest.MonkeyPatch,
):
    """A maintenance page over the size limit is cut, and its 503 still lets
    a stored copy stand in."""
    page = b"x" * (oauth_client_metadata.MAX_DOCUMENT_BYTES + 1)
    monkeypatch.setattr(
        oauth_client_metadata, "Requests", _FakeRequests(_response(503, page))
    )

    with pytest.raises(DocumentUnreachable):
        await oauth_client_metadata._fetch(CLIENT_ID)


@pytest.mark.asyncio
async def test_a_document_over_the_size_limit_is_refused(
    monkeypatch: pytest.MonkeyPatch,
):
    body = b"x" * (oauth_client_metadata.MAX_DOCUMENT_BYTES + 1)
    monkeypatch.setattr(
        oauth_client_metadata, "Requests", _FakeRequests(_response(200, body))
    )

    with pytest.raises(ClientMetadataError, match="larger than") as error:
        await oauth_client_metadata._fetch(CLIENT_ID)

    assert not isinstance(error.value, DocumentUnreachable)


@pytest.mark.asyncio
async def test_a_fetched_document_comes_with_how_long_to_reuse_it(
    monkeypatch: pytest.MonkeyPatch,
):
    body = metadata_document(client_name="Agents").model_dump_json().encode()
    fake = _FakeRequests(_response(200, body, {"Cache-Control": "max-age=900"}))
    monkeypatch.setattr(oauth_client_metadata, "Requests", fake)

    document, seconds = await oauth_client_metadata._fetch(CLIENT_ID)

    assert document.client_name == "Agents"
    assert seconds == 900


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body", [b"not json", json.dumps({"client_id": CLIENT_ID}).encode()]
)
async def test_a_document_that_isnt_one_is_refused(
    monkeypatch: pytest.MonkeyPatch, body: bytes
):
    monkeypatch.setattr(
        oauth_client_metadata, "Requests", _FakeRequests(_response(200, body))
    )

    with pytest.raises(ClientMetadataError):
        await oauth_client_metadata._fetch(CLIENT_ID)


@pytest.mark.parametrize(
    "cache_control, seconds",
    [
        ("max-age=900", 900),
        ("", 300),
        ("no-store", 300),
        ("max-age=10", 300),
        ("public, max-age=999999999", 86_400),
    ],
)
def test_a_document_is_reused_for_its_max_age_within_bounds(
    cache_control: str, seconds: int
):
    assert oauth_client_metadata._cache_seconds(cache_control) == seconds


def _response(
    status: int, content: bytes, headers: Optional[dict[str, str]] = None
) -> SimpleNamespace:
    return SimpleNamespace(status=status, content=content, headers=headers or {})


class _FakeRequests:
    """Stands in for the SSRF-checked client: records how it was made and used."""

    def __init__(
        self, response: SimpleNamespace, failure: Optional[Exception] = None
    ) -> None:
        self.response = response
        self.failure = failure
        self.built: dict[str, Any] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, **kwargs: Any) -> "_FakeRequests":
        self.built = kwargs
        return self

    async def get(self, url: str, **kwargs: Any) -> SimpleNamespace:
        self.calls.append((url, kwargs))
        if self.failure:
            raise self.failure
        return self.response
