"""Preview links must not expose credentials or authorize other users."""

from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import pytest
from cryptography.fernet import Fernet

from backend.util.desktop_preview import (
    create_preview_link,
    resolve_preview_link,
    stream_is_current,
)
from backend.util.encryption import JSONCryptor


@pytest.fixture
def cryptor():
    cryptor = JSONCryptor(Fernet.generate_key().decode())
    with patch("backend.util.desktop_preview.JSONCryptor", return_value=cryptor):
        yield cryptor


def test_preview_link_hides_credentials_and_requires_owner(cryptor):
    desktop_url = "https://6080-sandbox.e2b.app/vnc.html?password=private"
    link = create_preview_link("owner", desktop_url)
    assert "password" not in link
    assert "private" not in link
    # Origin-relative, so it works on any origin the owner is signed in to.
    assert link.startswith("/api/proxy/api/desktop-preview?")
    assert not link.startswith("//")
    assert urlsplit(link).netloc == ""
    token = parse_qs(urlsplit(link).query)["token"][0]
    preview = resolve_preview_link("owner", token)
    assert preview is not None and preview.url == desktop_url
    assert resolve_preview_link("other-user", token) is None
    assert resolve_preview_link("", token) is None
    assert resolve_preview_link("owner", token[:-10]) is None


def test_preview_link_requires_user(cryptor):
    with pytest.raises(ValueError, match="authenticated user"):
        create_preview_link("", "https://preview.example")


@pytest.mark.parametrize(
    "data",
    [
        {"user_id": "owner", "url": "https://preview.example", "purpose": "other"},
        {"user_id": "owner"},
    ],
)
def test_invalid_payload_rejected(cryptor, data):
    assert resolve_preview_link("owner", cryptor.encrypt(data)) is None


def test_expired_preview_rejected(cryptor):
    token = cryptor.fernet.encrypt_at_time(
        b'{"purpose":"e2b-desktop-preview","user_id":"owner","url":"https://preview.example"}',
        current_time=0,
    ).decode()
    assert resolve_preview_link("owner", token) is None


def _token(link: str) -> str:
    return parse_qs(urlsplit(link).query)["token"][0]


def _redis_holding(value):
    redis = MagicMock()
    redis.get = AsyncMock(return_value=value)
    return patch(
        "backend.util.desktop_preview.get_redis_async",
        AsyncMock(return_value=redis),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored, current",
    [
        # The stream this link was issued for is still the one served.
        (b"pw-1", True),
        ("pw-1", True),
        # The turn-end pause stopped it and left an empty marker.
        (b"", False),
        # The password expired with the box's running time, or was dropped.
        (None, False),
        # A later open restarted the stream under another password.
        (b"pw-2", False),
    ],
)
async def test_a_link_follows_only_its_own_stream(cryptor, stored, current):
    link = create_preview_link(
        "owner",
        "https://6080-sandbox.e2b.app/vnc.html?password=pw-1",
        stream_key="copilot:e2b:sandbox:s1:stream",
        password="pw-1",
    )
    assert "pw-1" not in link
    preview = resolve_preview_link("owner", _token(link))
    assert preview is not None
    with _redis_holding(stored):
        assert await stream_is_current(preview) is current


@pytest.mark.asyncio
async def test_a_link_from_before_streams_were_named_is_taken_as_current(cryptor):
    preview = resolve_preview_link(
        "owner", _token(create_preview_link("owner", "https://preview.example"))
    )
    assert preview is not None
    with _redis_holding(None) as redis:
        assert await stream_is_current(preview) is True
    redis.assert_not_called()


@pytest.mark.asyncio
async def test_an_unreadable_stream_state_counts_as_stopped(cryptor):
    """A Redis outage sends the viewer to the screen-off page, not an error."""
    preview = resolve_preview_link(
        "owner",
        _token(
            create_preview_link(
                "owner",
                "https://6080-sandbox.e2b.app/vnc.html?password=pw-1",
                stream_key="copilot:e2b:sandbox:s1:stream",
                password="pw-1",
            )
        ),
    )
    assert preview is not None
    with patch(
        "backend.util.desktop_preview.get_redis_async",
        AsyncMock(side_effect=ConnectionError("redis down")),
    ):
        assert await stream_is_current(preview) is False
