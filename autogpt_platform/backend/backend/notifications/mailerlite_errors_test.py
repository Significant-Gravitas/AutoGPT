"""A refused MailerLite call says why, and never names anyone.

The error message is logged and repeated in the dead-letter log line, so it
carries MailerLite's own explanation (a status alone hid the cause of a month
of 413s on dev) but no address, not even one MailerLite echoes back.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.data.notifications import SubscriberField
from backend.notifications import mailerlite

EMAIL = "sam@example.com"
FIELDS = {SubscriberField.STATUS: "trial"}


@pytest.fixture(autouse=True)
def mailerlite_configured(monkeypatch):
    fake = SimpleNamespace(
        config=SimpleNamespace(
            mailerlite_checkout_group_id="grp_checkout",
            mailerlite_changelog_group_id="grp_changelog",
            mailerlite_trial_group_id="",
        ),
        secrets=SimpleNamespace(mailerlite_api_token="token"),
    )
    monkeypatch.setattr(mailerlite, "settings", fake)
    monkeypatch.setattr(mailerlite, "_fields_ready", True)


def _client(status: int, body: bytes) -> MagicMock:
    client = MagicMock()
    refused = MagicMock(status=status, content=body)
    client.get = AsyncMock(return_value=refused)
    client.post = AsyncMock(return_value=refused)
    return client


async def _write_fields(client: MagicMock) -> str:
    with patch.object(mailerlite, "_client", return_value=client):
        with pytest.raises(mailerlite.MailerLiteError) as raised:
            await mailerlite.update_fields(EMAIL, FIELDS)
    return str(raised.value)


@pytest.mark.asyncio
async def test_a_refused_write_carries_mailerlites_explanation_without_the_address():
    body = {
        "message": "The given data was invalid.",
        "errors": {"email": [f"{EMAIL} is over the subscriber limit."]},
        "data": {"email": EMAIL},
    }
    message = await _write_fields(_client(413, json.dumps(body).encode()))

    assert "MailerLite field update for subscriber" in message
    assert mailerlite.pseudonym(EMAIL) in message
    assert "failed with 413" in message
    assert "The given data was invalid." in message
    assert "is over the subscriber limit." in message
    assert "-byte request" in message
    assert "<email>" in message
    assert EMAIL not in message
    # Only MailerLite's message and errors are kept, not the echoed record.
    assert '"data"' not in message


@pytest.mark.asyncio
async def test_a_body_that_is_not_mailerlite_json_is_kept_short_and_scrubbed():
    page = (
        f"<html><body><h1>413 Request Entity Too Large</h1>"
        f"<p>for {EMAIL}</p>{'x' * 1000}</body></html>"
    )
    message = await _write_fields(_client(413, page.encode()))

    assert "413 Request Entity Too Large" in message
    assert EMAIL not in message
    assert len(message) < 500
    assert message.endswith("…")


@pytest.mark.asyncio
async def test_an_empty_body_leaves_the_status():
    message = await _write_fields(_client(413, b""))

    assert message.endswith("failed with 413")


@pytest.mark.asyncio
async def test_a_refused_lookup_says_why_too():
    client = _client(500, b'{"message": "Server Error"}')
    with patch.object(mailerlite, "_client", return_value=client):
        with pytest.raises(mailerlite.MailerLiteError) as raised:
            await mailerlite.record_signup(EMAIL, FIELDS)

    assert "failed with 500" in str(raised.value)
    assert "Server Error" in str(raised.value)
    assert EMAIL not in str(raised.value)
