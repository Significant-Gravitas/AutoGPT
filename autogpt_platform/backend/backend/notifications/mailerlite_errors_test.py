"""A refused MailerLite call says why, and never names anyone.

The error message is logged and repeated in the dead-letter log line, so it
carries MailerLite's own explanation (a status alone hid the cause of a month
of 413s on dev) but no address, not even one MailerLite echoes back.
"""

import json
import time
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
            mailerlite_trial_group_id="grp_trial",
        ),
        secrets=SimpleNamespace(mailerlite_api_token="token"),
    )
    monkeypatch.setattr(mailerlite, "settings", fake)
    monkeypatch.setattr(mailerlite, "_fields_ready", True)


def _response(status: int, body: bytes = b"") -> MagicMock:
    response = MagicMock(status=status, content=body)
    response.json.return_value = json.loads(body) if body.startswith(b"{") else {}
    return response


def _refusing(status: int, body: bytes) -> MagicMock:
    """MailerLite refusing every call with `body`."""
    client = MagicMock()
    for method in ("get", "post", "put", "delete"):
        setattr(client, method, AsyncMock(return_value=_response(status, body)))
    return client


async def _refusal(client: MagicMock, call) -> str:
    with (
        patch.object(mailerlite, "_client", return_value=client),
        patch.object(mailerlite, "_erasure_client", return_value=client),
    ):
        with pytest.raises(mailerlite.MailerLiteError) as raised:
            await call()
    return str(raised.value)


def _write_fields():
    return mailerlite.update_fields(EMAIL, FIELDS)


@pytest.mark.asyncio
async def test_a_refused_write_carries_mailerlites_explanation_without_the_address():
    body = {
        "message": "The given data was invalid.",
        "errors": {"email": [f"{EMAIL.upper()} is over the subscriber limit."]},
        "data": {"email": EMAIL, "fields": {"role_other": "typed by them"}},
    }
    message = await _refusal(_refusing(413, json.dumps(body).encode()), _write_fields)

    sent = {"email": EMAIL, "fields": {SubscriberField.STATUS.value: "trial"}}
    assert message == (
        f"MailerLite field update for subscriber {mailerlite.pseudonym(EMAIL)} "
        f"({len(json.dumps(sent).encode())}-byte request) failed with 413: "
        "The given data was invalid. | email: <email> is over the subscriber limit."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "echoed",
    [
        "sam%40example.com",
        "SAM%40EXAMPLE.COM",
        "sam\\u0040example.com",
        "sam&#64;example.com",
        "sam&#x40;example.com",
        "sam&#064;example.com",
        "sam&commat;example.com",
        "sam%2540example.com",
        "sam＠example.com",
        "other.person@example.org",
        "mailto:sam@example.com",
    ],
)
async def test_an_address_in_any_form_is_scrubbed(echoed):
    page = f"<html><body>Not found: /api/subscribers/{echoed}</body></html>"
    message = await _refusal(_refusing(413, page.encode()), _write_fields)

    assert "<email>" in message
    assert "example" not in message.lower()


@pytest.mark.asyncio
async def test_json_without_a_message_or_errors_says_nothing_of_its_contents():
    body = {"data": {"fields": {"role_other": "typed by them"}}}
    message = await _refusal(_refusing(422, json.dumps(body).encode()), _write_fields)

    assert message.endswith("failed with 422")


@pytest.mark.asyncio
async def test_a_long_page_is_cut_short_and_an_address_cut_in_half_is_dropped():
    # The scan stops after "sam"; the spaces collapse, so a kept "sam" shows.
    page = " " * 1997 + "sam@example.com is over the limit"
    message = await _refusal(_refusing(413, page.encode()), _write_fields)

    assert "sam" not in message
    assert message.endswith("failed with 413: …")


@pytest.mark.asyncio
async def test_a_huge_body_without_an_at_sign_is_scrubbed_quickly():
    # Scrubbing takes well under a millisecond; a backtracking address regex
    # took seconds on a fraction of this, so the bound has a wide margin.
    page = ("A" * 200_000).encode()
    started = time.monotonic()
    await _refusal(_refusing(413, page), _write_fields)

    assert time.monotonic() - started < 5


@pytest.mark.asyncio
async def test_errors_given_as_a_list_are_kept():
    body = {"message": "Refused.", "errors": ["Over the limit.", "Try later."]}
    message = await _refusal(_refusing(413, json.dumps(body).encode()), _write_fields)

    assert message.endswith("failed with 413: Refused. | Over the limit.; Try later.")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        b"[" * 100_000 + b'{"role_other": "typed by them"}' + b"]" * 100_000,
        b'{"data": {"role_other": "typed by them"}, "n": ' + b"9" * 5_000 + b"}",
    ],
    ids=["too deep", "huge number"],
)
async def test_json_python_will_not_read_says_nothing_of_its_contents(body):
    client = MagicMock()
    client.post = AsyncMock(return_value=MagicMock(status=413, content=body))
    message = await _refusal(client, _write_fields)

    assert message.endswith("failed with 413")


@pytest.mark.asyncio
async def test_an_empty_body_leaves_the_status():
    message = await _refusal(_refusing(413, b""), _write_fields)

    assert message.endswith("failed with 413")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call, found, action",
    [
        (lambda: mailerlite.record_signup(EMAIL, FIELDS), False, "Looking up"),
        (lambda: mailerlite.forget_subscriber(EMAIL), True, "Forgetting"),
        (lambda: mailerlite.remove_from_trial(EMAIL), True, "Removing"),
        (lambda: mailerlite.unsubscribe(EMAIL), True, "Unsubscribing"),
        (lambda: mailerlite.add_to_trial(EMAIL), False, "MailerLite trial group"),
        (lambda: mailerlite.read_fields(), False, "Reading"),
    ],
    ids=["lookup", "forget", "removal", "unsubscribe", "group add", "fields read"],
)
async def test_every_refused_call_says_why(call, found, action):
    body = json.dumps({"message": f"Server Error for {EMAIL}"}).encode()
    client = _refusing(500, body)
    if found:
        held = b'{"data": {"id": "ml_1", "status": "active"}}'
        client.get = AsyncMock(return_value=_response(200, held))
    message = await _refusal(client, call)

    assert message.startswith(action)
    assert message.endswith("failed with 500: Server Error for <email>")
