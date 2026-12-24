import os
import re
from datetime import UTC, datetime
from html import unescape
from unittest.mock import MagicMock

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth import config as auth_config
from autogpt_libs.auth.config import Settings as AuthSettings
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from pytest_mock import MockerFixture

from backend.api.features.auth_email import routes as auth_email_routes
from backend.api.rest_api import app as rest_app
from backend.api.utils import rate_limit
from backend.notifications.renderer import build_urls
from backend.util.exceptions import EmailUndeliverableError

app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
# Mirror the prefix rest_api.py mounts it under, so these tests exercise the
# same paths the service actually serves.
app.include_router(auth_email_routes.auth_email_router, prefix="/api/auth/email")
client = fastapi.testclient.TestClient(app, raise_server_exceptions=False)

VALID_BODY = {
    "type": "reset_password",
    "to": "user@example.com",
    "url": "https://platform.agpt.co/reset-password?token=abc",
}


class _FrozenDatetime(datetime):
    """Mid-minute, so a test's sends can't straddle a limit window."""

    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 1, 1, 12, 0, 30, tzinfo=UTC)


@pytest.fixture
def redis_server(monkeypatch) -> FakeServer:
    """The send limits count in an in-memory Redis of each test's own, at a
    fixed time. TestClient runs each request on a new event loop, so each call
    gets its own client onto the shared server."""
    server = FakeServer()

    async def get_redis():
        return FakeRedis(server=server)

    monkeypatch.setattr(rate_limit, "get_redis_async", get_redis)
    monkeypatch.setattr(rate_limit, "datetime", _FrozenDatetime)
    return server


@pytest.fixture
def send_mock(monkeypatch, redis_server):
    """Bypass service-token auth (covered by autogpt_libs service_test) and
    capture the send forwarded to the notification service."""
    app.dependency_overrides[auth_email_routes.requires_auth_email_service] = (
        lambda: None
    )
    monkeypatch.setattr(
        auth_email_routes.settings.config,
        "frontend_base_url",
        "https://platform.agpt.co",
    )
    # Deterministic: no extra trusted origins unless a test sets them.
    monkeypatch.setattr(
        auth_email_routes.settings.config, "trusted_frontend_origins", []
    )
    mock = MagicMock()
    monkeypatch.setattr(
        auth_email_routes,
        "get_notification_manager_client",
        lambda: MagicMock(send_email_or_raise=mock),
    )
    yield mock
    app.dependency_overrides.clear()


def _post(body=None):
    return client.post("/api/auth/email/send", json=body or VALID_BODY)


def test_valid_request_sends_and_returns_204(send_mock):
    res = _post()
    assert res.status_code == 204
    send_mock.assert_called_once()
    to, subject, body, text = send_mock.call_args.args
    assert to == "user@example.com"
    assert "Reset your AutoGPT Platform password" == subject
    assert VALID_BODY["url"] in body
    assert VALID_BODY["url"] in text


def test_an_undeliverable_address_answers_422_and_logs_the_type_not_the_address(
    send_mock, caplog
):
    send_mock.side_effect = EmailUndeliverableError(
        "Postmark refused the recipient (error 406)"
    )

    res = _post()

    assert res.status_code == 422
    assert res.json() == {"detail": "email_undeliverable"}
    assert "Mail provider won't deliver reset_password auth email" in caplog.text
    assert VALID_BODY["to"] not in caplog.text


def _post_to(to: str):
    return _post({**VALID_BODY, "to": to})


def test_past_20_emails_an_hour_to_one_address_answers_429(send_mock):
    sent = [_post_to("user@example.com").status_code for _ in range(20)]

    refused = _post_to("User@Example.com")

    assert sent == [204] * 20
    assert refused.status_code == 429
    assert "20 requests per 3600s" in refused.json()["detail"]
    assert int(refused.headers["Retry-After"]) > 0
    assert send_mock.call_count == 20
    assert _post_to("other@example.com").status_code == 204


def test_spellings_that_reach_one_inbox_share_its_limit(send_mock):
    spellings = ["user+a@gmail.com", "u.ser+b@gmail.com", "User@Gmail.com"]
    sent = [_post_to(spellings[i % 3]).status_code for i in range(20)]

    refused = _post_to("us.er+c@gmail.com")

    assert sent == [204] * 20
    assert refused.status_code == 429
    assert _post_to("user2@gmail.com").status_code == 204


def test_past_300_emails_a_minute_overall_answers_429(send_mock):
    sent = [_post_to(f"user{i}@example.com").status_code for i in range(300)]

    refused = _post_to("one-more@example.com")

    assert sent == [204] * 300
    assert refused.status_code == 429
    assert "300 requests per 60s" in refused.json()["detail"]
    assert send_mock.call_count == 300


def test_send_limits_keep_addresses_out_of_redis(send_mock, redis_server):
    _post_to("user@example.com")

    keys = sorted(key.decode() for key in redis_server.dbs[0].keys())

    assert len(keys) == 2
    assert re.fullmatch(r"rl:auth-email:all:\d+", keys[0])
    assert re.fullmatch(r"rl:auth-email:to:[0-9a-f]{64}:\d+", keys[1])


def test_sends_when_redis_is_unreachable(send_mock, monkeypatch):
    async def unreachable():
        raise ConnectionError("Redis is down")

    monkeypatch.setattr(rate_limit, "get_redis_async", unreachable)

    responses = [_post_to("user@example.com").status_code for _ in range(25)]

    assert responses == [204] * 25
    assert send_mock.call_count == 25


def test_a_refused_link_counts_toward_no_limit(send_mock, redis_server):
    _post({**VALID_BODY, "url": "https://evil.example/reset"})

    assert list(redis_server.dbs[0].keys()) == []


def test_suppression_lookup_answers_from_the_mailer(send_mock, monkeypatch):
    monkeypatch.setattr(
        auth_email_routes,
        "get_notification_manager_client",
        lambda: MagicMock(is_email_suppressed=lambda to: to == "bounced@example.com"),
    )

    answers = [
        client.post("/api/auth/email/suppression", json={"to": to}).json()
        for to in ("bounced@example.com", "user@example.com")
    ]

    assert answers == [{"suppressed": True}, {"suppressed": False}]


def test_suppression_lookup_needs_the_frontend_service_token(
    mocker: MockerFixture, monkeypatch
):
    """Without it the route would tell anyone which addresses bounced."""
    mocker.patch.dict(
        os.environ,
        {"JWT_JWKS_URL": "http://localhost:3000/api/auth/jwks"},
        clear=False,
    )
    mocker.patch.object(auth_config, "_settings", AuthSettings())
    lookup = MagicMock()
    monkeypatch.setattr(
        auth_email_routes,
        "get_notification_manager_client",
        lambda: MagicMock(is_email_suppressed=lookup),
    )

    res = client.post("/api/auth/email/suppression", json={"to": "a@example.com"})

    assert res.status_code == 401
    lookup.assert_not_called()


def test_set_password_email_says_why_it_came_and_when_it_expires(send_mock):
    res = _post({**VALID_BODY, "type": "set_password"})

    assert res.status_code == 204
    _, subject, body, text = send_mock.call_args.args
    assert subject == "Set your AutoGPT Platform password"
    for part in (body, text):
        assert "asked to sign up for, or verify" in part
        assert "set a password and finish signing up" in part
        assert "expires in 1 hour" in part


def test_set_password_email_warns_an_earlier_password_no_longer_works(send_mock):
    # Someone who resubmits the sign-up form gets this email, and the password
    # they signed up with stops working, even if they finish through the
    # first link.
    _post({**VALID_BODY, "type": "set_password"})

    _, _, body, text = send_mock.call_args.args
    assert "the password you chose then no longer works" in body
    assert "&#34;Forgot password&#34;" in body
    assert '"Forgot password"' in text


def test_reset_email_carries_no_set_password_note(send_mock):
    _post(VALID_BODY)

    _, _, body, text = send_mock.call_args.args
    assert "no longer works" not in body
    assert "no longer works" not in text


def test_verify_email_states_its_24_hour_expiry(send_mock):
    _post({**VALID_BODY, "type": "verify_email"})

    _, _, body, text = send_mock.call_args.args
    assert "expires in 24 hours" in body
    assert "expires in 24 hours" in text


def test_verify_email_shows_where_the_user_is_in_sign_up(send_mock):
    _post({**VALID_BODY, "type": "verify_email"})

    _, _, body, text = send_mock.call_args.args
    for part in (body, text):
        assert "Confirm your email address" in part
        assert "Create your account." in part
        assert "Confirm your email." in part
        assert "You're here." in part.replace("&#39;", "'")
        assert "Start working." in part


def test_change_email_names_both_addresses_for_the_current_owner(send_mock):
    _post(
        {
            **VALID_BODY,
            "type": "change_email",
            "to": "old@example.com",
            "new_email": "new@example.com",
        }
    )

    to, subject, body, text = send_mock.call_args.args
    assert to == "old@example.com"
    assert subject == "Approve the email change on your AutoGPT account"
    for part in (body, text):
        assert "Approve your email change" in part
        assert "old@example.com" in part
        assert "new@example.com" in part
        assert "expires in 24 hours" in part
        assert "send a link to the new address" in part
        assert "your email address stays the same" in part
        assert "reset your password" in part
        assert "Confirm your new email address" not in part
    assert "Current email: old@example.com" in text
    assert "New email: new@example.com" in text


def test_change_email_without_the_new_address_still_reads_correctly(send_mock):
    _post({**VALID_BODY, "type": "change_email", "to": "old@example.com"})

    _, _, body, text = send_mock.call_args.args
    for part in (body, text):
        assert "old@example.com" in part
        assert "New email" not in part
        assert "send a link to your new address" in part


def test_new_email_must_be_an_email_address(send_mock):
    res = _post({**VALID_BODY, "type": "change_email", "new_email": "not-an-email"})

    assert res.status_code == 422
    send_mock.assert_not_called()


def test_verify_new_email_is_about_the_change_not_a_sign_up(send_mock):
    _post({**VALID_BODY, "type": "verify_new_email"})

    _, _, body, text = send_mock.call_args.args
    for part in (body, text):
        assert "change the email address on your AutoGPT account" in part
        assert "New email" in part
        assert VALID_BODY["to"] in part
        assert "requested from your AutoGPT account settings" in part
        assert "expires in 24 hours" in part
        assert "sign-up" not in part
        assert "Create your account" not in part


def test_rejects_link_on_untrusted_host(send_mock):
    res = _post({**VALID_BODY, "url": "https://evil.example.com/reset"})
    assert res.status_code == 400
    send_mock.assert_not_called()


def test_rejects_scheme_mismatch(send_mock):
    # http origin != the trusted https frontend origin.
    res = _post({**VALID_BODY, "url": "http://platform.agpt.co/reset"})
    assert res.status_code == 400
    send_mock.assert_not_called()


def test_rejects_url_with_embedded_credentials(send_mock):
    # userinfo must not smuggle a different effective host past the check.
    res = _post(
        {**VALID_BODY, "url": "https://platform.agpt.co@evil.example.com/reset"}
    )
    assert res.status_code == 400
    send_mock.assert_not_called()


def test_rejects_arbitrary_vercel_host_without_config(send_mock):
    # No hardcoded *.vercel.app blanket anymore: an arbitrary vercel app is
    # rejected unless explicitly configured.
    res = _post({**VALID_BODY, "url": "https://attacker.vercel.app/reset"})
    assert res.status_code == 400
    send_mock.assert_not_called()


def test_allows_configured_preview_regex(send_mock, monkeypatch):
    # Cloud configures a tight preview pattern (not a blanket wildcard).
    monkeypatch.setattr(
        auth_email_routes.settings.config,
        "trusted_frontend_origins",
        [r"regex:https://autogpt-pr-\d+\.vercel\.app"],
    )
    res = _post(
        {**VALID_BODY, "url": "https://autogpt-pr-13330.vercel.app/reset-password"}
    )
    assert res.status_code == 204
    send_mock.assert_called_once()

    # A vercel host that doesn't match the pattern is still rejected.
    send_mock.reset_mock()
    res = _post({**VALID_BODY, "url": "https://autogpt-pr-13330.evil.app/x"})
    assert res.status_code == 400
    send_mock.assert_not_called()


def test_allows_exact_configured_origin(send_mock, monkeypatch):
    # Self-host style: an explicit extra origin (e.g. a custom domain).
    monkeypatch.setattr(
        auth_email_routes.settings.config,
        "trusted_frontend_origins",
        ["https://app.selfhosted.example:8443"],
    )
    res = _post(
        {**VALID_BODY, "url": "https://app.selfhosted.example:8443/reset?token=x"}
    )
    assert res.status_code == 204
    send_mock.assert_called_once()


def test_rejects_unknown_type(send_mock):
    res = _post({**VALID_BODY, "type": "spam_blast"})
    assert res.status_code == 422  # pydantic Literal rejection
    send_mock.assert_not_called()


def test_rejects_account_deleted_type(send_mock):
    """A frontend service token may only trigger link emails; the account
    deleted confirmation is sent by the deletion service itself."""
    res = _post({**VALID_BODY, "type": "account_deleted"})
    assert res.status_code == 422
    send_mock.assert_not_called()


def test_sign_in_code_email_sends_without_a_link(send_mock):
    res = _post(
        {
            "type": "sign_in_code",
            "to": "user@example.com",
            "code": "042917",
            "provider": "microsoft",
        }
    )

    assert res.status_code == 204
    to, subject, body, text = send_mock.call_args.args
    assert to == "user@example.com"
    assert subject == "Your AutoGPT sign-in code"
    assert "042917" in body and "042917" in text
    assert "Microsoft" in text
    assert send_mock.call_args.kwargs == {
        "reply_to": auth_email_routes.settings.config.billing_reply_to_email
    }


def test_sign_in_method_added_email_sends_without_a_link(send_mock):
    res = _post(
        {
            "type": "sign_in_method_added",
            "to": "user@example.com",
            "provider": "google",
        }
    )

    assert res.status_code == 204
    _, subject, _, _ = send_mock.call_args.args
    assert subject == "Google sign-in was added to your AutoGPT account"
    # Its reader is asked to reply if it wasn't them.
    assert send_mock.call_args.kwargs == {
        "reply_to": auth_email_routes.settings.config.billing_reply_to_email
    }


def test_link_emails_keep_the_default_reply_address(send_mock):
    _post()

    assert send_mock.call_args.kwargs == {}


@pytest.mark.parametrize(
    "body",
    [
        # A sign-in email carries no link, so none can be smuggled into it.
        {
            "type": "sign_in_code",
            "to": "user@example.com",
            "code": "042917",
            "provider": "google",
            "url": "https://platform.agpt.co/login",
        },
        {"type": "sign_in_code", "to": "user@example.com", "provider": "google"},
        {
            "type": "sign_in_code",
            "to": "user@example.com",
            "code": "<b>hi</b>",
            "provider": "google",
        },
        {
            "type": "sign_in_code",
            "to": "user@example.com",
            "code": "042917",
            "provider": "lenovo",
        },
        {"type": "sign_in_code", "to": "user@example.com", "code": "042917"},
        {
            "type": "sign_in_method_added",
            "to": "user@example.com",
            "provider": "google",
            "code": "042917",
        },
        # A link email still needs its link, and takes nothing else.
        {"type": "reset_password", "to": "user@example.com"},
        {**VALID_BODY, "code": "042917"},
        {**VALID_BODY, "provider": "google"},
    ],
)
def test_rejects_fields_that_dont_match_the_type(send_mock, body):
    res = _post(body)

    assert res.status_code == 422
    send_mock.assert_not_called()


def test_unauthenticated_request_is_401(mocker: MockerFixture, monkeypatch):
    """Without a frontend service token the route must refuse — proves the
    Security dependency is actually wired to the endpoint."""
    mocker.patch.dict(
        os.environ,
        {"JWT_JWKS_URL": "http://localhost:3000/api/auth/jwks"},
        clear=False,
    )
    mocker.patch.object(auth_config, "_settings", AuthSettings())
    send = MagicMock()
    monkeypatch.setattr(
        auth_email_routes,
        "get_notification_manager_client",
        lambda: MagicMock(send_email_or_raise=send),
    )

    res = _post()

    assert res.status_code == 401
    send.assert_not_called()


def test_allows_origin_with_explicit_default_port(send_mock, monkeypatch):
    """An explicit :443 must not read as a different origin than the bare host.

    urlparse keeps an explicit default port, so without normalization the
    comparison fails closed and a legitimate reset email is never sent.
    """
    monkeypatch.setattr(
        auth_email_routes.settings.config,
        "trusted_frontend_origins",
        ["https://app.selfhosted.example"],
    )
    res = _post(
        {**VALID_BODY, "url": "https://app.selfhosted.example:443/reset?token=x"}
    )
    assert res.status_code == 204
    send_mock.assert_called_once()


def test_allows_configured_origin_carrying_a_default_port(send_mock, monkeypatch):
    """...and the same when the explicit port is on the configured side."""
    monkeypatch.setattr(
        auth_email_routes.settings.config,
        "trusted_frontend_origins",
        ["https://app.selfhosted.example:443"],
    )
    res = _post({**VALID_BODY, "url": "https://app.selfhosted.example/reset?token=x"})
    assert res.status_code == 204
    send_mock.assert_called_once()


def test_non_default_port_still_distinguishes_origins(send_mock, monkeypatch):
    """Normalizing default ports must not collapse genuinely different ones."""
    monkeypatch.setattr(
        auth_email_routes.settings.config,
        "trusted_frontend_origins",
        ["https://app.selfhosted.example:8443"],
    )
    res = _post({**VALID_BODY, "url": "https://app.selfhosted.example:9443/reset"})
    assert res.status_code == 400
    send_mock.assert_not_called()


def test_rejects_malformed_trusted_origin_regex_at_startup():
    """A bad pattern must fail at config time, not on every email send."""
    import pytest

    from backend.util.settings import Config

    with pytest.raises(ValueError, match="Invalid regex pattern"):
        Config(trusted_frontend_origins=["regex:https://(unclosed"])

    with pytest.raises(ValueError, match="cannot be empty"):
        Config(trusted_frontend_origins=["regex:"])


@pytest.mark.parametrize(
    "email_type,subject,button",
    [
        ("reset_password", "Reset your AutoGPT Platform password", "Reset password"),
        ("verify_email", "Verify your AutoGPT Platform email", "Confirm email address"),
        (
            "verify_new_email",
            "Verify your new AutoGPT Platform email",
            "Verify new email",
        ),
        (
            "change_email",
            "Approve the email change on your AutoGPT account",
            "Approve change",
        ),
        ("set_password", "Set your AutoGPT Platform password", "Set password"),
    ],
)
def test_auth_email_design_and_plain_text(send_mock, email_type, subject, button):
    url = 'https://platform.agpt.co/verify?token=a&callback="<script>alert(1)</script>'
    result = _post({**VALID_BODY, "type": email_type, "url": url})
    assert result.status_code == 204
    to, actual_subject, body, text = send_mock.call_args.args
    assert to == VALID_BODY["to"]
    assert actual_subject == subject
    assert body.count('bgcolor="#6144DF"') == 1
    assert 'width="560"' in body
    assert "font-family:Geist," in body
    assert 'alt="AutoGPT"' in body
    assert 'width="100" height="45"' in body
    assert all(
        'role="presentation"' in table and 'bgcolor="' in table
        for table in re.findall(r"<table\b[^>]*>", body)
    )
    assert all(
        src.startswith("https://")
        for src in re.findall(r'<img[^>]+src="([^"]+)"', body)
    )
    assert "<svg" not in body and "data:image" not in body
    assert "logo-light.png" in body
    if email_type in ("verify_email", "verify_new_email", "change_email"):
        assert body.count('alt="Otto, your personal Head of AI"') == 1
        assert re.search(
            r'src="https://[^"]+/autogpt-characters/v1\.1/otto/neutral-transparent/256\.png"',
            body,
        )
    else:
        assert "Otto, your personal Head of AI" not in body
        assert "autogpt-characters/" not in body
    assert "<script>" not in body
    assert "&amp;callback=&#34;&lt;script&gt;" in body
    assert url in text
    assert [unescape(href) for href in re.findall(r'href="([^"]+)"', body)].count(
        url
    ) == 2
    assert all(
        "—" not in part and "–" not in part for part in (actual_subject, body, text)
    )
    assert button in body and button in text
    assert "3rd Floor, 1 Ashley Road, Altrincham, WA14 2DT, UK" in body
    assert "3rd Floor, 1 Ashley Road, Altrincham, WA14 2DT, UK" in text
    assert "This is a service message about an AutoGPT account." in body
    assert "This is a service message about an AutoGPT account." in text
    assert "Unsubscribe" not in body
    assert "Email preferences" not in body
    assert "didn't request this" in text
    assert len(body.encode()) < 60_000


LINK = "https://platform.agpt.co/reset-password?token=abc"
FOOTER = (
    "This is a service message about an AutoGPT account. "
    "It's sent even if you've opted out of product news.\n"
    "AutoGPT, 3rd Floor, 1 Ashley Road, Altrincham, WA14 2DT, UK\n"
    "https://agpt.co\n"
    "Discord: {discord}"
)


def test_link_email_plain_text_is_unchanged(send_mock):
    _post({**VALID_BODY, "type": "reset_password", "url": LINK})

    discord = build_urls("").discord
    _, _, _, text = send_mock.call_args.args
    assert text == (
        "Reset your password\n"
        "\n"
        "A password reset was requested for your AutoGPT account. "
        "Use the button below to choose a new password. "
        "If you didn't request this, you can safely ignore this email.\n"
        "\n"
        "Reset password:\n"
        f"{LINK}\n"
        "The link expires in 1 hour.\n"
        "This link was requested from the AutoGPT password-reset form.\n"
        f"Something wrong? Ask in Discord: {discord}\n"
        "\n" + FOOTER.format(discord=discord)
    )


def test_link_email_with_expiry_and_note_plain_text_is_unchanged(send_mock):
    _post({**VALID_BODY, "type": "set_password", "url": LINK})

    discord = build_urls("").discord
    _, _, _, text = send_mock.call_args.args
    assert text == (
        "Set your password\n"
        "\n"
        "Someone asked to sign up for, or verify, an AutoGPT Platform account "
        "with this email address. Use the button below to set a password and "
        "finish signing up. If you didn't request this, you can safely ignore "
        "this email.\n"
        "\n"
        "Set password:\n"
        f"{LINK}\n"
        "The link expires in 1 hour.\n"
        "If you already finished signing up with an earlier link, the password "
        "you chose then no longer works: set a new one with this link, or use "
        '"Forgot password" on the login page.\n'
        "This link was requested from the AutoGPT sign-up form.\n"
        f"Something wrong? Ask in Discord: {discord}\n"
        "\n" + FOOTER.format(discord=discord)
    )


# verify_email, verify_new_email and change_email have their own layouts,
# with their own tests.
@pytest.mark.parametrize("email_type", ["reset_password", "set_password"])
def test_link_email_html_keeps_ignore_line_button_and_link(send_mock, email_type):
    _post({**VALID_BODY, "type": email_type, "url": LINK})

    _, _, body, _ = send_mock.call_args.args
    assert (
        " If you didn't request this, you can safely ignore this email.</div>" in body
    )
    assert (
        '<div style="padding-top:10px; font-size:12px; line-height:18px; '
        'color:#575072;">Button not working? Copy this link into your browser:'
        "</div>" in body
    )
    assert body.count(f'<a href="{LINK}"') == 2
    assert f">{LINK}</a>" in body


def test_ban_record_lookup_answers_from_the_records(monkeypatch):
    app.dependency_overrides[auth_email_routes.requires_sign_up_check_service] = (
        lambda: None
    )

    async def is_banned(email):
        return email == "banned@example.com"

    monkeypatch.setattr(auth_email_routes, "is_banned_address", is_banned)
    try:
        answers = [
            client.post("/api/auth/email/ban-record", json={"email": e}).json()
            for e in ("banned@example.com", "user@example.com")
        ]
    finally:
        app.dependency_overrides.clear()

    assert answers == [{"banned": True}, {"banned": False}]


def test_ban_record_lookup_needs_the_frontend_service_token(
    mocker: MockerFixture, monkeypatch
):
    """Without it the route would tell anyone which addresses were banned."""
    mocker.patch.dict(
        os.environ,
        {"JWT_JWKS_URL": "http://localhost:3000/api/auth/jwks"},
        clear=False,
    )
    mocker.patch.object(auth_config, "_settings", AuthSettings())
    lookup = mocker.AsyncMock(return_value=True)
    monkeypatch.setattr(auth_email_routes, "is_banned_address", lookup)

    res = client.post("/api/auth/email/ban-record", json={"email": "a@example.com"})

    assert res.status_code == 401
    lookup.assert_not_called()
