"""POSTMARK_API_URL: where both Postmark clients send. Postmark's own unless an
operator names another origin, such as a relay or the journeys stack's fake,
which hosted production refuses. What the clients then send over HTTP is in
postmark_http_test.py."""

import pytest
from postmarker.core import DEFAULT_API
from pydantic import ValidationError

from backend.notifications import email as delivery
from backend.util.exceptions import MissingConfigError
from backend.util.settings import AppEnvironment, BehaveAs, Config

REFUSED = r"POSTMARK_API_URL must be an http\(s\) origin"
NOT_HTTPS = "POSTMARK_API_URL must use https"


def test_unset_is_the_api_postmarker_sends_to_by_default():
    assert Config.model_fields["postmark_api_url"].default == DEFAULT_API


@pytest.mark.parametrize(
    "configured, used",
    [
        pytest.param("", DEFAULT_API, id="blank"),
        pytest.param(
            "http://scripted_model:4010", "http://scripted_model:4010/", id="fake"
        ),
        pytest.param(
            " https://relay.example.com/ ", "https://relay.example.com/", id="relay"
        ),
        pytest.param(
            "HTTPS://API.PostmarkApp.com", DEFAULT_API, id="any-case-is-postmark"
        ),
        pytest.param("https://10.0.0.5:8443/", "https://10.0.0.5:8443/", id="ipv4"),
        pytest.param("http://localhost:4010", "http://localhost:4010/", id="localhost"),
        pytest.param("http://127.0.0.1:4010", "http://127.0.0.1:4010/", id="loopback"),
        pytest.param("http://[::1]:4010", "http://[::1]:4010/", id="ipv6-loopback"),
    ],
)
def test_the_api_url_is_an_origin_ending_in_a_slash(
    configured: str, used: str, monkeypatch: pytest.MonkeyPatch
):
    # The environment outranks init arguments in Config, so the value goes there.
    monkeypatch.setenv("POSTMARK_API_URL", configured)
    assert Config().postmark_api_url == used


@pytest.mark.parametrize(
    "configured",
    [
        pytest.param("relay.example.com", id="no-scheme"),
        pytest.param("ftp://relay.example.com", id="not-http"),
        # URL parsers disagree on these, so the log and the request could
        # name different hosts.
        pytest.param("https://relay.example.com\\.evil.example", id="backslash"),
        pytest.param("https://relay.example.com\\", id="backslash-after-host"),
        pytest.param("https://token@relay.example.com", id="userinfo"),
        pytest.param("https://relay.example.com@evil.example", id="userinfo-host"),
        pytest.param("https://relay$.example.com", id="not-a-host-character"),
        pytest.param("https://relay.exa mple.com", id="space"),
        pytest.param("https://relay.\texample.com", id="tab"),
        pytest.param("https://rélay.example.com", id="non-ascii"),
        # Case-fold to "s" and "k" when [a-z] matches without re.ASCII.
        pytest.param("https://\u017felay.example.com", id="long-s"),
        pytest.param("https://relay.example.\u212acom", id="kelvin-sign"),
        pytest.param("https://relay..example.com", id="empty-label"),
        pytest.param("https://-relay.example.com", id="label-starts-with-hyphen"),
        pytest.param("https://relay._mail.example.com", id="label-starts-with-_"),
        pytest.param("https://-", id="hyphen-only"),
        pytest.param("https://[::g]", id="bad-ipv6"),
        pytest.param("https://[10.0.0.5]", id="ipv4-in-brackets"),
        pytest.param("https://::1", id="ipv6-without-brackets"),
        pytest.param("https://[fe80::1%25eth0]", id="ipv6-zone"),
        # postmarker's "/email" would replace a path.
        pytest.param("https://relay.example.com/postmark", id="path"),
        pytest.param("https://relay.example.com//", id="double-slash"),
        pytest.param("https://relay.example.com/?stream=outbound", id="query"),
        pytest.param("https://relay.example.com#top", id="fragment"),
        pytest.param("https://relay.example.com:", id="empty-port"),
        pytest.param("https://relay.example.com:443x", id="port-not-a-number"),
        pytest.param("https://relay.example.com:0", id="port-zero"),
        pytest.param("https://relay.example.com:99999", id="port-out-of-range"),
    ],
)
def test_a_url_mail_would_not_reach_as_written_refuses_to_start(
    configured: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("POSTMARK_API_URL", configured)
    with pytest.raises(ValidationError, match=REFUSED):
        Config()


@pytest.mark.parametrize(
    "configured",
    [
        pytest.param("http://relay.example.com", id="name"),
        pytest.param("http://10.0.0.5:4010", id="ipv4"),
        pytest.param("http://[2001:db8::1]:4010", id="ipv6"),
        # One label, but the resolver reads each as 8.8.8.8.
        pytest.param("http://134744072", id="ipv4-as-a-number"),
        pytest.param("http://0x08080808:4010", id="ipv4-as-a-hex-number"),
        pytest.param("http://0X08080808.", id="hex-number-upper-case-trailing-dot"),
    ],
)
def test_plain_http_beyond_this_machine_refuses_to_start(
    configured: str, monkeypatch: pytest.MonkeyPatch
):
    # The server token and every reset link would cross the network in the clear.
    monkeypatch.setenv("POSTMARK_API_URL", configured)
    with pytest.raises(ValidationError, match=NOT_HTTPS):
        Config()


def _configure(
    monkeypatch: pytest.MonkeyPatch,
    app_env: AppEnvironment,
    behave_as: BehaveAs,
    root: str,
):
    monkeypatch.setattr(delivery.settings.config, "app_env", app_env)
    monkeypatch.setattr(delivery.settings.config, "behave_as", behave_as)
    monkeypatch.setattr(
        delivery.settings.secrets, "postmark_server_api_token", "server-token"
    )
    monkeypatch.setattr(delivery.settings.config, "postmark_api_url", root)


@pytest.mark.parametrize(
    "root",
    [
        pytest.param("http://scripted_model:4010/", id="plain-http"),
        pytest.param("https://relay.example.com/", id="https-relay"),
    ],
)
def test_hosted_production_refuses_any_root_but_postmarks(
    root: str, monkeypatch: pytest.MonkeyPatch
):
    _configure(monkeypatch, AppEnvironment.PRODUCTION, BehaveAs.CLOUD, root)

    with pytest.raises(MissingConfigError, match="POSTMARK_API_URL must be Postmark"):
        delivery.EmailSender()


def test_hosted_production_sends_to_postmark(monkeypatch: pytest.MonkeyPatch):
    _configure(monkeypatch, AppEnvironment.PRODUCTION, BehaveAs.CLOUD, DEFAULT_API)

    sender = delivery.EmailSender()

    assert sender.postmark is not None and sender.postmark_lookups is not None
    assert sender.postmark.root_api_url == DEFAULT_API
    assert sender.postmark_lookups.root_api_url == DEFAULT_API


@pytest.mark.parametrize(
    "app_env, behave_as",
    [
        pytest.param(AppEnvironment.LOCAL, BehaveAs.LOCAL, id="self-hosted"),
        pytest.param(
            AppEnvironment.DEVELOPMENT, BehaveAs.CLOUD, id="multi-user-single-container"
        ),
        pytest.param(AppEnvironment.PRODUCTION, BehaveAs.LOCAL, id="prod-app-env-only"),
        pytest.param(AppEnvironment.LOCAL, BehaveAs.CLOUD, id="cloud-behaviour-only"),
    ],
)
def test_other_installs_send_both_clients_to_the_configured_url(
    app_env: AppEnvironment, behave_as: BehaveAs, monkeypatch: pytest.MonkeyPatch
):
    _configure(monkeypatch, app_env, behave_as, "http://scripted_model:4010/")

    sender = delivery.EmailSender()

    assert sender.postmark is not None and sender.postmark_lookups is not None
    assert sender.postmark.root_api_url == "http://scripted_model:4010/"
    assert sender.postmark_lookups.root_api_url == "http://scripted_model:4010/"
