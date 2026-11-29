"""POSTMARK_API_URL: where both Postmark clients send. Postmark's own unless an
operator names another origin, such as a relay or the journeys stack's fake,
which hosted production refuses."""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest
from postmarker.core import DEFAULT_API
from postmarker.exceptions import ClientError
from pydantic import ValidationError

from backend.notifications import email as delivery
from backend.util.exceptions import MissingConfigError
from backend.util.settings import AppEnvironment, BehaveAs, Config

REFUSED = r"POSTMARK_API_URL must be an http\(s\) origin"
# The journeys stack's fake Postmark lives in autogpt_platform/scripted_model.
SCRIPTED_MODEL_DIR = Path(__file__).resolve().parents[3] / "scripted_model"
FAKE_TOKEN = "fake-postmark-accepts-any-token"  # pragma: allowlist secret
FAKE_STARTUP_DEADLINE_S = 30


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
        pytest.param("http://10.0.0.5:8443/", "http://10.0.0.5:8443/", id="ipv4"),
        pytest.param("http://[::1]:4010", "http://[::1]:4010/", id="ipv6"),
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


def test_both_clients_reach_the_journeys_fake_postmark(
    fake_postmark: str, monkeypatch: pytest.MonkeyPatch
):
    """The fake answers what the platform's own clients send, as Postmark
    does, so a journey reads the email the real sender managed to send."""
    monkeypatch.setattr(
        delivery.settings.secrets, "postmark_server_api_token", FAKE_TOKEN
    )
    monkeypatch.setattr(
        delivery.settings.config, "postmark_api_url", f"{fake_postmark}/"
    )
    sender = delivery.EmailSender()
    assert sender.postmark is not None and sender.postmark_lookups is not None
    try:
        sender.send_email_or_raise(
            "sam@example.com", "Reset your password", "<p>Reset</p>", "Reset"
        )
        # is_suppressed answers False on any failure, so its lookup is read too.
        assert sender.postmark_lookups.call(
            "GET",
            "message-streams/outbound/suppressions/dump",
            EmailAddress="sam@example.com",
        ) == {"Suppressions": []}
        assert not sender.is_suppressed("sam@example.com")
        with pytest.raises(ClientError) as refused:
            sender.postmark.emails.send_batch(
                {"From": "a@agpt.co", "To": "sam@example.com", "TextBody": "Hi"}
            )
        assert refused.value.error_code == 404
    finally:
        sender.postmark.session.close()
        sender.postmark_lookups.session.close()

    [kept] = _inbox(fake_postmark, "sam@example.com")
    assert kept["subject"] == "Reset your password"
    assert kept["tag"] == "auth"
    assert (kept["track_opens"], kept["track_links"]) == (False, "None")


@pytest.fixture
def fake_postmark(tmp_path: Path) -> Iterator[str]:
    """The journeys stack's fake Postmark, run as its container runs it
    (`python -m scripted_model`), at the URL this yields. The backend can't
    import scripted_model, and needn't: it talks to the fake over HTTP."""
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    log = tmp_path / "scripted_model.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "scripted_model"],
            cwd=SCRIPTED_MODEL_DIR,
            env={
                **os.environ,
                "PYTHONPATH": str(SCRIPTED_MODEL_DIR),
                "PYTHONUNBUFFERED": "1",
                "SCRIPTED_MODEL_PORT": str(port),
                "SCRIPTED_MODEL_SCRIPTS_DIR": str(tmp_path),
            },
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_until_up(url, process, log)
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _wait_until_up(url: str, process: subprocess.Popen[bytes], log: Path) -> None:
    deadline = time.monotonic() + FAKE_STARTUP_DEADLINE_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(
                f"the fake Postmark exited ({process.returncode}):\n"
                f"{log.read_text()[-2000:]}"
            )
        try:
            with urllib.request.urlopen(f"{url}/healthz", timeout=2):
                return
        except OSError:
            time.sleep(0.1)
    pytest.fail(
        f"the fake Postmark didn't answer at {url} within "
        f"{FAKE_STARTUP_DEADLINE_S} s:\n{log.read_text()[-2000:]}"
    )


def _inbox(url: str, address: str) -> list[dict]:
    query = urllib.parse.urlencode({"to": address})
    with urllib.request.urlopen(
        f"{url}/__postmark__/messages?{query}", timeout=10
    ) as response:
        return json.loads(response.read())["messages"]
