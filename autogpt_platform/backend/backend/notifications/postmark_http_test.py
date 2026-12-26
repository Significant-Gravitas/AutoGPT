"""What both Postmark clients, and the notifications the sender posts itself,
send over HTTP to a POSTMARK_API_URL other than Postmark's own: the journeys
stack's fake answers them as Postmark does, and no redirect takes the server
token anywhere else."""

import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import requests
from postmarker.exceptions import ClientError
from prisma.enums import NotificationType

from backend.notifications import email as delivery
from backend.notifications import notifications as consumer
from backend.notifications.renderer import RenderedEmail, build_urls
from backend.util.settings import AppEnvironment, BehaveAs

# The journeys stack's fake Postmark lives in autogpt_platform/scripted_model.
SCRIPTED_MODEL_DIR = Path(__file__).resolve().parents[3] / "scripted_model"
FAKE_STARTUP_DEADLINE_S = 30
# scripted_model/__main__.py's first line names the address and port it bound.
SERVING_ON = re.compile(rb"serving on [^ ]*:(\d+) ")


def test_both_clients_reach_the_journeys_fake_postmark(
    fake_postmark: str, monkeypatch: pytest.MonkeyPatch
):
    """The fake answers what the platform's own clients send, as Postmark
    does, so a journey reads the email the real sender managed to send."""
    sender = _self_hosted_sender(f"{fake_postmark}/", monkeypatch)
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


def test_neither_client_follows_a_redirect(
    redirecting_relay: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
):
    """A redirect would carry X-Postmark-Server-Token to wherever it points,
    so both clients stop at the first one."""
    root, followed = redirecting_relay
    sender = _self_hosted_sender(root, monkeypatch)
    assert sender.postmark is not None and sender.postmark_lookups is not None
    try:
        with pytest.raises(requests.TooManyRedirects):
            sender.send_email_or_raise(
                "sam@example.com", "Reset your password", "<p>Reset</p>", "Reset"
            )
        with pytest.raises(requests.TooManyRedirects):
            sender.postmark_lookups.call(
                "GET",
                "message-streams/outbound/suppressions/dump",
                EmailAddress="sam@example.com",
            )
    finally:
        sender.postmark.session.close()
        sender.postmark_lookups.session.close()

    assert followed == []


@pytest.mark.asyncio
async def test_a_notification_reaches_the_journeys_fake_postmark(
    fake_postmark: str, monkeypatch: pytest.MonkeyPatch
):
    """Notifications go out over httpx rather than postmarker, to the same
    API: a journey reads a review's email from the fake as it reads a reset
    link."""
    sender = _self_hosted_sender(f"{fake_postmark}/", monkeypatch)
    try:
        await sender._deliver(
            NotificationType.VERDICT,
            "sam@example.com",
            _notification("Your listing is live"),
            build_urls("https://example.org/unsubscribe?token=abc"),
        )
    finally:
        await _close(sender)

    [kept] = _inbox(fake_postmark, "sam@example.com")
    assert kept["subject"] == "Your listing is live"
    assert kept["tag"] == "verdict"
    assert kept["headers"]["List-Unsubscribe-Post"] == "List-Unsubscribe=One-Click"


@pytest.mark.asyncio
async def test_a_notification_follows_no_redirect(
    redirecting_relay: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
):
    """The notification's request carries the server token too, so it stops
    at the first redirect, as both clients do."""
    root, followed = redirecting_relay
    sender = _self_hosted_sender(root, monkeypatch)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await sender._deliver(
                NotificationType.VERDICT,
                "sam@example.com",
                _notification("Your listing is live"),
                build_urls("https://example.org/unsubscribe?token=abc"),
            )
    finally:
        await _close(sender)

    assert followed == []


@pytest.mark.parametrize(
    ("answer", "requests_made"),
    [
        pytest.param({"ErrorCode": 406}, 1, id="inactive-recipient"),
        # Not permanent, so the consumer logs the error's own text.
        pytest.param(
            {"ErrorCode": 10}, consumer.MAX_CONSUMER_RETRY_ATTEMPTS, id="bad-token"
        ),
        pytest.param({}, consumer.MAX_CONSUMER_RETRY_ATTEMPTS, id="no-error-code"),
    ],
)
@pytest.mark.asyncio
async def test_a_notification_postmark_refuses_for_good_is_tried_once(
    answer: dict[str, int],
    requests_made: int,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """The refusal reaches the consumer with Postmark's error code, so it is
    dead-lettered at once, and without the address Postmark's message names."""
    monkeypatch.setattr(consumer, "CONSUMER_RETRY_BACKOFF_SECONDS", 0)
    body = json.dumps({**answer, "Message": "sam@example.com is inactive."}).encode()
    message = MagicMock(body=b"{}", ack=AsyncMock(), reject=AsyncMock())
    manager = consumer.NotificationManager.__new__(consumer.NotificationManager)

    with _refusing_postmark(body) as (root, received):
        sender = _self_hosted_sender(root, monkeypatch)

        async def deliver(_body: str) -> bool:
            await sender._deliver(
                NotificationType.VERDICT,
                "sam@example.com",
                _notification("Your listing is live"),
                build_urls("https://example.org/unsubscribe?token=abc"),
            )
            return True

        try:
            await manager._process_message_with_retry(message, deliver, "q")
        finally:
            await _close(sender)

    assert received == ["/email"] * requests_made
    message.reject.assert_awaited_once_with(requeue=False)
    assert "sam@example.com" not in caplog.text


def _notification(subject: str) -> RenderedEmail:
    return RenderedEmail(
        subject=subject, preheader=subject, html=f"<p>{subject}</p>", text=subject
    )


async def _close(sender: delivery.EmailSender) -> None:
    await sender.close()
    assert sender.postmark is not None and sender.postmark_lookups is not None
    sender.postmark.session.close()
    sender.postmark_lookups.session.close()


def _self_hosted_sender(
    root: str, monkeypatch: pytest.MonkeyPatch
) -> delivery.EmailSender:
    """An EmailSender on a self-hosted install whose POSTMARK_API_URL is
    `root`."""
    monkeypatch.setattr(delivery.settings.config, "app_env", AppEnvironment.LOCAL)
    monkeypatch.setattr(delivery.settings.config, "behave_as", BehaveAs.LOCAL)
    monkeypatch.setattr(
        delivery.settings.secrets, "postmark_server_api_token", "server-token"
    )
    monkeypatch.setattr(delivery.settings.config, "postmark_api_url", root)
    return delivery.EmailSender()


@pytest.fixture
def redirecting_relay() -> Iterator[tuple[str, list[str]]]:
    """A relay that redirects every request to /elsewhere/ on itself, which
    answers as Postmark would, at the root this yields with the paths that
    reached /elsewhere/. The redirect's target is fixed, never built from the
    request, so nothing a request sends reaches a response header."""
    followed: list[str] = []

    class Relay(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._answer()

        def do_POST(self) -> None:
            self._answer()

        def _answer(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path.startswith("/elsewhere/"):
                followed.append(self.path)
                body = json.dumps({"ErrorCode": 0, "Suppressions": []}).encode()
                self.send_response(200)
            else:
                body = b""
                self.send_response(307)
                self.send_header("Location", "/elsewhere/")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    with _serving(Relay) as root:
        yield root, followed


@contextmanager
def _refusing_postmark(body: bytes) -> Iterator[tuple[str, list[str]]]:
    """A Postmark that answers every send with a 422 and *body*, at the root
    this yields with the paths it received."""
    received: list[str] = []

    class Refusing(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            received.append(self.path)
            self.send_response(422)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    with _serving(Refusing) as root:
        yield root, received


@contextmanager
def _serving(
    handler: Callable[..., http.server.BaseHTTPRequestHandler],
) -> Iterator[str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@pytest.fixture
def fake_postmark(tmp_path: Path) -> Iterator[str]:
    """The journeys stack's fake Postmark, run as its container runs it
    (`python -m scripted_model`), at the URL this yields. The backend can't
    import scripted_model, and needn't: it talks to the fake over HTTP. It
    runs on the Python each backend test leg runs (3.11 up), so scripted_model
    must stay importable on 3.11, as its README's "Python 3.10+" says."""
    if not SCRIPTED_MODEL_DIR.is_dir():
        pytest.fail(
            f"the fake Postmark lives in {SCRIPTED_MODEL_DIR}, which is missing"
        )
    log = tmp_path / "scripted_model.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "scripted_model"],
            cwd=SCRIPTED_MODEL_DIR,
            env={
                **os.environ,
                "PYTHONPATH": str(SCRIPTED_MODEL_DIR),
                "PYTHONUNBUFFERED": "1",
                # It binds a free port itself and logs it, so no other
                # process can take the port between a check and the bind.
                "SCRIPTED_MODEL_HOST": "127.0.0.1",
                "SCRIPTED_MODEL_PORT": "0",
                "SCRIPTED_MODEL_SCRIPTS_DIR": str(tmp_path),
            },
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            yield _url_once_up(process, log)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _url_once_up(process: subprocess.Popen[bytes], log: Path) -> str:
    deadline = time.monotonic() + FAKE_STARTUP_DEADLINE_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail(
                f"the fake Postmark exited ({process.returncode}):\n"
                f"{log.read_text()[-2000:]}"
            )
        serving = SERVING_ON.search(log.read_bytes())
        if serving:
            url = f"http://127.0.0.1:{int(serving[1])}"
            try:
                with urllib.request.urlopen(f"{url}/healthz", timeout=2):
                    return url
            except OSError:
                pass
        time.sleep(0.1)
    pytest.fail(
        f"the fake Postmark didn't answer within {FAKE_STARTUP_DEADLINE_S} s:\n"
        f"{log.read_text()[-2000:]}"
    )


def _inbox(url: str, address: str) -> list[dict]:
    query = urllib.parse.urlencode({"to": address})
    with urllib.request.urlopen(
        f"{url}/__postmark__/messages?{query}", timeout=10
    ) as response:
        return json.loads(response.read())["messages"]
