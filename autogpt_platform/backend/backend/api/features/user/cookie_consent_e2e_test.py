"""A browser's Cookiebot marketing answer on the PostHog person, through the
real app and the real database, with the backend's own PostHog client sending
over HTTP to the journeys stack's fake PostHog (autogpt_platform/
scripted_model, run as its container runs it).

The spec: after an entry, the last `marketing_consent` PostHog received for
the user is the answer's (none without one), `signup_completed` carries it
itself, a signed-in browser's report sends a `$set` only when the answer
changes, an accept dated ahead of the server's clock never undoes a decline,
a decline dated before the stored accept still withdraws it,
a report that can't be settled is refused so the browser sends it again,
every sign-in sends the stored answer again (even when the new one can't be
stored), an entry goes on when the answer can't be stored, and an admin
acting as the user records nothing.
The browser's half (Cookiebot, the hook, the Next server contexts) is
frontend/src/playwright/journeys/marketing-consent-journey.spec.ts.
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from posthog import Posthog

from backend.api.rest_api import app
from backend.data import cookie_consent
from backend.data.cookie_consent import (
    CookieConsentReport,
    get_cookie_marketing_consent,
    record_cookie_consent,
)
from backend.data.user import get_or_create_user
from backend.util import posthog_client
from backend.util.test import SpinTestServer

SCRIPTED_MODEL_DIR = Path(__file__).resolve().parents[5] / "scripted_model"
FAKE_STARTUP_DEADLINE_S = 30
SERVING_ON = re.compile(rb"serving on [^ ]*:(\d+) ")
T = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


class _Account:
    def __init__(self, role: str = "user") -> None:
        self.user_id = str(uuid.uuid4())
        self.email = f"cookie-consent-e2e-{self.user_id}@example.com"
        self.role = role

    def payload(self) -> dict[str, str]:
        return {"sub": self.user_id, "role": self.role, "email": self.email}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "report,expected",
    [
        (None, None),
        ({"marketing": True, "answered_at": T.isoformat()}, True),
        ({"marketing": False, "answered_at": T.isoformat()}, False),
        # Cookiebot's -1: allowed, never asked, so no time.
        ({"marketing": True, "answered_at": None}, True),
    ],
    ids=["no answer", "accepted", "declined", "-1"],
)
async def test_a_sign_up_records_the_answer_and_signup_completed_carries_it(
    server: SpinTestServer,
    client: httpx.AsyncClient,
    fake_posthog: str,
    report: dict | None,
    expected: bool | None,
):
    account = _Account()

    created = await _as(client, account, "/api/internal/auth/user", report)

    assert created.status_code == 200, created.text
    assert created.headers["X-AutoGPT-User-Created"] == "true"
    events = _received(fake_posthog, account.user_id)
    [signup] = [e for e in events if e["event"] == "signup_completed"]
    assert signup["properties"].get("$set", {}).get("marketing_consent") == expected
    assert _last_marketing_consent(events) == expected
    assert await get_cookie_marketing_consent(account.user_id) == expected


@pytest.mark.asyncio(loop_scope="session")
async def test_every_sign_in_sends_the_stored_answer_again(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    # One `$set` per sign-in, of the answer the account holds after it, so a
    # sign-in puts right one PostHog dropped earlier.
    account = _Account()
    await get_or_create_user(account.payload())
    accepted = {"marketing": True, "answered_at": T.isoformat()}
    declined = {"marketing": False, "answered_at": (T + timedelta(hours=1)).isoformat()}

    for report in (accepted, accepted, declined, declined, None):
        signed_in = await _as(client, account, "/api/internal/auth/user", report)
        assert signed_in.status_code == 200, signed_in.text

    sent = _marketing_consents(_received(fake_posthog, account.user_id))
    assert sent == [True, True, False, False, False]
    assert await get_cookie_marketing_consent(account.user_id) is False


@pytest.mark.asyncio(loop_scope="session")
async def test_a_signed_in_browser_reports_each_change_once(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    account = _Account()
    await get_or_create_user(account.payload())
    accepted = {"marketing": True, "answered_at": T.isoformat()}
    # A decline without a time, as the legacy `0` cookie gives: given now.
    declined = {"marketing": False, "answered_at": None}

    for report in (accepted, accepted, declined, declined):
        reported = await _as(
            client, account, "/api/internal/auth/user/cookie-consent", report
        )
        assert reported.status_code == 204, reported.text

    sent = _marketing_consents(_received(fake_posthog, account.user_id))
    assert sent == [True, False], "one $set per change, in order"
    assert await get_cookie_marketing_consent(account.user_id) is False


@pytest.mark.asyncio(loop_scope="session")
async def test_an_accept_dated_ahead_of_the_server_never_undoes_a_decline(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    # A browser whose clock runs ahead dates its accept in the future. That
    # time can't be ordered against another browser's decline, so the same
    # accept reported again later must not replace it.
    account = _Account()
    await get_or_create_user(account.payload())
    ahead = datetime.now(timezone.utc) + timedelta(hours=1)
    accepted_ahead = {"marketing": True, "answered_at": ahead.isoformat()}
    declined = {"marketing": False, "answered_at": None}

    for report in (accepted_ahead, declined, accepted_ahead):
        reported = await _as(
            client, account, "/api/internal/auth/user/cookie-consent", report
        )
        assert reported.status_code == 204, reported.text

    sent = _marketing_consents(_received(fake_posthog, account.user_id))
    assert sent == [True, False]
    assert await get_cookie_marketing_consent(account.user_id) is False


@pytest.mark.asyncio(loop_scope="session")
async def test_a_decline_dated_before_the_stored_accept_still_withdraws_it(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    # A browser whose clock runs behind dates a newer decline before the
    # accept another browser gave. The withdrawal must not be lost to it.
    account = _Account()
    await get_or_create_user(account.payload())
    accepted = {"marketing": True, "answered_at": T.isoformat()}
    declined_behind = {
        "marketing": False,
        "answered_at": (T - timedelta(hours=1)).isoformat(),
    }

    for report in (accepted, declined_behind):
        reported = await _as(
            client, account, "/api/internal/auth/user/cookie-consent", report
        )
        assert reported.status_code == 204, reported.text

    sent = _marketing_consents(_received(fake_posthog, account.user_id))
    assert sent == [True, False]
    assert await get_cookie_marketing_consent(account.user_id) is False


@pytest.mark.asyncio(loop_scope="session")
async def test_a_report_that_cant_be_settled_is_refused_to_be_sent_again(
    server: SpinTestServer,
    client: httpx.AsyncClient,
    fake_posthog: str,
    monkeypatch: pytest.MonkeyPatch,
):
    # Another report changes the answer before each of this one's writes, so
    # nothing is recorded. The browser is told so, and sends it again with
    # its next answer or page, rather than taking it as kept.
    account = _Account()
    await get_or_create_user(account.payload())
    await record_cookie_consent(
        account.user_id, CookieConsentReport(marketing=True, answered_at=T)
    )
    monkeypatch.setattr(cookie_consent, "execute_raw_with_schema", _lost_write)
    declined = {"marketing": False, "answered_at": None}

    reported = await _as(
        client, account, "/api/internal/auth/user/cookie-consent", declined
    )

    assert reported.status_code == 409, reported.text
    assert _marketing_consents(_received(fake_posthog, account.user_id)) == []
    assert await get_cookie_marketing_consent(account.user_id) is True


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("existing", [False, True], ids=["sign-up", "sign-in"])
async def test_an_entry_goes_on_when_the_answer_cant_be_stored(
    server: SpinTestServer,
    client: httpx.AsyncClient,
    fake_posthog: str,
    monkeypatch: pytest.MonkeyPatch,
    existing: bool,
):
    account = _Account()
    if existing:
        await get_or_create_user(account.payload())
    monkeypatch.setattr(cookie_consent, "execute_raw_with_schema", _refused_write)
    accepted = {"marketing": True, "answered_at": T.isoformat()}

    entered = await _as(client, account, "/api/internal/auth/user", accepted)

    assert entered.status_code == 200, entered.text
    assert entered.json()["id"] == account.user_id
    assert entered.headers["X-AutoGPT-User-Created"] == str(not existing).lower()
    assert await get_cookie_marketing_consent(account.user_id) is None
    events = _received(fake_posthog, account.user_id)
    assert _marketing_consents(events) == []
    if existing:
        # The sign-in went on past the answer, to the tier it sends after it.
        assert "subscription_tier" in _person_properties_set(events)
    else:
        assert [e["event"] for e in events].count("signup_completed") == 1


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("failed_write", ["refused", "kept losing"])
async def test_a_sign_in_whose_answer_cant_be_stored_sends_the_stored_one(
    server: SpinTestServer,
    client: httpx.AsyncClient,
    fake_posthog: str,
    monkeypatch: pytest.MonkeyPatch,
    failed_write: str,
):
    account = _Account()
    await get_or_create_user(account.payload())
    await record_cookie_consent(
        account.user_id, CookieConsentReport(marketing=False, answered_at=T)
    )
    monkeypatch.setattr(
        cookie_consent,
        "execute_raw_with_schema",
        _refused_write if failed_write == "refused" else _lost_write,
    )
    # Given after the stored decline, so it would replace it if it were stored.
    accepted = {"marketing": True, "answered_at": (T + timedelta(hours=1)).isoformat()}

    signed_in = await _as(client, account, "/api/internal/auth/user", accepted)

    assert signed_in.status_code == 200, signed_in.text
    assert signed_in.json()["id"] == account.user_id
    assert _marketing_consents(_received(fake_posthog, account.user_id)) == [False]
    assert await get_cookie_marketing_consent(account.user_id) is False


@pytest.mark.asyncio(loop_scope="session")
async def test_an_admin_acting_as_the_user_records_nothing(
    server: SpinTestServer, client: httpx.AsyncClient, fake_posthog: str
):
    user = _Account()
    admin = _Account(role="admin")
    await get_or_create_user(user.payload())
    await get_or_create_user(admin.payload())
    report = {"marketing": True, "answered_at": datetime.now(timezone.utc).isoformat()}
    acting = {"X-Act-As-User-Id": user.user_id}

    app.dependency_overrides[get_jwt_payload] = admin.payload
    app.dependency_overrides[get_user_id] = lambda: user.user_id
    reported = await client.post(
        "/api/internal/auth/user/cookie-consent", json=report, headers=acting
    )
    app.dependency_overrides[get_user_id] = lambda: admin.user_id
    signed_in = await client.post(
        "/api/internal/auth/user", json=report, headers=acting
    )

    assert (reported.status_code, signed_in.status_code) == (204, 200)
    for account in (user, admin):
        assert _marketing_consents(_received(fake_posthog, account.user_id)) == []
        assert await get_cookie_marketing_consent(account.user_id) is None


@pytest.fixture
async def client(
    fake_posthog: str, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[httpx.AsyncClient]:
    """The real app, its PostHog client sending each event to the fake as it
    is captured. Overrides are restored, not cleared: the session's
    SpinTestServer keeps its own on this app."""
    analytics = Posthog("phc_cookie_consent_e2e", host=fake_posthog, sync_mode=True)
    monkeypatch.setattr(posthog_client, "_client", analytics)
    monkeypatch.setattr(posthog_client, "_initialized", True)
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest.fixture
def fake_posthog(tmp_path: Path) -> Iterator[str]:
    """The journeys stack's fake PostHog, run as its container runs it
    (`python -m scripted_model`), at the URL this yields."""
    log = tmp_path / "scripted_model.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "scripted_model"],
            cwd=SCRIPTED_MODEL_DIR,
            env={
                **os.environ,
                "PYTHONPATH": str(SCRIPTED_MODEL_DIR),
                "PYTHONUNBUFFERED": "1",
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


async def _as(
    client: httpx.AsyncClient, account: _Account, path: str, report: dict | None
) -> httpx.Response:
    app.dependency_overrides[get_jwt_payload] = account.payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
    if report is None:
        return await client.post(path)
    return await client.post(path, json=report)


def _received(fake: str, distinct_id: str) -> list[dict]:
    query = urllib.parse.urlencode({"distinct_id": distinct_id})
    with urllib.request.urlopen(f"{fake}/__posthog__/events?{query}") as response:
        return json.load(response)["events"]


async def _refused_write(*args, **kwargs) -> int:
    raise RuntimeError("the database refused the write")


async def _lost_write(*args, **kwargs) -> int:
    """The conditional write matches no row, as when another report changed
    the answer between the read and the write."""
    return 0


def _person_properties_set(events: list[dict]) -> set[str]:
    return {key for e in events for key in (e["properties"].get("$set") or {})}


def _marketing_consents(events: list[dict]) -> list[bool]:
    return [
        e["properties"]["$set"]["marketing_consent"]
        for e in events
        if "marketing_consent" in (e["properties"].get("$set") or {})
    ]


def _last_marketing_consent(events: list[dict]) -> bool | None:
    sent = _marketing_consents(events)
    return sent[-1] if sent else None


def _url_once_up(process: subprocess.Popen[bytes], log: Path) -> str:
    deadline = time.monotonic() + FAKE_STARTUP_DEADLINE_S
    while time.monotonic() < deadline:
        if match := SERVING_ON.search(log.read_bytes()):
            return f"http://127.0.0.1:{match.group(1).decode()}"
        if process.poll() is not None:
            pytest.fail(f"the fake PostHog exited: {log.read_text()}")
        time.sleep(0.1)
    raise TimeoutError(f"the fake PostHog didn't start: {log.read_text()}")
