"""What the end-to-end tests of what reaches PostHog share: an account, a
request as it, and what the journeys stack's fake PostHog
(autogpt_platform/scripted_model) received. The fake itself and the app's
client sending to it are fixtures (conftest.py)."""

import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import httpx
import pytest
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.rest_api import app

SCRIPTED_MODEL_DIR = Path(__file__).resolve().parents[5] / "scripted_model"
FAKE_STARTUP_DEADLINE_S = 30
SERVING_ON = re.compile(rb"serving on [^ ]*:(\d+) ")


class Account:
    def __init__(self, role: str = "user", label: str = "cookie-consent") -> None:
        self.user_id = str(uuid.uuid4())
        self.email = f"{label}-e2e-{self.user_id}@example.com"
        self.role = role

    def payload(self) -> dict[str, str]:
        return {"sub": self.user_id, "role": self.role, "email": self.email}


async def post_as(
    client: httpx.AsyncClient, account: Account, path: str, report: dict | None
) -> httpx.Response:
    sign_in_as(account)
    if report is None:
        return await client.post(path)
    return await client.post(path, json=report)


def sign_in_as(account: Account) -> None:
    """The app's requests come from *account* from here on."""
    app.dependency_overrides[get_jwt_payload] = account.payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id


def received(fake: str, distinct_id: str) -> list[dict]:
    query = urllib.parse.urlencode({"distinct_id": distinct_id})
    with urllib.request.urlopen(f"{fake}/__posthog__/events?{query}") as response:
        return json.load(response)["events"]


def url_once_up(process: subprocess.Popen[bytes], log: Path) -> str:
    deadline = time.monotonic() + FAKE_STARTUP_DEADLINE_S
    while time.monotonic() < deadline:
        if match := SERVING_ON.search(log.read_bytes()):
            return f"http://127.0.0.1:{match.group(1).decode()}"
        if process.poll() is not None:
            pytest.fail(f"the fake PostHog exited: {log.read_text()}")
        time.sleep(0.1)
    raise TimeoutError(f"the fake PostHog didn't start: {log.read_text()}")
