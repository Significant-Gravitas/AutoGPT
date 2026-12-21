import os
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
from posthog import Posthog

from backend.api.features.user.posthog_e2e_test_support import (
    SCRIPTED_MODEL_DIR,
    url_once_up,
)
from backend.api.rest_api import app
from backend.util import posthog_client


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
            yield url_once_up(process, log)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
