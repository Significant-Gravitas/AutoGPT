from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest

from backend.api.features.user.posthog_e2e_test_support import (
    fake_posthog_running,
    send_analytics_to,
)
from backend.api.rest_api import app


@pytest.fixture
async def client(
    fake_posthog: str, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[httpx.AsyncClient]:
    """The real app, its PostHog client sending each event to the fake as it
    is captured. Overrides are restored, not cleared: the session's
    SpinTestServer keeps its own on this app."""
    send_analytics_to(fake_posthog, monkeypatch, key="phc_cookie_consent_e2e")
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest.fixture
def fake_posthog(tmp_path: Path) -> Iterator[str]:
    """The journeys stack's fake PostHog, at the URL this yields."""
    with fake_posthog_running(tmp_path) as url:
        yield url
