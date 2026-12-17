"""For tests of the task events: catch what would go to PostHog, and turn
tasks on or off for every account.

Tests run with no PostHog key, so nothing is sent unless a test gives
analytics a client: ``capture_events`` gives it a mock and returns the mock's
``capture``. ``switch_tasks`` uses the dev override, and leaves PostHog's
flags unconfigured for the switch, so nobody is in the test group and no
flag definitions are fetched.
"""

from typing import Any
from unittest.mock import Mock

import pytest

from backend.copilot.tasks import gating
from backend.util import posthog_client

TASK_EVENT_PREFIX = "expert_task_"


def capture_events(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock()
    monkeypatch.setattr(posthog_client, "get_posthog_client", lambda: client)
    return client.capture


def switch_tasks(monkeypatch: pytest.MonkeyPatch, *, on: bool) -> None:
    monkeypatch.setenv("FORCE_FLAG_EXPERT_TASKS", "true" if on else "false")
    monkeypatch.setattr(gating, "flags_configured", lambda: False)
    gating.clear_tasks_enabled_cache()


def sent(capture: Mock, event: str) -> list[dict[str, Any]]:
    """The properties of every *event* captured, in order."""
    return [
        call.kwargs["properties"]
        for call in capture.call_args_list
        if call.kwargs["event"] == event
    ]


def task_events(capture: Mock) -> list[str]:
    """The name of every task event captured, in order."""
    return [
        call.kwargs["event"]
        for call in capture.call_args_list
        if str(call.kwargs["event"]).startswith(TASK_EVENT_PREFIX)
    ]
