"""What a stub PostHog client was sent, for tests of the events code sends. The
``posthog_capture`` fixture that installs the stub is in
``backend/api/conftest.py``."""

from unittest.mock import Mock


def sent_properties(capture: Mock, event: str) -> list[dict]:
    """The properties of each ``event`` sent, in order."""
    return [
        c.kwargs["properties"]
        for c in capture.call_args_list
        if c.kwargs["event"] == event
    ]


def sent_distinct_ids(capture: Mock, event: str) -> list[str]:
    """Who each ``event`` was sent for, in order."""
    return [
        c.kwargs["distinct_id"]
        for c in capture.call_args_list
        if c.kwargs["event"] == event
    ]
