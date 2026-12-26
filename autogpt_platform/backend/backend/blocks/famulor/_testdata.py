"""Canned Famulor objects shared by the inline block tests and unit tests."""

from ._types import FamulorAssistant, FamulorCall, FamulorCallStarted

TEST_ASSISTANT_ID = "6f1c2b8e-4d0a-4c2e-9b7a-1e5f3d2c4a10"
TEST_CALL_ID = "0b9d7c1a-3e2f-4a5b-8c6d-7e8f9a0b1c2d"

TEST_ASSISTANT = FamulorAssistant(
    id=TEST_ASSISTANT_ID,
    name="Appointment reminder",
    is_active=True,
    mode="pipeline",
    tags=["reminders"],
)

TEST_CALL = FamulorCall(
    id=TEST_CALL_ID,
    assistant_id=TEST_ASSISTANT_ID,
    direction="outbound",
    status="completed",
    from_number="+4930123456",
    to_number="+4930654321",
    started_at="2026-12-01T09:00:00Z",
    ended_at="2026-12-01T09:02:05Z",
    duration_sec=125,
    summary="The customer confirmed the appointment on Friday at 10:00.",
    sentiment="positive",
    success=True,
    recording_url=None,
    created_at="2026-12-01T08:59:58Z",
)

TEST_TRANSCRIPT = "assistant: Hello, this is a reminder.\nuser: Yes, Friday works."

TEST_CALL_STARTED = FamulorCallStarted(call_id=TEST_CALL_ID, status="queued")
