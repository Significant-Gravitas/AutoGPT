"""Tests for what a Live Activity shows and the push that carries it."""

import pytest

from backend.copilot.response_model import (
    StreamTextDelta,
    StreamToolDisplayAvailable,
    StreamToolInputAvailable,
    StreamToolInputStart,
    ToolDisplayData,
)
from backend.notifications.push.live_activity_content import (
    DISMISS_AFTER_SECONDS,
    STALE_AFTER_SECONDS,
    UNNAMED_STEP,
    ActivityContent,
    StepTracker,
    apns_payload,
    first_line,
)


def display(call_id: str, name: str) -> StreamToolDisplayAvailable:
    return StreamToolDisplayAvailable(
        id=call_id, data=ToolDisplayData(toolCallId=call_id, displayName=name)
    )


def checklist(*statuses: str) -> StreamToolInputAvailable:
    return StreamToolInputAvailable(
        toolCallId="todo",
        toolName="TodoWrite",
        input={
            "todos": [
                {"content": f"Task {i}", "activeForm": f"Doing {i}", "status": s}
                for i, s in enumerate(statuses, start=1)
            ]
        },
    )


def test_a_step_shows_its_name_once_the_tool_names_itself():
    tracker = StepTracker()

    assert tracker.observe(StreamToolInputStart(toolCallId="c1", toolName="gmail"))
    assert tracker.content.text == UNNAMED_STEP
    assert tracker.observe(display("c1", "Reading your inbox"))
    assert tracker.content.text == "Reading your inbox"
    # Text and repeats change nothing the lock screen shows.
    assert not tracker.observe(StreamTextDelta(id="t", delta="Hi"))
    assert not tracker.observe(display("c1", "Reading your inbox"))


def test_a_name_for_an_earlier_step_does_not_replace_the_current_one():
    tracker = StepTracker()
    tracker.observe(StreamToolInputStart(toolCallId="c1", toolName="gmail"))
    tracker.observe(StreamToolInputStart(toolCallId="c2", toolName="web_search"))

    assert not tracker.observe(display("c1", "Reading your inbox"))
    assert tracker.content.text == UNNAMED_STEP


@pytest.mark.parametrize(
    "statuses,step,steps,text",
    [
        (
            ("completed", "completed", "in_progress", "pending", "pending"),
            3,
            5,
            "Doing 3",
        ),
        (("in_progress", "pending"), 1, 2, "Doing 1"),
        (("completed", "completed"), 2, 2, None),
        (("pending", "pending"), 1, 2, None),
    ],
)
def test_the_checklist_gives_the_step_count(statuses, step, steps, text):
    tracker = StepTracker()

    tracker.observe(StreamToolInputStart(toolCallId="todo", toolName="TodoWrite"))
    tracker.observe(checklist(*statuses))

    assert (tracker.content.step, tracker.content.steps) == (step, steps)
    assert tracker.content.text == text


def test_an_empty_checklist_clears_the_step_count():
    tracker = StepTracker()
    tracker.observe(checklist("completed", "in_progress"))

    assert tracker.observe(
        StreamToolInputAvailable(
            toolCallId="todo", toolName="TodoWrite", input={"todos": []}
        )
    )
    assert (tracker.content.step, tracker.content.steps) == (None, None)


def test_a_malformed_checklist_is_ignored():
    tracker = StepTracker()
    bad = StreamToolInputAvailable(
        toolCallId="todo", toolName="TodoWrite", input={"todos": "nope"}
    )

    assert not tracker.observe(bad)


def test_first_line_skips_code_and_markup():
    reply = "```python\nprint('x')\n```\n\n## **Sent** the [draft](https://x.y)\nMore"

    assert first_line(reply) == "Sent the draft"
    assert first_line("") is None
    assert first_line("x" * 200) is not None
    assert len(first_line("word " * 50) or "") <= 80


def test_update_payload_shape():
    content = ActivityContent(text="Reading your inbox", step=3, steps=5)

    payload = apns_payload(content, event="update", show_previews=True, timestamp=100)

    assert payload == {
        "aps": {
            "timestamp": 100,
            "event": "update",
            "content-state": {
                "phase": "working",
                "text": "Reading your inbox",
                "step": 3,
                "steps": 5,
            },
            "stale-date": 100 + STALE_AFTER_SECONDS,
        }
    }


def test_end_payload_keeps_the_text_off_the_lock_screen_without_previews():
    content = ActivityContent(phase="done", text="Sent the draft", ended_at=99.5)

    payload = apns_payload(content, event="end", show_previews=False, timestamp=100)

    assert payload == {
        "aps": {
            "timestamp": 100,
            "event": "end",
            "content-state": {"phase": "done", "endedAt": 99.5},
            "dismissal-date": 100 + DISMISS_AFTER_SECONDS,
        }
    }


def test_previews_off_sends_the_phase_alone():
    content = ActivityContent(text="Reading your inbox", step=2, steps=3)

    payload = apns_payload(content, event="update", show_previews=False, timestamp=100)

    assert payload["aps"]["content-state"] == {"phase": "working"}
