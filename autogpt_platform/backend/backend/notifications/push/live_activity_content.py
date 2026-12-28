"""What an iPhone Live Activity shows for a chat turn, read from the turn's
stream the way the app's chat reads its steps (mobile-app
``src/features/chat/steps.ts``).

No I/O: everything here is pure, so the copy and the payload can be tested
as tables. The content state's keys match ``TaskActivityAttributes.ContentState``
in the app's widget extension, which decodes it.
"""

import re
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamToolDisplayAvailable,
    StreamToolInputAvailable,
    StreamToolInputStart,
)
from backend.notifications.push.compose import plain_preview

ActivityPhase = Literal["working", "needs_you", "done", "failed", "stopped"]
ActivityEvent = Literal["update", "end"]

# A lock screen line, not a paragraph.
TEXT_LIMIT = 80
# What the app shows for a step whose tool has not named itself yet.
UNNAMED_STEP = "Working on it"
# Steps the app hides; the checklist one feeds the step count instead.
_CHECKLIST_TOOL = "todowrite"
# A working activity with no news for this long shows as out of date.
STALE_AFTER_SECONDS = 15 * 60
# How long a finished activity stays on the lock screen.
DISMISS_AFTER_SECONDS = 30 * 60

_FENCED_CODE = re.compile(r"(```|~~~).*?(\1|\Z)", re.DOTALL)


class ActivityContent(BaseModel):
    phase: ActivityPhase = "working"
    # A step, a question or the result's first line. With previews off the
    # push carries none of it, nor the step count: the phase alone.
    text: str | None = None
    step: int | None = None
    steps: int | None = None
    # Unix seconds, once the turn is over.
    ended_at: float | None = None

    def content_state(self, show_previews: bool) -> dict[str, Any]:
        state: dict[str, Any] = {"phase": self.phase}
        if show_previews and self.text:
            state["text"] = self.text
        if show_previews and self.step is not None and self.steps:
            state["step"] = self.step
            state["steps"] = self.steps
        if self.ended_at is not None:
            state["endedAt"] = self.ended_at
        return state


def apns_payload(
    content: ActivityContent,
    *,
    event: ActivityEvent,
    show_previews: bool,
    timestamp: int,
) -> dict[str, Any]:
    """The body of an APNs ``liveactivity`` push. A later timestamp wins on
    the phone, so an update that arrives late never covers a newer one."""
    aps: dict[str, Any] = {
        "timestamp": timestamp,
        "event": event,
        "content-state": content.content_state(show_previews),
    }
    if event == "end":
        aps["dismissal-date"] = timestamp + DISMISS_AFTER_SECONDS
    else:
        aps["stale-date"] = timestamp + STALE_AFTER_SECONDS
    return {"aps": aps}


def first_line(markdown: str | None) -> str | None:
    """The first line of a reply that reads as text, as plain text."""
    if not markdown:
        return None
    for line in _FENCED_CODE.sub("\n", markdown).splitlines():
        text = plain_preview(line, TEXT_LIMIT)
        if text:
            return text
    return None


class StepTracker:
    """Follows one turn's tool calls and checklist into an ActivityContent."""

    def __init__(self) -> None:
        self._labels: dict[str, str] = {}
        self._current_call: str | None = None
        self.content = ActivityContent()

    def observe(self, chunk: StreamBaseResponse) -> bool:
        """Read one stream chunk; True when what the activity shows changed."""
        before = self.content
        match chunk:
            case StreamToolInputStart(toolCallId=call_id, toolName=name):
                if name.lower() != _CHECKLIST_TOOL:
                    self._current_call = call_id
                    self._show(self._labels.get(call_id, UNNAMED_STEP))
            case StreamToolDisplayAvailable(data=data):
                self._labels[data.toolCallId] = data.displayName
                if data.toolCallId == self._current_call:
                    self._show(data.displayName)
            case StreamToolInputAvailable(toolName=name, input=tool_input):
                if name.lower() == _CHECKLIST_TOOL:
                    self._read_checklist(tool_input)
        return self.content != before

    def _show(self, text: str) -> None:
        self.content = self.content.model_copy(
            update={"text": plain_preview(text, TEXT_LIMIT) or UNNAMED_STEP}
        )

    def _read_checklist(self, tool_input: dict[str, Any]) -> None:
        try:
            todos = _Checklist.model_validate(tool_input).todos
        except ValidationError:
            return
        if not todos:
            # An empty list replaces the checklist: no count to show.
            self.content = self.content.model_copy(update={"step": None, "steps": None})
            return
        done = sum(1 for todo in todos if todo.status == "completed")
        running = next((t for t in todos if t.status == "in_progress"), None)
        step = min(len(todos), done + 1) if running else max(1, done)
        self.content = self.content.model_copy(
            update={"step": step, "steps": len(todos)}
        )
        if running and running.activeForm.strip():
            self._show(running.activeForm)


class _Todo(BaseModel):
    activeForm: str = ""
    status: str = "pending"


class _Checklist(BaseModel):
    todos: list[_Todo]
