"""The judges' copy of the chat stops before the message making the call, also
when the gate was handed a stand-in for the call's id, as the SDK engine's
tools and the MCP seam are."""

import pytest

from backend.copilot.gate.shadow_copy import rows_before
from backend.copilot.model import ChatMessage

_STAND_IN = "sdk-0123456789ab"
_EARLIER = [
    ("user", "clean up the repo"),
    ("assistant", "Listing first."),
    ("call", "{}"),
]


def _calls(*calls: tuple[str, str]) -> list[dict]:
    return [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": "{}"},
        }
        for call_id, name in calls
    ]


def _chat(*newest: ChatMessage) -> list[ChatMessage]:
    """A step that has its result, then ``newest``."""
    return [
        ChatMessage(role="user", content="clean up the repo"),
        ChatMessage(
            role="assistant",
            content="Listing first.",
            tool_calls=_calls(("toolu_0", "bash_exec")),
        ),
        ChatMessage(role="tool", content="a.txt", tool_call_id="toolu_0"),
        *newest,
    ]


@pytest.mark.parametrize(
    "messages, expected",
    [
        # Stored before it ran, as the SDK engine stores it: cut before it.
        (
            _chat(
                ChatMessage(
                    role="assistant",
                    content="Removing it.",
                    tool_calls=_calls(("toolu_1", "bash_exec")),
                )
            ),
            _EARLIER,
        ),
        # Beside a parallel call that already has its result.
        (
            _chat(
                ChatMessage(
                    role="assistant",
                    content="Both at once.",
                    tool_calls=_calls(
                        ("toolu_1", "web_fetch"), ("toolu_2", "bash_exec")
                    ),
                ),
                ChatMessage(role="tool", content="page", tool_call_id="toolu_1"),
            ),
            _EARLIER,
        ),
        # Not stored yet: the newest call to the tool already has its result.
        (_chat(), _EARLIER),
        # A call to another tool still waiting for its result is not this one.
        (
            _chat(
                ChatMessage(
                    role="assistant",
                    content="Fetching.",
                    tool_calls=_calls(("toolu_1", "web_fetch")),
                )
            ),
            [*_EARLIER, ("assistant", "Fetching."), ("call", "{}")],
        ),
    ],
    ids=["stored", "parallel", "not_stored", "other_tool"],
)
def test_with_a_stand_in_the_copy_stops_before_the_call_awaiting_its_result(
    messages, expected
):
    rows = rows_before(messages, "bash_exec", _STAND_IN)

    assert [(row.role, row.text) for row in rows] == expected
