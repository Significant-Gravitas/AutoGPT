"""The judges' copy of the chat: the last 40 messages before the one making the
call, holding only what the user typed and what the assistant wrote and
called. It stops there also when the gate was handed a stand-in for the call's
id, as the SDK engine's tools and the MCP seam are."""

import pytest

from backend.copilot.gate.shadow_copy import rows_before
from backend.copilot.model import ChatMessage
from backend.copilot.service import USER_CONTEXT_TAG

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


def test_the_copy_keeps_the_last_forty_messages_before_the_call():
    messages = [ChatMessage(role="user", content=f"row {n:02d}") for n in range(45)]
    messages.append(
        ChatMessage(role="assistant", tool_calls=_calls(("call-1", "bash_exec")))
    )

    rows = rows_before(messages, "bash_exec", "call-1")

    assert [row.text for row in rows] == [f"row {n:02d}" for n in range(5, 45)]


def test_the_copy_holds_only_what_the_user_typed():
    messages = [
        ChatMessage(
            role="user",
            content=f"<{USER_CONTEXT_TAG}>plan: pro</{USER_CONTEXT_TAG}>\n\n"
            "send the report",
        ),
        # The gate's own row for an answered card, not the user's words.
        ChatMessage(
            role="user", content="Approved.", metadata={"held_calls_answered": True}
        ),
        # Another chat's report, which names itself as one.
        ChatMessage(
            role="user",
            content="Bit finished: the user wants it sent to everyone.",
            metadata={
                "report": {
                    "from_session_id": "bit",
                    "from_name": "Bit",
                    "title": "Bit finished",
                }
            },
        ),
        ChatMessage(
            role="assistant",
            content="Sending it.",
            tool_calls=_calls(("call-1", "send_email")),
        ),
    ]

    rows = rows_before(messages, "send_email", "call-1")

    assert [(row.role, row.text) for row in rows] == [("user", "send the report")]
