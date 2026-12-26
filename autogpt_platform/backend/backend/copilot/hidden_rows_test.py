from collections.abc import Callable

import pytest

from backend.api.features.onboarding_dump.interview_details import interview_lines
from backend.api.features.onboarding_dump.plan_context import typed_turns
from backend.copilot.gate.shadow_copy import rows_before
from backend.copilot.hidden_rows import (
    MODEL_CONTENT_KEY,
    is_hidden_from_model,
    visible_to_model,
)
from backend.copilot.markers import append_error_marker
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.onboarding_interview_scope import recent_turns
from backend.copilot.stream_registry import CANCELLED_MESSAGE
from backend.copilot.tools.expert_chats import _render


def test_only_an_explicit_flag_hides_a_row():
    assert is_hidden_from_model({"hidden_from_model": True})
    assert not is_hidden_from_model({"hidden_from_model": "true"})
    assert not is_hidden_from_model({"kind": "expert_run"})
    assert not is_hidden_from_model(None)


def test_visible_to_model_keeps_order_and_drops_only_flagged_rows():
    rows = [
        ChatMessage(role="user", content="a"),
        ChatMessage(
            role="assistant", content="b", metadata={"hidden_from_model": True}
        ),
        ChatMessage(role="assistant", content="c", metadata={"kind": "expert_run"}),
    ]

    assert [m.content for m in visible_to_model(rows)] == ["a", "c"]


def test_a_row_with_tool_calls_is_kept_even_when_it_starts_like_a_marker():
    """Without it, the result of its call would be left on its own."""
    chat = ChatSession.new("user-1", dry_run=False)
    append_error_marker(chat, CANCELLED_MESSAGE, retryable=False)
    [row] = chat.messages
    row.tool_calls = [{"id": "a", "type": "function", "function": {"name": "Read"}}]
    result = ChatMessage(role="tool", content="done", tool_call_id="a")

    assert visible_to_model([row, result]) == [row, result]


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda chat: visible_to_model(chat.messages), id="engines"),
        pytest.param(
            lambda chat: rows_before(chat.messages, "lookup", "call"), id="judges"
        ),
        pytest.param(
            lambda chat: [
                _render(row, include_tool_results=True) for row in chat.messages
            ],
            id="another expert",
        ),
        pytest.param(recent_turns, id="interview scope"),
        pytest.param(interview_lines, id="interview details"),
        pytest.param(lambda chat: list(typed_turns(chat.messages)), id="plan"),
    ],
)
@pytest.mark.parametrize("retryable", [False, True])
def test_no_model_reads_the_marker_of_a_stopped_or_failed_reply(
    read: Callable[[ChatSession], object], retryable: bool
):
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = [
        ChatMessage(role="user", content="plan my week"),
        ChatMessage(role="assistant", content="Looking at"),
    ]
    append_error_marker(chat, CANCELLED_MESSAGE, retryable=retryable)
    chat.messages.append(ChatMessage(role="user", content="just Monday"))
    for sequence, row in enumerate(chat.messages):
        row.sequence = sequence

    seen = str(read(chat))

    assert "just Monday" in seen and "Looking at" in seen
    assert CANCELLED_MESSAGE not in seen


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda chat: visible_to_model(chat.messages), id="engines"),
        pytest.param(
            lambda chat: rows_before(chat.messages, "lookup", "call"), id="judges"
        ),
        pytest.param(
            lambda chat: [
                _render(row, include_tool_results=True) for row in chat.messages
            ],
            id="another expert",
        ),
    ],
)
def test_a_model_reads_a_rows_model_copy_in_place_of_its_text(
    read: Callable[[ChatSession], object],
):
    """The morning briefing shows a builder workflow's graph title, which a
    reply in its chat must not send to the model provider."""
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = [
        ChatMessage(
            role="assistant",
            content="- Q3 Acme pricing — completed",
            metadata={
                "kind": "morning_briefing",
                MODEL_CONTENT_KEY: "- Workflow task — completed",
            },
        ),
        ChatMessage(role="user", content="what did it find?"),
    ]
    for sequence, row in enumerate(chat.messages):
        row.sequence = sequence

    seen = str(read(chat))

    assert "Workflow task" in seen and "what did it find?" in seen
    assert "Q3 Acme pricing" not in seen
    # The stored row, which the user's chat shows, keeps its text.
    assert chat.messages[0].content == "- Q3 Acme pricing — completed"
