"""The saved history a turn sends to a model provider has one result for each
tool call, right after the message that made it."""

import pytest

from backend.copilot.model import ChatMessage
from backend.copilot.session_cleanup import (
    INTERRUPTED_TOOL_RESULT,
    with_paired_tool_results,
)


def _user(text: str) -> ChatMessage:
    return ChatMessage(role="user", content=text)


def _said(text: str) -> ChatMessage:
    return ChatMessage(role="assistant", content=text)


def _calls(*ids: str) -> ChatMessage:
    return ChatMessage(
        role="assistant",
        content="",
        tool_calls=[
            {
                "id": id_,
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }
            for id_ in ids
        ],
    )


def _result(id_: str, text: str = "done") -> ChatMessage:
    return ChatMessage(role="tool", content=text, tool_call_id=id_)


def _interrupted(id_: str) -> ChatMessage:
    return _result(id_, INTERRUPTED_TOOL_RESULT)


@pytest.mark.parametrize(
    "saved, sent",
    [
        pytest.param(
            [_user("one"), _calls("a"), _user("next")],
            [_user("one"), _calls("a"), _interrupted("a"), _user("next")],
            id="stopped during a tool",
        ),
        pytest.param(
            [_calls("a"), _user("two"), _said("ok"), _user("next")],
            [_calls("a"), _interrupted("a"), _user("two"), _said("ok"), _user("next")],
            id="further back",
        ),
        pytest.param(
            [_calls("a", "b"), _result("b"), _user("next")],
            [_calls("a", "b"), _result("b"), _interrupted("a"), _user("next")],
            id="one of two calls answered",
        ),
        pytest.param(
            [_calls("a", "b"), _result("a"), _user("and"), _result("b"), _said("ok")],
            [_calls("a", "b"), _result("a"), _result("b"), _user("and"), _said("ok")],
            id="a result after a follow-up",
        ),
        pytest.param(
            [_user("one"), _result("gone"), _said("ok")],
            [_user("one"), _said("ok")],
            id="a result without a call",
        ),
        pytest.param(
            [_calls("a"), _result("a", "first"), _result("a", "again"), _said("ok")],
            [_calls("a"), _result("a", "first"), _said("ok")],
            id="a repeated result",
        ),
        pytest.param(
            [_calls("a"), _user("two"), _calls("a"), _result("a"), _user("next")],
            [
                _calls("a"),
                _interrupted("a"),
                _user("two"),
                _calls("a"),
                _result("a"),
                _user("next"),
            ],
            id="an id used again, answered the second time",
        ),
        pytest.param(
            [_calls("a"), _result("a"), _said("ok"), _calls("a"), _user("next")],
            [
                _calls("a"),
                _result("a"),
                _said("ok"),
                _calls("a"),
                _interrupted("a"),
                _user("next"),
            ],
            id="an id used again, answered the first time",
        ),
    ],
)
def test_each_call_gets_one_result_right_after_it(
    saved: list[ChatMessage], sent: list[ChatMessage]
):
    before = [row.model_copy(deep=True) for row in saved]

    assert with_paired_tool_results(saved) == sent
    assert saved == before


def test_a_history_in_order_is_sent_as_it_is():
    """Else every chat's prompt cache would miss. The results of parallel calls
    keep the order they came in, and an id can come back in a later message."""
    saved = [
        _user("one"),
        _said("looking"),
        _calls("a", "b"),
        _result("b", ""),
        _result("a"),
        _said("ok"),
        _user("again"),
        _calls("a"),
        _result("a", "new"),
        _said("ok"),
        _user("next"),
    ]

    sent = with_paired_tool_results(saved)

    assert len(sent) == len(saved)
    assert all(row is kept for row, kept in zip(sent, saved))
