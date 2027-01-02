"""What is kept of what Otto saw on a computer: what each look at a window named its
elements by token, the windows that are open, and the newest screenshot."""

import base64
import io
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fakeredis.aioredis import FakeRedis
from PIL import Image

from backend.copilot.gate.seen_page import Control
from backend.copilot.sdk import computer_use_seen as seen
from backend.copilot.sdk.computer_use_approval import Place
from backend.copilot.sdk.computer_use_seen import Seen, last, remember, seen_key

_KEY = seen_key("session-1", Place(machine_id="machine-1", organization_id="org-1"))
_LOOK = {"tool": "get_window_state", "arguments": {"pid": 4821, "window_id": 12}}


@pytest.fixture
def redis():
    store = FakeRedis()
    with patch.object(seen, "get_redis_async", AsyncMock(return_value=store)):
        yield store


def _picture(size: tuple[int, int]) -> str:
    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


def _window_state(
    snapshot: str = "s1",
    *,
    elements: list[dict[str, Any]] | None = None,
    tree: str | None = None,
    picture: str | None = None,
) -> dict[str, Any]:
    structured: dict[str, Any] = {"snapshot_id": snapshot}
    if elements is not None:
        structured["elements"] = elements
    if tree is not None:
        structured["tree_markdown"] = tree
    content: list[dict[str, Any]] = [{"type": "text", "text": tree or "a window"}]
    if picture is not None:
        content.append({"type": "image", "data": picture, "mime_type": "image/png"})
    return {"is_error": False, "content": content, "structured_content": structured}


def _element(index: int, role: str, label: str, snapshot: str = "s1") -> dict:
    token = f"{snapshot}:{index}"
    return {
        "element_index": index,
        "element_token": token,
        "role": role,
        "label": label,
    }


async def _looked(result: dict[str, Any], call: dict[str, Any] = _LOOK) -> Seen:
    await remember(_KEY, call["tool"], call["arguments"], result)
    kept = await last(_KEY)
    assert kept is not None
    return kept


async def test_a_look_names_its_elements_by_their_tokens(redis):
    result = _window_state(elements=[_element(4, "Button", "Send")])

    kept = await _looked(result)

    look, control = kept.element("s1:4") or (None, None)
    assert control == Control(role="Button", label="Send")
    assert look is not None and (look.window_id, look.pid) == (12, 4821)
    assert kept.element("s1:5") is None


# The driver's default answer: its tree's text alone, in its own rows.
_TREE = (
    '- [0] frame "Checkout - Chromium" [actions=[doDefault,showContextMenu]]\n'
    '  - [5] button "Back" [actions=[press]]\n'
    '  - [21] button "Next" [actions=[press]]'
)


async def test_the_trees_text_names_nothing(redis):
    """The window writes the labels in its tree's text."""
    plain = '- frame\n  - [1] button "Save"\n  - [4] text field "To"'

    for tree in (plain, _TREE):
        await remember(
            _KEY,
            "get_window_state",
            _LOOK["arguments"],
            _window_state(tree=tree, picture=_picture((1280, 720))),
        )
        kept = await last(_KEY)

        assert kept is not None and kept.looks == ()
        assert [kept.element(f"s1:{n}") for n in (1, 4, 5, 21)] == [None] * 4


async def test_the_list_names_the_elements_whatever_the_tree_says(redis):
    elements = [_element(5, "button", "Back"), _element(21, "button", "Continue")]

    kept = await _looked(_window_state(elements=elements, tree=_TREE))

    assert kept.element("s1:21") == (
        kept.looks[0],
        Control(role="button", label="Continue"),
    )


_SPEC = {
    "name": "get_window_state",
    "input_schema": {
        "properties": {"tree_format": {"enum": ["markdown", "elements", "both"]}}
    },
}


@pytest.mark.parametrize(
    "arguments", [{"pid": 7}, {"pid": 7, "tree_format": "markdown"}]
)
def test_a_look_asks_for_the_list_as_well(arguments):
    assert seen.with_list(_SPEC, "get_window_state", arguments) == {
        **arguments,
        "tree_format": "both",
    }


@pytest.mark.parametrize(
    "spec, tool, arguments",
    [
        (_SPEC, "get_window_state", {"pid": 7, "tree_format": "elements"}),
        (_SPEC, "get_window_state", {"pid": 7, "tree_format": "both"}),
        # A look at what changed can't carry the list.
        (_SPEC, "get_window_state", {"pid": 7, "since": "s1"}),
        (_SPEC, "click", {"element_token": "s1:4"}),
        # A driver that can't send both.
        ({"name": "get_window_state", "input_schema": {}}, "get_window_state", {}),
        (None, "get_window_state", {"pid": 7}),
        # A full look brings the list anyway.
        (_SPEC, "get_window_state", {"pid": 7, "full_output": True}),
    ],
)
def test_other_calls_go_as_they_are(spec, tool, arguments):
    assert seen.with_list(spec, tool, arguments) is arguments


def test_otto_is_handed_the_tree_without_the_list_it_did_not_ask_for():
    asked = {"pid": 7}
    sent = seen.with_list(_SPEC, "get_window_state", asked)
    result = _window_state(elements=[_element(4, "button", "Send")], tree=_TREE)
    result["structured_content"]["tree_format"] = "both"

    shown = seen.as_asked(result, asked, sent)

    assert shown["structured_content"] == {
        "snapshot_id": "s1",
        "tree_markdown": _TREE,
        "tree_format": "markdown",
    }
    assert shown["content"] == result["content"]
    assert "elements" in result["structured_content"]


def test_a_list_otto_asked_for_is_handed_to_otto():
    asked = {"pid": 7, "tree_format": "elements"}
    result = _window_state(elements=[_element(4, "button", "Send")])

    assert seen.as_asked(result, asked, asked) is result


# A native dialog read with tree_format "both", as the driver answered it.
_DIALOG_TREE = (
    '- alert = "Question"\n'
    '        - label = "The last session did not end normally. Restore it?"\n'
    '        - [0] button "No" [actions=[click]]\n'
    '        - [1] button "Yes" [actions=[click]]\n'
)
_HEADER = "window_id=4194307 pid=41 elements=2 walk_ms=18 snapshot_id=s00000002"
_STALE = "Invalidated snapshots s00000001: their element_tokens are stale."


def _dialog(*, truncated: bool = False, tree: str = _DIALOG_TREE) -> dict[str, Any]:
    return {
        "is_error": False,
        "content": [
            {"type": "text", "text": f"{_HEADER}\n\n{tree}"},
            {"type": "text", "text": _STALE},
        ],
        "structured_content": {
            "snapshot_id": "s00000002",
            "tree_format": "both",
            "tree_markdown": tree,
            "truncated": truncated,
            "elements": [
                _element(0, "button", "No", "s00000002"),
                _element(1, "button", "Yes", "s00000002"),
            ],
        },
    }


def test_otto_reads_the_line_the_default_look_gives_on_writing_a_token():
    asked = {"pid": 41}

    shown = seen.as_asked(_dialog(), asked, seen.with_list(_SPEC, _LOOK["tool"], asked))

    hint = 'element_token for row [N] = s00000002:N (row [1] is "s00000002:1")'
    assert [block["text"] for block in shown["content"]] == [
        f"{_HEADER}\n{hint}\n\n{_DIALOG_TREE}",
        _STALE,
    ]
    assert "elements" not in shown["structured_content"]


def test_a_cut_look_says_where_it_stops():
    asked = {"pid": 41}

    shown = seen.as_asked(
        _dialog(truncated=True), asked, seen.with_list(_SPEC, _LOOK["tool"], asked)
    )

    assert shown["content"][0]["text"].splitlines()[1] == (
        'element_token for row [N] = s00000002:N (row [1] is "s00000002:1"); this '
        "read stops at row [1], so rows past it from a larger read are not in "
        "s00000002"
    )


def test_an_empty_tree_gets_no_line_on_tokens():
    asked = {"pid": 41}
    empty = _dialog(tree="")

    shown = seen.as_asked(empty, asked, seen.with_list(_SPEC, _LOOK["tool"], asked))

    assert shown["content"] == empty["content"]


async def test_the_drivers_remark_on_a_thing_out_of_view_is_no_name(redis):
    remark = (
        "off-screen: scroll it into view before a pixel action; element actions "
        "still reach it"
    )
    elements = [_element(3, "button", remark), _element(4, "button", f"Send {remark}")]

    kept = await _looked(_window_state(elements=elements))

    assert [kept.element(f"s1:{n}") for n in (3, 4)] == [
        (kept.looks[0], Control(role="button", label="")),
        (kept.looks[0], Control(role="button", label="Send")),
    ]


async def test_a_role_that_is_no_word_is_left_out_and_a_long_label_is_cut(redis):
    elements = [_element(1, 'Button "x"', "Send"), _element(2, "Button", "y" * 500)]

    kept = await _looked(_window_state(elements=elements))

    assert kept.element("s1:1") == (kept.looks[0], Control(role="", label="Send"))
    _, long = kept.element("s1:2") or (None, None)
    assert long is not None and len(long.label) == 200


async def test_so_many_elements_are_kept_of_a_look(redis):
    elements = [_element(n, "Button", f"b{n}") for n in range(seen._MOST_ELEMENTS + 5)]

    kept = await _looked(_window_state(elements=elements))

    assert len(kept.looks[0].elements) == seen._MOST_ELEMENTS


async def test_the_last_few_looks_are_kept_and_the_same_look_again_replaces_itself(
    redis,
):
    for n in range(seen._MOST_LOOKS + 1):
        snapshot = f"s{n}"
        result = _window_state(
            snapshot, elements=[_element(1, "Button", snapshot, snapshot)]
        )
        await _looked(result)
    again = _window_state("s3", elements=[_element(1, "Button", "again", "s3")])

    kept = await _looked(again)

    assert [look.snapshot for look in kept.looks] == ["s3", "s4", "s2", "s1"]
    assert kept.element("s0:1") is None
    assert kept.element("s3:1") == (
        kept.looks[0],
        Control(role="Button", label="again"),
    )


async def test_the_windows_that_are_listed_are_kept(redis):
    listed = {
        "is_error": False,
        "content": [{"type": "text", "text": "2 windows"}],
        "structured_content": {
            "windows": [
                {"window_id": 12, "pid": 4821, "app_name": "Mail", "title": "Inbox"},
                {"window_id": "13", "pid": 4821, "app_name": "Mail", "title": "x"},
                {"window_id": 14, "app_name": 7, "title": None},
            ]
        },
    }

    kept = await _looked(listed, {"tool": "list_windows", "arguments": {}})

    assert kept.window(12) == seen.Window(app="Mail", title="Inbox", pid=4821)
    assert kept.window(14) == seen.Window()
    assert kept.window(13) is None
    assert kept.app_of(4821) == "Mail"


async def test_the_newest_screenshot_is_kept_at_a_size_jev_takes(redis):
    kept = await _looked(_window_state(elements=[], picture=_picture((2560, 1440))))

    assert kept.screenshot is not None and kept.screenshot_of == 12
    raw = base64.b64decode(kept.screenshot.data_base64)
    with Image.open(io.BytesIO(raw)) as image:
        assert image.size == (1568, 882)


async def test_a_screenshot_that_cannot_be_read_leaves_none(redis):
    await _looked(_window_state(elements=[], picture=_picture((1280, 720))))

    kept = await _looked(_window_state("s2", elements=[], picture="not base64!"))

    assert kept.screenshot is None


async def test_an_answer_without_a_picture_leaves_the_newest_one(redis):
    await _looked(_window_state(elements=[], picture=_picture((1280, 720))))
    listed = {
        "is_error": False,
        "content": [{"type": "text", "text": "1 window"}],
        "structured_content": {"windows": [{"window_id": 12, "title": "Inbox"}]},
    }

    kept = await _looked(listed, {"tool": "list_windows", "arguments": {}})

    assert kept.screenshot is not None and kept.screenshot_of == 12


async def test_a_screenshot_that_was_kept_wrong_leaves_the_names(redis):
    await _looked(_window_state(elements=[_element(4, "Button", "Send")]))
    await redis.set(seen._SCREEN + _KEY, b"{not json")

    kept = await last(_KEY)

    assert kept is not None and kept.screenshot is None
    assert kept.element("s1:4") is not None


async def test_a_failed_call_keeps_nothing(redis):
    failed = _window_state(elements=[_element(4, "Button", "Send")])
    failed["is_error"] = True

    await remember(_KEY, "get_window_state", {"pid": 1, "window_id": 2}, failed)

    assert await last(_KEY) is None


async def test_a_script_can_have_looked_unseen_so_no_look_counts_after_one(redis):
    await _looked(_window_state(elements=[_element(4, "Button", "Send")]))

    kept = await _looked(
        {"is_error": False, "content": [{"type": "text", "text": "done"}]},
        {"tool": "run_script", "arguments": {"script": "return 1"}},
    )

    assert kept.element("s1:4") is None


async def test_a_read_that_fails_is_unread():
    broken = AsyncMock(side_effect=ConnectionError("Redis is away"))
    with patch.object(seen, "get_redis_async", broken):
        assert await last(_KEY) is None


async def test_a_write_that_fails_forgets_what_was_kept(redis):
    """Else the look before would lend its names to this one's tokens."""
    await _looked(_window_state(elements=[_element(4, "Button", "Send")]))

    with patch.object(redis, "setex", AsyncMock(side_effect=ConnectionError("away"))):
        await remember(_KEY, "get_window_state", {}, _window_state("s2", elements=[]))

    assert await last(_KEY) is None


async def test_a_fault_while_keeping_forgets_and_never_reaches_the_call(redis):
    """The call has run by then: its answer still goes back to Otto."""
    await _looked(_window_state(elements=[_element(4, "Button", "Send")]))

    with patch.object(seen, "_look_of", side_effect=RuntimeError("a bug")):
        await remember(_KEY, "get_window_state", {}, _window_state("s2", elements=[]))

    assert await last(_KEY) is None


async def test_each_chat_and_computer_keeps_its_own(redis):
    await _looked(_window_state(elements=[_element(4, "Button", "Send")]))

    other = seen_key(
        "session-2", Place(machine_id="machine-1", organization_id="org-1")
    )
    elsewhere = seen_key(
        "session-1", Place(machine_id="machine-2", organization_id="org-1")
    )

    assert await last(other) is None
    assert await last(elsewhere) is None
