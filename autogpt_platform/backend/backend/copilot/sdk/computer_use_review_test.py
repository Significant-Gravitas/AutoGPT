"""Computer use on an account without the approval system asks on a review
card, and runs only on the user's yes there.

End to end through the SDK's MCP wrapper, the computer-use handler, the
review card's code and the ``resume_capability`` tool, with the review table
and the shim faked (``computer_use_reviews_harness_test``). The input is
Otto's call and the user's answer; the output is the card the user sees, what
the shim is asked to run, and what Otto reads back.
"""

import asyncio
import base64
import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import ReviewStatus

import backend.copilot.sdk.computer_use_asking as asking
import backend.copilot.sdk.computer_use_tools as tools
from backend.copilot.context import _current_permissions
from backend.copilot.gate import chat_rules, held
from backend.copilot.model import ChatSession
from backend.copilot.permissions import CopilotPermissions
from backend.copilot.response_model import StreamToolOutputAvailable
from backend.copilot.sdk import tool_adapter
from backend.copilot.sdk.computer_use_approval import (
    clipboard_subject_key,
    disk_subject_key,
    use_subject_key,
)
from backend.copilot.sdk.computer_use_approval_test import (
    _CATALOG,
    _CLICK,
    _COPY,
    _FILE,
    _LONG_SCRIPT,
    _PASTE,
    _SEE,
    _THE_COMPUTERS_OWN_ERROR,
    _call_as_otto,
    _no_answer,
    _refused,
    _sent,
    _session,
    a_connected_computer,
)
from backend.copilot.sdk.computer_use_approvals_harness_test import Approvals
from backend.copilot.sdk.computer_use_reviews_harness_test import Reviews
from backend.copilot.tool_display import tool_display_context
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools.local_pc_shim import LocalPCShim

_GATE = "backend.copilot.gate"
_USE = use_subject_key("machine-1")
_USE_NODE = f"copilot-computer-{_USE}"
_CLIPBOARD_NODE = f"copilot-computer-{clipboard_subject_key('machine-1')}"
_FILE_NODE = "copilot-computer-" + disk_subject_key(
    "clipboard_write", ["file_path"], "machine-1"
)
_SCRIPT = {"tool": "run_script", "arguments": {"script": "return 1;"}}
_SCREENSHOT = {
    "tool": "get_window_state",
    "arguments": {"pid": 4, "screenshot_out_file": "/home/me/a.png"},
}
_TYPE = {"tool": "type_text", "arguments": {"text": "hi"}}
_THE_CARD_IS = (
    "Its approval card is at the bottom of this chat and under Needs you on "
    "Home; if the user can't see it, a reload of this chat shows it. Never say "
    "it is in another chat, and don't repeat this call to raise it again."
)
_USE_REASON = (
    "Otto can see what is on this computer's screen, and click and type in its "
    "apps. That reaches past the folder you shared, so he asks first."
)
_NO_LONGER = (
    "`{call}` did not run: the call no longer matches what was approved, so "
    "nothing approved it as it stands. Nothing ran. Make the call again."
)


@pytest.fixture(autouse=True)
def _user_in_the_computer_use_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "is_computer_use_enabled", AsyncMock(return_value=True))


@pytest.fixture(autouse=True)
def _an_account_without_the_approval_system() -> Iterator[None]:
    """Its flag is off, as it is for everyone outside its rollout, and
    nothing the computer returns is held to be read first."""
    with (
        Approvals(turned_on=False).in_place(),
        patch("backend.copilot.gate.reads.screen_mode", AsyncMock(return_value="off")),
    ):
        yield


@pytest.fixture
def reviews() -> Iterator[Reviews]:
    with Reviews().in_place() as table:
        yield table


@pytest.fixture
def computer(monkeypatch: pytest.MonkeyPatch) -> LocalPCShim:
    return a_connected_computer(monkeypatch)


@pytest.fixture
def old_answer() -> Iterator[AsyncMock]:
    """Where a chat's answer to the dialog that used to ask was kept: this
    chat said yes there."""
    record = json.dumps({"state": "approved", "machine_id": "machine-1"})
    read = AsyncMock(return_value=AsyncMock(get=AsyncMock(return_value=record)))
    with patch("backend.api.features.local_executor.consent.get_redis_async", read):
        yield read


def _asked(result: dict[str, Any]) -> dict[str, Any]:
    """What Otto reads when its call stopped for the user's answer."""
    assert result["isError"] is False
    told = json.loads(result["content"][0]["text"])
    assert told["type"] == "review_required"
    return told


async def _resume(
    session: ChatSession, review_id: str, **more: Any
) -> StreamToolOutputAvailable:
    """Otto's ``resume_capability`` call, as the turn after an answer makes it."""
    return await TOOL_REGISTRY["resume_capability"].execute(
        user_id="user-1",
        session=session,
        tool_call_id="call-resume",
        review_id=review_id,
        **more,
    )


def _read(result: StreamToolOutputAvailable) -> dict[str, Any]:
    return (
        json.loads(result.output) if isinstance(result.output, str) else result.output
    )


async def test_the_first_call_asks_on_a_review_card_and_runs_nothing(reviews, computer):
    """The approval system is off for the account, and computer use is not:
    the call is put to the user on a review card that names what the
    approval system's card names, in the same words."""
    told = _asked(await _call_as_otto(_session("auto"), computer)(_SEE))

    assert _sent(computer) == []
    (card,) = reviews.waiting()
    assert card.node_id == _USE_NODE
    assert card.node_exec_id.startswith(f"{_USE_NODE}:")
    assert card.session_id == "session-1"
    assert card.instructions == "Use your computer “OFFICE-PC”"
    assert card.editable is False
    assert card.payload == {
        "headline": {
            "ask": "Use your computer",
            "object": "OFFICE-PC",
            "object_key": None,
        },
        "reason": _USE_REASON,
        "cannot_be_undone": False,
        "tool": "get_window_state",
        "arguments": {"pid": 4},
        "remember": True,
        "computer": "OFFICE-PC",
        "replays": "local_pc_computer",
        "timeout_seconds": None,
    }
    assert told == {
        "type": "review_required",
        "message": (
            "`get_window_state` needs the user's approval and has not run. "
            f"{_USE_REASON} Tell the user; after they approve, call "
            f"resume_capability(review_id='{card.node_exec_id}'). {_THE_CARD_IS}"
        ),
        "session_id": "session-1",
        "block_id": "local_pc_computer",
        "block_name": "computer use on “OFFICE-PC”",
        "review_id": card.node_exec_id,
        "input_data": {"tool": "get_window_state", "arguments": {"pid": 4}},
    }


@pytest.mark.parametrize("mode", ["auto", "ask_first", "unsupervised"])
@pytest.mark.parametrize(
    "call", [_CLICK, _SEE, _PASTE, _FILE], ids=["act", "see", "paste", "file"]
)
async def test_whatever_the_chats_mode_the_call_asks_and_runs_nothing(
    reviews, computer, old_answer, mode, call: dict
):
    """The chat's mode is the approval system's and decides nothing without
    it: Unsupervised asks too. A rule of that system and the chat's answer to
    the dialog that used to ask count for nothing either."""
    with Approvals(turned_on=False).in_place() as approval_system:
        await chat_rules.set_rule("session-1", _USE, "allow")
        _asked(await _call_as_otto(_session(mode), computer)(call))

    assert _sent(computer) == []
    assert len(reviews.waiting()) == 1
    assert approval_system.rows == {} and approval_system.held == []
    old_answer.assert_not_awaited()


async def test_a_yes_on_the_approval_systems_card_asks_again_once_that_system_is_off(
    reviews, computer
):
    """A call held and approved on the approval system's card replays on a
    later turn. If the account has lost that system by then, its approval is
    spent there and runs nothing: the call asks again, on a review card."""
    session = _session("auto")
    with Approvals().in_place() as approval_system:
        await _call_as_otto(session, computer)(_CLICK)
        await approval_system.answer(ReviewStatus.APPROVED)
        with patch(f"{_GATE}.is_feature_enabled", AsyncMock(return_value=False)):
            delivered: list = []
            async for _status in held.resolve_answered(
                "user-1",
                session,
                delivered.append,
                mcp_handlers=tool_adapter.held_call_handlers(
                    use_local_pc_computer=True, use_recording=False
                ),
            ):
                pass
        assert approval_system.rows == {}

    assert _sent(computer) == []
    (late,) = delivered
    assert "`click` needs the user's approval and has not run." in late.content
    (card,) = reviews.waiting()
    assert card.node_id == _USE_NODE


async def test_a_yes_runs_the_call_when_otto_resumes_it(reviews, computer):
    """The page tells Otto the reviews are answered and to call
    ``resume_capability``. That runs the call the card showed, and hands
    back what the computer returned, as a direct call would."""
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_SEE))
    await reviews.answer(remember=False)

    row_names: list[str] = []
    with tool_display_context(row_names.append):
        result = await _resume(session, told["review_id"])

    assert _sent(computer) == [("get_window_state", [])]
    assert computer.computer.call.await_args.args[1] == {"pid": 4}
    assert result.success is True
    # The chat's row for the resumed call: "Resumed" and the tool's name.
    assert row_names == ["get_window_state"]
    assert _read(result) == {
        "type": "mcp_tool_output",
        "message": "`get_window_state` ran on OFFICE-PC after the user approved it.",
        "session_id": "session-1",
        "server_url": "OFFICE-PC",
        "tool_name": "get_window_state",
        "result": "Copied.",
        "success": True,
    }
    # One yes, one run: the card is used up, and nothing is remembered.
    assert reviews.rows == {}
    again = _read(await _resume(session, told["review_id"]))
    assert (
        again["type"] == "error" and "not found or already executed" in again["message"]
    )
    assert len(_sent(computer)) == 1


async def test_a_yes_for_the_rest_of_the_chat_covers_that_computer_and_this_chat(
    reviews, computer
):
    """The card's switch is "Allow for the rest of this chat", on as it opens
    for seeing the screen and working it. The review system keeps that under
    the chat and a node id; the node id carries the subject's key, so it
    covers computer use on that computer, in this chat, and nothing wider."""
    session = _session("auto")
    call = _call_as_otto(session, computer)
    told = _asked(await call(_SEE))

    await reviews.answer()
    await _resume(session, told["review_id"])

    assert reviews.remembered() == [f"auto_approve_session-1_{_USE_NODE}"]
    for later in (_CLICK, _SEE, _TYPE):
        assert (await call(later))["isError"] is False
    assert [tool for tool, _ in _sent(computer)] == [
        "get_window_state",
        "click",
        "get_window_state",
        "type_text",
    ]
    assert reviews.waiting() == []
    # Not the clipboard, and not a call that reaches the disk.
    assert _asked(await call(_PASTE))["block_name"] == "clipboard use on “OFFICE-PC”"
    await reviews.answer(approved=False)
    _asked(await call(_FILE))
    assert [card.node_id for card in reviews.waiting()] == [_FILE_NODE]
    assert len(_sent(computer)) == 4
    # Not another chat.
    other = _call_as_otto(_session("auto", "session-2"), computer)
    _asked(await other(_CLICK))
    # Not another computer.
    computer.machine_id, computer.display_name = "machine-2", "LAPTOP"
    laptop = _asked(await _call_as_otto(session, computer)(_CLICK))
    assert laptop["block_name"] == "computer use on “LAPTOP”"
    assert len(_sent(computer)) == 4


async def test_with_the_switch_off_a_yes_is_for_the_one_call(reviews, computer):
    session = _session("auto")
    call = _call_as_otto(session, computer)
    told = _asked(await call(_SEE))

    await reviews.answer(remember=False)
    await _resume(session, told["review_id"])

    assert reviews.remembered() == []
    again = _asked(await call(_SEE))
    assert again["review_id"] != told["review_id"]
    assert _sent(computer) == [("get_window_state", [])]


async def test_a_no_runs_nothing_and_a_later_call_may_ask_again(reviews, computer):
    """Otto is told the user said no. Nothing is kept against the chat: the
    dialog this replaces ended computer use in a chat for 30 days on a no."""
    session = _session("auto")
    call = _call_as_otto(session, computer)
    told = _asked(await call(_CLICK))

    await reviews.answer(approved=False)
    refused = _read(await _resume(session, told["review_id"]))

    assert refused["type"] == "error"
    assert refused["message"] == "Review was rejected. The capability will not run."
    assert _sent(computer) == []
    assert reviews.remembered() == []
    again = _asked(await call(_CLICK))
    assert again["review_id"] != told["review_id"]
    assert len(reviews.waiting()) == 1


async def test_while_a_card_waits_another_call_on_its_subject_opens_no_second(
    reviews, computer
):
    session = _session("auto")
    call = _call_as_otto(session, computer)
    first = _asked(await call(_SEE))

    refused = _refused(await call(_CLICK))

    assert refused == {
        "code": "APPROVAL_PENDING",
        "error": (
            "`click` did not run: the user is already being asked about this "
            f"kind of call in this chat (review_id='{first['review_id']}'), "
            "and this call opens no second card. Make no more of these calls "
            "until they answer. Then call "
            f"resume_capability(review_id='{first['review_id']}') for the call "
            "they were asked about, and make this call again if it is still "
            f"needed. {_THE_CARD_IS}"
        ),
        "details": {"review_id": first["review_id"]},
    }
    # The same call made again is told of its own card, not a second one.
    assert _asked(await call(_SEE))["review_id"] == first["review_id"]
    assert len(reviews.waiting()) == 1
    # A call on another subject has a card of its own.
    _asked(await call(_PASTE))
    assert [card.node_id for card in reviews.waiting()] == [_USE_NODE, _CLIPBOARD_NODE]
    assert _sent(computer) == []


@pytest.mark.parametrize(
    ("call", "node", "heading", "undone"),
    [
        (
            _FILE,
            _FILE_NODE,
            "Copy a file on your computer to its clipboard “/home/me/cv.pdf”",
            False,
        ),
        (
            _SCRIPT,
            "copilot-computer-"
            + disk_subject_key("run_script", ["script"], "machine-1"),
            "Run a script on your computer “return 1;”",
            False,
        ),
        (
            _SCREENSHOT,
            "copilot-computer-"
            + disk_subject_key(
                "get_window_state", ["screenshot_out_file"], "machine-1"
            ),
            "Save a screenshot on your computer “/home/me/a.png”",
            True,
        ),
    ],
    ids=["file", "script", "screenshot"],
)
async def test_a_call_that_reaches_the_disk_asks_on_its_own_card(
    reviews, computer, call: dict, node: str, heading: str, undone: bool
):
    """Where the approval system is off these were refused. Each asks for
    the exact call, with the switch off as the card opens, and runs with its
    disk arguments marked approved."""
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(call))

    (card,) = reviews.waiting()
    assert card.node_id == node
    assert card.instructions == heading
    # The chat's row names no block: it reads "Review this action".
    assert told["block_name"] == ""
    assert isinstance(card.payload, dict)
    assert card.payload["remember"] is False
    assert card.payload["cannot_be_undone"] is undone
    assert card.payload["arguments"] == call["arguments"]
    await reviews.answer()
    result = await _resume(session, told["review_id"])

    assert result.success is True
    assert reviews.remembered() == []
    (sent,) = _sent(computer)
    assert sent[0] == call["tool"] and sent[1] != []


async def test_the_switch_on_a_disk_card_covers_that_kind_of_call(reviews, computer):
    """As a remembered rule does where the approval system is on: the same
    tool reaching the disk through the same arguments, on that computer."""
    session = _session("auto")
    call = _call_as_otto(session, computer)
    told = _asked(await call(_SCRIPT))
    await reviews.answer(remember=True)
    await _resume(session, told["review_id"])

    later = await call({"tool": "run_script", "arguments": {"script": "return 2;"}})

    assert later["isError"] is False
    assert [tool for tool, _ in _sent(computer)] == ["run_script", "run_script"]
    _asked(await call(_FILE))


async def test_a_disk_call_too_long_for_a_card_is_refused_before_it_asks(
    reviews, computer
):
    refused = _refused(await _call_as_otto(_session("auto"), computer)(_LONG_SCRIPT))

    assert refused["code"] == "TOO_LONG_TO_APPROVE"
    assert reviews.rows == {} and _sent(computer) == []


@pytest.mark.parametrize("call", [_CLICK, _PASTE, _FILE], ids=["act", "paste", "file"])
async def test_a_call_while_the_tool_list_cannot_be_read_gets_no_card(
    reviews, computer, call: dict
):
    computer.computer.tools = AsyncMock(side_effect=_no_answer())

    result = await _call_as_otto(_session("auto"), computer)(call)

    assert _refused(result) == _THE_COMPUTERS_OWN_ERROR
    assert reviews.rows == {} and _sent(computer) == []


async def test_a_yes_does_not_run_the_call_on_another_computer(reviews, computer):
    """The answer binds. The card asked about computer use on OFFICE-PC; by
    the time Otto resumes it the chat works on another computer, so nothing
    runs there, and the yes is used up."""
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_CLICK))
    await reviews.answer(remember=False)
    computer.machine_id, computer.display_name = "machine-2", "LAPTOP"

    refused = _read(await _resume(session, told["review_id"]))

    assert refused["type"] == "error"
    assert refused["error"] == "APPROVAL_REQUIRED"
    assert refused["message"] == _NO_LONGER.format(call="click")
    assert _sent(computer) == []
    assert reviews.rows == {}


async def test_a_yes_does_not_run_a_call_that_has_come_to_reach_the_disk(
    reviews, computer
):
    """The card said "Use your computer". The computer's list of tools has
    since come to name the call's argument as one that writes a file: that
    is not what the user said yes to."""
    before = {
        **_CATALOG,
        "tools": [
            {k: v for k, v in tool.items() if k != "approval_arguments"}
            for tool in _CATALOG["tools"]
        ],
    }
    computer.computer.tools = AsyncMock(return_value=before)
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_SCREENSHOT))
    (card,) = reviews.waiting()
    assert card.node_id == _USE_NODE
    await reviews.answer()
    computer.computer.tools = AsyncMock(return_value=_CATALOG)

    refused = _read(await _resume(session, told["review_id"]))

    assert refused["message"] == _NO_LONGER.format(call="get_window_state")
    assert _sent(computer) == []
    assert told["review_id"] not in reviews.rows


async def test_one_yes_runs_one_call_when_two_resumes_arrive_at_once(reviews, computer):
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_CLICK))
    await reviews.answer(remember=False)
    both_ready = asyncio.Barrier(2)
    claim = reviews.claim_approved_review

    async def claim_once_both_are_ready(*args: Any) -> bool:
        async with asyncio.timeout(10):
            await both_ready.wait()
        return await claim(*args)

    with patch.object(reviews, "claim_approved_review", claim_once_both_are_ready):
        first, second = await asyncio.gather(
            _resume(session, told["review_id"]), _resume(session, told["review_id"])
        )

    assert _sent(computer) == [("click", [])]
    outcomes = sorted(_read(result)["type"] for result in (first, second))
    assert outcomes == ["error", "mcp_tool_output"]
    lost = next(r for r in map(_read, (first, second)) if r["type"] == "error")
    assert lost["error"] == "APPROVAL_SPENT"
    assert lost["message"] == (
        "`click` did not run again: this approval was already used by an earlier "
        "resume_capability call. One approval runs one call."
    )


async def test_a_yes_is_used_up_once_the_call_was_sent_whatever_came_back(
    reviews, computer
):
    """A call that timed out may have run: it does not run a second time on
    the same yes."""
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_CLICK))
    await reviews.answer(remember=False)
    computer.computer.call = AsyncMock(side_effect=_no_answer())

    failed = _read(await _resume(session, told["review_id"]))

    assert failed["type"] == "error" and failed["error"] == "COMMAND_TIMEOUT"
    assert failed["message"] == "The computer did not answer in time."
    assert reviews.rows == {}


@pytest.mark.parametrize(
    ("off", "code"),
    [("rollout", "COMPUTER_USE_DISABLED"), ("offer", "CAPABILITY_NOT_GRANTED")],
)
async def test_resuming_meets_every_check_a_direct_call_meets(
    reviews, computer, monkeypatch: pytest.MonkeyPatch, off: str, code: str
):
    """Computer use was turned off since the card: nothing runs, and the
    yes is kept for when it is back."""
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_CLICK))
    await reviews.answer(remember=False)
    if off == "rollout":
        monkeypatch.setattr(
            tools, "is_computer_use_enabled", AsyncMock(return_value=False)
        )
    else:
        computer.capabilities = ["files"]
        computer.capability_set = frozenset(computer.capabilities)

    refused = _read(await _resume(session, told["review_id"]))

    assert refused["type"] == "error" and refused["error"] == code
    assert refused["message"].startswith("`local_pc_computer` did not run. ")
    assert _sent(computer) == []
    assert reviews.rows[told["review_id"]].status == ReviewStatus.APPROVED


async def test_resuming_answers_to_the_turns_permissions(reviews, computer):
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_CLICK))
    await reviews.answer(remember=False)
    token = _current_permissions.set(
        CopilotPermissions(tools=["local_pc_computer"], tools_exclude=True)
    )
    try:
        refused = _read(await _resume(session, told["review_id"]))
    finally:
        _current_permissions.reset(token)

    assert refused["type"] == "error" and refused["error"] == "tool_disabled"
    assert _sent(computer) == []
    assert reviews.rows[told["review_id"]].status == ReviewStatus.APPROVED


async def test_a_resumed_call_keeps_the_timeout_it_was_made_with(reviews, computer):
    session = _session("auto")
    told = _asked(
        await _call_as_otto(session, computer)({**_CLICK, "timeout_seconds": 90})
    )
    await reviews.answer(remember=False)

    result = await _resume(session, told["review_id"])

    assert result.success is True
    assert computer.computer.call.await_args.kwargs["timeout_seconds"] == 90


@pytest.mark.parametrize(
    "held",
    [{"replays": "bash_exec"}, {"tool": None}],
    ids=["another tool to replay", "not a call"],
)
async def test_a_row_that_holds_no_computer_use_call_runs_nothing(
    reviews, computer, held: dict
):
    """An approved row under a computer-use id whose payload is not a
    computer-use call: nothing of it is run."""
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_CLICK))
    card = await reviews.answer(remember=False)
    assert isinstance(card.payload, dict)
    reviews.rows[card.node_exec_id] = card.model_copy(
        update={"payload": {**card.payload, **held}}
    )

    refused = _read(await _resume(session, told["review_id"]))

    assert refused["type"] == "error"
    assert refused["message"] == "Stored review payload is not a computer-use call."
    assert _sent(computer) == []


async def test_a_yes_on_a_review_card_runs_nothing_once_the_approval_system_is_on(
    reviews, computer
):
    """The account has the approval system by the time Otto resumes. A call
    there runs on its verdict, so the call is made again and asked about on
    its card, and the older yes is used up."""
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_CLICK))
    await reviews.answer(remember=False)

    with Approvals().in_place():
        refused = _read(await _resume(session, told["review_id"]))

    assert refused["message"] == _NO_LONGER.format(call="click")
    assert _sent(computer) == [] and reviews.rows == {}


async def test_what_the_user_approved_cannot_be_changed_on_the_way(reviews, computer):
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_CLICK))
    await reviews.answer(remember=False)

    refused = _read(
        await _resume(
            session,
            told["review_id"],
            input_overrides={"arguments": {"element_token": "s1:9"}},
        )
    )

    assert refused["type"] == "error"
    assert refused["message"] == (
        "The user approved the call their card showed, and input_overrides "
        "would run another. Resume it as it is, or make the changed call again, "
        "which asks them about it."
    )
    assert _sent(computer) == []
    assert reviews.rows[told["review_id"]].status == ReviewStatus.APPROVED


async def test_a_resumed_call_brings_its_last_image_back_and_names_the_rest(
    reviews, computer
):
    """``resume_capability`` returns text and one image. The last is what
    the call left on screen."""
    png = base64.b64encode(_png()).decode()
    computer.computer.call = AsyncMock(
        return_value={
            "tool": "get_window_state",
            "is_error": False,
            "content": [
                {"type": "text", "text": "Inbox - Mail"},
                {"type": "image", "data": "bm90IGFuIGltYWdl", "mime_type": "image/png"},
                {"type": "image", "data": png, "mime_type": "image/png"},
                # Not a kind of image a result can carry: it is counted, not shown.
                {"type": "image", "data": png, "mime_type": "text/html"},
            ],
        }
    )
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_SEE))
    await reviews.answer(remember=False)

    result = await _resume(session, told["review_id"])

    assert result.image is not None
    assert result.image.mime_type == "image/png"
    assert result.image.data_base64 == png
    assert _read(result)["result"] == (
        "Inbox - Mail\n\n(2 more image(s) from this call aren't shown: a result "
        "that waited for approval carries only its last. Take a fresh "
        "screenshot if you need one.)"
    )


@pytest.mark.parametrize(
    "said", ["No such element: s1:4", '{"missing": "s1:4"}'], ids=["text", "json"]
)
async def test_the_drivers_own_error_comes_back_as_it_said_it(
    reviews, computer, said: str
):
    computer.computer.call = AsyncMock(
        return_value={
            "tool": "click",
            "is_error": True,
            "content": [{"type": "text", "text": said}],
        }
    )
    session = _session("auto")
    told = _asked(await _call_as_otto(session, computer)(_CLICK))
    await reviews.answer(remember=False)

    failed = _read(await _resume(session, told["review_id"]))

    assert failed["type"] == "error"
    assert failed["message"] == said


async def test_a_card_on_a_platform_that_posts_none_says_where_it_waits(
    reviews, computer
):
    """As the other reviews of such a chat do: the card waits in the web
    app, and Otto is told to say so."""
    session = _session("auto")
    session.metadata = session.metadata.model_copy(
        update={"source_platform": "discord"}
    )

    told = _asked(await _call_as_otto(session, computer)(_CLICK))

    assert told["message"].endswith(
        "No approval card is posted on this platform: the user approves it "
        "under Needs you on Home in AutoGPT, or in this conversation in the "
        "AutoGPT web app. Tell them that, and don't repeat this call to raise "
        "it again."
    )
    assert len(reviews.waiting()) == 1


async def test_reading_the_tool_list_asks_nobody(reviews, computer):
    tool_adapter.set_execution_context("user-1", _session("auto"), sandbox=computer)

    result = await tool_adapter.held_call_handlers(
        use_local_pc_computer=True, use_recording=False
    )[tools.LOCAL_PC_COMPUTER_TOOLS_TOOL]({})

    assert result["isError"] is False
    assert reviews.rows == {}


@pytest.mark.parametrize(
    ("user_id", "has_chat", "system_on", "asks"),
    [
        ("user-1", True, True, "approval_system"),
        ("user-1", True, False, "review"),
        (None, True, True, "cannot"),
        ("user-1", False, True, "cannot"),
    ],
)
async def test_how_a_chat_asks(user_id, has_chat: bool, system_on: bool, asks: str):
    """One answer for the start of a turn, a call and a dry run. Computer use
    is never off because the approval system is."""
    with Approvals(turned_on=system_on).in_place():
        how = await asking.how_chat_asks(
            user_id, _session("auto") if has_chat else None
        )

    assert how == asks


def test_the_defaults_of_the_cards_switch():
    """Each is one constant, for the product owner to set."""
    assert asking.REMEMBER_SCREEN_CONTROL is True
    assert asking.REMEMBER_CLIPBOARD is False
    assert asking.REMEMBER_DISK_CALL is False


async def test_the_clipboard_card_opens_with_its_switch_off(reviews, computer):
    _asked(await _call_as_otto(_session("auto"), computer)(_COPY))

    (card,) = reviews.waiting()
    assert card.node_id == _CLIPBOARD_NODE
    assert isinstance(card.payload, dict)
    assert card.payload["remember"] is False
    assert card.payload["headline"]["ask"] == "Use your computer's clipboard"


def _png() -> bytes:
    """A 1x1 PNG."""
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGA"
        "hKmMIQAAAABJRU5ErkJggg=="
    )
