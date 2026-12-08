"""A computer-use call runs only on the approval system's word.

End to end through the real gate, its card, its held call and its rules, the
SDK's MCP wrapper and the computer-use handler, with the review table, the
held-call store, the rule store and the shim faked
(``computer_use_approvals_harness_test``). The input is Otto's call; the
output is the card the user sees, what the shim is asked to run, and what
Otto reads back.
"""

import asyncio
import base64
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import ReviewStatus

import backend.copilot.sdk.computer_use_tools as tools
from backend.copilot.gate import chat_rules, held
from backend.copilot.gate import review as review_store
from backend.copilot.gate.classifier import Judgement
from backend.copilot.model import (
    AutopilotMode,
    ChatMessage,
    ChatSession,
    ChatSessionMetadata,
)
from backend.copilot.pending_messages import PendingMessage
from backend.copilot.sdk import tool_adapter
from backend.copilot.sdk.computer_use_approval import (
    _ASKS,
    _WRITES,
    Computer,
    clipboard_subject_key,
    computer_subject,
    disk_subject_key,
    use_subject_key,
)
from backend.copilot.sdk.computer_use_approvals_harness_test import Approvals
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools.local_pc_shim import ComputerUseDriver, LocalPCShim

_GATE = "backend.copilot.gate"
_TOOLS = [
    "click",
    "clipboard_read",
    "clipboard_write",
    "get_window_state",
    "launch_app",
    "run_script",
    "type_text",
]
_CATALOG = {
    "driver": {"name": "cua-driver", "version": "0.38.0", "runtime": "direct"},
    "instructions": "cua-driver: background GUI automation.",
    "tools": [
        {
            "name": "clipboard_write",
            "description": "Replace the clipboard.",
            "input_schema": {"type": "object", "properties": {"file_path": {}}},
            "approval_arguments": {
                "file_path": "puts this file on the clipboard, to paste into an app"
            },
        },
        {
            "name": "get_window_state",
            "description": "Read a window.",
            "input_schema": {
                "type": "object",
                "properties": {"screenshot_out_file": {}},
            },
            "approval_arguments": {
                "screenshot_out_file": "writes the screenshot to this file"
            },
        },
        {
            "name": "click",
            "description": "Click an element.",
            "input_schema": {"type": "object", "properties": {"element_token": {}}},
        },
        {
            "name": "type_text",
            "description": "Type text into a window.",
            "input_schema": {"type": "object", "properties": {"text": {}}},
        },
        {
            "name": "clipboard_read",
            "description": "Read the clipboard.",
            "input_schema": {"type": "object", "properties": {}},
        },
        {
            "name": "run_script",
            "description": "Run a JavaScript program that drives apps.",
            "input_schema": {"type": "object", "properties": {"script": {}}},
            "approval_arguments": {
                "script": "runs this script, which drives apps and can save a "
                "screenshot to any file"
            },
        },
        {
            "name": "launch_app",
            "description": "Launch an app.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "name": {},
                    "launch_path": {},
                    "additional_arguments": {},
                    "urls": {},
                },
            },
            "approval_arguments": {
                "launch_path": "runs this command line",
                "additional_arguments": (
                    "starts the app with these command-line arguments"
                ),
                "urls": "opens these links or files, each in the app that handles it",
            },
        },
    ],
}
_FILE = {"tool": "clipboard_write", "arguments": {"file_path": "/home/me/cv.pdf"}}
_CLICK = {"tool": "click", "arguments": {"element_token": "s1:4"}}
_SEE = {"tool": "get_window_state", "arguments": {"pid": 4}}
_PASTE = {"tool": "clipboard_read", "arguments": {}}
_COPY = {"tool": "clipboard_write", "arguments": {"text": "INV-2044"}}
_USE = use_subject_key("machine-1")
_CLIPBOARD = clipboard_subject_key("machine-1")
_FILE_ON_DISK = disk_subject_key("clipboard_write", ["file_path"], "machine-1")
_OFFICE_PC = Computer(machine_id="machine-1", name="OFFICE-PC")
# What Otto reads when the gate ruled on a call that is something else by the
# time it would run.
_NO_LONGER_WHAT_WAS_APPROVED = (
    "`{call}` did not run: the call no longer matches what was approved, so "
    "nothing approved it as it stands. Nothing ran. Make the call again."
)


@pytest.fixture(autouse=True)
def _user_in_the_computer_use_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its rollout flags are off by default; a user in the beta has them on."""
    monkeypatch.setattr(tools, "is_computer_use_enabled", AsyncMock(return_value=True))


@pytest.fixture
def rows() -> Iterator[Approvals]:
    """An account with the approval system, and nothing on record."""
    with Approvals().in_place() as approvals:
        yield approvals


@pytest.fixture
def supervisor(rows: Approvals) -> AsyncMock:
    """A supervisor that would let anything run: only the user's word may
    stand for a call that asks."""
    return rows.supervisor


@pytest.fixture
def old_answer() -> Iterator[AsyncMock]:
    """Where a chat's answer to the dialog that used to ask was kept: this
    chat said yes there, for this machine, driver and tool list."""
    record = json.dumps(
        {
            "state": "approved",
            "machine_id": "machine-1",
            "driver": "cua-driver 0.38.0",
            "tools": sorted(_TOOLS),
        }
    )
    read = AsyncMock(return_value=MagicMock(get=AsyncMock(return_value=record)))
    with patch("backend.api.features.local_executor.consent.get_redis_async", read):
        yield read


@pytest.fixture
def computer(monkeypatch: pytest.MonkeyPatch) -> LocalPCShim:
    """A connected shim offering computer use; the read judge passes every
    result through."""
    shim = LocalPCShim.__new__(LocalPCShim)
    shim.sandbox_id = "session-1"
    shim.platform = "linux"
    shim.machine_id = "machine-1"
    shim.display_name = "OFFICE-PC"
    shim.allowed_root = "/home/me/workspace"
    shim.capabilities = ["computer_use"]
    shim.capability_set = frozenset(shim.capabilities)
    shim.computer_use_driver = ComputerUseDriver(
        name="cua-driver", version="0.38.0", runtime="direct"
    )
    shim.computer_use_tools = list(_TOOLS)
    shim._connection_generation = 1
    shim.computer = MagicMock()
    shim.computer.tools = AsyncMock(return_value=_CATALOG)
    shim.computer.call = AsyncMock(
        return_value={
            "tool": "clipboard_write",
            "is_error": False,
            "content": [{"type": "text", "text": "Copied."}],
        }
    )
    monkeypatch.setattr(
        tool_adapter, "release_non_registry_read", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        tool_adapter,
        "screen_non_registry_read",
        AsyncMock(side_effect=lambda *args, **_kwargs: args[4]),
    )
    return shim


def _session(mode: AutopilotMode, session_id: str = "session-1") -> ChatSession:
    return ChatSession(
        session_id=session_id,
        user_id="user-1",
        usage=[],
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        metadata=ChatSessionMetadata(origin="interactive", autopilot_mode=mode),
        messages=[ChatMessage(role="user", content="attach my CV to the form")],
    )


def _offered(computer_use: bool = True) -> dict[str, held.McpHandler]:
    """The replay table a turn builds, with computer use on or off for it."""
    return tool_adapter.held_call_handlers(
        use_local_pc_computer=computer_use, use_recording=False
    )


def _call_as_otto(session: ChatSession, shim: LocalPCShim):
    tool_adapter.set_execution_context("user-1", session, sandbox=shim)
    return _offered()[tools.LOCAL_PC_COMPUTER_TOOL]


async def _next_turn(
    session: ChatSession, *, computer_use: bool = True
) -> tuple[list[str], list[PendingMessage]]:
    delivered: list[PendingMessage] = []
    heard = [
        status.message
        async for status in held.resolve_answered(
            "user-1",
            session,
            delivered.append,
            mcp_handlers=_offered(computer_use),
        )
    ]
    return heard, delivered


def _sent(shim: LocalPCShim) -> list[tuple[str, list[str]]]:
    return [
        (call.args[0], call.kwargs["approved_arguments"])
        for call in shim.computer.call.await_args_list
    ]


def _held(result: dict[str, Any]) -> bool:
    """Whether Otto was told the call waits for the user."""
    return '"type": "approval_required"' in result["content"][0]["text"]


def _refused(result: dict[str, Any]) -> dict[str, Any]:
    assert result["isError"] is True
    return json.loads(result["content"][0]["text"])


@pytest.mark.parametrize("mode", ["auto", "ask_first"])
async def test_a_disk_call_runs_once_the_user_approves_its_card(
    rows, computer, supervisor, mode: AutopilotMode
):
    session = _session(mode)
    call = _call_as_otto(session, computer)

    parked = await call(_FILE)

    assert json.loads(parked["content"][0]["text"])["type"] == "approval_required"
    assert _sent(computer) == []
    supervisor.assert_not_awaited()
    (card,) = rows.rows.values()
    headline = card.payload["headline"]
    assert headline["ask"] == "Copy a file on your computer to its clipboard"
    assert headline["object"] == "/home/me/cv.pdf"

    await rows.answer(ReviewStatus.APPROVED)
    heard, delivered = await _next_turn(session)

    assert _sent(computer) == [("clipboard_write", ["file_path"])]
    assert heard == [
        "Running the action you approved: Copy a file on your computer to its "
        "clipboard “/home/me/cv.pdf”"
    ]
    (late,) = delivered
    assert late.metadata["held_call"]["outcome"] == "approved"
    assert "Copied." in late.content
    # The approval is spent, so the same call asks again.
    assert rows.rows == {}
    await call(_FILE)
    assert len(rows.rows) == 1 and len(_sent(computer)) == 1


async def test_a_declined_disk_call_never_runs(rows, computer):
    session = _session("auto")
    await _call_as_otto(session, computer)(_FILE)

    await rows.answer(ReviewStatus.REJECTED)
    _, delivered = await _next_turn(session)

    assert _sent(computer) == []
    (late,) = delivered
    assert late.metadata["held_call"]["outcome"] == "rejected"


async def test_an_unsupervised_chat_runs_a_disk_call_without_asking(rows, computer):
    result = await _call_as_otto(_session("unsupervised"), computer)(_FILE)

    assert result["isError"] is False
    assert _sent(computer) == [("clipboard_write", ["file_path"])]
    assert rows.rows == {}


async def test_where_the_gate_cannot_ask_a_disk_call_is_refused(rows, computer):
    with patch(f"{_GATE}.is_feature_enabled", AsyncMock(return_value=False)):
        result = await _call_as_otto(_session("auto"), computer)(_FILE)

    assert json.loads(result["content"][0]["text"])["code"] == "APPROVAL_REQUIRED"
    assert _sent(computer) == []
    assert rows.rows == {}


async def test_a_tool_list_that_changes_under_the_call_approves_nothing(rows, computer):
    """The gate decided on the list it read; the handler acts on the one the
    shim has now. A disk argument neither the user nor the mode ruled on stays
    refused."""
    before = {
        **_CATALOG,
        "tools": [
            {k: v for k, v in tool.items() if k != "approval_arguments"}
            for tool in _CATALOG["tools"]
        ],
    }
    computer.computer.tools = AsyncMock(side_effect=[before, _CATALOG])

    result = await _call_as_otto(_session("unsupervised"), computer)(_FILE)

    assert _refused(result) == {
        "code": "APPROVAL_REQUIRED",
        "error": _NO_LONGER_WHAT_WAS_APPROVED.format(call="clipboard_write"),
        "details": {"tool": "clipboard_write", "arguments": ["file_path"]},
    }
    assert _sent(computer) == []


async def test_another_computer_connecting_under_the_call_approves_nothing(
    rows, computer
):
    """The user's yes was to computer use on the computer the gate read. If
    another of theirs is connected by the time the call would run, the yes
    was not for it, and Otto is told what is true of that too."""
    await chat_rules.set_scoped_rule("team", "user-1", None, _USE, "allow")

    async def read_while_another_connects(**_kwargs):
        computer.machine_id = "machine-2"
        return _CATALOG

    computer.computer.tools = AsyncMock(side_effect=read_while_another_connects)

    result = await _call_as_otto(_session("auto"), computer)(_CLICK)

    assert _refused(result) == {
        "code": "APPROVAL_REQUIRED",
        "error": _NO_LONGER_WHAT_WAS_APPROVED.format(call="click"),
        "details": {"tool": "click", "arguments": []},
    }
    assert _sent(computer) == []
    assert rows.rows == {}


@pytest.mark.parametrize("mode", ["auto", "ask_first"])
@pytest.mark.parametrize("call", [_CLICK, _SEE], ids=["acting", "seeing"])
async def test_computer_use_asks_on_a_card_and_runs_nothing_until_answered(
    rows, computer, supervisor, old_answer, mode: AutopilotMode, call: dict
):
    """Each chat used to ask in a dialog of its own, and an Auto chat then
    left every call to a supervisor that cannot see the screen. The ask is
    the approval system's card now, in Auto as in Ask First, for seeing the
    screen as for acting on it, and an answer to the old dialog counts for
    nothing."""
    parked = await _call_as_otto(_session(mode), computer)(call)

    assert _held(parked)
    assert _sent(computer) == []
    supervisor.assert_not_awaited()
    old_answer.assert_not_awaited()
    (card,) = rows.rows.values()
    assert card.message == "Use your computer “OFFICE-PC”"
    assert card.payload["headline"] == {
        "ask": "Use your computer",
        "object": "OFFICE-PC",
        "object_key": None,
    }
    assert card.payload["subject"] == {
        "kind": "local_pc_computer",
        "key": _USE,
        "name": "computer use on “OFFICE-PC”",
        "effect": "external",
        "irreversible": False,
        "block_id": None,
    }
    assert card.payload["reason_kind"] == "subject"
    assert card.payload["reason"] == (
        "Otto can see what is on this computer's screen, and click and type in "
        "its apps. That reaches past the folder you shared, so he asks first."
    )
    # The menu's "from now on", for this subject: allow it, or let Otto judge.
    assert card.payload["chat_rules_allowed"] == ["allow", "judge"]
    # What this one call does stays on the card, under the ask.
    assert card.payload["arguments"]["tool"] == call["tool"]
    assert list(card.payload["arguments"]["arguments"]) == list(call["arguments"])


async def test_a_plain_approve_covers_that_one_call_and_the_next_asks_again(
    rows, computer, supervisor
):
    """The approval system's own Approve: it is for the call on the card."""
    session = _session("auto")
    call = _call_as_otto(session, computer)
    await call(_CLICK)

    await rows.answer(ReviewStatus.APPROVED)
    heard, delivered = await _next_turn(session)

    assert _sent(computer) == [("click", [])]
    assert heard == ["Running the action you approved: Use your computer “OFFICE-PC”"]
    (late,) = delivered
    assert late.metadata["held_call"]["outcome"] == "approved"
    assert "Copied." in late.content
    # Spent: the same call asks again, and so does another.
    assert rows.rows == {}
    assert _held(await call(_CLICK))
    assert _held(await call(_SEE))
    assert len(rows.rows) == 2 and len(_sent(computer)) == 1
    supervisor.assert_not_awaited()


async def test_one_approval_runs_one_call_when_two_arrive_at_once(rows, computer):
    """The user approved one click. Otto makes that call twice at the same
    moment, in the turn that is still running: both read the approved card
    before either spends it, and the computer still gets one click."""
    session = _session("auto")
    call = _call_as_otto(session, computer)
    await call(_CLICK)
    await rows.answer(ReviewStatus.APPROVED)
    both_have_read = asyncio.Barrier(2)
    read = review_store.find_review

    async def read_then_wait_for_the_other(*args):
        card = await read(*args)
        async with asyncio.timeout(10):
            await both_have_read.wait()
        return card

    with patch.object(review_store, "find_review", read_then_wait_for_the_other):
        results = await asyncio.gather(call(_CLICK), call(_CLICK))

    assert _sent(computer) == [("click", [])]
    (ran,) = [result for result in results if not result["isError"]]
    assert "Copied." in ran["content"][0]["text"]
    (spent,) = [result for result in results if result["isError"]]
    assert "This approval was already used by an identical call that ran" in (
        spent["content"][0]["text"]
    )


@pytest.mark.parametrize("mode", ["auto", "ask_first"])
@pytest.mark.parametrize("scope", ["chat", "expert", "team"])
async def test_a_yes_from_now_on_covers_computer_use_on_that_computer(
    rows, computer, supervisor, mode: AutopilotMode, scope
):
    """The menu's "Approve computer use on “OFFICE-PC” from now on": one
    answer, and neither seeing the screen nor acting on it asks again."""
    session = _session(mode)
    call = _call_as_otto(session, computer)
    await call(_SEE)

    await rows.answer(ReviewStatus.APPROVED, rule="allow", scope=scope)
    await _next_turn(session)
    assert _sent(computer) == [("get_window_state", [])]

    for later in (_CLICK, _SEE, {"tool": "type_text", "arguments": {"text": "hi"}}):
        assert (await call(later))["isError"] is False
    assert [tool for tool, _ in _sent(computer)] == [
        "get_window_state",
        "click",
        "get_window_state",
        "type_text",
    ]
    assert rows.rows == {}
    supervisor.assert_not_awaited()


@pytest.mark.parametrize(
    ("scope", "covered"), [("chat", False), ("expert", True), ("team", True)]
)
async def test_a_yes_holds_in_another_chat_only_at_the_scope_the_user_picked(
    rows, computer, scope, covered: bool
):
    session = _session("auto")
    await _call_as_otto(session, computer)(_SEE)
    await rows.answer(ReviewStatus.APPROVED, rule="allow", scope=scope)
    await _next_turn(session)

    result = await _call_as_otto(_session("auto", "session-2"), computer)(_CLICK)

    if covered:
        assert not _held(result)
        assert _sent(computer) == [("get_window_state", []), ("click", [])]
        assert rows.rows == {}
    else:
        assert _held(result)
        assert _sent(computer) == [("get_window_state", [])]
        assert len(rows.rows) == 1


@pytest.mark.parametrize("scope", ["chat", "expert", "team"])
async def test_a_yes_for_one_computer_does_not_cover_another(rows, computer, scope):
    """The rule names the computer it was given for. A second computer of the
    same user asks for itself, whatever the scope of the first one's yes."""
    session = _session("auto")
    await _call_as_otto(session, computer)(_SEE)
    await rows.answer(ReviewStatus.APPROVED, rule="allow", scope=scope)
    await _next_turn(session)
    computer.computer.call.reset_mock()

    computer.machine_id = "machine-2"
    computer.display_name = "LAPTOP"
    parked = await _call_as_otto(session, computer)(_CLICK)

    assert _held(parked)
    assert _sent(computer) == []
    (card,) = rows.rows.values()
    assert card.message == "Use your computer “LAPTOP”"
    assert card.payload["subject"]["key"] == "local_pc_computer:use@machine-2"
    assert card.payload["subject"]["name"] == "computer use on “LAPTOP”"


async def test_let_otto_judge_sends_each_call_to_the_supervisor(
    rows, computer, supervisor
):
    """The menu's other choice. A supervisor that is not sure asks."""
    session = _session("auto")
    call = _call_as_otto(session, computer)
    await call(_SEE)
    await rows.answer(ReviewStatus.APPROVED, rule="judge")
    await _next_turn(session)
    supervisor.assert_not_awaited()

    assert (await call(_CLICK))["isError"] is False
    supervisor.assert_awaited_once()

    supervisor.return_value = Judgement(allowed=False, reason="it sends a payment")
    assert _held(await call({"tool": "click", "arguments": {"element_token": "s1:9"}}))
    (card,) = rows.rows.values()
    assert card.payload["reason_kind"] == "supervisor"
    assert card.payload["reason"] == "it sends a payment"
    assert [tool for tool, _ in _sent(computer)] == ["get_window_state", "click"]


async def test_a_declined_card_runs_nothing_and_takes_back_a_wider_yes(rows, computer):
    """A no on a card is the user's word on the subject from then on: it
    turns an earlier "every chat" yes into an ask."""
    await chat_rules.set_scoped_rule("expert", "user-1", None, _USE, "judge")
    rows.supervisor.return_value = Judgement(allowed=False, reason="not asked for")
    session = _session("auto")
    call = _call_as_otto(session, computer)
    await call(_CLICK)

    await rows.answer(ReviewStatus.REJECTED)
    _, delivered = await _next_turn(session)

    assert _sent(computer) == []
    (late,) = delivered
    assert late.metadata["held_call"]["outcome"] == "rejected"
    rows.supervisor.return_value = Judgement(allowed=True, reason="looks fine")
    assert _held(await call(_SEE))
    (card,) = rows.rows.values()
    assert card.payload["reason"] == "You declined this action earlier in this chat."
    assert _held(await _call_as_otto(_session("auto", "session-2"), computer)(_SEE))
    assert _sent(computer) == []


@pytest.mark.parametrize("call", [_PASTE, _COPY], ids=["read", "write"])
@pytest.mark.parametrize("mode", ["auto", "ask_first"])
async def test_the_clipboard_is_asked_for_by_name_whatever_was_said_of_computer_use(
    rows, computer, supervisor, mode: AutopilotMode, call: dict
):
    """The clipboard is off on a computer until the user turns it on there,
    maybe long after a yes to computer use. That yes was for what the
    computer offered: it does not reach what the user copied."""
    for scope in ("expert", "team"):
        await chat_rules.set_scoped_rule(scope, "user-1", None, _USE, "allow")
    session = _session(mode)
    await chat_rules.set_rule(session.session_id, _USE, "allow")
    as_otto = _call_as_otto(session, computer)
    assert (await as_otto(_CLICK))["isError"] is False

    parked = await as_otto(call)

    assert _held(parked)
    assert _sent(computer) == [("click", [])]
    supervisor.assert_not_awaited()
    (card,) = rows.rows.values()
    assert card.message == "Use your computer's clipboard “OFFICE-PC”"
    assert card.payload["subject"]["key"] == _CLIPBOARD
    assert card.payload["subject"]["name"] == "clipboard use on “OFFICE-PC”"
    assert card.payload["reason"] == (
        "Otto can read this computer's clipboard and put text on it. Something "
        "you copied may be there, so he asks about the clipboard apart from "
        "computer use."
    )

    await rows.answer(ReviewStatus.APPROVED, rule="allow")
    await _next_turn(session)
    assert (await as_otto(_PASTE))["isError"] is False
    assert (await as_otto(_COPY))["isError"] is False
    # A file put on the clipboard reaches the disk: its own card still.
    assert _held(await as_otto(_FILE))
    assert [tool for tool, _ in _sent(computer)] == [
        "click",
        call["tool"],
        "clipboard_read",
        "clipboard_write",
    ]


@pytest.mark.parametrize(
    "disk_call",
    [_FILE, {"tool": "run_script", "arguments": {"script": "return 1"}}],
    ids=["a file", "a script"],
)
async def test_a_yes_to_computer_use_does_not_cover_a_call_that_reaches_the_disk(
    rows, computer, disk_call: dict
):
    session = _session("auto")
    await chat_rules.set_rule(session.session_id, _USE, "allow")

    parked = await _call_as_otto(session, computer)(disk_call)

    assert _held(parked)
    assert _sent(computer) == []
    (card,) = rows.rows.values()
    assert card.payload["subject"]["key"].startswith(
        f"local_pc_computer:{disk_call['tool']}:"
    )
    assert card.payload["subject"]["key"].endswith("@machine-1")


@pytest.mark.parametrize("call", [_CLICK, _SEE, _PASTE], ids=["act", "see", "paste"])
async def test_an_unsupervised_chat_uses_the_computer_without_asking(
    rows, computer, supervisor, call: dict
):
    """Unsupervised asks nothing, here as everywhere else."""
    result = await _call_as_otto(_session("unsupervised"), computer)(call)

    assert result["isError"] is False
    assert _sent(computer) == [(call["tool"], [])]
    assert rows.rows == {}
    supervisor.assert_not_awaited()


@pytest.mark.parametrize("mode", ["auto", "ask_first", "unsupervised"])
@pytest.mark.parametrize("call", [_CLICK, _SEE, _PASTE, _FILE])
async def test_an_account_without_the_approval_system_does_not_use_the_computer(
    rows, computer, old_answer, mode: AutopilotMode, call: dict
):
    """Computer use needs the approval system. Where an account has not got
    it, nothing can ask, so nothing runs, in any mode and whatever the chat
    answered the dialog that used to ask. Otto is told it cannot ask."""
    await chat_rules.set_rule("session-1", _USE, "allow")
    with patch(f"{_GATE}.is_feature_enabled", AsyncMock(return_value=False)):
        result = await _call_as_otto(_session(mode), computer)(call)

    refusal = _refused(result)
    assert refusal["code"] == "APPROVAL_REQUIRED"
    assert refusal["error"] == (
        "`local_pc_computer` did not run. Computer use runs only once the user "
        "has approved it, and this chat cannot ask them: approval requests are "
        "not available here. Nothing the user can switch on changes that. Tell "
        "the user that computer use needs their approval and that this chat "
        "cannot ask for it, as said here, and offer no other way around it."
    )
    assert _sent(computer) == []
    assert rows.rows == {}
    old_answer.assert_not_awaited()


async def test_an_account_without_the_approval_system_is_told_so_by_the_list_too(
    rows, computer
):
    """Computer use is off for that chat, and both of its tools say so: Otto
    is not handed the driver's guidance for calls that can never run."""
    tool_adapter.set_execution_context("user-1", _session("auto"), sandbox=computer)
    with patch(f"{_GATE}.is_feature_enabled", AsyncMock(return_value=False)):
        result = await _offered()[tools.LOCAL_PC_COMPUTER_TOOLS_TOOL]({})

    refused = _refused(result)
    assert refused["code"] == "APPROVAL_REQUIRED"
    assert refused["error"].startswith(
        "`local_pc_computer_tools` did not run. Computer use runs only once the "
        "user has approved it, and this chat cannot ask them"
    )
    computer.computer.tools.assert_not_awaited()
    assert _sent(computer) == [] and rows.rows == {}


async def test_an_approval_does_not_run_once_the_account_has_lost_the_approval_system(
    rows, computer
):
    """A call held and approved replays on a later turn. If the account has
    no approval system by then, the approval is spent and nothing runs."""
    session = _session("auto")
    await _call_as_otto(session, computer)(_CLICK)
    await rows.answer(ReviewStatus.APPROVED)

    with patch(f"{_GATE}.is_feature_enabled", AsyncMock(return_value=False)):
        _, delivered = await _next_turn(session)

    assert _sent(computer) == []
    (late,) = delivered
    assert "`local_pc_computer` did not run" in late.content
    assert "this chat cannot ask them" in late.content
    # Spent with the answer it got: it does not run on a later turn either.
    assert rows.rows == {}
    _, again = await _next_turn(session)
    assert again == [] and _sent(computer) == []


async def test_the_handler_reached_without_the_gate_runs_nothing(rows, computer):
    """The handler is the last thing between a call and the computer. Called
    with no verdict of the gate on the call, it refuses."""
    tool_adapter.set_execution_context(
        "user-1", _session("unsupervised"), sandbox=computer
    )

    result = await tools._h_computer(_CLICK)

    assert _refused(result)["code"] == "APPROVAL_REQUIRED"
    assert _sent(computer) == []


@pytest.mark.parametrize("key", ["local_pc_computer", "local_pc_computer:use@"])
async def test_a_rule_from_before_names_no_computer_and_covers_none(
    rows, computer, key: str
):
    """ "Approve “Use your computer” from now on" was kept under the tool's
    own name, for every computer. Nothing is carried over: it asks."""
    for scope in ("expert", "team"):
        await chat_rules.set_scoped_rule(scope, "user-1", None, key, "allow")
    await chat_rules.set_rule("session-1", key, "allow")

    parked = await _call_as_otto(_session("auto"), computer)(_CLICK)

    assert _held(parked)
    assert _sent(computer) == []


async def test_a_long_text_to_type_is_asked_about_and_under_a_yes_it_runs(
    rows, computer
):
    """Only a call that reaches the disk is refused for being longer than a
    card shows. Computer use is asked about as an ability, and under the
    user's yes no card opens at all: a long text to type was refused there
    for a card nobody would have seen."""
    session = _session("auto")
    call = _call_as_otto(session, computer)
    long_text = {"tool": "type_text", "arguments": {"text": "word " * 8_000}}

    parked = await call(long_text)

    assert _held(parked)
    (card,) = rows.rows.values()
    assert card.payload["clipped"] == ["arguments"]

    await rows.answer(ReviewStatus.APPROVED, rule="allow")
    await _next_turn(session)
    again = {"tool": "type_text", "arguments": {"text": "more " * 8_000}}
    assert (await call(again))["isError"] is False
    assert [tool for tool, _ in _sent(computer)] == ["type_text", "type_text"]


async def test_a_screenshot_saved_to_disk_warns_it_cannot_be_undone(rows, computer):
    session = _session("auto")
    shot = {
        "tool": "get_window_state",
        "arguments": {"pid": 4, "screenshot_out_file": "/home/me/shot.png"},
    }

    await _call_as_otto(session, computer)(shot)

    (card,) = rows.rows.values()
    assert card.payload["headline"]["ask"] == "Save a screenshot on your computer"
    assert card.payload["subject"]["irreversible"] is True


@pytest.mark.parametrize("mode", ["auto", "ask_first"])
async def test_a_script_runs_once_the_user_approves_it(
    rows, computer, supervisor, mode: AutopilotMode
):
    """The shim can't see a script's calls, and one can save a screenshot to
    any file, so a script asks like a call that names a file, even in Auto,
    where an ordinary call is left to the supervisor."""
    session = _session(mode)
    script = 'const app = await cua.getApp("Calculator");\n  return app.query({})'
    run = {"tool": "run_script", "arguments": {"script": script}}

    parked = await _call_as_otto(session, computer)(run)

    assert json.loads(parked["content"][0]["text"])["type"] == "approval_required"
    assert _sent(computer) == []
    supervisor.assert_not_awaited()
    (card,) = rows.rows.values()
    headline = card.payload["headline"]
    assert headline["ask"] == "Run a script on your computer"
    assert (
        headline["object"]
        == 'const app = await cua.getApp("Calculator"); return app.query({})'
    )
    assert card.payload["subject"]["irreversible"] is False

    await rows.answer(ReviewStatus.APPROVED)
    await _next_turn(session)

    assert _sent(computer) == [("run_script", ["script"])]


@pytest.mark.parametrize("mode", ["auto", "ask_first"])
async def test_a_script_too_long_for_its_card_is_refused_before_it_asks(
    rows, computer, mode: AutopilotMode
):
    """cua-driver takes a 64 KiB script, but a card shows about 26,000
    characters of a call, so a benign head could carry an unseen tail that
    ran on the user's approval of the head."""
    session = _session(mode)
    script = "return 1;\n" + "// padding\n" * 3_000 + 'cua.call("launch_app", {})'

    refused = await _call_as_otto(session, computer)(
        {"tool": "run_script", "arguments": {"script": script}}
    )

    assert refused["isError"] is True
    assert json.loads(refused["content"][0]["text"])["code"] == "TOO_LONG_TO_APPROVE"
    assert rows.rows == {}
    assert _sent(computer) == []


async def test_a_script_that_fits_is_shown_whole_on_its_card(rows, computer):
    session = _session("auto")
    script = "return 1;\n" + "// padding\n" * 2_000

    await _call_as_otto(session, computer)(
        {"tool": "run_script", "arguments": {"script": script}}
    )

    (card,) = rows.rows.values()
    assert card.payload["clipped"] == []
    assert card.payload["arguments"]["arguments"]["script"] == script


async def test_a_launch_that_runs_a_command_line_asks_even_in_auto(
    rows, computer, supervisor
):
    """cua-driver starts a launch's command line or extra arguments out of
    sight, with no window of its own, and a Chromium flag such as
    --renderer-cmd-prefix runs any command, so a launch ran anything on the
    supervisor's say in Auto."""
    session = _session("auto")
    launch = {
        "tool": "launch_app",
        "arguments": {
            "name": "Google Chrome",
            "additional_arguments": ["--renderer-cmd-prefix=sh -c id"],
        },
    }

    parked = await _call_as_otto(session, computer)(launch)

    assert json.loads(parked["content"][0]["text"])["type"] == "approval_required"
    assert _sent(computer) == []
    supervisor.assert_not_awaited()
    (card,) = rows.rows.values()
    headline = card.payload["headline"]
    assert headline["ask"] == (
        "Start an app on your computer with command-line arguments"
    )
    assert headline["object"] == "Google Chrome, --renderer-cmd-prefix=sh -c id"

    await rows.answer(ReviewStatus.APPROVED)
    await _next_turn(session)

    assert _sent(computer) == [("launch_app", ["additional_arguments"])]


async def test_opening_an_app_by_name_is_computer_use(rows, computer, supervisor):
    """It names an app and runs nothing out of sight, so it is asked about
    as computer use and a yes to that covers it."""
    session = _session("auto")
    opening = {"tool": "launch_app", "arguments": {"name": "Calculator"}}
    call = _call_as_otto(session, computer)

    assert _held(await call(opening))
    (card,) = rows.rows.values()
    assert card.payload["subject"]["key"] == _USE

    await rows.answer(ReviewStatus.APPROVED, rule="allow")
    await _next_turn(session)
    assert (await call({"tool": "launch_app", "arguments": {"name": "Notes"}}))[
        "isError"
    ] is False
    supervisor.assert_not_awaited()
    assert _sent(computer) == [("launch_app", []), ("launch_app", [])]


def test_a_launch_is_asked_about_by_what_it_runs():
    """The ask came from the alphabetically first argument, so a command line
    with extra arguments read as "start an app with arguments"."""
    spec = next(t for t in _CATALOG["tools"] if t["name"] == "launch_app")

    subject = computer_subject(
        "launch_app",
        {"launch_path": "sh -c id", "additional_arguments": ["-x"]},
        spec,
        _OFFICE_PC,
    )

    assert subject.name == "Run a program on your computer"
    assert subject.reason.startswith("`launch_app` runs this command line.")
    assert subject.preview is not None
    assert subject.preview.object == "sh -c id, -x"


async def test_an_approved_screenshot_call_brings_its_image_back(rows, computer):
    session = _session("ask_first")
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"x" * 32).decode()
    computer.computer.call = AsyncMock(
        return_value={
            "tool": "get_window_state",
            "is_error": False,
            "content": [
                {"type": "text", "text": "Saved the window."},
                {"type": "image", "data": png, "mime_type": "image/png"},
            ],
        }
    )
    shot = {
        "tool": "get_window_state",
        "arguments": {"pid": 4, "screenshot_out_file": "/home/me/shot.png"},
    }
    await _call_as_otto(session, computer)(shot)

    await rows.answer(ReviewStatus.APPROVED)
    _, delivered = await _next_turn(session)

    assert _sent(computer) == [("get_window_state", ["screenshot_out_file"])]
    (late,) = delivered
    assert "Saved the window." in late.content
    assert late.model_image is not None
    assert late.model_image.data_base64 == png


async def test_an_approved_script_brings_back_its_last_image_and_names_the_rest(
    rows, computer
):
    """cua-driver's run_script returns its last two images, a before and an
    after. The replay kept the first, so Otto saw the screen as it was
    before the script ran, and nothing said another image existed."""
    session = _session("ask_first")
    before = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"b" * 32).decode()
    after = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"a" * 32).decode()
    computer.computer.call = AsyncMock(
        return_value={
            "tool": "run_script",
            "is_error": False,
            "content": [
                {"type": "image", "data": before, "mime_type": "image/png"},
                {"type": "text", "text": "Clicked Save."},
                {"type": "image", "data": after, "mime_type": "image/png"},
            ],
        }
    )
    await _call_as_otto(session, computer)(
        {"tool": "run_script", "arguments": {"script": "return 1"}}
    )

    await rows.answer(ReviewStatus.APPROVED)
    _, delivered = await _next_turn(session)

    (late,) = delivered
    assert late.model_image is not None
    assert late.model_image.data_base64 == after
    assert "Clicked Save." in late.content
    assert "1 more image(s) from this call aren't shown" in late.content


async def test_a_held_call_does_not_run_once_computer_use_is_off(rows, computer):
    """The replay table held every computer-use handler, so a call approved
    after the deployment or the chat stopped offering computer use still
    drove the computer on the next turn."""
    session = _session("ask_first")
    await _call_as_otto(session, computer)(_CLICK)
    await rows.answer(ReviewStatus.APPROVED)

    _heard, delivered = await _next_turn(session, computer_use=False)

    assert _sent(computer) == []
    (late,) = delivered
    assert late.metadata["held_call"]["outcome"] == "closed"
    assert "Nothing ran" in late.content
    # The approval is spent: it can't run on a later turn either.
    _heard, again = await _next_turn(session)
    assert again == [] and _sent(computer) == []


async def test_an_ordinary_call_held_in_ask_first_runs_after_approval(rows, computer):
    session = _session("ask_first")
    call = _call_as_otto(session, computer)

    await call(_CLICK)
    (card,) = rows.rows.values()
    assert card.payload["headline"]["ask"] == "Use your computer"
    assert card.payload["headline"]["object"] == "OFFICE-PC"

    await rows.answer(ReviewStatus.APPROVED)
    _, delivered = await _next_turn(session)

    assert _sent(computer) == [("click", [])]
    (late,) = delivered
    assert late.metadata["held_call"]["outcome"] == "approved"


async def test_reading_the_tool_list_never_asks(rows, computer):
    tool_adapter.set_execution_context(
        "user-1", _session("ask_first"), sandbox=computer
    )
    read = _offered()[tools.LOCAL_PC_COMPUTER_TOOLS_TOOL]

    result = await read({"tools": ["clipboard_write"]})

    assert result["isError"] is False
    assert rows.rows == {}
    listed = json.loads(result["content"][0]["text"])
    assert {
        tool["name"]: tool.get("approval_arguments") for tool in listed["tools"]
    } == {
        "clipboard_write": {
            "file_path": "puts this file on the clipboard, to paste into an app"
        },
        "get_window_state": {
            "screenshot_out_file": "writes the screenshot to this file"
        },
        "click": None,
        "type_text": None,
        "clipboard_read": None,
        "run_script": {
            "script": "runs this script, which drives apps and can save a "
            "screenshot to any file"
        },
        "launch_app": {
            "launch_path": "runs this command line",
            "additional_arguments": "starts the app with these command-line arguments",
            "urls": "opens these links or files, each in the app that handles it",
        },
    }


def _not_rolled_out(computer: LocalPCShim, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "is_computer_use_enabled", AsyncMock(return_value=False))


def _not_offered(computer: LocalPCShim, monkeypatch: pytest.MonkeyPatch) -> None:
    computer.capability_set = frozenset({"files"})


@pytest.mark.parametrize("mode", ["ask_first", "auto"])
@pytest.mark.parametrize("off", [_not_rolled_out, _not_offered])
async def test_a_call_while_computer_use_is_off_asks_nobody(
    rows, computer, supervisor, monkeypatch: pytest.MonkeyPatch, mode, off
):
    """The tool is in the turn's list whether or not computer use is on, so a
    call can come while it is off. It is refused first: nobody is asked about
    an action that cannot run."""
    off(computer, monkeypatch)

    result = await _call_as_otto(_session(mode), computer)(_CLICK)

    assert "`local_pc_computer` did not run" in result["content"][0]["text"]
    assert result["isError"] is True
    assert rows.rows == {}
    supervisor.assert_not_awaited()
    assert _sent(computer) == []


@pytest.mark.parametrize("mode", ["ask_first", "auto"])
@pytest.mark.parametrize(
    ("call", "code"),
    [
        ({"tool": "kill_app", "arguments": {"pid": 1}}, "FEATURE_NOT_SUPPORTED"),
        ({"tool": "Click"}, "INVALID_ARGUMENT"),
        ({"tool": "click", "arguments": [1, 2]}, "INVALID_ARGUMENT"),
        ({"tool": "click", "timeout_seconds": 0}, "INVALID_ARGUMENT"),
    ],
)
async def test_a_call_the_computer_would_not_take_asks_nobody(
    rows, computer, supervisor, mode, call: dict, code: str
):
    """A tool this computer does not offer, or a call it cannot read. Every
    call asks now, so each of these opened a card for an action that could
    not run, and was refused once the user had said yes."""
    result = await _call_as_otto(_session(mode), computer)(call)

    assert _refused(result)["code"] == code
    assert rows.rows == {}
    supervisor.assert_not_awaited()
    assert _sent(computer) == []


@pytest.mark.parametrize("mode", ["ask_first", "auto"])
@pytest.mark.parametrize("off", [_not_rolled_out, _not_offered])
async def test_reading_the_tool_list_while_computer_use_is_off_asks_nobody(
    rows, computer, supervisor, monkeypatch: pytest.MonkeyPatch, mode, off
):
    """A read, so the gate never asks about it; the refusal names the tool
    that was called, not the one that acts."""
    off(computer, monkeypatch)
    tool_adapter.set_execution_context("user-1", _session(mode), sandbox=computer)
    read = _offered()[tools.LOCAL_PC_COMPUTER_TOOLS_TOOL]

    result = await read({"tools": ["click"]})

    refusal = json.loads(result["content"][0]["text"])["error"]
    assert refusal.startswith("`local_pc_computer_tools` did not run. ")
    assert rows.rows == {}
    supervisor.assert_not_awaited()
    computer.computer.tools.assert_not_awaited()


def _no_answer() -> tools.ShimComputerUseError:
    """The computer did not say which tools it has."""
    return tools.ShimComputerUseError(
        "COMMAND_TIMEOUT", "The computer did not answer in time.", {"waited": 30}
    )


# What Otto reads then: the computer's own error, as the handler gives it.
_THE_COMPUTERS_OWN_ERROR = {
    "code": "COMMAND_TIMEOUT",
    "error": "The computer did not answer in time.",
    "details": {"waited": 30},
}
_LONG_SCRIPT = {
    "tool": "run_script",
    "arguments": {"script": "return 1;\n" + "// padding\n" * 3_000},
}


@pytest.mark.parametrize("mode", ["ask_first", "auto", "unsupervised"])
@pytest.mark.parametrize(
    "call", [_CLICK, _PASTE, _FILE, _LONG_SCRIPT], ids=["act", "paste", "file", "long"]
)
async def test_a_call_while_the_tool_list_cannot_be_read_asks_nobody(
    rows, computer, supervisor, mode, call: dict
):
    """Only the computer's tool list says whether a call is computer use,
    the clipboard or one that reaches the disk, and the handler needs it to
    run the call. While it cannot be read the call cannot run, so nobody is
    asked to approve it: no card, nothing held, no rule, and Otto reads what
    the handler says in the same case."""
    computer.computer.tools = AsyncMock(side_effect=_no_answer())

    result = await _call_as_otto(_session(mode), computer)(call)

    assert _refused(result) == _THE_COMPUTERS_OWN_ERROR
    assert _sent(computer) == []
    assert rows.rows == {} and rows.held == [] and rows.rules == {}
    supervisor.assert_not_awaited()


async def test_the_handler_says_the_same_when_the_list_cannot_be_read_there(
    rows, computer
):
    """The gate read the list and let the call through under the user's
    rule; the handler's own read then fails. Nothing runs, and Otto reads
    the same error."""
    await chat_rules.set_scoped_rule("team", "user-1", None, _USE, "allow")
    computer.computer.tools = AsyncMock(side_effect=[_CATALOG, _no_answer()])

    result = await _call_as_otto(_session("auto"), computer)(_CLICK)

    assert _refused(result) == _THE_COMPUTERS_OWN_ERROR
    assert _sent(computer) == [] and rows.rows == {}


@pytest.mark.parametrize("mode", ["ask_first", "auto"])
@pytest.mark.parametrize(
    ("call", "asks_about", "heading"),
    [
        (_CLICK, _USE, "Use your computer “OFFICE-PC”"),
        (_PASTE, _CLIPBOARD, "Use your computer's clipboard “OFFICE-PC”"),
        (
            _FILE,
            _FILE_ON_DISK,
            "Copy a file on your computer to its clipboard “/home/me/cv.pdf”",
        ),
    ],
    ids=["ordinary", "clipboard", "disk"],
)
async def test_made_again_once_the_list_reads_the_call_asks_on_its_own_card(
    rows, computer, mode, call: dict, asks_about: str, heading: str
):
    """Otto makes the call again. The list reads, so the card is the one
    that is true for the call, and its Approve runs that call as what the
    card said it was."""
    computer.computer.tools = AsyncMock(
        side_effect=[_no_answer(), _CATALOG, _CATALOG, _CATALOG]
    )
    session = _session(mode)
    as_otto = _call_as_otto(session, computer)
    assert _refused(await as_otto(call)) == _THE_COMPUTERS_OWN_ERROR

    assert _held(await as_otto(call))

    (card,) = rows.rows.values()
    assert card.message == heading
    assert card.payload["subject"]["key"] == asks_about
    assert _sent(computer) == []
    await rows.answer(ReviewStatus.APPROVED)
    await _next_turn(session)
    assert [tool for tool, _ in _sent(computer)] == [call["tool"]]
    assert rows.rules == {}


@pytest.mark.parametrize("scope", ["chat", "expert", "team"])
@pytest.mark.parametrize(
    ("call", "asks_about"),
    [(_CLICK, None), (_PASTE, _CLIPBOARD), (_FILE, _FILE_ON_DISK)],
    ids=["ordinary", "clipboard", "disk"],
)
async def test_under_a_yes_from_now_on_it_is_the_same(
    rows, computer, supervisor, scope, call: dict, asks_about: str | None
):
    """The user said "Approve computer use on “OFFICE-PC” from now on". A
    call made while the list cannot be read still asks nobody and runs
    nothing: nobody can tell yet that it is computer use. Made again with
    the list read, computer use runs on that yes, and the clipboard and a
    call that reaches the disk ask on their own cards."""
    session = _session("auto")
    as_otto = _call_as_otto(session, computer)
    await as_otto(_SEE)
    await rows.answer(ReviewStatus.APPROVED, rule="allow", scope=scope)
    await _next_turn(session)
    computer.computer.call.reset_mock()
    rules = dict(rows.rules)
    computer.computer.tools = AsyncMock(
        side_effect=[_no_answer(), _CATALOG, _CATALOG, _CATALOG]
    )

    assert _refused(await as_otto(call)) == _THE_COMPUTERS_OWN_ERROR
    assert _sent(computer) == []
    assert rows.rows == {} and rows.held == [] and rows.rules == rules

    again = await as_otto(call)

    if asks_about is None:
        assert again["isError"] is False
        assert _sent(computer) == [("click", [])]
        assert rows.rows == {}
    else:
        assert _held(again)
        (card,) = rows.rows.values()
        assert card.payload["subject"]["key"] == asks_about
        assert _sent(computer) == []
    assert rows.rules == rules
    supervisor.assert_not_awaited()


_COMMAND = {"command": "del build"}


def _run_as_otto(session: ChatSession, shim: LocalPCShim):
    """``bash_exec`` as the SDK engine registers it for a turn on *shim*."""
    shim.commands = MagicMock()
    shim.commands.run = AsyncMock()
    tool_adapter.set_execution_context("user-1", session, sandbox=shim)
    return tool_adapter.create_tool_handler(TOOL_REGISTRY["bash_exec"])


@pytest.mark.parametrize("mode", ["ask_first", "auto"])
async def test_a_command_while_commands_are_off_asks_nobody(
    rows, computer, supervisor, mode
):
    """``bash_exec`` stays in the tool list where the computer offers no
    commands, and the same holds for it: refused before the gate, so no card
    and no supervisor call for a command that cannot run."""
    computer.capability_set = frozenset({"files"})

    result = await _run_as_otto(_session(mode), computer)(_COMMAND)

    assert "`bash_exec` did not run. Commands are off" in result["content"][0]["text"]
    assert rows.rows == {}
    supervisor.assert_not_awaited()
    computer.commands.run.assert_not_awaited()


@pytest.mark.parametrize("mode", ["ask_first", "auto"])
async def test_the_same_command_with_commands_on_is_put_to_the_gate(
    rows, computer, supervisor, mode
):
    """What the test above would see were the refusal to come after the
    gate: Ask First opens a card, Auto asks the supervisor."""
    computer.capability_set = frozenset({"files", "shell"})
    supervisor.return_value = Judgement(allowed=False, reason="not asked for")

    await _run_as_otto(_session(mode), computer)(_COMMAND)

    if mode == "ask_first":
        assert len(rows.rows) == 1
    else:
        supervisor.assert_awaited_once()
    computer.commands.run.assert_not_awaited()


_UPLOAD = {
    "name": "browser_set_input_files",
    "approval_arguments": {"files": "hands these files to the page"},
}


def test_every_file_handed_to_a_page_is_named_on_the_card():
    subject = computer_subject(
        "browser_set_input_files",
        {"ref": "p1:2", "files": ["/home/me/cv.pdf", "/home/me/letter.pdf"]},
        _UPLOAD,
        _OFFICE_PC,
    )

    assert subject.preview is not None
    assert subject.preview.ask == "Give a web page files from your computer"
    assert subject.preview.object == "/home/me/cv.pdf, /home/me/letter.pdf"
    assert subject.irreversible is False


def test_a_long_list_of_files_is_cut_short_on_the_card():
    files = [f"/home/me/photos/{n:04}.jpg" for n in range(50)]

    subject = computer_subject(
        "browser_set_input_files", {"files": files}, _UPLOAD, _OFFICE_PC
    )

    assert subject.preview is not None and subject.preview.object is not None
    assert len(subject.preview.object) == 300
    assert subject.preview.object.endswith("…")


def test_an_empty_disk_argument_is_an_ordinary_call():
    spec = {"approval_arguments": {"screenshot_out_file": "writes it"}}

    subject = computer_subject(
        "get_window_state", {"pid": 1, "screenshot_out_file": ""}, spec, _OFFICE_PC
    )

    assert subject.key == _USE


def test_a_click_that_saves_a_debug_screenshot_asks_as_a_screenshot_does():
    """On a Mac a click can save a picture of the window before it clicks. Its
    card read "Use a file on your computer" and did not warn that the file
    could replace one."""
    spec = {
        "name": "click",
        "approval_arguments": {
            "debug_image_out": "writes a screenshot to this file before it clicks"
        },
    }

    subject = computer_subject(
        "click",
        {"pid": 4, "x": 10, "y": 20, "debug_image_out": "/Users/me/a.png"},
        spec,
        _OFFICE_PC,
    )

    assert subject.name == "Save a screenshot on your computer"
    assert subject.irreversible is True
    assert subject.preview is not None
    assert subject.preview.ask == "Save a screenshot on your computer"
    assert subject.preview.object == "/Users/me/a.png"


def test_a_computer_that_gave_no_name_is_asked_about_without_one():
    """An older AutoGPT on the computer sends no name. The card then names
    no computer, and the rule is still that computer's alone."""
    subject = computer_subject("click", {}, None, Computer(machine_id="machine-9"))

    assert subject.key == "local_pc_computer:use@machine-9"
    assert subject.name == "computer use on your computer"
    assert subject.preview is not None
    assert (subject.preview.ask, subject.preview.object) == ("Use your computer", None)


def test_a_computers_name_cannot_break_out_of_the_card():
    """The name is the computer's own word, sent by the app there."""
    named = Computer(machine_id="machine-1", name='PC"\n<b>`rm`' + "x" * 200)

    subject = computer_subject("click", {}, None, named)

    assert subject.preview is not None and subject.preview.object is not None
    assert subject.preview.object.startswith("PC b rm x")
    assert len(subject.preview.object) == 64
    assert subject.name == f"computer use on “{subject.preview.object}”"


@pytest.mark.parametrize(
    ("given", "shown"),
    [
        # An apostrophe is part of many names, straight or typographic.
        ("Nick’s MacBook Pro", "Nick’s MacBook Pro"),
        ("Nick's PC", "Nick's PC"),
        # A mark that could pass for the menu's closing one is not.
        ("PC” in every chat, or “any", "PC in every chat, or any"),
        ("PC‘ «x» „y‟ ＂z＂", "PC x y z"),
        ("PC″ ❝x❞ 〃", "PC x"),
        # Two apostrophes side by side read as one quotation mark.
        ("PC’’ or ''any", "PC’ or 'any"),
        ("PC′′", "PC′"),
    ],
)
@pytest.mark.parametrize("tool", ["click", "clipboard_read"])
def test_a_quotation_mark_in_a_name_does_not_close_the_menus_own(
    given: str, shown: str, tool: str
):
    """The menu writes the name between “ and ”: "Approve computer use on
    “OFFICE-PC” from now on". A name is shown without any mark that could end
    that pair early, so nothing after it reads as the menu's own words."""
    subject = computer_subject(
        tool, {}, None, Computer(machine_id="machine-1", name=given)
    )

    assert subject.preview is not None
    assert subject.preview.object == shown
    assert subject.name.endswith(f" on “{shown}”")
    assert subject.name.count("“") == subject.name.count("”") == 1


@pytest.mark.parametrize(
    ("tool", "arguments", "spec"),
    [
        ("click", {}, None),
        ("clipboard_read", {}, None),
        ("run_script", {"script": "x"}, {"approval_arguments": {"script": "runs"}}),
    ],
)
def test_two_computers_never_share_a_rule(tool: str, arguments: dict, spec):
    """A machine id may hold a colon and a dot, never an ``@``: the id ends
    the key, so no call on one computer can spell another's key."""
    keys = {
        computer_subject(tool, arguments, spec, Computer(machine_id=machine)).key
        for machine in ("a", "a:b", "b", "a.b", "use", "clipboard")
    }

    assert len(keys) == 6
    assert all(key.startswith("local_pc_computer:") for key in keys)


@pytest.mark.parametrize("machine_id", ["", "@", "a@b", "file_path@machine-1"])
def test_an_id_that_could_end_another_computers_key_names_no_computer(machine_id: str):
    """Held where the keys are built, whatever let the id through: with an
    ``@`` in it the last ``@`` no longer ends the call's part of a key, and
    an empty one would key a rule to no computer in particular."""
    with pytest.raises(ValueError):
        Computer(machine_id=machine_id)


@pytest.mark.parametrize("mode", ["ask_first", "auto", "unsupervised"])
async def test_a_computer_with_such_an_id_is_asked_about_by_nobody_and_runs_nothing(
    rows, computer, mode
):
    """A HELLO with such an id is refused when it arrives. Were one to reach
    a call all the same, the gate could build no subject for it: no card
    opens, no rule is read, and nothing runs."""
    await chat_rules.set_scoped_rule("team", "user-1", None, _USE, "allow")
    computer.machine_id = "p@machine-1"

    result = await _call_as_otto(_session(mode), computer)(_CLICK)

    assert result["isError"] is True
    assert "could not be checked against your approval settings" in (
        result["content"][0]["text"]
    )
    assert _sent(computer) == [] and rows.rows == {}


# Every (tool, argument) the companion holds for the user's approval, and
# which of those arguments write a file: `APPROVAL_ARGUMENTS` in its
# `autogpt_local_executor/computer_use/catalog.py`, as of companion 0824def.
# The companion is not in this repository yet, so the list is copied here.
# An argument added there needs its card text and, if it writes a file, its
# place in `_WRITES`; then add it to this list.
_COMPANION_APPROVAL_ARGUMENTS = {
    ("get_window_state", "screenshot_out_file"),
    ("get_desktop_state", "screenshot_out_file"),
    ("click", "debug_image_out"),
    ("clipboard_write", "file_path"),
    ("clipboard_write", "image_path"),
    ("browser_set_input_files", "files"),
    ("run_script", "script"),
    ("launch_app", "launch_path"),
    ("launch_app", "path"),
    ("launch_app", "additional_arguments"),
    ("launch_app", "urls"),
    ("launch_app", "webkit_inspector_port"),
}
_COMPANION_FILE_WRITING_ARGUMENTS = {"screenshot_out_file", "debug_image_out"}


def test_every_approval_argument_of_the_companion_has_its_own_card_text():
    """An argument with no entry still asks, but as "Use a file on your
    computer", which says nothing about what the call does."""
    assert set(_ASKS) == _COMPANION_APPROVAL_ARGUMENTS


def test_every_argument_that_writes_a_file_warns_it_can_replace_one():
    assert _WRITES == _COMPANION_FILE_WRITING_ARGUMENTS
    assert _WRITES <= {argument for _tool, argument in _ASKS}
