"""Handler-level coverage for Otto's Local PC computer-use MCP tools."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import backend.copilot.sdk.computer_use_tools as tools
from backend.copilot.tools.local_pc_shim import (
    ComputerUseDriver,
    LocalPCShim,
    ShimComputerUseError,
)

_TOOLS = ("click", "get_window_state", "list_windows", "type_text")
_CATALOG = {
    "driver": {"name": "cua-driver", "version": "0.38.0", "runtime": "direct"},
    "instructions": "cua-driver: background GUI automation.",
    "tools": [
        {
            "name": "get_window_state",
            "description": "Read a window.\n\nLong details the summary leaves out.",
            "input_schema": {"type": "object", "properties": {"pid": {}}},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "click",
            "description": "Click an element. " + "x" * 400,
            "input_schema": {"type": "object", "properties": {"element_token": {}}},
            "annotations": None,
        },
    ],
}


@pytest.fixture(autouse=True)
def _user_in_the_computer_use_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its rollout flags are off by default; a user in the beta has them on."""
    monkeypatch.setattr(tools, "is_computer_use_enabled", AsyncMock(return_value=True))


def _shim(*, capabilities: tuple[str, ...] = ("computer_use",)) -> LocalPCShim:
    shim = LocalPCShim.__new__(LocalPCShim)
    shim.sandbox_id = "session-1"
    shim.platform = "linux"
    shim.machine_id = "machine-1"
    shim.allowed_root = "/home/test/workspace"
    shim.capabilities = list(capabilities)
    shim.capability_set = frozenset(capabilities)
    shim.computer_use_driver = ComputerUseDriver(
        name="cua-driver", version="0.38.0", runtime="direct"
    )
    shim.computer_use_tools = list(_TOOLS)
    shim._connection_generation = 1
    shim.computer = MagicMock()
    shim.computer.tools = AsyncMock(return_value=_CATALOG)
    shim.computer.call = AsyncMock(
        return_value={
            "tool": "click",
            "is_error": False,
            "content": [{"type": "text", "text": "Clicked."}],
            "structured_content": {"effect": "confirmed"},
        }
    )
    return shim


def _install(
    monkeypatch: pytest.MonkeyPatch, shim: LocalPCShim | None, *, approved: bool = True
) -> None:
    """A turn on *shim*, in a chat that can ask the user to approve a call.
    *approved*: the gate let the call through on what it acts on, as it does
    under the user's rule."""
    monkeypatch.setattr(tools, "get_current_sandbox", lambda: shim)
    monkeypatch.setattr(
        tools,
        "get_execution_context",
        lambda: ("user-1", SimpleNamespace(session_id="session-1")),
    )
    monkeypatch.setattr(tools, "approved_for", lambda _key: approved)
    monkeypatch.setattr(tools.gate, "gate_active", AsyncMock(return_value=True))


def _payload(result: dict) -> dict:
    return json.loads(result["content"][0]["text"])


class TestGating:
    @pytest.mark.asyncio
    async def test_no_executor_fails_closed(self, monkeypatch: pytest.MonkeyPatch):
        _install(monkeypatch, None)

        result = await tools._h_computer({"tool": "click"})

        assert result["isError"] is True
        assert _payload(result)["code"] == "NO_CONNECTED_COMPUTER"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("handler", ["_h_computer", "_h_computer_tools"])
    async def test_a_user_outside_the_computer_use_rollout_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, handler: str
    ):
        """A call held for approval replays through the handler on a later
        turn, maybe after the flag turned computer use off for the user."""
        shim = _shim()
        _install(monkeypatch, shim)
        gate = AsyncMock(return_value=False)
        monkeypatch.setattr(tools, "is_computer_use_enabled", gate)

        result = await getattr(tools, handler)({"tool": "click"})

        assert _payload(result)["code"] == "COMPUTER_USE_DISABLED"
        gate.assert_awaited_once_with("user-1")
        shim.computer.call.assert_not_awaited()
        shim.computer.tools.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_missing_capability_fails_closed(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        _install(monkeypatch, _shim(capabilities=("files",)))

        result = await tools._h_computer_tools({})

        assert result["isError"] is True
        assert _payload(result)["code"] == "CAPABILITY_NOT_GRANTED"

    @pytest.mark.asyncio
    async def test_a_shim_without_a_driver_offers_no_computer_use(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        shim = _shim()
        shim.computer_use_driver = None
        _install(monkeypatch, shim)

        result = await tools._h_computer({"tool": "click"})

        assert _payload(result)["code"] == "CAPABILITY_NOT_GRANTED"
        shim.computer.call.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("call", "key"),
        [
            ({"tool": "click"}, "local_pc_computer:use@machine-1"),
            ({"tool": "clipboard_read"}, "local_pc_computer:clipboard@machine-1"),
            (
                {"tool": "get_window_state", "arguments": {"out": "/tmp/a.png"}},
                "local_pc_computer:get_window_state:out@machine-1",
            ),
        ],
    )
    async def test_a_call_runs_only_on_the_gates_word_for_what_it_acts_on(
        self, monkeypatch: pytest.MonkeyPatch, call: dict, key: str
    ):
        """The handler asks the gate's seam about the subject this call is on
        this computer, as its tool list reads now, and runs on a yes."""
        shim = _shim()
        shim.computer_use_tools = [*_TOOLS, "clipboard_read"]
        shim.computer.tools = AsyncMock(
            return_value={
                **_CATALOG,
                "tools": [
                    {
                        "name": "get_window_state",
                        "approval_arguments": {"out": "writes the screenshot"},
                    }
                ],
            }
        )
        _install(monkeypatch, shim)
        asked: list[str] = []
        answer = [False]
        monkeypatch.setattr(
            tools, "approved_for", lambda key: asked.append(key) or answer[0]
        )

        refused = await tools._h_computer(call)

        assert _payload(refused)["code"] == "APPROVAL_REQUIRED"
        assert asked == [key]
        shim.computer.call.assert_not_awaited()

        answer[0] = True
        assert (await tools._h_computer(call))["isError"] is False
        shim.computer.call.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_call_the_gate_decided_as_something_else_is_told_to_call_again(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """The gate is on and let a call through, on what the call was when
        it was checked. It is something else now (the tool list reads
        differently, or another computer connected), so nothing covers it:
        Otto is told that, whatever the cause, not that nobody can ask."""
        shim = _shim()
        _install(monkeypatch, shim, approved=False)

        result = await tools._h_computer({"tool": "click"})

        payload = _payload(result)
        assert payload["code"] == "APPROVAL_REQUIRED"
        assert payload["error"] == (
            "`click` did not run: the call no longer matches what was approved, "
            "so nothing approved it as it stands. Nothing ran. Make the call "
            "again."
        )
        shim.computer.call.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("handler", "name", "args"),
        [
            ("_h_computer", "local_pc_computer", {"tool": "click"}),
            ("_h_computer_tools", "local_pc_computer_tools", {}),
        ],
    )
    async def test_where_nothing_can_ask_both_tools_say_computer_use_is_off(
        self, monkeypatch: pytest.MonkeyPatch, handler: str, name: str, args: dict
    ):
        """Computer use runs only on the user's approval, so in a chat that
        cannot ask for one it is off, like on a computer that does not offer
        it: each tool says so, in its own name, before the computer is asked
        anything. A yes that somehow stood would change nothing."""
        shim = _shim()
        shim.display_name = "OFFICE-PC"
        _install(monkeypatch, shim, approved=True)
        monkeypatch.setattr(tools.gate, "gate_active", AsyncMock(return_value=False))

        result = await getattr(tools, handler)(args)

        payload = _payload(result)
        assert payload["code"] == "APPROVAL_REQUIRED"
        assert payload["error"] == (
            f"`{name}` did not run. Computer use runs only once the user has "
            "approved it, and this chat cannot ask them: approval requests are "
            "not available here. Nothing the user can switch on changes that. "
            "Tell the user that computer use needs their approval and that this "
            "chat cannot ask for it, as said here, and offer no other way "
            "around it."
        )
        shim.computer.tools.assert_not_awaited()
        shim.computer.call.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_turn_with_no_chat_cannot_ask(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        shim = _shim()
        _install(monkeypatch, shim)
        monkeypatch.setattr(tools, "get_execution_context", lambda: ("user-1", None))

        result = await tools._h_computer({"tool": "click"})

        assert "this chat cannot ask them" in _payload(result)["error"]
        shim.computer.call.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_reading_the_tool_list_needs_no_ones_word(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """The driver's guidance and schemas, nothing from the user's screen:
        where the chat can ask, the list is read without anyone's yes."""
        shim = _shim()
        _install(monkeypatch, shim, approved=False)

        result = await tools._h_computer_tools({})

        assert result["isError"] is False
        assert _payload(result)["driver"]["name"] == "cua-driver"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("handler", "name"),
        [
            ("_h_computer", "local_pc_computer"),
            ("_h_computer_tools", "local_pc_computer_tools"),
        ],
    )
    @pytest.mark.parametrize(
        ("rolled_out", "capabilities", "code", "says"),
        [
            (
                False,
                ("computer_use",),
                "COMPUTER_USE_DISABLED",
                "Computer use is not available for this account yet, and there "
                "is nothing the user can switch on to get it.",
            ),
            (
                True,
                ("files",),
                "CAPABILITY_NOT_GRANTED",
                'Computer use is off on "OFFICE-PC": AutoGPT on that computer is '
                "not offering it, which means it was turned off there or could "
                "not start. To turn it on, the user starts AutoGPT on that "
                "computer again without `--disable-computer-use`. Once it is on, "
                "the user is asked to approve computer use on that computer "
                "where they have not already, and then it works.",
            ),
        ],
    )
    async def test_a_refused_call_says_why_and_how_it_is_turned_on(
        self,
        monkeypatch: pytest.MonkeyPatch,
        handler: str,
        name: str,
        rolled_out: bool,
        capabilities: tuple[str, ...],
        code: str,
        says: str,
    ):
        """The two tools are in the tool list wherever the feature is rolled
        out, so this is where the model learns computer use is off. It said
        "Skip computer use" or "ask the user to approve Local PC computer use
        in the AutoGPT UI", which told the user nothing they could do
        (SECRT-3953). The refusal names the tool that was called."""
        shim = _shim(capabilities=capabilities)
        shim.display_name = "OFFICE-PC"
        _install(monkeypatch, shim)
        monkeypatch.setattr(
            tools, "is_computer_use_enabled", AsyncMock(return_value=rolled_out)
        )

        result = await getattr(tools, handler)({"tool": "click"})

        payload = _payload(result)
        assert payload["code"] == code
        assert payload["error"].startswith(f"`{name}` did not run. ")
        assert says in payload["error"]
        assert payload["error"].endswith("offer no other way around it.")
        shim.computer.call.assert_not_awaited()
        shim.computer.tools.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("handler", "name"),
        [
            ("_h_computer", "local_pc_computer"),
            ("_h_computer_tools", "local_pc_computer_tools"),
        ],
    )
    @pytest.mark.parametrize(
        ("word", "switches"),
        [
            ("accessibility", "under Accessibility"),
            ("screen_recording", "under Screen Recording"),
            (
                "accessibility+screen_recording",
                "under Accessibility and under Screen Recording",
            ),
        ],
    )
    async def test_a_call_says_what_macos_has_not_allowed_and_names_autogpt(
        self,
        monkeypatch: pytest.MonkeyPatch,
        handler: str,
        name: str,
        word: str,
        switches: str,
    ):
        """The owner's Mac had computer use turned on and macOS had not
        allowed it yet. The model saw the screen with a command instead, and
        told him to allow Screen Recording "for the app that runs me (Terminal
        or similar)"; his list had AutoGPT in it (SECRT-4001)."""
        shim = _shim(capabilities=("shell", "files"))
        shim.platform = "darwin"
        shim.display_name = "Nicks-MacBook-Pro"
        shim.computer_use_problem = word
        _install(monkeypatch, shim)

        result = await getattr(tools, handler)({"tool": "click"})

        payload = _payload(result)
        assert payload["code"] == "CAPABILITY_NOT_GRANTED"
        assert payload["error"] == (
            f'`{name}` did not run. Computer use is not working on "Nicks-MacBook-Pro": '
            "macOS has not allowed it yet. The user allows it on that computer in "
            "System Settings, under Privacy & Security: they turn AutoGPT on "
            f"{switches}, then start AutoGPT again. It is in those lists as "
            '"AutoGPT"; where AutoGPT was installed from a command line instead, it '
            "is there as `autogpt-shim` or as the terminal that started it. After "
            "that the user is asked to approve computer use on that computer "
            "where they have not already, and then it works. Tell the user what "
            "macOS has not allowed and where they allow it, as said here."
        )
        shim.computer.call.assert_not_awaited()
        shim.computer.tools.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_older_app_gives_no_reason_and_the_call_says_what_is_known(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """The app on a person's Mac updates apart from the platform. One from
        before it gave a reason leaves computer use out and says no more."""
        shim = _shim(capabilities=("shell", "files"))
        shim.platform = "darwin"
        shim.display_name = "Nicks-MacBook-Pro"
        _install(monkeypatch, shim)

        result = await tools._h_computer({"tool": "click"})

        payload = _payload(result)
        assert payload["code"] == "CAPABILITY_NOT_GRANTED"
        assert payload["error"] == (
            '`local_pc_computer` did not run. Computer use is off on "Nicks-MacBook-Pro": '
            "AutoGPT on that computer is not offering it, which means it was turned "
            "off there or could not start. To turn it on, the user starts AutoGPT on "
            "that computer again without `--disable-computer-use`. Once it is on, "
            "the user is asked to approve computer use on that computer where they "
            "have not already, and then it works. If it was turned on already and "
            "computer use is still off here, it could not start, and nothing here "
            "says why. Tell the user what is off and how it is turned on, as said "
            "here, and offer no other way around it."
        )
        assert "macOS" not in payload["error"]
        shim.computer.call.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_reason_is_the_one_the_computer_gives_when_the_call_is_made(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """A status frame can change it under a connection, and the user can
        have allowed one of the two since the last call."""
        shim = _shim(capabilities=("shell", "files"))
        shim.computer_use_problem = "accessibility+screen_recording"
        _install(monkeypatch, shim)

        first = _payload(await tools._h_computer({"tool": "click"}))["error"]
        shim.computer_use_problem = "accessibility"
        second = _payload(await tools._h_computer({"tool": "click"}))["error"]

        assert "under Accessibility and under Screen Recording" in first
        assert "under Accessibility, then" in second
        assert "Screen Recording" not in second

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("word", "says"),
        [
            ("missing", "a part it needs is missing from that computer."),
            ("not_starting", "a part it needs did not start."),
            ("no_desktop", "AutoGPT found no desktop to control on that computer."),
            ("a_word_of_next_year", 'is turned on on "that" and is not working'),
        ],
    )
    async def test_what_else_keeps_it_from_working_is_not_called_a_switch(
        self, monkeypatch: pytest.MonkeyPatch, word: str, says: str
    ):
        """ "Nothing here says why", of a computer that had said why."""
        shim = _shim(capabilities=("shell", "files"))
        shim.display_name = "that"
        shim.computer_use_problem = word
        _install(monkeypatch, shim)

        error = _payload(await tools._h_computer({"tool": "click"}))["error"]

        assert says in error
        assert "nothing here says why" not in error
        assert "--disable-computer-use" not in error
        assert error.endswith("Tell the user what is not working, as said here.")
        shim.computer.call.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("rolled_out", "capabilities", "can_ask", "says"),
        [
            (False, ("files",), True, "not available for this account yet"),
            (True, ("computer_use",), False, "this chat cannot ask them"),
        ],
    )
    async def test_a_word_the_computer_gave_explains_nothing_else(
        self,
        monkeypatch: pytest.MonkeyPatch,
        rolled_out: bool,
        capabilities: tuple[str, ...],
        can_ask: bool,
        says: str,
    ):
        """What macOS has not allowed is why a computer does not offer
        computer use. It is not why an account has no computer use, nor why a
        chat that the computer offers it to cannot ask for it."""
        shim = _shim(capabilities=capabilities)
        shim.computer_use_problem = "accessibility"
        _install(monkeypatch, shim, approved=False)
        monkeypatch.setattr(
            tools, "is_computer_use_enabled", AsyncMock(return_value=rolled_out)
        )
        monkeypatch.setattr(tools.gate, "gate_active", AsyncMock(return_value=can_ask))

        error = _payload(await tools._h_computer({"tool": "click"}))["error"]

        assert says in error
        assert "macOS" not in error

    @pytest.mark.asyncio
    async def test_a_call_goes_out_on_the_connection_it_was_checked_on(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """The computer reconnects, offering more, while the call's tool list
        is being read. The call carries the connection it was checked on, and
        the request to the computer refuses one from another
        (``local_pc_shim_test``, COMPUTER_USE_CONNECTION_CHANGED)."""
        shim = _shim()
        _install(monkeypatch, shim)
        reading = asyncio.Event()
        read = asyncio.Event()

        async def slow_list(**_kwargs):
            reading.set()
            await read.wait()
            return _CATALOG

        shim.computer.tools = slow_list
        task = asyncio.create_task(tools._h_computer({"tool": "click"}))
        await reading.wait()
        shim._connection_generation += 1
        shim.computer_use_tools = [*_TOOLS, "launch_app"]
        read.set()
        await task

        sent_on = shim.computer.call.await_args.kwargs["_guard"]
        assert sent_on.generation == 1
        assert sent_on.computer_use_tools == _TOOLS
        assert not shim.connection_guard_matches(sent_on)

    @pytest.mark.asyncio
    async def test_a_tool_the_shim_does_not_offer_never_reaches_it(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        shim = _shim()
        _install(monkeypatch, shim)

        result = await tools._h_computer({"tool": "kill_app", "arguments": {"pid": 1}})

        assert _payload(result)["code"] == "FEATURE_NOT_SUPPORTED"
        assert _payload(result)["details"] == {"tool": "kill_app"}
        shim.computer.call.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "args",
        [
            {},
            {"tool": "Click"},
            {"tool": "click", "arguments": [1, 2]},
            {"tool": "click", "timeout_seconds": 0},
            {"tool": "click", "timeout_seconds": 601},
            {"tool": "click", "timeout_seconds": "10"},
        ],
    )
    async def test_malformed_calls_are_refused(
        self, monkeypatch: pytest.MonkeyPatch, args: dict
    ):
        shim = _shim()
        _install(monkeypatch, shim)

        result = await tools._h_computer(args)

        assert _payload(result)["code"] == "INVALID_ARGUMENT"
        shim.computer.call.assert_not_awaited()


class TestToolList:
    @pytest.mark.asyncio
    async def test_lists_guidance_and_summaries(self, monkeypatch: pytest.MonkeyPatch):
        shim = _shim()
        _install(monkeypatch, shim)

        result = await tools._h_computer_tools({})

        view = _payload(result)
        assert view["instructions"] == "cua-driver: background GUI automation."
        assert view["driver"]["name"] == "cua-driver"
        assert view["tools"][0] == {
            "name": "get_window_state",
            "summary": "Read a window.",
        }
        assert len(view["tools"][1]["summary"]) == 280
        assert "schemas" not in view

    @pytest.mark.asyncio
    async def test_returns_the_schemas_asked_for(self, monkeypatch: pytest.MonkeyPatch):
        shim = _shim()
        _install(monkeypatch, shim)

        result = await tools._h_computer_tools({"tools": ["click", "page"]})

        view = _payload(result)
        assert view["schemas"]["click"]["input_schema"] == {
            "type": "object",
            "properties": {"element_token": {}},
        }
        assert view["unknown_tools"] == ["page"]

    @pytest.mark.asyncio
    async def test_a_shim_error_is_structured(self, monkeypatch: pytest.MonkeyPatch):
        shim = _shim()
        shim.computer.tools = AsyncMock(
            side_effect=ShimComputerUseError(
                "DEPENDENCY_MISSING", "cua-driver is not installed", {"x": 1}
            )
        )
        _install(monkeypatch, shim)

        result = await tools._h_computer_tools({})

        assert _payload(result) == {
            "code": "DEPENDENCY_MISSING",
            "error": "cua-driver is not installed",
            "details": {"x": 1},
        }


class TestCall:
    @pytest.mark.asyncio
    async def test_relays_the_call_and_the_drivers_answer(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        shim = _shim()
        _install(monkeypatch, shim)

        result = await tools._h_computer(
            {
                "tool": "click",
                "arguments": {"element_token": "s1:4"},
                "timeout_seconds": 30,
            }
        )

        call = shim.computer.call.await_args
        assert call.args == ("click", {"element_token": "s1:4"})
        assert call.kwargs["timeout_seconds"] == 30
        assert result == {
            "content": [
                {"type": "text", "text": "Clicked."},
                {"type": "text", "text": json.dumps({"effect": "confirmed"})},
            ],
            "isError": False,
        }

    @pytest.mark.asyncio
    async def test_images_reach_the_model(self, monkeypatch: pytest.MonkeyPatch):
        shim = _shim()
        tree = "- frame\n" + '  - [1] button "Save"\n' * 20
        shim.computer.call = AsyncMock(
            return_value={
                "tool": "get_window_state",
                "is_error": False,
                "content": [
                    {"type": "text", "text": tree},
                    {"type": "image", "data": "aW1n", "mime_type": "image/png"},
                ],
                "structured_content": {"tree_markdown": tree, "snapshot_id": "s1"},
            }
        )
        _install(monkeypatch, shim)

        result = await tools._h_computer({"tool": "get_window_state"})

        content = result["content"]
        assert content[1] == {"type": "image", "data": "aW1n", "mimeType": "image/png"}
        # The tree is in the text already; it isn't sent twice.
        assert json.loads(content[2]["text"]) == {
            "tree_markdown": "(shown in the text above)",
            "snapshot_id": "s1",
        }

    @pytest.mark.asyncio
    async def test_the_drivers_error_is_an_error_result(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        shim = _shim()
        shim.computer.call = AsyncMock(
            return_value={
                "tool": "click",
                "is_error": True,
                "content": [{"type": "text", "text": "The element token is stale."}],
                "structured_content": None,
            }
        )
        _install(monkeypatch, shim)

        result = await tools._h_computer({"tool": "click"})

        assert result["isError"] is True
        assert result["content"] == [
            {"type": "text", "text": "The element token is stale."}
        ]

    @pytest.mark.asyncio
    async def test_a_shim_refusal_is_structured(self, monkeypatch: pytest.MonkeyPatch):
        shim = _shim()
        shim.computer.call = AsyncMock(
            side_effect=ShimComputerUseError(
                "CLIPBOARD_CONCEALED",
                "A password manager marked the clipboard private.",
                {"reason": "concealed_type"},
            )
        )
        _install(monkeypatch, shim)

        result = await tools._h_computer({"tool": "click"})

        assert _payload(result)["code"] == "CLIPBOARD_CONCEALED"

    def test_only_the_call_tool_is_registered_as_mutating(self):
        assert tools.LOCAL_PC_COMPUTER_TOOL_NAMES == [
            "local_pc_computer_tools",
            "local_pc_computer",
        ]
