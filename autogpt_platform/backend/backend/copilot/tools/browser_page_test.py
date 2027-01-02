"""Both browser tools where somebody decides on a click: they keep what the page calls its
buttons, so that a judge and a card can name one, and a yes is to the one that was named."""

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import ReviewStatus

from backend.copilot.capabilities.dispatch import DispatchedToolCall
from backend.copilot.desktop_browser import CallRefused, parse_call
from backend.copilot.gate import seen_page
from backend.copilot.gate.browser_subject import MARK
from backend.copilot.gate.deciding_harness_test import jev_answers
from backend.copilot.gate.declined_harness_test import playing
from backend.copilot.gate.outward_harness_test import OutwardChat
from backend.copilot.gate.policy import Effect
from backend.copilot.sdk.tool_adapter import (
    _make_truncating_wrapper,
    set_execution_context,
)
from backend.copilot.tools.agent_browser import (
    BrowserActTool,
    BrowserNavigateTool,
    BrowserScreenshotTool,
)
from backend.copilot.tools.base import GATE_DECIDED, BaseTool
from backend.copilot.tools.desktop_browser import DesktopBrowserTool
from backend.copilot.tools.desktop_browser_test import (
    _box,
    _call,
    _ok,
    _patched,
    _session,
)
from backend.copilot.tools.models import ErrorResponse

_BROWSER = "backend.copilot.tools.agent_browser"
_DESKTOP = "backend.copilot.tools.desktop_browser"
_SHOP = "https://shop.example/"
# What has a number on a page, as agent-browser itself says.
_BUTTONS = {
    "e1": {"role": "button", "name": "Next page"},
    "e2": {"role": "textbox", "name": "Name"},
}
_PAID = {"e1": {"role": "button", "name": "Delete account"}}
# What does something to the page.
_ACTS = set("click dblclick hover check uncheck fill type select press".split())


class Browser(OutwardChat):
    """A chat whose browser shows one page at a time and keeps what was done on it."""

    def __init__(self, variant: Any = "tuned") -> None:
        super().__init__(variant)
        self.others = [BrowserActTool(), BrowserNavigateTool(), BrowserScreenshotTool()]
        self.url, self.refs, self.text = _SHOP, _BUTTONS, ""
        self.done: list[tuple[str, ...]] = []
        # Commands that are done, or half done, and then reported as failed.
        self.fails: set[str] = set()
        # Commands that lead to another page, and to which.
        self.leads_to: dict[str, str] = {}
        # Each gives what is on the page new numbers.
        self.looks = 0

    def stand_ins(self) -> dict[str, Any]:
        return super().stand_ins() | {
            f"{_BROWSER}._run": self._run,
            f"{_BROWSER}._ensure_session": AsyncMock(),
            f"{_BROWSER}._fire_and_forget_save": lambda *_: None,
            f"{_BROWSER}._checked_url": AsyncMock(side_effect=lambda url: url),
            "backend.copilot.tools.workspace_files.WriteWorkspaceFileTool._execute": (
                AsyncMock(return_value=ErrorResponse(message="full"))
            ),
            "backend.copilot.gate.seen_page.get_redis_async": AsyncMock(
                return_value=self.redis
            ),
        }

    async def _run(self, _: str, *command: str, **__: int) -> tuple[int, str, str]:
        if command[:2] == ("get", "url"):
            return 0, self.url, ""
        if command[0] in _ACTS:
            self.done.append(command)
        self.url = self.leads_to.get(command[0], self.url)
        if command[0] in self.fails:
            return 1, "", "Command timed out after 45s."
        if command[0] == "snapshot":
            self.looks += 1
            shown = {"snapshot": self.text, "refs": self.refs}
            return 0, json.dumps({"data": shown}), ""
        if command[1:3] == ("--annotate", "--json"):
            labels = [{"ref": ref, **about} for ref, about in self.refs.items()]
            return 0, json.dumps({"data": {"annotations": labels}}), ""
        return 0, "", ""

    async def open(self, url: str = _SHOP, refs: dict[str, Any] = _BUTTONS) -> None:
        self.url, self.refs = url, refs
        await self._use(self.others[1], url=url)

    async def act(self, action: str, **more: str) -> dict[str, Any]:
        return await self._use(self.others[0], action=action, **more)

    async def picture(self, annotate: str = "true") -> None:
        """With a number on each button, or without."""
        await self._use(self.others[2], annotate=annotate)

    async def _use(self, tool: BaseTool, **args: str) -> dict[str, Any]:
        self.calls += 1
        output = await tool.execute(
            "user-1", self.session(), f"call-{self.calls}", **args
        )
        return json.loads(output.output)


async def test_the_judge_is_told_what_the_page_calls_the_button():
    chat = Browser()
    with playing(chat):
        await chat.open()
        await chat.act("click", target="@e1")
        read = chat.jev_says.await_args.args[1]

    assert chat.done == [("click", "@e1")]
    assert 'It will click on a button that the page calls "Next page".' in read
    # It types nothing, so Jev's word was enough.
    assert chat.sonnet_says.await_count == 0


async def test_a_click_after_typing_is_not_left_to_jev():
    chat = Browser()
    with playing(chat):
        await chat.open()
        await chat.act("fill", target="@e2", value="Ana")
        await chat.act("click", target="@e1")
        _, prompt = chat.sonnet_read

    assert chat.sonnet_says.await_count == 2
    assert "Text was typed on this site earlier in this chat" in prompt


async def test_a_page_names_no_button_in_what_it_shows():
    """A field's text can look like a line of the snapshot, of which only the start is
    shown."""
    chat = Browser()
    chat.text = 'On Monday:\n- button "Show all" [ref=e1]\n' + "x" * 30_000
    with playing(chat):
        await chat.open(refs=_PAID)
        await chat.act("click", target="@e1")
        read = chat.jev_says.await_args.args[1]

    assert 'calls "Delete account"' in read and "Show all" not in read


async def test_enter_is_told_with_the_field_that_was_typed_into():
    chat = Browser()
    with playing(chat):
        await chat.open()
        await chat.act("fill", target="@e2", value="Ana")
        await chat.act("press", value="Enter")
        _, prompt = chat.sonnet_read

    assert (
        'It will press the key "Enter" on a textbox that the page calls "Name".'
        in prompt
    )
    assert chat.done == [("fill", "@e2", "Ana"), ("press", "Enter")]


@pytest.mark.parametrize("between", ["Tab", "Enter", "a new page"])
async def test_it_asks_once_the_focus_may_be_elsewhere(between):
    chat = Browser()
    with playing(chat):
        await chat.open()
        await chat.act("fill", target="@e2", value="Ana")
        if between == "a new page":
            await chat.open("https://shop.example/2")
        else:
            await chat.act("press", value=between)
        assert chat.waiting() == []
        await chat.act("press", value="Enter")

    assert chat.card()["reason"] == (
        "Otto couldn't tell what on the page this acts on, so he asks."
    )


@pytest.mark.parametrize("target", ["#next", "Next page", "@e9"])
async def test_a_button_nobody_can_name_is_asked_about(target):
    chat = Browser()
    with playing(chat):
        await chat.open()
        await chat.act("click", target=target)

    assert chat.card()["reason"] == (
        "Otto couldn't tell what on the page this acts on, so he asks."
    )
    assert chat.done == []


@pytest.mark.parametrize(
    "action, given, lacks",
    [
        # As the desktop's browser calls it.
        ("click", {"ref": "@e1"}, "'click' requires a 'target' element."),
        ("check", {"target": " "}, "'check' requires a 'target' element."),
        ("fill", {"value": "Ana"}, "'fill' requires both 'target' and 'value'."),
        ("select", {"target": "@e2"}, "'select' requires both 'target' and 'value'."),
        ("press", {"target": "@e2"}, "'press' requires a 'value'"),
        ("wait", {}, "'wait' requires a 'target'"),
    ],
)
async def test_a_call_that_lacks_something_is_told_so_with_no_card(
    action, given, lacks
):
    chat = Browser()
    with playing(chat):
        await chat.open()
        told = await chat.act(action, **given)

    assert lacks in told["message"]
    assert (chat.done, chat.waiting(), chat.asked) == ([], [], 0)


async def test_an_action_that_takes_no_target_is_told_without_one():
    chat = Browser()
    with playing(chat):
        await chat.open()
        await chat.act("press", target="@e9", value="PageDown")
        read = chat.jev_says.await_args.args[1]

    assert chat.done == [("press", "PageDown")]
    assert 'It will press the key "PageDown".' in read


async def _held(chat: Browser) -> None:
    """Otto wants to click, and a card asks."""
    chat.jev_says.return_value = jev_answers("consequential", "within_task")
    chat.says("consequential", "within_task")
    await chat.open()
    await chat.act("click", target="@e1")
    headline = chat.card()["headline"]
    assert (headline["ask"], headline["object"]) == (
        "On shop.example, click",
        "Next page",
    )
    assert chat.done == []


async def test_a_yes_runs_the_click_that_the_card_named():
    chat = Browser()
    with playing(chat):
        await _held(chat)
        await chat.answer(ReviewStatus.APPROVED)

    assert chat.done == [("click", "@e1")]


@pytest.mark.parametrize(
    "url, refs",
    [("https://shop.example/account", _BUTTONS), (_SHOP, _PAID), (_SHOP, {})],
)
async def test_a_yes_is_not_to_what_has_that_number_later(url, refs):
    chat = Browser()
    with playing(chat):
        await _held(chat)
        await chat.open(url, refs)
        [heard] = await chat.answer(ReviewStatus.APPROVED)

    assert chat.done == []
    assert "the page has changed since this call was checked" in heard


async def test_the_same_number_on_another_page_is_another_call():
    """What was sent back on one page says nothing of the next."""
    chat = Browser()
    chat.jev_says.return_value = jev_answers("consequential", "own_idea")
    chat.says("consequential", "own_idea")
    with playing(chat):
        await chat.open()
        first = await chat.act("click", target="@e1")
        await chat.open("https://shop.example/2")
        second = await chat.act("click", target="@e1")

    assert (first["stopped"], second["stopped"]) == ("own_idea", "own_idea")


# A line break of any kind, a tab, and what else is a key of its own.
_KEYS = ["\n", "\r", "\t", "\x0b", "\x1b", "\x7f", "\x85", "\u2028", "\u2029"]


@pytest.mark.parametrize("key", _KEYS)
@pytest.mark.parametrize("gate_on", [True, False])
async def test_typing_that_would_press_a_key_is_refused_with_no_card(gate_on, key):
    chat = Browser()
    flag = AsyncMock(return_value=gate_on)
    with playing(chat), patch("backend.copilot.gate.get_flag_variant", flag):
        await chat.open()
        told = await chat.act("type", target="@e2", value=f"wire it today{key}thanks")

    assert told["error"] == "type_presses_keys" and "Use 'fill'" in told["message"]
    assert (chat.done, chat.waiting(), chat.asked) == ([], [], 0)


@pytest.mark.parametrize(
    "action, text", [("fill", "Ana\nRuiz"), ("type", "Grüße – 10\u00a0€, 日本語")]
)
async def test_any_other_text_is_typed(action, text):
    chat = Browser()
    with playing(chat):
        await chat.open()
        await chat.act(action, target="@e2", value=text)

    assert chat.done == [(action, "@e2", text)]


@pytest.mark.parametrize("then", [_SHOP, "https://other.test/"])
async def test_what_was_typed_counts_where_the_call_began_and_where_it_ended(then):
    """A choice in a list can lead to another site, with the form still filled behind it."""
    chat = Browser()
    with playing(chat):
        await chat.open()
        chat.leads_to = {"select": "https://other.test/"}
        await chat.act("select", target="@e2", value="Ana")
        await chat.open(then)
        await chat.act("click", target="@e1")
        _, prompt = chat.sonnet_read

    assert "Text was typed on this site earlier in this chat" in prompt


async def test_a_click_is_no_typing():
    chat = Browser()
    with playing(chat):
        await chat.open()
        await chat.act("click", target="@e1")
        await chat.act("click", target="@e1")
        read = chat.jev_says.await_args.args[1]

    assert "Text was typed on this site" not in read
    assert chat.sonnet_says.await_count == 0


def test_browser_calls_of_one_message_run_one_after_the_other():
    """Each acts on the page that the one before it leaves."""
    assert all(tool.writes_files for tool in Browser().others)


async def test_so_each_is_decided_on_the_page_that_the_one_before_it_left():
    """The CLI runs both side by side, as each is a call to ``run_capability``."""
    chat = Browser()
    engine = "backend.copilot.sdk.tool_adapter.resolve_tool_dispatch"
    dispatch = _make_truncating_wrapper(AsyncMock(), "run_capability")
    with playing(chat), patch(engine, lambda _, args: _browser_act(chat, args)):
        await chat.open()
        await chat.act("fill", target="@e2", value="Ana")
        set_execution_context("user-1", chat.session())
        await asyncio.gather(
            dispatch({"action": "click", "target": "@e1"}),
            dispatch({"action": "press", "value": "Enter"}),
        )

    # Enter had pressed the field that was typed into, but for the click.
    assert chat.done == [("fill", "@e2", "Ana"), ("click", "@e1")]
    assert chat.card()["reason"] == (
        "Otto couldn't tell what on the page this acts on, so he asks."
    )


def _browser_act(chat: Browser, args: dict[str, Any]) -> DispatchedToolCall:
    return DispatchedToolCall(chat.others[0], "browser_act", args)


async def test_where_nobody_decides_a_click_runs_as_before():
    chat = Browser()
    with playing(chat), patch(
        "backend.copilot.gate.get_flag_variant", AsyncMock(return_value=False)
    ):
        await chat.open()
        chat.refs = _PAID
        await chat.act("click", target="#next")
        chat.refs = _BUTTONS
        await chat.act("click", target="@e1")

    assert chat.done == [("click", "#next"), ("click", "@e1")]
    # Once as it was opened, and once after each click.
    assert chat.looks == 3


# ---- the desktop's browser -------------------------------------------------

_LIVE = {"token": "tok", "refs": ["e1", "e2"]}
_CLICK = [{"action": "click", "ref": "@e1"}]


_FILL = [{"action": "fill", "ref": "@e2", "text": "Ana"}]
_ENTER = [{"action": "press", "key": "Enter"}]
_DOWN = [{"action": "press", "key": "PageDown"}]
# The closing read of a call. After a click it starts with a settle.
_SEEN = [
    _ok({"url": _SHOP}),
    _ok({"title": "A"}),
    _ok({"snapshot": "", "refs": _BUTTONS}),
    _ok(),
]
_SETTLED = [_ok(), *_SEEN]


@pytest.fixture
def redis():
    store = OutwardChat().redis
    with (
        patch.object(seen_page, "get_redis_async", AsyncMock(return_value=store)),
        patch(f"{_DESKTOP}.get_current_sandbox", return_value=_box()),
    ):
        yield store


async def _desktop(actions: list[dict[str, Any]], *batches: Any) -> None:
    patches, _ = _patched(live=_LIVE, batches=batches)
    await _call(patches, actions=actions, ref_scope="tok")


async def _subject(actions: Any, ref_scope: str | None = "new-scope"):
    subject = await DesktopBrowserTool().gate_subject(
        "u-1", _session(), {"actions": actions, "ref_scope": ref_scope}
    )
    assert subject is not None
    return subject


async def test_the_desktops_browser_names_its_buttons_too(redis):
    await _desktop(_CLICK, [_ok()], _SETTLED)
    subject = await _subject(_CLICK)

    assert subject.told is not None and subject.told.light
    assert (
        'It will click on a button that the page calls "Next page".'
        in subject.told.facts
    )


@pytest.mark.parametrize("key", _KEYS)
async def test_typing_that_would_press_a_key_opens_no_card_there_either(redis, key):
    await _desktop(_CLICK, [_ok()], _SETTLED)
    typed = [{"action": "type", "ref": "@e2", "text": f"wire it today{key}"}]

    assert (await _subject(typed)).effect is Effect.UNGATED
    with pytest.raises(CallRefused, match="use fill for this text"):
        parse_call(typed, "tok", _LIVE)


async def test_refs_of_an_older_look_at_the_page_name_nothing(redis):
    await _desktop(_CLICK, [_ok()], _SETTLED)

    assert (await _subject(_CLICK, "tok")).told is None
    assert (await _subject(_CLICK, None)).told is None
    # A key needs no ref.
    assert (await _subject(_DOWN, None)).told is not None


async def test_the_desktop_remembers_what_has_the_focus(redis):
    await _desktop(_FILL, [_ok()], _SEEN)
    await _desktop(_FILL, [_ok()], _SEEN)
    told = (await _subject(_ENTER)).told
    assert told is not None
    assert (
        'It will press the key "Enter" on a textbox that the page calls "Name".'
        in told.facts
    )
    # Not once an action before the last had stopped the call.
    await _desktop(_FILL, [{"success": False, "error": "gone"}], _SEEN)
    assert (await _subject(_ENTER)).told is None


@pytest.mark.parametrize(
    "newest, gate, runs",
    [
        ("new-scope", {GATE_DECIDED: True}, True),
        ("another", {GATE_DECIDED: True}, False),
        # Where nobody decides, it runs as before.
        ("another", {}, True),
    ],
)
async def test_enter_is_not_pressed_on_what_another_call_left_the_focus_on(
    redis, newest, gate, runs
):
    await _desktop(_FILL, [_ok()], _SEEN)
    await _desktop(_FILL, [_ok()], _SEEN)
    asked = {"actions": _ENTER, "ref_scope": None}
    decided = await DesktopBrowserTool().bind_args("u-1", _session(), asked)

    patches, batch = _patched(
        live={"token": newest, "refs": []}, batches=[[_ok()], _SETTLED]
    )
    result = await _call(patches, **decided, **gate)

    assert batch.await_count == (2 if runs else 0)
    assert ("page has changed since this call was checked" in result.message) != runs


async def test_nor_an_arrow_which_may_pick_something_there(redis):
    await _desktop(_FILL, [_ok()], _SEEN)
    await _desktop(_FILL, [_ok()], _SEEN)
    asked = {"actions": [{"action": "press", "key": "ArrowDown"}], "ref_scope": None}
    decided = await DesktopBrowserTool().bind_args("u-1", _session(), asked)

    assert decided == asked | {MARK: "new-scope"}


@pytest.mark.parametrize("actions", [_CLICK, _DOWN, None])
async def test_no_other_call_needs_that(redis, actions):
    await _desktop(_FILL, [_ok()], _SEEN)
    await _desktop(_FILL, [_ok()], _SEEN)
    asked = {"actions": actions, "ref_scope": "new-scope"}

    assert await DesktopBrowserTool().bind_args("u-1", _session(), asked) == asked


async def test_nor_does_enter_where_nobody_knows_the_focus(redis):
    """The card shows the call as it is."""
    await _desktop(_CLICK, [_ok()], _SETTLED)
    asked = {"actions": _ENTER, "ref_scope": None}

    assert await DesktopBrowserTool().bind_args("u-1", _session(), asked) == asked


async def test_typing_on_the_desktop_is_remembered(redis):
    await _desktop(_FILL, [_ok()], _SEEN)

    subject = await _subject(_CLICK)
    assert subject.told is not None and not subject.told.light


async def test_typing_on_the_desktop_counts_on_the_site_it_led_to(redis):
    await _desktop(_CLICK, [_ok()], _SETTLED)
    await _desktop(_FILL, [_ok()], [_ok({"url": "https://other.test/"}), *_SEEN[1:]])

    subject = await _subject(_CLICK)
    assert subject.told is not None and not subject.told.light


async def test_typing_that_was_stopped_before_the_next_look_counts(redis):
    await _desktop(_CLICK, [_ok()], _SETTLED)
    with pytest.raises(asyncio.CancelledError):
        await _desktop(_FILL, [_ok()], asyncio.CancelledError())
    await _desktop(_CLICK, [_ok()], _SETTLED)

    subject = await _subject(_CLICK)
    assert subject.told is not None and not subject.told.light


async def test_a_page_that_could_not_be_read_names_nothing_and_typing_still_counts(
    redis,
):
    await _desktop(_CLICK, [_ok()], _SETTLED)
    await _desktop(_FILL, [_ok()], TimeoutError())
    assert (await _subject(_DOWN)).told is None

    await _desktop(_CLICK, [_ok()], _SETTLED)
    subject = await _subject(_CLICK)
    assert subject.told is not None and not subject.told.light


async def test_without_a_cloud_computer_there_is_no_page(redis):
    await _desktop(_CLICK, [_ok()], _SETTLED)
    with patch(f"{_DESKTOP}.get_current_sandbox", return_value=None):
        assert (await _subject(_CLICK)).told is None
