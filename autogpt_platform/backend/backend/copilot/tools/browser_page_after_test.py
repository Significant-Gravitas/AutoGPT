"""What is known of the browser's page after a call that failed, and after a screenshot."""

import pytest

from backend.copilot.gate.declined_harness_test import playing
from backend.copilot.tools.browser_page_test import _PAID, Browser


async def test_typing_that_failed_may_have_typed_all_the_same():
    chat = Browser()
    with playing(chat):
        await chat.open()
        chat.fails = {"type"}
        await chat.act("type", target="@e2", value="Ana")
        await chat.act("click", target="@e1")
        _, prompt = chat.sonnet_read

    assert "Text was typed on this site earlier in this chat" in prompt
    assert chat.done == [("type", "@e2", "Ana"), ("click", "@e1")]


async def test_after_a_click_that_failed_a_button_keeps_its_name_where_the_browser_is():
    """The browser finds it by the name that the last look gave it, or not at all."""
    chat = Browser()
    with playing(chat):
        await chat.open()
        chat.fails, chat.url = {"click"}, "https://pay.test/"
        await chat.act("click", target="@e1")
        await chat.act("click", target="@e1")
        read = chat.jev_says.await_args.args[1]

    assert "on the site pay.test." in read
    assert 'It will click on a button that the page calls "Next page".' in read


@pytest.mark.parametrize(
    "failing, asks", [("click", True), ("open", True), ("wait", False)]
)
async def test_enter_asks_after_a_call_that_failed_where_that_may_have_moved_the_focus(
    failing, asks
):
    chat = Browser()
    with playing(chat):
        await chat.open()
        await chat.act("fill", target="@e2", value="Ana")
        chat.fails = {failing}
        if failing == "open":
            await chat.open()
        else:
            await chat.act(
                failing, target="@e1" if failing == "click" else "#suggestions"
            )
        assert chat.waiting() == []
        await chat.act("press", value="Enter")

    assert bool(chat.waiting()) is asks
    assert (("press", "Enter") in chat.done) is not asks


async def test_a_page_that_failed_to_load_is_not_told_as_the_one_before():
    chat = Browser()
    with playing(chat):
        await chat.open()
        chat.fails = {"open"}
        await chat.open("https://pay.test/")
        await chat.act("press", value="PageDown")
        read = chat.jev_says.await_args.args[1]

    assert "on the site pay.test." in read


@pytest.mark.parametrize(
    "annotate, fails, named, looks",
    [
        ("true", set(), "Delete account", 1),
        # It may have come so far, which only another look can tell.
        ("true", {"screenshot"}, "Delete account", 2),
        ("false", set(), "Next page", 1),
    ],
)
async def test_a_screenshot_with_numbers_replaces_those_of_the_last_look(
    annotate, fails, named, looks
):
    """What came up on the page since then takes the first one."""
    chat = Browser()
    with playing(chat):
        await chat.open()
        chat.refs, chat.fails = _PAID, fails
        await chat.picture(annotate)
        assert chat.looks == looks
        await chat.act("click", target="@e1")
        read = chat.jev_says.await_args.args[1]

    assert f'It will click on a button that the page calls "{named}".' in read


async def test_a_screenshot_leaves_the_focus_where_it_is():
    chat = Browser()
    with playing(chat):
        await chat.open()
        await chat.act("fill", target="@e2", value="Ana")
        await chat.picture()
        await chat.act("press", value="Enter")

    assert chat.done == [("fill", "@e2", "Ana"), ("press", "Enter")]
