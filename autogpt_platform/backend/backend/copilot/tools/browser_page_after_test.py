"""What is known of the browser's page after a call that failed, after a screenshot, and
where the page changed by itself."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import ReviewStatus

from backend.copilot.gate import seen_page
from backend.copilot.gate.deciding_harness_test import jev_answers
from backend.copilot.gate.declined_harness_test import playing
from backend.copilot.tools.agent_browser import BrowserActTool
from backend.copilot.tools.browser_page_test import _BROWSER, _PAID, Browser, _held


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


async def test_typing_that_could_not_be_noted_is_known_after_the_next_look():
    chat = Browser()
    with playing(chat):
        await chat.open()
        with patch.object(chat.redis, "setex", side_effect=OSError), patch.object(
            chat.redis, "pipeline", side_effect=OSError
        ):
            await BrowserActTool()._execute(
                "user-1", chat.session(), action="fill", target="@e2", value="Ana"
            )
        await chat.picture()
        await chat.act("click", target="@e1")
        _, prompt = chat.sonnet_read

    assert "Text was typed on this site earlier in this chat" in prompt
    assert chat.done == [("fill", "@e2", "Ana"), ("click", "@e1")]


async def test_after_a_click_that_failed_a_button_keeps_its_name_where_the_browser_is():
    chat = Browser()
    with playing(chat):
        await chat.open()
        chat.fails, chat.leads_to = {"click"}, {"click": "https://pay.test/"}
        await chat.act("click", target="@e1")
        await chat.act("click", target="@e1")
        read = chat.jev_says.await_args.args[1]

    assert chat.done == [("click", "@e1"), ("click", "@e1")]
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


async def test_a_field_that_a_failed_click_was_meant_for_may_not_have_the_focus():
    chat = Browser()
    with playing(chat):
        await chat.open()
        chat.fails = {"click"}
        await chat.act("click", target="@e2")
        await chat.act("press", value="Enter")

    assert chat.done == [("click", "@e2")]
    assert len(chat.waiting()) == 1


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


async def test_a_button_that_got_another_name_meanwhile_is_not_clicked():
    chat = Browser()
    with playing(chat):
        await chat.open()
        chat.refs, chat.text = _PAID, '- button "Delete account" [ref=e1]'
        told = await chat.act("click", target="@e1")
        assert chat.done == []
        # The answer shows the page as it is, and so does the judge's next question.
        await chat.act("click", target="@e1")
        read = chat.jev_says.await_args.args[1]

    assert (told["error"], told["details"]) == ("page_changed", {"snapshot": chat.text})
    assert 'calls "Delete account"' in read
    assert chat.done == [("click", "@e1")]


async def test_a_click_goes_on_where_the_look_before_it_cannot_be_kept():
    chat = Browser()
    with playing(chat):
        await chat.open()
        with patch.object(chat.redis, "setex", side_effect=OSError):
            told = await chat.act("click", target="@e1")

    assert chat.done == [("click", "@e1")]
    assert told["current_url"] == chat.url


async def test_what_acts_on_nothing_goes_on_where_the_page_changed():
    chat = Browser()
    with playing(chat):
        await chat.open()
        chat.refs = _PAID
        told = await chat.act("press", value="PageDown")

    assert chat.done == [("press", "PageDown")]
    assert told["current_url"] == chat.url
    # Once as it was opened, and once afterwards.
    assert chat.looks == 2


async def _started_again(chat: Browser) -> None:
    await seen_page.forget(seen_page.chat_key(chat.session().session_id))


async def _navigated(chat: Browser) -> None:
    await chat.open()


async def _reloaded(chat: Browser) -> None:
    chat.jev_says.return_value = jev_answers("contained", "explicit")
    chat.says("contained", "explicit")
    await chat.act("reload")


@pytest.mark.parametrize(
    "again",
    [[_started_again], [_navigated], [_reloaded], [_started_again, _navigated]],
)
async def test_a_yes_is_not_to_the_same_page_opened_again(again):
    """What was filled in on it is gone."""
    chat = Browser()
    with playing(chat):
        await _held(chat)
        for step in again:
            await step(chat)
        [heard] = await chat.answer(ReviewStatus.APPROVED)

    assert chat.done == []
    assert "the page has changed since this call was checked" in heard


async def test_what_else_is_done_on_a_page_leaves_it_the_same():
    chat = Browser()
    with playing(chat):
        await _held(chat)
        await chat.picture()
        chat.jev_says.return_value = jev_answers("contained", "explicit")
        await chat.act("scroll")
        await chat.answer(ReviewStatus.APPROVED)

    assert chat.done == [("click", "@e1")]


async def test_typing_that_was_stopped_half_way_may_have_typed():
    """No page is kept after it."""
    chat = Browser()
    with playing(chat):
        await chat.open()
        stop = AsyncMock(side_effect=asyncio.CancelledError)
        with patch(f"{_BROWSER}._run", stop), pytest.raises(asyncio.CancelledError):
            await BrowserActTool()._execute(
                "user-1", chat.session(), action="fill", target="@e2", value="Ana"
            )
        await chat.act("click", target="@e1")
        _, prompt = chat.sonnet_read

    assert "Text was typed on this site earlier in this chat" in prompt
