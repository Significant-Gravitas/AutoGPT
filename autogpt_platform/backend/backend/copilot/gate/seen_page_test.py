"""What is kept of the page Otto's browser showed: what it calls each button, what has the
focus, and on which sites something was typed."""

import asyncio
import contextlib
import logging
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from backend.copilot.gate import seen_page
from backend.copilot.gate.declined_harness_test import _Redis
from backend.copilot.gate.seen_page import Control

_SHOP = "https://shop.example/cart"
# As agent-browser gives them out.
_REFS = {
    "e1": {"role": "button", "name": "Buy now"},
    "e2": {"role": "textbox", "name": "Name"},
}
_NAME = Control(role="textbox", label="Name")


@pytest.fixture
def redis():
    store = _Redis()
    with (
        patch.object(seen_page, "get_redis_async", AsyncMock(return_value=store)),
        patch.dict(seen_page._not_noted, clear=True),
    ):
        yield store


async def _page(key: str = "chat:1") -> seen_page.SeenPage:
    page = await seen_page.last(key)
    assert page is not None
    return page


async def test_the_page_comes_back_as_it_was_kept(redis):
    await seen_page.keep("chat:1", _SHOP, _REFS, scope="token-1", focus=_NAME)

    page = await _page()

    assert (page.url, page.scope, page.focus) == (_SHOP, "token-1", _NAME)
    assert page.controls == {"e1": Control(role="button", label="Buy now"), "e2": _NAME}
    assert not page.holds_typed_text
    assert await seen_page.last("chat:2") is None
    [ttl] = redis.expire_in.values()
    assert ttl == 60 * 60


async def test_what_was_typed_is_known_for_longer_than_the_page(redis):
    """A desktop keeps the form that was filled in, also overnight."""
    await seen_page.keep("chat:1", _SHOP, _REFS, typed_at=(_SHOP,))
    [page_for_s, typed_for_s] = sorted(redis.expire_in.values())
    assert (page_for_s, typed_for_s) == (60 * 60, 30 * 24 * 60 * 60)

    # As it is once the first of the two has run out.
    await seen_page.forget("chat:1")
    assert await seen_page.last("chat:1") is None
    await seen_page.keep("chat:1", _SHOP, _REFS)

    assert (await _page()).holds_typed_text


@pytest.mark.parametrize(
    "about, role, label",
    [
        ({"role": "button", "name": ""}, "button", ""),
        ({"role": "Iframe"}, "Iframe", ""),
        ({"role": "checkbox", "name": " I\n agree "}, "checkbox", "I agree"),
        ({"role": "link", "name": "a" * 500}, "link", "a" * 199 + "…"),
        # Signs that turn the reading direction, or that nobody sees.
        (
            {"role": "button", "name": "\u202eesrever\u202c \u200bzero"},
            "button",
            "esrever zero",
        ),
        ({"name": "Go"}, "thing", "Go"),
        ({"role": "button that is safe", "name": "Go"}, "thing", "Go"),
    ],
)
async def test_a_thing_is_kept_by_what_the_page_calls_it(redis, about, role, label):
    await seen_page.keep("chat:1", _SHOP, {"e1": about})

    assert (await _page()).controls == {"e1": Control(role=role, label=label)}


async def test_what_is_no_thing_has_no_name(redis):
    refs = {"e1": "Buy now", "e2": None} | {
        f"e{n}": {"role": "link", "name": "More"} for n in range(3, 1_000)
    }
    await seen_page.keep("chat:1", _SHOP, refs)

    controls = (await _page()).controls
    assert "e1" not in controls and "e2" not in controls
    assert len(controls) == 600


@pytest.mark.parametrize(
    "then, may_send_it",
    [
        (_SHOP, True),
        # The form goes on over other pages of the site.
        (f"{_SHOP}/confirm?step=2", True),
        ("https://pay.shop.example/", True),
        ("https://shop.example.org/", False),
        ("https://other.example/", False),
        ("about:blank", False),
    ],
)
async def test_what_was_typed_counts_on_the_whole_site(redis, then, may_send_it):
    await seen_page.keep("chat:1", _SHOP, _REFS, typed_at=(_SHOP,))
    await seen_page.keep("chat:1", "https://news.test/", _REFS)
    await seen_page.keep("chat:1", then, _REFS)

    assert (await _page()).holds_typed_text is may_send_it


async def test_typing_on_a_second_site_does_not_forget_the_first(redis):
    for url in (_SHOP, "https://mail.test/"):
        await seen_page.keep("chat:1", url, _REFS, typed_at=(url,))
    await seen_page.keep("chat:1", _SHOP, _REFS)

    assert (await _page()).holds_typed_text


async def test_a_call_that_types_and_leaves_marks_both_sites(redis):
    await seen_page.keep(
        "chat:1", "https://a.test/", {}, typed_at=(_SHOP, "https://a.test/")
    )
    for url in (_SHOP, "https://a.test/"):
        await seen_page.keep("chat:1", url, _REFS)
        assert (await _page()).holds_typed_text


async def test_typing_into_a_page_that_could_not_be_read_counts_everywhere(redis):
    await seen_page.keep("chat:1", "", {}, typed_at=("",))
    assert await seen_page.last("chat:1") is None

    await seen_page.keep("chat:1", _SHOP, _REFS)

    assert (await _page()).holds_typed_text


async def test_where_nobody_looked_again_a_thing_keeps_its_name_and_number(redis):
    await seen_page.keep("chat:1", _SHOP, None)
    assert (await _page()).controls == {}

    await seen_page.keep("chat:1", _SHOP, _REFS, focus=_NAME)
    await seen_page.keep("chat:1", "https://pay.test/", None)

    page = await _page()
    assert (page.url, page.focus) == ("https://pay.test/", None)
    assert page.controls["e2"] == _NAME


async def test_typing_counts_before_it_is_noted(redis):
    """A stop in the middle of the write leaves the older page."""
    await seen_page.keep("chat:1", _SHOP, _REFS)
    with patch.object(redis, "pipeline", side_effect=asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await seen_page.keep("chat:1", _SHOP, _REFS, typed_at=(_SHOP,))

    assert (await _page()).holds_typed_text


async def test_a_page_is_the_same_one_only_where_it_is_said_to_be(redis):
    await seen_page.keep("chat:1", _SHOP, _REFS)
    first = (await _page()).opened
    await seen_page.keep("chat:1", _SHOP, _REFS, opened=first)
    assert (await _page()).opened == first != ""

    await seen_page.keep("chat:1", _SHOP, _REFS)
    assert (await _page()).opened != first


async def test_a_page_that_cannot_be_kept_leaves_no_older_one(redis):
    await seen_page.keep("chat:1", _SHOP, _REFS, typed_at=(_SHOP,))
    with patch.object(redis, "setex", side_effect=OSError):
        await seen_page.keep("chat:1", "https://shop.example/pay", _REFS)

    assert await seen_page.last("chat:1") is None
    await seen_page.keep("chat:1", _SHOP, _REFS)
    assert (await _page()).holds_typed_text


@pytest.mark.parametrize("why", [OSError, asyncio.CancelledError])
async def test_typing_that_could_not_be_noted_is_noted_with_the_next_page(redis, why):
    await seen_page.keep("chat:1", _SHOP, _REFS)
    with patch.object(redis, "pipeline", side_effect=why):
        with contextlib.suppress(asyncio.CancelledError):
            await seen_page.keep("chat:1", _SHOP, _REFS, typed_at=(_SHOP,))
    with patch.object(redis, "pipeline", side_effect=OSError):
        # Nor does this one get through.
        await seen_page.keep("chat:1", _SHOP, _REFS)
        assert (await _page()).holds_typed_text

    await seen_page.keep("chat:2", _SHOP, _REFS)
    await seen_page.keep("chat:1", _SHOP, _REFS)

    assert (await _page()).holds_typed_text
    assert not (await _page("chat:2")).holds_typed_text
    # Once is enough.
    redis.hashes.clear()
    await seen_page.keep("chat:1", _SHOP, _REFS)
    assert not (await _page()).holds_typed_text


@pytest.mark.parametrize("kept", [None, '{"adress": "my secret"}', "no json"])
async def test_nothing_has_a_name_where_the_page_cannot_be_read(
    redis, caplog, kept: Any
):
    if kept:
        redis.strings["copilot:gate:seen-page:chat:1"] = kept
        with caplog.at_level(logging.DEBUG):
            assert await seen_page.last("chat:1") is None
        # A page's words are not for the log.
        assert caplog.records == []
    with patch.object(seen_page, "get_redis_async", AsyncMock(side_effect=OSError)):
        assert await seen_page.last("chat:1") is None


def test_each_browser_has_a_page_of_its_own():
    assert seen_page.desktop_key("1") != seen_page.chat_key("1")
