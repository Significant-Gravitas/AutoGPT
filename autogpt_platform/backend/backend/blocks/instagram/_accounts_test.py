"""Which account a block acts as when one connection covers several."""

from typing import Any

import pytest

from backend.blocks._base import Block
from backend.blocks.instagram._accounts import InstagramAccount, pick_account
from backend.blocks.instagram._config import TEST_CREDENTIALS
from backend.blocks.instagram._fake_instagram_test import fake_instagram, run
from backend.blocks.instagram.comments import InstagramGetMediaCommentsBlock
from backend.blocks.instagram.media import InstagramListMediaBlock
from backend.blocks.instagram.messages import (
    InstagramSendDirectMessageBlock,
    InstagramSendPrivateReplyBlock,
)
from backend.util.exceptions import BlockExecutionError

SHOP = InstagramAccount(id="17841400000000001", username="mapleflorist")
CAFE = InstagramAccount(id="17841400000000002", username="Maple.Cafe")
BOTH = TEST_CREDENTIALS.model_copy(
    update={"metadata": {"accounts": [SHOP.model_dump(), CAFE.model_dump()]}}
)
SENT = {"recipient_id": "777", "message_id": "mid-1"}

ACTS_AS_ONE = [
    (InstagramListMediaBlock, "GET", "media", {"data": []}, {}),
    (
        InstagramSendPrivateReplyBlock,
        "POST",
        "messages",
        SENT,
        {"comment_id": "5", "text": "Hi"},
    ),
    (
        InstagramSendDirectMessageBlock,
        "POST",
        "messages",
        SENT,
        {"recipient_id": "777", "text": "Hi"},
    ),
]


@pytest.mark.parametrize("wanted", ["maple.cafe", " @Maple.Cafe "])
def test_an_account_goes_by_its_handle(wanted: str):
    assert pick_account([SHOP, CAFE], wanted) == CAFE


@pytest.mark.parametrize("wanted", [SHOP.id, f"@{SHOP.id}"])
def test_a_handle_of_digits_is_not_another_accounts_id(wanted: str):
    digits = InstagramAccount(id="17841400000000003", username=SHOP.id)
    assert pick_account([SHOP, digits], wanted) == digits
    assert pick_account([digits, SHOP], wanted) == digits


def test_the_only_account_needs_no_name():
    assert pick_account([SHOP], "") == SHOP


def test_the_only_account_does_not_stand_in_for_another():
    with pytest.raises(ValueError, match="does not cover @maple.cafe"):
        pick_account([SHOP], "@maple.cafe")


@pytest.mark.parametrize("block, method, edge, answer, inputs", ACTS_AS_ONE)
async def test_a_block_acts_as_the_account_it_is_given(
    block: type[Block], method: str, edge: str, answer: Any, inputs: dict[str, str]
):
    route = f"{method} /{CAFE.id}/{edge}"
    with fake_instagram() as instagram:
        instagram.on(route, answer)
        await run(block(), BOTH, account="@maple.cafe", **inputs)
    assert [name for name, _ in instagram.calls] == [route]


@pytest.mark.parametrize("block, method, edge, answer, inputs", ACTS_AS_ONE)
async def test_a_block_never_guesses_between_accounts(
    block: type[Block], method: str, edge: str, answer: Any, inputs: dict[str, str]
):
    with fake_instagram() as instagram:
        with pytest.raises(BlockExecutionError, match="@mapleflorist, @Maple.Cafe"):
            await run(block(), BOTH, **inputs)
    assert not instagram.calls


async def test_comments_by_any_connected_account_are_its_own():
    comments = [
        {"id": "3", "text": "LEADS", "from": {"id": CAFE.id, "username": "x"}},
        {"id": "2", "text": "LEADS", "from": {"id": "777", "username": "jordan"}},
    ]
    with fake_instagram() as instagram:
        instagram.on("GET /9/comments", {"data": comments})
        outputs = await run(InstagramGetMediaCommentsBlock(), BOTH, media_id="9")
    assert [value for name, value in outputs if name == "comment_id"] == ["2"]


async def test_a_connection_without_accounts_asks_for_a_reconnect():
    nameless = TEST_CREDENTIALS.model_copy(update={"metadata": {}})
    with pytest.raises(BlockExecutionError, match="Connect Instagram again"):
        await run(InstagramListMediaBlock(), nameless)
