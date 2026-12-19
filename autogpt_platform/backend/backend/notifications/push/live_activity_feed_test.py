"""Tests for the per-turn feed: who gets one and how often it pushes."""

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.response_model import (
    StreamToolDisplayAvailable,
    StreamToolInputStart,
    ToolDisplayData,
)
from backend.data.mobile_live_activity import LiveActivityDTO
from backend.notifications.push import live_activity_feed
from backend.notifications.push.apns_sender import ApnsCredentials, PushOutcome
from backend.notifications.push.live_activity_feed import (
    LOOKUP_RETRY_SECONDS,
    LOOKUP_WINDOW_SECONDS,
    MIN_INTERVAL_SECONDS,
    LiveActivityFeed,
)

CREDENTIALS = ApnsCredentials(
    key_id="k", team_id="t", auth_key="p8", topic="co.agpt.autogpt.app", sandbox=False
)
ACTIVITY = LiveActivityDTO(
    activity_id="a1",
    user_id="user-a",
    chat_session_id="chat-a",
    push_token="ab" * 32,
    show_previews=True,
    registered_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(mocker) -> Clock:
    fake = Clock()

    async def advance(seconds: float) -> None:
        fake.now += seconds

    mocker.patch.object(live_activity_feed, "sleep", side_effect=advance)
    return fake


@pytest.fixture
def db(mocker) -> MagicMock:
    client = MagicMock()
    client.get_live_activities = AsyncMock(return_value=[ACTIVITY])
    mocker.patch.object(
        live_activity_feed, "get_database_manager_async_client", return_value=client
    )
    return client


@pytest.fixture
def pushed(mocker) -> AsyncMock:
    return mocker.patch.object(
        live_activity_feed,
        "push_content",
        AsyncMock(return_value=PushOutcome(delivered=[ACTIVITY.push_token])),
    )


def step(call_id: str, name: str) -> list:
    return [
        StreamToolInputStart(toolCallId=call_id, toolName="tool"),
        StreamToolDisplayAvailable(
            id=call_id, data=ToolDisplayData(toolCallId=call_id, displayName=name)
        ),
    ]


async def settle(feed: LiveActivityFeed) -> None:
    while feed._task is not None and not feed._task.done():
        await asyncio.sleep(0)


@pytest.mark.parametrize(
    "user_id,origin,configured,expected",
    [
        ("user-a", "chat", True, True),
        ("user-a", "system", True, True),
        ("user-a", None, True, True),
        ("user-a", "scheduled", True, False),
        ("user-a", "spawned", True, False),
        ("user-a", "automation", True, False),
        (None, "chat", True, False),
        ("user-a", "chat", False, False),
    ],
)
def test_who_gets_a_feed(mocker, user_id, origin, configured, expected):
    mocker.patch.object(
        live_activity_feed,
        "apns_credentials",
        return_value=CREDENTIALS if configured else None,
    )

    feed = LiveActivityFeed.for_turn(user_id, "chat-a", origin)

    assert (feed is not None) == expected


@pytest.mark.asyncio
async def test_changes_inside_the_interval_fold_into_one_push(clock, db, pushed):
    feed = LiveActivityFeed(CREDENTIALS, "user-a", "chat-a", clock=clock)

    for chunk in step("c1", "Reading your inbox"):
        feed.observe(chunk)
    await settle(feed)
    clock.now += 1
    for chunk in [*step("c2", "Searching the web"), *step("c3", "Drafting a reply")]:
        feed.observe(chunk)
    await settle(feed)

    texts = [call.args[3].text for call in pushed.await_args_list]
    # The first change goes at once; the rest wait out the interval, then the
    # newest state goes, never the ones in between.
    assert texts[0] in ("Working on it", "Reading your inbox")
    assert texts[-1] == "Drafting a reply"
    assert "Searching the web" not in texts
    assert clock.now >= 1000 + MIN_INTERVAL_SECONDS
    for call in pushed.await_args_list:
        assert call.args[1] == "user-a"
        assert call.args[4] == "update"


@pytest.mark.asyncio
async def test_a_step_waits_for_the_token_then_goes(clock, db, pushed):
    db.get_live_activities.side_effect = [[], [], [ACTIVITY]]
    feed = LiveActivityFeed(CREDENTIALS, "user-a", "chat-a", clock=clock)

    # One long step, and no other after it.
    for chunk in step("c1", "Reading your inbox"):
        feed.observe(chunk)
    await settle(feed)

    [call] = pushed.await_args_list
    assert call.args[3].text == "Reading your inbox"
    assert clock.now == 1000 + 2 * LOOKUP_RETRY_SECONDS


@pytest.mark.asyncio
async def test_stops_looking_once_no_token_came_in_time(clock, db, pushed):
    db.get_live_activities.return_value = []
    feed = LiveActivityFeed(CREDENTIALS, "user-a", "chat-a", clock=clock)

    for chunk in step("c1", "Reading your inbox"):
        feed.observe(chunk)
    await settle(feed)
    lookups = db.get_live_activities.await_count
    for index in range(5):
        for chunk in step(f"c{index + 2}", f"Step {index}"):
            feed.observe(chunk)
        await settle(feed)

    assert lookups <= LOOKUP_WINDOW_SECONDS / LOOKUP_RETRY_SECONDS + 2
    assert db.get_live_activities.await_count == lookups
    pushed.assert_not_awaited()


@pytest.mark.asyncio
async def test_stops_once_the_activity_it_followed_ends(clock, db, pushed):
    feed = LiveActivityFeed(CREDENTIALS, "user-a", "chat-a", clock=clock)
    for chunk in step("c1", "Reading your inbox"):
        feed.observe(chunk)
    await settle(feed)
    db.get_live_activities.return_value = []

    for index in range(3):
        for chunk in step(f"c{index + 2}", f"Step {index}"):
            feed.observe(chunk)
        await settle(feed)

    assert pushed.await_count == 1
    assert db.get_live_activities.await_count == 2


@pytest.mark.asyncio
async def test_close_cancels_a_waiting_push(clock, db, pushed, mocker):
    gate = asyncio.Event()

    async def wait_forever(seconds: float) -> None:
        await gate.wait()

    mocker.patch.object(live_activity_feed, "sleep", side_effect=wait_forever)
    feed = LiveActivityFeed(CREDENTIALS, "user-a", "chat-a", clock=clock)
    for chunk in step("c1", "Reading your inbox"):
        feed.observe(chunk)
    await settle(feed)
    feed.observe(step("c2", "Searching the web")[0])
    await asyncio.sleep(0)

    await feed.aclose()
    await asyncio.sleep(0)

    assert feed._task is not None and feed._task.cancelled()
    assert pushed.await_count == 1


@pytest.mark.asyncio
async def test_a_step_apple_could_not_take_goes_again(clock, db, pushed):
    pushed.side_effect = [
        PushOutcome(busy=[ACTIVITY.push_token]),
        PushOutcome(delivered=[ACTIVITY.push_token]),
    ]
    feed = LiveActivityFeed(CREDENTIALS, "user-a", "chat-a", clock=clock)

    for chunk in step("c1", "Reading your inbox"):
        feed.observe(chunk)
    await settle(feed)

    texts = [call.args[3].text for call in pushed.await_args_list]
    assert texts == ["Reading your inbox", "Reading your inbox"]
    assert clock.now == 1000 + MIN_INTERVAL_SECONDS
