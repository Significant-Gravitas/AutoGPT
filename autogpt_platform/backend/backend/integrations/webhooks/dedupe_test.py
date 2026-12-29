"""An event its provider sends again starts its trigger's run once."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import suppress

import pytest
from fakeredis.aioredis import FakeRedis
from pytest_mock import MockerFixture

from backend.executor.run_started import report_started_run
from backend.integrations.webhooks import dedupe
from backend.integrations.webhooks.dedupe import one_run_per_event
from backend.integrations.webhooks.github import GithubWebhooksManager
from backend.integrations.webhooks.stripe import StripeWebhooksManager
from backend.integrations.webhooks.telegram import TelegramWebhooksManager

EVENT = ("wh-1", "preset-1", "evt_1")
MINUTE = 60
DAY = 24 * 60 * MINUTE


@pytest.fixture(autouse=True)
async def redis(mocker: MockerFixture) -> AsyncIterator[FakeRedis]:
    client = FakeRedis(decode_responses=True)
    mocker.patch.object(
        dedupe, "get_redis_async", new=mocker.AsyncMock(return_value=client)
    )
    yield client
    await client.aclose()


async def _deliver(webhook_id: str, trigger_id: str, event_id: str | None) -> bool:
    """One delivery, whose run is queued if it may start one. Whether it could."""
    async with one_run_per_event(webhook_id, trigger_id, event_id) as may_start:
        if may_start:
            await report_started_run("run-1")
        return may_start


async def test_an_event_sent_again_starts_no_second_run(
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.INFO):
        assert [await _deliver(*EVENT) for _ in range(3)] == [True, False, False]

    assert caplog.text.count("Skipping trigger #preset-1") == 2


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(("wh-1", "preset-1", "evt_2"), id="event"),
        pytest.param(("wh-1", "preset-2", "evt_1"), id="trigger"),
        pytest.param(("wh-2", "preset-1", "evt_1"), id="webhook"),
    ],
)
async def test_an_event_holds_back_no_other(other: tuple[str, str, str]):
    await _deliver(*EVENT)

    assert await _deliver(*other)


async def test_events_without_an_id_all_start_a_run(redis: FakeRedis):
    assert [await _deliver("wh-1", "preset-1", None) for _ in range(2)] == [True, True]
    assert await redis.keys() == []


async def test_a_repeat_starts_nothing_while_the_first_is_still_starting():
    async with one_run_per_event(*EVENT) as first:
        async with one_run_per_event(*EVENT) as repeat:
            assert (first, repeat) == (True, False)


@pytest.mark.parametrize("error", [None, ConnectionError("broker down")])
async def test_an_event_whose_run_was_not_queued_is_left_to_the_next_delivery(
    error: Exception | None,
):
    with suppress(ConnectionError):
        async with one_run_per_event(*EVENT):
            if error:
                raise error

    assert await _deliver(*EVENT)


async def test_a_delivery_cut_off_after_its_run_is_queued_keeps_the_event():
    with pytest.raises(asyncio.CancelledError):
        async with one_run_per_event(*EVENT):
            await report_started_run("run-1")
            raise asyncio.CancelledError

    assert not await _deliver(*EVENT)


async def test_a_request_cancelled_as_it_keeps_its_event_still_keeps_it(
    redis: FakeRedis, mocker: MockerFixture
):
    run_script = redis.eval
    keeping, reply, kept = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow_script(*args):
        keeping.set()
        await reply.wait()
        result = await run_script(*args)
        kept.set()
        return result

    async def request():
        async with one_run_per_event(*EVENT):
            mocker.patch.object(redis, "eval", new=slow_script)
            await report_started_run("run-1")

    task = asyncio.create_task(request())
    async with asyncio.timeout(10):
        await keeping.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        reply.set()
        await kept.wait()

    [key] = await redis.keys()
    assert await redis.ttl(key) > 3 * DAY


async def test_a_run_that_outlasts_its_hold_before_it_is_queued_keeps_the_event(
    redis: FakeRedis,
):
    async with one_run_per_event(*EVENT):
        await redis.flushall()  # The hold ran out.
        await report_started_run("run-1")

    assert not await _deliver(*EVENT)


async def test_a_failed_delivery_lets_go_only_of_its_own_claim(redis: FakeRedis):
    with pytest.raises(ConnectionError):
        async with one_run_per_event(*EVENT):
            await redis.flushall()  # The hold ran out, and the next delivery took over.
            assert await _deliver(*EVENT)
            raise ConnectionError("broker down")

    assert not await _deliver(*EVENT)


async def test_an_event_is_held_briefly_until_its_run_is_queued(redis: FakeRedis):
    """A server that stops halfway must not keep the provider's next try from
    starting the run, so only a queued run holds its event for days: past the three
    Stripe retries for, and short of the week after which Telegram may use an ID
    again."""
    async with one_run_per_event(*EVENT):
        [key] = await redis.keys()
        assert 0 < await redis.ttl(key) <= 5 * MINUTE
        await report_started_run("run-1")

    assert 3 * DAY < await redis.ttl(key) < 7 * DAY


async def test_a_webhooks_id_is_not_kept_in_redis(redis: FakeRedis):
    """Whoever holds it can post to the webhook."""
    webhook_id = "0b5e55ed-8a1f-4e27-b9c3-d4527e19beef"
    await _deliver(webhook_id, "preset-1", "evt_1")

    [key] = await redis.keys()
    assert webhook_id not in f"{key} {await redis.get(key)}"


async def test_a_claim_redis_took_twice_is_still_the_same_deliverys(
    redis: FakeRedis, mocker: MockerFixture
):
    """The client sends a command again when its reply is lost."""
    run_script = redis.eval

    async def reply_lost_once(*args):
        await run_script(*args)
        return await run_script(*args)

    mocker.patch.object(redis, "eval", new=reply_lost_once)

    assert await _deliver(*EVENT)


async def test_the_run_goes_ahead_when_redis_cannot_answer(mocker: MockerFixture):
    mocker.patch.object(
        dedupe, "get_redis_async", side_effect=ConnectionError("redis down")
    )

    assert await _deliver(*EVENT)


@pytest.mark.parametrize(
    "manager, payload, event_id",
    [
        (StripeWebhooksManager, {"id": "evt_1", "type": "invoice.paid"}, "evt_1"),
        (StripeWebhooksManager, {"type": "invoice.paid"}, None),
        (TelegramWebhooksManager, {"update_id": 7, "message": {}}, "7"),
        (TelegramWebhooksManager, {"message": {}}, None),
        # GitHub never retries by itself: a repeat is a person asking for one.
        (GithubWebhooksManager, {"id": 1, "action": "opened"}, None),
    ],
)
def test_each_provider_names_its_event(manager, payload: dict, event_id: str | None):
    assert manager.event_id(payload) == event_id
