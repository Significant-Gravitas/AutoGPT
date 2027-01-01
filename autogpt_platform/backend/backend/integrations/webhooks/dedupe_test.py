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
from backend.integrations.webhooks.dedupe import EventStillStarting, one_run_per_event
from backend.integrations.webhooks.github import GithubWebhooksManager
from backend.integrations.webhooks.stripe import StripeWebhooksManager
from backend.integrations.webhooks.telegram import TelegramWebhooksManager
from backend.util.testing import DroppedCancel, cancel_left_running

EVENT = ("wh-1", "preset-1", "evt_1")
MINUTE = 60
DAY = 24 * 60 * MINUTE
# Stops a hung test only.
_HANG_SECONDS = 10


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


async def test_a_repeat_has_to_come_again_while_the_first_is_still_starting():
    """The first can still fail, and a repeat we acknowledge never comes again."""
    async with one_run_per_event(*EVENT):
        for _ in range(2):
            with pytest.raises(EventStillStarting):
                await _deliver(*EVENT)

    assert await _deliver(*EVENT)


async def test_a_repeat_has_to_come_again_when_redis_cannot_say_if_a_run_started(
    redis: FakeRedis, mocker: MockerFixture
):
    await _deliver(*EVENT)
    mocker.patch.object(redis, "get", side_effect=ConnectionError("redis down"))

    with pytest.raises(EventStillStarting):
        await _deliver(*EVENT)


@pytest.fixture
def renew_often(mocker: MockerFixture) -> None:
    mocker.patch.object(dedupe, "_RENEW_EVERY_SECONDS", 0.01)


@pytest.mark.usefixtures("renew_often")
@pytest.mark.parametrize("failed_renewals", [0, 1])
async def test_an_event_is_held_for_as_long_as_its_run_takes_to_queue(
    redis: FakeRedis, mocker: MockerFixture, failed_renewals: int
):
    """With the queue down, that can be many times longer than one claim lasts."""
    run_script = redis.eval
    errors = [ConnectionError("redis down")] * failed_renewals

    async def failing_at_first(*args):
        if errors:
            raise errors.pop()
        return await run_script(*args)

    async with one_run_per_event(*EVENT):
        [key] = await redis.keys()
        await redis.expire(key, 30)
        mocker.patch.object(redis, "eval", new=failing_at_first)
        async with asyncio.timeout(_HANG_SECONDS):
            while await redis.ttl(key) <= 30:
                await asyncio.sleep(0.01)


@pytest.mark.usefixtures("renew_often")
async def test_a_renewal_does_not_bring_back_a_claim(redis: FakeRedis):
    """Nothing would let go of it after its delivery has ended."""
    async with one_run_per_event(*EVENT):
        await redis.flushall()
        await asyncio.sleep(0.05)
        assert await redis.keys() == []


@pytest.mark.usefixtures("renew_often")
async def test_a_renewal_leaves_the_event_of_a_queued_run_alone(redis: FakeRedis):
    """A request goes on after its run is queued."""
    async with one_run_per_event(*EVENT):
        await report_started_run("run-1")
        await asyncio.sleep(0.05)
        [key] = await redis.keys()
        assert await redis.ttl(key) > 3 * DAY


@pytest.mark.usefixtures("renew_often")
@pytest.mark.parametrize("queued", [False, True])
async def test_renewing_ends_with_the_delivery(mocker: MockerFixture, queued: bool):
    """Even when a renewal drops the cancel, as redis-py's can on Python 3.11."""
    renewal = DroppedCancel()
    earlier = asyncio.all_tasks()
    async with one_run_per_event(*EVENT):
        mocker.patch.object(dedupe, "string_compare_and_set", new=renewal.call)
        try:
            async with asyncio.timeout(_HANG_SECONDS):
                await renewal.in_flight.wait()
        finally:
            renewal.armed = False  # Letting go is answered at once.
        [renewing] = asyncio.all_tasks() - earlier
        if queued:
            await report_started_run("run-1")
    try:
        done, _ = await asyncio.wait([renewing], timeout=_HANG_SECONDS)
    finally:
        await cancel_left_running(renewing)

    assert renewing in done
    assert renewal.dropped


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


async def test_a_request_cancelled_as_it_claims_its_event_lets_go_of_it(
    redis: FakeRedis, mocker: MockerFixture
):
    """Redis may have stored the claim by then."""
    run_script = redis.eval
    stored = asyncio.Event()

    async def reply_that_never_comes(*args):
        await run_script(*args)
        stored.set()
        await asyncio.Event().wait()

    mocker.patch.object(redis, "eval", new=reply_that_never_comes)
    request = asyncio.create_task(_deliver(*EVENT))
    try:
        async with asyncio.timeout(_HANG_SECONDS):
            await stored.wait()
    finally:
        mocker.patch.object(redis, "eval", new=run_script)
        await cancel_left_running(request)

    assert request.cancelled()
    assert await _deliver(*EVENT)


@pytest.mark.usefixtures("renew_often")
async def test_a_request_cancelled_as_it_keeps_its_event_still_keeps_it(
    redis: FakeRedis, mocker: MockerFixture
):
    """Redis can take longer to record that a run is queued than one claim lasts."""
    replace = dedupe.string_compare_and_set
    recording, reply = asyncio.Event(), asyncio.Event()

    async def slow_to_record(*args, new: str | None, **options) -> bool:
        if new == dedupe._STARTED:
            recording.set()
            await reply.wait()
        return await replace(*args, new=new, **options)

    mocker.patch.object(dedupe, "string_compare_and_set", new=slow_to_record)
    earlier = asyncio.all_tasks()
    request = asyncio.create_task(_deliver(*EVENT))
    try:
        async with asyncio.timeout(_HANG_SECONDS):
            await recording.wait()
            await cancel_left_running(request)
            [key] = await redis.keys()
            await redis.expire(key, 30)
            while await redis.ttl(key) <= 30:
                await asyncio.sleep(0.01)

            reply.set()
            while await redis.ttl(key) <= 3 * DAY:
                await asyncio.sleep(0.01)
    finally:
        await cancel_left_running(*(asyncio.all_tasks() - earlier))

    assert request.cancelled()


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
        # Renewed often enough for one renewal to fail.
        assert dedupe._RENEW_EVERY_SECONDS * 2 < await redis.ttl(key)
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
