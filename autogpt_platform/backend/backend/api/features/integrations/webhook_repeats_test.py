"""A provider sends an event again when it doesn't get our answer in time. Through the
ingress route, each trigger runs once for the event however often it arrives."""

import asyncio
import hashlib
import hmac
import json
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import fastapi
import httpx
import pytest
from fakeredis.aioredis import FakeRedis
from pytest_mock import MockerFixture

import backend.api.features.integrations.router as ingress
from backend.api.features.integrations.webhook_ingress_test import (
    USER_ID,
    WEBHOOK_ID,
    WEBHOOK_SECRET,
    _make_expert_preset,
    _make_trigger_graph,
    _make_webhook,
)
from backend.executor.run_started import report_started_run
from backend.integrations.providers import ProviderName
from backend.integrations.webhooks import dedupe
from backend.util.testing import cancel_left_running

app = fastapi.FastAPI()
app.include_router(ingress.router)

SIGNING_SECRET = "whsec_test"  # pragma: allowlist secret
# Stops a hung test only.
_HANG_SECONDS = 10
# What a provider sends for an event, given the event's number and when it's sent.
Delivery = Callable[[int, int], tuple[bytes, dict[str, str]]]


def _stripe_delivery(event: int, sent_at: int) -> tuple[bytes, dict[str, str]]:
    """Signed anew, with a new time, each time Stripe sends the event."""
    body = json.dumps({"id": f"evt_{event}", "type": "customer.subscription.created"})
    signature = hmac.new(
        SIGNING_SECRET.encode(), f"{sent_at}.{body}".encode(), hashlib.sha256
    ).hexdigest()
    return body.encode(), {"Stripe-Signature": f"t={sent_at},v1={signature}"}


def _telegram_delivery(event: int, sent_at: int) -> tuple[bytes, dict[str, str]]:
    body = json.dumps({"update_id": event, "message": {"text": "hello"}})
    return body.encode(), {"X-Telegram-Bot-Api-Secret-Token": WEBHOOK_SECRET}


@pytest.fixture(autouse=True)
async def redis(mocker: MockerFixture) -> AsyncIterator[None]:
    client = FakeRedis(decode_responses=True)
    mocker.patch.object(dedupe, "get_redis_async", new=AsyncMock(return_value=client))
    yield
    await client.aclose()


@pytest.fixture
def preset_pages(mocker: MockerFixture) -> MagicMock:
    """Reads the webhook's presets a page at a time: one page of one preset."""

    async def one_page(_webhook_id: str, _page_size: int):
        yield [_preset("preset-1")]

    return mocker.patch.object(
        ingress, "iter_webhook_triggered_presets", side_effect=one_page
    )


@pytest.fixture
def started(mocker: MockerFixture, preset_pages: MagicMock) -> list[str]:
    """What each run that was queued ran, in order: a preset, or a node's graph."""
    started: list[str] = []

    async def queue_run(*, graph_id: str, preset_id: str | None = None, **_run):
        started.append(preset_id or graph_id)
        await report_started_run(f"run-{len(started)}")
        return MagicMock()

    @asynccontextmanager
    async def still_attached(preset, _webhook):
        yield preset

    mocker.patch.multiple(
        ingress,
        add_graph_execution=queue_run,
        background_start_refusal=AsyncMock(return_value=None),
        complete_onboarding_step=AsyncMock(),
        get_graph=AsyncMock(return_value=_make_trigger_graph()),
        get_webhook_triggered_nodes=AsyncMock(return_value=[]),
        has_live_resource_access=AsyncMock(return_value=True),
        product_analytics=MagicMock(),
        publish_webhook_event=AsyncMock(),
        webhooks_have_triggers=AsyncMock(return_value=True),
        _live_preset_webhook_trigger=still_attached,
    )
    return started


@pytest.fixture(params=["preset-1", "graph-1"], ids=["preset", "node"])
def trigger(
    request: pytest.FixtureRequest,
    mocker: MockerFixture,
    started: list[str],
    preset_pages: MagicMock,
) -> str:
    """The webhook's one trigger, a preset or a node, by what `started` calls its runs.
    Nothing attaches a node to a webhook any more, but some still are."""
    if request.param == "preset-1":
        return request.param

    async def no_presets(_webhook_id: str, _page_size: int):
        return
        yield

    @asynccontextmanager
    async def still_attached(_node, _webhook):
        yield True

    preset_pages.side_effect = no_presets
    node = MagicMock(id="node-1", graph_id="graph-1", graph_version=1)
    graph = MagicMock(userId=USER_ID, organizationId="org-1", teamId="team-1")
    graphs = MagicMock()
    graphs.prisma.return_value.find_unique = AsyncMock(return_value=graph)
    mocker.patch.multiple(
        ingress,
        PrismaAgentGraph=graphs,
        get_webhook_triggered_nodes=AsyncMock(return_value=[node]),
        _live_node_webhook_trigger=still_attached,
    )
    return request.param


@pytest.mark.parametrize(
    "provider, delivery",
    [
        (ProviderName.STRIPE, _stripe_delivery),
        (ProviderName.TELEGRAM, _telegram_delivery),
    ],
)
async def test_an_event_delivered_twice_runs_its_trigger_once(
    mocker: MockerFixture,
    started: list[str],
    trigger: str,
    provider: ProviderName,
    delivery: Delivery,
):
    now = int(time.time())

    assert await _post(mocker, provider, delivery(1, now - 60)) == 200
    assert await _post(mocker, provider, delivery(1, now)) == 200
    assert started == [trigger]

    assert await _post(mocker, provider, delivery(2, now)) == 200
    assert started == [trigger, trigger]


@pytest.mark.parametrize("queue_fails", [False, True])
async def test_an_event_sent_again_while_its_run_is_starting_comes_once_more(
    mocker: MockerFixture, started: list[str], trigger: str, queue_fails: bool
):
    """Stripe didn't wait for our first answer. That run can still fail, and Stripe
    never sends an event again after a 200."""
    now = int(time.time())

    async with _slow_to_queue(mocker, _stripe_delivery(1, now)) as (first, queued):
        assert await _post(mocker, ProviderName.STRIPE, _stripe_delivery(1, now)) == 409
        assert started == []

        if queue_fails:
            queued.set_exception(ConnectionError("queue down"))
        else:
            queued.set_result(None)
        await first

    assert await _post(mocker, ProviderName.STRIPE, _stripe_delivery(1, now)) == 200
    assert started == [trigger]


async def test_a_trigger_still_starting_holds_back_no_other(
    mocker: MockerFixture, started: list[str], preset_pages: MagicMock
):
    """The first delivery has yet to come to the second page of triggers."""

    async def two_pages(_webhook_id: str, _page_size: int):
        yield [_preset("preset-1")]
        yield [_preset("preset-2")]

    preset_pages.side_effect = two_pages
    now = int(time.time())

    async with _slow_to_queue(mocker, _stripe_delivery(1, now)) as (first, queued):
        assert await _post(mocker, ProviderName.STRIPE, _stripe_delivery(1, now)) == 409
        assert started == ["preset-2"]

        queued.set_result(None)
        assert await first == 200

    assert started == ["preset-2", "preset-1"]


async def test_a_retry_starts_only_what_the_failed_delivery_did_not(
    mocker: MockerFixture, started: list[str], preset_pages: MagicMock
):
    """The first page's run was queued before the second page couldn't be read. Stripe
    gets a 500 and sends the event again."""
    database_up = False

    async def two_pages(_webhook_id: str, _page_size: int):
        yield [_preset("preset-1")]
        if not database_up:
            raise ConnectionError("database down")
        yield [_preset("preset-2")]

    preset_pages.side_effect = two_pages
    now = int(time.time())

    assert await _post(mocker, ProviderName.STRIPE, _stripe_delivery(1, now)) == 500
    assert started == ["preset-1"]

    database_up = True
    assert await _post(mocker, ProviderName.STRIPE, _stripe_delivery(1, now)) == 200
    assert started == ["preset-1", "preset-2"]


@asynccontextmanager
async def _slow_to_queue(
    mocker: MockerFixture, delivery: tuple[bytes, dict[str, str]]
) -> AsyncIterator[tuple[asyncio.Task[int], asyncio.Future[None]]]:
    """Send the delivery to Stripe's webhook, and hold up the first run it starts on its
    way to the queue. Gives the request, and the future that ends the wait."""
    queue_run = ingress.add_graph_execution
    waiting = asyncio.Event()
    queued: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    async def slow_at_first(**run):
        if not waiting.is_set():
            waiting.set()
            await queued
        return await queue_run(**run)

    mocker.patch.object(ingress, "add_graph_execution", new=slow_at_first)
    request = asyncio.create_task(_post(mocker, ProviderName.STRIPE, delivery))
    try:
        async with asyncio.timeout(_HANG_SECONDS):
            await waiting.wait()
        yield request, queued
    finally:
        await cancel_left_running(request)


def _preset(preset_id: str) -> MagicMock:
    preset = _make_expert_preset()
    preset.id = preset_id
    preset.expert_id = None
    return preset


async def _post(
    mocker: MockerFixture,
    provider: ProviderName,
    delivery: tuple[bytes, dict[str, str]],
) -> int:
    """Send the delivery to its webhook's address. The status it is answered with."""
    webhook = _make_webhook(provider, config={"signing_secret": SIGNING_SECRET})
    mocker.patch.object(ingress, "get_webhook", AsyncMock(return_value=webhook))
    body, headers = delivery
    transport = httpx.ASGITransport(app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            f"/{provider.value}/webhooks/{WEBHOOK_ID}/ingress",
            content=body,
            headers=headers,
        )
    return response.status_code
