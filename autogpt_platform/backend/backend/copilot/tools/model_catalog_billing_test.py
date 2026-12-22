"""Exercise discovery through settlement via the native model tools."""

import asyncio
import json
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from prometheus_client import REGISTRY

from backend.blocks.fal._auth import TEST_CREDENTIALS
from backend.copilot import model_billing, tree
from backend.copilot.model_catalog import handoff, jobs, settlement
from backend.copilot.model_catalog.costs import UNPRICED
from backend.copilot.model_catalog.costs import credits as quote_credits
from backend.copilot.model_catalog.costs import replicate_price
from backend.copilot.model_catalog.schema import ModelSpec
from backend.data import expert_spend
from backend.integrations.credentials_store import (
    replicate_credentials,
)

from ._model_catalog_fixtures import MODEL, PREPARE
from ._model_catalog_fixtures import catalog_service as catalog_service

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_pending_index_failure_never_leaves_an_untracked_receipt(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.store.set(jobs.PENDING, "wrong type")
    assert (await service.run(action="run", request_id=token))["status"] == "pending"
    assert not await service.store.keys("*:job")
    assert await service.store.hlen(jobs.ACCEPTED) == 1
    assert service.wallet.paid == 21
    await service.store.delete(jobs.PENDING)
    service.state = "COMPLETED"
    await service.reconcile()
    assert not await service.store.hlen(jobs.ACCEPTED)
    assert (await service.run(action="status", request_id=token))[
        "credits_charged"
    ] == 15
    assert len(service.submissions) == 1


async def test_cancel_during_registration_still_allows_background_refund(
    service, monkeypatch
):
    token = (await service.run(**PREPARE))["request_id"]
    registered = asyncio.Event()
    resume = asyncio.Event()
    register = handoff.register_pending_item

    async def pause_before_commit(*args, **kwargs):
        registered.set()
        await resume.wait()
        await register(*args, **kwargs)

    monkeypatch.setattr(handoff, "register_pending_item", pause_before_commit)
    async with asyncio.timeout(10), asyncio.TaskGroup() as group:
        task = group.create_task(service.run(action="run", request_id=token))
        try:
            await registered.wait()
            task.cancel()
        finally:
            resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await service.store.zcard(jobs.PENDING) == 1
    assert service.wallet.debits == [21]
    service.state = "FAILED"
    service.billed = "0"
    await service.reconcile()
    assert service.wallet.debits == [21, -21]
    assert not await service.store.zcard(jobs.PENDING)


@pytest.mark.parametrize("reopen", [False, True])
async def test_refund_retry_after_receipt_write_failure_adjusts_both_windows_once(
    service, monkeypatch, reopen
):
    from prisma.errors import UniqueViolationError

    from backend.data.credit import UserCredit

    envelope = tree.root_envelope("parent", session_id="chat")
    monkeypatch.setattr(tree, "get_redis_async", AsyncMock(return_value=service.store))
    monkeypatch.setattr(tree, "meters_spend", AsyncMock(return_value=True))
    monkeypatch.setattr(tree, "get_current_envelope", lambda: envelope)
    monkeypatch.setattr(tree, "chat_ledger_id", lambda session: session + ":yesterday")
    parent, chat = await tree.get_tree_ledger(), await tree.get_chat_ledger()
    for ledger, name in (
        (parent, "parent"),
        (chat, "chat:yesterday"),
        (chat, "chat:today"),
    ):
        await ledger.open(name, ceiling_microdollars=1_000_000, max_nodes=2)
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    unit = tree.MICRODOLLARS_PER_CREDIT
    assert (await parent.snapshot("parent"))["spent"] == 21 * unit
    assert (await chat.snapshot("chat:yesterday"))["spent"] == 21 * unit
    monkeypatch.setattr(tree, "get_current_envelope", lambda: None)
    monkeypatch.setattr(tree, "chat_ledger_id", lambda session: session + ":today")
    await chat.charge("chat:today", 7 * unit)
    if reopen:
        await service.store.delete(parent.key("parent"))
        await parent.open("parent", ceiling_microdollars=1_000_000, max_nodes=2)
        await parent.charge("parent", 8 * unit)
    service.state = "COMPLETED"
    wallet = UserCredit()
    transactions = AsyncMock(
        side_effect=[
            (985, "tx"),
            UniqueViolationError({"error": "duplicate", "user_facing_error": {}}),
        ]
    )
    monkeypatch.setattr(wallet, "_add_transaction", transactions)
    monkeypatch.setattr(wallet, "_auto_top_up_after_spend", AsyncMock())
    monkeypatch.setattr(wallet, "_get_credits", AsyncMock(return_value=(985, None)))
    monkeypatch.setattr(model_billing, "credit_db", lambda: wallet)
    save = settlement.save_record

    async def fail_after_refund(key, value, ttl):
        if value.charged is not None:
            raise ConnectionError("lost receipt write")
        await save(key, value, ttl)

    with monkeypatch.context() as failed:
        failed.setattr(settlement, "save_record", fail_after_refund)
        await service.reconcile()
    assert transactions.await_count == 1
    assert await service.store.zcard(jobs.PENDING) == 1
    service.billed = "0.06"
    await service.reconcile()
    assert not await service.store.zcard(jobs.PENDING)
    first, retry = transactions.await_args_list
    assert first.kwargs["amount"] == retry.kwargs["amount"] == 6
    assert first.kwargs["transaction_key"] == retry.kwargs["transaction_key"]
    assert (await parent.snapshot("parent"))["spent"] == (8 if reopen else 15) * unit
    assert (await chat.snapshot("chat:yesterday"))["spent"] == 15 * unit
    assert (await chat.snapshot("chat:today"))["spent"] == 7 * unit
    for window in expert_spend.ALL_WINDOWS:
        assert await expert_spend.get_spend("video-expert", window) == 15
    assert (await service.run(action="status", request_id=token))[
        "credits_charged"
    ] == 15


async def test_lost_redis_reply_after_registration_does_not_refund_twice(
    service, monkeypatch
):
    from redis.exceptions import TimeoutError as RedisTimeoutError

    token = (await service.run(**PREPARE))["request_id"]
    evaluate = service.store.eval

    async def lose_reply(script, count, *args, **kwargs):
        result = await evaluate(script, count, *args, **kwargs)
        if args[0] == jobs.PENDING:
            raise RedisTimeoutError("response lost after write")
        return result

    with monkeypatch.context() as fault:
        fault.setattr(service.store, "eval", lose_reply)
        result = await service.run(action="run", request_id=token)
    assert result["status"] == "pending"
    assert service.wallet.debits == [21]
    service.state = "FAILED"
    service.billed = "0"
    await service.reconcile()
    assert service.wallet.debits == [21, -21]


@pytest.mark.parametrize(
    ("status", "held"), [(400, 0), (429, 0), (503, 21), (408, 21), (200, 21)]
)
async def test_only_definitive_submission_rejections_release_credits(
    service, monkeypatch, status, held, caplog
):
    token = (await service.run(**PREPARE))["request_id"]
    respond = service.respond

    def submit(request):
        if request.url.path == "/" + MODEL:
            return httpx.Response(status, json={"request_id": "invalid/id"})
        return respond(request)

    monkeypatch.setattr(service, "respond", submit)
    assert "error" in await service.run(action="run", request_id=token)
    assert service.wallet.paid == held
    if held:
        (key,) = await service.store.hkeys(jobs.ACCEPTED)
        assert f"Unconfirmed model dispatch: {key}" in caplog.text
    else:
        assert "Unconfirmed model dispatch" not in caplog.text


async def test_cancellation_after_dispatch_keeps_quote(service, monkeypatch):
    token = (await service.run(**PREPARE))["request_id"]
    sent = asyncio.Event()

    async def submit(*args, **kwargs):
        sent.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(jobs.Catalog, "submit", submit)
    async with asyncio.timeout(10), asyncio.TaskGroup() as group:
        task = group.create_task(service.run(action="run", request_id=token))
        await sent.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert service.wallet.debits == [21]
    assert (await service.run(action="status", request_id=token))[
        "status"
    ] == "unconfirmed"


@pytest.mark.parametrize(
    ("state", "event", "final"),
    [("FAILED", "0.06", 9), ("FAILED", None, 0), ("COMPLETED", None, 21)],
)
async def test_fal_job_waits_for_a_late_bill(service, monkeypatch, state, event, final):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = state
    service.billed = None
    first = await service.run(action="status", request_id=token)
    assert first["status"] == ("failed" if state == "FAILED" else "succeeded")
    assert first["credits_reserved"] == 21
    await service.reconcile()
    assert service.wallet.debits == [21]
    service.billed = event
    if event is None:
        monkeypatch.setattr(settlement, "BILLING_WINDOW_SECONDS", 0)
    await service.reconcile()
    last = await service.run(action="status", request_id=token)
    assert last["credits_charged"] == final and service.wallet.paid == final
    if state == "COMPLETED":
        assert service.wallet.debits == [21] and last["files"] == [
            "workspace://movie.mp4"
        ]
    assert not await service.store.zcard(jobs.PENDING)


async def test_replicate_duration_quotes_reject_media_edits(service):
    service.provider = "replicate"
    service.credential = replicate_credentials
    service.metric = "video_output_duration_seconds"
    args = {"action": "prepare", "model_id": "test/images"}
    inputs = {"num_outputs": 1, "duration": 1}
    image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"
    service.stored.return_value = image
    for settings in [
        {},
        {"video_codec": "h264"},
        {"image_url": "workspace://portrait"},
    ]:
        assert (await service.run(**args, inputs={**inputs, **settings}))[
            "credits"
        ] == 8
    service.stored.return_value = "data:image/png;base64,AAAAGGZ0eXBtcDQy"
    for field, value in [
        ("source", "https://cdn.example/ref.jpg?token=x"),
        ("source", "https://cdn.example/clip.png"),
        ("source", "https://cdn.example/clip.gif"),
        ("source", image),
        ("image_url", "workspace://renamed-video"),
        ("source", "https://cdn.example/asset?signature=x"),
        ("source", "data:application/octet-stream;base64,YQ=="),
        ("source", "movie.avi"),
        ("source", "sound.aac"),
        ("source", "input.bin"),
        ("voice", "relative-id"),
        ("reference_files", [{"input": ["https://cdn.example/media"]}]),
        ("video", "https://cdn.example/video"),
        ("audio_url", "https://cdn.example/file"),
        ("reference_files", ["https://cdn.example/clip.mp4?ref=1"]),
    ]:
        assert "error" in await service.run(**args, inputs={**inputs, field: value})
    assert not service.wallet.debits


async def test_replicate_output_saved_before_provider_expiry(service, monkeypatch):
    service.provider = "replicate"
    service.credential = replicate_credentials
    quote = await service.run(
        action="prepare", model_id="test/images", inputs={"num_outputs": 3}
    )
    token = quote["request_id"]
    await service.run(action="run", request_id=token)
    await service.reconcile()
    assert service.stored.await_count == 3
    for call in service.stored.await_args_list:
        context = call.kwargs["execution_context"]
        assert context.expert_id == "video-expert" and context.workspace_id == "ws"
        assert (
            context.session_id == service.session.session_id
            and context.user_id == "user"
        )
    monkeypatch.setattr(
        jobs.Catalog, "poll", AsyncMock(side_effect=AssertionError("expired"))
    )
    result = await service.run(action="status", request_id=token)
    assert result["request_id"] == token and len(result["files"]) == 3
    assert service.stored.await_count == 3 and service.wallet.paid == 2


async def test_preserves_integer_quote_at_float_boundary(service):
    service.price = service.billed = "0.020000000000000001"
    quote = await service.run(**PREPARE)
    assert quote["credits"] == 4
    await service.run(action="run", request_id=quote["request_id"])
    assert service.wallet.debits == [4]
    service.state = "COMPLETED"
    await service.reconcile()
    assert service.wallet.debits == [4]


async def test_resume_excludes_old_refunds_from_new_spend(service):
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    await expert_spend.reset_weekly_spend("video-expert")
    await expert_spend.add_weekly_spend("video-expert", 5)
    service.state = "COMPLETED"
    await service.reconcile()
    assert service.wallet.paid == 15
    for window in expert_spend.ALL_WINDOWS:
        assert await expert_spend.get_spend("video-expert", window) == 5


async def test_refund_uses_original_buckets_across_iso_week(service, monkeypatch):
    from datetime import datetime, timezone

    sunday = datetime(2026, 1, 4, 23, 59, tzinfo=timezone.utc)
    token = (await service.run(**PREPARE))["request_id"]
    clock = MagicMock()
    monkeypatch.setattr(expert_spend, "datetime", clock)
    clock.now.return_value = sunday
    await service.run(action="run", request_id=token)
    clock.now.return_value = datetime(2026, 1, 5, 6, 1, tzinfo=timezone.utc)
    await expert_spend.add_weekly_spend("video-expert", 5)
    service.state = "COMPLETED"
    await service.reconcile()
    for window in expert_spend.ALL_WINDOWS:
        key = expert_spend.spend_key("video-expert", window, sunday)
        assert float(await service.store.get(key)) == 15
        assert await expert_spend.get_spend("video-expert", window) == 5


@pytest.mark.parametrize("outage", ["transient", "persistent", "cancel"])
async def test_personal_key_receipt_interruption_never_resubmits(
    service, monkeypatch, outage
):
    from redis.exceptions import TimeoutError as RedisTimeoutError

    service.credential = TEST_CREDENTIALS
    token = (await service.run(**PREPARE))["request_id"]
    write = service.store.set
    attempts = 0

    async def interrupt(key, *args, **kwargs):
        nonlocal attempts
        if key.endswith(":job"):
            attempts += 1
            if outage == "persistent" or attempts == 1:
                raise RedisTimeoutError("receipt unavailable")
        return await write(key, *args, **kwargs)

    with monkeypatch.context() as fault:
        if outage == "cancel":
            task = asyncio.current_task()
            assert task

            async def cancel_on_write(key, *args, **kwargs):
                if key.endswith(":job"):
                    task.cancel()
                    await asyncio.sleep(0)
                return await write(key, *args, **kwargs)

            fault.setattr(service.store, "set", cancel_on_write)
            with pytest.raises(asyncio.CancelledError):
                await service.run(action="run", request_id=token)
        else:
            fault.setattr(service.store, "set", interrupt)
            result = await service.run(action="run", request_id=token)
            assert attempts == 2
            if outage == "persistent":
                assert "accepted request abc" in result["error"]
            else:
                assert result["status"] == "pending"

    service.state = "COMPLETED"
    status = await service.run(action="status", request_id=token)
    if outage == "persistent":
        assert "provider account" in status["next"] and status["credits_reserved"] == 0
    else:
        assert status["status"] == "succeeded"
    assert "error" in await service.run(action="run", request_id=token)
    assert len(service.submissions) == 1 and not service.wallet.debits
    assert not await service.store.hlen(jobs.ACCEPTED)
    assert not await service.store.zcard(jobs.PENDING)


async def test_late_fal_lookup_includes_the_original_request(service, monkeypatch):
    submitted = datetime(2025, 1, 12, 12, tzinfo=UTC)
    monkeypatch.setattr(jobs, "time", SimpleNamespace(time=submitted.timestamp))
    token = (await service.run(**PREPARE))["request_id"]
    await service.run(action="run", request_id=token)
    service.state = "FAILED"
    monkeypatch.setattr(settlement, "BILLING_WINDOW_SECONDS", 0)
    respond = service.respond

    def delayed(request):
        if request.url.path.endswith("/billing-events"):
            assert request.url.params["request_id"] == "abc"
            start = datetime.fromisoformat(request.url.params["start"])
            assert 0 < (submitted - start).total_seconds() <= 600
        return respond(request)

    monkeypatch.setattr(service, "respond", delayed)
    await service.reconcile()
    assert service.wallet.debits == [21, -6]


@pytest.mark.parametrize(
    ("state", "started", "credits"),
    [
        ("canceled", "2026-01-07T12:00:00Z", 2),
        ("canceled", None, 0),
        ("aborted", None, 0),
        ("failed", None, 0),
    ],
)
async def test_replicate_terminal_billing(
    service, monkeypatch, state, started, credits
):
    service.provider = "replicate"
    service.credential = replicate_credentials
    quote = await service.run(
        action="prepare", model_id="test/images", inputs={"num_outputs": 3}
    )
    assert "full quote" in quote["billing_notice"]
    token = quote["request_id"]
    await service.run(action="run", request_id=token)
    monkeypatch.setattr(
        service, "respond", lambda request: {"status": state, "started_at": started}
    )
    await service.reconcile()
    result = await service.run(action="status", request_id=token)
    assert result["status"] == state and result["credits_charged"] == credits
    assert service.wallet.paid == credits
    assert not await service.store.zcard(jobs.PENDING)
    service.stored.assert_not_awaited()


async def test_credit_ceiling_preserves_sub_decimal_context_remainders():
    assert quote_credits(Decimal("0.02")) == 3
    assert quote_credits(Decimal("0.020000000000000000000000000001")) == 4
    assert quote_credits(Decimal("1e-1000000")) == 1


async def test_replicate_video_quotes_use_duration_and_audio_variant():
    spec = ModelSpec(
        model="google/veo-3.1-fast",
        inputs={
            "properties": {
                "generate_audio": {"type": "boolean", "default": True},
                "duration": {"type": "integer", "default": 8},
            }
        },
        outputs={"type": "string", "format": "uri"},
        definitions={},
    )
    tiers = [
        {
            "criteria": [
                {"type": "equals", "title": "model variant", "value": variant}
            ],
            "prices": [
                {
                    "metric": "video_output_duration_seconds",
                    "type": "per-unit",
                    "title": "per second of output video",
                    "price": price,
                }
            ],
        }
        for variant, price in [("with_audio", "$0.15"), ("without_audio", "$0.10")]
    ]
    config = {"modelName": spec.model, "billingConfig": {"current_tiers": tiers}}
    page = f'<script type="application/json">{json.dumps(config)}</script>'
    assert quote_credits(replicate_price(page, spec, {})) == 180
    for seconds, expected in [(4, 60), (8, 120)]:
        inputs = {"duration": seconds, "generate_audio": False}
        assert quote_credits(replicate_price(page, spec, inputs)) == expected
    for invalid in [
        {"generate_audio": "false"},
        {"variant": "fast"},
        {"model_variant": "fast"},
    ]:
        with pytest.raises(ValueError, match=UNPRICED):
            replicate_price(page, spec, invalid)
    with pytest.raises(ValueError, match=UNPRICED):
        replicate_price(page.replace("without_audio", "studio"), spec, {})


async def test_replicate_character_tiers_use_defaults_and_exact_units(caplog):
    spec = ModelSpec(
        model="test/speech",
        inputs={
            "properties": {
                "text": {"type": "string"},
                "generate_audio": {"type": "boolean", "default": True},
            }
        },
        outputs={"type": "string"},
        definitions={},
    )
    tiers = [
        {
            "criteria": [{"type": "equals", "title": "with audio", "value": enabled}],
            "prices": [
                {
                    "metric": "character_input_count",
                    "type": "per-unit",
                    "title": "per million characters",
                    "price": price,
                }
            ],
        }
        for enabled, price in [(True, "$12.50"), (False, "$2")]
    ]
    config = {"modelName": spec.model, "billingConfig": {"current_tiers": tiers}}
    page = f'<script type="application/json">{json.dumps(config)}</script>'
    assert replicate_price(page, spec, {"text": "hello"}) == Decimal("0.0000625")
    for title in (
        "per billion characters",
        "per thousand output images",
        "per 100 characters",
    ):
        with pytest.raises(ValueError, match=UNPRICED):
            replicate_price(
                page.replace("per million characters", title), spec, {"text": "hello"}
            )
    assert replicate_price(
        page, spec, {"text": "hello", "generate_audio": False}
    ) == Decimal("0.000010")
    with pytest.raises(ValueError, match=UNPRICED):
        replicate_price(page, spec, {"text": "hello", "generate_audio": None})
    assert "billing configuration" not in caplog.text
    counter = "model_catalog_replicate_pricing_parse_failures_total"
    before = REGISTRY.get_sample_value(counter)
    assert before is not None
    with pytest.raises(ValueError, match=UNPRICED):
        replicate_price("<html></html>", spec, {"text": "hello"})
    assert REGISTRY.get_sample_value(counter) == before + 1
    assert (
        "Could not parse Replicate billing configuration for test/speech" in caplog.text
    )
